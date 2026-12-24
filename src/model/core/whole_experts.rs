//! The routed experts of a prompt step under `--tp 2 --tp-prefill experts` (#1465): this rank's
//! experts whole, each from the halves the two ranks hold ([`crate::residency::whole`]), as one op
//! from the router's choices to the weighted sum. For NemoChonk's experts, `down(act(up · x))`
//! with the clamped squared ReLU; the other rank computes the other experts, and the layer's
//! exchange adds the two sums.
//!
//! ggml's `mul_mat_id` runs a prompt step's experts one by one on a V100 (its fallback for steps of
//! 64 and more tokens): it looks through all (token, choice) pairs once per expert on the host, and
//! launches a few kernels per expert whatever the rows, twice a layer. The op reads the choices
//! once, sorts this rank's pairs by expert in one pass ([`plan`]) and runs each of its experts on
//! its pairs: the weights dequantized to F16 (both halves into one matrix), `cublasGemmEx` with
//! F32 output as ggml's own path for such products, the activation, the way back down. The
//! experts' hidden rows live for one expert at a time, so a step needs no buffer of `rows × used ×
//! tokens` values.
//!
//! Its sums are not the bits of a step by rows (nor of a layer split): other products are rounded
//! together. Opt-in with the mode. On the CPU (tests) a plain F32 loop.

use std::ops::Range;
#[cfg(feature = "cuda")]
use std::os::raw::c_void;

use super::{Model, ModelError};
use crate::ggml::{Context, ExternalOp, Tensor, external_params, ffi, types};
use crate::residency::whole::{self, HalfLayer, HalfStacks};

#[cfg(feature = "cuda")]
mod cuda;
#[cfg(test)]
pub(crate) mod tests;

static OP: ExternalOp = ExternalOp {
    name: "whole_experts",
    cpu: cpu_op,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_op),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// The most pairs of one expert computed at once on a GPU: bounds the hidden rows' buffer
/// (NemoChonk: 4096 values a pair).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const CHUNK: usize = 1024;

/// A layer's experts as the op reads them.
#[derive(Clone, Copy)]
pub(crate) struct Halves<'a> {
    /// The stacks of the experts' first and second halves: `up` `[width, rows / 2, _]`, `down`
    /// `[rows / 2, width, _]`. The same tensor twice where one holds both.
    pub up: [Tensor<'a>; 2],
    pub down: [Tensor<'a>; 2],
    /// Per expert where its two halves are in those stacks, -1 for the other rank's (I32
    /// `[2, n_expert]`).
    pub map: Tensor<'a>,
}

/// Bytes of the op's scratch on a GPU for `pairs` (token, choice) pairs of experts of `rows`
/// hidden rows at `width`, and its parts' offsets ([`Scratch`]).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Scratch {
    /// The plan: the pairs by expert, then each pair's place among them (I32 each).
    plan: usize,
    /// The pairs' inputs, F16 `[pairs][width]`.
    x: usize,
    /// The pairs' outputs, F32 `[pairs][width]`.
    out: usize,
    /// One expert's matrix, F16 `[rows × width]`.
    w: usize,
    /// One chunk's hidden rows, F32 and F16 `[CHUNK][rows]`.
    h32: usize,
    h16: usize,
    total: usize,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn scratch(pairs: usize, width: usize, rows: usize) -> Scratch {
    let a = |x: usize| x.next_multiple_of(256);
    let chunk = pairs.min(CHUNK);
    let plan = 0;
    let x = a(plan + 2 * pairs * 4);
    let out = a(x + pairs * width * 2);
    let w = a(out + pairs * width * 4);
    let h32 = a(w + rows * width * 2);
    let h16 = a(h32 + chunk * rows * 4);
    let total = a(h16 + chunk * rows * 2);
    Scratch {
        plan,
        x,
        out,
        w,
        h32,
        h16,
        total,
    }
}

/// Why the op does not compute, on a GPU, experts whose half stacks look like `up` (`[width, rows /
/// 2, _]`) and `down` (`[rows / 2, width, _]`): it takes MXFP4 whose rows are whole groups of 256
/// values.
fn refused(up: Tensor<'_>, down: Tensor<'_>) -> Option<String> {
    for (name, t) in [("up", up), ("down", down)] {
        if t.ty() != types::MXFP4 {
            let ty = crate::ggml::type_name(t.ty());
            return Some(format!("its {name} experts are {ty}, not mxfp4"));
        }
    }
    let ([k, half, ..], [h, w, ..]) = (up.ne(), down.ne());
    let whole = k % 256 == 0 && half % 256 == 0 && [h, w] == [half, k];
    (!whole).then(|| format!("its halves of an expert are {k} x {half} up and {h} x {w} down"))
}

/// Whether the op computes experts of these stacks: on a GPU, those it has not [`refused`].
pub(crate) fn fits(s: &Halves<'_>) -> bool {
    let [k, half, ..] = s.up[0].ne();
    let shapes = s.up.iter().all(|t| t.ne()[..2] == [k, half])
        && s.down.iter().all(|t| t.ne()[..2] == [half, k]);
    let host = s.up[0].is_host();
    shapes && (host || (s.up.iter().zip(&s.down)).all(|(&up, &down)| refused(up, down).is_none()))
}

/// This rank's part of the weighted sum (F32 `[width, n]`) of the experts `selected` (I32 `[used,
/// n]`) of `x` (F32 `[width, n]`), weighted by `w` (F32, `used × n` values); all contiguous.
/// `clamp`: the activation's ([`crate::model::nemochonk::act`]).
pub(crate) fn sum<'a>(
    ctx: &'a Context,
    s: &Halves<'a>,
    x: Tensor<'a>,
    selected: Tensor<'a>,
    w: Tensor<'a>,
    clamp: f32,
) -> Tensor<'a> {
    let [width, n, ..] = x.ne();
    let [used, n_ids, ..] = selected.ne();
    assert!(n_ids == n && w.elements() as i64 == used * n && fits(s));
    let flat = |t: Tensor<'a>| if t.is_contiguous() { t } else { ctx.cont(t) };
    let len = (width * n) as usize;
    // On a GPU the scratch lies behind the result, so the step's buffer counts it.
    let extra = if s.up[0].is_host() {
        0
    } else {
        let sc = scratch(
            (used * n) as usize,
            width as usize,
            2 * s.up[0].ne()[1] as usize,
        );
        (len * 4).next_multiple_of(256) / 4 - len + sc.total / 4
    };
    let out = ctx.external_with(
        &OP,
        types::F32,
        [(len + extra) as i64, 1, 1, 1],
        &[
            flat(x),
            flat(selected),
            flat(w),
            s.map,
            s.up[0],
            s.up[1],
            s.down[0],
            s.down[1],
        ],
        &[used as i32, clamp.to_bits() as i32],
    );
    ctx.view_2d(out, [width, n], width as usize * 4, 0)
}

/// The pairs this rank computes, by expert.
#[derive(Debug, Default, PartialEq, Eq)]
struct Plan {
    /// Pair indices (`token * used + choice`), an expert's together in token order.
    pairs: Vec<i32>,
    /// Per pair of the step its index in `pairs`, -1 for the other rank's.
    place: Vec<i32>,
    /// `(first half's id, second half's, range of pairs)` per expert with pairs, by expert.
    experts: Vec<([i32; 2], Range<usize>)>,
}

/// The plan for the choices `ids` and the halves' `map` ([`Halves::map`]). `None`: a choice is no
/// expert.
fn plan(ids: &[i32], map: &[i32]) -> Option<Plan> {
    let n_expert = map.len() / 2;
    let mut count = vec![0usize; n_expert];
    for &e in ids {
        *count.get_mut(usize::try_from(e).ok()?)? += 1;
    }
    let mut p = Plan::default();
    let mut at = vec![0usize; n_expert];
    let mut next = 0;
    for (e, &c) in count.iter().enumerate() {
        let halves = [map[2 * e], map[2 * e + 1]];
        if c > 0 && halves[0] >= 0 {
            at[e] = next;
            p.experts.push((halves, next..next + c));
            next += c;
        }
    }
    p.pairs = vec![0; next];
    p.place = vec![-1; ids.len()];
    for (i, &e) in ids.iter().enumerate() {
        let e = e as usize;
        if map[2 * e] >= 0 {
            p.pairs[at[e]] = i as i32;
            p.place[i] = at[e] as i32;
            at[e] += 1;
        }
    }
    Some(p)
}

/// A node's operands.
struct Operands {
    x: *const f32,
    ids: *const i32,
    w: *const f32,
    map: *const i32,
    up: [*const u8; 2],
    down: [*const u8; 2],
    /// Bytes of a half expert in the up and down stacks.
    half_bytes: [usize; 2],
    ty: [ffi::ggml_type; 2],
    out: *mut f32,
    width: usize,
    /// Hidden rows of a half.
    half: usize,
    used: usize,
    n: usize,
    n_expert: usize,
    clamp: f32,
}

impl Operands {
    /// # Safety
    /// `dst` is a node made by [`sum`].
    unsafe fn of(dst: &ffi::ggml_tensor) -> Self {
        // SAFETY: the node's sources and parameters, as `sum` set them.
        unsafe {
            let s = |i: usize| &*dst.src[i];
            let p = external_params(dst);
            let (x, up, down) = (s(0), s(4), s(6));
            Self {
                x: x.data.cast(),
                ids: s(1).data.cast(),
                w: s(2).data.cast(),
                map: s(3).data.cast(),
                up: [up.data.cast(), s(5).data.cast()],
                down: [down.data.cast(), s(7).data.cast()],
                half_bytes: [up.nb[2], down.nb[2]],
                ty: [up.type_, down.type_],
                out: dst.data.cast(),
                width: x.ne[0] as usize,
                half: up.ne[1] as usize,
                used: p[0] as usize,
                n: x.ne[1] as usize,
                n_expert: s(3).ne[1] as usize,
                clamp: f32::from_bits(p[1] as u32),
            }
        }
    }
}

/// `m · v` added to `y`, `m` a `ty` matrix at `at` of `y.len()` rows of `v.len()` values.
///
/// # Safety
/// `at` points to that many bytes of host memory.
unsafe fn mul_add(ty: ffi::ggml_type, at: *const u8, v: &[f32], y: &mut [f32]) {
    let row = crate::ggml::row_size(ty, v.len());
    for (r, y) in y.iter_mut().enumerate() {
        // SAFETY: row `r` of the matrix.
        let bytes = unsafe { std::slice::from_raw_parts(at.add(r * row), row) };
        let dot = |w: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
        *y += if ty == types::F32 {
            let w: Vec<f32> = (bytes.chunks_exact(4))
                .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            dot(&w)
        } else {
            dot(&crate::ggml::dequantize(ty, bytes, v.len()))
        };
    }
}

/// How often the CPU op ran, for tests of who takes it.
#[cfg(test)]
pub(crate) static RAN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// # Safety
/// `dst` is a node made by [`sum`], all tensors in host memory.
unsafe fn cpu_op(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    #[cfg(test)]
    if ith == 0 {
        RAN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    // SAFETY: as above; every thread writes its own tokens' rows only.
    unsafe {
        let o = Operands::of(dst);
        let map = std::slice::from_raw_parts(o.map, 2 * o.n_expert);
        for t in (ith..o.n).step_by(nth) {
            let x = std::slice::from_raw_parts(o.x.add(t * o.width), o.width);
            let out = std::slice::from_raw_parts_mut(o.out.add(t * o.width), o.width);
            out.fill(0.0);
            for j in 0..o.used {
                let e = *o.ids.add(t * o.used + j) as usize;
                let halves = [map[2 * e], map[2 * e + 1]];
                if halves[0] < 0 {
                    continue;
                }
                let mut y = vec![0f32; o.width];
                for (h, &id) in halves.iter().enumerate() {
                    let mut hidden = vec![0f32; o.half];
                    let at = |k: usize| id as usize * o.half_bytes[k];
                    mul_add(o.ty[0], o.up[h].add(at(0)), x, &mut hidden);
                    for v in &mut hidden {
                        let c = o.clamp;
                        let r = if c > 0.0 { (*v / c).tanh() * c } else { *v };
                        *v = r.max(0.0).powi(2);
                    }
                    mul_add(o.ty[1], o.down[h].add(at(1)), &hidden, &mut y);
                }
                let w = *o.w.add(t * o.used + j);
                for (s, y) in out.iter_mut().zip(&y) {
                    *s += w * y;
                }
            }
        }
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_op(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `sum`, device tensors of the stream's device.
    unsafe { cuda::run(&Operands::of(dst), stream) }
}

/// Whole experts read in place from both ranks' stacks in host memory (the CPU, for tests).
pub(crate) struct InPlace {
    /// The other rank's stacks (`up.{il}`, `down.{il}`) and the map.
    ctx: Context,
    rank: usize,
    /// Fewest tokens of a step that computes whole experts.
    min_tokens: i64,
}

const MAP: &str = "whole.map";

impl Model {
    /// Where this rank's halves of the routed experts are, for the other rank of the pair, on
    /// CUDA device `peer` if on a GPU.
    pub fn half_stacks(&self, peer: usize) -> Result<HalfStacks, String> {
        #[cfg(feature = "cuda")]
        if let Some(r) = self.experts().filter(|r| r.can_lend()) {
            return r.half_stacks(peer);
        }
        let _ = peer;
        let mut out = HalfStacks::new();
        for il in 0..self.hp.n_layer {
            let Ok(up) = self.lw(il, "ffn_up_exps.weight") else {
                continue;
            };
            let down = (self.lw(il, "ffn_down_exps.weight")).map_err(|e| e.to_string())?;
            let mut l = HalfLayer::default();
            for (k, t) in [(0, up), (2, down)] {
                // SAFETY: reads a loaded weight's fields.
                unsafe {
                    l.at[k] = (*t.raw()).data as usize;
                    l.buffer[k] = (*t.raw()).buffer as usize;
                }
                l.bytes[k] = t.nb()[2];
            }
            out.insert(il, l);
        }
        Ok(out)
    }

    /// Prompt steps compute whole experts from now on, this rank (`rank` of two) half of them
    /// (see the module `whole_experts`); `peer`: the other rank's halves
    /// ([`Self::half_stacks`]), which must stay loaded as long as steps run. On a GPU over the
    /// expert cache, in the prompts that borrow it; in host memory (the CPU) in steps of at least
    /// `min_tokens` tokens.
    pub fn set_whole_experts(
        &mut self,
        rank: usize,
        peer: HalfStacks,
        min_tokens: usize,
    ) -> Result<(), String> {
        if self.experts().is_some_and(|r| r.can_lend()) {
            // At load, not in the first long prompt, where [`sum`] would stop the server.
            for &il in peer.keys() {
                let w = |name: &str| {
                    self.lw(il, &format!("ffn_{name}_exps.weight"))
                        .map_err(|e| e.to_string())
                };
                if let Some(why) = refused(w("up")?, w("down")?) {
                    return Err(format!(
                        "layer {il} cannot compute whole experts, {why}: leave out --tp-prefill \
                         experts for this model"
                    ));
                }
            }
            return (self.experts_mut().expect("checked")).set_whole(rank, peer);
        }
        let n_expert = self.hp.n_expert as usize;
        let ctx = Context::new(2 * peer.len() + 1, 0);
        let mut buft = None;
        for (&il, l) in &peer {
            for (k, name) in [(0, "up"), (2, "down")] {
                let mine = self
                    .lw(il, &format!("ffn_{name}_exps.weight"))
                    .map_err(|e| e.to_string())?;
                if !mine.is_host() || l.buffer[k] == 0 {
                    return Err("whole experts in prompts need --experts cache".into());
                }
                if mine.nb()[2] != l.bytes[k] {
                    return Err(format!("layer {il}'s experts differ between the ranks"));
                }
                buft = buft.or(crate::residency::buft_of(mine));
                let ne = mine.ne();
                let t = ctx
                    .new_tensor(mine.ty(), &ne[..3])
                    .named(&format!("{name}.{il}"));
                // SAFETY: a fresh tensor without memory over the other rank's loaded weight of
                // the same shape and type, which the caller keeps.
                let st = unsafe {
                    ffi::ggml_backend_tensor_alloc(
                        l.buffer[k] as ffi::ggml_backend_buffer_t,
                        t.raw(),
                        l.at[k] as *mut std::ffi::c_void,
                    )
                };
                if st != ffi::ggml_status_GGML_STATUS_SUCCESS {
                    return Err(format!("layer {il}: cannot read the other rank's experts"));
                }
            }
        }
        let buft = buft.ok_or("whole experts in prompts: no routed experts")?;
        ctx.new_tensor(types::I32, &[2, n_expert as i64]).named(MAP);
        ctx.alloc_tensors(buft).map_err(|e| e.to_string())?;
        let own = whole::own_range(rank, n_expert);
        (ctx.tensor(MAP).expect("created above")).set_i32(&whole::plan_in_place(n_expert, &own));
        self.whole = Some(InPlace {
            ctx,
            rank,
            min_tokens: min_tokens as i64,
        });
        Ok(())
    }

    /// This rank's part of layer `il`'s weighted expert sum (`[width, n]`) in a step that computes
    /// whole experts ([`Self::set_whole_experts`]); `None` in the others.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn whole_routed<'a>(
        &'a self,
        ctx: &'a Context,
        graph: &std::cell::RefCell<crate::ggml::Graph<'a>>,
        il: usize,
        x: Tensor<'a>,
        selected: Tensor<'a>,
        w: Tensor<'a>,
        clamp: f32,
    ) -> Result<Option<Tensor<'a>>, ModelError> {
        let n = x.ne()[1];
        if let Some(p) = self.whole.as_ref().filter(|p| n >= p.min_tokens) {
            let Some(up) = p.ctx.tensor(&format!("up.{il}")) else {
                return Ok(None);
            };
            let down = p.ctx.tensor(&format!("down.{il}")).expect("with up");
            let mut s = Halves {
                up: [self.lw(il, "ffn_up_exps.weight")?, up],
                down: [self.lw(il, "ffn_down_exps.weight")?, down],
                map: p.ctx.tensor(MAP).expect("created with it"),
            };
            if p.rank == 1 {
                s.up.reverse();
                s.down.reverse();
            }
            // An expert cache on the CPU still learns from the routing.
            if let Some(t) = self.expert_tier(il) {
                t.log_routes(ctx, graph, selected, n);
            }
            return Ok(Some(sum(ctx, &s, x, selected, w, clamp)));
        }
        let Some(t) = self.expert_tier(il) else {
            return Ok(None);
        };
        Ok(
            t.staged_whole(ctx, graph, x, selected, n, |x, [up, down], map| {
                let s = Halves {
                    up: [up; 2],
                    down: [down; 2],
                    map,
                };
                sum(ctx, &s, x, selected, w, clamp)
            }),
        )
    }
}
