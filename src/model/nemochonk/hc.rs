//! NemoChonk's hyper-connection stream update and the stream reads after it in one external op
//! ([`crate::ggml::ExternalOp`], the kernel in `src/cuda/nc_hc.cu`) for steps of up to
//! [`MAX_TOKENS`] tokens on CUDA: `streams' = mix · streams + w ⊗ out`, then up to two reads
//! `rw · streams'`, each RMS-normed and times its norm weight (or not normed). ggml runs that as
//! three nodes per update (two cuBLAS matmuls and an add) and two per read (a cuBLAS matmul and
//! its fused RMS norm), each a launch of a few microseconds at decode.
//!
//! On by default (`legion serve --no-nc-hc` keeps ggml's nodes): the kernel adds the products
//! of the K = 3 matmuls in the order cuBLAS was measured to on a V100 (CUDA 12.4: an FMA chain,
//! but a read of at most `GEMV_READ` values as two products added, then the third) and norms
//! as ggml's `rms_norm_f32` does. A bitwise check of every update against ggml's nodes over the
//! bench chats found no differing element (#1414; the GEMV bound was the token count then, and
//! 3-4 token reads at NemoChonk's width differed, see the CUDA tests); the earlier text
//! differences came from elsewhere
//! (ggml-cuda fuses the MoE experts' weighted sum into an FMA chain only where the buffers
//! allow, so a graph change can move greedy text; see `ops::set_router`). On compute capability
//! 8.9 (an L40S; CUDA 13.5's cuBLAS) the mix is a TF32 GEMM and the reads add in another order;
//! the kernel does the same arithmetic ([`Order`]), and a load checks it against the linked
//! cuBLAS before any graph takes the op there ([`check_cublas`]). The normed reads
//! also write their Q8_1 blocks for the matvecs after them ([`update`]'s `quant`). The CPU
//! implementation is a plain reference.

#[cfg(feature = "cuda")]
use std::os::raw::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

#[cfg(test)]
mod tests;

static HC: ExternalOp = ExternalOp {
    name: "nc_hc",
    cpu: cpu_hc,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_hc),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Most tokens of a step the op takes on a V100 (the token counts whose cuBLAS order was
/// measured).
pub const MAX_TOKENS: i64 = 16;

/// [`MAX_TOKENS`] on compute capability 8.9 (1 to 64 were measured).
pub const MAX_TOKENS_89: i64 = 64;

/// Most values (`e · n`) of a read that cuBLAS forms with its GEMV kernel on a V100 (two
/// products added unfused, then the third); longer reads are an FMA chain. Measured with
/// CUDA 12.4 (the CUDA tests): 2048 x 4 and 1024 x 8 are GEMV, 1024 x 9 and 3072 x 3 are not.
/// The step's token count alone does not decide it: 2048 x 3 is GEMV, 3072 x 3 is not.
const GEMV_READ: i64 = 8192;

/// Widest hidden state the kernel takes (4 columns per thread of 1024).
const MAX_WIDTH: i64 = 4096;

/// Fewest values of a mix that an L40S's cuBLAS runs as a TF32 GEMM; shorter ones (up to 2976
/// were seen) are an FMA chain.
const TF32_MIX: i64 = 3008;

/// Fewest values of a read that an L40S's cuBLAS adds as `fma(1, 0) + 2`; shorter ones (up to
/// 3744 were seen) are `(0 + 2) + 1`.
const FMA_ADD_READ: i64 = 3776;

/// The rounding cuBLAS gives an update of `e · n` values: how a read adds its three products
/// (`READ_*` in `nc_hc.cu`) and whether the mix is a TF32 GEMM (else an FMA chain).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
struct Order {
    read: i32,
    mix_tf32: bool,
}

#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
impl Order {
    /// The order on compute capability `cc` for `values` values.
    fn of(cc: Option<i32>, values: i64) -> Self {
        const ADD_012: i32 = 0;
        const CHAIN: i32 = 1;
        const ADD_021: i32 = 2;
        const FMA_ADD: i32 = 3;
        if cc == Some(89) {
            Order {
                read: if values < FMA_ADD_READ {
                    ADD_021
                } else {
                    FMA_ADD
                },
                mix_tf32: values >= TF32_MIX,
            }
        } else {
            Order {
                read: if values > GEMV_READ { CHAIN } else { ADD_012 },
                mix_tf32: false,
            }
        }
    }
}

static ON: AtomicBool = AtomicBool::new(true);

/// What [`check_cublas`] found so far in this process ([`Checks`]).
static CHECKED: Checks = Checks::new();

/// The checks of every GPU of the process: ranks and replicas load beside each other. One GPU
/// that failed keeps the op off for good, in whichever order the checks end, so no GPU runs
/// arithmetic its own check rejected.
struct Checks(AtomicU8);

impl Checks {
    const PASSED: u8 = 1;
    const FAILED: u8 = 2;

    const fn new() -> Self {
        Self(AtomicU8::new(0))
    }

    fn add(&self, passed: bool) {
        let found = if passed { Self::PASSED } else { Self::FAILED };
        self.0.fetch_max(found, Ordering::Relaxed);
    }

    fn all_passed(&self) -> bool {
        self.0.load(Ordering::Relaxed) == Self::PASSED
    }
}

/// Whether graphs built from now on take the op (`legion serve --no-nc-hc`: `false`).
pub fn set_on(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// Whether a step of `n` tokens with hidden states of `e` takes the op: graphs that run on
/// CUDA ([`crate::model::cluster_select::set_cuda`]) on a V100, where cuBLAS's sum orders the
/// kernel follows were measured, or on compute capability 8.9 once this run's cuBLAS was found to
/// add as the kernel does ([`check_cublas`]); another GPU's may add the products otherwise.
pub fn takes(e: i64, n: i64) -> bool {
    let most = match crate::model::dense_mv::compute_capability() {
        Some(70) => MAX_TOKENS,
        Some(89) if CHECKED.all_passed() => MAX_TOKENS_89,
        _ => return false,
    };
    crate::model::cluster_select::on_cuda()
        && ON.load(Ordering::Relaxed)
        && (1..=most).contains(&n)
        && e <= MAX_WIDTH
}

/// The one-time check of the linked cuBLAS on compute capability 8.9 (another version, or another
/// GPU's SM count, can pick another kernel): updates of 1 to [`MAX_TOKENS_89`] tokens of `e` values
/// on each GPU of `gpus`, the streams and both reads against ggml's nodes, bit for bit. Graphs take
/// the op only if none differs on any GPU of the process ([`Checks`]). Does nothing on other GPUs or with the op switched off.
pub fn check_cublas(gpus: &mut [crate::ggml::Backend], e: i64, eps: f32) {
    if crate::model::dense_mv::compute_capability() != Some(89)
        || !ON.load(Ordering::Relaxed)
        || !(1..=MAX_WIDTH).contains(&e)
    {
        return;
    }
    let start = std::time::Instant::now();
    let mut ran = 0;
    for gpu in gpus.iter_mut().filter(|b| b.name().starts_with("CUDA")) {
        for n in [1, 2, 3, 4, 8, 16, 33, MAX_TOKENS_89] {
            match differing(gpu, e, n, eps) {
                Ok(0) => ran += 1,
                Ok(d) => {
                    CHECKED.add(false);
                    tracing::warn!(
                        "nc_hc: {d} values of a {n}-token update differ from this cuBLAS's: the \
                         hyper-connections keep ggml's nodes"
                    );
                    return;
                }
                Err(err) => {
                    CHECKED.add(false);
                    tracing::warn!(
                        "nc_hc: the check against cuBLAS failed ({err}): the hyper-connections \
                         keep ggml's nodes"
                    );
                    return;
                }
            }
        }
    }
    if ran > 0 {
        CHECKED.add(true);
        let ms = start.elapsed().as_secs_f64() * 1e3;
        tracing::info!("nc_hc: cuBLAS's bits in {ran} updates ({ms:.0} ms): on");
    }
}

/// How many values of an update of `n` tokens of `e` values and its two reads (one normed) differ
/// in their bits between the op and ggml's nodes on `gpu`.
fn differing(
    gpu: &mut crate::ggml::Backend,
    e: i64,
    n: i64,
    eps: f32,
) -> Result<usize, crate::ggml::GgmlError> {
    let ctx = Context::new(64, 128);
    let t = |ne: &[i64]| ctx.new_tensor(types::F32, ne).as_input();
    let (streams, mix, w) = (t(&[3, e * n]), t(&[3, 3]), t(&[3]));
    let (out, norm, rw) = (t(&[e, n]), t(&[e]), [t(&[3]), t(&[3])]);
    let reads = [
        Read {
            w: rw[0],
            norm: Some(norm),
        },
        Read {
            w: rw[1],
            norm: None,
        },
    ];
    let (ours, our_reads) = update(&ctx, streams, mix, w, out, &reads, eps, false);
    let theirs = ctx.add(
        ctx.mul_mat(mix, streams),
        ctx.mul_mat(ctx.reshape_2d(w, 1, 3), ctx.reshape_2d(out, 1, e * n)),
    );
    let read = |rw| ctx.reshape_2d(ctx.mul_mat(rw, theirs), e, n);
    let normed = ctx.mul(ctx.rms_norm(read(rw[0]), eps), norm);
    let pairs = [
        (ctx.cont(ours), theirs),
        (ctx.cont(our_reads[0]), normed),
        (ctx.cont(our_reads[1]), read(rw[1])),
    ]
    .map(|(a, b)| (a.as_output(), b.as_output()));
    let mut g = ctx.new_graph(128);
    for (a, b) in pairs {
        g.expand(a);
        g.expand(b);
    }
    ctx.alloc_graph(&g, crate::ggml::ComputeAllocator::new(gpu.buffer_type()))?;
    // Values in [-1, 1) without short periods.
    let mut x: u64 = 0x2545_F491_4F6C_DD1D;
    let mut fill = |t: Tensor<'_>, scale: f32, add: f32| {
        let v: Vec<f32> = (0..t.elements())
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * scale + add
            })
            .collect();
        t.set_f32(&v);
    };
    fill(streams, 2.0, 0.0);
    fill(mix, 1.0, 0.3);
    fill(w, 1.0, 0.0);
    fill(out, 3.0, 0.0);
    fill(rw[0], 1.0, 0.0);
    fill(rw[1], 1.0, 0.0);
    fill(norm, 0.25, 1.0);
    gpu.compute(&g)?;
    Ok(pairs
        .iter()
        .map(|(a, b)| {
            (a.to_f32().iter().zip(&b.to_f32()))
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count()
        })
        .sum())
}

/// One read after the update: its weight `[3]` and its norm weight `[e]` (with `eps`), if it is
/// normed.
#[derive(Clone, Copy)]
pub struct Read<'a> {
    pub w: Tensor<'a>,
    pub norm: Option<Tensor<'a>>,
}

/// The update of `streams` (F32 `[3, e · n]`, contiguous) by `mix` (`[3, 3]`), `w` (`[3]`) and
/// `out` (`[e, n]`, contiguous columns), and `reads` (at most two) of the result: the new
/// streams (`[3, e · n]`) and each read `[e, n]`, views of one result. With `quant` each normed
/// read's Q8_1 blocks (ggml's `quantize_q8_1` bytes) are written too and registered as its
/// quantization ([`crate::model::core::q8_group::set_quantized`]), so the matvecs reading it
/// through `q8_group` skip their quantize launch (CUDA only; the CPU reference leaves them 0).
#[allow(clippy::too_many_arguments)]
pub fn update<'a>(
    ctx: &'a Context,
    streams: Tensor<'a>,
    mix: Tensor<'a>,
    w: Tensor<'a>,
    out: Tensor<'a>,
    reads: &[Read<'a>],
    eps: f32,
    quant: bool,
) -> (Tensor<'a>, Vec<Tensor<'a>>) {
    use crate::model::core::q8_group;
    assert!(reads.len() <= 2, "nc_hc: at most two reads");
    let [e, n, ..] = out.ne();
    let quant = quant && e % 32 == 0;
    let mut srcs = vec![streams, mix, w, out];
    let mut params = vec![
        reads.len() as i32,
        eps.to_bits() as i32,
        0,
        0,
        i32::from(quant),
    ];
    for (i, r) in reads.iter().enumerate() {
        srcs.push(r.w);
        params[2 + i] = i32::from(r.norm.is_some());
        if let Some(norm) = r.norm {
            srcs.push(norm);
        }
    }
    let plain = (3 + reads.len() as i64) * e * n;
    let qe = q8_group::quantized_elements(e, n);
    let normed = reads.iter().filter(|r| r.norm.is_some()).count() as i64;
    let total = plain + if quant { normed * qe } else { 0 };
    let res = ctx.external_with(&HC, types::F32, [total, 1, 1, 1], &srcs, &params);
    let streams = ctx.view_2d(res, [3, e * n], 12, 0);
    let views: Vec<Tensor<'a>> = (0..reads.len())
        .map(|r| ctx.view_2d(res, [e, n], e as usize * 4, (3 + r) * (e * n) as usize * 4))
        .collect();
    if quant {
        let mut at = plain;
        for (r, v) in reads.iter().zip(&views) {
            if r.norm.is_some() {
                q8_group::set_quantized(ctx, *v, ctx.view_1d(res, qe, at as usize * 4));
                at += qe;
            }
        }
    }
    (streams, views)
}

/// The sources of node `dst` as `update` laid them out: streams, mix, w, out, then per read its
/// weight and its norm weight (or none).
///
/// # Safety
/// `dst` is a node made by [`update`].
unsafe fn operands(
    dst: &ffi::ggml_tensor,
) -> (
    [&ffi::ggml_tensor; 4],
    Vec<(&ffi::ggml_tensor, Option<&ffi::ggml_tensor>)>,
    f32,
) {
    // SAFETY: the node's sources as `update` set them.
    unsafe {
        let params = crate::ggml::external_params(dst);
        let src = |i: usize| &*dst.src[i];
        let mut at = 4;
        let reads = (0..params[0] as usize)
            .map(|r| {
                let w = src(at);
                at += 1;
                let norm = (params[2 + r] != 0).then(|| {
                    at += 1;
                    src(at - 1)
                });
                (w, norm)
            })
            .collect();
        (
            [src(0), src(1), src(2), src(3)],
            reads,
            f32::from_bits(params[1] as u32),
        )
    }
}

unsafe fn cpu_hc(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `update`, host tensors.
    unsafe {
        let ([s, mix, w, out], reads, eps) = operands(dst);
        let (e, n) = (out.ne[0] as usize, out.ne[1] as usize);
        let f = |t: &ffi::ggml_tensor, len: usize| {
            std::slice::from_raw_parts(t.data as *const f32, len)
        };
        let (mix, w) = (f(mix, 9), f(w, 3));
        let res = dst.data as *mut f32;
        for t in (ith..n).step_by(nth) {
            let st = f(s, 3 * e * n);
            let o = std::slice::from_raw_parts(
                (out.data as *const u8).add(t * out.nb[1]) as *const f32,
                e,
            );
            let mut ns = vec![0f32; 3 * e];
            for i in 0..e {
                let v = &st[3 * (t * e + i)..][..3];
                for c in 0..3 {
                    let m = &mix[3 * c..][..3];
                    ns[3 * i + c] = m[0] * v[0] + m[1] * v[1] + m[2] * v[2] + w[c] * o[i];
                    *res.add(3 * (t * e + i) + c) = ns[3 * i + c];
                }
            }
            for (r, (rw, norm)) in reads.iter().enumerate() {
                let rw = f(rw, 3);
                let v: Vec<f32> = (0..e)
                    .map(|i| rw[0] * ns[3 * i] + rw[1] * ns[3 * i + 1] + rw[2] * ns[3 * i + 2])
                    .collect();
                let scale = norm.map_or(1.0, |_| {
                    let mean = v.iter().map(|x| x * x).sum::<f32>() / e as f32;
                    1.0 / (mean + eps).sqrt()
                });
                let nw = norm.map(|nt| f(nt, e));
                for (i, x) in v.iter().enumerate() {
                    let y = match nw {
                        Some(nw) => scale * x * nw[i],
                        None => *x,
                    };
                    *res.add((3 + r) * e * n + t * e + i) = y;
                }
            }
        }
    }
}

/// `legion_nc_hc` (`src/cuda/nc_hc.cu`).
#[cfg(feature = "cuda")]
#[repr(C)]
struct Hc {
    streams: *const f32,
    mix: *const f32,
    w: *const f32,
    out: *const f32,
    rw: [*const f32; 2],
    norm: [*const f32; 2],
    q8: [*mut c_void; 2],
    dst: *mut f32,
    out_ld: i64,
    e: i32,
    n: i32,
    reads: i32,
    read: i32,
    mix_tf32: i32,
    eps: f32,
}

/// `dim3`.
#[cfg(feature = "cuda")]
#[repr(C)]
struct Dim3 {
    x: u32,
    y: u32,
    z: u32,
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    static legion_nc_hc_kernel: *const c_void;
    fn cudaLaunchKernel(
        func: *const c_void,
        grid: Dim3,
        block: Dim3,
        args: *mut *mut c_void,
        shared: usize,
        stream: *mut c_void,
    ) -> i32;
}

#[cfg(feature = "cuda")]
unsafe fn cuda_hc(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `update`, device tensors of the stream's device.
    unsafe {
        let ([s, mix, w, out], reads, eps) = operands(dst);
        let (e, n) = (out.ne[0], out.ne[1]);
        let order = Order::of(crate::model::dense_mv::compute_capability(), e * n);
        let mut p = Hc {
            streams: s.data as *const f32,
            mix: mix.data as *const f32,
            w: w.data as *const f32,
            out: out.data as *const f32,
            rw: [std::ptr::null(); 2],
            norm: [std::ptr::null(); 2],
            q8: [std::ptr::null_mut(); 2],
            dst: dst.data as *mut f32,
            out_ld: out.nb[1] as i64 / 4,
            e: e as i32,
            n: n as i32,
            reads: reads.len() as i32,
            read: order.read,
            mix_tf32: i32::from(order.mix_tf32),
            eps,
        };
        let quant = crate::ggml::external_params(dst)[4] != 0;
        let mut at = (3 + reads.len() as i64) * e * n;
        let qe = crate::model::core::q8_group::quantized_elements(e, n);
        for (r, (rw, norm)) in reads.iter().enumerate() {
            p.rw[r] = rw.data as *const f32;
            p.norm[r] = norm.map_or(std::ptr::null(), |t| t.data as *const f32);
            if quant && norm.is_some() {
                p.q8[r] = (dst.data as *mut f32).add(at as usize).cast();
                at += qe;
            }
        }
        let mut args = [(&raw mut p).cast::<c_void>()];
        let grid = Dim3 {
            x: n as u32,
            y: 1,
            z: 1,
        };
        let block = Dim3 {
            x: 1024,
            y: 1,
            z: 1,
        };
        match cudaLaunchKernel(
            legion_nc_hc_kernel,
            grid,
            block,
            args.as_mut_ptr(),
            0,
            stream,
        ) {
            0 => Ok(()),
            e => Err(format!("nc_hc: CUDA error {e}")),
        }
    }
}
