//! Pixtral's vision tower of a `pixtral` mmproj with Mistral's patch merger (NemoChonk Nano's,
//! #1489): one image's preprocessed pixels to the language model's input embeddings, one row per
//! 2×2 block of patches and one after each line of blocks but the last.
//!
//! The graph is mtmd's; the patches are kept in merge order from the start, so a block's four
//! are side by side at the merger:
//! 1. **Patches.** One 14×14 convolution of the image (no bias), an RMS norm. No learned
//!    positions: attention rotates the first half of each head by the patch's row and the second
//!    by its column, neighbouring values as pairs, base 10000; the columns' frequencies lie
//!    between the rows'.
//! 2. **Blocks.** RMS-normed ViT blocks without biases: `q`, `k` and `v`, full (non-causal)
//!    attention at `1 / sqrt(d)`, a SwiGLU MLP. The residual of the last block passes F16's range
//!    (ggml-org/llama.cpp#34436), so it stays F32 throughout.
//! 3. **Merger.** An RMS norm; each block's four patches unfolded into one vector (value by
//!    value, the four patches' first values first) through one matrix to a patch's width; a
//!    linear, a tanh GELU and a linear to the language model's width.
//! 4. **Row breaks.** The learned `[IMG_BREAK]` row after every line of blocks but the last
//!    ([`with_breaks`]).
//!
//! Ported from llama.cpp's `tools/mtmd/models/pixtral.cpp` and `clip.cpp` (`build_vit` with
//! `NORM_TYPE_RMS`, `build_rope_2d`, `build_patch_merge_permute`) (MIT).

use crate::cpu::gpu_exact::f16_to_f32;
use crate::ggml::{ComputeAllocator, Context, Tensor, types};
use crate::gguf::GgufFile;

use super::qwen3vl::{
    Encoder, EncoderConfig, ImageEmbedding, merge_order, patch_positions, weight,
};
use super::{Preprocessed, VisionError, VisionHparams};

/// Graph nodes per ViT block, with room.
const NODES_PER_LAYER: usize = 64;
const NODES_EXTRA: usize = 256;
/// The rotation's base (`clip.rope.freq_base`).
pub(super) const ROPE_THETA: f32 = 10000.0;
/// The `[IMG_BREAK]` token's row.
pub(super) const BREAK: &str = "v.token_embd.img_break";

/// The scale of the columns' frequencies for heads of `d` values: they are the odd ones of the
/// `d / 2` a 1-D rotation has, the rows' the even ones.
pub(super) fn column_scale(d: usize) -> f32 {
    ROPE_THETA.powf(-2.0 / d as f32)
}

/// The tower's shape (`n_layer` read already), from the mmproj's keys and tensors.
pub(super) fn config(
    g: &GgufFile,
    hp: &VisionHparams,
    n_layer: usize,
) -> Result<EncoderConfig, VisionError> {
    let meta = |what: &str| VisionError::Metadata(what.to_string());
    let int = |k: &str| {
        g.get_u64(&format!("clip.vision.{k}"))
            .filter(|&v| v > 0)
            .map(|v| v as usize)
            .ok_or_else(|| meta(&format!("clip.vision.{k}")))
    };
    if g.get("clip.use_silu").and_then(|v| v.as_bool()) != Some(true) {
        return Err(VisionError::Unsupported("pixtral without use_silu".into()));
    }
    if let Some(base) = g.get("clip.rope.freq_base").and_then(|v| v.as_f64())
        && base as f32 != ROPE_THETA
    {
        return Err(VisionError::Unsupported(format!(
            "pixtral with a rotation base of {base}"
        )));
    }
    let n_out = g
        .tensor("mm.2.weight")
        .and_then(|t| t.shape.get(1).copied())
        .ok_or_else(|| meta("mm.2.weight"))? as usize;
    let cfg = EncoderConfig {
        n_embd: int("embedding_length")?,
        n_head: int("attention.head_count")?,
        n_layer,
        eps: g
            .get("clip.vision.attention.layer_norm_epsilon")
            .and_then(|v| v.as_f64())
            .ok_or_else(|| meta("clip.vision.attention.layer_norm_epsilon"))? as f32,
        patch_size: hp.patch_size as usize,
        merge: hp.spatial_merge_size as usize,
        pos_side: 0,
        n_out,
        swiglu_limit: 0.0,
    };
    if cfg.merge != 2 || !cfg.n_embd.is_multiple_of(cfg.n_head) || !cfg.d_head().is_multiple_of(4) {
        return Err(meta("spatial merge 2 and a head width divisible by 4"));
    }
    if g.tensor(BREAK)
        .is_none_or(|t| t.shape.iter().product::<u64>() != n_out as u64)
    {
        return Err(meta(&format!("{BREAK}: one row as wide as mm.2's")));
    }
    Ok(cfg)
}

/// Every tensor the graph reads (the projector's biases, absent in NemoChonk's, are read when
/// there).
pub(super) fn names(n_layer: usize) -> Vec<String> {
    let mut v: Vec<String> = [
        "v.patch_embd.weight",
        "v.pre_ln.weight",
        "mm.input_norm.weight",
        "mm.patch_merger.weight",
        "mm.1.weight",
        "mm.2.weight",
        BREAK,
    ]
    .map(String::from)
    .to_vec();
    for il in 0..n_layer {
        for t in [
            "ln1", "ln2", "attn_q", "attn_k", "attn_v", "attn_out", "ffn_gate", "ffn_up",
            "ffn_down",
        ] {
            v.push(format!("v.blk.{il}.{t}.weight"));
        }
    }
    v
}

/// The rows of an image of `nx × ny` blocks: one each, and one after every line but the last.
pub(super) fn rows(nx: usize, ny: usize) -> usize {
    nx * ny + ny.saturating_sub(1)
}

/// `data`'s lines of `nx` rows of `brk`'s width with `brk` between them.
pub(super) fn with_breaks(data: &[f32], nx: usize, brk: &[f32]) -> Vec<f32> {
    data.chunks(nx * brk.len()).collect::<Vec<_>>().join(brk)
}

/// The tower's output for `p` (see the module docs): one line of [`rows`] rows.
pub(super) fn encode(enc: &mut Encoder, p: &Preprocessed) -> Result<ImageEmbedding, VisionError> {
    encode_tapped(enc, p, None)
}

/// The largest finite F16.
const F16_MAX: f32 = 65504.0;

/// What each block's SwiGLU output is divided by before the down product, whose input is F16
/// (the GPU's product reads F16, and ggml's with an F16 matrix converts to it on most CPUs, but
/// not on ARM without FP16 arithmetic): the smallest power of two that keeps it finite for every
/// picture. NemoChonk's last block passes 65,504 on some pictures, and its rows were NaN.
///
/// The bound: the input is an RMS-normed row, no longer than `sqrt(n_embd)`, times the norm's
/// weights, so each gate and up value is at most that times the length of its (weighted) matrix
/// row, and `|silu(g) u| <= |g| |u|`. Gemma's gated GELU has the same bound: a norm of the same
/// kind before it, and `|gelu(g)| <= |g|`.
pub(super) fn ff_scales(enc: &Encoder) -> Result<Vec<f32>, VisionError> {
    let part = |il: usize, s: &str| -> Result<_, VisionError> {
        let t = weight(&enc.weights, &format!("v.blk.{il}.{s}.weight"))?;
        Ok((t.ty(), t.bytes()))
    };
    let mut out = Vec::with_capacity(enc.cfg.n_layer);
    // A few blocks at a time, a thread each: a block's two matrices are 100 MB in F32.
    while out.len() < enc.cfg.n_layer {
        let blocks = out.len()..enc.cfg.n_layer.min(out.len() + 8);
        let parts = blocks
            .map(|il| Ok([part(il, "ln2")?, part(il, "ffn_gate")?, part(il, "ffn_up")?]))
            .collect::<Result<Vec<_>, VisionError>>()?;
        std::thread::scope(|s| {
            let at_work: Vec<_> = parts
                .iter()
                .map(|p| {
                    s.spawn(move || {
                        let [ln, gate, up] = p.each_ref().map(|(ty, b)| widen(*ty, b));
                        // A matrix of another type is not multiplied in F16, and the GPU tower
                        // refuses it.
                        match (ln, gate, up) {
                            (Some(ln), Some(gate), Some(up)) => ff_scale(&ln, &gate, &up),
                            _ => 1.0,
                        }
                    })
                })
                .collect();
            out.extend(at_work.into_iter().map(|t| t.join().expect("no panic")));
        });
    }
    Ok(out)
}

/// [`ff_scales`] of one block: its norm's weights, the gate's and the up's rows.
fn ff_scale(ln: &[f32], gate: &[f32], up: &[f32]) -> f32 {
    let e = ln.len().max(1);
    let square = |row: &[f32]| -> f32 { row.iter().zip(ln).map(|(w, l)| (w * l) * (w * l)).sum() };
    let most = gate
        .chunks(e)
        .zip(up.chunks(e))
        .map(|(g, u)| square(g).sqrt() * square(u).sqrt())
        .fold(0f32, f32::max);
    // 1% for the roundings on the way.
    let most = most * e as f32 * 1.01;
    let mut s = 1.0;
    while most.is_finite() && most / s > F16_MAX {
        s *= 2.0;
    }
    s
}

/// A tensor's values as F32; `None` for a type other than F32, F16 and BF16.
fn widen(ty: crate::ggml::ffi::ggml_type, b: &[u8]) -> Option<Vec<f32>> {
    let half = |c: &[u8]| u16::from_le_bytes([c[0], c[1]]);
    Some(match ty {
        types::F32 => (b.chunks_exact(4))
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        types::F16 => (b.chunks_exact(2)).map(|c| f16_to_f32(half(c))).collect(),
        types::BF16 => (b.chunks_exact(2))
            .map(|c| f32::from_bits(u32::from(half(c)) << 16))
            .collect(),
        _ => return None,
    })
}

/// [`encode`], and with `taps` each stage's rows as well (tests: where the GPU tower parts from
/// this one): `patches`, `blk.N.attn` (the residual after block N's attention), `blk.N` (after
/// its MLP), all in merge order, then per block of patches `merger`, `gelu` and `out` (before the
/// row breaks).
pub(super) fn encode_tapped(
    enc: &mut Encoder,
    p: &Preprocessed,
    taps: Option<&mut Vec<(String, Vec<f32>)>>,
) -> Result<ImageEmbedding, VisionError> {
    let c = enc.cfg.clone();
    let (px, py) = (p.grid_w as usize, p.grid_h as usize);
    if px % c.merge != 0 || py % c.merge != 0 || px == 0 || py == 0 {
        return Err(VisionError::Dimensions);
    }
    let n = px * py;
    let n_pos = n as i64;
    let (n_embd, d_head, n_head) = (c.n_embd as i64, c.d_head() as i64, c.n_head as i64);
    let size = NODES_EXTRA + NODES_PER_LAYER * c.n_layer;
    let ctx = Context::new(size, size);
    let mut graph = ctx.new_graph(size);
    let raw = ctx
        .new_tensor(types::F32, &[p.width as i64, p.height as i64, 3, 1])
        .named("inp_raw")
        .as_input();
    let [pos_h, pos_w] =
        ["pos_h", "pos_w"].map(|name| ctx.new_tensor(types::I32, &[n_pos]).named(name).as_input());
    let weights = &enc.weights;
    let w = |name: &str| weight(weights, name);
    let ps = c.patch_size as i32;
    // Stage rows to read back (`taps`): copies kept as outputs, so nothing reuses them.
    let tapping = taps.is_some();
    let mut marks = Vec::new();
    let mut mark = |name: String, t| {
        if tapping {
            marks.push((name, ctx.cont(t).as_output()));
        }
    };
    let rms = |t, name: &str| -> Result<Tensor<'_>, VisionError> {
        Ok(ctx.mul(ctx.rms_norm(t, c.eps), w(name)?))
    };

    let inp = ctx.conv_2d(w("v.patch_embd.weight")?, raw, [ps, ps], [0, 0], [1, 1]);
    let inp = merge_order(
        &ctx,
        ctx.permute(inp, [1, 2, 0, 3]),
        n_embd,
        px as i64,
        py as i64,
    );
    let mut x = rms(inp, "v.pre_ln.weight")?;
    mark("patches".into(), x);

    // The first half of a head by the row, the second by the column.
    let half = (d_head / 2) as i32;
    let rope = |t| {
        let t = ctx.rope_ext(t, pos_h, None, half, 0, 0, ROPE_THETA, 1.0);
        let scale = column_scale(d_head as usize);
        ctx.rope_offset(
            ctx.rope_ext(t, pos_w, None, half, 0, 0, ROPE_THETA, scale),
            half,
        )
    };
    let kq_scale = 1.0 / (d_head as f32).sqrt();
    for il in 0..c.n_layer {
        let t = |s: &str| format!("v.blk.{il}.{s}.weight");
        let cur = rms(x, &t("ln1"))?;
        let heads = |m: &str| -> Result<Tensor<'_>, VisionError> {
            Ok(ctx.reshape_3d(ctx.mul_mat(w(&t(m))?, cur), d_head, n_head, n_pos))
        };
        let (q, k, v) = (
            rope(heads("attn_q")?),
            rope(heads("attn_k")?),
            heads("attn_v")?,
        );
        graph.expand(q);
        graph.expand(k);
        graph.expand(v);
        let q = ctx.permute(q, [0, 2, 1, 3]);
        let k = ctx.permute(k, [0, 2, 1, 3]);
        let v = ctx.cont(ctx.permute(v, [1, 2, 0, 3]));
        let kq = ctx.soft_max_scaled(ctx.mul_mat(k, q), kq_scale);
        let kqv = ctx.permute(ctx.mul_mat(v, kq), [0, 2, 1, 3]);
        let attn = ctx.cont_2d(kqv, n_embd, n_pos);
        x = ctx.add(ctx.mul_mat(w(&t("attn_out"))?, attn), x);
        mark(format!("blk.{il}.attn"), x);
        let cur = rms(x, &t("ln2"))?;
        let up = ctx.mul_mat(w(&t("ffn_up"))?, cur);
        let gate = ctx.mul_mat(w(&t("ffn_gate"))?, cur);
        let cur = ctx.swiglu_split(gate, up);
        let (down, s) = (w(&t("ffn_down"))?, enc.ff_scale[il]);
        let cur = if s == 1.0 {
            ctx.mul_mat(down, cur)
        } else {
            ctx.scale(ctx.mul_mat(down, ctx.scale(cur, 1.0 / s)), s)
        };
        x = ctx.add(x, cur);
        mark(format!("blk.{il}"), x);
    }

    // The merger: [n_embd, 4, n / 4] unfolded to [4 n_embd, n / 4], the four patches' values
    // side by side.
    let x = rms(x, "mm.input_norm.weight")?;
    let n_tok = n_pos / 4;
    let t = ctx.reshape_3d(x, n_embd, 4, n_tok);
    let t = ctx.cont(ctx.permute(t, [1, 0, 2, 3]));
    let t = ctx.reshape_2d(t, 4 * n_embd, n_tok);
    let t = ctx.mul_mat(w("mm.patch_merger.weight")?, t);
    mark("merger".into(), t);
    let linear = |name: &str, t| -> Result<Tensor<'_>, VisionError> {
        let y = ctx.mul_mat(w(&format!("{name}.weight"))?, t);
        Ok(match weights.get(&format!("{name}.bias")) {
            Some(b) => ctx.add(y, b),
            None => y,
        })
    };
    let t = ctx.gelu(linear("mm.1", t)?);
    mark("gelu".into(), t);
    for &(_, t) in &marks {
        graph.expand(t);
    }
    let out = linear("mm.2", t)?.as_output();
    graph.expand(out);

    let allocator = enc
        .alloc
        .take()
        .unwrap_or_else(|| ComputeAllocator::new(enc.backend.buffer_type()));
    ctx.alloc_graph(&graph, allocator)
        .map_err(|e| VisionError::Compute(e.to_string()))?;
    raw.set_f32(&p.pixels);
    let positions = patch_positions(px, py);
    pos_h.set_i32(&positions[..n]);
    pos_w.set_i32(&positions[n..2 * n]);
    enc.backend
        .compute(&graph)
        .map_err(|e| VisionError::Compute(e.to_string()))?;
    let data = out.to_f32();
    let stages: Vec<_> = marks
        .into_iter()
        .map(|(name, t)| (name, t.to_f32()))
        .collect();
    enc.alloc = ctx.into_allocator();
    let (nx, ny) = (px / 2, py / 2);
    let embedding = ImageEmbedding {
        nx: rows(nx, ny),
        ny: 1,
        n_embd: c.n_out,
        data: with_breaks(&data, nx, &break_row(enc)?),
    };
    if let Some(taps) = taps {
        taps.extend(stages);
        taps.push(("out".into(), data));
    }
    Ok(embedding)
}

/// The `[IMG_BREAK]` row's values.
pub(super) fn break_row(enc: &Encoder) -> Result<Vec<f32>, VisionError> {
    let t = enc.weight(BREAK)?;
    if t.ty() != types::F32 {
        return Err(VisionError::Unsupported(format!("`{BREAK}`: not F32")));
    }
    Ok(t.to_f32())
}

#[cfg(test)]
pub(crate) mod tests;
