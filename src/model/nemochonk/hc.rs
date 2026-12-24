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
//! allow, so a graph change can move greedy text; see `ops::set_router`). The normed reads
//! also write their Q8_1 blocks for the matvecs after them ([`update`]'s `quant`). The CPU
//! implementation is a plain reference.

#[cfg(feature = "cuda")]
use std::os::raw::c_void;
use std::sync::atomic::{AtomicBool, Ordering};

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

/// Most tokens of a step the op takes (the token counts whose cuBLAS order was measured).
pub const MAX_TOKENS: i64 = 16;

/// Most values (`e · n`) of a read that cuBLAS forms with its GEMV kernel on a V100 (two
/// products added unfused, then the third); longer reads are an FMA chain. Measured with
/// CUDA 12.4 (the CUDA tests): 2048 x 4 and 1024 x 8 are GEMV, 1024 x 9 and 3072 x 3 are not.
/// The step's token count alone does not decide it: 2048 x 3 is GEMV, 3072 x 3 is not.
const GEMV_READ: i64 = 8192;

/// Widest hidden state the kernel takes (4 columns per thread of 1024).
const MAX_WIDTH: i64 = 4096;

static ON: AtomicBool = AtomicBool::new(true);

/// Whether graphs built from now on take the op (`legion serve --no-nc-hc`: `false`).
pub fn set_on(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// Whether a step of `n` tokens with hidden states of `e` takes the op: graphs that run on
/// CUDA ([`crate::model::cluster_select::set_cuda`]) on a V100, where cuBLAS's sum orders the
/// kernel follows were measured (another GPU's cuBLAS may add the three products otherwise).
pub fn takes(e: i64, n: i64) -> bool {
    crate::model::cluster_select::on_cuda()
        && crate::model::dense_mv::compute_capability() == Some(70)
        && ON.load(Ordering::Relaxed)
        && (1..=MAX_TOKENS).contains(&n)
        && e <= MAX_WIDTH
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
    fused_read: i32,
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
            // cuBLAS's GEMV (reads of up to GEMV_READ values) adds unfused, its other kernels
            // in an FMA chain.
            fused_read: i32::from(e * n > GEMV_READ),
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
