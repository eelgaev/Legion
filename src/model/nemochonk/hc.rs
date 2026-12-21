//! NemoChonk's hyper-connection stream update and the stream reads after it in one external op
//! ([`crate::ggml::ExternalOp`], the kernel in `src/cuda/nc_hc.cu`) for steps of up to
//! [`MAX_TOKENS`] tokens on CUDA: `streams' = mix · streams + w ⊗ out`, then up to two reads
//! `rw · streams'`, each RMS-normed and times its norm weight (or not normed). ggml runs that as
//! three nodes per update (two cuBLAS matmuls and an add) and two per read (a cuBLAS matmul and
//! its fused RMS norm), each a launch of a few microseconds at decode.
//!
//! Opt-in (`legion serve --nc-hc`): the kernel adds the products of the K = 3 matmuls in the
//! order cuBLAS was measured to on a V100 (CUDA 12.4: an FMA chain, but a read of 1 or 2 tokens
//! as two products added, then the third) and norms as ggml's `rms_norm_f32` does, yet greedy
//! text still leaves ggml's after a few hundred tokens in some chats (a last-bit difference not
//! found yet), so the default keeps ggml's nodes. The CPU implementation is a plain reference.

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

/// Widest hidden state the kernel takes (4 columns per thread of 1024).
const MAX_WIDTH: i64 = 4096;

static ON: AtomicBool = AtomicBool::new(false);

/// `legion serve --nc-hc`: graphs built from now on take the op (`true`).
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
/// streams (`[3, e · n]`) and each read `[e, n]`, views of one result.
pub fn update<'a>(
    ctx: &'a Context,
    streams: Tensor<'a>,
    mix: Tensor<'a>,
    w: Tensor<'a>,
    out: Tensor<'a>,
    reads: &[Read<'a>],
    eps: f32,
) -> (Tensor<'a>, Vec<Tensor<'a>>) {
    assert!(reads.len() <= 2, "nc_hc: at most two reads");
    let [e, n, ..] = out.ne();
    let mut srcs = vec![streams, mix, w, out];
    let mut params = vec![reads.len() as i32, eps.to_bits() as i32];
    for r in reads {
        srcs.push(r.w);
        params.push(i32::from(r.norm.is_some()));
        if let Some(norm) = r.norm {
            srcs.push(norm);
        }
    }
    let total = (3 + reads.len() as i64) * e * n;
    let res = ctx.external_with(&HC, types::F32, [total, 1, 1, 1], &srcs, &params);
    let streams = ctx.view_2d(res, [3, e * n], 12, 0);
    let reads = (0..reads.len())
        .map(|r| ctx.view_2d(res, [e, n], e as usize * 4, (3 + r) * (e * n) as usize * 4))
        .collect();
    (streams, reads)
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
            dst: dst.data as *mut f32,
            out_ld: out.nb[1] as i64 / 4,
            e: e as i32,
            n: n as i32,
            reads: reads.len() as i32,
            // cuBLAS's GEMV (1-2 tokens) adds unfused, its other kernels in an FMA chain.
            fused_read: i32::from(n > 2),
            eps,
        };
        for (r, (rw, norm)) in reads.iter().enumerate() {
            p.rw[r] = rw.data as *const f32;
            p.norm[r] = norm.map_or(std::ptr::null(), |t| t.data as *const f32);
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
