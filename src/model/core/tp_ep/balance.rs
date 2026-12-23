//! `--tp-moe-ep-balance` (#1456): every rank holds all routed experts, and each step shares out
//! the experts it uses.
//!
//! With the experts split by id ([`super`]), a layer's all-reduce waits for the rank that drew
//! more of the step's experts: at 8 rows a step uses some 50 experts of 512 and the split by id
//! gives one rank 28 where 25 would be even. Here each rank ranks the step's experts alike (the
//! router and its input are the same bits on every rank): most pairs first, then the lower id,
//! dealt out back and forth (0, 1, 1, 0, 0, ...). The ranks' counts of used experts differ by
//! one at most, and so nearly do their pairs, at decode and in prompt steps. The memory for it
//! is the other ranks' experts (34 GB on two DGX Sparks with Qwen3.8-Flash-Next NVFP4).
//!
//! The partial sums hold other terms than with the split by id, so the output may differ in
//! bits from it (as the split by id's does from the split of rows).

#[cfg(test)]
mod tests;

use crate::ggml::{Context, ExternalOp, Tensor, external_params, ffi, types};

/// The most experts per layer the kernel counts (its shared memory).
pub(crate) const MAX_EXPERTS: i64 = 1024;

/// Router ids `src[0]` (I32 `[n_used, n]`) and weights `src[1]` (F32, the same shape), both of
/// any strides, and the step's row map `src[2]` (I32 `[n]`) if it has padding rows: I32
/// `[n_used * n, 2]`, first the ids of this rank's pairs (-1 for the others'), then the weights
/// (F32 bits, 0 for the others'). Params: rank, ranks, experts.
static EP_BALANCE: ExternalOp = ExternalOp {
    name: "ep_balance",
    cpu: cpu_ep_balance,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda::launch),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// This rank's pairs of a step: `selected` with -1 for the other ranks' pairs and `w` with 0
/// for them, both `[n_used, n]` contiguous. `rows`: the step's row map
/// ([`super::super::pad_rows::map`]), whose padding rows' pairs do not count.
pub(crate) fn share<'a>(
    ctx: &'a Context,
    selected: Tensor<'a>,
    w: Tensor<'a>,
    rows: Option<Tensor<'a>>,
    n_expert: usize,
    (rank, ranks): (usize, usize),
) -> (Tensor<'a>, Tensor<'a>) {
    let [used, n, _, _] = selected.ne();
    assert_eq!(&w.ne()[..2], &[used, n], "ep_balance: a weight per id");
    assert!(
        n_expert as i64 <= MAX_EXPERTS && rank < ranks,
        "ep_balance: {n_expert} experts, rank {rank} of {ranks}"
    );
    let mut srcs = vec![selected, w];
    srcs.extend(rows);
    let node = ctx.external_with(
        &EP_BALANCE,
        types::I32,
        [used * n, 2, 1, 1],
        &srcs,
        &[rank as i32, ranks as i32, n_expert as i32],
    );
    let ids = ctx.reshape_2d(ctx.view_1d(node, used * n, 0), used, n);
    let at = (used * n) as usize * 4;
    let w = ctx.reinterpret(ctx.view_1d(node, used * n, at), types::F32, [used, n, 1, 1]);
    (ids, w)
}

/// The rank of every expert for a step whose expert `e` has `count[e]` pairs: the used ones
/// most pairs first, then by id, dealt out back and forth; the unused ones by id.
pub(crate) fn owners(count: &[u32], ranks: usize) -> Vec<usize> {
    let mut used: Vec<usize> = (0..count.len()).filter(|&e| count[e] > 0).collect();
    used.sort_by_key(|&e| (std::cmp::Reverse(count[e]), e));
    let mut own: Vec<usize> = (0..count.len()).map(|e| e % ranks).collect();
    for (place, &e) in used.iter().enumerate() {
        let r = place % ranks;
        own[e] = if (place / ranks) % 2 == 1 {
            ranks - 1 - r
        } else {
            r
        };
    }
    own
}

/// Element `(i0, i1)` of `t`, 4 bytes wide.
///
/// # Safety
/// `t` is a host tensor of 4-byte elements and holds the element.
unsafe fn at<T: Copy>(t: &ffi::ggml_tensor, i0: usize, i1: usize) -> T {
    // SAFETY: the caller's.
    unsafe { *((t.data as *const u8).add(i0 * t.nb[0] + i1 * t.nb[1]) as *const T) }
}

unsafe fn cpu_ep_balance(dst: &ffi::ggml_tensor, ith: usize, _nth: usize) {
    if ith != 0 {
        return;
    }
    let p = external_params(dst);
    let (rank, ranks, n_expert) = (p[0] as usize, p[1] as usize, p[2] as usize);
    // SAFETY: a node made by `share`, host tensors.
    unsafe {
        let (ids, w) = (&*dst.src[0], &*dst.src[1]);
        let (used, n) = (ids.ne[0] as usize, ids.ne[1] as usize);
        let real = |t: usize| dst.src[2].is_null() || at::<i32>(&*dst.src[2], t, 0) == t as i32;
        let expert = |j: usize, t: usize| {
            usize::try_from(at::<i32>(ids, j, t))
                .ok()
                .filter(|&e| e < n_expert)
        };
        let mut count = vec![0u32; n_expert];
        for t in (0..n).filter(|&t| real(t)) {
            for e in (0..used).filter_map(|j| expert(j, t)) {
                count[e] += 1;
            }
        }
        let own = owners(&count, ranks);
        let out = std::slice::from_raw_parts_mut(dst.data as *mut u32, 2 * used * n);
        let (out_ids, out_w) = out.split_at_mut(used * n);
        for t in 0..n {
            for j in 0..used {
                let mine = expert(j, t).filter(|&e| own[e] == rank);
                out_ids[t * used + j] = mine.map_or(-1, |e| e as i32) as u32;
                out_w[t * used + j] = mine.map_or(0.0, |_| at::<f32>(w, j, t)).to_bits();
            }
        }
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    use std::os::raw::c_void;

    use super::{external_params, ffi};

    /// Threads of the kernel's CTA.
    const THREADS: u32 = 512;

    /// `legion_ep_balance` of `src/cuda/ep_balance.cu`.
    #[repr(C)]
    struct Args {
        ids: *const i32,
        ids_s0: i64,
        ids_s1: i64,
        w: *const f32,
        w_s0: i64,
        w_s1: i64,
        rows: *const i32,
        out_ids: *mut i32,
        out_w: *mut f32,
        n_used: i32,
        n: i32,
        n_expert: i32,
        rank: i32,
        ranks: i32,
    }

    /// `dim3`.
    #[repr(C)]
    struct Dim3 {
        x: u32,
        y: u32,
        z: u32,
    }

    unsafe extern "C" {
        /// The kernel's host stub.
        static legion_ep_balance_kernel: *const c_void;
        fn cudaLaunchKernel(
            func: *const c_void,
            grid: Dim3,
            block: Dim3,
            args: *mut *mut c_void,
            shared: usize,
            stream: *mut c_void,
        ) -> i32;
    }

    pub(super) unsafe fn launch(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
        let q = external_params(dst);
        // SAFETY: a node made by `share`, device tensors of the stream's device.
        unsafe {
            let (ids, w) = (&*dst.src[0], &*dst.src[1]);
            let pairs = (ids.ne[0] * ids.ne[1]) as usize;
            let mut p = Args {
                ids: ids.data as *const i32,
                ids_s0: (ids.nb[0] / 4) as i64,
                ids_s1: (ids.nb[1] / 4) as i64,
                w: w.data as *const f32,
                w_s0: (w.nb[0] / 4) as i64,
                w_s1: (w.nb[1] / 4) as i64,
                rows: if dst.src[2].is_null() {
                    std::ptr::null()
                } else {
                    (*dst.src[2]).data as *const i32
                },
                out_ids: dst.data as *mut i32,
                out_w: (dst.data as *mut f32).add(pairs),
                n_used: ids.ne[0] as i32,
                n: ids.ne[1] as i32,
                n_expert: q[2],
                rank: q[0],
                ranks: q[1],
            };
            let one = |x| Dim3 { x, y: 1, z: 1 };
            let mut args = [(&raw mut p).cast::<c_void>()];
            match cudaLaunchKernel(
                legion_ep_balance_kernel,
                one(1),
                one(THREADS),
                args.as_mut_ptr(),
                0,
                stream,
            ) {
                0 => Ok(()),
                e => Err(format!("ep_balance: CUDA error {e}")),
            }
        }
    }
}
