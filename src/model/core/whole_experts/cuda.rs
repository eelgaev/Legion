//! The op's host side on CUDA: the choices read once, the plan, the launches of
//! `src/cuda/whole_experts.cu`'s kernels and two cuBLAS products per expert and chunk of pairs.

use std::os::raw::{c_int, c_void};

use super::{CHUNK, Operands, plan, scratch};
use crate::model::core::mmid_group::cuda::{
    Dim3, MEMCPY_D2H, MEMCPY_H2D, copy_async, current_device, gemm_f16, launch_kernel, state, sync,
};

const K_GATHER: usize = 0;
const K_DEQUANT: usize = 1;
const K_ACT: usize = 2;
const K_SUM: usize = 3;

unsafe extern "C" {
    static legion_whole_experts_kernels: [*const c_void; 4];
}

/// Threads of every kernel's blocks.
const THREADS: usize = 256;

fn arg<T>(v: &mut T) -> *mut c_void {
    (v as *mut T).cast()
}

/// Launches kernel `k` over a grid of `x` by `y` blocks (`y` at most 65,535, CUDA's bound; `x` may
/// be more).
fn launch(
    k: usize,
    x: usize,
    y: usize,
    args: &mut [*mut c_void],
    stream: *mut c_void,
) -> Result<(), String> {
    let dim = |x: usize, y: usize| Dim3 {
        x: x as u32,
        y: y as u32,
        z: 1,
    };
    // SAFETY: a kernel of the table with the arguments it takes, device memory of the stream's
    // device.
    unsafe {
        launch_kernel(
            legion_whole_experts_kernels[k],
            dim(x, y),
            dim(THREADS, 1),
            args,
            stream,
        )
    }
}

/// # Safety
/// `o` is a node made by [`super::sum`] on a GPU (its scratch behind the result) whose tensors are
/// memory of the current device, the stream's.
pub(super) unsafe fn run(o: &Operands, stream: *mut c_void) -> Result<(), String> {
    let (n_ids, n_map) = (o.used * o.n, 2 * o.n_expert);
    let st = state(current_device()?, stream)?;
    let mut st = st.lock().unwrap_or_else(|e| e.into_inner());

    // The choices and the halves' places. Both copies land before the plan's copy of this op
    // reuses the buffer; the sync also ends the last op's plan copy.
    let bytes = (n_ids + n_map).max(2 * n_ids) * 4;
    if !st.holds(bytes) {
        sync(stream)?;
    }
    let host = st.host(bytes)? as *mut i32;
    // SAFETY: the tensors' bytes into the pinned buffer, then the stream drained.
    let p = unsafe {
        copy_async(host.cast(), o.ids.cast(), n_ids * 4, MEMCPY_D2H, stream)?;
        copy_async(
            host.add(n_ids).cast(),
            o.map.cast(),
            n_map * 4,
            MEMCPY_D2H,
            stream,
        )?;
        sync(stream)?;
        let ids = std::slice::from_raw_parts(host, n_ids);
        let map = std::slice::from_raw_parts(host.add(n_ids), n_map);
        plan(ids, map).ok_or("whole_experts: a choice is no expert")?
    };

    let (width, rows) = (o.width, 2 * o.half);
    let sc = scratch(n_ids, width, rows);
    // SAFETY: the scratch lies behind the result in the node's memory (`super::sum`).
    let base = unsafe { (o.out as *mut u8).add((width * o.n * 4).next_multiple_of(256)) };
    // SAFETY: offsets within the scratch.
    let at = |off: usize| unsafe { base.add(off) };
    let n_pairs = p.pairs.len();
    // SAFETY: the stream is idle, so nothing reads the pinned buffer; the copy is ordered before
    // the kernels.
    unsafe {
        std::ptr::copy_nonoverlapping(p.pairs.as_ptr(), host, n_pairs);
        std::ptr::copy_nonoverlapping(p.place.as_ptr(), host.add(n_pairs), n_ids);
        copy_async(
            at(sc.plan).cast(),
            host.cast(),
            (n_pairs + n_ids) * 4,
            MEMCPY_H2D,
            stream,
        )?;
    }
    let mut pairs = at(sc.plan) as *const i32;
    let mut place = at(sc.plan + n_pairs * 4) as *const i32;
    let (mut w_i, mut used_i) = (width as c_int, o.used as c_int);

    if n_pairs > 0 {
        let (mut x, mut x16) = (o.x, at(sc.x));
        launch(
            K_GATHER,
            n_pairs,
            width.div_ceil(THREADS),
            &mut [
                arg(&mut x),
                arg(&mut x16),
                arg(&mut pairs),
                arg(&mut w_i),
                arg(&mut used_i),
            ],
            stream,
        )?;
    }
    let blas = st.cublas(stream)?;
    // One half's MXFP4 rows into the F16 matrix at `to`, rows `ld` values apart.
    let dequant = |src: *const u8, to: usize, n_rows: usize, cols: usize, ld: usize| {
        let (mut src, mut to) = (src, at(sc.w + to * 2));
        let (mut r, mut c, mut l) = (n_rows as c_int, cols as c_int, ld as c_int);
        launch(
            K_DEQUANT,
            (n_rows * cols).div_ceil(8 * THREADS),
            1,
            &mut [
                arg(&mut src),
                arg(&mut to),
                arg(&mut r),
                arg(&mut c),
                arg(&mut l),
            ],
            stream,
        )
    };
    // SAFETY: an expert's half in its stack.
    let half =
        |stack: *const u8, id: i32, k: usize| unsafe { stack.add(id as usize * o.half_bytes[k]) };
    for (ids, range) in &p.experts {
        for from in range.clone().step_by(CHUNK) {
            let c = CHUNK.min(range.end - from);
            // up: `[rows][width]`, the second half's rows after the first's.
            for h in 0..2 {
                let src = half(o.up[h], ids[h], 0);
                dequant(src, h * o.half * width, o.half, width, width)?;
            }
            // SAFETY: the scratch's parts, sized for these products.
            unsafe {
                gemm_f16(
                    blas,
                    (rows, c, width),
                    at(sc.w),
                    at(sc.x + from * width * 2),
                    at(sc.h32).cast(),
                )?;
            }
            let (mut h32, mut h16) = (at(sc.h32) as *const f32, at(sc.h16));
            let mut n = (c * rows) as i64;
            let (mut inv, mut clamp) = (1.0 / o.clamp, o.clamp);
            launch(
                K_ACT,
                (c * rows).div_ceil(THREADS),
                1,
                &mut [
                    arg(&mut h32),
                    arg(&mut h16),
                    arg(&mut n),
                    arg(&mut inv),
                    arg(&mut clamp),
                ],
                stream,
            )?;
            // down: `[width][rows]`, the second half's columns after the first's.
            for h in 0..2 {
                let src = half(o.down[h], ids[h], 1);
                dequant(src, h * o.half, width, o.half, rows)?;
            }
            // SAFETY: as above.
            unsafe {
                gemm_f16(
                    blas,
                    (width, c, rows),
                    at(sc.w),
                    at(sc.h16),
                    at(sc.out + from * width * 4).cast(),
                )?;
            }
        }
    }
    let (mut out, mut weights, mut dst) = (at(sc.out) as *const f32, o.w, o.out);
    launch(
        K_SUM,
        o.n,
        width.div_ceil(THREADS),
        &mut [
            arg(&mut out),
            arg(&mut weights),
            arg(&mut place),
            arg(&mut dst),
            arg(&mut w_i),
            arg(&mut used_i),
        ],
        stream,
    )
}
