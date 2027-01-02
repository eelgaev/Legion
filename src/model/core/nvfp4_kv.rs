//! An NVFP4 KV cache (`--cache-type-k nvfp4 --cache-type-v nvfp4`, #1516): E2M1 values, 16 to a
//! group with one UE4M3 scale, as ggml lays them out (36 bytes per 64 values, q4_0's size). The
//! format is NVIDIA's; an FP4 KV cache was tried first in SGLang and vLLM (no code of theirs
//! here), with a group's largest magnitude / 6 as its scale. Legion takes, of the scale codes around
//! that one, the one of least squared error ([`encode_group`]).
//!
//! The sparse attention's prompt kernel on compute capability 12.x multiplies the keys as they are
//! stored (`attn_gw_kernel`, `src/cuda/sm80/qsa_attn_gb10.cuh`), where a q4_0 cache's blocks are
//! turned into F16 values first. No other kernel reads the type, so [`check`] refuses it elsewhere.
//! ggml's CUDA `set_rows` does not write it: [`write`] does (`src/cuda/kv_nvfp4.cu`).

use crate::ggml::{Context, ExternalOp, Graph, Tensor, ffi, types};
#[cfg(feature = "cuda")]
use std::os::raw::c_void;

use super::{KvType, KvTypes};

/// Values and bytes of a block.
const BLOCK: usize = 64;
const BLOCK_BYTES: usize = 36;
/// The scale codes tried: this many above that of max / 6 (a factor of 2: the largest value on 3
/// instead of 6), and all in all (3 below it clip the largest value). On normal values the best
/// code is among them, and the squared error 11% below q4_0's, 27% below max / 6's.
const UP: i32 = 8;
const TRIES: i32 = 12;

static WRITE: ExternalOp = ExternalOp {
    name: "kv_nvfp4_write",
    cpu: cpu_write,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_write),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// The startup checks of a cache of `types` with an nvfp4 half: K and V both, a model whose
/// attention layers are all sparse with heads of 256 (`sparse`: [`super::Arch::reads_cache`]
/// takes them), read in place (not `gather`), one GPU per layer (`tp`), and a GPU with the FP4
/// products (`gpu_ok`; `None`: the CPU, which reads every type).
pub fn check(
    hp: &super::Hparams,
    types: KvTypes,
    sparse: bool,
    gather: bool,
    tp: usize,
    gpu_ok: Option<bool>,
) -> Result<(), String> {
    if types.k != KvType::Nvfp4 && types.v != KvType::Nvfp4 {
        return Ok(());
    }
    let refuse = |why: &str| {
        Err(format!(
            "--cache-type-k / --cache-type-v nvfp4: {why}; q4_0 is the same size"
        ))
    };
    if types.k != types.v {
        return refuse("K and V both, or neither");
    }
    if !sparse {
        return refuse(&format!(
            "only qwen4exp's sparse attention kernels read it, and not every attention step of {} \
             models runs on them",
            hp.arch.name()
        ));
    }
    if hp.head_dim != 256 {
        return refuse(&format!(
            "the sparse attention kernels read it at head size 256, and this model's is {}",
            hp.head_dim
        ));
    }
    if gather {
        return refuse("--attention gather does not read it");
    }
    if tp > 1 {
        return refuse("not with --tp");
    }
    if gpu_ok == Some(false) {
        return refuse(
            "needs a GPU of compute capability 12.x (DGX Spark, RTX 50) and a build for it",
        );
    }
    Ok(())
}

/// Adds to `graph` the write of `x` (F32 `[row, n]`) to cells `cells` (I32 `[n]`) of the cache
/// `cache` (NVFP4 `[row, cells]`), in place of `set_rows`. Negative cells are skipped.
pub fn write<'a>(
    ctx: &'a Context,
    graph: &mut Graph<'a>,
    cache: Tensor<'a>,
    x: Tensor<'a>,
    cells: Tensor<'a>,
) {
    assert_eq!(cache.ty(), types::NVFP4, "kv_nvfp4_write: the cache's type");
    assert_eq!(x.ty(), types::F32, "kv_nvfp4_write: F32 rows");
    assert_eq!(cache.ne()[0], x.ne()[0], "kv_nvfp4_write: row lengths");
    graph.expand(ctx.external(&WRITE, types::F32, [1, 1, 1, 1], &[cache, x, cells]));
}

/// The UE4M3 code nearest to `x` >= 0 (ties to even, at most 448).
fn ue4m3(x: f32) -> i32 {
    let x = x.min(448.0);
    if x < 1.0 / 64.0 {
        return (x * 512.0).round_ties_even() as i32;
    }
    let u = x.to_bits();
    ((u + 0x7_ffff + ((u >> 20) & 1)) >> 20) as i32 - 960
}

/// A UE4M3 code's value.
fn ue4m3_value(c: i32) -> f32 {
    if c < 8 {
        c as f32 / 512.0
    } else {
        f32::from_bits(((c + 960) as u32) << 20)
    }
}

/// The E2M1 magnitudes.
const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// The code of the magnitude nearest to `q` >= 0 (ties to the even code).
fn e2m1(q: f32) -> u8 {
    let q = q.min(6.0);
    if q < 2.0 {
        (q * 2.0).round_ties_even() as u8
    } else if q < 4.0 {
        q.round_ties_even() as u8 + 2
    } else {
        (q * 0.5).round_ties_even() as u8 + 4
    }
}

/// A warp's butterfly sum of 16 lanes (the kernel's order of additions).
fn butterfly(mut e: [f32; 16]) -> f32 {
    for o in [8, 4, 2, 1] {
        let was = e;
        for (i, x) in e.iter_mut().enumerate() {
            *x = was[i] + was[i ^ o];
        }
    }
    e[0]
}

/// A group's scale code and value codes: of [`TRIES`] UE4M3 codes from [`UP`] above that of its
/// largest magnitude / 6 down, the first of least squared error.
pub fn encode_group(x: &[f32; 16]) -> (u8, [u8; 16]) {
    let m = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let c0 = ue4m3(m * (1.0 / 6.0));
    let (mut best, mut least, mut codes) = (0, f32::INFINITY, [0u8; 16]);
    for c in (0..TRIES).map(|k| c0 + UP - k) {
        if !(1..=126).contains(&c) {
            continue;
        }
        let s = ue4m3_value(c);
        let q = x.map(|v| e2m1(v.abs() / s));
        let e = butterfly(std::array::from_fn(|i| {
            let d = x[i].abs() - E2M1[q[i] as usize] * s;
            d * d
        }));
        if e < least {
            (best, least, codes) = (c as u8, e, q);
        }
    }
    for (q, v) in codes.iter_mut().zip(x) {
        *q |= u8::from(v.is_sign_negative()) << 3;
    }
    (best, codes)
}

/// A row (whole blocks of 64 values) as the cache stores it.
pub fn encode_row(x: &[f32], out: &mut [u8]) {
    for (x, out) in x.chunks_exact(BLOCK).zip(out.chunks_exact_mut(BLOCK_BYTES)) {
        for (g, x) in x.as_chunks::<16>().0.iter().enumerate() {
            let (s, q) = encode_group(x);
            out[g] = s;
            for j in 0..8 {
                out[4 + 8 * g + j] = q[j] | q[j + 8] << 4;
            }
        }
    }
}

unsafe fn cpu_write(dst: &ffi::ggml_tensor, ith: usize, nth: usize) {
    // SAFETY: a node made by `write`, host tensors.
    unsafe {
        let (cache, x, cells) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
        let row = x.ne[0] as usize;
        for t in (ith..cells.ne[0] as usize).step_by(nth) {
            let cell = *(cells.data as *const i32).add(t);
            if cell < 0 {
                continue;
            }
            let x = (x.data as *const u8).add(t * x.nb[1]) as *const f32;
            let out = (cache.data as *mut u8).add(cell as usize * cache.nb[1]);
            encode_row(
                std::slice::from_raw_parts(x, row),
                std::slice::from_raw_parts_mut(out, row / BLOCK * BLOCK_BYTES),
            );
        }
    }
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn legion_kv_nvfp4_write(
        x: *const f32,
        x_nb1: i64,
        cells: *const i32,
        n: i32,
        row: i32,
        cache: *mut u8,
        nb1: i64,
        stream: *mut c_void,
    ) -> i32;
}

#[cfg(feature = "cuda")]
unsafe fn cuda_write(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `write`, device tensors.
    let rc = unsafe {
        let (cache, x, cells) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
        legion_kv_nvfp4_write(
            x.data as *const f32,
            x.nb[1] as i64,
            cells.data as *const i32,
            cells.ne[0] as i32,
            x.ne[0] as i32,
            cache.data as *mut u8,
            cache.nb[1] as i64,
            stream,
        )
    };
    match rc {
        0 => Ok(()),
        1 => Err("kv_nvfp4_write: unsupported shape".into()),
        e => Err(format!("kv_nvfp4_write: CUDA launch failed ({e})")),
    }
}

#[cfg(test)]
mod tests;
