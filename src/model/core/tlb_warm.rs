//! `legion serve --decode-tlb-warm N` (#1378, opt-in): after each sparse-attention layer of a
//! small step, one kernel (`tlb_touch`, `src/cuda/l2_prefetch.cu`) loads 4 bytes from every
//! page of the weights the next `N` layers read (and of the layer's own remaining ones, and the
//! output head's after the last), so their address translations are in place before the
//! matmuls stream them. Nothing is written: every output keeps its bits.
//!
//! Why: deep in a long context a decode step's sparse attention gathers K and V from thousands
//! of pages a layer (2,048 positions spread over gigabytes of cache), which pushes the weights'
//! translations out of the GPU's TLB; the weight matmuls after it then take a page walk at each
//! new page, in the order they reach them. On a GB10 the BF16 matvecs read the same bytes ~2-4%
//! slower at 524K than at 8K (#1378 rounds 1-6). The kernel runs the walks for all those pages
//! at once, as a programmatic dependent launch beside the kernel ahead of it.
//!
//! Probe, read once: `LEGION_DEBUG_TLB_SHIFT=<16..=21>`, the page size touched (log2 bytes;
//! default 21, 2 MiB).

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

#[cfg(feature = "cuda")]
use crate::ggml::external_params;
use crate::ggml::{Context, ExternalOp, Tensor, ffi, types};

#[cfg(test)]
mod tests;

static TLB_WARM: ExternalOp = ExternalOp {
    name: "tlb_warm",
    cpu: cpu_tlb_warm,
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_tlb_warm),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Runs of pages one node takes (`LEGION_TLB_RUNS` in the kernel).
pub const RUNS: usize = 48;

/// Most tokens a step may have for the warm nodes (one user's decode or verify step).
pub const MAX_TOKENS: i64 = 8;

/// Layers ahead warmed after each sparse-attention layer; 0: off (the default).
static LAYERS: AtomicUsize = AtomicUsize::new(0);

/// Sets `--decode-tlb-warm`.
pub fn set_layers(n: usize) {
    LAYERS.store(n, Relaxed);
}

/// `--decode-tlb-warm`'s layers (0: off).
pub fn layers() -> usize {
    LAYERS.load(Relaxed)
}

/// The page size touched, log2 bytes: `LEGION_DEBUG_TLB_SHIFT` (16-21), else 21; read once.
pub fn shift() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| shift_from(std::env::var("LEGION_DEBUG_TLB_SHIFT").ok().as_deref()))
}

/// [`shift`] for the switch's value `v`.
pub fn shift_from(v: Option<&str>) -> u32 {
    v.and_then(|s| s.trim().parse::<u32>().ok())
        .filter(|s| (16..=21).contains(s))
        .unwrap_or(21)
}

/// Whether a step of `n` tokens takes warm nodes: the switch on, a CUDA build with stage graphs
/// on, a GPU of compute capability 12.x (the GB10 it was measured on), `n` up to
/// [`MAX_TOKENS`].
pub fn takes(n: i64) -> bool {
    cfg!(feature = "cuda")
        && layers() > 0
        && (1..=MAX_TOKENS).contains(&n)
        && crate::ggml::stage_graph::enabled()
        && super::q8_group::sm12x()
}

/// The pages of 1 << `shift` bytes that the byte spans `(address, bytes)` touch, as runs
/// `(first page's address, pages)`, ascending, each page once.
pub fn page_runs(spans: &[(u64, u64)], shift: u32) -> Vec<(u64, u32)> {
    let mut pages: Vec<(u64, u64)> = spans
        .iter()
        .filter(|&&(_, n)| n > 0)
        .map(|&(a, n)| (a >> shift, (a + n - 1) >> shift))
        .collect();
    pages.sort_unstable();
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for (lo, hi) in pages {
        match runs.last_mut() {
            Some(last) if lo <= last.1 + 1 => last.1 = last.1.max(hi),
            _ => runs.push((lo, hi)),
        }
    }
    runs.into_iter()
        .map(|(lo, hi)| (lo << shift, (hi - lo + 1) as u32))
        .collect()
}

/// The runs of each warm site, by (model address, layer): the weights never move after the
/// load, so a graph build lists them once.
#[allow(clippy::type_complexity)]
static SITES: Mutex<Option<HashMap<(usize, usize), Vec<(u64, u32)>>>> = Mutex::new(None);

/// The runs of site `key`, `make` lists them the first time.
pub fn site_runs(key: (usize, usize), make: impl FnOnce() -> Vec<(u64, u32)>) -> Vec<(u64, u32)> {
    let mut sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
    sites
        .get_or_insert_with(HashMap::new)
        .entry(key)
        .or_insert_with(make)
        .clone()
}

/// The run lists the nodes launch, by the id in their parameters.
static PLANS: Mutex<Vec<Vec<(u64, u32)>>> = Mutex::new(Vec::new());

/// The id of run list `runs` (at most [`RUNS`]), registered once.
fn plan_id(runs: &[(u64, u32)]) -> i32 {
    let mut plans = PLANS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = plans.iter().position(|p| p == runs) {
        return i as i32;
    }
    plans.push(runs.to_vec());
    (plans.len() - 1) as i32
}

/// Nodes that, once `after` has run, touch every page of `runs` ([`RUNS`] runs a node). Their
/// F32 `[1]` results hold nothing: expand them into the graph right after `after` is built.
pub fn warm<'a>(ctx: &'a Context, after: Tensor<'a>, runs: &[(u64, u32)]) -> Vec<Tensor<'a>> {
    runs.chunks(RUNS)
        .map(|c| ctx.external_with(&TLB_WARM, types::F32, [1, 1, 1, 1], &[after], &[plan_id(c)]))
        .collect()
}

unsafe fn cpu_tlb_warm(_dst: &ffi::ggml_tensor, _ith: usize, _nth: usize) {
    // Nothing to compute: the result is never read.
}

#[cfg(feature = "cuda")]
unsafe fn cuda_tlb_warm(
    dst: &ffi::ggml_tensor,
    stream: *mut std::os::raw::c_void,
) -> Result<(), String> {
    let [id, ..] = external_params(dst);
    let runs = {
        let plans = PLANS.lock().unwrap_or_else(|e| e.into_inner());
        plans.get(id as usize).cloned().unwrap_or_default()
    };
    if runs.is_empty() {
        return Ok(());
    }
    launch::launch(&runs, shift(), stream)
}

#[cfg(feature = "cuda")]
mod launch {
    use std::os::raw::{c_int, c_void};

    /// `legion_tlb_touch` of `src/cuda/l2_prefetch.cu`.
    #[repr(C)]
    struct Params {
        first: [u64; super::RUNS],
        count: [u32; super::RUNS],
        runs: i32,
        shift: i32,
    }

    /// `dim3`.
    #[repr(C)]
    struct Dim3 {
        x: u32,
        y: u32,
        z: u32,
    }

    /// `cudaLaunchAttribute`: the id, padding to 8 bytes, a 64-byte value union.
    #[repr(C, align(8))]
    struct LaunchAttribute {
        id: c_int,
        pad: [u8; 4],
        val: [u32; 16],
    }

    /// `cudaLaunchConfig_t`.
    #[repr(C)]
    struct LaunchConfig {
        grid: Dim3,
        block: Dim3,
        dynamic_smem: usize,
        stream: *mut c_void,
        attrs: *mut LaunchAttribute,
        num_attrs: u32,
    }

    /// `cudaLaunchAttributeProgrammaticStreamSerialization`.
    const ATTR_PROGRAMMATIC_STREAM_SERIALIZATION: c_int = 6;

    const THREADS: u32 = 128;

    unsafe extern "C" {
        static legion_tlb_touch_kernels: [*const c_void; 1];
        fn cudaLaunchKernelExC(
            config: *const LaunchConfig,
            func: *const c_void,
            args: *mut *mut c_void,
        ) -> c_int;
    }

    /// Launches `tlb_touch` over `runs` (at most [`super::RUNS`]) of 1 << `shift`-byte pages on
    /// `stream`, as a programmatic dependent launch (the GPUs [`super::takes`] gives it are
    /// 12.x).
    pub(super) fn launch(
        runs: &[(u64, u32)],
        shift: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let mut p = Params {
            first: [0; super::RUNS],
            count: [0; super::RUNS],
            runs: runs.len().min(super::RUNS) as i32,
            shift: shift as i32,
        };
        let mut total = 0u64;
        for (i, &(a, n)) in runs.iter().take(super::RUNS).enumerate() {
            p.first[i] = a;
            p.count[i] = n;
            total += u64::from(n);
        }
        let mut argv = [(&mut p as *mut Params).cast::<c_void>()];
        let mut attr = LaunchAttribute {
            id: ATTR_PROGRAMMATIC_STREAM_SERIALIZATION,
            pad: [0; 4],
            val: [0; 16],
        };
        attr.val[0] = 1;
        let config = LaunchConfig {
            grid: Dim3 {
                x: total.div_ceil(u64::from(THREADS)).max(1) as u32,
                y: 1,
                z: 1,
            },
            block: Dim3 {
                x: THREADS,
                y: 1,
                z: 1,
            },
            dynamic_smem: 0,
            stream,
            attrs: &mut attr,
            num_attrs: 1,
        };
        // SAFETY: the table's kernel takes one `legion_tlb_touch` by value, given here by a
        // pointer to the launch's copy; every run is device memory of the stream's device.
        match unsafe {
            cudaLaunchKernelExC(&config, legion_tlb_touch_kernels[0], argv.as_mut_ptr())
        } {
            0 => Ok(()),
            e => Err(format!("tlb_warm: CUDA error {e}")),
        }
    }
}
