//! Legion's own CUDA kernels loaded on every GPU at once (#1194), before the expert cache is
//! sized from the free VRAM.
//!
//! The CUDA runtime loads kernels lazily (CUDA 12's default): a kernel's code goes to the GPU
//! the first time it is launched or queried. Legion's kernels are one relocatable-device-code
//! library, linked into one module per GPU, and many of them first run with the first 4- or
//! 16-user steps, after the expert cache took the VRAM the load left. With a smaller
//! `--expert-cache-reserve-mib` on two V100s such a load found no VRAM and the launch failed
//! (`expert_mv_glu`, CUDA error 2); `CUDA_MODULE_LOADING=EAGER` avoids it but also loads every
//! ggml-cuda kernel (~155 fewer cache slots on that machine). [`all`] loads just Legion's
//! modules: one kernel of each kernel table names its module (`cudaGetFuncBySymbol`,
//! `cuFuncGetModule`), whose functions are listed (`cuModuleEnumerateFunctions`) and loaded
//! (`cuFuncLoad`), on each GPU. The driver calls are CUDA 12.4's, looked up at run time: an
//! older driver skips the preload with a note and runs as before. The same code runs, so
//! outputs are the same.
//!
//! Only the kernels the model can launch on that GPU ([`Filter`], [`skips`]): the module holds
//! every model's and every GPU's kernels (~120 MiB on a V100), and a kernel's source file is in
//! its name (`cuFuncGetName`), so other models' families, GB10-only kernels, NVFP4 kernels
//! without NVFP4 weights and expert matvecs of quantization types the weights do not use stay
//! unloaded. A kernel left out that does run after all loads on first use, as without the
//! preload.

// Without CUDA nothing loads: the filter is used by the tests only.
#![cfg_attr(not(feature = "cuda"), allow(dead_code))]

use crate::ggml::ffi::ggml_type;
use crate::ggml::types as t;

#[cfg(test)]
mod tests;

/// What [`skips`] decides by: the model's architecture (`Arch::name`), the ggml types of its
/// weights, and whether the GPU runs the GB10-only kernels.
#[derive(Debug, Clone, Default)]
pub struct Filter {
    pub arch: String,
    pub types: Vec<ggml_type>,
    pub gb10: bool,
}

/// Architectures that launch none of [`OTHER_MODELS`]' kernels.
const OWN_KERNELS_ONLY: &[&str] = &["qwen4exp", "qwen35", "gemma4", "nemotron_h"];

/// Kernel files of other models (GLM-5-Next and GLM-DSA, DeepSeek-4.1, Inkling-2, Kimi-K3).
const OTHER_MODELS: &[&str] = &[
    "glm5next",
    "glm_dsa",
    "glm_exchange",
    "glm_prefetch",
    "deepseek41",
    "inkling2",
    "kimik3",
];

/// Kernel files only a GB10 runs (`q4k_head::device_supported`).
const GB10_ONLY: &[&str] = &["q4k_head", "q4k_mv", "q4k_mmq", "q4k_mm"];

/// Kernel files for NVFP4 weights.
const NVFP4: &[&str] = &["nvfp4_once", "nvfp4_a4", "nvfp4_mvq"];

/// expert_mv's per-type files (`src/cuda/expert_mv`) and the types each launches for. Q8_0's
/// stays: MTP heads and copies made at load use it.
const EXPERT_TYPES: &[(&str, &[ggml_type])] = &[
    ("q4_k", &[t::Q4_K]),
    ("q5_k", &[t::Q5_K]),
    ("q6_k", &[t::Q6_K]),
    ("q5_1", &[t::Q5_1]),
    ("k_low", &[t::Q2_K, t::Q3_K]),
    ("iq2", &[t::IQ2_XXS, t::IQ2_XS, t::IQ2_S]),
    ("iq3", &[t::IQ3_XXS, t::IQ3_S, t::IQ4_XS]),
];

/// Whether the kernel `name` (as compiled, mangled) comes from `src/cuda/.../<file>.cu`: nvcc
/// puts `_<length of "<file>_cu">_<file>_cu_` in the names of a file's kernels.
pub(crate) fn from_file(name: &str, file: &str) -> bool {
    name.contains(&format!("_{}_{file}_cu_", file.len() + 3))
}

/// Whether [`all`] leaves kernel `name` to load on first use: a kernel the model cannot launch
/// on this GPU ([module docs](self)).
pub(crate) fn skips(name: &str, f: &Filter) -> bool {
    let any = |files: &[&str]| files.iter().any(|file| from_file(name, file));
    (OWN_KERNELS_ONLY.contains(&f.arch.as_str()) && any(OTHER_MODELS))
        || (!f.gb10 && any(GB10_ONLY))
        || (!f.types.contains(&t::NVFP4) && any(NVFP4))
        || EXPERT_TYPES.iter().any(|(file, types)| {
            from_file(name, file) && !types.iter().any(|ty| f.types.contains(ty))
        })
}

/// `found` (modules as addresses) without repeats, in first-seen order: the kernel tables'
/// anchors share a module.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn distinct(found: &[usize]) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::new();
    for &m in found {
        if m != 0 && !out.contains(&m) {
            out.push(m);
        }
    }
    out
}

/// What [`all`] loaded on one GPU.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Loaded {
    pub modules: usize,
    pub functions: usize,
    /// Functions [`skips`] left to load on first use.
    pub skipped: usize,
    /// The device memory the loads took (free VRAM before less after).
    pub bytes: usize,
}

#[cfg(feature = "cuda")]
mod cuda {
    use std::os::raw::{c_char, c_int, c_uint, c_void};

    unsafe extern "C" {
        static legion_mtp_in_kernels: [*const c_void; 4];
        static legion_head_mm_kernels: [*const c_void; 5];
        static legion_vision_kernels: [*const c_void; 17];
        static legion_ds4_kernels: [*const c_void; 15];
        fn cudaGetDevice(device: *mut c_int) -> c_int;
        fn cudaSetDevice(device: c_int) -> c_int;
        fn cudaGetLastError() -> c_int;
        fn cudaGetFuncBySymbol(f: *mut *mut c_void, symbol: *const c_void) -> c_int;
        fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> c_int;
    }

    type FuncGetModule = unsafe extern "C" fn(*mut *mut c_void, *mut c_void) -> c_int;
    type ModuleFunctionCount = unsafe extern "C" fn(*mut c_uint, *mut c_void) -> c_int;
    type ModuleEnumerate = unsafe extern "C" fn(*mut *mut c_void, c_uint, *mut c_void) -> c_int;
    type FuncLoad = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FuncGetName = unsafe extern "C" fn(*mut *const c_char, *mut c_void) -> c_int;

    struct Driver {
        get_module: FuncGetModule,
        count: ModuleFunctionCount,
        enumerate: ModuleEnumerate,
        load: FuncLoad,
        /// `None`: an older driver, every function loads.
        name: Option<FuncGetName>,
    }

    // Each symbol is transmuted to the driver API's signature (cuda.h, CUDA 12.4).
    #[allow(clippy::missing_transmute_annotations)]
    fn driver() -> Result<Driver, String> {
        // SAFETY: dlopen/dlsym with NUL-terminated names; libcuda is loaded already (the
        // runtime runs on it), so this only takes another reference to it.
        unsafe {
            let lib = libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW);
            if lib.is_null() {
                return Err("libcuda.so.1 not found".into());
            }
            macro_rules! sym {
                ($name:literal) => {{
                    let p = libc::dlsym(lib, concat!($name, "\0").as_ptr() as *const _);
                    if p.is_null() {
                        return Err(format!("the driver has no {} (CUDA 12.4)", $name));
                    }
                    std::mem::transmute::<*mut c_void, _>(p)
                }};
            }
            Ok(Driver {
                get_module: sym!("cuFuncGetModule"),
                count: sym!("cuModuleGetFunctionCount"),
                enumerate: sym!("cuModuleEnumerateFunctions"),
                load: sym!("cuFuncLoad"),
                name: {
                    let p = libc::dlsym(lib, c"cuFuncGetName".as_ptr());
                    (!p.is_null()).then(|| std::mem::transmute::<*mut c_void, FuncGetName>(p))
                },
            })
        }
    }

    fn free_now() -> usize {
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: a plain query of the current device.
        if unsafe { cudaMemGetInfo(&mut free, &mut total) } != 0 {
            // SAFETY: clears the failed call's error.
            unsafe { cudaGetLastError() };
        }
        free
    }

    /// Whether [`super::skips`] leaves function `f` to load on first use.
    fn left_out(d: &Driver, f: *mut c_void, filter: &super::Filter) -> bool {
        let Some(get) = d.name else {
            return false;
        };
        let mut p: *const c_char = std::ptr::null();
        // SAFETY: the driver writes a pointer to the function's NUL-terminated name, which
        // lives as long as its module.
        if unsafe { get(&mut p, f) } != 0 || p.is_null() {
            return false;
        }
        // SAFETY: as above.
        let name = unsafe { std::ffi::CStr::from_ptr(p) }.to_string_lossy();
        super::skips(&name, filter)
    }

    /// Loads the functions of Legion's modules on CUDA device `dev` that `filter` keeps.
    fn on(d: &Driver, dev: usize, filter: &super::Filter) -> Result<super::Loaded, String> {
        // SAFETY: runtime and driver calls on the current device writing their out-parameters;
        // the kernel table entries are kernels of this binary.
        unsafe {
            if cudaSetDevice(dev as c_int) != 0 {
                cudaGetLastError();
                return Err(format!("cudaSetDevice({dev}) failed"));
            }
            let before = free_now();
            let filter = super::Filter {
                gb10: crate::model::core::q4k_head::device_supported(),
                ..filter.clone()
            };
            let anchors = [
                legion_mtp_in_kernels[0],
                legion_head_mm_kernels[0],
                legion_vision_kernels[0],
                legion_ds4_kernels[0],
            ];
            let mut found = Vec::new();
            for k in anchors {
                let mut f = std::ptr::null_mut();
                if cudaGetFuncBySymbol(&mut f, k) != 0 || f.is_null() {
                    cudaGetLastError();
                    continue;
                }
                let mut m = std::ptr::null_mut();
                if (d.get_module)(&mut m, f) == 0 {
                    found.push(m as usize);
                }
            }
            let modules = super::distinct(&found);
            let (mut functions, mut skipped) = (0, 0);
            for &m in &modules {
                let m = m as *mut c_void;
                let mut n: c_uint = 0;
                if (d.count)(&mut n, m) != 0 || n == 0 {
                    continue;
                }
                let mut fs = vec![std::ptr::null_mut(); n as usize];
                if (d.enumerate)(fs.as_mut_ptr(), n, m) != 0 {
                    continue;
                }
                for f in fs {
                    if left_out(d, f, &filter) {
                        skipped += 1;
                        continue;
                    }
                    match (d.load)(f) {
                        0 => functions += 1,
                        // Out of memory: what is left loads on first use, as before.
                        e => return Err(format!("cuFuncLoad: CUDA driver error {e}")),
                    }
                }
            }
            let bytes = before.saturating_sub(free_now());
            Ok(super::Loaded {
                modules: modules.len(),
                functions,
                skipped,
                bytes,
            })
        }
    }

    pub(super) fn all(
        devices: &[usize],
        filter: &super::Filter,
    ) -> Result<Vec<(usize, super::Loaded)>, String> {
        let d = driver()?;
        let mut cur: c_int = 0;
        // SAFETY: a plain query; the device is put back below.
        unsafe { cudaGetDevice(&mut cur) };
        let out = devices
            .iter()
            .map(|&dev| on(&d, dev, filter).map(|l| (dev, l)))
            .collect();
        // SAFETY: the device that was current before.
        unsafe {
            cudaSetDevice(cur);
            cudaGetLastError();
        }
        out
    }
}

/// Loads Legion's kernels that `filter`'s model can launch ([`skips`]) on each of the CUDA
/// `devices` (indices) now, so their code takes its VRAM before the expert cache measures what
/// is free ([module docs](self)). Logs what each GPU loaded; a driver without the calls, or a
/// failed load, only logs a note.
#[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
pub fn all(devices: &[usize], filter: &Filter) {
    if devices.is_empty() {
        return;
    }
    #[cfg(feature = "cuda")]
    match cuda::all(devices, filter) {
        Ok(loaded) => {
            for (device, l) in loaded {
                tracing::info!(
                    device,
                    modules = l.modules,
                    functions = l.functions,
                    skipped = l.skipped,
                    mib = l.bytes as f64 / (1u64 << 20) as f64,
                    "Legion's CUDA kernels loaded before the expert cache is sized"
                );
            }
        }
        Err(e) => tracing::warn!(error = %e, "Legion's CUDA kernels not preloaded (load on use)"),
    }
}
