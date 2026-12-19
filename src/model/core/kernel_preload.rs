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

#[cfg(test)]
mod tests;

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
    /// The device memory the loads took (free VRAM before less after).
    pub bytes: usize,
}

#[cfg(feature = "cuda")]
mod cuda {
    use std::os::raw::{c_int, c_uint, c_void};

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

    struct Driver {
        get_module: FuncGetModule,
        count: ModuleFunctionCount,
        enumerate: ModuleEnumerate,
        load: FuncLoad,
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

    /// Loads every function of Legion's modules on CUDA device `dev`.
    fn on(d: &Driver, dev: usize) -> Result<super::Loaded, String> {
        // SAFETY: runtime and driver calls on the current device writing their out-parameters;
        // the kernel table entries are kernels of this binary.
        unsafe {
            if cudaSetDevice(dev as c_int) != 0 {
                cudaGetLastError();
                return Err(format!("cudaSetDevice({dev}) failed"));
            }
            let before = free_now();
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
            let mut functions = 0;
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
                bytes,
            })
        }
    }

    pub(super) fn all(devices: &[usize]) -> Result<Vec<(usize, super::Loaded)>, String> {
        let d = driver()?;
        let mut cur: c_int = 0;
        // SAFETY: a plain query; the device is put back below.
        unsafe { cudaGetDevice(&mut cur) };
        let out = devices
            .iter()
            .map(|&dev| on(&d, dev).map(|l| (dev, l)))
            .collect();
        // SAFETY: the device that was current before.
        unsafe {
            cudaSetDevice(cur);
            cudaGetLastError();
        }
        out
    }
}

/// Loads Legion's kernels on each of the CUDA `devices` (indices) now, so their code takes its
/// VRAM before the expert cache measures what is free ([module docs](self)). Logs what each
/// GPU loaded; a driver without the calls, or a failed load, only logs a note.
pub fn all(devices: &[usize]) {
    if devices.is_empty() {
        return;
    }
    #[cfg(feature = "cuda")]
    match cuda::all(devices) {
        Ok(loaded) => {
            for (device, l) in loaded {
                tracing::info!(
                    device,
                    modules = l.modules,
                    functions = l.functions,
                    mib = l.bytes as f64 / (1u64 << 20) as f64,
                    "Legion's CUDA kernels loaded before the expert cache is sized"
                );
            }
        }
        Err(e) => tracing::warn!(error = %e, "Legion's CUDA kernels not preloaded (load on use)"),
    }
}
