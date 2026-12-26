//! The fused kernels' store and launch: PTX text, one entry per distinct kernel, JIT-compiled
//! by the driver at its first launch on a device ([`crate::ptx`]; the driver keeps what it
//! compiled in its own cache between runs). A graph node names its kernel by index.

use crate::ggml::{ExternalOp, external_params, ffi};
use std::ffi::c_void;
use std::sync::Mutex;

pub(super) static FUSED: ExternalOp = ExternalOp {
    name: "graph_fuse",
    cpu: no_cpu,
    #[cfg(feature = "cuda")]
    cuda: Some(launch),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

unsafe fn no_cpu(dst: &ffi::ggml_tensor, _: usize, _: usize) {
    unreachable!(
        "graph fuse: a CUDA kernel of {} values on the CPU",
        dst.ne[0]
    )
}

/// A kernel: entry `region(count, out, sources...)`.
pub(super) struct Kernel {
    pub text: String,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    /// The row length ggml's norms divide by at run time.
    pub count: f32,
    /// Bytes a launch touches of the output and of each source.
    pub reach: Vec<usize>,
}

struct Kept {
    kernel: Kernel,
    module: &'static crate::ptx::Module,
}

static KERNELS: Mutex<Vec<Kept>> = Mutex::new(Vec::new());

/// What a launch makes of a gate and up pair of weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Glu {
    /// Nothing: every weight's products.
    No,
    /// `up * silu(gate)`.
    Silu,
    /// `up * gelu(gate)`, ggml's `tanh` form, on compute capability 7.5+: Volta has no `tanh`.
    Gelu,
}

impl From<bool> for Glu {
    fn from(silu: bool) -> Self {
        if silu { Glu::Silu } else { Glu::No }
    }
}

impl Glu {
    /// The lines that put the activation of register `x` in `t` (`u`: one more to use), as
    /// ggml's nvcc build computes `ggml_cuda_op_silu_single` and `ggml_cuda_op_gelu_single`.
    pub(super) fn lines(self, x: &str, t: &str, u: &str) -> Vec<String> {
        match self {
            Glu::No => vec![],
            Glu::Silu => vec![
                format!("mul.rn.ftz.f32 {t}, {x}, 0fBFB8AA3B"),
                format!("ex2.approx.ftz.f32 {t}, {t}"),
                format!("add.rn.ftz.f32 {t}, {t}, 0f3F800000"),
                format!("div.approx.ftz.f32 {t}, {x}, {t}"),
            ],
            Glu::Gelu => vec![
                format!("mul.rn.ftz.f32 {t}, {x}, 0f3D372713"),
                format!("fma.rn.ftz.f32 {t}, {x}, {t}, 0f3F800000"),
                format!("mul.rn.ftz.f32 {u}, {x}, 0f3F4C422A"),
                format!("mul.rn.ftz.f32 {t}, {u}, {t}"),
                format!("tanh.approx.f32 {t}, {t}"),
                format!("add.rn.ftz.f32 {t}, {t}, 0f3F800000"),
                format!("mul.rn.ftz.f32 {u}, {x}, 0f3F000000"),
                format!("mul.rn.ftz.f32 {t}, {u}, {t}"),
            ],
        }
    }

    /// `text` for the GPUs that have its instructions.
    pub(super) fn target(self, text: String) -> String {
        match self {
            Glu::Gelu => text.replacen(
                ".version 6.4\n.target sm_70",
                ".version 7.0\n.target sm_75",
                1,
            ),
            _ => text,
        }
    }
}

/// How the results of a launch's weights are scaled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Scale {
    None,
    /// One F32 a weight.
    One,
    /// One F32 a row of a weight.
    Rows,
}

/// What a kernel is made from: enough to know it again without writing its text.
#[derive(Clone, PartialEq, Debug)]
pub(super) enum Key {
    Matvec {
        ty: ffi::ggml_type,
        k: i64,
        stride: i64,
        rows: Vec<i64>,
        n: i64,
        glu: Glu,
        scale: Scale,
    },
    Region(super::program::Program),
}

static KNOWN: Mutex<Vec<(Key, i32)>> = Mutex::new(Vec::new());

/// The kernel of `key`: its index and the bytes of its output, `make` writing it the first time.
pub(super) fn known(key: Key, make: impl FnOnce(&Key) -> Kernel) -> (i32, usize) {
    let mut all = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    let i = match all.iter().find(|(k, _)| *k == key) {
        Some(&(_, i)) => i,
        None => {
            let i = keep(make(&key));
            all.push((key, i));
            i
        }
    };
    let kernels = KERNELS.lock().unwrap_or_else(|e| e.into_inner());
    (i, kernels[i as usize].kernel.reach[0])
}

/// Loads the kernels of the nodes `ids` on GPU `device` now, not in the step that first needs
/// them: a kernel the driver does not take must not surface in a step.
pub(super) fn load(ids: &[i32], device: usize) -> Result<(), String> {
    #[cfg(feature = "cuda")]
    {
        unsafe extern "C" {
            fn cudaSetDevice(device: i32) -> i32;
        }
        // SAFETY: a GPU ggml-cuda runs on; its context becomes this thread's.
        if unsafe { cudaSetDevice(device as i32) } != 0 {
            return Err("its GPU cannot be selected".into());
        }
        for &i in ids {
            let module = {
                let all = KERNELS.lock().unwrap_or_else(|e| e.into_inner());
                all[i as usize].module
            };
            crate::ptx::function(module, "region")?;
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = (ids, device);
    Ok(())
}

/// The index of `k` in the store.
pub(super) fn keep(k: Kernel) -> i32 {
    let mut all = KERNELS.lock().unwrap_or_else(|e| e.into_inner());
    let same = |o: &Kept| {
        let o = &o.kernel;
        o.text == k.text && o.grid == k.grid && o.block == k.block && o.reach == k.reach
    };
    if let Some(i) = all.iter().position(same) {
        return i as i32;
    }
    let i = all.len();
    // As long as the process, as the modules the driver loads from them.
    let name: &'static str = Box::leak(format!("graph_fuse_{i}").into_boxed_str());
    let text: &'static str = Box::leak(k.text.clone().into_boxed_str());
    all.push(Kept {
        kernel: k,
        module: Box::leak(Box::new(crate::ptx::Module::new(name, text))),
    });
    i as i32
}

/// Launch arguments [`check`] found in range.
static CHECKED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// See [`CHECKED`] (0 in release builds without [`set_checks`]).
pub fn checked() -> usize {
    CHECKED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether launches check their arguments: in tests and debug builds, or where asked for.
static CHECKS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(cfg!(any(test, debug_assertions)));

pub fn set_checks(on: bool) {
    CHECKS.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Refuses an argument that is shorter than the `bytes` the kernel touches or does not lie in
/// its buffer.
pub(super) fn check(t: &ffi::ggml_tensor, bytes: usize) -> Result<(), String> {
    // SAFETY: a tensor of an allocated graph; its buffer outlives it.
    unsafe {
        let buffer = match t.view_src.is_null() {
            true => t.buffer,
            false => (*t.view_src).buffer,
        };
        if buffer.is_null() || t.data.is_null() {
            return Err("graph fuse: an argument without memory".into());
        }
        let from = ffi::ggml_backend_buffer_get_base(buffer) as usize;
        let to = from + ffi::ggml_backend_buffer_get_size(buffer);
        let (at, size) = (t.data as usize, ffi::ggml_nbytes(t));
        if bytes > size || at < from || at + bytes > to {
            return Err(format!(
                "graph fuse: {bytes} bytes of an argument of {size} at {at:#x}, its buffer \
                 {from:#x}..{to:#x}"
            ));
        }
    }
    CHECKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

/// Whether `t`, if it is a node of ours, has arguments the kernel may touch as far as it does.
pub(super) fn fits(t: &ffi::ggml_tensor) -> Result<(), String> {
    // SAFETY: a live node of a planned graph; its sources are null or live.
    unsafe {
        let ours = crate::ggml::op_of(std::ptr::from_ref(t).cast_mut());
        if !ours.is_some_and(|op| std::ptr::eq(op, &FUSED)) {
            return Ok(());
        }
        let all = KERNELS.lock().unwrap_or_else(|e| e.into_inner());
        let k = &all[external_params(t)[0] as usize].kernel;
        let sources: Vec<_> = t.src.iter().take_while(|s| !s.is_null()).collect();
        if sources.len() + 1 != k.reach.len() {
            return Err("a kernel with other arguments".into());
        }
        check(t, k.reach[0])?;
        let mut rest = sources.iter().zip(&k.reach[1..]);
        rest.try_for_each(|(s, &bytes)| check(&***s, bytes))
    }
}

/// Tests: makes every norm wrong by a little.
#[cfg(test)]
pub(super) static WRONG: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Param 0: the kernel. Its arguments: the row length, the output node's memory, then every
/// source's.
#[cfg(feature = "cuda")]
unsafe fn launch(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    let i = external_params(dst)[0] as usize;
    let sources: Vec<&ffi::ggml_tensor> = dst
        .src
        .iter()
        .take_while(|s| !s.is_null())
        // SAFETY: live tensors of the graph being computed.
        .map(|&s| unsafe { &*s })
        .collect();
    let (module, grid, block, mut count) = {
        let all = KERNELS.lock().unwrap_or_else(|e| e.into_inner());
        let k = all.get(i).ok_or("graph fuse: an unknown kernel")?;
        let reach = &k.kernel.reach;
        if sources.len() + 1 != reach.len() {
            return Err(format!(
                "graph fuse: {} arguments of {}",
                sources.len() + 1,
                reach.len()
            ));
        }
        if CHECKS.load(std::sync::atomic::Ordering::Relaxed) {
            for (t, &bytes) in std::iter::once(&dst).chain(&sources).zip(reach) {
                check(t, bytes)?;
            }
        }
        (k.module, k.kernel.grid, k.kernel.block, k.kernel.count)
    };
    #[cfg(test)]
    if WRONG.load(std::sync::atomic::Ordering::Relaxed) {
        count *= 1.001;
    }
    let f = crate::ptx::function(module, "region")?;
    let mut data = vec![dst.data];
    data.extend(sources.iter().map(|s| s.data));
    let mut args: Vec<*mut c_void> = vec![std::ptr::from_mut(&mut count).cast()];
    args.extend(
        data.iter_mut()
            .map(|p| std::ptr::from_mut(p).cast::<c_void>()),
    );
    // SAFETY: the entry takes exactly these parameters, and the kernel touches what `reach`
    // says of memory the graph's tensors own.
    unsafe { crate::ptx::launch(f, grid, block, 0, stream, &mut args) }
}
