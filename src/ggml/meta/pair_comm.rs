//! The meta backend's all-reduce over the two GPUs of an NVLink pair through Legion's pair sum
//! (#1131): `--tp 2` on one machine.
//!
//! ggml's meta backend runs a tensor-parallel graph as one subgraph per device between the
//! all-reduces, and sums the devices' partial results through the backend's `comm` functions,
//! which it asks the CUDA backend's registry for (`ggml_backend_comm_init`,
//! `ggml_backend_comm_allreduce_tensor`, `ggml_backend_comm_free`). ggml-cuda answers with NCCL:
//! per all-reduce a group launch whose kernel runs behind events on each GPU's stream. A Gemma
//! 4 31B verify step makes 120 of them for a few rows each: on two V100s each cost ~45 µs of
//! the GPUs' critical path against a ~10 µs kernel.
//!
//! Here the registry's lookup answers with functions of ours for those three names: for an F32
//! sum under [`MAX_VALUES`] values the two GPUs' parts meet through
//! [`PairSum::queue_both`] (peer writes into the other GPU's VRAM inbox, then one F32 addition
//! per value, on each GPU's own stream, no events); anything else goes to ggml-cuda's own
//! (NCCL). NCCL sums such a tensor in F32 too, and an F32 sum of two terms has the same bits in
//! either order, so the outputs do not change. On by default for `--tp 2` over two CUDA GPUs;
//! `legion serve --meta-nccl` keeps NCCL for every sum.

use std::sync::atomic::{AtomicBool, Ordering};

static ON: AtomicBool = AtomicBool::new(true);

/// Turns the pair sum on or off for meta backends made from now on (`--meta-nccl`: off).
pub fn set_enabled(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// The most values (F32) of a sum taken here: below it ggml-cuda's NCCL path sums two devices'
/// parts in F32; from it on, as BF16 (`ggml_backend_cuda_comm_allreduce_nccl`), which these
/// sums would not reproduce.
pub const MAX_VALUES: i64 = 32768;

/// Whether a sum of `ne` values of type `ty`, each part contiguous and `aligned` (16 bytes) and
/// computed on its device (`computed`: not a zero-sized slice, which NCCL's path zeroes first),
/// is taken by the pair sum.
pub fn takes(
    ty: crate::ggml::ffi::ggml_type,
    ne: [i64; 2],
    contiguous: bool,
    aligned: bool,
    computed: bool,
) -> bool {
    ty == crate::ggml::types::F32
        && ne[0] == ne[1]
        && ne[0] > 0
        && ne[0] < MAX_VALUES
        && contiguous
        && aligned
        && computed
}

#[cfg(feature = "cuda")]
pub(crate) use cuda::install;

#[cfg(feature = "cuda")]
mod cuda {
    use std::ffi::CStr;
    use std::os::raw::{c_char, c_void};
    use std::ptr::NonNull;
    use std::sync::OnceLock;

    use super::{ON, Ordering, takes};
    use crate::ggml::Device;
    use crate::ggml::external::cuda::{legion_cuda_set_device, legion_cuda_stream};
    use crate::ggml::ffi;
    use crate::model::core::pair::sum::PairSum;

    type GetProc = unsafe extern "C" fn(ffi::ggml_backend_reg_t, *const c_char) -> *mut c_void;
    type CommInit = unsafe extern "C" fn(*mut ffi::ggml_backend_t, usize) -> *mut c_void;
    type CommFree = unsafe extern "C" fn(*mut c_void);
    type CommAllReduce = unsafe extern "C" fn(*mut c_void, *mut *mut ffi::ggml_tensor) -> bool;

    /// The CUDA registry (its address) and its own lookup, replaced by [`get_proc_address`].
    static REG: OnceLock<(usize, GetProc)> = OnceLock::new();

    /// A slot of the pair's inboxes: a sum under [`super::MAX_VALUES`] F32 values in one piece.
    const SLOT_BYTES: usize = (super::MAX_VALUES as usize) * 4;

    /// Points the CUDA registry of `gpus` (two CUDA GPUs) at [`get_proc_address`] once, before
    /// the meta backend over them asks it for its `comm` functions. Nothing with `--meta-nccl`
    /// or other devices.
    pub(crate) fn install(gpus: &[Device]) {
        if !ON.load(Ordering::Relaxed)
            || gpus.len() != 2
            || !gpus.iter().all(|d| d.name().starts_with("CUDA"))
        {
            return;
        }
        // SAFETY: a live CUDA device; its registry is ggml-cuda's static, never freed, and
        // written here once (the meta devices are made one at a time, before their backends).
        REG.get_or_init(|| unsafe {
            let reg = ffi::ggml_backend_dev_backend_reg(gpus[0].raw());
            let own = (*reg)
                .iface
                .get_proc_address
                .expect("ggml-cuda's registry answers get_proc_address");
            (*reg).iface.get_proc_address = Some(get_proc_address);
            (reg as usize, own)
        });
    }

    /// ggml-cuda's own function `name`.
    unsafe fn own<T: Copy>(name: &CStr) -> Option<T> {
        let &(reg, own) = REG.get()?;
        // SAFETY: the registry's own lookup, saved by `install`.
        let f = unsafe { own(reg as ffi::ggml_backend_reg_t, name.as_ptr()) };
        // SAFETY: a non-null answer is the function of that name, of type `T`.
        (!f.is_null()).then(|| unsafe { std::mem::transmute_copy::<*mut c_void, T>(&f) })
    }

    unsafe extern "C" fn get_proc_address(
        reg: ffi::ggml_backend_reg_t,
        name: *const c_char,
    ) -> *mut c_void {
        // SAFETY: ggml passes a NUL-terminated name.
        let ours: Option<*mut c_void> = match unsafe { CStr::from_ptr(name) }.to_bytes() {
            b"ggml_backend_comm_init" => Some(comm_init as *mut c_void),
            b"ggml_backend_comm_free" => Some(comm_free as *mut c_void),
            b"ggml_backend_comm_allreduce_tensor" => Some(comm_allreduce as *mut c_void),
            _ => None,
        };
        if let Some(f) = ours {
            return f;
        }
        let &(_, own) = REG.get().expect("installed");
        // SAFETY: the registry's own lookup.
        unsafe { own(reg, name) }
    }

    /// One meta backend's `comm` context: ggml-cuda's own (NCCL) and the pair sum, if its
    /// devices are a pair of CUDA GPUs with peer access.
    struct Comm {
        own: *mut c_void,
        allreduce: CommAllReduce,
        backends: [ffi::ggml_backend_t; 2],
        sum: Option<PairSum>,
    }

    unsafe extern "C" fn comm_init(backends: *mut ffi::ggml_backend_t, n: usize) -> *mut c_void {
        // SAFETY: ggml-cuda's own functions of these names and types.
        let (init, allreduce) = unsafe {
            (
                own::<CommInit>(c"ggml_backend_comm_init"),
                own::<CommAllReduce>(c"ggml_backend_comm_allreduce_tensor"),
            )
        };
        let (Some(init), Some(allreduce)) = (init, allreduce) else {
            return std::ptr::null_mut();
        };
        // SAFETY: ggml's backends, `n` of them.
        let real = unsafe { init(backends, n) };
        if real.is_null() || n != 2 {
            return real;
        }
        // SAFETY: as above.
        let backends = unsafe { [*backends, *backends.add(1)] };
        let sum = match pair_sum(backends) {
            Ok(s) => {
                tracing::info!(
                    max_values = super::MAX_VALUES,
                    "tensor parallelism: the GPUs' partial sums meet over NVLink (pair sum), \
                     larger ones through NCCL"
                );
                Some(s)
            }
            Err(e) => {
                tracing::warn!("tensor parallelism: NCCL for every sum ({e})");
                None
            }
        };
        Box::into_raw(Box::new(Comm {
            own: real,
            allreduce,
            backends,
            sum,
        }))
        .cast()
    }

    /// The pair sum's inboxes on the two backends' GPUs, peer access on between them.
    fn pair_sum(backends: [ffi::ggml_backend_t; 2]) -> Result<PairSum, String> {
        // SAFETY: live backends; their devices are ggml's, never freed.
        let dev = backends.map(|b| unsafe { NonNull::new(ffi::ggml_backend_get_device(b)) });
        let [Some(d0), Some(d1)] = dev else {
            return Err("a backend without a device".into());
        };
        // SAFETY: as above.
        let dev = [d0, d1].map(|d| unsafe { Device::from_raw(d) });
        let idx = dev.map(|d| d.name().strip_prefix("CUDA").and_then(|i| i.parse().ok()));
        let [Some(a), Some(b)] = idx else {
            return Err("not two CUDA GPUs".into());
        };
        crate::model::core::pair::link::enable_peers(&[(a, b)])?;
        let status = dev[0].host_buffer_type().ok_or("no pinned host memory")?;
        PairSum::new(dev.map(|d| d.buffer_type()), status, SLOT_BYTES).map_err(|e| e.to_string())
    }

    unsafe extern "C" fn comm_free(ctx: *mut c_void) {
        if ctx.is_null() {
            return;
        }
        // SAFETY: a context of `comm_init`, freed once (the meta backend's free).
        let c = unsafe { Box::from_raw(ctx.cast::<Comm>()) };
        // SAFETY: ggml-cuda's own function of that name and type.
        if let Some(free) = unsafe { own::<CommFree>(c"ggml_backend_comm_free") } {
            // SAFETY: its own context.
            unsafe { free(c.own) };
        }
    }

    unsafe extern "C" fn comm_allreduce(
        ctx: *mut c_void,
        tensors: *mut *mut ffi::ggml_tensor,
    ) -> bool {
        // SAFETY: a context of `comm_init`; ggml passes one tensor per backend.
        let c = unsafe { &*ctx.cast::<Comm>() };
        // After a timed-out wait (a GPU stopped) the pair sum fails every sum: NCCL's then.
        if let Some(sum) = c.sum.as_ref().filter(|s| !s.failed()) {
            // SAFETY: two live tensors, one per backend.
            let t = unsafe { [&**tensors, &**tensors.add(1)] };
            let compute = ffi::ggml_tensor_flag_GGML_TENSOR_FLAG_COMPUTE as i32;
            // SAFETY: plain reads of live tensors.
            let (ne, contiguous) = unsafe {
                (
                    t.map(|x| ffi::ggml_nelements(x)),
                    t.iter().all(|&x| {
                        ffi::ggml_is_contiguous(x)
                            && ffi::ggml_nbytes(x) == ffi::ggml_nelements(x) as usize * 4
                    }),
                )
            };
            let aligned = t.iter().all(|x| (x.data as usize).is_multiple_of(16));
            let computed = t.iter().all(|x| x.flags & compute != 0);
            if t[0].type_ == t[1].type_ && takes(t[0].type_, ne, contiguous, aligned, computed) {
                let x = t.map(|x| x.data.cast::<u8>());
                // SAFETY: live CUDA backends of the two GPUs; the shims read their contexts.
                let streams = c.backends.map(|b| unsafe { legion_cuda_stream(b) });
                let device = |r: usize| match unsafe { legion_cuda_set_device(c.backends[r]) } {
                    0 => Ok(()),
                    e => Err(format!("cudaSetDevice: CUDA error {e}")),
                };
                // SAFETY: each part is `ne * 4` bytes of its GPU's memory, the streams theirs,
                // peer access on (`pair_sum`).
                match unsafe { sum.queue_both(x, ne[0] as usize * 4, streams, device) } {
                    Ok(()) => return true,
                    Err(e) => {
                        // A launch failed with a sum half queued: nothing can finish this step.
                        tracing::error!("tensor parallelism: the pair sum failed: {e}");
                        std::process::abort();
                    }
                }
            }
        }
        // SAFETY: ggml-cuda's own context and function.
        unsafe { (c.allreduce)(c.own, tensors) }
    }
}

#[cfg(test)]
mod tests;
