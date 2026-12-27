//! A GPU tower's weights as one block of memory (#1488): in VRAM for good, or in pinned host
//! memory on the GPU's NUMA node, from where an image's kernels reach them ([`Reach`]). The
//! kernels take the same values either way, so the rows are the same bits.

use std::os::raw::{c_int, c_void};
use std::time::{Duration, Instant};

use super::room::Rooms;
use super::{
    DevBuf, Pinned, cudaFreeAsync, cudaGetLastError, cudaMallocAsync, cudaMemcpyAsync,
    cudaStreamSynchronize, ok,
};
use crate::cpu::gpu_exact::f32_to_f16;
use crate::residency::cuda::{BenchHost, bench_host};
use crate::vision::VisionError;
use crate::vision::hold::{MmprojMode, Reach, Sizes};

/// `cudaMemcpyDefault`: the runtime tells host from device by the address.
const BY_ADDRESS: c_int = 4;
const ALIGN: usize = 256;

/// A vector of the tower (F32): read by address, resident wherever a slot is.
#[derive(Clone, Copy)]
pub(super) struct Vector(usize);

/// A matrix of the tower (F16 rows).
#[derive(Clone, Copy)]
pub(super) struct Matrix {
    off: usize,
    bytes: usize,
}

/// A tower's weights as they are read from its file.
#[derive(Default)]
pub(super) struct Build {
    vectors: Vec<u8>,
    matrices: Vec<u8>,
    largest: usize,
}

impl Build {
    pub(super) fn vector(&mut self, values: &[f32]) -> Vector {
        let at = self.vectors.len();
        self.vectors
            .extend(values.iter().flat_map(|v| v.to_le_bytes()));
        self.vectors
            .resize(self.vectors.len().next_multiple_of(ALIGN), 0);
        Vector(at)
    }

    /// A matrix's F16 values as they are.
    pub(super) fn halves(&mut self, bytes: &[u8]) -> Matrix {
        let off = self.matrices.len();
        self.matrices.extend_from_slice(bytes);
        self.matrices
            .resize(self.matrices.len().next_multiple_of(ALIGN), 0);
        self.largest = self.largest.max(bytes.len());
        Matrix {
            off,
            bytes: bytes.len(),
        }
    }

    pub(super) fn matrix(&mut self, values: &[f32]) -> Matrix {
        let halves: Vec<u8> = (values.iter())
            .flat_map(|&v| f32_to_f16(v).to_le_bytes())
            .collect();
        self.halves(&halves)
    }
}

/// Pinned host memory, on the GPU's NUMA node where the driver places it.
enum Host {
    Node(BenchHost),
    Any(Pinned),
}

impl Host {
    fn ptr(&self) -> *const c_void {
        match self {
            Self::Node(m) => m.as_mut_ptr().cast_const().cast(),
            Self::Any(p) => p.0,
        }
    }
}

/// VRAM on loan while images are read. The encoder gives it back before its stream goes.
struct Loan(*mut c_void);

pub(super) struct Weights {
    mode: MmprojMode,
    /// The vectors, then the matrices from `vectors` on.
    vectors: usize,
    sizes: Sizes,
    vram: Option<DevBuf>,
    host: Option<Host>,
    loan: Option<(Loan, Reach)>,
    stream: *mut c_void,
    /// The last image's copies before its first kernel, and how its kernels reached the weights.
    last: (Duration, Option<Reach>),
}

impl Weights {
    /// `b`'s weights where `mode` keeps them on `device` (current; `shared`: it shares the
    /// host's memory, so one copy that never moves). `stream`: the encoder's.
    pub(super) fn new(
        b: Build,
        mode: MmprojMode,
        device: usize,
        shared: bool,
        stream: *mut c_void,
    ) -> Result<Self, VisionError> {
        let vectors = b.vectors.len();
        let mut all = b.vectors;
        all.extend_from_slice(&b.matrices);
        drop(b.matrices);
        let sizes = Sizes {
            all: all.len(),
            slot: vectors + b.largest.next_multiple_of(ALIGN),
        };
        let (mut vram, mut host) = (None, None);
        if mode.stays(shared) {
            vram = Some(DevBuf::upload(&all).map_err(|e| {
                VisionError::Compute(format!(
                    "no VRAM for the vision tower's {} MiB of weights ({e})",
                    all.len() >> 20
                ))
            })?);
        } else {
            let (to, mem) = match bench_host(device, all.len(), false) {
                Ok(m) => (m.as_mut_ptr(), Host::Node(m)),
                Err(e) => {
                    tracing::info!(device, "vision: pinned memory of no particular node: {e}");
                    let mut p = Pinned(std::ptr::null_mut(), 0);
                    (p.reserve(all.len().max(1))?.cast(), Host::Any(p))
                }
            };
            // SAFETY: at least `all.len()` bytes just made, which the CPU may write.
            unsafe { std::ptr::copy_nonoverlapping(all.as_ptr(), to, all.len()) };
            host = Some(mem);
        }
        Ok(Self {
            mode,
            vectors,
            sizes,
            vram,
            host,
            loan: None,
            stream,
            last: (Duration::ZERO, None),
        })
    }

    pub(super) fn sizes(&self) -> Sizes {
        self.sizes
    }

    pub(super) fn mode(&self) -> MmprojMode {
        self.mode
    }

    /// Where they are between images.
    pub(super) fn place(&self) -> &'static str {
        match &self.host {
            None => "GPU memory",
            Some(Host::Node(_)) => "pinned host memory on the GPU's NUMA node",
            Some(Host::Any(_)) => "pinned host memory",
        }
    }

    /// VRAM an image's reads take beside its scratch at the least, for the load's budgets.
    pub(super) fn slot_bytes(&self) -> usize {
        (self.host.as_ref()).map_or(0, |_| self.sizes.slot)
    }

    /// VRAM on loan now.
    pub(super) fn on_loan(&self) -> usize {
        (self.loan.as_ref()).map_or(0, |(_, r)| r.vram_bytes(self.sizes))
    }

    /// The last image's copies ahead of its kernels, and how they reached the weights (`None`:
    /// in VRAM for good).
    pub(super) fn last(&self) -> (Duration, Option<Reach>) {
        self.last
    }

    /// Before an image whose scratch takes `scratch` bytes: its kernels' way to the weights,
    /// with what is free now. What the image before it brought stays when it is still the right
    /// way. Never fails for want of VRAM. The encoder's device is current, its stream idle.
    pub(super) fn bring(&mut self, scratch: usize, rooms: &Rooms) -> Result<(), VisionError> {
        self.last = (Duration::ZERO, None);
        let Some(host) = self.host.as_ref().map(Host::ptr) else {
            return Ok(());
        };
        let look = |held: usize| {
            let free = rooms.known_free().map(|f| f + held);
            let (steps, beside) = (rooms.steps_now(), rooms.beside_now());
            Reach::first(self.mode, self.sizes, scratch, free, steps, beside)
        };
        let mut reach = look(self.on_loan());
        #[cfg(test)]
        if let Some(r) = rooms.force_reach {
            reach = r;
        }
        if self.loan.as_ref().is_some_and(|(_, r)| *r == reach) {
            self.last.1 = Some(reach);
            return Ok(());
        }
        self.give_back()?;
        let t = Instant::now();
        loop {
            let bytes = reach.vram_bytes(self.sizes);
            if bytes == 0 {
                break;
            }
            let mut p = std::ptr::null_mut();
            // SAFETY: the encoder's device and stream; freed on the stream by `give_back`.
            if unsafe { cudaMallocAsync(&mut p, bytes, self.stream) } == 0 {
                self.loan = Some((Loan(p), reach));
                // The whole tower, or the vectors beside the slot.
                let n = match reach {
                    Reach::Whole => self.sizes.all,
                    _ => self.vectors,
                };
                self.copy(p, host, n)?;
                // SAFETY: the encoder's stream.
                ok(
                    unsafe { cudaStreamSynchronize(self.stream) },
                    "cudaStreamSynchronize(tower weights)",
                )?;
                break;
            }
            // Other work took memory since the look. The failed call's error stays until read.
            // SAFETY: a plain runtime call.
            unsafe { cudaGetLastError() };
            reach = reach.next();
        }
        self.last = (t.elapsed(), Some(reach));
        if reach == Reach::InPlace {
            tracing::warn!(
                "vision: VRAM is short, the GPU reads the tower's weights in place in host \
                 memory (slower, the same result)"
            );
        }
        Ok(())
    }

    /// The VRAM of the images just read goes back to the driver.
    pub(super) fn give_back(&mut self) -> Result<(), VisionError> {
        let Some((loan, _)) = self.loan.take() else {
            return Ok(());
        };
        // SAFETY: our allocation, on its stream, after its last use; the default pool keeps
        // nothing past a synchronize.
        let e = unsafe {
            cudaFreeAsync(loan.0, self.stream);
            cudaStreamSynchronize(self.stream)
        };
        ok(e, "cudaStreamSynchronize(tower weights)")
    }

    fn copy(&self, to: *mut c_void, from: *const c_void, n: usize) -> Result<(), VisionError> {
        if n == 0 {
            return Ok(());
        }
        // SAFETY: `n` bytes within the loan and the pinned weights, which outlive the image
        // (the stream is drained before either goes).
        let e = unsafe { cudaMemcpyAsync(to, from, n, BY_ADDRESS, self.stream) };
        ok(e, "cudaMemcpyAsync(tower weights)")
    }

    /// The address kernels read the block at `off` at, when all of it is in one place.
    fn base(&self) -> *const c_void {
        match (&self.loan, &self.vram, &self.host) {
            (Some((p, Reach::Whole)), ..) => p.0,
            (_, Some(v), _) => v.0,
            (_, _, Some(h)) => h.ptr(),
            _ => std::ptr::null(),
        }
    }

    pub(super) fn vector(&self, v: Vector) -> *const f32 {
        let base = match &self.loan {
            Some((p, _)) => p.0.cast_const(),
            None => self.base(),
        };
        // SAFETY: within the vectors.
        unsafe { base.cast::<u8>().add(v.0).cast() }
    }

    /// The address the next product reads `m` at; through the slot, its copy is made on the
    /// stream now, after the kernels queued so far (which may read the matrix before it there).
    pub(super) fn matrix(&self, m: Matrix) -> Result<*const c_void, VisionError> {
        // SAFETY: within the block.
        let at = unsafe { self.base().cast::<u8>().add(self.vectors + m.off).cast() };
        let Some((p, Reach::Slot)) = &self.loan else {
            return Ok(at);
        };
        // SAFETY: the slot starts after the vectors and holds the largest matrix.
        let to = unsafe { p.0.cast::<u8>().add(self.vectors).cast::<c_void>() };
        self.copy(to, at, m.bytes)?;
        Ok(to)
    }
}
