//! A GPU's KV pools in a reserved virtual range (`--kv-vmm`, #814): the buffer type
//! reserves the range, and each cache tensor, placed on a mapping granule, gets VRAM
//! allocations of its own of at most [`KV_VMM_CHUNK`] bytes ([`crate::residency::kv_vmm`]),
//! all mapped when ggml places it. Kernels and ggml's ops read and write it as device memory.
//! What a pool in it adds is that the memory behind a tensor's last blocks is a set of
//! allocations of its own, which can be unmapped without touching the rest.

use std::time::Instant;

use super::*;
use crate::residency::kv_vmm::{KV_VMM_CHUNK, UnmapTimes, is_alias, pieces};

struct VmmType {
    device: usize,
    gran: usize,
    name: CString,
    buft: ffi::ggml_backend_buffer_type,
}

static VMM_TYPES: Registry<VmmType> = Registry(Mutex::new(Vec::new()));

/// What backs a piece of a tensor.
#[derive(Clone)]
enum Back {
    /// Nothing: lent by [`kv_vmm_unmap`].
    None,
    /// VRAM (the physical handle).
    Vram(CUmemGenericAllocationHandle),
    /// A host piece ([`HostPiece`]) holding blocks still in use while the rest is lent
    /// (#1196).
    Host(HostPiece),
}

/// A tensor's piece: offset in the buffer, bytes, what backs it.
#[derive(Clone)]
struct Piece {
    off: usize,
    n: usize,
    back: Back,
}

/// A buffer: a reserved range, mapped tensor by tensor as ggml places them; or the VRAM part of
/// a tiered range, whose owner reserves and frees it.
#[derive(Clone)]
pub(super) struct VmmBuffer {
    device: usize,
    va: CUdeviceptr,
    size: usize,
    /// The tensors' pieces, in the order ggml placed them.
    maps: Vec<Piece>,
}

impl VmmBuffer {
    /// The first `size` bytes of the range at `va`, nothing of them mapped yet.
    pub(super) fn part(device: usize, va: CUdeviceptr, size: usize) -> Self {
        let maps = Vec::new();
        Self {
            device,
            va,
            size,
            maps,
        }
    }

    /// Maps all of it, in pieces of at most [`KV_VMM_CHUNK`] bytes.
    pub(super) fn map_all(&mut self, gran: usize) -> Result<(), String> {
        (pieces(0, self.size, gran, KV_VMM_CHUNK).into_iter())
            .try_for_each(|(at, n)| self.map(at, n))
    }

    /// The pieces that have memory: offset and bytes.
    pub(super) fn mapped(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        (self.maps.iter())
            .filter(|p| !matches!(p.back, Back::None))
            .map(|p| (p.off, p.n))
    }

    /// Sets every byte that has memory to `v` (the device is the caller's).
    pub(super) fn fill(&self, v: u8) {
        for (off, n) in self.mapped() {
            // SAFETY: a mapped piece of this buffer.
            unsafe { cudaMemset((self.va + off as u64) as *mut c_void, v as c_int, n) };
        }
    }

    /// Unmaps and frees every piece; the last use of the buffer.
    pub(super) fn unmap_all(&self) {
        for p in &self.maps {
            // SAFETY: only what this buffer mapped.
            unsafe {
                match p.back.clone() {
                    Back::None => {}
                    Back::Vram(h) => {
                        cuMemUnmap(self.va + p.off as u64, p.n);
                        cuMemRelease(h);
                    }
                    Back::Host(hp) => {
                        cuMemUnmap(self.va + p.off as u64, p.n);
                        host_give(hp);
                    }
                }
            }
        }
    }

    fn release(&mut self) {
        self.unmap_all();
        self.maps.clear();
        // SAFETY: the range this buffer reserved.
        unsafe { cuMemAddressFree(self.va, self.size) };
    }

    /// Backs `n` bytes at `off` with new VRAM and lets the device use them.
    fn map(&mut self, off: usize, n: usize) -> Result<(), String> {
        let prop = alloc_prop(CU_MEM_LOCATION_TYPE_DEVICE, self.device as i32);
        let mut h: CUmemGenericAllocationHandle = 0;
        let va = self.va + off as u64;
        // SAFETY: a new allocation mapped into this buffer's reserved, unmapped range.
        unsafe {
            cu(cuMemCreate(&mut h, n, &prop, 0), "cuMemCreate(KV pool)")?;
            if let Err(e) = cu(cuMemMap(va, n, 0, h, 0), "cuMemMap(KV pool)") {
                cuMemRelease(h);
                return Err(e);
            }
            self.maps.push(Piece {
                off,
                n,
                back: Back::Vram(h),
            });
            let a = access(CU_MEM_LOCATION_TYPE_DEVICE, self.device as i32);
            cu(cuMemSetAccess(va, n, &a, 1), "cuMemSetAccess(KV pool)")
        }
    }

    /// Backs piece `i`, which has nothing mapped now, with new VRAM again; zeroed with `zero`
    /// (the caller writes all of it otherwise).
    fn back(&mut self, i: usize, zero: bool) -> Result<(), String> {
        let (off, n) = (self.maps[i].off, self.maps[i].n);
        let prop = alloc_prop(CU_MEM_LOCATION_TYPE_DEVICE, self.device as i32);
        let mut h: CUmemGenericAllocationHandle = 0;
        let va = self.va + off as u64;
        // SAFETY: a new allocation mapped into this buffer's piece, which has none now.
        unsafe {
            cu(cuMemCreate(&mut h, n, &prop, 0), "cuMemCreate(KV pool)")?;
            if let Err(e) = cu(cuMemMap(va, n, 0, h, 0), "cuMemMap(KV pool)") {
                cuMemRelease(h);
                return Err(e);
            }
            let a = access(CU_MEM_LOCATION_TYPE_DEVICE, self.device as i32);
            if let Err(e) = cu(cuMemSetAccess(va, n, &a, 1), "cuMemSetAccess(KV pool)") {
                cuMemUnmap(va, n);
                cuMemRelease(h);
                return Err(e);
            }
            self.maps[i].back = Back::Vram(h);
            if !zero {
                return Ok(());
            }
            // Masked cells are still multiplied (by an exact 0): finite, as a new pool's.
            rt(cudaMemset(va as *mut c_void, 0, n), "cudaMemset(KV pool)")
        }
    }

    /// Backs piece `i`, which has nothing mapped now, with a host piece instead of VRAM
    /// (#1216: no VRAM left for it), zeroed with `zero`. The device reads and writes it over
    /// the link at the same address; the next unmap gives it back to the pool.
    fn back_host(&mut self, i: usize, zero: bool) -> Result<(), String> {
        let (off, n) = (self.maps[i].off, self.maps[i].n);
        let va = self.va + off as u64;
        let (hp, _) = host_take(self.device, n, usize::MAX)?;
        // SAFETY: the host piece's own range, then this buffer's piece, which has nothing
        // mapped now; on failure the piece is unmapped again and goes back to the pool.
        unsafe {
            if zero
                && let Err(e) = rt(
                    cudaMemset(hp.va as *mut c_void, 0, n),
                    "cudaMemset(KV host piece)",
                )
            {
                host_give(hp);
                return Err(e);
            }
            if let Err(e) = map_host(self.device, va, &hp) {
                host_give(hp);
                return Err(e);
            }
        }
        self.maps[i].back = Back::Host(hp);
        Ok(())
    }
}

/// Maps host piece `hp` at `va` (a piece of a KV pool with nothing mapped) for `device`.
///
/// # Safety
/// `va` must be a reserved, unmapped range of `hp.n` bytes.
unsafe fn map_host(device: usize, va: CUdeviceptr, hp: &HostPiece) -> Result<(), String> {
    // SAFETY: as the caller promises.
    unsafe {
        cu(cuMemMap(va, hp.n, 0, hp.h, 0), "cuMemMap(KV host)")?;
        let a = access(CU_MEM_LOCATION_TYPE_DEVICE, device as i32);
        let r = cu(cuMemSetAccess(va, hp.n, &a, 1), "cuMemSetAccess(KV host)");
        if r.is_err() {
            cuMemUnmap(va, hp.n);
        }
        r
    }
}

// ---------------------------------------------------------------------------------------------
// Host pieces (#1196): pinned host memory on a GPU's NUMA node, each piece a physical
// allocation of its own mapped twice: at a range of its own (where its copies read and write
// it) and, while it backs a lent tail's piece, at that piece's address in the KV pool, so the
// blocks there keep their address and stay readable by the device (over the link). Pooled for
// the process: pinning gigabytes again for every lend would stall the engine; the pool's
// bytes never pass the budget its caller gives.

/// A host piece: its handle, its own range and bytes, the device that reads it.
#[derive(Clone)]
struct HostPiece {
    device: usize,
    h: CUmemGenericAllocationHandle,
    va: CUdeviceptr,
    n: usize,
}

struct HostPool {
    free: Vec<HostPiece>,
    /// Bytes of every host piece made (free or backing a piece).
    bytes: usize,
}

static HOST_POOL: Mutex<HostPool> = Mutex::new(HostPool {
    free: Vec::new(),
    bytes: 0,
});

/// Unmaps and frees host piece `p` (not mapped in any KV pool).
fn host_free(p: HostPiece) {
    // SAFETY: the piece's own mapping and range, then its handle.
    unsafe {
        cuMemUnmap(p.va, p.n);
        cuMemAddressFree(p.va, p.n);
        cuMemRelease(p.h);
    }
}

/// A host piece of `n` bytes for `device`: a free one of that size, else a new one, freeing
/// other free ones while the pool would pass `budget` bytes. Fails when it still would. Whether
/// it is new.
fn host_take(device: usize, n: usize, budget: usize) -> Result<(HostPiece, bool), String> {
    let mut pool = HOST_POOL.lock().unwrap();
    if let Some(i) = pool
        .free
        .iter()
        .position(|p| p.device == device && p.n == n)
    {
        return Ok((pool.free.swap_remove(i), false));
    }
    while pool.bytes + n > budget {
        let Some(p) = pool.free.pop() else {
            return Err(format!(
                "host pieces full ({} MiB of {} MiB)",
                pool.bytes >> 20,
                budget >> 20
            ));
        };
        pool.bytes -= p.n;
        host_free(p);
    }
    let node = alloc_node(device).ok_or("no pinned host memory for the GPU through VMM")?;
    let gran = host_granularity(node).max(1);
    let prop = host_prop(node);
    let mut p = HostPiece {
        device,
        h: 0,
        va: 0,
        n,
    };
    // SAFETY: a new handle mapped into a new range of its own; on failure released again.
    unsafe {
        cu(
            cuMemCreate(&mut p.h, n, &prop, 0),
            "cuMemCreate(KV host piece)",
        )?;
        let mapped = cu(
            cuMemAddressReserve(&mut p.va, n, gran, 0, 0),
            "cuMemAddressReserve(KV host piece)",
        )
        .and_then(|()| cu(cuMemMap(p.va, n, 0, p.h, 0), "cuMemMap(KV host piece)"));
        if let Err(e) = mapped {
            if p.va != 0 {
                cuMemAddressFree(p.va, n);
            }
            cuMemRelease(p.h);
            return Err(e);
        }
        let a = access(CU_MEM_LOCATION_TYPE_DEVICE, device as i32);
        if let Err(e) = cu(
            cuMemSetAccess(p.va, n, &a, 1),
            "cuMemSetAccess(KV host piece)",
        ) {
            host_free(p);
            return Err(e);
        }
    }
    pool.bytes += n;
    Ok((p, true))
}

/// Gives host piece `p` (no longer mapped in a KV pool) back to the pool.
fn host_give(p: HostPiece) {
    HOST_POOL.lock().unwrap().free.push(p);
}

/// Whether `--kv-vmm` tensor `t`'s pieces can be backed by host pieces (#1196): the driver
/// maps pinned host memory through VMM for its GPU (on its NUMA node, or of no node where it
/// has none: [`alloc_node`]), in granules that divide the pieces' (the device's).
pub fn kv_vmm_host_ok(t: Tensor<'_>) -> bool {
    let Some((b, _)) = vmm_of(t) else {
        return false;
    };
    // A GPU with no host NUMA node: host memory of no node (`alloc_node`).
    let Some(node) = alloc_node(b.device) else {
        return false;
    };
    if use_device(b.device).is_err() {
        return false;
    }
    let dg = granularity(CU_MEM_LOCATION_TYPE_DEVICE, b.device as i32);
    let hg = host_granularity(node);
    dg > 0 && hg > 0 && dg.is_multiple_of(hg)
}

/// The `--kv-vmm` buffer of tensor `t` and its offset in it, if `t` lives in one, or the pieces
/// of a tiered tensor's VRAM part ([`TieredBuffer::pieces`]).
fn vmm_of(t: Tensor<'_>) -> Option<(&'static mut VmmBuffer, usize)> {
    // SAFETY: reading a live tensor's buffer; a buffer whose type is a registered VmmType has
    // a VmmBuffer as its context.
    unsafe {
        let raw = t.raw();
        let buffer = (*raw).buffer;
        if buffer.is_null() || !(*raw).view_src.is_null() {
            return None;
        }
        if let Some(b) = tiered_of(t) {
            let p = (*b).pieces.as_mut()?;
            let off = ((*raw).data as u64 - p.va) as usize;
            return Some((p, off));
        }
        let buft = (*buffer).buft;
        let ours = VMM_TYPES
            .0
            .lock()
            .unwrap()
            .iter()
            .any(|ty| std::ptr::eq(&ty.buft, buft));
        if !ours {
            return None;
        }
        let b = vmm_buffer(buffer);
        let off = ((*raw).data as u64 - b.va) as usize;
        Some((b, off))
    }
}

/// The KV lend (#814): unmaps and frees the VRAM of the pieces of `--kv-vmm` tensor `t` that
/// lie wholly within bytes `from..to` of it, after the device finished everything queued.
/// Returns those pieces (offset from `t`'s start, bytes), ascending, and its times. Nothing may read the
/// bytes of a piece left without memory until [`kv_vmm_remap`] backs it again.
///
/// #1196: the pieces at the offsets in `host` (from `t`'s start, ascending) keep their bytes
/// instead: copied into host pieces (at most `budget` bytes of them in the process) that are
/// then mapped in their place, so the blocks there keep their address and contents. A piece
/// already in host memory and not in `host` goes back to the pool. On an error, each piece is
/// either as it was, in host memory with its bytes, or without memory.
pub fn kv_vmm_unmap(
    t: Tensor<'_>,
    from: usize,
    to: usize,
    host: &[usize],
    budget: usize,
) -> Result<(Vec<(usize, usize)>, UnmapTimes), String> {
    let (b, at) = vmm_of(t).ok_or("not a --kv-vmm tensor")?;
    let (from, to) = (at + from, at + to);
    let lent = |p: &Piece| p.off >= from && p.off + p.n <= to;
    let wanted = |p: &Piece| host.binary_search(&(p.off - at)).is_ok();
    use_device(b.device)?;
    let mut times = UnmapTimes::default();
    let t0 = Instant::now();
    // SAFETY: waits for every queued kernel (one of an earlier step may still read a piece),
    // then copies, unmaps and frees pieces of this buffer only.
    unsafe {
        rt(cudaDeviceSynchronize(), "cudaDeviceSynchronize")?;
        times.gpu = t0.elapsed();
        let t0 = Instant::now();
        // The host copies first, all queued, then waited for: VRAM is unmapped only after.
        let mut copies: Vec<(usize, HostPiece)> = Vec::new();
        let queued = (|| {
            for (i, p) in b.maps.iter().enumerate() {
                if !lent(p) || !wanted(p) || !matches!(p.back, Back::Vram(_)) {
                    continue;
                }
                let t = Instant::now();
                let (hp, new) = host_take(b.device, p.n, budget)?;
                if new {
                    times.pin += t.elapsed();
                    times.pinned += p.n;
                }
                let r = rt(
                    cudaMemcpyAsync(
                        hp.va as *mut c_void,
                        (b.va + p.off as u64) as *const c_void,
                        p.n,
                        CUDA_MEMCPY_DEFAULT,
                        null_mut(),
                    ),
                    "cudaMemcpyAsync(KV piece to host)",
                );
                copies.push((i, hp));
                r?;
            }
            rt(cudaDeviceSynchronize(), "cudaDeviceSynchronize")
        })();
        if let Err(e) = queued {
            // No copy may still write a piece that goes back to the pool.
            cudaDeviceSynchronize();
            for (_, hp) in copies {
                host_give(hp);
            }
            return Err(e);
        }
        times.copy = t0.elapsed().saturating_sub(times.pin);
        let t0 = Instant::now();
        let mut copies = copies.into_iter().peekable();
        let mut out = Vec::new();
        // Every error exit leaves the copies not yet mapped in `copies`; they go back to the
        // pool below, so a failed shrink never shrinks the host budget for good.
        let mut walk = || -> Result<(), String> {
            for (i, p) in b.maps.iter_mut().enumerate() {
                if !lent(p) {
                    continue;
                }
                out.push((p.off - at, p.n));
                let va = b.va + p.off as u64;
                let copy = copies.next_if(|c| c.0 == i).map(|c| c.1);
                match std::mem::replace(&mut p.back, Back::None) {
                    Back::None => {}
                    Back::Vram(h) => {
                        let unmapped = cu(cuMemUnmap(va, p.n), "cuMemUnmap(KV pool)");
                        if let Err(e) = unmapped {
                            p.back = Back::Vram(h);
                            if let Some(hp) = copy {
                                host_give(hp);
                            }
                            return Err(e);
                        }
                        cuMemRelease(h);
                        if let Some(hp) = copy {
                            let mapped = cu(cuMemMap(va, p.n, 0, hp.h, 0), "cuMemMap(KV host)");
                            if let Err(e) = mapped {
                                host_give(hp);
                                return Err(e);
                            }
                            let a = access(CU_MEM_LOCATION_TYPE_DEVICE, b.device as i32);
                            let r = cu(cuMemSetAccess(va, p.n, &a, 1), "cuMemSetAccess(KV host)");
                            if let Err(e) = r {
                                cuMemUnmap(va, p.n);
                                host_give(hp);
                                return Err(e);
                            }
                            p.back = Back::Host(hp);
                        }
                    }
                    Back::Host(hp) if wanted(p) => p.back = Back::Host(hp),
                    Back::Host(hp) => {
                        if let Err(e) = cu(cuMemUnmap(va, p.n), "cuMemUnmap(KV host)") {
                            p.back = Back::Host(hp);
                            return Err(e);
                        }
                        host_give(hp);
                    }
                }
            }
            Ok(())
        };
        let walked = walk();
        for (_, hp) in copies {
            host_give(hp);
        }
        times.map = t0.elapsed();
        walked.map(|()| (out, times))
    }
}

/// What [`kv_vmm_remap`] mapped: bytes backed by VRAM again, of them those copied back from
/// host memory, and bytes left in (or backed by) host memory for want of VRAM (#1216).
/// `fresh` (#1399): the pieces it backed with new VRAM where they had none, which
/// [`kv_vmm_undo`] unmaps again when a later tensor of the same grow fails.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Remapped {
    pub vram: usize,
    pub restored: usize,
    pub host: usize,
    pub fresh: Vec<usize>,
}

/// Backs every piece of `--kv-vmm` tensor `t` that [`kv_vmm_unmap`] left without memory with
/// new, zeroed VRAM, and every piece it left in host memory with new VRAM holding its bytes
/// (the host piece goes back to the pool), done before this returns.
///
/// `host_below` (#1216): with `Some(reserve)`, a piece takes VRAM only while the device has
/// at least its bytes and `reserve` more free (and the allocation succeeds); otherwise it is
/// backed by a zeroed host piece, or a piece already in host memory stays there with its
/// bytes. The blocks keep their address either way, so a sequence past the kept blocks is
/// served from host memory over the link instead of failing for want of VRAM. `None`: VRAM
/// or an error, as before.
///
/// `upto` (#37): only the pieces that start below this many bytes of `t` are backed; the
/// rest stay as they are (`usize::MAX`: every piece).
///
/// `floor` (#1399, `--keep-vram-free`, with no fallback: `host_below` `None`): a new piece takes
/// VRAM only while the device has its bytes and `floor` more free, else the remap fails (0:
/// as before).
pub fn kv_vmm_remap(
    t: Tensor<'_>,
    host_below: Option<usize>,
    upto: usize,
    floor: usize,
) -> Result<Remapped, String> {
    let (b, at) = vmm_of(t).ok_or("not a --kv-vmm tensor")?;
    let end = at + t.nbytes().min(upto);
    use_device(b.device)?;
    let ours = |p: &Piece| p.off >= at && p.off < end;
    if b.maps
        .iter()
        .any(|p| ours(p) && matches!(p.back, Back::Host(_)))
    {
        // SAFETY: nothing queued may still read a host piece's mapping, unmapped below.
        rt(unsafe { cudaDeviceSynchronize() }, "cudaDeviceSynchronize")?;
    }
    let device = b.device;
    // New pieces are new allocations: the lent slots' VRAM waiting for a step buffer makes way
    // for them first.
    let need: usize = b
        .maps
        .iter()
        .filter(|p| ours(p) && !matches!(p.back, Back::Vram(_)))
        .map(|p| p.n)
        .sum();
    if need > 0 {
        super::lent_pool::make_raw(device, need);
    }
    // Whether a piece of `n` bytes may take VRAM (always without a fallback or a reserve: it
    // goes to host memory only once VRAM fails it). Without a fallback, `floor` stays free.
    let room = |n: usize| match host_below.unwrap_or(floor) {
        0 => true,
        reserve => free_vram(device).is_ok_and(|f| f >= n.saturating_add(reserve)),
    };
    let mut out = Remapped::default();
    let mut done: Vec<HostPiece> = Vec::new();
    // Pieces this call backed with new VRAM where they had none: undone on an error (#1399),
    // so a failed remap leaves no VRAM the lend does not count.
    let mut fresh: Vec<usize> = Vec::new();
    let r = (|| {
        for i in 0..b.maps.len() {
            let p = &mut b.maps[i];
            if !ours(p) {
                continue;
            }
            let (va, n) = (b.va + p.off as u64, p.n);
            match std::mem::replace(&mut p.back, Back::None) {
                Back::Vram(h) => p.back = Back::Vram(h),
                Back::None => {
                    let vram = if room(n) {
                        b.back(i, true)
                    } else {
                        Err(format!(
                            "no VRAM for the KV pools' tail beside --keep-vram-free ({} MiB)",
                            floor >> 20
                        ))
                    };
                    match vram {
                        Ok(()) => {
                            out.vram += n;
                            fresh.push(i);
                        }
                        // Mapped but not zeroed (or no fallback): an error, as before.
                        Err(e) if host_below.is_none() || !matches!(b.maps[i].back, Back::None) => {
                            return Err(e);
                        }
                        Err(_) => {
                            b.back_host(i, true)?;
                            out.host += n;
                        }
                    }
                }
                Back::Host(hp) if !room(n) => {
                    // No VRAM for it: it stays in host memory, bytes and all.
                    b.maps[i].back = Back::Host(hp);
                    out.host += n;
                }
                Back::Host(hp) => {
                    // SAFETY: the host piece stays readable at its own range for the copy.
                    if let Err(e) = cu(unsafe { cuMemUnmap(va, n) }, "cuMemUnmap(KV host)") {
                        b.maps[i].back = Back::Host(hp);
                        return Err(e);
                    }
                    if let Err(e) = b.back(i, false) {
                        if host_below.is_some() {
                            // SAFETY: the piece has nothing mapped again; the host piece kept
                            // its bytes.
                            if unsafe { map_host(device, va, &hp) }.is_ok() {
                                b.maps[i].back = Back::Host(hp);
                                out.host += n;
                                continue;
                            }
                        }
                        // Its bytes are lost: zeroed VRAM if any, as a lend that kept none.
                        host_give(hp);
                        return Err(e);
                    }
                    // SAFETY: both ranges are mapped for the device, `n` bytes each.
                    let c = rt(
                        unsafe {
                            cudaMemcpyAsync(
                                va as *mut c_void,
                                hp.va as *const c_void,
                                n,
                                CUDA_MEMCPY_DEFAULT,
                                null_mut(),
                            )
                        },
                        "cudaMemcpyAsync(KV piece from host)",
                    );
                    done.push(hp);
                    c?;
                    out.vram += n;
                    out.restored += n;
                }
            }
        }
        Ok(())
    })();
    // SAFETY: the zeroing and copies above are done before any step can use the blocks, and
    // before the host pieces they read go back to the pool.
    let synced = rt(unsafe { cudaDeviceSynchronize() }, "cudaDeviceSynchronize");
    for hp in done {
        host_give(hp);
    }
    if r.is_err() {
        undo_fresh(b, &fresh);
    }
    r?;
    synced?;
    out.fresh = fresh;
    Ok(out)
}

/// Unmaps and frees the pieces `fresh` of `b` ([`Remapped::fresh`]) that VRAM backs, leaving
/// them without memory as before the remap that mapped them.
fn undo_fresh(b: &mut VmmBuffer, fresh: &[usize]) {
    for &i in fresh {
        let Some(p) = b.maps.get_mut(i) else { continue };
        if let Back::Vram(h) = std::mem::replace(&mut p.back, Back::None) {
            // SAFETY: a piece a remap mapped that nothing reads yet (the lend's bookkeeping
            // did not count it); the device finished the remap's zeroing.
            unsafe {
                cuMemUnmap(b.va + p.off as u64, p.n);
                cuMemRelease(h);
            }
        }
    }
}

/// Undoes a [`kv_vmm_remap`] of `--kv-vmm` tensor `t` that succeeded when a later tensor of the
/// same grow failed (#1399): the pieces it backed with new VRAM (`fresh`) are without memory
/// again; pieces mapped before it stay as they are.
pub fn kv_vmm_undo(t: Tensor<'_>, fresh: &[usize]) -> Result<(), String> {
    let (b, _) = vmm_of(t).ok_or("not a --kv-vmm tensor")?;
    if fresh.is_empty() {
        return Ok(());
    }
    use_device(b.device)?;
    // SAFETY: nothing queued may still use the pieces unmapped below.
    rt(unsafe { cudaDeviceSynchronize() }, "cudaDeviceSynchronize")?;
    undo_fresh(b, fresh);
    Ok(())
}

/// The bytes of `--kv-vmm` tensor `t`'s pieces that start below `upto` bytes of it and have no
/// VRAM now: what [`kv_vmm_remap`] would map there (#1399); 0 for another tensor.
pub fn kv_vmm_unbacked(t: Tensor<'_>, upto: usize) -> usize {
    let Some((b, at)) = vmm_of(t) else {
        return 0;
    };
    let end = at + t.nbytes().min(upto);
    (b.maps.iter())
        .filter(|p| p.off >= at && p.off < end && !matches!(p.back, Back::Vram(_)))
        .map(|p| p.n)
        .sum()
}

fn vmm_type<'a>(buft: ffi::ggml_backend_buffer_type_t) -> &'a VmmType {
    // SAFETY: the context is the registered VmmType.
    unsafe { &*((*buft).context as *const VmmType) }
}

fn vmm_buffer<'a>(buffer: ffi::ggml_backend_buffer_t) -> &'a mut VmmBuffer {
    // SAFETY: the context is the boxed VmmBuffer of this buffer.
    unsafe { &mut *((*buffer).context as *mut VmmBuffer) }
}

unsafe extern "C" fn vmm_name(buft: ffi::ggml_backend_buffer_type_t) -> *const c_char {
    vmm_type(buft).name.as_ptr()
}

unsafe extern "C" fn vmm_alignment(buft: ffi::ggml_backend_buffer_type_t) -> usize {
    vmm_type(buft).gran
}

/// Whole granules per tensor: no two tensors share one, so each maps its own.
unsafe extern "C" fn vmm_alloc_size(
    buft: ffi::ggml_backend_buffer_type_t,
    t: *const ffi::ggml_tensor,
) -> usize {
    // SAFETY: a live tensor.
    round_up(unsafe { ffi::ggml_nbytes(t) }, vmm_type(buft).gran)
}

unsafe extern "C" fn vmm_alloc(
    buft: ffi::ggml_backend_buffer_type_t,
    size: usize,
) -> ffi::ggml_backend_buffer_t {
    let ty = vmm_type(buft);
    let size = round_up(size.max(1), ty.gran);
    if let Err(e) = use_device(ty.device) {
        set_error(e);
        return null_mut();
    }
    let mut va: CUdeviceptr = 0;
    // SAFETY: reserves a range; nothing is mapped until the tensors are placed.
    if let Err(e) = cu(
        unsafe { cuMemAddressReserve(&mut va, size, ty.gran, 0, 0) },
        "cuMemAddressReserve(KV pool)",
    ) {
        set_error(e);
        return null_mut();
    }
    let b = Box::new(VmmBuffer {
        device: ty.device,
        va,
        size,
        maps: Vec::new(),
    });
    let iface = ffi::ggml_backend_buffer_i {
        free_buffer: Some(vmm_free),
        get_base: Some(vmm_base),
        init_tensor: Some(vmm_init_tensor),
        memset_tensor: Some(vmm_memset),
        set_tensor: Some(vmm_set),
        get_tensor: Some(vmm_get),
        set_tensor_2d: None,
        get_tensor_2d: None,
        cpy_tensor: None,
        clear: Some(vmm_clear),
        reset: None,
    };
    // SAFETY: ggml takes the interface and the boxed context (freed by vmm_free).
    unsafe { ffi::ggml_backend_buffer_init(buft, iface, Box::into_raw(b) as *mut c_void, size) }
}

unsafe extern "C" fn vmm_free(buffer: ffi::ggml_backend_buffer_t) {
    let b = vmm_buffer(buffer);
    // SAFETY: no kernel may still read the range; then frees the box handed to ggml.
    unsafe {
        // The caller's device back after the release (#125).
        let on = OnDevice::new(b.device);
        cudaDeviceSynchronize();
        b.release();
        drop(on);
        drop(Box::from_raw((*buffer).context as *mut VmmBuffer));
    }
}

unsafe extern "C" fn vmm_base(buffer: ffi::ggml_backend_buffer_t) -> *mut c_void {
    vmm_buffer(buffer).va as *mut c_void
}

/// Maps a tensor's granules as ggml places it, in pieces of at most [`KV_VMM_CHUNK`] bytes.
/// Views share their source's memory, aliases the memory they are placed over.
unsafe extern "C" fn vmm_init_tensor(
    buffer: ffi::ggml_backend_buffer_t,
    t: *mut ffi::ggml_tensor,
) -> ffi::ggml_status {
    // SAFETY: a live tensor of this buffer.
    let (view, data, nbytes) = unsafe {
        (
            !(*t).view_src.is_null(),
            (*t).data as u64,
            ffi::ggml_nbytes(t),
        )
    };
    if view || nbytes == 0 {
        return ffi::ggml_status_GGML_STATUS_SUCCESS;
    }
    // SAFETY: the buffer's type is a VmmType.
    let ty = vmm_type(unsafe { (*buffer).buft });
    let b = vmm_buffer(buffer);
    let off = (data - b.va) as usize;
    if is_alias(b.maps.iter().map(|p| (p.off, p.n)), off, nbytes) {
        return ffi::ggml_status_GGML_STATUS_SUCCESS;
    }
    let bytes = round_up(nbytes, ty.gran);
    let done = pieces(off, bytes, ty.gran, KV_VMM_CHUNK)
        .into_iter()
        .try_for_each(|(at, n)| b.map(at, n));
    match done {
        Ok(()) => ffi::ggml_status_GGML_STATUS_SUCCESS,
        Err(e) => {
            tracing::error!(device = ty.device, "KV pool (--kv-vmm): {e}");
            set_error(e);
            ffi::ggml_status_GGML_STATUS_ALLOC_FAILED
        }
    }
}

unsafe extern "C" fn vmm_memset(
    buffer: ffi::ggml_backend_buffer_t,
    t: *mut ffi::ggml_tensor,
    v: u8,
    off: usize,
    n: usize,
) {
    // SAFETY: a range of the tensor, mapped for the device.
    unsafe {
        cudaSetDevice(vmm_buffer(buffer).device as c_int);
        cudaMemset(
            ((*t).data as *mut u8).add(off) as *mut c_void,
            v as c_int,
            n,
        );
    }
}

unsafe extern "C" fn vmm_set(
    buffer: ffi::ggml_backend_buffer_t,
    t: *mut ffi::ggml_tensor,
    data: *const c_void,
    off: usize,
    n: usize,
) {
    // SAFETY: as above.
    unsafe {
        cudaSetDevice(vmm_buffer(buffer).device as c_int);
        cudaMemcpy(
            ((*t).data as *mut u8).add(off) as *mut c_void,
            data,
            n,
            CUDA_MEMCPY_DEFAULT,
        );
    }
}

unsafe extern "C" fn vmm_get(
    buffer: ffi::ggml_backend_buffer_t,
    t: *const ffi::ggml_tensor,
    data: *mut c_void,
    off: usize,
    n: usize,
) {
    // SAFETY: as above.
    unsafe {
        cudaSetDevice(vmm_buffer(buffer).device as c_int);
        cudaMemcpy(
            data,
            ((*t).data as *const u8).add(off) as *const c_void,
            n,
            CUDA_MEMCPY_DEFAULT,
        );
    }
}

unsafe extern "C" fn vmm_clear(buffer: ffi::ggml_backend_buffer_t, v: u8) {
    let b = vmm_buffer(buffer);
    // SAFETY: the mapped pieces only (the rest of the range has no memory behind it).
    unsafe {
        cudaSetDevice(b.device as c_int);
        b.fill(v);
        cudaDeviceSynchronize();
    }
}

/// The buffer type of CUDA device `device`'s KV pools under `--kv-vmm`: a reserved virtual
/// range per buffer, each tensor on a granule of its own and backed by VRAM allocations of at
/// most [`KV_VMM_CHUNK`] bytes (see the module). Fails where the device has no virtual memory
/// management.
pub fn kv_vmm_type(device: usize) -> Result<BufferType, String> {
    let caps = caps(device).ok_or("cannot query the GPU")?;
    if !caps.vmm || caps.device_granularity == 0 {
        return Err(format!(
            "CUDA{device} has no virtual memory management (cuMemCreate)"
        ));
    }
    let mut list = VMM_TYPES.0.lock().unwrap();
    if let Some(t) = list.iter_mut().find(|t| t.device == device) {
        return Ok(BufferType(NonNull::from(&mut t.buft)));
    }
    let t: &'static mut VmmType = Box::leak(Box::new(VmmType {
        device,
        gran: caps.device_granularity.max(256),
        name: CString::new(format!("CUDA{device}_KvVmm")).unwrap(),
        buft: ffi::ggml_backend_buffer_type {
            iface: ffi::ggml_backend_buffer_type_i {
                get_name: Some(vmm_name),
                alloc_buffer: Some(vmm_alloc),
                alloc_buffer_n: None,
                get_alignment: Some(vmm_alignment),
                get_max_size: None,
                get_alloc_size: Some(vmm_alloc_size),
                get_alloc_size_n: None,
                is_host: None,
            },
            // SAFETY: the CUDA device of ggml's own buffer type for it.
            device: unsafe {
                ffi::ggml_backend_buft_get_device(ffi::ggml_backend_cuda_buffer_type(
                    device as c_int,
                ))
            },
            context: null_mut(),
        },
    }));
    t.buft.context = t as *mut VmmType as *mut c_void;
    let buft = BufferType(NonNull::from(&mut t.buft));
    list.push(t);
    Ok(buft)
}
