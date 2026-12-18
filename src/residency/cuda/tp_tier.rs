//! Host tiers of tensor-parallel KV caches (#317): each GPU's slice of a cache tensor is one
//! virtual range whose first rows are VRAM and the rest pinned memory on the GPU's host NUMA
//! node, so ggml's ops read a row through the same pointer wherever it lives (as
//! [`super::tiered_rows`] does for a one-GPU cache).
//!
//! ggml's meta buffer type allocates each GPU's slices with that GPU's own buffer type
//! (`ggml_backend_dev_buffer_type`), so the meta device for such a cache is made over wrappers
//! of the CUDA devices that differ from them only there: the wrapper's buffer type below.
//!
//! An alias type's buffers are the range of the live buffer of the same GPU and size, with no
//! memory of their own: a second meta buffer over the same cache, whose tensors another kind
//! of graph views. A meta buffer drops the per-device copies of the views one graph made when
//! another graph that views it runs, and Legion then re-initializes the whole graph (see
//! `Context::reinit_where`); the MTP head's graphs view the cache through the alias, so the
//! target's and the head's graphs, which alternate every step, keep theirs.

use super::*;
use crate::ggml::Device;

/// One GPU's tiered buffer type: tensors get `hbm_rows` rows in VRAM (rounded up to the
/// mapping granule), the rest on host node `node`; with `slot_rows`, each slot of that many
/// rows does.
struct TierType {
    device: usize,
    node: u32,
    hbm_rows: usize,
    slot_rows: usize,
    /// An alias: buffers over the live buffer of the same GPU and size.
    alias: bool,
    /// Slots whose host rows are mapped as their sequences grow ([`tp_tier_back`]), not all
    /// at once: slots whose whole context the host could not hold (#1131).
    lazy: bool,
    /// With `lazy`: VRAM chunks per tensor that the slots share past their own VRAM rows
    /// ([`LazySlots::pool`], #1159).
    lend: usize,
    gran: usize,
    name: CString,
    buft: ffi::ggml_backend_buffer_type,
    /// The CUDA device with this buffer type in its place.
    dev: ffi::ggml_backend_device,
}

static TIER_TYPES: Registry<TierType> = Registry(Mutex::new(Vec::new()));

/// The live (not alias) buffers: GPU, range, size; most recent last.
static LIVE: Mutex<Vec<(usize, CUdeviceptr, usize)>> = Mutex::new(Vec::new());

/// A buffer: a reserved range, mapped tensor by tensor as ggml places them.
struct TierBuffer {
    device: usize,
    va: CUdeviceptr,
    size: usize,
    /// Mapped pieces: offset, bytes, physical handle.
    maps: Vec<(usize, usize, CUmemGenericAllocationHandle)>,
    /// Another buffer's range (an alias type's): nothing to map or free.
    alias: bool,
    /// A lazy type's slots (see [`TierType::lazy`]).
    lazy: Option<LazySlots>,
}

/// Rows of a lazy slot backed at once: [`tp_tier_back`] rounds up to them.
pub const LAZY_CHUNK_ROWS: usize = 4096;

/// A lazy tier buffer's slots: their VRAM rows are mapped with the tensors, their host rows as
/// [`tp_tier_back`] asks. Until then a host chunk ([`LAZY_CHUNK_ROWS`] rows) maps one shared
/// zeroed piece of host memory: attention reads a batch's longest span in every sequence's slot
/// (masked, by an exact 0 weight), so each slot's whole range must hold finite numbers, and
/// nothing writes to rows past a sequence's own.
///
/// A chunk past a slot's own VRAM rows is backed by host memory or, while the pool has some, by
/// one of the VRAM chunks the slots share (#1159): the running sequences' context then uses the
/// VRAM that idle slots' fixed share would leave empty. Moving a chunk between VRAM and the host
/// copies its rows, so only where the rows live changes, never their values.
struct LazySlots {
    slot_rows: usize,
    node: u32,
    /// Per tensor: its offset in the range, its row bytes and each slot's VRAM bytes.
    tensors: Vec<(usize, usize, usize)>,
    /// Per tensor and slot: the chunks backed past the slot's VRAM rows, in order (the shared
    /// zeros past them), each its own piece: its handle and whether it is a VRAM chunk of
    /// `pool`'s (else pinned host memory of its own).
    chunks: Vec<Vec<Vec<(CUmemGenericAllocationHandle, bool)>>>,
    /// Per tensor: its VRAM chunks no slot holds.
    pool: Vec<Vec<CUmemGenericAllocationHandle>>,
    /// Per tensor: the most VRAM chunks it was lent, in the pool or held by slots (#1401):
    /// [`tp_tier_refill`] takes back up to this many after [`tp_tier_reclaim`] gave some up.
    cap: Vec<usize>,
    /// Per slot: the shared VRAM chunks the scheduler lent it at its last backing
    /// ([`tp_tier_back`]; 0 once trimmed), so [`tp_tier_unlent`] sees those the host holds.
    lent: Vec<usize>,
    /// The shared zeroed pieces: bytes, handle.
    zeros: Vec<(usize, CUmemGenericAllocationHandle)>,
}

impl LazySlots {
    /// Tensor `t`'s slot `s`'s VRAM chunks of the pool.
    fn in_vram(&self, t: usize, s: usize) -> usize {
        self.chunks[t][s].iter().filter(|c| c.1).count()
    }

    /// Tensor `t`'s VRAM chunks: in the pool and held by slots.
    fn vram_chunks(&self, t: usize) -> usize {
        self.pool[t].len()
            + (0..self.chunks[t].len())
                .map(|s| self.in_vram(t, s))
                .sum::<usize>()
    }

    /// Tensor `t`'s most VRAM chunks of use: one per chunk of every slot past its own VRAM rows.
    fn max_chunks(&self, t: usize) -> usize {
        let (_, row, vram) = self.tensors[t];
        let chunk = LAZY_CHUNK_ROWS * row;
        let per_slot = (self.slot_rows * row).saturating_sub(vram) / chunk.max(1);
        per_slot * self.chunks[t].len()
    }
}

/// The live lazy tier buffers (their [`TierBuffer`] boxes).
static LAZY: Mutex<Vec<usize>> = Mutex::new(Vec::new());

impl TierBuffer {
    fn release(&self) {
        // SAFETY: only what this buffer mapped and reserved.
        unsafe {
            for &(off, n, h) in &self.maps {
                cuMemUnmap(self.va + off as u64, n);
                cuMemRelease(h);
            }
            if let Some(l) = &self.lazy {
                for (t, &(off, row, vram)) in l.tensors.iter().enumerate() {
                    let (slot, chunk) = (l.slot_rows * row, LAZY_CHUNK_ROWS * row);
                    for (s, held) in l.chunks[t].iter().enumerate() {
                        // Its own chunks and the shared zeros past them, each mapped on its own.
                        for at in (vram..slot).step_by(chunk) {
                            cuMemUnmap(self.va + (off + s * slot + at) as u64, chunk);
                        }
                        for &(h, _) in held {
                            cuMemRelease(h);
                        }
                    }
                }
                for &h in l.pool.iter().flatten() {
                    cuMemRelease(h);
                }
                for &(_, h) in &l.zeros {
                    cuMemRelease(h);
                }
            }
            cuMemAddressFree(self.va, self.size);
        }
    }

    /// Backs `n` bytes at `off` with new memory at `location` and lets the device use them.
    fn map(&mut self, off: usize, n: usize, location: (u32, i32)) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let h = self.map_piece(off, n, location)?;
        self.maps.push((off, n, h));
        Ok(())
    }

    /// [`Self::map`] without keeping the piece in `maps`: the caller keeps its handle.
    fn map_piece(
        &self,
        off: usize,
        n: usize,
        location: (u32, i32),
    ) -> Result<CUmemGenericAllocationHandle, String> {
        let prop = alloc_prop(location.0, location.1);
        let mut h: CUmemGenericAllocationHandle = 0;
        // SAFETY: a new allocation mapped into this buffer's reserved range.
        unsafe {
            cu(cuMemCreate(&mut h, n, &prop, 0), "cuMemCreate(KV tier)")?;
            if let Err(e) = cu(
                cuMemMap(self.va + off as u64, n, 0, h, 0),
                "cuMemMap(KV tier)",
            ) {
                cuMemRelease(h);
                return Err(e);
            }
            let a = access(CU_MEM_LOCATION_TYPE_DEVICE, self.device as i32);
            if let Err(e) = cu(
                cuMemSetAccess(self.va + off as u64, n, &a, 1),
                "cuMemSetAccess(KV tier)",
            ) {
                cuMemUnmap(self.va + off as u64, n);
                cuMemRelease(h);
                return Err(e);
            }
        }
        Ok(h)
    }
}

fn tier_type<'a>(buft: ffi::ggml_backend_buffer_type_t) -> &'a TierType {
    // SAFETY: the context is the registered TierType.
    unsafe { &*((*buft).context as *const TierType) }
}

fn tier_buffer<'a>(buffer: ffi::ggml_backend_buffer_t) -> &'a mut TierBuffer {
    // SAFETY: the context is the boxed TierBuffer of this buffer.
    unsafe { &mut *((*buffer).context as *mut TierBuffer) }
}

unsafe extern "C" fn tier_name(buft: ffi::ggml_backend_buffer_type_t) -> *const c_char {
    tier_type(buft).name.as_ptr()
}

unsafe extern "C" fn tier_alignment(buft: ffi::ggml_backend_buffer_type_t) -> usize {
    tier_type(buft).gran
}

/// Whole granules per tensor: no two tensors share one, so each maps its own.
unsafe extern "C" fn tier_alloc_size(
    buft: ffi::ggml_backend_buffer_type_t,
    t: *const ffi::ggml_tensor,
) -> usize {
    // SAFETY: a live tensor.
    round_up(unsafe { ffi::ggml_nbytes(t) }, tier_type(buft).gran)
}

unsafe extern "C" fn tier_alloc(
    buft: ffi::ggml_backend_buffer_type_t,
    size: usize,
) -> ffi::ggml_backend_buffer_t {
    let ty = tier_type(buft);
    let size = round_up(size.max(1), ty.gran);
    if let Err(e) = use_device(ty.device) {
        set_error(e);
        return null_mut();
    }
    let mut va: CUdeviceptr = 0;
    if ty.alias {
        let live = LIVE.lock().unwrap();
        match live.iter().rev().find(|l| l.0 == ty.device && l.2 == size) {
            Some(l) => va = l.1,
            None => {
                set_error(format!(
                    "KV tier alias: no live {size}-byte buffer on CUDA{}",
                    ty.device
                ));
                return null_mut();
            }
        }
    } else {
        // SAFETY: reserves a range; nothing is mapped until the tensors are placed.
        if let Err(e) = cu(
            unsafe { cuMemAddressReserve(&mut va, size, ty.gran, 0, 0) },
            "cuMemAddressReserve(KV tier)",
        ) {
            set_error(e);
            return null_mut();
        }
        LIVE.lock().unwrap().push((ty.device, va, size));
    }
    let b = Box::new(TierBuffer {
        device: ty.device,
        va,
        size,
        maps: Vec::new(),
        alias: ty.alias,
        lazy: (ty.lazy && !ty.alias).then(|| LazySlots {
            slot_rows: ty.slot_rows,
            node: ty.node,
            tensors: Vec::new(),
            chunks: Vec::new(),
            pool: Vec::new(),
            cap: Vec::new(),
            lent: Vec::new(),
            zeros: Vec::new(),
        }),
    });
    if b.lazy.is_some() {
        LAZY.lock().unwrap().push(&*b as *const TierBuffer as usize);
    }
    let iface = ffi::ggml_backend_buffer_i {
        free_buffer: Some(tier_free),
        get_base: Some(tier_base),
        init_tensor: Some(tier_init_tensor),
        memset_tensor: Some(tier_memset),
        set_tensor: Some(tier_set),
        get_tensor: Some(tier_get),
        set_tensor_2d: Some(tier_set_2d),
        get_tensor_2d: Some(tier_get_2d),
        cpy_tensor: None,
        clear: Some(tier_clear),
        reset: None,
    };
    // SAFETY: ggml takes the interface and the boxed context (freed by tier_free).
    unsafe { ffi::ggml_backend_buffer_init(buft, iface, Box::into_raw(b) as *mut c_void, size) }
}

unsafe extern "C" fn tier_free(buffer: ffi::ggml_backend_buffer_t) {
    let b = tier_buffer(buffer);
    if !b.alias {
        LIVE.lock().unwrap().retain(|l| l.1 != b.va);
    }
    if b.lazy.is_some() {
        let me = &*b as *const TierBuffer as usize;
        LAZY.lock().unwrap().retain(|&p| p != me);
    }
    // SAFETY: no kernel may still read the range; then frees the box handed to ggml.
    unsafe {
        if !b.alias {
            // The caller's device back after the release (#125).
            let _on = OnDevice::new(b.device);
            cudaDeviceSynchronize();
            b.release();
        }
        drop(Box::from_raw((*buffer).context as *mut TierBuffer));
    }
}

unsafe extern "C" fn tier_base(buffer: ffi::ggml_backend_buffer_t) -> *mut c_void {
    tier_buffer(buffer).va as *mut c_void
}

/// Maps a tensor's granules as ggml places it: its first `hbm_rows` rows in VRAM, the rest on
/// the host node; or each of its slots of `slot_rows` rows so. A slot need not be whole
/// granules (a q8_0 row is 17/16 of a power of two): a granule is in VRAM when it lies within
/// a slot's first `hbm_rows` rows, so a slot may keep a granule's rows less there. Views share
/// their source's memory.
unsafe extern "C" fn tier_init_tensor(
    buffer: ffi::ggml_backend_buffer_t,
    t: *mut ffi::ggml_tensor,
) -> ffi::ggml_status {
    // SAFETY: a live tensor of this buffer.
    let (view, data, nbytes, row) = unsafe {
        (
            !(*t).view_src.is_null(),
            (*t).data as u64,
            ffi::ggml_nbytes(t),
            (*t).nb[1],
        )
    };
    if view || nbytes == 0 || tier_buffer(buffer).alias {
        return ffi::ggml_status_GGML_STATUS_SUCCESS;
    }
    // SAFETY: the buffer's type is a TierType.
    let ty = tier_type(unsafe { (*buffer).buft });
    let b = tier_buffer(buffer);
    let off = (data - b.va) as usize;
    let bytes = round_up(nbytes, ty.gran);
    let slot = match ty.slot_rows * row {
        0 => bytes,
        n => n.min(bytes),
    };
    let host = host_location(ty.node);
    let device = (CU_MEM_LOCATION_TYPE_DEVICE, ty.device as i32);
    let done = if b.lazy.is_some() && ty.slot_rows > 0 {
        lazy_init(b, ty, off, bytes, row, slot)
    } else if ty.slot_rows == 0 {
        let vram = round_up(ty.hbm_rows * row, ty.gran).min(bytes);
        b.map(off, vram, device)
            .and_then(|_| b.map(off + vram, bytes - vram, host))
    } else {
        let vram = (ty.hbm_rows * row).min(slot);
        let in_vram = |g: usize| {
            let (start, end) = (g * ty.gran, (g + 1) * ty.gran);
            end <= start / slot * slot + vram
        };
        // Runs of granules in one place, each mapped at once.
        let n = bytes / ty.gran;
        let mut first = 0;
        (1..=n).try_for_each(|g| {
            if g < n && in_vram(g) == in_vram(first) {
                return Ok(());
            }
            let at = (first * ty.gran, (g - first) * ty.gran);
            let r = b.map(off + at.0, at.1, if in_vram(first) { device } else { host });
            first = g;
            r
        })
    };
    match done {
        Ok(()) => ffi::ggml_status_GGML_STATUS_SUCCESS,
        Err(e) => {
            tracing::error!(device = ty.device, node = ty.node, "KV tier: {e}");
            set_error(e);
            ffi::ggml_status_GGML_STATUS_ALLOC_FAILED
        }
    }
}

/// A lazy type's tensor at `off` (`bytes`, whole granules; rows of `row` bytes; slots of
/// `slot` bytes): each slot's VRAM rows mapped now, its host chunks to the shared zeros; the
/// rows past the last whole slot (pad cells) on the host now. Chunks must be whole granules, so
/// that each slot's memory is its own.
fn lazy_init(
    b: &mut TierBuffer,
    ty: &TierType,
    off: usize,
    bytes: usize,
    row: usize,
    slot: usize,
) -> Result<(), String> {
    let vram = (ty.hbm_rows * row).min(slot);
    let chunk = LAZY_CHUNK_ROWS * row;
    if chunk % ty.gran != 0 || slot % chunk != 0 || vram % chunk != 0 {
        return Err(format!(
            "lazy KV slots of {slot} bytes ({vram} in VRAM) are not whole {chunk}-byte chunks \
             of {}-byte granules",
            ty.gran
        ));
    }
    let n_slots = bytes / slot;
    let device = (CU_MEM_LOCATION_TYPE_DEVICE, ty.device as i32);
    let zero = b.zero_piece(chunk)?;
    for s in 0..n_slots {
        b.map(off + s * slot, vram, device)?;
        for at in (vram..slot).step_by(chunk) {
            b.map_handle(off + s * slot + at, chunk, zero)?;
        }
    }
    let tail = n_slots * slot;
    b.map(off + tail, bytes - tail, host_location(ty.node))?;
    let l = b.lazy.as_mut().expect("a lazy buffer");
    l.tensors.push((off, row, vram));
    l.chunks.push(vec![Vec::new(); n_slots]);
    l.pool.push(Vec::with_capacity(ty.lend));
    l.cap.push(ty.lend);
    if l.lent.len() < n_slots {
        l.lent.resize(n_slots, 0);
    }
    // The VRAM chunks the slots share (#1159), mapped where a slot takes one.
    let prop = alloc_prop(device.0, device.1);
    for _ in 0..ty.lend {
        let mut h: CUmemGenericAllocationHandle = 0;
        // SAFETY: a new allocation, kept in the pool (released with the buffer).
        cu(
            unsafe { cuMemCreate(&mut h, chunk, &prop, 0) },
            "cuMemCreate(KV tier VRAM chunk)",
        )?;
        b.lazy
            .as_mut()
            .expect("a lazy buffer")
            .pool
            .last_mut()
            .expect("just pushed")
            .push(h);
    }
    Ok(())
}

/// Zeroes the `bytes` of piece `h` through a short-lived range of its own that `device` may
/// write, the device synchronized after (the zeros land before any stream reads them).
fn zero_handle(device: usize, h: CUmemGenericAllocationHandle, bytes: usize) -> Result<(), String> {
    let mut va: CUdeviceptr = 0;
    // SAFETY: `h` mapped into a new range to be zeroed, then unmapped; the range freed.
    unsafe {
        cu(
            cuMemAddressReserve(&mut va, bytes, 0, 0, 0),
            "cuMemAddressReserve(KV tier zeros)",
        )?;
        let r = (|| {
            cu(cuMemMap(va, bytes, 0, h, 0), "cuMemMap(KV tier zeros)")?;
            let a = access(CU_MEM_LOCATION_TYPE_DEVICE, device as i32);
            let r = cu(
                cuMemSetAccess(va, bytes, &a, 1),
                "cuMemSetAccess(KV tier zeros)",
            )
            .and_then(|_| {
                rt(
                    cudaMemset(va as *mut c_void, 0, bytes),
                    "cudaMemset(KV tier zeros)",
                )
            })
            .and_then(|_| rt(cudaDeviceSynchronize(), "cudaDeviceSynchronize"));
            cuMemUnmap(va, bytes);
            r
        })();
        cuMemAddressFree(va, bytes);
        r
    }
}

impl TierBuffer {
    /// The shared zeroed host piece of `bytes` of a lazy buffer, made (and zeroed) on first use.
    fn zero_piece(&mut self, bytes: usize) -> Result<CUmemGenericAllocationHandle, String> {
        let l = self.lazy.as_ref().expect("a lazy buffer");
        if let Some(&(_, h)) = l.zeros.iter().find(|z| z.0 == bytes) {
            return Ok(h);
        }
        let node = l.node;
        let prop = host_prop(node);
        let mut h: CUmemGenericAllocationHandle = 0;
        // SAFETY: a new allocation, zeroed below (released if that fails).
        unsafe {
            cu(
                cuMemCreate(&mut h, bytes, &prop, 0),
                "cuMemCreate(KV tier zeros)",
            )?;
        }
        if let Err(e) = zero_handle(self.device, h, bytes) {
            // SAFETY: the piece just made, mapped nowhere.
            unsafe { cuMemRelease(h) };
            return Err(e);
        }
        self.lazy
            .as_mut()
            .expect("a lazy buffer")
            .zeros
            .push((bytes, h));
        Ok(h)
    }

    /// Maps shared piece `h` (`n` bytes) at `off`, which the device may then read and write.
    fn map_handle(
        &self,
        off: usize,
        n: usize,
        h: CUmemGenericAllocationHandle,
    ) -> Result<(), String> {
        let at = self.va + off as u64;
        // SAFETY: an unmapped stretch of this buffer's reserved range.
        unsafe {
            cu(cuMemMap(at, n, 0, h, 0), "cuMemMap(KV tier zeros)")?;
            let a = access(CU_MEM_LOCATION_TYPE_DEVICE, self.device as i32);
            if let Err(e) = cu(
                cuMemSetAccess(at, n, &a, 1),
                "cuMemSetAccess(KV tier zeros)",
            ) {
                cuMemUnmap(at, n);
                return Err(e);
            }
        }
        Ok(())
    }
}

/// Backs sequence slot `slot` of every lazy tier buffer up to `rows` rows (#1131): each
/// tensor's slot rows past those it has, up to `rows` rounded up to whole chunks
/// ([`LAZY_CHUNK_ROWS`], at most the slot), zeroed (as the shared zeros they replace). Rows
/// backed before stay. Of the slot's chunks past its own VRAM rows, `lent` rows' worth (whole
/// chunks) are VRAM chunks of the shared pool while it has some (#1159), the rest pinned
/// memory on the GPU's host node: new chunks take VRAM first, then the slot's chunks move
/// between the two to match (the lowest host chunks into VRAM, the highest VRAM chunks out),
/// their rows copied.
pub fn tp_tier_back(slot: usize, rows: usize, lent: usize) -> Result<(), String> {
    if let Some(e) = tp_tier_lost() {
        return Err(e.to_string());
    }
    let list = LAZY.lock().unwrap();
    for &p in list.iter() {
        // SAFETY: a live lazy buffer: `tier_free` takes it off the list before freeing it, under
        // the same lock.
        let b = unsafe { &mut *(p as *mut TierBuffer) };
        let Some(l) = b.lazy.as_ref() else {
            continue;
        };
        let rows = rows.next_multiple_of(LAZY_CHUNK_ROWS).min(l.slot_rows);
        let lent = lent / LAZY_CHUNK_ROWS;
        if let Some(x) = b.slots().lent.get_mut(slot) {
            *x = lent;
        }
        let l = b.lazy.as_ref().expect("a lazy buffer");
        // Per tensor: the chunks it is to hold past its VRAM rows, and how many in VRAM.
        let mut work = Vec::new();
        for (t, &(_, row, vram)) in l.tensors.iter().enumerate() {
            let Some(held) = l.chunks[t].get(slot) else {
                continue;
            };
            let want = (rows * row).saturating_sub(vram) / (LAZY_CHUNK_ROWS * row);
            let n = want.max(held.len());
            let in_vram = held.iter().filter(|c| c.1).count();
            let target = lent.min(n).min(in_vram + l.pool[t].len());
            if n > held.len() || target != in_vram {
                work.push((t, n, target));
            }
        }
        if work.is_empty() {
            continue;
        }
        use_device(b.device)?;
        // SAFETY: waits for whatever may still read the shared zeros or the chunks that move.
        rt(unsafe { cudaDeviceSynchronize() }, "cudaDeviceSynchronize")?;
        for (t, n, target) in work {
            b.place_chunks(t, slot, n, target)?;
        }
        // The zeros and copies land before any stream reads them (ggml's streams do not wait
        // for the legacy stream's memsets and copies).
        // SAFETY: a plain synchronization of the current device.
        rt(unsafe { cudaDeviceSynchronize() }, "cudaDeviceSynchronize")?;
    }
    Ok(())
}

impl TierBuffer {
    /// A lazy buffer's slots.
    fn slots(&mut self) -> &mut LazySlots {
        self.lazy.as_mut().expect("a lazy buffer")
    }

    /// Tensor `t`'s slot `slot` (see [`tp_tier_back`]): `n` chunks past its VRAM rows, `target`
    /// of them VRAM chunks (the pool has them).
    fn place_chunks(
        &mut self,
        t: usize,
        slot: usize,
        n: usize,
        target: usize,
    ) -> Result<(), String> {
        let l = self.lazy.as_ref().expect("a lazy buffer");
        let (off, row, vram) = l.tensors[t];
        let chunk = LAZY_CHUNK_ROWS * row;
        let base = off + slot * l.slot_rows * row + vram;
        let host = host_location(l.node);
        // VRAM chunks past the target out to the host, the highest first.
        while self.slots().in_vram(t, slot) > target {
            let held = &self.slots().chunks[t][slot];
            let i = held.iter().rposition(|c| c.1).expect("a VRAM chunk");
            let old = held[i].0;
            let h = new_piece(chunk, host)?;
            if let Err(e) = self.move_chunk(base + i * chunk, chunk, old, h) {
                // SAFETY: the piece just made, mapped nowhere (the VRAM chunk stays in place).
                unsafe { cuMemRelease(h) };
                return Err(e);
            }
            let l = self.slots();
            l.chunks[t][slot][i] = (h, false);
            l.pool[t].push(old);
        }
        // New chunks: VRAM while under the target, else host memory. Those mapped are zeroed
        // even when a later one fails, so no slot holds rows that were never written.
        let have = self.slots().chunks[t][slot].len();
        let mut failed = None;
        for i in have..n {
            let at = base + i * chunk;
            let vram_chunk = if self.slots().in_vram(t, slot) < target {
                self.slots().pool[t].pop()
            } else {
                None
            };
            let (h, lent) = match vram_chunk {
                Some(h) => (h, true),
                None => match new_piece(chunk, host) {
                    Ok(h) => (h, false),
                    Err(e) => {
                        failed = Some(e);
                        break;
                    }
                },
            };
            // SAFETY: the shared zeros' mapping there (each chunk mapped on its own).
            unsafe { cuMemUnmap(self.va + at as u64, chunk) };
            if let Err(e) = self.map_handle(at, chunk, h) {
                if lent {
                    self.slots().pool[t].push(h);
                } else {
                    // SAFETY: the piece just made, mapped nowhere.
                    unsafe { cuMemRelease(h) };
                }
                // The zeros back in place: the range stays readable.
                let zero = self.zero_piece(chunk)?;
                self.map_handle(at, chunk, zero)?;
                failed = Some(e);
                break;
            }
            self.slots().chunks[t][slot].push((h, lent));
        }
        let added = self.slots().chunks[t][slot].len() - have;
        if added > 0 {
            let at = self.va + (base + have * chunk) as u64;
            // SAFETY: the chunks just mapped, which the device may access.
            rt(
                unsafe { cudaMemset(at as *mut c_void, 0, added * chunk) },
                "cudaMemset(KV tier)",
            )?;
        }
        if let Some(e) = failed {
            return Err(e);
        }
        // Host chunks into VRAM, the lowest first, up to the target.
        while self.slots().in_vram(t, slot) < target {
            let Some(i) = self.slots().chunks[t][slot].iter().position(|c| !c.1) else {
                break;
            };
            let Some(h) = self.slots().pool[t].pop() else {
                break;
            };
            let old = self.slots().chunks[t][slot][i].0;
            if let Err(e) = self.move_chunk(base + i * chunk, chunk, old, h) {
                // The host chunk stays in place; the VRAM chunk goes back to the pool.
                self.slots().pool[t].push(h);
                return Err(e);
            }
            // SAFETY: the host piece just unmapped.
            unsafe { cuMemRelease(old) };
            self.slots().chunks[t][slot][i] = (h, true);
        }
        Ok(())
    }

    /// Copies the `n` bytes of `old`, mapped at `off`, into `new` and maps it there in its place
    /// (both handles stay the caller's), the device idle. On an error `old` is mapped at `off`
    /// again and `new` is mapped nowhere.
    fn move_chunk(
        &self,
        off: usize,
        n: usize,
        old: CUmemGenericAllocationHandle,
        new: CUmemGenericAllocationHandle,
    ) -> Result<(), String> {
        let mut scratch: CUdeviceptr = 0;
        // SAFETY: `new` mapped at a range of its own for the copy, then in place of the old
        // mapping at `off` (whose rows it then holds).
        unsafe {
            cu(
                cuMemAddressReserve(&mut scratch, n, 0, 0, 0),
                "cuMemAddressReserve(KV tier move)",
            )?;
            let copied = (|| {
                cu(cuMemMap(scratch, n, 0, new, 0), "cuMemMap(KV tier move)")?;
                let a = access(CU_MEM_LOCATION_TYPE_DEVICE, self.device as i32);
                let r = cu(
                    cuMemSetAccess(scratch, n, &a, 1),
                    "cuMemSetAccess(KV tier move)",
                )
                .and_then(|_| {
                    rt(
                        cudaMemcpy(
                            scratch as *mut c_void,
                            (self.va + off as u64) as *const c_void,
                            n,
                            CUDA_MEMCPY_DEFAULT,
                        ),
                        "cudaMemcpy(KV tier move)",
                    )
                })
                .and_then(|_| rt(cudaDeviceSynchronize(), "cudaDeviceSynchronize"));
                cuMemUnmap(scratch, n);
                r
            })();
            cuMemAddressFree(scratch, n);
            copied?;
            cuMemUnmap(self.va + off as u64, n);
        }
        self.map_handle(off, n, new).inspect_err(|e| {
            // The old rows back in place (a mapping that just worked there); if that fails too
            // the rows there are lost: no step runs any more ([`tp_tier_lost`]).
            if let Err(again) = self.map_handle(off, n, old) {
                let _ = LOST.set(format!(
                    "KV cache rows on GPU {} lost their memory mapping ({e}; {again}): restart \
                     the server",
                    self.device
                ));
            }
        })
    }
}

/// Adds up to `more` VRAM chunks to every lazy buffer's shared pool (#1159), one chunk per
/// tensor of every buffer at a time, so the pools stay alike: the chunks added (fewer where
/// the GPUs run out of memory; that set's pieces are released).
pub fn tp_tier_lend(more: usize) -> usize {
    let list = LAZY.lock().unwrap();
    for k in 0..more {
        let mut made: Vec<(usize, usize, CUmemGenericAllocationHandle)> = Vec::new();
        let mut short = false;
        'all: for (bi, &p) in list.iter().enumerate() {
            // SAFETY: as in `tp_tier_back`.
            let b = unsafe { &*(p as *const TierBuffer) };
            let Some(l) = b.lazy.as_ref() else {
                continue;
            };
            for (t, &(_, row, _)) in l.tensors.iter().enumerate() {
                match new_piece(
                    LAZY_CHUNK_ROWS * row,
                    (CU_MEM_LOCATION_TYPE_DEVICE, b.device as i32),
                ) {
                    Ok(h) => made.push((bi, t, h)),
                    Err(_) => {
                        short = true;
                        break 'all;
                    }
                }
            }
        }
        if short || made.is_empty() {
            for (_, _, h) in made {
                // SAFETY: a piece just made, mapped nowhere.
                unsafe { cuMemRelease(h) };
            }
            return k;
        }
        for (bi, t, h) in made {
            // SAFETY: as in `tp_tier_back`.
            let b = unsafe { &mut *(list[bi] as *mut TierBuffer) };
            let l = b.slots();
            l.pool[t].push(h);
            l.cap[t] = l.cap[t].max(l.vram_chunks(t));
        }
    }
    more
}

/// Set where a chunk move could map neither the new piece nor the old one back: a slot's rows
/// there are unmapped, and a step reading them would fault (#1401).
static LOST: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// Why no step may run any more: a slot's KV rows lost their mapping in a chunk move (a
/// reclaim's or a slot's backing). `None` while every mapping holds.
pub fn tp_tier_lost() -> Option<&'static str> {
    LOST.get().map(String::as_str)
}

/// Sets what [`tp_tier_refill`] keeps free on each GPU where the load did not fill the GPUs
/// ([`tp_tier_fill`] sets it otherwise): the fixed margins it kept free (#1401).
pub fn tp_tier_keep(keep: usize) {
    FILL_KEEP.store(keep, std::sync::atomic::Ordering::Relaxed);
}

/// Of the `lend` shared VRAM chunks the scheduler counts (#1159), those the host tier holds
/// instead or will ([`crate::residency::vram_fill::Unlent`], the most of one tensor, per
/// slot): the slots' chunks a give-back ([`tp_tier_reclaim`]) moved to the host and no backing
/// moved back yet (a refill may have made the pool whole again meanwhile), and the chunks a
/// tensor's pool lacks (given back, or a fill that left the tensor short). Nothing, without a
/// lock, until a give-back or an uneven fill; always nothing with the give-back off
/// ([`tp_tier_give_back_off`]). The scheduler counts them against the host tier.
pub fn tp_tier_unlent(lend: usize) -> crate::residency::vram_fill::Unlent {
    use crate::residency::vram_fill::{Unlent, unlent_chunks};
    use std::sync::atomic::Ordering;
    let mut out = Unlent::default();
    if !OWED.load(Ordering::Relaxed) || GIVE_BACK_OFF.load(Ordering::Relaxed) {
        return out;
    }
    let list = LAZY.lock().unwrap();
    for l in list.iter().filter_map(|&p| lazy_buffer(p).lazy.as_ref()) {
        for t in 0..l.tensors.len() {
            let slots: Vec<(usize, usize)> = (0..l.chunks[t].len())
                .map(|s| {
                    let lent = l.lent.get(s).copied().unwrap_or(0);
                    (lent.min(l.chunks[t][s].len()), l.in_vram(t, s))
                })
                .collect();
            out.merge(&unlent_chunks(lend, l.vram_chunks(t), &slots));
        }
    }
    out
}

/// Set once a give-back ([`tp_tier_reclaim`]) or a fill left some tensor short of the shared
/// VRAM the scheduler counts: [`tp_tier_unlent`] looks from then on.
static OWED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set under `--tp-replicas` ([`tp_tier_give_back_off`]).
static GIVE_BACK_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Turns the give-back and its refill off for the process (#1401): `--tp-replicas` runs several
/// engines over one process-wide slot tier, which neither a give-back's refill nor its
/// scheduler debt tells apart, so the replicas keep the fixed margins (as before #1401):
/// [`tp_tier_lending`] says no, [`tp_tier_reclaim`] gives nothing back, [`tp_tier_unlent`]
/// owes nothing.
pub fn tp_tier_give_back_off() {
    GIVE_BACK_OFF.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// What [`tp_tier_fill`] and [`tp_tier_refill`] keep free on each GPU (#1401).
static FILL_KEEP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);

/// Whether [`tp_tier_reclaim`] gave up chunks that [`tp_tier_refill`] has not taken back yet.
static RECLAIMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

// One GPU's part of a `tp_tier_fill`.
use crate::residency::vram_fill::GpuFill as TierFill;

/// The lazy buffer at `p` (an entry of [`LAZY`], the lock held).
fn lazy_buffer<'a>(p: usize) -> &'a mut TierBuffer {
    // SAFETY: as in `tp_tier_back`: a live lazy buffer while the caller holds the list's lock.
    unsafe { &mut *(p as *mut TierBuffer) }
}

/// The GPUs of the lazy buffers in `list`, ascending.
fn lazy_devices(list: &[usize]) -> Vec<usize> {
    let mut d: Vec<usize> = (list.iter())
        .map(|&p| lazy_buffer(p))
        .filter(|b| b.lazy.is_some())
        .map(|b| b.device)
        .collect();
    d.sort_unstable();
    d.dedup();
    d
}

/// Every tensor of `device`'s lazy buffers in `list`: its buffer's entry, its index and the
/// bytes of one of its chunks.
fn device_tensors(list: &[usize], device: usize) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::new();
    for &p in list {
        let b = lazy_buffer(p);
        if b.device != device {
            continue;
        }
        let Some(l) = b.lazy.as_ref() else {
            continue;
        };
        for (t, &(_, row, _)) in l.tensors.iter().enumerate() {
            out.push((p, t, LAZY_CHUNK_ROWS * row));
        }
    }
    out
}

/// Lends each GPU's free VRAM past `keep` (of the GPU, its free bytes and the shared VRAM
/// given back on it and not taken back) to the slots' shared pools, in whole chunks
/// ([`crate::residency::vram_fill::plan_fill`]): up to each tensor's `cap` (`bounded`, a
/// refill) or every chunk the slots could hold. The fills per GPU and the most chunks one
/// tensor took.
fn fill(
    list: &[usize],
    keep: impl Fn(usize, usize, usize) -> usize,
    bounded: bool,
) -> (Vec<TierFill>, usize) {
    use crate::residency::vram_fill;
    let mut out = Vec::new();
    let mut most_taken = 0;
    for device in lazy_devices(list) {
        let Ok(free) = raw_free_vram(device) else {
            continue;
        };
        let ts = device_tensors(list, device);
        let chunk: Vec<usize> = ts.iter().map(|x| x.2).collect();
        let most: Vec<usize> = (ts.iter())
            .map(|&(p, t, _)| {
                let l = lazy_buffer(p).slots();
                let top = if bounded { l.cap[t] } else { l.max_chunks(t) };
                top.saturating_sub(l.vram_chunks(t))
            })
            .collect();
        let given_back: usize = (ts.iter())
            .map(|&(p, t, c)| {
                let l = lazy_buffer(p).slots();
                l.cap[t].saturating_sub(l.vram_chunks(t)) * c
            })
            .sum();
        let room = vram_fill::room(free, keep(device, free, given_back));
        let plan = vram_fill::plan_fill(room, &chunk, &most);
        // In the plan's rounds, so a refusal of the driver leaves the tensors alike.
        let mut taken = vec![0usize; ts.len()];
        let mut added = 0;
        'rounds: loop {
            let mut any = false;
            for (i, &(p, t, c)) in ts.iter().enumerate() {
                if taken[i] >= plan[i] {
                    continue;
                }
                let Ok(h) = new_piece(c, (CU_MEM_LOCATION_TYPE_DEVICE, device as i32)) else {
                    break 'rounds;
                };
                let l = lazy_buffer(p).slots();
                l.pool[t].push(h);
                l.cap[t] = l.cap[t].max(l.vram_chunks(t));
                taken[i] += 1;
                added += c;
                any = true;
            }
            if !any {
                break;
            }
        }
        most_taken = most_taken.max(taken.iter().copied().max().unwrap_or(0));
        out.push(TierFill {
            device,
            free_before: free,
            added,
            free_after: raw_free_vram(device).unwrap_or(0),
        });
    }
    (out, most_taken)
}

/// Lends every GPU's free VRAM but `keep` bytes to the slots' shared pools (#1401), after the
/// load ran its biggest steps: the fills per GPU and the most chunks one tensor took (the
/// shared VRAM's growth, in chunks). `keep` stays what [`tp_tier_refill`] keeps.
pub fn tp_tier_fill(keep: usize) -> (Vec<TierFill>, usize) {
    let list = LAZY.lock().unwrap();
    FILL_KEEP.store(keep, std::sync::atomic::Ordering::Relaxed);
    let filled = fill(&list, |_, _, _| keep, false);
    // A tensor that took fewer chunks than the most one took serves the difference from the
    // host tier: [`tp_tier_unlent`] counts it.
    let vram = (list.iter())
        .filter_map(|&p| lazy_buffer(p).lazy.as_ref())
        .flat_map(|l| (0..l.tensors.len()).map(|t| l.vram_chunks(t)));
    let (least, most) = vram.fold((usize::MAX, 0), |(a, b), v| (a.min(v), b.max(v)));
    if least < most {
        OWED.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    filled
}

/// Per GPU: the steps' room the load measured (what the fake steps' dropped graphs freed past
/// the fill) and the free bytes then (#1401, [`tp_tier_idle`]). Empty where the load kept the
/// fixed margins.
static IDLE: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// Notes each filled GPU's free memory once the load dropped the fake steps' graphs (#1401):
/// what they freed past `fills`' free bytes after the fill is the room the real steps build
/// their buffers and CUDA graphs in, which [`tp_tier_refill`] leaves them.
pub fn tp_tier_idle(fills: &[TierFill]) {
    let idle = (fills.iter())
        .filter_map(|f| {
            let free = raw_free_vram(f.device).ok()?;
            Some((f.device, free.saturating_sub(f.free_after), free))
        })
        .collect();
    *IDLE.lock().unwrap() = idle;
}

/// Takes back the shared VRAM [`tp_tier_reclaim`] gave up, as far as the GPUs have room past
/// what [`crate::residency::vram_fill::refill_keep`] keeps: [`tp_tier_fill`]'s `keep`, the
/// steps' measured room they do not hold now ([`tp_tier_idle`]) and at least one give-back's
/// worth (#1401). The bytes lent. Without a reclaim before, nothing (and no device query).
pub fn tp_tier_refill() -> usize {
    use crate::residency::vram_fill;
    use std::sync::atomic::Ordering;
    if !RECLAIMED.load(Ordering::Relaxed) {
        return 0;
    }
    let idle = IDLE.lock().unwrap().clone();
    let keep = FILL_KEEP.load(Ordering::Relaxed);
    let list = LAZY.lock().unwrap();
    let keep_on = |device: usize, free: usize, given_back: usize| {
        let (room, at_idle) = (idle.iter())
            .find(|x| x.0 == device)
            .map_or((0, 0), |x| (x.1, x.2));
        vram_fill::refill_keep(keep, room, at_idle, free, given_back)
    };
    let (fills, _) = fill(&list, keep_on, true);
    let whole = list.iter().all(|&p| {
        lazy_buffer(p)
            .lazy
            .as_ref()
            .is_none_or(|l| (0..l.tensors.len()).all(|t| l.vram_chunks(t) >= l.cap[t]))
    });
    if whole {
        RECLAIMED.store(false, Ordering::Relaxed);
    }
    let added = fills.iter().map(|f| f.added).sum();
    if added > 0 {
        let free_mib: Vec<usize> = fills.iter().map(|f| f.free_after >> 20).collect();
        tracing::info!(
            added_mib = added >> 20,
            all_back = whole,
            free_mib = ?free_mib,
            "KV slots: shared VRAM taken back"
        );
    }
    added
}

/// Gives back at least `bytes` ([`RECLAIM_MIN`] or more) of the slots' shared VRAM on each GPU
/// of `devices` (`None`: every GPU of the lazy buffers) for a step that needs more than the
/// load measured (#1401): every GPU's chunks no slot holds are released first, then, for what
/// they lack, slots' VRAM chunks move to the host tier (the slot holding the most first, its
/// highest chunk; their rows copied) and are released. Returns the most bytes freed on one
/// GPU; an error only where none was freed ([`tp_tier_lost`] tells a lost mapping apart).
/// [`tp_tier_refill`] takes them back once there is room.
pub fn tp_tier_reclaim(devices: Option<&[usize]>, bytes: usize) -> Result<usize, String> {
    use crate::residency::vram_fill;
    use std::sync::atomic::Ordering;
    if let Some(e) = tp_tier_lost() {
        return Err(e.to_string());
    }
    if GIVE_BACK_OFF.load(Ordering::Relaxed) {
        return Ok(0);
    }
    let bytes = bytes.max(RECLAIM_MIN);
    let list = LAZY.lock().unwrap();
    let mut freed_most = 0;
    let mut error = None;
    for dev in lazy_devices(&list) {
        if devices.is_some_and(|d| !d.contains(&dev)) {
            continue;
        }
        let ts = device_tensors(&list, dev);
        let chunk: Vec<usize> = ts.iter().map(|x| x.2).collect();
        let (pooled, held): (Vec<usize>, Vec<usize>) = (ts.iter())
            .map(|&(p, t, _)| {
                let l = lazy_buffer(p).slots();
                (l.pool[t].len(), l.vram_chunks(t) - l.pool[t].len())
            })
            .unzip();
        let (free, moves) = vram_fill::plan_reclaim_pooled_first(bytes, &chunk, &pooled, &held);
        let mut freed = 0;
        // A chunk released is marked at once, so an error later still leaves it to the refill.
        let mut release = |p: usize, t: usize, c: usize| {
            let Some(h) = lazy_buffer(p).slots().pool[t].pop() else {
                return false;
            };
            // SAFETY: a pool chunk, mapped nowhere.
            unsafe { cuMemRelease(h) };
            RECLAIMED.store(true, Ordering::Relaxed);
            OWED.store(true, Ordering::Relaxed);
            freed += c;
            true
        };
        for (i, &(p, t, c)) in ts.iter().enumerate() {
            for _ in 0..free[i] {
                release(p, t, c);
            }
        }
        let mut synced = false;
        let moved = (|| {
            for (i, &(p, t, c)) in ts.iter().enumerate() {
                for _ in 0..moves[i] {
                    if !synced {
                        use_device(dev)?;
                        // SAFETY: a plain synchronization: nothing may still read the chunks.
                        rt(unsafe { cudaDeviceSynchronize() }, "cudaDeviceSynchronize")?;
                        synced = true;
                    }
                    let b = lazy_buffer(p);
                    let l = b.slots();
                    let Some(s) = (0..l.chunks[t].len())
                        .filter(|&s| l.in_vram(t, s) > 0)
                        .max_by_key(|&s| (l.in_vram(t, s), s))
                    else {
                        break;
                    };
                    let (n, target) = (l.chunks[t][s].len(), l.in_vram(t, s) - 1);
                    b.place_chunks(t, s, n, target)?;
                    if !release(p, t, c) {
                        break;
                    }
                }
            }
            if synced {
                // SAFETY: as in `tp_tier_back`: the copies land before any stream reads the rows.
                rt(unsafe { cudaDeviceSynchronize() }, "cudaDeviceSynchronize")?;
            }
            Ok::<(), String>(())
        })();
        if freed > 0 {
            tracing::warn!(
                device = dev,
                asked_mib = bytes.div_ceil(1 << 20),
                freed_mib = freed >> 20,
                moved_to_host = synced,
                "KV slots: shared VRAM given back for a step that needs more"
            );
        }
        if let Err(e) = moved {
            tracing::warn!(device = dev, error = %e, "KV slots: could not move shared VRAM to the host tier");
            error.get_or_insert(e);
        }
        freed_most = freed_most.max(freed);
    }
    match error {
        Some(e) if freed_most == 0 => Err(e),
        _ => Ok(freed_most),
    }
}

// The least `tp_tier_reclaim` gives back on a GPU.
use crate::residency::vram_fill::RECLAIM_MIN;

/// Room kept past a buffer [`tp_tier_make_room`] makes room for: the driver's rounding of
/// the allocation and small allocations ggml makes beside it.
const ROOM_SLACK: usize = 32 << 20;

/// Whether the slots' shared VRAM holds chunks on some GPU (#1401): only then can a buffer
/// find a GPU filled up to the reserve, so only then [`tp_tier_make_room`] is worth asking.
pub fn tp_tier_lending() -> bool {
    if GIVE_BACK_OFF.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    let list = LAZY.lock().unwrap();
    lazy_devices(&list).into_iter().any(|dev| {
        (device_tensors(&list, dev).iter())
            .any(|&(p, t, _)| lazy_buffer(p).slots().vram_chunks(t) > 0)
    })
}

/// Before a buffer of `bytes` is allocated on each GPU of `devices` (`None`: every GPU of the
/// lazy buffers; a meta buffer: ggml-meta aborts when one of its devices cannot allocate, so a
/// retry after the failure is too late): gives back the slots' shared VRAM
/// ([`tp_tier_reclaim`]) on each of them with less free than `bytes` and [`ROOM_SLACK`].
/// Returns the most bytes freed on one GPU.
pub fn tp_tier_make_room(devices: Option<&[usize]>, bytes: usize) -> Result<usize, String> {
    let mut on = lazy_devices(&LAZY.lock().unwrap());
    on.retain(|dev| devices.is_none_or(|d| d.contains(dev)));
    let want = bytes.saturating_add(ROOM_SLACK);
    let mut freed_most = 0;
    for dev in on {
        let free = super::raw_free_vram(dev)?;
        if free < want {
            freed_most = freed_most.max(tp_tier_reclaim(
                Some(std::slice::from_ref(&dev)),
                want - free,
            )?);
        }
    }
    Ok(freed_most)
}

/// Zeroes the shared zero pieces of every lazy buffer again (#1401): the load's run of its
/// biggest steps on fake inputs wrote rows past the slots' backed chunks, into them.
pub fn tp_tier_rezero() -> Result<(), String> {
    let list = LAZY.lock().unwrap();
    for &p in list.iter() {
        let b = lazy_buffer(p);
        let Some(l) = b.lazy.as_ref() else {
            continue;
        };
        use_device(b.device)?;
        // SAFETY: a plain synchronization: the steps that wrote them are done.
        rt(unsafe { cudaDeviceSynchronize() }, "cudaDeviceSynchronize")?;
        for &(bytes, h) in &l.zeros {
            zero_handle(b.device, h, bytes)?;
        }
    }
    Ok(())
}

/// A new allocation of `n` bytes at `location`, mapped nowhere.
fn new_piece(n: usize, location: (u32, i32)) -> Result<CUmemGenericAllocationHandle, String> {
    let prop = alloc_prop(location.0, location.1);
    let mut h: CUmemGenericAllocationHandle = 0;
    // SAFETY: a new allocation; the caller maps and releases it.
    cu(
        unsafe { cuMemCreate(&mut h, n, &prop, 0) },
        "cuMemCreate(KV tier)",
    )?;
    Ok(h)
}

/// Gives back the chunks [`tp_tier_back`] mapped for slot `slot` of every lazy tier buffer (no
/// sequence is in the slot), once the GPUs finished what may still read them: host memory is
/// released, VRAM chunks go back to the pool, and the shared zeros take their place. Its own
/// VRAM rows stay.
pub fn tp_tier_trim(slot: usize) -> Result<(), String> {
    let list = LAZY.lock().unwrap();
    for &p in list.iter() {
        // SAFETY: as in `tp_tier_back`.
        let b = unsafe { &mut *(p as *mut TierBuffer) };
        let held = |l: &LazySlots| {
            l.chunks
                .iter()
                .any(|c| c.get(slot).is_some_and(|h| !h.is_empty()))
        };
        if b.lazy.as_ref().is_none_or(|l| !held(l)) {
            continue;
        }
        use_device(b.device)?;
        // SAFETY: a plain synchronization: nothing may still read the slot's chunks.
        rt(unsafe { cudaDeviceSynchronize() }, "cudaDeviceSynchronize")?;
        if let Some(x) = b.slots().lent.get_mut(slot) {
            *x = 0;
        }
        for t in 0..b.slots().tensors.len() {
            let va = b.va;
            let l = b.slots();
            let (off, row, vram) = l.tensors[t];
            let chunk = LAZY_CHUNK_ROWS * row;
            let base = off + slot * l.slot_rows * row + vram;
            let chunks = std::mem::take(&mut l.chunks[t][slot]);
            for (i, &(h, lent)) in chunks.iter().enumerate() {
                // SAFETY: the slot's own chunk, mapped on its own; a host one released.
                unsafe { cuMemUnmap(va + (base + i * chunk) as u64, chunk) };
                if lent {
                    l.pool[t].push(h);
                } else {
                    // SAFETY: as above.
                    unsafe { cuMemRelease(h) };
                }
            }
            let zero = b.zero_piece(chunk)?;
            for i in 0..chunks.len() {
                b.map_handle(base + i * chunk, chunk, zero)?;
            }
        }
    }
    Ok(())
}

unsafe extern "C" fn tier_memset(
    buffer: ffi::ggml_backend_buffer_t,
    t: *mut ffi::ggml_tensor,
    v: u8,
    off: usize,
    n: usize,
) {
    // SAFETY: a range of the tensor, addressable by the device.
    unsafe {
        cudaSetDevice(tier_buffer(buffer).device as c_int);
        cudaMemset(
            ((*t).data as *mut u8).add(off) as *mut c_void,
            v as c_int,
            n,
        );
    }
}

unsafe extern "C" fn tier_set(
    buffer: ffi::ggml_backend_buffer_t,
    t: *mut ffi::ggml_tensor,
    data: *const c_void,
    off: usize,
    n: usize,
) {
    // SAFETY: as above.
    unsafe {
        cudaSetDevice(tier_buffer(buffer).device as c_int);
        cudaMemcpy(
            ((*t).data as *mut u8).add(off) as *mut c_void,
            data,
            n,
            CUDA_MEMCPY_DEFAULT,
        );
    }
}

unsafe extern "C" fn tier_get(
    buffer: ffi::ggml_backend_buffer_t,
    t: *const ffi::ggml_tensor,
    data: *mut c_void,
    off: usize,
    n: usize,
) {
    // SAFETY: as above.
    unsafe {
        cudaSetDevice(tier_buffer(buffer).device as c_int);
        cudaMemcpy(
            data,
            ((*t).data as *const u8).add(off) as *const c_void,
            n,
            CUDA_MEMCPY_DEFAULT,
        );
    }
}

/// `n_copies` rows of `size` bytes, `stride_tensor` apart in the tensor and `stride_data` in
/// `data`, in one 2D copy: ggml's fallback copies each row on its own, and a tensor-parallel
/// ring's save copies each GPU's share of every cell so.
unsafe extern "C" fn tier_set_2d(
    buffer: ffi::ggml_backend_buffer_t,
    t: *mut ffi::ggml_tensor,
    data: *const c_void,
    off: usize,
    size: usize,
    n_copies: usize,
    stride_tensor: usize,
    stride_data: usize,
) {
    // SAFETY: rows of the tensor, addressable by the device (ggml checked the range).
    unsafe {
        cudaSetDevice(tier_buffer(buffer).device as c_int);
        cudaMemcpy2D(
            ((*t).data as *mut u8).add(off) as *mut c_void,
            stride_tensor,
            data,
            stride_data,
            size,
            n_copies,
            CUDA_MEMCPY_DEFAULT,
        );
    }
}

/// The reverse of [`tier_set_2d`].
unsafe extern "C" fn tier_get_2d(
    buffer: ffi::ggml_backend_buffer_t,
    t: *const ffi::ggml_tensor,
    data: *mut c_void,
    off: usize,
    size: usize,
    n_copies: usize,
    stride_tensor: usize,
    stride_data: usize,
) {
    // SAFETY: as above.
    unsafe {
        cudaSetDevice(tier_buffer(buffer).device as c_int);
        cudaMemcpy2D(
            data,
            stride_data,
            ((*t).data as *const u8).add(off) as *const c_void,
            stride_tensor,
            size,
            n_copies,
            CUDA_MEMCPY_DEFAULT,
        );
    }
}

unsafe extern "C" fn tier_clear(buffer: ffi::ggml_backend_buffer_t, v: u8) {
    let b = tier_buffer(buffer);
    // SAFETY: the mapped pieces only (the rest of the range has no memory behind it).
    unsafe {
        cudaSetDevice(b.device as c_int);
        for &(off, n, _) in &b.maps {
            cudaMemset((b.va + off as u64) as *mut c_void, v as c_int, n);
        }
        cudaDeviceSynchronize();
    }
}

unsafe extern "C" fn tier_dev_buffer_type(
    dev: ffi::ggml_backend_dev_t,
) -> ffi::ggml_backend_buffer_type_t {
    let mut list = TIER_TYPES.0.lock().unwrap();
    match list.iter_mut().find(|t| std::ptr::eq(&t.dev, dev)) {
        Some(t) => &mut t.buft,
        None => null_mut(),
    }
}

/// The mapping granule of CUDA device `device`'s tier buffers ([`tp_tier_devices`]): a lazy
/// slot's chunks must be whole granules.
pub fn tp_tier_granularity(device: usize) -> Option<usize> {
    let caps = caps(device)?;
    Some(caps.device_granularity.max(caps.host_granularity).max(256))
}

/// The CUDA devices `devices` (ggml's indices) as devices whose buffer type keeps a tensor's
/// first `hbm_rows` rows in the device's memory and the rest in pinned memory on its host NUMA
/// node (with `slot_rows` > 0: each slot's of that many rows), for a meta device
/// ([`crate::ggml::meta::meta_device`]) over them: its buffer type allocates a tensor-parallel
/// KV cache with a host tier. Fails where the driver cannot map host NUMA memory (VMM).
/// `alias`: devices of the alias type (see the module), for a second meta buffer over the
/// cache allocated just before with the others. `lazy` (with slots): each slot's host rows are
/// mapped only as [`tp_tier_back`] asks, for slots the host could not hold all at once.
/// `lend` (lazy slots): VRAM chunks per tensor ([`LAZY_CHUNK_ROWS`] rows) the slots share past
/// their own VRAM rows (#1159).
pub fn tp_tier_devices(
    devices: &[usize],
    hbm_rows: usize,
    slot_rows: usize,
    alias: bool,
    lazy: bool,
    lend: usize,
) -> Result<Vec<Device>, String> {
    devices
        .iter()
        .map(|&device| {
            let caps = caps(device).ok_or("cannot query the GPU")?;
            // A GPU with no host NUMA node: host memory of no node (`Caps::host_node`).
            let Some(node) = caps.host_node.filter(|_| caps.host_numa_vmm) else {
                return Err(format!(
                    "CUDA{device}'s driver cannot map host NUMA memory (cuMemCreate)"
                ));
            };
            let mut list = TIER_TYPES.0.lock().unwrap();
            if let Some(t) = list.iter_mut().find(|t| {
                t.device == device
                    && t.hbm_rows == hbm_rows
                    && t.slot_rows == slot_rows
                    && t.alias == alias
                    && t.lazy == lazy
                    && t.lend == lend
            }) {
                // SAFETY: a registered device, never freed.
                return Ok(unsafe { Device::from_raw(NonNull::from(&mut t.dev)) });
            }
            // SAFETY: ggml's CUDA device for this index; its interface, registry and context
            // are static.
            let cuda = unsafe {
                *ffi::ggml_backend_buft_get_device(ffi::ggml_backend_cuda_buffer_type(
                    device as c_int,
                ))
            };
            let gran = caps.device_granularity.max(caps.host_granularity).max(256);
            let t: &'static mut TierType = Box::leak(Box::new(TierType {
                device,
                node,
                hbm_rows,
                slot_rows,
                alias,
                lazy,
                lend,
                gran,
                name: CString::new(format!(
                    "CUDA{device}_KvTier{node}{}{}",
                    match (lazy, lend) {
                        (false, _) => String::new(),
                        (true, 0) => "Lazy".into(),
                        (true, n) => format!("Lazy{n}"),
                    },
                    if alias { "Alias" } else { "" }
                ))
                .unwrap(),
                buft: ffi::ggml_backend_buffer_type {
                    iface: ffi::ggml_backend_buffer_type_i {
                        get_name: Some(tier_name),
                        alloc_buffer: Some(tier_alloc),
                        alloc_buffer_n: None,
                        get_alignment: Some(tier_alignment),
                        get_max_size: None,
                        get_alloc_size: Some(tier_alloc_size),
                        get_alloc_size_n: None,
                        is_host: None,
                    },
                    // SAFETY: as above.
                    device: unsafe {
                        ffi::ggml_backend_buft_get_device(ffi::ggml_backend_cuda_buffer_type(
                            device as c_int,
                        ))
                    },
                    context: null_mut(),
                },
                dev: ffi::ggml_backend_device {
                    iface: ffi::ggml_backend_device_i {
                        get_buffer_type: Some(tier_dev_buffer_type),
                        ..cuda.iface
                    },
                    ..cuda
                },
            }));
            t.buft.context = t as *mut TierType as *mut c_void;
            let dev = NonNull::from(&mut t.dev);
            list.push(t);
            // SAFETY: registered for the process.
            Ok(unsafe { Device::from_raw(dev) })
        })
        .collect()
}
