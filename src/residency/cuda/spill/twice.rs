//! Decode states whose sliding-window rings are mapped twice, back to back (#1485): a window
//! that wraps around its ring's end is then one span of addresses (see
//! `crate::model::core::KvRing::twice`).
//!
//! Each ring of each cache tensor is one VRAM allocation of whole mapping granules, mapped at
//! its first and at its second lap; the tensors after the rings are one allocation, mapped
//! once. NVIDIA allows several mappings of one allocation (CUDA programming guide, "Virtual
//! Memory Management"): a write through one is visible through the others to work ordered after
//! it. A step's cache writes are kernels before its attention's on one stream, so they are.

use super::*;
use crate::residency::ring_plan::DeviceTensor;

/// A mapped run of a buffer: its offset, its bytes, whether the same memory follows again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Piece {
    pub off: usize,
    pub len: usize,
    pub twice: bool,
}

/// The pieces of one GPU's buffer of `total` bytes that holds `tensors` back to back, each
/// padded to `align`: the ring tensors first (two laps per ring, a lap whole granules of
/// `gran`), then the rest, up to whole granules. `None` where the tensors are not such or do
/// not add up to `total`.
pub(super) fn pieces(
    tensors: &[DeviceTensor],
    align: usize,
    gran: usize,
    total: usize,
) -> Option<Vec<Piece>> {
    let align = align.max(1);
    let mut out = Vec::new();
    let (mut off, mut rings_end) = (0, 0);
    for t in tensors {
        if t.rings > 0 {
            let lap = t.bytes / (2 * t.rings);
            if off != rings_end || lap == 0 || lap % gran != 0 || t.bytes != 2 * t.rings * lap {
                return None;
            }
            out.extend((0..t.rings).map(|r| Piece {
                off: off + 2 * r * lap,
                len: lap,
                twice: true,
            }));
            rings_end = off + t.bytes;
        }
        off += t.alloc.next_multiple_of(align);
    }
    if off != total {
        return None;
    }
    let len = total.next_multiple_of(gran) - rings_end;
    if len > 0 {
        out.push(Piece {
            off: rings_end,
            len,
            twice: false,
        });
    }
    Some(out)
}

/// A buffer of `size` bytes for the decode state whose [`ring_plan`] is set.
pub(super) fn map(t: &SpillType, size: usize) -> Result<Box<SpillBuffer>, String> {
    // SAFETY: ggml's static buffer type of a device index.
    let align = unsafe { ffi::ggml_backend_buft_get_alignment(cuda_buft(t.device)) };
    let pieces = ring_plan::current()
        .and_then(|p| ring_plan::on_device(&p, t.share))
        .and_then(|d| pieces(&d, align, t.gran, size))
        .ok_or_else(|| format!("rings mapped twice: {size} bytes are not the cache's rings"))?;
    map_pieces(t, &pieces)
}

fn map_pieces(t: &SpillType, pieces: &[Piece]) -> Result<Box<SpillBuffer>, String> {
    let laps = |p: &Piece| 1 + usize::from(p.twice);
    let total: usize = pieces.iter().map(|p| p.len * laps(p)).sum();
    let vram: usize = pieces.iter().map(|p| p.len).sum();
    let mut b = Box::new(SpillBuffer {
        device: t.device,
        va: 0,
        size: total,
        vram: 0,
        vram_bytes: vram,
        host: 0,
        host_bytes: 0,
        mapped: (false, false),
        lent: Vec::new(),
        lent_mapped: 0,
        parts: Vec::new(),
    });
    // SAFETY: reserves, creates and maps within the new range; on failure releases it.
    let r = unsafe {
        (|| -> Result<(), String> {
            use_device(t.device)?;
            cu(
                cuMemAddressReserve(&mut b.va, total, t.gran, 0, 0),
                "cuMemAddressReserve(rings)",
            )?;
            let prop = alloc_prop(CU_MEM_LOCATION_TYPE_DEVICE, t.device as i32);
            for p in pieces {
                let mut h = 0;
                cu(cuMemCreate(&mut h, p.len, &prop, 0), "cuMemCreate(rings)")?;
                for lap in 0..laps(p) {
                    let off = p.off + lap * p.len;
                    let r = cu(
                        cuMemMap(b.va + off as u64, p.len, 0, h, 0),
                        "cuMemMap(rings)",
                    );
                    if let Err(e) = r {
                        if lap == 0 {
                            cuMemRelease(h);
                        }
                        return Err(e);
                    }
                    // The handle goes with the first lap; the memory with its last mapping.
                    b.parts.push((if lap == 0 { h } else { 0 }, off, p.len));
                }
            }
            let a = access(CU_MEM_LOCATION_TYPE_DEVICE, t.device as i32);
            cu(cuMemSetAccess(b.va, total, &a, 1), "cuMemSetAccess(rings)")
        })()
    };
    if let Err(e) = r {
        b.release();
        return Err(e);
    }
    tracing::debug!(
        device = t.device,
        vram_mib = vram >> 20,
        range_mib = total >> 20,
        "decode state with its rings mapped twice"
    );
    Ok(b)
}

/// The CUDA devices `devices` (ggml's indices) as devices whose buffer type maps a decode
/// state's rings twice, for a meta device over them (as [`spill_devices`]), and the bytes a
/// ring's lap must be a multiple of on each. Fails where a GPU does not show a write through
/// one mapping through the other (tried on one granule).
pub fn ring_twice_devices(devices: &[usize]) -> Result<(Vec<Device>, usize), String> {
    let mut gran = 1;
    let mut out = Vec::with_capacity(devices.len());
    for &device in devices {
        let t = registered_as(device, 0, Kind::Twice, devices.len())
            .ok_or_else(|| format!("CUDA{device}'s driver has no virtual memory management"))?;
        let _on = OnDevice::new(device);
        works(t)?;
        gran = gran.max(t.gran);
        // SAFETY: a registered device, never freed.
        out.push(unsafe { Device::from_raw(NonNull::from(&mut t.dev)) });
    }
    Ok((out, gran))
}

/// One granule mapped twice: written through its first mapping, read through its second.
fn works(t: &SpillType) -> Result<(), String> {
    let piece = Piece {
        off: 0,
        len: t.gran,
        twice: true,
    };
    let b = map_pieces(t, &[piece])?;
    let mut got = [0u8; 64];
    // SAFETY: both within the mapped range; the copy waits for the write.
    unsafe {
        cudaMemset(b.va as *mut c_void, 0x5a, t.gran);
        cudaDeviceSynchronize();
        cudaMemcpy(
            got.as_mut_ptr() as *mut c_void,
            (b.va as usize + t.gran) as *const c_void,
            got.len(),
            CUDA_MEMCPY_DEFAULT,
        );
    }
    b.release();
    if got == [0x5a; 64] {
        Ok(())
    } else {
        Err(format!("CUDA{}: memory mapped twice differs", t.device))
    }
}

#[cfg(test)]
mod tests;
