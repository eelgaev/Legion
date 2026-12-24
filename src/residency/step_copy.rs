//! How a copy into or out of a mapped step buffer is cut (#648).
//!
//! A step's compute buffer that ran out of VRAM is one virtual range: VRAM first, then pinned
//! host memory (`cuda::spill`). Peer access between two GPUs (`cudaDeviceEnablePeerAccess`)
//! does not cover such a range: only the GPUs it was mapped for reach it. So a copy that touches
//! one is cut where the VRAM part ends, and each piece takes a way that works: directly, or
//! through pinned host memory where the two GPUs cannot copy it between them. Copies between
//! ordinary buffers never come here.

#[cfg(test)]
mod tests;

/// A mapped step buffer: `size` bytes from `base`, the first `vram` of them in `device`'s
/// VRAM and the rest in host memory. Bit `p` of `peers`: GPU `p` has access too.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mapped {
    pub base: usize,
    pub size: usize,
    pub vram: usize,
    pub device: usize,
    pub peers: u64,
}

impl Mapped {
    pub fn holds(&self, at: usize) -> bool {
        at >= self.base && at - self.base < self.size
    }

    fn reached_by(&self, gpu: usize) -> bool {
        gpu == self.device || (gpu < 64 && (self.peers >> gpu) & 1 == 1)
    }
}

/// One end of a copy: its address, the GPU whose memory it is (`None`: host memory) and the
/// mapped step buffer it lies in, if any.
#[derive(Clone, Copy, Debug)]
pub struct End {
    pub at: usize,
    pub gpu: Option<usize>,
    pub map: Option<Mapped>,
}

/// A part of a copy: `bytes` from offset `off` of both ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub off: usize,
    pub bytes: usize,
    /// Through pinned host memory: the source's GPU writes it, the destination's reads it.
    pub bounce: bool,
}

/// The pieces of a copy of `bytes` from `src` to `dst`, in order. `None` when it runs past the
/// end of a mapped step buffer: such a copy was planned for a buffer that is gone, and no way
/// around makes it right.
pub fn pieces(dst: End, src: End, bytes: usize) -> Option<Vec<Piece>> {
    let mut cuts = vec![0, bytes];
    for e in [dst, src] {
        if let Some(m) = e.map {
            let off = e.at - m.base;
            if bytes > m.size - off {
                return None;
            }
            if off < m.vram && m.vram - off < bytes {
                cuts.push(m.vram - off);
            }
        }
    }
    cuts.sort_unstable();
    cuts.dedup();
    let across = matches!((dst.gpu, src.gpu), (Some(d), Some(s)) if d != s);
    // Whether the two GPUs copy the bytes at `off` between them: VRAM the other one reaches.
    let direct = |e: End, other: Option<usize>, off: usize| {
        e.map.is_none_or(|m| {
            e.at + off - m.base < m.vram && other.is_some_and(|gpu| m.reached_by(gpu))
        })
    };
    Some(
        cuts.windows(2)
            .map(|w| Piece {
                off: w[0],
                bytes: w[1] - w[0],
                bounce: across && !(direct(dst, src.gpu, w[0]) && direct(src, dst.gpu, w[0])),
            })
            .collect(),
    )
}

/// `<gpu>:<MiB>` of `LEGION_DEBUG_SPILL_STEPS`: the GPU and the bytes.
pub fn parse_forced(v: &str) -> Option<(usize, usize)> {
    let (gpu, mib) = v.split_once(':')?;
    let mib: usize = mib.trim().parse().ok().filter(|&m| m > 0)?;
    Some((gpu.trim().parse().ok()?, mib.checked_mul(1 << 20)?))
}

/// Debug hook (docs/debug-env.md): `LEGION_DEBUG_SPILL_STEPS=<gpu>:<MiB>` puts that GPU's
/// long-prompt step buffers in unified memory, with at least so much of each in host memory.
/// The bytes in host memory for `gpu`'s buffers, if it is that GPU.
pub fn forced_host(gpu: usize) -> Option<usize> {
    static FORCED: std::sync::OnceLock<Option<(usize, usize)>> = std::sync::OnceLock::new();
    FORCED
        .get_or_init(|| parse_forced(&std::env::var("LEGION_DEBUG_SPILL_STEPS").ok()?))
        .filter(|f| f.0 == gpu)
        .map(|f| f.1)
}
