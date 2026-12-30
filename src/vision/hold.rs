//! Where the vision tower's weights are kept and what an image takes of the GPU's memory
//! (`--mmproj-mode`, #1488). Pure.

use crate::ggml::pool_room::GROWTH_ROOM_MIN;

#[cfg(test)]
mod tests;

/// `--mmproj-mode`: where the vision tower's weights are and what computes an image. The GPU
/// modes give the same bits; the CPU's rows are close to them, not the same.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum MmprojMode {
    /// In pinned host memory, copied to the GPU while images are read, and off it again after.
    #[default]
    Swap,
    /// In pinned host memory for good. The GPU computes and reads each weight over the link
    /// once per image.
    Ram,
    /// In host memory, and the CPU computes: no GPU memory at all, seconds to minutes per image.
    Cpu,
    /// In GPU memory all the time.
    Vram,
}

impl MmprojMode {
    /// Whether the GPU computes the images (where there is one).
    pub fn on_gpu(self) -> bool {
        self != Self::Cpu
    }

    /// Whether the user asked for a GPU tower placed one way: a load that cannot do that says
    /// so instead of running it elsewhere.
    pub fn insists(self) -> bool {
        matches!(self, Self::Ram | Self::Vram)
    }

    /// Whether the weights are in the GPU's own memory between images. A GPU sharing the
    /// host's memory (`shared`) has one copy, never moved, in every GPU mode.
    pub fn stays(self, shared: bool) -> bool {
        self == Self::Vram || (shared && self.on_gpu())
    }

    /// GPU memory a tower of `weights` bytes holds between images on a discrete GPU: what the
    /// load finds taken when it sizes the cache.
    pub fn held(self, weights: usize) -> usize {
        if self.stays(false) { weights } else { 0 }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Swap => "swap",
            Self::Ram => "ram",
            Self::Cpu => "cpu",
            Self::Vram => "vram",
        }
    }
}

/// How an image's kernels reach weights kept in host memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reach {
    /// All of them copied into VRAM, for as long as images follow each other.
    Whole,
    /// Each matrix copied into one slot in VRAM right before its product: every weight goes
    /// over the link once per image.
    Slot,
    /// Read in place, once per tile of patches ([`tile_reads`]): the GPU has no room for the
    /// slot either.
    InPlace,
}

/// A tower's weights kept in host memory, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sizes {
    pub all: usize,
    /// The slot: the largest matrix, and the vectors (norms, biases, position tables), which
    /// stay beside it.
    pub slot: usize,
}

impl Reach {
    /// The way to try for an image whose scratch takes `scratch` bytes, on a GPU with `free`
    /// bytes free (`None`: not known), `steps` of them the language model's step buffers' yet
    /// ([`super::place::Place::first`]). The whole tower only in `Swap`, and only where the
    /// scratch still fits beside it: a scratch in host memory costs far more than the copies.
    /// It leaves `beside` bytes more: what the load kept free for step buffers not made yet,
    /// where nothing gives an image room ([`super::GpuEncoder::whole_leaves`]).
    pub fn first(
        mode: MmprojMode,
        w: Sizes,
        scratch: usize,
        free: Option<usize>,
        steps: usize,
        beside: usize,
    ) -> Self {
        let leave = GROWTH_ROOM_MIN.saturating_add(steps);
        let fits = |bytes: usize| free.is_none_or(|f| f >= bytes.saturating_add(leave));
        let whole = w.all.saturating_add(scratch).saturating_add(beside);
        if mode == MmprojMode::Swap && fits(whole) {
            Self::Whole
        } else if fits(w.slot) {
            Self::Slot
        } else {
            Self::InPlace
        }
    }

    /// The way to try after an allocation for this one found no VRAM.
    pub fn next(self) -> Self {
        match self {
            Self::Whole => Self::Slot,
            Self::Slot | Self::InPlace => Self::InPlace,
        }
    }

    /// VRAM it takes.
    pub fn vram_bytes(self, w: Sizes) -> usize {
        match self {
            Self::Whole => w.all,
            Self::Slot => w.slot,
            Self::InPlace => 0,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Whole => "copied to VRAM",
            Self::Slot => "one matrix at a time through VRAM",
            Self::InPlace => "read in place in host memory",
        }
    }
}

/// How often a product reads each value of a matrix for `rows` rows of input: the kernel's
/// tiles are `tile` rows high, and each reads its share of the matrix itself.
pub fn tile_reads(rows: usize, tile: usize) -> usize {
    rows.div_ceil(tile.max(1))
}

/// What the driver may take past the bytes asked of it for the weights and the scratch
/// (`cudaMallocAsync` takes VRAM in blocks of its own). An image that asked for its bare need
/// found 50 MiB less than that once its slot was there, and its scratch went to host memory:
/// 10.6 s instead of 2.8 s.
pub const DRIVER_ROUND: usize = 64 << 20;

/// An image's [`wanted`] bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Need {
    pub bytes: usize,
    /// What they count for the steps' buffers.
    pub steps: usize,
    /// Less than that is free.
    pub short: bool,
}

/// What the GPU must have free for an image to be read at full speed: `scratch` and what the
/// weights still need of `w` beyond `held` bytes there already, the whole tower where several
/// images follow each other (`several`; `Swap` only: one image copies each weight once either
/// way), the driver's rounding of both ([`DRIVER_ROUND`]), and the room the steps are left.
pub fn wanted(
    mode: MmprojMode,
    w: Sizes,
    held: usize,
    scratch: usize,
    several: bool,
    steps: usize,
) -> usize {
    let near = if mode == MmprojMode::Swap && several {
        w.all
    } else if mode.stays(false) {
        0
    } else {
        w.slot
    };
    (near.saturating_sub(held))
        .saturating_add(scratch)
        .saturating_add(DRIVER_ROUND)
        .saturating_add(GROWTH_ROOM_MIN)
        .saturating_add(steps)
}
