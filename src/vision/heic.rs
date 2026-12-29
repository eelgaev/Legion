//! HEIC/HEIF photos, the iPhone's format (#1510): the main picture of the file, turned and
//! mirrored as the file says. `heic-rs` reads the container and decodes the HEVC; here are the
//! checks that keep a small hostile file from taking the server's memory or time.

use std::panic::catch_unwind;

use heic_rs::context::Context;
use heic_rs::meta::iloc::Construction;
use heic_rs::{DecodeOptions, Error, Mirror, Transform, boxes::BoxIter};

use super::VisionError;
use super::size::{MAX_MEGAPIXELS, Size};

/// The box that lists the file's items: a few KB in a phone's photo. The crate looks items up
/// one by one, so its time grows with the square of this.
const MAX_META: usize = 1 << 20;

/// A 48-megapixel iPhone photo has 192 tiles.
const MAX_TILES: u64 = 4096;

/// Any file of HEIF's box format; `heic-rs` names what it can't read (AVIF, a video).
pub(super) fn is_heif(bytes: &[u8]) -> bool {
    bytes.get(4..8) == Some(b"ftyp")
}

/// The size the picture unpacks to, from the headers alone.
pub(super) fn size(bytes: &[u8]) -> Result<Size, Error> {
    no_panic(|| read_size(bytes))
}

pub(super) fn decode(bytes: &[u8]) -> Result<image::RgbImage, VisionError> {
    let size = size(bytes)?;
    if size.over(MAX_MEGAPIXELS) {
        return Err(VisionError::TooLarge(size));
    }
    let options = DecodeOptions::default()
        .with_max_pixels(Some(size.pixels()))
        .with_transforms(false);
    let image = no_panic(|| {
        let image = heic_rs::decode(bytes, &options)?;
        heic_rs::transform::apply_all(image, &transforms(bytes)?)
    })?;
    image::RgbImage::from_raw(image.width, image.height, image.data).ok_or(VisionError::Dimensions)
}

/// How the file crops, turns and mirrors its main picture, in its order. heic-rs 0.2.0 has the two
/// mirrors the wrong way round: ISO/IEC 23008-12:2022, 6.5.12, has axis 0 exchange top and bottom,
/// and axis 1 left and right.
fn transforms(bytes: &[u8]) -> Result<Vec<Transform>, Error> {
    let file = Context::open(bytes)?;
    let mut transforms = file.props(file.meta.primary)?.transforms;
    for t in &mut transforms {
        if let Transform::Mirror(mirror) = t {
            *mirror = match mirror {
                Mirror::LeftRight => Mirror::TopBottom,
                Mirror::TopBottom => Mirror::LeftRight,
            };
        }
    }
    Ok(transforms)
}

/// The crate means to return an error for any input, but its fuzzing has found panics before.
fn no_panic<T>(f: impl FnOnce() -> Result<T, Error> + std::panic::UnwindSafe) -> Result<T, Error> {
    catch_unwind(f).unwrap_or(Err(Error::Malformed("the decoder stopped")))
}

/// The declared size, or that of the coded pictures where they are larger: they are unpacked
/// whole before anything compares them with the declared one.
fn read_size(bytes: &[u8]) -> Result<Size, Error> {
    let meta = BoxIter::new(bytes).require(b"meta", "meta")?;
    if meta.payload.len() > MAX_META {
        return Err(Error::Unsupported("a list of items over 1 MiB"));
    }
    let file = Context::open(bytes)?;
    // Items made of other items, eight deep, can take the crate forever to put together.
    let nested = |l: &heic_rs::meta::iloc::ItemLocation| l.construction == Construction::Item;
    if file.meta.locations.iter().any(nested) {
        return Err(Error::Unsupported("items stored inside other items"));
    }
    let id = file.meta.primary;
    if file.meta.primary_item()?.is_grid()
        && heic_rs::grid::parse(&file.item_data(id)?)?.tile_count() > MAX_TILES
    {
        return Err(Error::Unsupported("a picture of more than 4096 tiles"));
    }
    let props = file.props(id)?;
    let (width, height) = file.coded_size(id, &props)?;
    let declared = Size { width, height };
    let (columns, rows, pictures) = match file.grid(id)? {
        Some((grid, tiles)) => (grid.columns, grid.rows, tiles),
        None => (1, 1, vec![id]),
    };
    let mut coded = Size {
        width: 0,
        height: 0,
    };
    for picture in pictures {
        let props = file.props(picture)?;
        let config = props.hvcc.ok_or(Error::MissingBox("hvcC"))?;
        for set in config.parameter_sets() {
            // By the unit's own header, as the decoder does, not by the list it is in: type 33,
            // layer 0.
            if matches!(set, [0x42, layer, ..] if layer >> 3 == 0) {
                let size = coded_size(set).ok_or(Error::Truncated("the picture's size"))?;
                coded.width = coded.width.max(size.width);
                coded.height = coded.height.max(size.height);
            }
        }
    }
    let too_large = Error::Malformed("implausible picture dimensions");
    let unpacked = Size {
        width: coded.width.checked_mul(columns).ok_or(too_large.clone())?,
        height: coded.height.checked_mul(rows).ok_or(too_large)?,
    };
    let mut size = if unpacked.pixels() > declared.pixels() {
        unpacked
    } else {
        declared
    };
    if props.rotation().swaps_axes() {
        std::mem::swap(&mut size.width, &mut size.height);
    }
    Ok(size)
}

/// The size of the pictures of an HEVC sequence parameter set (H.265, 7.3.2.2), before the
/// cropping that `heic_rs::hevc::probe` applies: what the decoder allocates.
fn coded_size(set: &[u8]) -> Option<Size> {
    let mut bits = Bits::new(set.get(2..)?);
    bits.take(4)?;
    let sub_layers = bits.take(3)?;
    bits.take(1)?;
    // profile_tier_level: the general profile and level, then those of the sub-layers.
    bits.at += 88 + 8;
    if sub_layers > 0 {
        let present: Vec<_> = (0..8).map(|_| bits.take(2)).collect::<Option<_>>()?;
        for flags in &present[..sub_layers as usize] {
            bits.at += if flags & 2 != 0 { 88 } else { 0 };
            bits.at += if flags & 1 != 0 { 8 } else { 0 };
        }
    }
    bits.exp_golomb()?; // the set's id
    if bits.exp_golomb()? == 3 {
        bits.take(1)?; // separate_colour_plane_flag
    }
    Some(Size {
        width: bits.exp_golomb()?,
        height: bits.exp_golomb()?,
    })
}

/// The bits of a unit's start, without the 3 that HEVC puts after two zero bytes.
struct Bits {
    data: Vec<u8>,
    at: usize,
}

impl Bits {
    fn new(unit: &[u8]) -> Self {
        let mut zeros = 0;
        let mut data = unit[..unit.len().min(256)].to_vec();
        data.retain(|&b| {
            let stuffed = b == 3 && zeros >= 2;
            zeros = if b == 0 { zeros + 1 } else { 0 };
            !stuffed
        });
        Self { data, at: 0 }
    }

    /// The next `n` bits, at most 32.
    fn take(&mut self, n: usize) -> Option<u32> {
        let mut v = 0;
        for at in self.at..self.at + n {
            v = v << 1 | u32::from(self.data.get(at / 8)? >> (7 - at % 8) & 1);
        }
        self.at += n;
        Some(v)
    }

    fn exp_golomb(&mut self) -> Option<u32> {
        let mut zeros = 0;
        while self.take(1)? == 0 {
            zeros += 1;
        }
        // The sizes end at 65535; the decoder refuses more.
        (zeros <= 16).then_some(())?;
        Some((1 << zeros) - 1 + self.take(zeros)?)
    }
}

#[cfg(test)]
mod tests;
