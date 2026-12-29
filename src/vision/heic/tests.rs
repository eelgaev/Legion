use super::*;
use crate::vision::decode::decode as decode_any;

const STRIPS: &[u8] = include_bytes!("../../../tests/data/vision/rgb-strips-96.heic");
const STRIPS_PNG: &[u8] = include_bytes!("../../../tests/data/vision/rgb-strips-96.ref.png");
const GRID: &[u8] = include_bytes!("../../../tests/data/vision/full-range-no-colr.heic");
const GRID_PNG: &[u8] = include_bytes!("../../../tests/data/vision/full-range-no-colr.ref.png");

/// The mean and the largest difference of two pictures' samples.
fn difference(a: &image::RgbImage, b: &image::RgbImage) -> (f64, u8) {
    assert_eq!(a.dimensions(), b.dimensions());
    let each = || {
        a.as_raw()
            .iter()
            .zip(b.as_raw())
            .map(|(a, b)| a.abs_diff(*b))
    };
    let sum: u64 = each().map(u64::from).sum();
    (sum as f64 / a.as_raw().len() as f64, each().max().unwrap())
}

/// `file` with the four bytes `from` replaced where they first stand, and those after them.
fn patched(file: &[u8], from: &[u8; 4], to: &[u8]) -> Vec<u8> {
    let at = file.windows(4).position(|w| w == from).unwrap();
    [&file[..at], to, &file[at + to.len()..]].concat()
}

/// The tiled file has a property without a meaning (`free`), which these make a turn or a mirror.
fn turned(angle: u8) -> Vec<u8> {
    patched(GRID, b"free", &[b'i', b'r', b'o', b't', angle])
}

#[test]
fn pictures_match_apples_decode() {
    // Where two colours meet, Apple blends the half-size colour planes another way: up to 47 there.
    for (heic, png, most) in [(STRIPS, STRIPS_PNG, 4), (GRID, GRID_PNG, 60)] {
        let (mean, max) = difference(&decode_any(heic).unwrap(), &decode_any(png).unwrap());
        assert!(mean < 1.0 && max <= most, "mean {mean}, largest {max}");
    }
}

#[test]
fn a_tiled_picture_is_turned_and_mirrored_as_the_file_says() {
    use image::imageops::{flip_horizontal, flip_vertical, rotate90, rotate180, rotate270};
    let plain = decode_any(GRID).unwrap();
    // The file counts quarter turns to the left, `image` to the right.
    assert_eq!(decode_any(&turned(1)).unwrap(), rotate270(&plain));
    assert_eq!(decode_any(&turned(2)).unwrap(), rotate180(&plain));
    assert_eq!(decode_any(&turned(3)).unwrap(), rotate90(&plain));
    let mirrored = |axis| patched(GRID, b"free", &[b'i', b'm', b'i', b'r', axis]);
    // Axis 0 exchanges top and bottom.
    assert_eq!(decode_any(&mirrored(0)).unwrap(), flip_vertical(&plain));
    assert_eq!(decode_any(&mirrored(1)).unwrap(), flip_horizontal(&plain));
}

/// The start of the strips' size box, for a claim of another size.
fn claiming(width: u32, height: u32) -> Vec<u8> {
    let (w, h) = (width.to_be_bytes(), height.to_be_bytes());
    patched(STRIPS, b"ispe", &[&b"ispe\0\0\0\0"[..], &w, &h].concat())
}

#[test]
fn the_size_comes_from_the_header() {
    let of = |file: &[u8]| size(file).map(|s| (s.width, s.height)).unwrap();
    // Coded with a margin, which the decoder unpacks and then cuts off.
    assert_eq!(of(STRIPS), (160, 64));
    assert_eq!(of(GRID), (128, 128));
    assert_eq!(of(&claiming(50_000, 40_000)), (50_000, 40_000));
    let e = decode_any(&claiming(50_000, 40_000)).unwrap_err();
    assert!(matches!(e, VisionError::TooLarge(_)), "{e}");
}

/// The coded picture is unpacked whole, whatever the file declares.
#[test]
fn a_coded_picture_larger_than_declared_counts() {
    let coded = size(&claiming(1, 1)).unwrap();
    assert_eq!((coded.width, coded.height), (160, 64));
}

#[test]
fn a_coded_size_is_read_past_sub_layers_and_stuffed_bytes() {
    // Four bits, three of sub-layers, one; the general profile and level; their flags.
    let mut bits = format!("0000{:03b}1{}{}", 2, "0".repeat(88), "01011010");
    bits += &format!("1101{}{}", "00".repeat(6), "1".repeat(88 + 8 + 8));
    // Set 0, 4:2:0, 40000 x 30000: Exp-Golomb.
    for v in [0u32, 1, 40_000, 30_000] {
        let code = format!("{:b}", v + 1);
        bits += &format!("{}{code}", "0".repeat(code.len() - 1));
    }
    bits += &"0".repeat(8 - bits.len() % 8);
    let mut unit = vec![0x42, 0x01];
    for byte in bits.as_bytes().chunks(8) {
        let byte = byte.iter().fold(0, |v, b| v << 1 | (b - b'0'));
        if unit.ends_with(&[0, 0]) && byte <= 3 {
            unit.push(3);
        }
        unit.push(byte);
    }
    assert!(unit.windows(3).any(|w| w == [0, 0, 3]));
    let size = coded_size(&unit).unwrap();
    assert_eq!((size.width, size.height), (40_000, 30_000));
}

#[test]
fn a_damaged_file_is_an_error() {
    for file in [STRIPS, GRID] {
        for end in 0..file.len() {
            assert!(decode_any(&file[..end]).is_err(), "cut at {end}");
        }
        for at in 0..file.len() {
            for flip in [0x01, 0xff] {
                let mut file = file.to_vec();
                file[at] ^= flip;
                let _ = decode_any(&file);
            }
        }
    }
}

#[test]
fn an_avif_file_is_named_as_such() {
    let e = decode_any(&patched(STRIPS, b"heic", b"avif")).unwrap_err();
    assert!(e.to_string().contains("AVIF"), "{e}");
}
