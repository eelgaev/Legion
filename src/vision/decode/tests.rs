use super::*;
use crate::vision::size::tests::{gif, jpeg, png, vp8, vp8x, webp};

/// A zlib stream of zeros, `258 * runs + 1` bytes unpacked, at 13 bits per run.
fn zeros(runs: usize) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    let (mut byte, mut used) = (0u8, 0);
    let mut put = |bits: &str| {
        for bit in bits.bytes() {
            byte |= (bit - b'0') << used;
            used += 1;
            if used == 8 {
                out.push(byte);
                (byte, used) = (0, 0);
            }
        }
    };
    // The last block, with the fixed codes: a zero, copies of it 258 bytes long, the end.
    put("110");
    put("00110000");
    for _ in 0..runs {
        put("1100010100000");
    }
    put("0000000");
    put("0000000");
    // The checksum, which stb does not read.
    out.extend([0; 4]);
    out
}

#[test]
fn a_huge_claim_is_refused_before_it_is_decoded() {
    for file in [
        png((100_000, 100_000), (16, 6, true), &zeros(1)),
        jpeg(65_535, 65_535, 0xc2, 4),
        gif(65_535, 65_535),
        webp(&[vp8x(60_000, 60_000, 0), vp8(16_383, 16_383)]),
    ] {
        let e = decode(&file).unwrap_err();
        assert!(matches!(e, VisionError::TooLarge(_)), "{e}");
    }
}

/// A header of one pixel, whose data goes on for a megabyte.
#[test]
fn data_beyond_the_header_stops_at_the_budget() {
    let bomb = png((1, 1), (8, 2, false), &zeros(4096));
    assert!(bomb.len() < 8 << 10);
    let e = stb_decode(&bomb, 64 << 10).unwrap_err();
    assert!(matches!(e, VisionError::MoreThanHeader), "{e}");
    // The next image on this thread has a budget of its own, and a little extra data is fine.
    let image = decode(&png((1, 1), (8, 2, false), &zeros(2))).unwrap();
    assert_eq!((image.dimensions(), image.as_raw()), ((1, 1), &vec![0; 3]));
}

#[test]
fn a_small_header_has_a_small_budget() {
    let size = |width, height| Size { width, height };
    assert!(budget(size(1, 1), 20 << 20) < 64 << 20);
}

/// The PNG that takes the most per pixel fits without the slack small images have.
#[test]
fn the_budget_holds_an_interlaced_16_bit_png() {
    let side = 512;
    // Four 2-byte samples a pixel, and a filter byte per row of each of the seven passes.
    let raw = side * side * 8 + 2 * side;
    let file = png((512, 512), (16, 6, true), &zeros(raw / 258 + 1));
    let size = size::unpacked(&file).unwrap();
    let image = stb_decode(&file, budget(size, file.len()) - BUDGET_SLACK).unwrap();
    assert_eq!(image.dimensions(), (512, 512));
    assert!(image.as_raw().iter().all(|&b| b == 0));
}

#[test]
fn a_webp_still_decodes() {
    let image = image::RgbImage::from_fn(5, 3, |x, y| image::Rgb([x as u8 * 50, y as u8 * 80, 7]));
    let mut file = Cursor::new(Vec::new());
    image.write_to(&mut file, image::ImageFormat::WebP).unwrap();
    assert_eq!(decode(file.get_ref()).unwrap(), image);
}
