use super::*;

fn png_chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let len = (data.len() as u32).to_be_bytes();
    // stb does not check the CRC.
    [&len[..], kind, data, &[0; 4]].concat()
}

/// A PNG of `width × height` with `depth` bits per sample and `idat` as its data.
pub(crate) fn png(
    (width, height): (u32, u32),
    (depth, color, interlaced): (u8, u8, bool),
    idat: &[u8],
) -> Vec<u8> {
    let (w, h) = (width.to_be_bytes(), height.to_be_bytes());
    let head = [&w[..], &h, &[depth, color, 0, 0, u8::from(interlaced)]].concat();
    [
        b"\x89PNG\r\n\x1a\n".to_vec(),
        png_chunk(b"IHDR", &head),
        png_chunk(b"IDAT", idat),
        png_chunk(b"IEND", &[]),
    ]
    .concat()
}

/// A JPEG that ends after its frame header, `sof` 0xc0 (baseline) or 0xc2 (progressive).
pub(crate) fn jpeg(width: u16, height: u16, sof: u8, components: u8) -> Vec<u8> {
    let (w, h) = (width.to_be_bytes(), height.to_be_bytes());
    let mut file = vec![0xff, 0xd8, 0xff, sof, 0, 8 + 3 * components, 8];
    file.extend([h[0], h[1], w[0], w[1], components]);
    for id in 1..=components {
        file.extend([id, 0x11, 0]);
    }
    file
}

pub(crate) fn gif(width: u16, height: u16) -> Vec<u8> {
    let (w, h) = (width.to_le_bytes(), height.to_le_bytes());
    [&b"GIF89a"[..], &w, &h, &[0; 3]].concat()
}

fn bmp(width: i32, height: i32) -> Vec<u8> {
    let mut file = b"BM".to_vec();
    for v in [0, 0, 54, 40, width, height, 1 | 24 << 16, 0, 0, 0, 0, 0, 0] {
        file.extend(v.to_le_bytes());
    }
    file
}

fn chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let len = (data.len() as u32).to_le_bytes();
    let pad = vec![0; data.len() % 2];
    [&kind[..], &len, data, &pad].concat()
}

pub(crate) fn webp(chunks: &[Vec<u8>]) -> Vec<u8> {
    let body = [&b"WEBP"[..], &chunks.concat()].concat();
    chunk(b"RIFF", &body)
}

pub(crate) fn vp8(width: u16, height: u16) -> Vec<u8> {
    let (w, h) = (width.to_le_bytes(), height.to_le_bytes());
    let head = [&[0x10, 0, 0, 0x9d, 0x01, 0x2a][..], &w, &h].concat();
    chunk(b"VP8 ", &head)
}

fn vp8l(width: u32, height: u32) -> Vec<u8> {
    let bits = (width - 1) | (height - 1) << 14;
    chunk(b"VP8L", &[&[0x2f][..], &bits.to_le_bytes()].concat())
}

pub(crate) fn vp8x(width: u32, height: u32, flags: u8) -> Vec<u8> {
    let (w, h) = ((width - 1).to_le_bytes(), (height - 1).to_le_bytes());
    chunk(b"VP8X", &[&[flags, 0, 0, 0][..], &w[..3], &h[..3]].concat())
}

fn anmf(frame: &[u8]) -> Vec<u8> {
    chunk(b"ANMF", &[&[0; 16][..], frame].concat())
}

fn size(width: u32, height: u32) -> Option<Size> {
    Some(Size { width, height })
}

#[test]
fn sizes_come_from_the_header_of_every_format() {
    let rgba16 = (16, 6, true);
    assert_eq!(
        unpacked(&png((100_000, 90_000), rgba16, &[])),
        size(100_000, 90_000)
    );
    for components in [1, 3, 4] {
        for sof in [0xc0, 0xc2] {
            let file = jpeg(65_535, 65_000, sof, components);
            assert_eq!(unpacked(&file), size(65_535, 65_000));
        }
    }
    assert_eq!(unpacked(&gif(65_535, 60_000)), size(65_535, 60_000));
    assert_eq!(unpacked(&bmp(50_000, 40_000)), size(50_000, 40_000));
    assert_eq!(unpacked(&bmp(50_000, -40_000)), size(50_000, 40_000));
    assert_eq!(
        unpacked(&webp(&[vp8(16_383, 16_000)])),
        size(16_383, 16_000)
    );
    assert_eq!(
        unpacked(&webp(&[vp8l(16_384, 16_000)])),
        size(16_384, 16_000)
    );
}

#[test]
fn a_png_with_apples_chunk_first_has_its_size() {
    let plain = png((70_000, 3), (8, 2, false), &[]);
    let file = [&plain[..8], &png_chunk(b"CgBI", &[0; 4]), &plain[8..]].concat();
    assert_eq!(unpacked(&file), size(70_000, 3));
}

/// The decoder unpacks a frame before it compares it with its canvas.
#[test]
fn a_webp_is_as_large_as_its_largest_frame() {
    let canvas = |flags| vp8x(1, 1, flags);
    let still = webp(&[canvas(0), chunk(b"EXIF", &[0; 3]), vp8(16_383, 16_383)]);
    assert_eq!(unpacked(&still), size(16_383, 16_383));
    let alpha = chunk(b"ALPH", &[0]);
    let frame = [alpha, vp8(16_383, 16_383)].concat();
    let animated = webp(&[canvas(2), chunk(b"ANIM", &[0; 6]), anmf(&frame)]);
    assert_eq!(unpacked(&animated), size(16_383, 16_383));
    let animated = webp(&[vp8x(20_000, 15_000, 2), anmf(&vp8l(10, 10))]);
    assert_eq!(unpacked(&animated), size(20_000, 15_000));
}

#[test]
fn a_file_cut_short_has_no_pixels_and_does_not_panic() {
    let frame = webp(&[vp8x(9, 9, 2), anmf(&vp8(9, 9))]);
    for file in [
        png((9, 9), (8, 2, false), &[]),
        jpeg(9, 9, 0xc0, 3),
        gif(9, 9),
        bmp(9, 9),
        frame,
    ] {
        for end in 0..file.len() {
            let _ = unpacked(&file[..end]);
        }
        // stb reads zeros past the end of a GIF's header.
        assert_eq!(unpacked(&file[..8]).map_or(0, Size::pixels), 0);
    }
    assert_eq!(unpacked(b""), None);
}

#[test]
fn an_image_over_the_limit_is_refused_with_both_sizes() {
    let fits = png((10_000, 10_000), (8, 2, false), &[]);
    let over = png((10_001, 10_000), (8, 2, false), &[]);
    assert_eq!(check([&fits[..]], 100), Ok(()));
    assert_eq!(
        check([&fits[..], &over], 100).unwrap_err(),
        "image 2 of 2 is 10001 x 10000 pixels (100.1 megapixels), more than the 100 megapixels \
         an image may have (--max-image-megapixels)"
    );
}

#[test]
fn images_of_a_request_add_up() {
    let file = gif(10_000, 10_000);
    assert_eq!(check([&file[..]; 2], 100), Ok(()));
    assert_eq!(
        check([&file[..]; 3], 100).unwrap_err(),
        "the request's 3 images are 300 megapixels together, more than the 200 megapixels a \
         request may have (twice --max-image-megapixels)"
    );
    // One without a size is the decoder's to refuse.
    assert_eq!(check([&b"\x89PNG"[..]], 100), Ok(()));
}

#[test]
fn the_default_takes_the_largest_cameras() {
    // 200 megapixel phones, and a 151 megapixel medium format back.
    for (w, h) in [(16_384, 12_288), (14_204, 10_652)] {
        assert_eq!(check([&gif(w, h)[..]], DEFAULT_MEGAPIXELS), Ok(()));
    }
}
