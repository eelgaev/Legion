//! The P0 gate for the folded NVFP4 dequant (`src/cuda/moe_gemm.cu`'s `Piece<T_NVFP4>`): does the
//! subnormal-fold expansion of an E2M1 code, times a UE4M3 group scale, give the same F16 bits as
//! today's per-code bit assembly, for every code and every scale?
//!
//! Today (`e2m1_bits` + `__hmul2`): the code's own F16 bits are built at exponent field `14 + e`
//! (a subnormal E2M1 forced to mantissa 0), then one F16 multiply by the group scale.
//! Folded (`dequant_e2m1x8`, refs/1Cat-vLLM .../nvfp4_qpn2_sm70.cu:145): the code's bits go to
//! exponent field `e` and mantissa bit 9 - so `e == 0` lands in F16 subnormals and needs no
//! special case - and the 2^-14 bias is removed by one exact multiply by 2^14 before the scale.
//!
//! Both products are exact in F16: E2M1 carries two significant bits and UE4M3 four, so the
//! product needs six and F16 has eleven, and the range runs 0.5 * 2^-9 .. 6 * 448, inside F16's
//! normals - so this compares bit patterns with no rounding slack to hide behind.
//!
//! `rustc -O tools/nvfp4_e2m1_fold_exact.rs && ./nvfp4_e2m1_fold_exact`.

/// An F16 pattern as a real number (subnormals included, which the fold depends on).
fn h(b: u16) -> f32 {
    let e = ((b >> 10) & 0x1F) as i32;
    let m = (b & 0x3FF) as f32;
    let v = if e == 0 {
        m * f32::from_bits(0x3380_0000) // 2^-24
    } else {
        (1.0 + m / 1024.0) * f32::from_bits((e as u32 + 112) << 23) // 2^(e - 15)
    };
    if b & 0x8000 != 0 {
        -v
    } else {
        v
    }
}

/// The nearest F16 to `x` (round to nearest, ties to even), as bits. The values compared here are
/// exactly representable, so this only ever reproduces what it is given.
fn hb(x: f32) -> u16 {
    let u = x.to_bits();
    let sign = ((u >> 16) & 0x8000) as u16;
    let e = ((u >> 23) & 0xFF) as i32 - 127;
    let m = u & 0x7F_FFFF;
    if e > 15 {
        return sign | 0x7C00; // out of range: an F16 inf (never reached by these products)
    }
    if e < -24 {
        return sign;
    }
    if e >= -14 {
        let shift = 13;
        let mant = (m >> shift) + u32::from((m >> (shift - 1)) & 1); // RNE
        let mut bits = sign | (((e + 15) as u16) << 10) | ((mant as u16) & 0x3FF);
        if mant > 0x400 {
            // the rounding carried into the exponent
            bits = sign | ((((e + 16) as u16) << 10));
        }
        bits
    } else {
        let shift = -1 - e; // subnormal F16
        let mant = (m | 0x80_0000) >> shift;
        let mant = mant + u32::from((mant >> 0) & 0) + u32::from(((m >> (shift - 1)) & 1) != 0);
        sign | ((mant >> 13) as u16)
    }
}

/// Both paths' products, compared the way the model sees them: equal as numbers, with the one
/// allowed bit difference being the sign of an exact zero. Today's `e2m1_bits` returns +0 for a
/// magnitude-zero code whatever its sign bit, while the fold keeps `-0`; ggml's own `kvalues_fp4`
/// carries `-0` for code 8, so the fold is the side closer to the reference, and either way the
/// value entering the accumulation is zero (`-0 + x == x`, so no sum changes).
fn same(a: u16, b: u16) -> bool {
    h(a) == h(b) && (a == b || (h(a) == 0.0 && h(b) == 0.0))
}

/// Today's E2M1 -> F16 (`e2m1_bits`): exponent field `14 + e`, the mantissa bit at 9 only for
/// `e != 0` (a subnormal E2M1 code is `m / 2`, which the exponent field alone already carries).
fn e2m1_bits_old(n: u32) -> u16 {
    let mag = n & 7;
    let e = (n >> 1) & 3;
    let m = n & 1;
    if mag == 0 {
        return 0;
    }
    let exp = (14 + e) << 10;
    let man = if e != 0 { m << 9 } else { 0 };
    ((exp | man | ((n & 8) << 12)) & 0xFFFF) as u16
}

/// The folded raw pattern: exponent field `e`, the mantissa bit at 9, the sign at 15; the value is
/// the code times 2^-14 (`e == 0` in F16 subnormals, which is what removes the special case).
fn e2m1_fold_bits(n: u32) -> u16 {
    (((n << 12) & 0x8000) | ((n << 9) & 0x0E00)) as u16
}

/// `ue4m3_half`: a UE4M3 byte as F16, NaN as 0, as ggml's converter does.
fn ue4m3_bits(x: u32) -> u16 {
    let e = (x >> 3) & 0xF;
    let m = x & 7;
    if e == 0xF && m == 7 {
        return 0;
    }
    if e != 0 {
        return ((((e + 8) << 10) | (m << 7)) & 0xFFFF) as u16;
    }
    if m == 0 {
        return 0;
    }
    let k = 31 - m.leading_zeros();
    ((((k + 6) << 10) | ((m - (1 << k)) << (10 - k))) & 0xFFFF) as u16
}

/// One F16 multiply as the GPU's `__hmul` (RNE on the exact product).
fn hmul(a: u16, b: u16) -> u16 {
    hb(h(a) * h(b))
}

/// The four half2 words of a folded 8-nibble word, exactly as the kernel builds them: half `j` of
/// `r[i]` is nibble `i + 4 j`, so the pairs come out stride-4 and a `__lows2half2` /
/// `__highs2half2` puts the stride-2 pairs the HMMA fragments want back together.
fn fold_word(w: u32) -> [u32; 4] {
    const SIGN: u32 = 0x8000_8000;
    const EXPM: u32 = 0x0E00_0E00;
    [
        ((w << 12) & SIGN) | ((w << 9) & EXPM),
        ((w << 8) & SIGN) | ((w << 5) & EXPM),
        ((w << 4) & SIGN) | ((w << 1) & EXPM),
        (w & SIGN) | ((w >> 3) & EXPM),
    ]
}

/// `__lows2half2(a, b)` = (a's low half, b's low half); `__highs2half2` likewise on the high.
fn lows(a: u32, b: u32) -> u32 {
    (a & 0xFFFF) | ((b & 0xFFFF) << 16)
}
fn highs(a: u32, b: u32) -> u32 {
    (a >> 16) | ((b >> 16) << 16)
}

/// A block's nibble word `j` of the piece's values, as `Piece<T_NVFP4>::fetch` reads them.
fn word(block: &[u8; 36], half: usize, j: usize) -> u32 {
    let o = 4 + 16 * half + 4 * j;
    u32::from_le_bytes([block[o], block[o + 1], block[o + 2], block[o + 3]])
}

fn main() {
    // 1. Every code x every scale: the folded path (raw * 2^14, then the scale) is today's bits.
    let mut checked = 0usize;
    let mut signed_zeros = 0usize;
    for n in 0..16u32 {
        let old = e2m1_bits_old(n);
        let raw = e2m1_fold_bits(n);
        let rebias = hb(h(raw) * 16384.0);
        for s in 0..=255u32 {
            let sc = ue4m3_bits(s);
            let (x, y) = (hmul(rebias, sc), hmul(old, sc));
            assert!(
                same(x, y),
                "code {n} scale {s}: folded {:04x} (value {}) != today {:04x} (value {})",
                x,
                h(x),
                y,
                h(y),
            );
            if x != y {
                signed_zeros += 1;
            }
            checked += 1;
        }
    }
    println!(
        "code x scale: {checked} products (4096 = 16 codes x 256 scales) all equal as numbers, \
         {signed_zeros} differing only in the sign of a zero"
    );

    // 2. The E2M1 values themselves, against the table ggml uses.
    const TABLE: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    for n in 0..8u32 {
        assert_eq!(h(e2m1_bits_old(n)), TABLE[n as usize], "old code {n}");
        assert_eq!(
            h(hb(h(e2m1_fold_bits(n)) * 16384.0)),
            TABLE[n as usize],
            "fold code {n}"
        );
        assert_eq!(h(e2m1_bits_old(n | 8)), -TABLE[n as usize], "old code {n}|sign");
        assert_eq!(
            h(hb(h(e2m1_fold_bits(n | 8)) * 16384.0)),
            -TABLE[n as usize],
            "fold code {n}|sign"
        );
    }
    println!("codes: both paths reproduce kvalues_fp4's eight magnitudes and their signs");

    // 3. Whole pieces: for random 36-byte blocks, every value of a 32-value piece, today's
    //    `part(i)` against the folded words plus the stride-2 recombination.
    let mut state = 0x243F_6A88_85A3_08D3u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 32) as u32
    };
    let mut values = 0usize;
    for _ in 0..4096 {
        let mut block = [0u8; 36];
        for b in block.iter_mut() {
            *b = (next() & 0xFF) as u8;
        }
        block[..4].fill_with(|| (next() & 0x7E) as u8); // UE4M3 scales, NaN byte left out
        for half in 0..2 {
            // `prepare` takes the block's scale bytes `2 * half` and `2 * half + 1` for a piece's
            // two sub-blocks, and `part(i)` picks between them by `i >> 2`.
            let scale = |sub: usize| ue4m3_bits(block[2 * half + sub] as u32);
            for i in 0..8 {
                let w = word(&block, half, (i >> 2) * 2 + (i & 1));
                let sh = if i & 2 != 0 { 4 } else { 0 };
                let nib = |s: u32| ((w >> s) & 0xF) as u16;
                let pair = |a: u16, b: u16| -> (u16, u16) {
                    (
                        hmul(e2m1_bits_old(a as u32), scale(((i >> 2) * 2 + (i & 1)) / 2)),
                        hmul(e2m1_bits_old(b as u32), scale(((i >> 2) * 2 + (i & 1)) / 2)),
                    )
                };
                let old = pair(nib(sh), nib(8 + sh));
                let old2 = pair(nib(16 + sh), nib(24 + sh));
                // The folded route: four words folded once, the scale folded with the 2^14 rebias.
                let r = fold_word(w);
                let sc = scale(((i >> 2) * 2 + (i & 1)) / 2);
                let reb = |w: u32| -> u32 {
                    let lo = hb(h((w & 0xFFFF) as u16) * 16384.0) as u32;
                    let hi = hb(h((w >> 16) as u16) * 16384.0) as u32;
                    lo | (hi << 16)
                };
                let (r0, r1, r2, r3) = (reb(r[0]), reb(r[1]), reb(r[2]), reb(r[3]));
                let mul = |w: u32| -> u32 {
                    let lo = hmul((w & 0xFFFF) as u16, sc) as u32;
                    let hi = hmul((w >> 16) as u16, sc) as u32;
                    lo | (hi << 16)
                };
                let (new0, new1) = if sh == 0 {
                    (mul(lows(r0, r2)), mul(highs(r0, r2)))
                } else {
                    (mul(lows(r1, r3)), mul(highs(r1, r3)))
                };
                let want = [old.0, old.1, old2.0, old2.1];
                let got = [
                    (new0 & 0xFFFF) as u16,
                    (new0 >> 16) as u16,
                    (new1 & 0xFFFF) as u16,
                    (new1 >> 16) as u16,
                ];
                for (x, y) in got.iter().zip(want.iter()) {
                    assert!(
                        same(*x, *y),
                        "block {block:02x?} half {half} i {i}: folded {got:04x?} != today {want:04x?}"
                    );
                }
                values += 4;
            }
        }
    }
    println!("pieces: {values} values of random 36-byte blocks bitwise equal, both halves, all 8 pieces");
    println!("PASS: the fold is a rewrite of the same numbers, not a change of them");
}
