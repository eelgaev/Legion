//! Matvecs of 1-4 quantized weights over one input whose Q8_1 blocks are ready, as one PTX
//! kernel with ggml-cuda's bits: the warps, rows per CTA, K loop, dot products and sums of
//! `mul_mat_vec_q` (mmvq.cu and vecdotq.cuh, MIT) as ggml's nvcc build rounds them. With `glu`
//! the two weights are a gate and up pair and `up * silu(gate)` is written, as ggml's own fused
//! matvec writes it at one column. For compute capability 7.x, where ggml's table of warps is
//! the one below.
//!
//! A weight format is four small pieces: how ggml walks its blocks ([`walk`]), where a lane
//! reads ([`lane`]), what it reads of the input ([`column`]) and the products of one block
//! ([`block`]). Everything around them is the same for all.

use super::launch::{Glu, Kernel};
use crate::ggml::{ffi, row_size, types};
use std::fmt::Write;

/// Most weights one launch reads.
pub(super) const MAX_WEIGHTS: usize = 4;

/// Bytes of a block of 32 Q8_1 values.
const Y_BLOCK: i64 = 36;

/// How ggml walks a weight type: values a block, lanes a block (`qi / vdr`), blocks a warp
/// takes in a K step.
struct Walk {
    values: i64,
    lanes: i64,
    per_warp: i64,
}

fn walk(ty: ffi::ggml_type) -> Option<Walk> {
    let w = |values, lanes, per_warp| Walk {
        values,
        lanes,
        per_warp,
    };
    match ty {
        types::Q8_0 => Some(w(32, 4, 8)),
        types::Q5_0 => Some(w(32, 2, 16)),
        types::Q4_K | types::Q5_K => Some(w(256, 16, 2)),
        types::Q6_K => Some(w(256, 32, 1)),
        types::NVFP4 => Some(w(64, 2, 16)),
        _ => None,
    }
}

/// Whether ggml-cuda runs a matmul of `n` columns and rows of `k` values of this weight type on
/// the kernel written here, on compute capability `cc` (`ggml_cuda_should_use_mmvq`).
pub(super) fn covers(ty: ffi::ggml_type, k: i64, n: i64, cc: i32) -> bool {
    let most = match (cc, ty) {
        (70, types::Q4_K) => 5,
        (70, types::Q5_K) => 6,
        (70, types::Q6_K) => 7,
        (70..80, _) => 8,
        _ => 0,
    };
    (1..=most).contains(&n) && walk(ty).is_some_and(|w| k > 0 && k % w.values == 0)
}

/// (warps, rows) of a CTA: `calc_nwarps`, `calc_rows_per_block` and, at one column, the small-K
/// variant.
fn cta(ty: ffi::ggml_type, w: &Walk, k: i64, n: i64) -> (i64, i64) {
    match n {
        1 => {
            let warps = match ty {
                types::Q4_K | types::Q5_K | types::Q6_K => 2,
                _ => 4,
            };
            (
                warps,
                if k / w.values < warps * w.per_warp {
                    warps
                } else {
                    1
                },
            )
        }
        2..=4 => (4, 2),
        _ => (2, 2),
    }
}

struct Asm {
    s: String,
    r: usize,
    d: usize,
    f: usize,
    h: usize,
}

macro_rules! asm {
    ($a:expr, $($t:tt)*) => {{ let _ = writeln!($a.s, "    {};", format_args!($($t)*)); }};
}

impl Asm {
    fn r(&mut self) -> String {
        self.r += 1;
        format!("%r{}", self.r)
    }
    fn d(&mut self) -> String {
        self.d += 1;
        format!("%d{}", self.d)
    }
    fn f(&mut self) -> String {
        self.f += 1;
        format!("%f{}", self.f)
    }
    fn h(&mut self) -> String {
        self.h += 1;
        format!("%h{}", self.h)
    }
    fn load(&mut self, ty: &str, at: &str) -> String {
        let r = self.r();
        asm!(self, "ld.global.{ty} {r}, [{at}]");
        r
    }
    /// Four bytes at a place with two-byte alignment.
    fn pair(&mut self, base: &str, at: i64) -> String {
        let (a, b, r) = (self.h(), self.h(), self.r());
        asm!(self, "ld.global.u16 {a}, [{base}+{at}]");
        asm!(self, "ld.global.u16 {b}, [{base}+{}]", at + 2);
        asm!(self, "mov.b32 {r}, {{{a}, {b}}}");
        r
    }
    fn half(&mut self, base: &str, at: i64) -> String {
        let (h, f) = (self.h(), self.f());
        asm!(self, "ld.global.u16 {h}, [{base}+{at}]");
        asm!(self, "cvt.f32.f16 {f}, {h}");
        f
    }
    fn int(&mut self, op: &str, a: &str, b: impl std::fmt::Display) -> String {
        let r = self.r();
        asm!(self, "{op} {r}, {a}, {b}");
        r
    }
    fn offset(&mut self, base: &str, index: &str, bytes: i64) -> String {
        let d = self.d();
        asm!(self, "mad.wide.u32 {d}, {index}, {bytes}, {base}");
        d
    }
    fn dot(&mut self, a: &str, b: &str, c: &str) -> String {
        let r = self.r();
        asm!(self, "dp4a.s32.s32 {r}, {a}, {b}, {c}");
        r
    }
    /// The byte at a place as NVFP4's unsigned E4M3 scale, halved (the values are doubled).
    fn ue4m3(&mut self, at: &str) -> String {
        let x = self.load("u8", at);
        let low = self.int("and.b32", &x, 7);
        let bits = self.int("and.b32", &x, 127);
        let exponent = self.int("shr.u32", &bits, 3);
        let bits = self.int("shl.b32", &bits, 20);
        let bits = self.int("add.u32", &bits, 0x3B80_0000);
        let (tiny, f) = (self.f(), self.f());
        asm!(self, "cvt.rn.f32.u32 {tiny}, {low}");
        asm!(self, "mul.rn.f32 {tiny}, {tiny}, 0f3A800000");
        asm!(self, "mov.b32 {f}, {bits}");
        asm!(self, "setp.eq.u32 %pick, {exponent}, 0");
        asm!(self, "selp.f32 {f}, {tiny}, {f}, %pick");
        asm!(self, "setp.eq.u32 %pick, {x}, 127");
        asm!(self, "selp.f32 {f}, 0f00000000, {f}, %pick");
        f
    }
    /// The eight E2M1 codes of `q`, doubled, as two ints of bytes: the low and the high nibbles.
    fn e2m1(&mut self, q: &str, table: &[String]) -> [String; 2] {
        let index = self.int("and.b32", q, 0x7777_7777);
        let next = self.int("shr.u32", &index, 16);
        let mut look = |lo: &str, hi: &str| {
            let halves = [&index, &next].map(|i| {
                let r = self.r();
                asm!(self, "prmt.b32 {r}, {lo}, {hi}, {i}");
                r
            });
            [0x6420, 0x7531].map(|pick| {
                let r = self.r();
                asm!(self, "prmt.b32 {r}, {}, {}, {pick}", halves[0], halves[1]);
                r
            })
        };
        let plus = look(&table[0], &table[1]);
        let minus = look(&table[2], &table[3]);
        let up = self.int("shl.b32", q, 4);
        [(0, up), (1, q.to_string())].map(|(i, signs)| {
            let (mask, r) = (self.r(), self.r());
            // Each byte's top bit eight times.
            asm!(self, "prmt.b32 {mask}, {signs}, {signs}, 47768");
            asm!(self, "lop3.b32 {r}, {mask}, {}, {}, 202", minus[i], plus[i]);
            r
        })
    }
    fn float(&mut self, a: &str) -> String {
        let f = self.f();
        asm!(self, "cvt.rn.f32.s32 {f}, {a}");
        f
    }
    fn fma(&mut self, a: &str, b: &str, c: &str) -> String {
        let f = self.f();
        asm!(self, "fma.rn.ftz.f32 {f}, {a}, {b}, {c}");
        f
    }
}

/// A column's values for one lane and block: the ints its dot products read and the scales.
struct Column {
    u: Vec<String>,
    d: Vec<String>,
}

/// Offsets of a lane in its block, the same for every row and column.
struct Lane {
    weight: String,
    input: String,
    more: Vec<String>,
}

/// Everything before the K loop that depends on the lane only. `base`s are added in the loop.
fn lane(a: &mut Asm, ty: ffi::ggml_type) -> Lane {
    match ty {
        // iqs = 2 * (tid % 4): ints iqs and iqs + 1 of both.
        types::Q8_0 => {
            let q = a.int("and.b32", "%thread", 3);
            let at = a.int("shl.b32", &q, 3);
            Lane {
                weight: at.clone(),
                input: at,
                more: vec![],
            }
        }
        // h = tid % 16: part h / 4 of the block, int h % 4.
        types::Q4_K | types::Q5_K => {
            let h = a.int("and.b32", "%thread", 15);
            let part = a.int("shr.u32", &h, 2);
            let c = a.int("and.b32", &h, 3);
            let c = a.int("shl.b32", &c, 2);
            let g = a.int("shl.b32", &part, 5);
            let weight = a.int("add.u32", &g, &c);
            let y = a.int("mul.lo.u32", &part, 2 * Y_BLOCK);
            let odd = a.int("and.b32", &part, 1);
            let odd = a.int("shl.b32", &odd, 1);
            asm!(a, "setp.gt.u32 %late, {part}, 1");
            Lane {
                weight,
                input: y,
                more: vec![c, odd, part],
            }
        }
        // iqs = 2 * (tid % 2): ints iqs and iqs + 1 of the low bits.
        types::Q5_0 => {
            let q = a.int("and.b32", "%thread", 1);
            let at = a.int("shl.b32", &q, 3);
            Lane {
                weight: at.clone(),
                input: at.clone(),
                more: vec![at],
            }
        }
        // Half the block a lane: two groups of 16 values with a scale each.
        types::NVFP4 => {
            let q = a.int("and.b32", "%thread", 1);
            let weight = a.int("shl.b32", &q, 4);
            let input = a.int("mul.lo.u32", &q, Y_BLOCK);
            let scale = a.int("shl.b32", &q, 1);
            // E2M1 doubled, the codes 0-3, 4-7 and their negatives.
            let mut more = vec![scale];
            for word in ["0x03020100U", "0x0C080604U", "0xFDFEFF00U", "0xF4F8FAFCU"] {
                let r = a.r();
                asm!(a, "mov.u32 {r}, {word}");
                more.push(r);
            }
            Lane {
                weight,
                input,
                more,
            }
        }
        // iqs = tid % 32.
        _ => {
            let q = a.int("and.b32", "%thread", 31);
            let half = a.int("shr.u32", &q, 4);
            let in_half = a.int("and.b32", &q, 15);
            let eighth = a.int("shr.u32", &in_half, 3);
            let quarter = a.int("shr.u32", &in_half, 2);
            let seven = a.int("and.b32", &q, 7);
            let weight = a.int("shl.b32", &q, 2);
            let y4 = a.int("shl.b32", &half, 2);
            let y = a.int("add.u32", &y4, &eighth);
            let input = a.int("mul.lo.u32", &y, Y_BLOCK);
            let h8 = a.int("shl.b32", &half, 3);
            let scale = a.int("add.u32", &h8, &quarter);
            let high = a.int("add.u32", &h8, &seven);
            let high = a.int("shl.b32", &high, 2);
            let shift = a.int("shl.b32", &eighth, 1);
            let int = a.int("shl.b32", &seven, 2);
            Lane {
                weight,
                input,
                more: vec![int, scale, high, shift],
            }
        }
    }
}

/// One column's part of the block: `y` its first Q8_1 block for this weight block.
fn column(a: &mut Asm, ty: ffi::ggml_type, l: &Lane, y: &str) -> Column {
    let at = a.offset(y, &l.input, 1);
    match ty {
        types::Q8_0 => Column {
            u: vec![
                a.load("u32", &format!("{at}+4")),
                a.load("u32", &format!("{at}+8")),
            ],
            d: vec![a.half(y, 0)],
        },
        types::Q5_0 => Column {
            u: [4, 20, 8, 24]
                .iter()
                .map(|o| a.load("u32", &format!("{at}+{o}")))
                .collect(),
            d: vec![a.half(y, 0), a.half(y, 2)],
        },
        types::Q4_K | types::Q5_K => {
            let q = a.offset(&at, &l.more[0], 1);
            Column {
                u: [4, 20, 40, 56]
                    .iter()
                    .map(|o| a.load("u32", &format!("{q}+{o}")))
                    .collect(),
                d: vec![a.half(&at, 0), a.half(&at, 36)],
            }
        }
        types::NVFP4 => Column {
            u: (0..8)
                .map(|i| a.load("u32", &format!("{at}+{}", 4 + 4 * i)))
                .collect(),
            d: vec![a.half(&at, 0)],
        },
        _ => {
            let q = a.offset(&at, &l.more[0], 1);
            Column {
                u: [4, 76]
                    .iter()
                    .map(|o| a.load("u32", &format!("{q}+{o}")))
                    .collect(),
                d: vec![a.half(&at, 0), a.half(&at, 72)],
            }
        }
    }
}

/// Adds a weight block's products with every column to the columns' sums. `w`: the block.
fn block(a: &mut Asm, ty: ffi::ggml_type, l: &Lane, w: &str, cols: &[Column], sums: &[String]) {
    const LOW: i64 = 0x0F0F_0F0F;
    match ty {
        types::Q8_0 => {
            let at = a.offset(w, &l.weight, 1);
            let v = [a.pair(&at, 2), a.pair(&at, 6)];
            let d = a.half(w, 0);
            for (c, sum) in cols.iter().zip(sums) {
                let s = a.dot(&v[0], &c.u[0], "%nil");
                let s = a.dot(&v[1], &c.u[1], &s);
                let (s, m) = (a.float(&s), a.f());
                asm!(a, "mul.rn.ftz.f32 {m}, {d}, {}", c.d[0]);
                asm!(a, "fma.rn.ftz.f32 {sum}, {m}, {s}, {sum}");
            }
        }
        types::Q4_K | types::Q5_K => {
            let at = a.offset(w, &l.weight, 1);
            let low = if ty == types::Q5_K { 48 } else { 16 };
            let q = [0, 16].map(|o| a.load("u32", &format!("{at}+{}", low + o)));
            // Q5_K: a fifth bit of each value, those of a part in one bit of every byte.
            let fifth = (ty == types::Q5_K).then(|| {
                let at = a.offset(w, &l.more[0], 1);
                let shift = a.int("shl.b32", &l.more[2], 1);
                [16, 32].map(|o| {
                    let x = a.load("u32", &format!("{at}+{o}"));
                    let r = a.r();
                    asm!(a, "shr.u32 {r}, {x}, {shift}");
                    r
                })
            });
            let s = a.offset(w, &l.more[1], 1);
            let s: Vec<String> = [4, 8, 12]
                .iter()
                .map(|o| a.load("u16", &format!("{s}+{o}")))
                .collect();
            // The part's scale and minimum, 6 bits each, two of both.
            let pick = |a: &mut Asm, own: &str, shift: i64| {
                let early = a.int("and.b32", own, 0x3F3F);
                let low = a.int("shr.u32", &s[2], shift);
                let low = a.int("and.b32", &low, 0x0F0F);
                let high = a.int("and.b32", own, 0xC0C0);
                let high = a.int("shr.u32", &high, 2);
                let late = a.int("or.b32", &low, &high);
                let r = a.r();
                asm!(a, "selp.b32 {r}, {late}, {early}, %late");
                [a.int("and.b32", &r, 63), a.int("shr.u32", &r, 8)]
            };
            let scale = pick(a, &s[0], 0);
            let min = pick(a, &s[1], 4);
            let (d, dmin) = (a.half(w, 0), a.half(w, 2));
            let v: Vec<[String; 2]> = [0, 4]
                .iter()
                .map(|&sh| {
                    [0, 1].map(|i| {
                        let x = a.int("shr.u32", &q[i], sh);
                        let x = a.int("and.b32", &x, LOW);
                        let Some(fifth) = &fifth else { return x };
                        // The first nibbles' bits go up by 4, the second ones', a bit higher, by 3.
                        let h = a.int("shl.b32", &fifth[i], 4 - sh / 4);
                        let h = a.int("and.b32", &h, 0x1010_1010);
                        a.int("or.b32", &x, &h)
                    })
                })
                .collect();
            for (c, sum) in cols.iter().zip(sums) {
                let (mut fd, mut fm) = ("0f00000000".to_string(), "0f00000000".to_string());
                for i in 0..2 {
                    let (u0, u1) = (&c.u[2 * i], &c.u[2 * i + 1]);
                    let p = a.dot(&v[i][0], u0, "%nil");
                    let p = a.dot(&v[i][1], u1, &p);
                    let o = a.dot("%ones", u0, "%nil");
                    let o = a.dot("%ones", u1, &o);
                    let p = a.int("mul.lo.s32", &p, &scale[i]);
                    let o = a.int("mul.lo.s32", &o, &min[i]);
                    let (p, o) = (a.float(&p), a.float(&o));
                    fd = a.fma(&c.d[i], &p, &fd);
                    fm = a.fma(&c.d[i], &o, &fm);
                }
                // `fd * d - fm * dmin`: ptxas rounds the first product and the difference once
                // in ggml's build (its PTX leaves the rounding open), the second on its own.
                let (y, m, z) = (a.f(), a.f(), a.f());
                asm!(a, "mul.rn.ftz.f32 {y}, {fm}, {dmin}");
                asm!(a, "neg.f32 {m}, {y}");
                asm!(a, "fma.rn.ftz.f32 {z}, {fd}, {d}, {m}");
                asm!(a, "add.rn.ftz.f32 {sum}, {z}, {sum}");
            }
        }
        types::Q5_0 => {
            let at = a.offset(w, &l.weight, 1);
            let low = [a.pair(&at, 6), a.pair(&at, 10)];
            let bits = a.pair(w, 2);
            let mut v = vec![];
            for (i, low) in low.iter().enumerate() {
                // The fifth bits of these 8 values: four of the first half's, four of the other's.
                let (own, r) = (a.int("add.u32", &l.more[0], 4 * i as i64), a.r());
                asm!(a, "shr.u32 {r}, {bits}, {own}");
                for half in 0..2 {
                    let x = a.int("shr.u32", low, 4 * half);
                    let mut x = a.int("and.b32", &x, LOW);
                    let four = a.int("shr.u32", &r, 16 * half);
                    for bit in 0..4 {
                        let b = a.int("shl.b32", &four, 4 + 7 * bit);
                        let b = a.int("and.b32", &b, 0x10 << (8 * bit));
                        x = a.int("or.b32", &x, &b);
                    }
                    v.push(x);
                }
            }
            let d = a.half(w, 0);
            for (c, sum) in cols.iter().zip(sums) {
                let mut p = "%nil".to_string();
                for (v, u) in v.iter().zip(&c.u) {
                    p = a.dot(v, u, &p);
                }
                let (p, m) = (a.float(&p), a.f());
                // 16 off every value: 8 lanes' worth of the input's sum.
                asm!(a, "mul.rn.ftz.f32 {m}, {}, 0fC1000000", c.d[1]);
                let x = a.fma(&c.d[0], &p, &m);
                asm!(a, "fma.rn.ftz.f32 {sum}, {d}, {x}, {sum}");
            }
        }
        types::NVFP4 => {
            let at = a.offset(w, &l.weight, 1);
            let s = a.offset(w, &l.more[0], 1);
            let mut v = vec![];
            let mut scale = vec![];
            for i in 0..2 {
                scale.push(a.ue4m3(&format!("{s}+{i}")));
                for int in 0..2 {
                    let q = a.load("u32", &format!("{at}+{}", 4 + 8 * i + 4 * int));
                    v.push(a.e2m1(&q, &l.more[1..]));
                }
            }
            for (c, sum) in cols.iter().zip(sums) {
                let mut f = "0f00000000".to_string();
                for i in 0..2 {
                    let u = &c.u[4 * i..];
                    let (first, second) = (&v[2 * i], &v[2 * i + 1]);
                    let p = a.dot(&first[0], &u[0], "%nil");
                    let p = a.dot(&first[1], &u[2], &p);
                    let p = a.dot(&second[0], &u[1], &p);
                    let p = a.dot(&second[1], &u[3], &p);
                    let (p, d) = (a.float(&p), a.f());
                    asm!(a, "mul.rn.ftz.f32 {d}, {}, {}", scale[i], c.d[0]);
                    f = a.fma(&d, &p, &f);
                }
                asm!(a, "add.rn.ftz.f32 {sum}, {sum}, {f}");
            }
        }
        _ => {
            let at = a.offset(w, &l.weight, 1);
            let low = a.pair(&at, 0);
            let high = a.offset(w, &l.more[2], 1);
            let high = a.pair(&high, 128);
            let high = a.int("shr.u32", &high, &l.more[3]);
            let s = a.offset(w, &l.more[1], 1);
            let scale = [
                a.load("s8", &format!("{s}+192")),
                a.load("s8", &format!("{s}+196")),
            ];
            let d = a.half(w, 208);
            let up = a.int("shl.b32", &high, 4);
            let v: Vec<String> = [(low.clone(), up), (a.int("shr.u32", &low, 4), high)]
                .into_iter()
                .map(|(l, h)| {
                    let l = a.int("and.b32", &l, LOW);
                    let h = a.int("and.b32", &h, 0x3030_3030);
                    // Each byte less 32, no borrow between bytes.
                    let x = a.int("or.b32", &l, &h);
                    let x = a.int("or.b32", &x, "0x80808080U");
                    let x = a.int("sub.u32", &x, "0x20202020U");
                    a.int("xor.b32", &x, "0x80808080U")
                })
                .collect();
            for (c, sum) in cols.iter().zip(sums) {
                let mut f = "0f00000000".to_string();
                for i in 0..2 {
                    let p = a.dot(&v[i], &c.u[i], "%nil");
                    let p = a.int("mul.lo.s32", &p, &scale[i]);
                    let p = a.float(&p);
                    f = a.fma(&c.d[i], &p, &f);
                }
                asm!(a, "fma.rn.ftz.f32 {sum}, {d}, {f}, {sum}");
            }
        }
    }
}

/// The kernel of the weights' matvecs (`rows` of each, `k` values a row) with `n` columns.
/// Sources: the Q8_1 blocks, then the weights (with `glu`: gate, up), then with `scaled` one F32
/// a weight, which its results are multiplied by. Output: each weight's
/// `[rows, n]` one after the other (with `glu`: one).
pub(super) fn kernel(
    ty: ffi::ggml_type,
    k: i64,
    rows: &[i64],
    n: i64,
    glu: impl Into<Glu>,
    scaled: bool,
) -> Kernel {
    let act = glu.into();
    let glu = act != Glu::No;
    let w = walk(ty).expect("a covered type");
    let (warps, rpb) = cta(ty, &w, k, n);
    let blocks = k / w.values;
    let step = w.per_warp * warps;
    let bytes = row_size(ty, w.values as usize) as i64;
    let row = blocks * bytes;
    let y_col = k / 32 * Y_BLOCK;
    let y_block = w.values / 32 * Y_BLOCK;
    let parts = if glu { 1 } else { rows.len() };
    let ctas: i64 = rows[..parts].iter().map(|r| r / rpb).sum();
    let a = &mut Asm {
        s: String::new(),
        r: 0,
        d: 0,
        f: 0,
        h: 0,
    };
    let sources = 1 + rows.len() * if scaled { 2 } else { 1 };
    for i in 0..sources {
        asm!(a, "ld.param.u64 %a{i}, [a{i}]");
        asm!(a, "cvta.to.global.u64 %a{i}, %a{i}");
    }
    asm!(a, "ld.param.u64 %out, [out]");
    asm!(a, "cvta.to.global.u64 %out, %out");
    asm!(a, "mov.u32 %nil, 0");
    asm!(a, "mov.u32 %ones, 16843009");
    asm!(a, "mov.u32 %lane, %tid.x");
    asm!(a, "mov.u32 %warp, %tid.y");
    asm!(a, "mad.lo.u32 %thread, %warp, 32, %lane");
    asm!(a, "mov.u32 %row, %ctaid.x");
    asm!(a, "mov.u32 %height, {}", rows[0]);
    asm!(a, "mov.u64 %w0, %a1");
    if scaled {
        asm!(a, "mov.u64 %s0, %a{}", 1 + rows.len());
    }
    // The weight this CTA's rows are in.
    let (mut first, mut at) = (0, 0);
    asm!(a, "mov.u32 %cta, %row");
    for i in 1..parts {
        first += rows[i - 1] / rpb;
        at += rows[i - 1] * n * 4;
        asm!(a, "setp.ge.u32 %p, %cta, {first}");
        asm!(a, "@%p sub.u32 %row, %cta, {first}");
        asm!(a, "@%p mov.u32 %height, {}", rows[i]);
        asm!(a, "@%p mov.u64 %w0, %a{}", i + 1);
        if scaled {
            asm!(a, "@%p mov.u64 %s0, %a{}", i + 1 + rows.len());
        }
        asm!(a, "@%p add.u64 %to, %out, {at}");
        if i == 1 {
            asm!(a, "@!%p mov.u64 %to, %out");
        }
    }
    if parts == 1 {
        asm!(a, "mov.u64 %to, %out");
    }
    asm!(a, "mul.lo.u32 %row, %row, {rpb}");
    asm!(a, "mad.wide.u32 %to, %row, 4, %to");
    let l = lane(a, ty);
    let kbx = a.int("shr.u32", "%thread", w.lanes.trailing_zeros());
    asm!(a, "mov.u32 %kbx, {kbx}");
    // Rows and columns start at this lane's first block and go on by a step.
    let sides = if glu { 2 } else { 1 };
    for s in 0..sides {
        let base = if s == 0 {
            "%w0".to_string()
        } else {
            "%a2".into()
        };
        asm!(a, "mad.wide.u32 %x{s}, %row, {row}, {base}");
        asm!(a, "mad.wide.u32 %x{s}, %kbx, {bytes}, %x{s}");
        for i in 0..rpb * n {
            asm!(a, "mov.f32 %sum{s}_{i}, 0f00000000");
        }
    }
    asm!(a, "mad.wide.u32 %y, %kbx, {y_block}, %a0");
    asm!(a, "setp.ge.u32 %p, %kbx, {blocks}");
    asm!(a, "@%p bra done");
    a.s.push_str("loop:\n");
    let cols: Vec<Column> = (0..n)
        .map(|j| {
            let y = a.d();
            asm!(a, "add.u64 {y}, %y, {}", j * y_col);
            column(a, ty, &l, &y)
        })
        .collect();
    for i in 0..rpb {
        for s in 0..sides {
            let x = a.d();
            asm!(a, "add.u64 {x}, %x{s}, {}", i * row);
            let sums: Vec<String> = (0..n).map(|j| format!("%sum{s}_{}", j * rpb + i)).collect();
            block(a, ty, &l, &x, &cols, &sums);
        }
    }
    for s in 0..sides {
        asm!(a, "add.u64 %x{s}, %x{s}, {}", step * bytes);
    }
    asm!(a, "add.u64 %y, %y, {}", step * y_block);
    asm!(a, "add.u32 %kbx, %kbx, {step}");
    asm!(a, "setp.lt.u32 %p, %kbx, {blocks}");
    asm!(a, "@%p bra loop");
    a.s.push_str("done:\n");
    // The warps' sums, added in order by the first, then over its lanes.
    let sums = sides * rpb * n;
    let place = |warp: i64, s: i64, i: i64| 128 * ((warp - 1) * sums + s * rpb * n + i);
    let lane4 = a.int("shl.b32", "%lane", 2);
    let shared = a.r();
    asm!(a, "mov.u32 {shared}, sums");
    let mine = a.int("add.u32", &shared, &lane4);
    if warps > 1 {
        let own = a.r();
        asm!(a, "mad.lo.s32 {own}, %warp, {}, {mine}", 128 * sums);
        asm!(a, "setp.ne.u32 %p, %warp, 0");
        asm!(a, "@!%p bra kept");
        for s in 0..sides {
            for i in 0..rpb * n {
                asm!(a, "st.shared.f32 [{own}+{}], %sum{s}_{i}", place(0, s, i));
            }
        }
        a.s.push_str("kept:\n");
        asm!(a, "bar.sync 0");
        asm!(a, "@%p ret");
    }
    for j in 0..n {
        for i in 0..rpb {
            let total: Vec<String> = (0..sides)
                .map(|s| {
                    let mut x = format!("%sum{s}_{}", j * rpb + i);
                    for warp in 1..warps {
                        let (y, z) = (a.f(), a.f());
                        asm!(
                            a,
                            "ld.shared.f32 {y}, [{mine}+{}]",
                            place(warp, s, j * rpb + i)
                        );
                        asm!(a, "add.rn.ftz.f32 {z}, {x}, {y}");
                        x = z;
                    }
                    for o in [16, 8, 4, 2, 1] {
                        let (y, z) = (a.f(), a.f());
                        asm!(a, "shfl.sync.bfly.b32 {y}, {x}, {o}, 31, -1");
                        asm!(a, "add.rn.ftz.f32 {z}, {x}, {y}");
                        x = z;
                    }
                    if scaled {
                        // The gate's or up's scale; without GLU the one the row belongs to.
                        let (at, by, z) = (a.d(), a.f(), a.f());
                        if glu {
                            asm!(a, "mov.u64 {at}, %a{}", 1 + rows.len() + s as usize);
                        } else {
                            asm!(a, "mov.u64 {at}, %s0");
                        }
                        asm!(a, "ld.global.nc.f32 {by}, [{at}]");
                        asm!(a, "mul.rn.ftz.f32 {z}, {x}, {by}");
                        x = z;
                    }
                    x
                })
                .collect();
            let r = if glu {
                let [t, u, r] = [(); 3].map(|()| a.f());
                for l in act.lines(&total[0], &t, &u) {
                    asm!(a, "{l}");
                }
                asm!(a, "mul.rn.ftz.f32 {r}, {t}, {}", total[1]);
                r
            } else {
                total[0].clone()
            };
            let to = a.d();
            asm!(a, "mad.wide.u32 {to}, %height, {}, %to", j * 4);
            asm!(a, "setp.eq.u32 %p, %lane, {i}");
            asm!(a, "@%p st.global.f32 [{to}+{}], {r}", i * 4);
        }
    }
    let params: String = (0..sources)
        .map(|i| format!(",\n    .param .u64 a{i}"))
        .collect();
    let pointers: String = (0..sources).map(|i| format!(", %a{i}")).collect();
    let totals: String = (0..sides)
        .flat_map(|s| (0..rpb * n).map(move |i| format!("%sum{s}_{i}")))
        .collect::<Vec<_>>()
        .join(", ");
    let text = format!(
        ".version 6.4\n.target sm_70\n.address_size 64\n\n.visible .entry region(\n    .param .f32 \
         count,\n    .param .u64 out{params}\n) {{\n    .shared .align 4 .b8 sums[{}];\n    .reg \
         .u64 %out, %to, %w0, %s0, %x0, %x1, %y{pointers}, %d<{}>;\n    .reg .b32 %lane, %warp, \
         %thread, %cta, %row, %height, %kbx, %nil, %ones, %r<{}>;\n    .reg .f32 {totals}, %f<{}>;\n    .reg \
         .b16 %h<{}>;\n    .reg .pred %p, %late, %pick;\n{}    ret;\n}}\n",
        128 * sums * (warps - 1).max(1),
        a.d + 1,
        a.r + 1,
        a.f + 1,
        a.h + 1,
        a.s
    );
    let mut reach = vec![
        (rows[..parts].iter().sum::<i64>() * n * 4) as usize,
        (y_col * n) as usize,
    ];
    reach.extend(rows.iter().map(|r| (r * row) as usize));
    if scaled {
        reach.extend(rows.iter().map(|_| 4));
    }
    Kernel {
        text: act.target(text),
        grid: [ctas as u32, 1, 1],
        block: [32, warps as u32, 1],
        count: 0.0,
        reach,
    }
}
