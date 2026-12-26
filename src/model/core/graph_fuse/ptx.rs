//! A [`Program`] as PTX text, for the driver's JIT (no compiler needed on the machine). The
//! templates are the arithmetic of the ops as ggml-cuda's build has it (approximate division,
//! `ex2`, round half away from zero) and ggml's warp and block reductions; ptxas schedules
//! and allocates registers.

use super::program::{Ix, Op, Program};
use std::collections::HashMap;
use std::fmt::Write;

struct Text<'p> {
    p: &'p Program,
    s: String,
    /// Registers used: s32, u64 and temporary f32 (values are `%v`).
    ints: usize,
    longs: usize,
    temps: usize,
    skips: usize,
    known: HashMap<String, String>,
}

/// `region(count, out, p0, ...)`.
fn text(p: &Program) -> String {
    let mut t = Text {
        p,
        s: String::new(),
        ints: 0,
        longs: 0,
        temps: 0,
        skips: 0,
        known: HashMap::new(),
    };
    t.body();
    let params: String = (0..p.args)
        .map(|i| format!(",\n    .param .u64 a{i}"))
        .collect();
    let shared = match p.norms {
        0 => String::new(),
        n => format!("    .shared .align 4 .b8 sums[{}];\n", 128 * n),
    };
    format!(
        ".version 6.4\n.target sm_70\n.address_size 64\n\n.visible .entry region(\n    .param .f32 \
         count,\n    .param .u64 out{params}\n) {{\n{shared}    .reg .f32 %v<{}>;\n    .reg .f32 \
         %sum<{}>;\n    .reg .f32 %t<{}>;\n    .reg .s32 %r<{}>;\n    .reg .u64 %d<{}>;\n    .reg \
         .b16 %h<2>;\n    .reg .pred %first, %zero, %has, %past;\n{}    ret;\n}}\n",
        p.code.len() + 1,
        p.norms + 1,
        t.temps + 1,
        t.ints + 1,
        t.longs + 1,
        t.s,
    )
}

impl Text<'_> {
    fn line(&mut self, l: std::fmt::Arguments<'_>) {
        let _ = writeln!(self.s, "    {l};");
    }
    fn int(&mut self) -> String {
        self.ints += 1;
        format!("%r{}", self.ints)
    }
    fn long(&mut self) -> String {
        self.longs += 1;
        format!("%d{}", self.longs)
    }
    fn temp(&mut self) -> String {
        self.temps += 1;
        format!("%t{}", self.temps)
    }
    /// The register that holds `key`, made by `make` the first time.
    fn once(&mut self, key: String, make: impl FnOnce(&mut Self) -> String) -> String {
        if let Some(r) = self.known.get(&key) {
            return r.clone();
        }
        let r = make(self);
        self.known.insert(key, r.clone());
        r
    }

    /// An index as a register (none: zero) plus a constant.
    fn index(&mut self, x: &Ix) -> (Option<String>, i64) {
        match x {
            Ix::C(c) => (None, *c),
            Ix::Col => (Some("%col".into()), 0),
            Ix::Item(l) => (Some("%i".into()), l * i64::from(self.p.block)),
            Ix::Add(a, b) => {
                let ((a, c), (b, d)) = (self.index(a), self.index(b));
                let r = match (a, b) {
                    (Some(a), Some(b)) => Some(self.once(format!("{a}+{b}"), |t| {
                        let r = t.int();
                        t.line(format_args!("add.s32 {r}, {a}, {b}"));
                        r
                    })),
                    (a, b) => a.or(b),
                };
                (r, c + d)
            }
            Ix::Mul(a, m) => {
                let (a, c) = self.index(a);
                let r = a.map(|a| {
                    self.once(format!("{a}*{m}"), |t| {
                        let r = t.int();
                        t.line(format_args!("mul.lo.s32 {r}, {a}, {m}"));
                        r
                    })
                });
                (r, c * m)
            }
            Ix::Div(a, m) | Ix::Rem(a, m) => {
                let div = matches!(x, Ix::Div(..));
                let (a, mut c) = self.index(a);
                let Some(mut a) = a else {
                    return (None, if div { c / m } else { c % m });
                };
                // Indices are never negative: whole multiples of the divisor come out.
                if c % m != 0 {
                    a = self.once(format!("{a}+#{c}"), |t| {
                        let r = t.int();
                        t.line(format_args!("add.s32 {r}, {a}, {c}"));
                        r
                    });
                    c = 0;
                }
                let r = self.once(format!("{a}{}{m}", if div { "/" } else { "%" }), |t| {
                    let r = t.int();
                    let two = (*m as u64).is_power_of_two();
                    match (div, two) {
                        (true, true) => {
                            t.line(format_args!("shr.u32 {r}, {a}, {}", m.trailing_zeros()))
                        }
                        (false, true) => t.line(format_args!("and.b32 {r}, {a}, {}", m - 1)),
                        (true, false) => t.line(format_args!("div.u32 {r}, {a}, {m}")),
                        (false, false) => t.line(format_args!("rem.u32 {r}, {a}, {m}")),
                    }
                    r
                });
                (Some(r), if div { c / m } else { 0 })
            }
        }
    }

    /// `[register+bytes]` of element `at` (of `size` bytes) from the pointer in `base`.
    fn address(&mut self, base: &str, at: &Ix, size: i64, more: i64) -> String {
        let (r, c) = self.index(at);
        let from = match r {
            None => base.to_string(),
            Some(r) => self.once(format!("{base}[{r}*{size}]"), |t| {
                let d = t.long();
                t.line(format_args!("mad.wide.s32 {d}, {r}, {size}, {base}"));
                d
            }),
        };
        format!("[{from}+{}]", c * size + more)
    }

    /// Reduces `x` over the warp with `op` as ggml's `warp_reduce_*` does; the result's register.
    fn warp(&mut self, op: &str, x: &str) -> String {
        let mut x = x.to_string();
        for o in [16, 8, 4, 2, 1] {
            let (y, z) = (self.temp(), self.temp());
            self.line(format_args!("shfl.sync.bfly.b32 {y}, {x}, {o}, 31, -1"));
            self.line(format_args!("{op} {z}, {x}, {y}"));
            x = z;
        }
        x
    }

    fn body(&mut self) {
        let p = self.p;
        self.s.push_str(
            "    .reg .s32 %thread, %lane, %i, %col, %cta;\n    .reg .u64 %out;\n    .reg .f32 %count;\n",
        );
        self.line(format_args!("ld.param.f32 %count, [count]"));
        self.line(format_args!("ld.param.u64 %out, [out]"));
        self.line(format_args!("cvta.to.global.u64 %out, %out"));
        for a in 0..p.args {
            let _ = writeln!(self.s, "    .reg .u64 %a{a};");
            self.line(format_args!("ld.param.u64 %a{a}, [a{a}]"));
            self.line(format_args!("cvta.to.global.u64 %a{a}, %a{a}"));
        }
        self.line(format_args!("mov.u32 %thread, %tid.x"));
        self.line(format_args!("and.b32 %lane, %thread, 31"));
        self.line(format_args!("setp.eq.s32 %first, %lane, 0"));
        self.line(format_args!("mov.u32 %cta, %ctaid.x"));
        if p.norms == 0 {
            self.line(format_args!("mad.lo.s32 %i, %cta, 256, %thread"));
            self.line(format_args!("mov.u32 %col, %ctaid.y"));
        } else {
            self.line(format_args!("mov.s32 %i, %thread"));
            self.line(format_args!("mov.s32 %col, %cta"));
            for n in 0..p.norms {
                self.line(format_args!("mov.f32 %sum{n}, 0f00000000"));
            }
        }
        for (v, op) in &p.code {
            self.op(*v, op);
        }
    }

    fn op(&mut self, v: usize, op: &Op) {
        const ONE: &str = "0f3F800000";
        match op {
            Op::Only(l) => {
                self.skips += 1;
                let (n, end) = (self.skips, self.p.k - l * i64::from(self.p.block));
                self.line(format_args!("setp.ge.s32 %past, %i, {end}"));
                self.line(format_args!("@%past bra skip{n}"));
            }
            Op::All => {
                let _ = writeln!(self.s, "skip{}:", self.skips);
            }
            Op::Load(a, x) => {
                let at = self.address(&format!("%a{a}"), x, 4, 0);
                self.line(format_args!("ld.global.f32 %v{v}, {at}"));
            }
            Op::Zero => self.line(format_args!("mov.f32 %v{v}, 0f00000000")),
            Op::Mul(a, b) => self.line(format_args!("mul.rn.ftz.f32 %v{v}, %v{a}, %v{b}")),
            Op::Add(a, b) => self.line(format_args!("add.rn.ftz.f32 %v{v}, %v{a}, %v{b}")),
            Op::Fma(a, b, c) => {
                self.line(format_args!("fma.rn.ftz.f32 %v{v}, %v{a}, %v{b}, %v{c}"))
            }
            Op::Sigmoid(a) | Op::Silu(a) => {
                let (e, f, g) = (self.temp(), self.temp(), self.temp());
                // exp(-x) as 2^(-x log2 e).
                self.line(format_args!("mul.rn.ftz.f32 {e}, %v{a}, 0fBFB8AA3B"));
                self.line(format_args!("ex2.approx.ftz.f32 {f}, {e}"));
                self.line(format_args!("add.rn.ftz.f32 {g}, {f}, {ONE}"));
                match op {
                    Op::Sigmoid(_) => self.line(format_args!("rcp.approx.ftz.f32 %v{v}, {g}")),
                    _ => self.line(format_args!("div.approx.ftz.f32 %v{v}, %v{a}, {g}")),
                }
            }
            Op::Square(n, a) => self.line(format_args!(
                "fma.rn.ftz.f32 %sum{n}, %v{a}, %v{a}, %sum{n}"
            )),
            Op::Scale(n, eps) => self.scale(v, *n, *eps),
            Op::StoreF32 { arg, at, v } => {
                let base = arg.map_or("%out".into(), |a| format!("%a{a}"));
                let at = self.address(&base, at, 4, 0);
                self.line(format_args!("st.global.f32 {at}, %v{v}"));
            }
            Op::StoreQ8 { offset, at, v } => self.q8_1(*offset as i64, at, *v),
        }
    }

    fn scale(&mut self, v: usize, n: usize, eps: f32) {
        let warp = self.warp("add.rn.ftz.f32", &format!("%sum{n}"));
        let base = 128 * n;
        let own = self.once("own sum".into(), |t| {
            let r = t.int();
            // warp * 4: the thread's number without its lane, over 8.
            t.line(format_args!("shr.u32 {r}, %thread, 5"));
            t.line(format_args!("shl.b32 {r}, {r}, 2"));
            r
        });
        let lanes = self.once("lane's sum".into(), |t| {
            let r = t.int();
            t.line(format_args!("shl.b32 {r}, %lane, 2"));
            t.line(format_args!("setp.lt.s32 %has, %lane, {}", t.p.block / 32));
            r
        });
        let (a, b) = (self.int(), self.int());
        self.line(format_args!("mov.u32 {a}, sums"));
        self.line(format_args!("add.s32 {b}, {a}, {lanes}"));
        self.line(format_args!("add.s32 {a}, {a}, {own}"));
        self.line(format_args!("@%first st.shared.f32 [{a}+{base}], {warp}"));
        self.line(format_args!("bar.sync 0"));
        let x = self.temp();
        self.line(format_args!("mov.f32 {x}, 0f00000000"));
        self.line(format_args!("@%has ld.shared.f32 {x}, [{b}+{base}]"));
        let sum = self.warp("add.rn.ftz.f32", &x);
        let (m, e) = (self.temp(), self.temp());
        // ggml's `tmp / ncols + eps` as its build rounds it: the assembler makes the division a
        // multiplication by the reciprocal and joins the add to it, one rounding for both.
        self.line(format_args!("rcp.approx.ftz.f32 {m}, %count"));
        self.line(format_args!(
            "fma.rn.ftz.f32 {e}, {m}, {sum}, 0f{:08X}",
            eps.to_bits()
        ));
        self.line(format_args!("rsqrt.approx.ftz.f32 %v{v}, {e}"));
    }

    /// ggml's `quantize_q8_1` of one value per lane.
    fn q8_1(&mut self, offset: i64, at: &Ix, v: usize) {
        const HALF: &str = "0f3F000000";
        let block = self.address("%out", at, 36, offset);
        let (base, start) = block[1..block.len() - 1]
            .split_once('+')
            .expect("base+bytes");
        let start: i64 = start.parse().expect("bytes");
        let lane = self.once(format!("{base}+lane"), |t| {
            let d = t.long();
            t.line(format_args!("mad.wide.s32 {d}, %lane, 1, {base}"));
            d
        });
        let a = self.temp();
        self.line(format_args!("abs.ftz.f32 {a}, %v{v}"));
        let max = self.warp("max.ftz.f32", &a);
        let sum = self.warp("add.rn.ftz.f32", &format!("%v{v}"));
        let (d, x, h, r) = (self.temp(), self.temp(), self.temp(), self.temp());
        self.line(format_args!("div.approx.ftz.f32 {d}, {max}, 0f42FE0000"));
        self.line(format_args!("div.approx.ftz.f32 {x}, %v{v}, {d}"));
        self.line(format_args!("copysign.f32 {h}, {x}, {HALF}"));
        self.line(format_args!("add.rz.ftz.f32 {r}, {x}, {h}"));
        let q = self.int();
        self.line(format_args!("cvt.rzi.ftz.s32.f32 {q}, {r}"));
        self.line(format_args!("setp.eq.ftz.f32 %zero, {max}, 0f00000000"));
        self.line(format_args!("selp.b32 {q}, 0, {q}, %zero"));
        self.line(format_args!("st.global.b8 [{lane}+{}], {q}", start + 4));
        self.line(format_args!("cvt.rn.f16.f32 %h0, {d}"));
        self.line(format_args!("cvt.rn.f16.f32 %h1, {sum}"));
        self.line(format_args!("@%first st.global.b16 [{base}+{start}], %h0"));
        self.line(format_args!(
            "@%first st.global.b16 [{base}+{}], %h1",
            start + 2
        ));
    }
}

/// The kernel of `p`, ready to launch.
pub(super) fn kernel(p: &Program) -> super::launch::Kernel {
    super::launch::Kernel {
        text: text(p),
        grid: p.grid,
        block: [p.block, 1, 1],
        count: p.count,
        reach: p.reach(),
    }
}
