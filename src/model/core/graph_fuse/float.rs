//! Matvecs of 1-4 BF16 weights over one F32 input as one PTX kernel with ggml-cuda's bits: the
//! block size, sums and order of `mul_mat_vec_f` (mmvf.cu, MIT), a CTA per row. With `glu` the
//! two weights are a gate and up pair and `up * silu(gate)` is written. Compute capability 7.x,
//! where ggml-cuda has no BF16 tensor cores and takes this path up to 8 columns.

use super::launch::{Glu, Kernel};
use std::fmt::Write;

/// Whether ggml-cuda runs `n` columns of rows of `k` BF16 values this way on `cc`.
pub(super) fn covers(k: i64, n: i64, cc: i32) -> bool {
    (70..80).contains(&cc) && (1..=8).contains(&n) && k > 0 && k % 2 == 0
}

/// Threads a CTA: the fewest, in whole warps up to 256, with the fewest loop turns.
fn threads(k: i64) -> i64 {
    let turns = |b: i64| (k + 2 * b - 1) / (2 * b);
    (1..=8)
        .map(|w| 32 * w)
        .min_by_key(|&b| (turns(b), b))
        .expect("a size")
}

/// The kernel of the weights' matvecs (`rows` of each, `k` values a row) with `n` columns
/// `stride` bytes apart. Sources: the input, then the weights (with `glu`: gate, up). Output:
/// each weight's `[rows, n]` one after the other (with `glu`: one).
pub(super) fn kernel(k: i64, stride: i64, rows: &[i64], n: i64, glu: impl Into<Glu>) -> Kernel {
    let act = glu.into();
    let glu = act != Glu::No;
    let block = threads(k);
    let warps = block / 32;
    let parts = if glu { 1 } else { rows.len() };
    let sides = if glu { 2 } else { 1 };
    let mut s = String::new();
    macro_rules! asm {
        ($($t:tt)*) => {{ let _ = writeln!(s, "    {};", format_args!($($t)*)); }};
    }
    for i in 0..=rows.len() {
        asm!("ld.param.u64 %a{i}, [a{i}]");
        asm!("cvta.to.global.u64 %a{i}, %a{i}");
    }
    asm!("ld.param.u64 %to, [out]");
    asm!("cvta.to.global.u64 %to, %to");
    asm!("mov.u32 %thread, %tid.x");
    asm!("and.b32 %lane, %thread, 31");
    asm!("mov.u32 %cta, %ctaid.x");
    asm!("mov.u32 %row, %cta");
    asm!("mov.u32 %height, {}", rows[0]);
    asm!("mov.u64 %w0, %a1");
    let (mut first, mut at) = (0, 0);
    asm!("mov.u64 %out, %to");
    for i in 1..parts {
        first += rows[i - 1];
        at += rows[i - 1] * n * 4;
        asm!("setp.ge.u32 %p, %cta, {first}");
        asm!("@%p sub.u32 %row, %cta, {first}");
        asm!("@%p mov.u32 %height, {}", rows[i]);
        asm!("@%p mov.u64 %w0, %a{}", i + 1);
        asm!("@%p add.u64 %to, %out, {at}");
    }
    asm!("mad.wide.u32 %to, %row, 4, %to");
    if glu {
        asm!("mov.u64 %w1, %a2");
    }
    for i in 0..sides {
        asm!("mad.wide.u32 %w{i}, %row, {}, %w{i}", 2 * k);
        asm!("mad.wide.u32 %w{i}, %thread, 4, %w{i}");
        for j in 0..n {
            asm!("mov.f32 %s{i}_{j}, 0f00000000");
        }
    }
    asm!("mad.wide.u32 %x, %thread, 8, %a0");
    asm!("mov.u32 %col, %thread");
    asm!("setp.ge.u32 %p, %col, {}", k / 2);
    asm!("@%p bra done");
    s.push_str("loop:\n");
    for i in 0..sides {
        asm!("ld.global.u32 %v, [%w{i}]");
        asm!("shl.b32 %m, %v, 16");
        asm!("mov.b32 %l{i}, %m");
        asm!("and.b32 %m, %v, 0xFFFF0000U");
        asm!("mov.b32 %h{i}, %m");
    }
    for j in 0..n {
        asm!("ld.global.v2.f32 {{%y0, %y1}}, [%x+{}]", j * stride);
        for i in 0..sides {
            asm!("fma.rn.ftz.f32 %s{i}_{j}, %l{i}, %y0, %s{i}_{j}");
            asm!("fma.rn.ftz.f32 %s{i}_{j}, %h{i}, %y1, %s{i}_{j}");
        }
    }
    for i in 0..sides {
        asm!("add.u64 %w{i}, %w{i}, {}", 4 * block);
    }
    asm!("add.u64 %x, %x, {}", 8 * block);
    asm!("add.u32 %col, %col, {block}");
    asm!("setp.lt.u32 %p, %col, {}", k / 2);
    asm!("@%p bra loop");
    s.push_str("done:\n");
    let over_lanes = |s: &mut String, x: &str| {
        for o in [16, 8, 4, 2, 1] {
            let _ = writeln!(s, "    shfl.sync.bfly.b32 %t, {x}, {o}, 31, -1;");
            let _ = writeln!(s, "    add.rn.ftz.f32 {x}, {x}, %t;");
        }
    };
    for i in 0..sides {
        for j in 0..n {
            over_lanes(&mut s, &format!("%s{i}_{j}"));
        }
    }
    if warps > 1 {
        // Each warp's sum, then the first warp's lanes add them up.
        asm!("mov.u32 %m, sums");
        asm!("shr.u32 %v, %thread, 5");
        asm!("mad.lo.s32 %own, %v, 4, %m");
        asm!("setp.eq.u32 %p, %lane, 0");
        for i in 0..sides {
            for j in 0..n {
                asm!("@%p st.shared.f32 [%own+{}], %s{i}_{j}", 128 * (i * n + j));
            }
        }
        asm!("bar.sync 0");
        asm!("setp.ge.u32 %p, %thread, 32");
        asm!("@%p ret");
        asm!("mad.lo.s32 %own, %thread, 4, %m");
        asm!("setp.lt.u32 %p, %thread, {warps}");
        for i in 0..sides {
            for j in 0..n {
                asm!("mov.f32 %s{i}_{j}, 0f00000000");
                asm!("@%p ld.shared.f32 %s{i}_{j}, [%own+{}]", 128 * (i * n + j));
                over_lanes(&mut s, &format!("%s{i}_{j}"));
            }
        }
    }
    asm!("setp.eq.u32 %p, %lane, 0");
    for j in 0..n {
        let value = if glu {
            for l in act.lines(&format!("%s0_{j}"), "%t", "%u") {
                asm!("{l}");
            }
            asm!("mul.rn.ftz.f32 %t, %t, %s1_{j}");
            "%t".to_string()
        } else {
            format!("%s0_{j}")
        };
        asm!("mad.wide.u32 %d, %height, {}, %to", 4 * j);
        asm!("@%p st.global.f32 [%d], {value}");
    }
    let params: String = (0..=rows.len())
        .map(|i| format!(",\n    .param .u64 a{i}"))
        .collect();
    let pointers: String = (0..=rows.len()).map(|i| format!(", %a{i}")).collect();
    let sums: String = (0..sides)
        .flat_map(|i| (0..n).map(move |j| format!(", %s{i}_{j}")))
        .collect();
    let text = format!(
        ".version 6.4\n.target sm_70\n.address_size 64\n\n.visible .entry region(\n    .param .f32 \
         count,\n    .param .u64 out{params}\n) {{\n    .shared .align 4 .b8 sums[{}];\n    .reg \
         .u64 %to, %out, %w0, %w1, %x, %d{pointers};\n    .reg .b32 %thread, %lane, %cta, %row, \
         %height, %col, %v, %m, %own;\n    .reg .f32 %l0, %l1, %h0, %h1, %y0, %y1, \
         %t, %u{sums};\n    .reg .pred %p;\n{s}    ret;\n}}\n",
        128 * sides * n
    );
    let mut reach = vec![
        (rows[..parts].iter().sum::<i64>() * n * 4) as usize,
        ((n - 1) * stride + 4 * k) as usize,
    ];
    reach.extend(rows.iter().map(|r| (r * k * 2) as usize));
    Kernel {
        text: act.target(text),
        grid: [rows[..parts].iter().sum::<i64>() as u32, 1, 1],
        block: [block as u32, 1, 1],
        count: 0.0,
        reach,
    }
}
