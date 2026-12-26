//! Matvecs of 1-4 FP8 (E4M3) weights over one F32 input as one PTX kernel with the bits of
//! Legion's own GEMV ([`crate::model::fp8`], `fp8_gemv` in src/cuda/fp8_mm.cu): a warp a row,
//! 16 weights a lane and turn, the products of 4 weights summed before they join the lane's sum.
//! With `glu` the two weights are a gate and up pair and `up * silu(gate)` is written.
//! Compute capability 7.x, where that GEMV takes every batch up to 8 columns and the hardware
//! cannot read FP8: nvcc's software conversion branches on every weight, the one here is two
//! integer ops and a multiplication. It reads the two NaN codes, 0x7f and 0xff, as +-480, so a
//! weight that has one is refused ([`has_nan`]) and keeps the plain kernel.

use super::launch::{Glu, Kernel, Scale};
use crate::ggml::ffi;
use std::collections::HashMap;
use std::fmt::Write;
use std::sync::{LazyLock, Mutex};

/// Whether the plain GEMV runs `n` columns of rows of `k` weights on `cc`, and this kernel can.
pub(super) fn covers(k: i64, rows: i64, n: i64, cc: i32) -> bool {
    (70..80).contains(&cc) && (1..=8).contains(&n) && k > 0 && k % 32 == 0 && rows % 4 == 0
}

/// Whether an FP8 weight holds a NaN code. Read back from the GPU once a weight, in pieces.
///
/// # Safety
/// `w` is a live tensor with memory.
pub(super) unsafe fn has_nan(w: *mut ffi::ggml_tensor) -> bool {
    type Seen = HashMap<[usize; 3], bool>;
    static SEEN: LazyLock<Mutex<Seen>> = LazyLock::new(Mutex::default);
    // SAFETY: the caller's.
    let (key, bytes) = unsafe {
        let t = &*w;
        (
            [w as usize, t.data as usize, t.buffer as usize],
            ffi::ggml_nbytes(w),
        )
    };
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&known) = seen.get(&key).filter(|_| !cfg!(test)) {
        return known;
    }
    let mut piece = vec![0u8; bytes.min(16 << 20)];
    let nan = (0..bytes).step_by(piece.len().max(1)).any(|at| {
        let n = piece.len().min(bytes - at);
        // SAFETY: `at + n` bytes are inside the tensor, `n` inside the buffer.
        unsafe { ffi::ggml_backend_tensor_get(w, piece.as_mut_ptr().cast(), at, n) };
        any_nan(&piece[..n])
    });
    seen.insert(key, nan);
    nan
}

pub(super) fn any_nan(codes: &[u8]) -> bool {
    // (Whole pieces without an early way out, which the compiler makes SIMD.)
    codes
        .chunks(4096)
        .any(|c| c.iter().fold(false, |nan, &x| nan | (x & 0x7f == 0x7f)))
}

/// The kernel of the weights' matvecs (`rows` of each, `k` values a row) with `n` columns side
/// by side. Sources: the input, the weights (with `glu`: gate, up), then their scales. Output:
/// each weight's `[rows, n]` one after the other (with `glu`: one).
pub(super) fn kernel(k: i64, rows: &[i64], n: i64, glu: impl Into<Glu>, scale: Scale) -> Kernel {
    let act = glu.into();
    let glu = act != Glu::No;
    let parts = if glu { 1 } else { rows.len() };
    let sides = if glu { 2 } else { 1 };
    let warps = 4;
    // Rows a warp: two share the input they load, where the pair does not already.
    let mine: i64 = match !glu && n > 1 && rows.iter().all(|r| r % 8 == 0) {
        true => 2,
        false => 1,
    };
    let per_cta = warps * mine;
    let scaled = scale != Scale::None;
    let sources = 1 + rows.len() * if scaled { 2 } else { 1 };
    let mut s = String::new();
    macro_rules! asm {
        ($($t:tt)*) => {{ let _ = writeln!(s, "    {};", format_args!($($t)*)); }};
    }
    for i in 0..sources {
        asm!("ld.param.u64 %a{i}, [a{i}]");
        asm!("cvta.to.global.u64 %a{i}, %a{i}");
    }
    asm!("ld.param.u64 %out, [out]");
    asm!("cvta.to.global.u64 %out, %out");
    asm!("mov.u32 %thread, %tid.x");
    asm!("and.b32 %lane, %thread, 31");
    asm!("shr.u32 %warp, %thread, 5");
    asm!("mov.u32 %cta, %ctaid.x");
    asm!("mov.u32 %row, %cta");
    asm!("mov.u32 %height, {}", rows[0]);
    asm!("mov.u64 %to, %out");
    asm!("mov.u64 %w0, %a1");
    if glu {
        asm!("mov.u64 %w1, %a2");
    }
    if scaled {
        for i in 0..sides {
            asm!("mov.u64 %by{i}, %a{}", 1 + rows.len() + i);
        }
    }
    let (mut first, mut at) = (0, 0);
    for i in 1..parts {
        first += rows[i - 1] / per_cta;
        at += rows[i - 1] * n * 4;
        asm!("setp.ge.u32 %p, %cta, {first}");
        asm!("@%p sub.u32 %row, %cta, {first}");
        asm!("@%p mov.u32 %height, {}", rows[i]);
        asm!("@%p mov.u64 %w0, %a{}", i + 1);
        if scaled {
            asm!("@%p mov.u64 %by0, %a{}", i + 1 + rows.len());
        }
        asm!("@%p add.u64 %to, %out, {at}");
    }
    asm!("mad.lo.u32 %row, %row, {warps}, %warp");
    asm!("mul.lo.u32 %row, %row, {mine}");
    asm!("mad.wide.u32 %to, %row, 4, %to");
    asm!("shl.b32 %col, %lane, 4");
    // The rows a warp sums: the pair's sides, or its own rows of one weight.
    let sums = sides as i64 * mine;
    for r in 0..sums {
        let (side, own) = if glu { (r, 0) } else { (0, r) };
        asm!("mad.wide.u32 %r{r}, %row, {k}, %w{side}");
        asm!("add.u64 %r{r}, %r{r}, {}", own * k);
        asm!("mad.wide.u32 %r{r}, %lane, 16, %r{r}");
        for j in 0..n {
            asm!("mov.f32 %s{r}_{j}, 0f00000000");
        }
    }
    asm!("mad.wide.u32 %x, %lane, 64, %a0");
    asm!("setp.ge.u32 %p, %col, {k}");
    asm!("@%p bra done");
    s.push_str("loop:\n");
    for r in 0..sums {
        asm!("ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%r{r}]");
        for i in 0..16 {
            // Sign to bit 31, exponent and mantissa under it: 2^-120 of the value, subnormal
            // where the weight is (so this multiplication must not flush).
            let (word, up) = (i / 4, 24 - 8 * (i % 4));
            asm!("shl.b32 %m, %v{word}, {up}");
            asm!("shr.s32 %m, %m, 4");
            asm!("and.b32 %m, %m, 0x87F00000U");
            asm!("mov.b32 %f{r}_{i}, %m");
            asm!("mul.rn.f32 %f{r}_{i}, %f{r}_{i}, 0f7B800000");
        }
    }
    for j in 0..n {
        for i in 0..4 {
            asm!(
                "ld.global.nc.v4.f32 {{%y0, %y1, %y2, %y3}}, [%x+{}]",
                4 * k * j + 16 * i
            );
            for r in 0..sums {
                let w = |at: i64| format!("%f{r}_{}", 4 * i + at);
                asm!("mul.rn.ftz.f32 %t, {}, %y1", w(1));
                asm!("fma.rn.ftz.f32 %t, {}, %y0, %t", w(0));
                asm!("fma.rn.ftz.f32 %t, {}, %y2, %t", w(2));
                asm!("fma.rn.ftz.f32 %t, {}, %y3, %t", w(3));
                asm!("add.rn.ftz.f32 %s{r}_{j}, %s{r}_{j}, %t");
            }
        }
    }
    for r in 0..sums {
        asm!("add.u64 %r{r}, %r{r}, 512");
    }
    asm!("add.u64 %x, %x, 2048");
    asm!("add.u32 %col, %col, 512");
    asm!("setp.lt.u32 %p, %col, {k}");
    asm!("@%p bra loop");
    s.push_str("done:\n");
    asm!("setp.eq.u32 %p, %lane, 0");
    for r in 0..sums {
        for j in 0..n {
            for o in [16, 8, 4, 2, 1] {
                asm!("shfl.sync.bfly.b32 %t, %s{r}_{j}, {o}, 31, -1");
                asm!("add.rn.ftz.f32 %s{r}_{j}, %s{r}_{j}, %t");
            }
        }
    }
    asm!("@!%p ret");
    for r in 0..if scaled { sums } else { 0 } {
        let (side, own) = if glu { (r, 0) } else { (0, r) };
        if scale == Scale::Rows {
            asm!("mad.wide.u32 %d, %row, 4, %by{side}");
            asm!("ld.global.nc.f32 %t, [%d+{}]", 4 * own);
        } else {
            asm!("ld.global.nc.f32 %t, [%by{side}]");
        }
        for j in 0..n {
            asm!("mul.rn.ftz.f32 %s{r}_{j}, %s{r}_{j}, %t");
        }
    }
    for j in 0..n {
        asm!("mad.wide.u32 %d, %height, {}, %to", 4 * j);
        if glu {
            for l in act.lines(&format!("%s0_{j}"), "%t", "%u") {
                asm!("{l}");
            }
            asm!("mul.rn.ftz.f32 %t, %t, %s1_{j}");
            asm!("st.global.f32 [%d], %t");
        } else {
            for r in 0..sums {
                asm!("st.global.f32 [%d+{}], %s{r}_{j}", 4 * r);
            }
        }
    }
    let list = |from: &mut dyn Iterator<Item = String>| from.collect::<Vec<_>>().join(", ");
    let params: String = (0..sources)
        .map(|i| format!(",\n    .param .u64 a{i}"))
        .collect();
    let pointers = list(&mut (0..sources).map(|i| format!("%a{i}")));
    let walks = list(&mut (0..sums).map(|r| format!("%r{r}")));
    let floats = list(&mut (0..sums).flat_map(|r| {
        (0..n)
            .map(move |j| format!("%s{r}_{j}"))
            .chain((0..16).map(move |i| format!("%f{r}_{i}")))
    }));
    let text = format!(
        ".version 6.4\n.target sm_70\n.address_size 64\n\n.visible .entry region(\n    .param .f32 \
         count,\n    .param .u64 out{params}\n) {{\n    .reg .u64 %to, %out, %w0, %w1, %by0, %by1, \
         %x, %d, {pointers}, {walks};\n    .reg .b32 %thread, %lane, %warp, %cta, %row, %height, \
         %col, %m, %v0, %v1, %v2, %v3;\n    .reg .f32 %y0, %y1, %y2, %y3, %t, %u, {floats};\n    \
         .reg .pred %p;\n{s}    ret;\n}}\n"
    );
    let written = rows[..parts].iter().sum::<i64>();
    let mut reach = vec![(written * n * 4) as usize, (n * k * 4) as usize];
    reach.extend(rows.iter().map(|r| (r * k) as usize));
    match scale {
        Scale::None => {}
        Scale::One => reach.extend(rows.iter().map(|_| 4)),
        Scale::Rows => reach.extend(rows.iter().map(|r| (r * 4) as usize)),
    }
    Kernel {
        text: act.target(text),
        grid: [(written / per_cta) as u32, 1, 1],
        block: [128, 1, 1],
        count: 0.0,
        reach,
    }
}
