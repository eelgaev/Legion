//! The op's CPU reference against ggml's chain on the pack's BF16 copies, the weights it rebuilds,
//! the names and the shapes it takes.

use super::*;
use crate::ggml::{Backend, ComputeAllocator};

/// The pack loader's BF16 rows of E4M3 `codes` with BF16 row scales `sb` (`e4m3_rows_bf16` in
/// `src/basalt/qwen4.rs`: code times scale, rounded once).
fn loader_rows(codes: &[u8], sb: &[u8], k: usize) -> Vec<u8> {
    use crate::hf::nvfp4::{e4m3_to_f32, f32_to_bf16};
    codes
        .chunks(k)
        .zip(sb.chunks_exact(2))
        .flat_map(|(row, s)| {
            let s = f32::from_bits(u32::from(u16::from_le_bytes([s[0], s[1]])) << 16);
            row.iter()
                .flat_map(move |&c| f32_to_bf16(e4m3_to_f32(c) * s).to_le_bytes())
        })
        .collect()
}

/// E4M3 codes and BF16-exact row scales of `rows` rows of `k` values, and the BF16 rows the
/// pack loader makes of them.
fn pack_rows(rows: usize, k: usize, m: usize) -> (Vec<u8>, Vec<f32>, Vec<u8>) {
    // Codes over the whole finite range (not the NaN codes 0x7f / 0xff).
    let codes: Vec<u8> = (0..rows * k)
        .map(|i| {
            let c = (i * m % 251) as u8;
            if c & 0x7f == 0x7f { c - 1 } else { c }
        })
        .collect();
    let bf: Vec<u16> = (0..rows)
        .map(|r| crate::hf::nvfp4::f32_to_bf16(0.0123 * (1.0 + r as f32 / 7.0)))
        .collect();
    let scales: Vec<f32> = bf
        .iter()
        .map(|&b| f32::from_bits(u32::from(b) << 16))
        .collect();
    let sb: Vec<u8> = bf.iter().flat_map(|b| b.to_le_bytes()).collect();
    let bf16 = loader_rows(&codes, &sb, k);
    (codes, scales, bf16)
}

/// [`weight`] is the loader's BF16 value of every code at a few scales.
#[test]
fn weight_is_the_loader_value() {
    for s in [0.0123f32, 1.0, 3.5e-4, 17.25] {
        let s = f32::from_bits(u32::from(crate::hf::nvfp4::f32_to_bf16(s)) << 16);
        let sb = crate::hf::nvfp4::f32_to_bf16(s).to_le_bytes();
        let codes: Vec<u8> = (0..=255u8).filter(|c| c & 0x7f != 0x7f).collect();
        let bf16 = loader_rows(&codes, &sb, codes.len());
        for (j, &c) in codes.iter().enumerate() {
            let want = u16::from_le_bytes([bf16[2 * j], bf16[2 * j + 1]]);
            assert_eq!(
                weight(c, s).to_bits() >> 16,
                u32::from(want),
                "code {c:#x}, scale {s}"
            );
            assert_eq!(weight(c, s).to_bits() & 0xffff, 0);
        }
    }
}

/// The op's mix equals ggml's chain (down matmul, scale and SiLU, up matmul, gated `hc_pre`) on
/// the BF16 copies, to F32 rounding (the CPU sums in another order; the CUDA kernels keep
/// `mul_mat_vec_f`'s).
#[test]
fn cpu_reference_matches_the_chain_on_bf16_copies() {
    let (e, hc, rank) = (64i64, HC, 32i64);
    let k = e * hc;
    let (dc, ds, db) = pack_rows(rank as usize, k as usize, 31);
    let (uc, us, ub) = pack_rows(k as usize, rank as usize, 17);
    let x_f: Vec<f32> = (0..k as usize)
        .map(|i| ((i * 29 % 97) as f32 - 48.0) / 30.0)
        .collect();
    let run = |ours: bool| -> Vec<f32> {
        let mut b = Backend::cpu().unwrap();
        b.set_threads(2);
        let w = Context::new(8, 0);
        let down = w.new_tensor(types::I8, &[k, rank]);
        let down_s = w.new_tensor(types::F32, &[rank]);
        let up = w.new_tensor(types::I8, &[rank, k]);
        let up_s = w.new_tensor(types::F32, &[k]);
        let down_b = w.new_tensor(types::F32, &[k, rank]);
        let up_b = w.new_tensor(types::F32, &[rank, k]);
        w.alloc_tensors(b.buffer_type()).unwrap();
        down.set_bytes(&dc);
        down_s.set_f32(&ds);
        up.set_bytes(&uc);
        up_s.set_f32(&us);
        let widen = |v: &[u8]| -> Vec<f32> {
            v.chunks_exact(2)
                .map(|p| f32::from_bits(u32::from(u16::from_le_bytes([p[0], p[1]])) << 16))
                .collect()
        };
        down_b.set_f32(&widen(&db));
        up_b.set_f32(&widen(&ub));
        let ctx = Context::new(16, 64);
        let xn = ctx.new_tensor(types::F32, &[k, 1]);
        ctx.alloc_tensors(b.buffer_type()).unwrap();
        xn.set_f32(&x_f);
        let scale = 1.0 / hc as f32;
        let mixed = if ours {
            assert!(shape_fits((down, down_s), (up, up_s), xn, hc, true));
            mix(&ctx, (down, down_s), (up, up_s), xn, hc, scale, true, None).0
        } else {
            let lo = ctx.silu(ctx.scale(ctx.mul_mat(down_b, xn), scale));
            let gate = ctx.mul_mat(up_b, lo);
            ctx.hc_pre_gated(
                ctx.reshape_3d(xn, e, hc, 1),
                ctx.reshape_3d(gate, e, hc, 1),
                scale,
            )
        };
        let mixed = ctx.cont(mixed);
        let mut g = ctx.new_graph(64);
        g.expand(mixed);
        ctx.alloc_graph(&g, ComputeAllocator::new(b.buffer_type()))
            .unwrap();
        b.compute(&g).unwrap();
        mixed.to_f32()
    };
    let (am, bm) = (run(true), run(false));
    assert_eq!(am.len(), e as usize);
    assert!(
        am.iter().chain(&bm).all(|v| v.is_finite()),
        "mixed: non-finite values"
    );
    let s = bm.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    let rel = am
        .iter()
        .zip(&bm)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
        / s;
    assert!(rel < 1e-4, "mixed: {rel}");
}

/// The names of the codes and scales, and the matrices whose codes the loader maps.
#[test]
fn names_and_matrices() {
    assert_eq!(
        names("blk.3.hc_attn_down.weight"),
        (
            "blk.3.hc_attn_down.hcf8.weight".to_string(),
            "blk.3.hc_attn_down.hcf8.scale".to_string()
        )
    );
    for n in [
        "blk.0.hc_attn_down.weight",
        "blk.39.hc_attn_up.weight",
        "blk.12.hc_ffn_down.weight",
        "blk.7.hc_ffn_up.weight",
        "output_hc_down.weight",
        "output_hc_up.weight",
        "blk.40.nextn.hc_head_down.weight",
        "blk.40.nextn.hc_head_up.weight",
    ] {
        assert!(takes_name(n), "{n}");
    }
    for n in [
        "output_hc_inject.weight",
        "blk.40.nextn.hc_head_norm.weight",
        "blk.3.hc_attn_inject.weight",
        "blk.x.hc_ffn_up.weight",
        "blk..hc_ffn_up.weight",
        "mtp.blk.0.hc_attn_down.weight",
    ] {
        assert!(!takes_name(n), "{n}");
    }
}

/// The shapes taken: Qwen4-35B-A3B's mixers (8192 x 256, 4 streams) and Flash-Next's (10240 x
/// 320) at one token; not 2 tokens, BF16 matrices, other stream counts, ranks past
/// [`MAX_RANK`], rows past [`MAX_K`], scales of other rows.
#[test]
fn shapes() {
    let ctx = Context::new(48, 0);
    let fits = |d, u, x, hc| shape_fits(d, u, x, hc, true);
    for (k, rank) in [(8192i64, 256i64), (10240, 320)] {
        let down = ctx.new_tensor(types::I8, &[k, rank]);
        let down_s = ctx.new_tensor(types::F32, &[rank]);
        let up = ctx.new_tensor(types::I8, &[rank, k]);
        let up_s = ctx.new_tensor(types::F32, &[k]);
        let xn = ctx.new_tensor(types::F32, &[k, 1]);
        assert!(fits((down, down_s), (up, up_s), xn, 4), "{k} x {rank}");
        // The inject weights: F32 [k, 4] only.
        let inj = ctx.new_tensor(types::F32, &[k, 4]);
        assert!(inject_fits(inj, k, 4, true), "inject {k}");
        let inj16 = ctx.new_tensor(types::BF16, &[k, 4]);
        assert!(!inject_fits(inj16, k, 4, true), "BF16 inject");
        let inj3 = ctx.new_tensor(types::F32, &[k, 3]);
        assert!(!inject_fits(inj3, k, 4, true), "3 inject rows");
        assert!(!fits((down, down_s), (up, up_s), xn, 2), "2 streams");
        let xn2 = ctx.new_tensor(types::F32, &[k, 2]);
        assert!(!fits((down, down_s), (up, up_s), xn2, 4), "2 tokens");
        let bf16 = ctx.new_tensor(types::BF16, &[k, rank]);
        assert!(!fits((bf16, down_s), (up, up_s), xn, 4), "BF16 down");
        let short = ctx.new_tensor(types::F32, &[rank - 1]);
        assert!(!fits((down, short), (up, up_s), xn, 4), "scales");
        // Never without CUDA.
        if !cfg!(feature = "cuda") {
            assert!(!super::fits((down, down_s), (up, up_s), xn, 4, None));
        }
    }
    let k = 8192i64;
    let wide = ctx.new_tensor(types::I8, &[k, MAX_RANK + 2]);
    let wide_s = ctx.new_tensor(types::F32, &[MAX_RANK + 2]);
    let wide_up = ctx.new_tensor(types::I8, &[MAX_RANK + 2, k]);
    let up_s = ctx.new_tensor(types::F32, &[k]);
    let xn = ctx.new_tensor(types::F32, &[k, 1]);
    assert!(
        !fits((wide, wide_s), (wide_up, up_s), xn, 4),
        "rank too wide"
    );
    let long = MAX_K + 64;
    let d = ctx.new_tensor(types::I8, &[long, 256]);
    let ds = ctx.new_tensor(types::F32, &[256]);
    let u = ctx.new_tensor(types::I8, &[256, long]);
    let us = ctx.new_tensor(types::F32, &[long]);
    let xl = ctx.new_tensor(types::F32, &[long, 1]);
    assert!(!fits((d, ds), (u, us), xl, 4), "rows too long");
}

/// Deterministic values in [-1, 1) (an LCG).
#[cfg(feature = "cuda")]
fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// One mixer of `e` values a stream and rank `rank` on `backend`: the op (`ours`) or the
/// one-token BF16 path it replaces (ggml's matmul of the BF16 down copy, the gate activation,
/// ggml's matmul of the BF16 up copy, then Legion's gated `hc_pre` (`gated`) or the final
/// mixer's plain ggml ops: sigmoid, mul, the streams' adds, scale): the mix's bytes, then with
/// `inject` those of the F32 inject matvec (the op's, or ggml's matmul).
#[cfg(feature = "cuda")]
fn gpu_case(
    backend: &mut Backend,
    ours: bool,
    e: i64,
    rank: i64,
    gated: bool,
    inject: bool,
) -> Vec<u8> {
    let k = e * HC;
    let ctx = Context::new(48, 48);
    let xn = ctx.new_tensor(types::F32, &[k, 1]).as_input();
    let dc = ctx.new_tensor(types::I8, &[k, rank]).as_input();
    let ds = ctx.new_tensor(types::F32, &[rank]).as_input();
    let uc = ctx.new_tensor(types::I8, &[rank, k]).as_input();
    let us = ctx.new_tensor(types::F32, &[k]).as_input();
    let db = ctx.new_tensor(types::BF16, &[k, rank]).as_input();
    let ub = ctx.new_tensor(types::BF16, &[rank, k]).as_input();
    let iw = ctx.new_tensor(types::F32, &[k, HC]).as_input();
    let scale = 1.0 / HC as f32;
    let (mixed, inj) = if ours {
        mix(
            &ctx,
            (dc, ds),
            (uc, us),
            xn,
            HC,
            scale,
            gated,
            inject.then_some(iw),
        )
    } else {
        let lo = super::super::hc_chain::lo_act(&ctx, ctx.mul_mat(db, xn), scale, true);
        let gate = ctx.mul_mat(ub, lo);
        let mixed = if gated {
            super::super::hc_mix16::hc_pre(
                &ctx,
                ctx.reshape_3d(xn, e, HC, 1),
                ctx.reshape_3d(gate, e, HC, 1),
                scale,
            )
        } else {
            // As `Model::hc_mix_gated` builds the final mixer's mix.
            let g = ctx.reshape_3d(ctx.mul(xn, ctx.sigmoid(gate)), e, HC, 1);
            let row = g.nb()[1];
            let stream = |c: usize| ctx.view_2d(g, [e, 1], row * HC as usize, c * row);
            let mut m = ctx.cont(stream(0));
            for c in 1..HC as usize {
                m = ctx.add(m, stream(c));
            }
            ctx.scale(m, scale)
        };
        (mixed, inject.then(|| ctx.mul_mat(iw, xn)))
    };
    assert_eq!(inj.is_some(), inject);
    let out = ctx.cont(mixed).as_output();
    let out_inj = inj.map(|t| ctx.cont(t).as_output());
    let mut graph = ctx.new_graph(48);
    graph.expand(out);
    if let Some(t) = out_inj {
        graph.expand(t);
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    xn.set_f32(&noise(k as usize, 7));
    if inject {
        iw.set_f32(&noise((k * HC) as usize, 17));
    }
    // The pack's rows: codes over the finite range, BF16 row scales near the pack's.
    let rows = |n: usize, k: usize, seed: u64| -> (Vec<u8>, Vec<f32>, Vec<u8>) {
        let codes: Vec<u8> = noise(n * k, seed)
            .iter()
            .map(|v| {
                let c = ((v + 1.0) * 128.0) as u8;
                if c & 0x7f == 0x7f { c - 1 } else { c }
            })
            .collect();
        let sb: Vec<u8> = noise(n, seed + 1)
            .iter()
            .flat_map(|v| crate::hf::nvfp4::f32_to_bf16(0.004 * (1.5 + v)).to_le_bytes())
            .collect();
        let s: Vec<f32> = sb
            .chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
            .collect();
        let bf16 = loader_rows(&codes, &sb, k);
        (codes, s, bf16)
    };
    let (d_codes, d_s, d_bf16) = rows(rank as usize, k as usize, 11);
    let (u_codes, u_s, u_bf16) = rows(k as usize, rank as usize, 13);
    // (Only the case's own operands are in its graph.)
    if ours {
        dc.set_bytes(&d_codes);
        ds.set_f32(&d_s);
        uc.set_bytes(&u_codes);
        us.set_f32(&u_s);
    } else {
        db.set_bytes(&d_bf16);
        ub.set_bytes(&u_bf16);
    }
    backend.compute(&graph).unwrap();
    let mut bytes = out.bytes();
    if let Some(t) = out_inj {
        bytes.extend(t.bytes());
    }
    bytes
}

/// On a GPU the op gives the one-token BF16 path's bits at Qwen4-35B-A3B's mixer shape (8,192 x
/// 256) and qwen4exp's (10,240 x 320): the layers' gated mix and the final mixers' plain one,
/// with and without the inject matvec.
/// The GPU tests that force the down kernel's rows a CTA (process-wide), one at a time; the
/// launch's own pick comes back when the guard drops, also on a panic.
#[cfg(feature = "cuda")]
struct RowsGuard(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

#[cfg(feature = "cuda")]
impl Drop for RowsGuard {
    fn drop(&mut self) {
        force_down_rows(0);
    }
}

#[cfg(feature = "cuda")]
fn rows_guard() -> RowsGuard {
    static ROWS: std::sync::Mutex<()> = std::sync::Mutex::new(());
    RowsGuard(ROWS.lock().unwrap_or_else(|e| e.into_inner()))
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_mix_is_the_bf16_path_bit_for_bit() {
    let _rows = rows_guard();
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    for (e, rank) in [(2048, 256), (2560, 320)] {
        for (gated, inject) in [(true, false), (true, true), (false, false), (false, true)] {
            let bf16 = gpu_case(&mut gpu, false, e, rank, gated, inject);
            for rows in [0, 1, 2, 4] {
                force_down_rows(rows);
                let ours = gpu_case(&mut gpu, true, e, rank, gated, inject);
                let n_inj = if inject { HC as usize } else { 0 };
                assert_eq!(ours.len(), (e as usize + n_inj) * 4);
                let diff = ours
                    .chunks(4)
                    .zip(bf16.chunks(4))
                    .filter(|(a, b)| a != b)
                    .count();
                assert_eq!(
                    diff, 0,
                    "{e} x {rank}, gated {gated}, inject {inject}, {rows} rows: {diff} values \
                     moved"
                );
            }
            force_down_rows(0);
        }
    }
}

/// Timings (prints, asserts nothing): one-token mixers of Qwen4-35B-A3B's shape (8,192 x 256),
/// 40 of them with their own weights (more bytes than the L2 holds, as in a decode step), on the
/// BF16 path (ggml's matvecs, the activation, Legion's gated hc_pre) and on the op with 1, 2 and
/// 4 down rows a CTA.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU; timing"]
fn cuda_speed_one_token_mixer() {
    let _rows = rows_guard();
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    const CALLS: usize = 40;
    let (e, rank) = (2048i64, 256i64);
    let k = e * HC;
    let scale = 1.0 / HC as f32;
    let mut line = String::new();
    // -1: the BF16 path; else the op's down rows a CTA.
    for rows in [-1, 1, 2, 4] {
        force_down_rows(rows.max(0));
        let ctx = Context::new(8 * CALLS + 8, 8 * CALLS + 8);
        let xn = ctx.new_tensor(types::F32, &[k, 1]).as_input();
        let mut graph = ctx.new_graph(8 * CALLS + 8);
        let mut scales = Vec::new();
        for _ in 0..CALLS {
            let m = if rows < 0 {
                let db = ctx.new_tensor(types::BF16, &[k, rank]).as_input();
                let ub = ctx.new_tensor(types::BF16, &[rank, k]).as_input();
                let lo = super::super::hc_chain::lo_act(&ctx, ctx.mul_mat(db, xn), scale, true);
                let gate = ctx.mul_mat(ub, lo);
                super::super::hc_mix16::hc_pre(
                    &ctx,
                    ctx.reshape_3d(xn, e, HC, 1),
                    ctx.reshape_3d(gate, e, HC, 1),
                    scale,
                )
            } else {
                let dc = ctx.new_tensor(types::I8, &[k, rank]).as_input();
                let ds = ctx.new_tensor(types::F32, &[rank]).as_input();
                let uc = ctx.new_tensor(types::I8, &[rank, k]).as_input();
                let us = ctx.new_tensor(types::F32, &[k]).as_input();
                scales.push((ds, us));
                mix(&ctx, (dc, ds), (uc, us), xn, HC, scale, true, None).0
            };
            graph.expand(m.as_output());
        }
        ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
            .unwrap();
        xn.set_f32(&noise(k as usize, 3));
        for (ds, us) in &scales {
            ds.set_f32(&vec![0.01; rank as usize]);
            us.set_f32(&vec![0.01; k as usize]);
        }
        gpu.compute(&graph).unwrap();
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            gpu.compute(&graph).unwrap();
            best = best.min(t.elapsed().as_secs_f64() * 1e6 / CALLS as f64);
        }
        line += &format!(" {rows}={best:.1}");
    }
    force_down_rows(0);
    eprintln!("hc_pack8 8192 x 256, one token (us per mixer; -1 = BF16 path):{line}");
}

/// One matmul of `n` tokens by a matrix of `m` rows of `k` values on `backend`: the FP8 rows
/// through [`crate::model::dense_mv::mul_mat_w8`] (`ours`) or ggml's matmul of their BF16 copy,
/// with the gate activation (`act`, after it on the BF16 path): the result's bytes.
#[cfg(feature = "cuda")]
fn gpu_w8_case(backend: &mut Backend, ours: bool, k: i64, m: i64, n: i64, act: bool) -> Vec<u8> {
    use crate::model::dense_mv;
    let ctx = Context::new(16, 16);
    let x = ctx.new_tensor(types::F32, &[k, n]).as_input();
    let codes = ctx.new_tensor(types::I8, &[k, m]).as_input();
    let scale = ctx.new_tensor(types::F32, &[m]).as_input();
    let bf16 = ctx.new_tensor(types::BF16, &[k, m]).as_input();
    let y = if ours {
        dense_mv::mul_mat_w8(&ctx, codes, scale, x, act.then_some(0.25))
    } else {
        let y = ctx.mul_mat(bf16, x);
        if act {
            super::super::hc_chain::lo_act(&ctx, y, 0.25, true)
        } else {
            y
        }
    };
    let out = ctx.cont(y).as_output();
    let mut graph = ctx.new_graph(16);
    graph.expand(out);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    x.set_f32(&noise((k * n) as usize, 21));
    let c: Vec<u8> = noise((k * m) as usize, 23)
        .iter()
        .map(|v| {
            let c = ((v + 1.0) * 128.0) as u8;
            if c & 0x7f == 0x7f { c - 1 } else { c }
        })
        .collect();
    let sb: Vec<u8> = noise(m as usize, 29)
        .iter()
        .flat_map(|v| crate::hf::nvfp4::f32_to_bf16(0.004 * (1.5 + v)).to_le_bytes())
        .collect();
    let s: Vec<f32> = sb
        .chunks_exact(2)
        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
        .collect();
    if ours {
        codes.set_bytes(&c);
        scale.set_f32(&s);
    } else {
        bf16.set_bytes(&loader_rows(&c, &sb, k as usize));
    }
    backend.compute(&graph).unwrap();
    out.bytes()
}

/// On a GPU where the dense op runs, the FP8 rows' matmul of 2-16 tokens gives ggml's bits on
/// the BF16 copies (its `mul_mat_f`), with and without the activation, at Qwen4-35B-A3B's mixer
/// shapes (down 8,192 x 256, up 256 x 8,192) and qwen4exp's (10,240 x 320).
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_w8_matmul_is_ggml_on_the_bf16_copy_bit_for_bit() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    if !crate::model::dense_mv::device_supported() {
        return;
    }
    for (k, m, act) in [
        (8192, 256, true),
        (256, 8192, false),
        (10240, 320, true),
        (320, 10240, false),
    ] {
        for n in [2, 3, 4, 5, 8, 9, 16] {
            let ours = gpu_w8_case(&mut gpu, true, k, m, n, act);
            let bf16 = gpu_w8_case(&mut gpu, false, k, m, n, act);
            assert_eq!(ours.len(), (m * n) as usize * 4);
            let diff = ours
                .chunks(4)
                .zip(bf16.chunks(4))
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(diff, 0, "{k} x {m}, {n} tokens: {diff} values moved");
        }
    }
}

/// The FP8 rows' matmul of 2-16 tokens ([`crate::model::dense_mv::mul_mat_w8`]) on the CPU (the
/// reference) is the matmul of the loader's BF16 values, with the activation where asked.
#[test]
fn cpu_w8_matmul_is_the_bf16_values_matmul() {
    use crate::model::dense_mv;
    let (k, m, n) = (128i64, 32i64, 3i64);
    let (codes, scales, bf16) = pack_rows(m as usize, k as usize, 37);
    let x_f: Vec<f32> = (0..(k * n) as usize)
        .map(|i| ((i * 13 % 89) as f32 - 44.0) / 40.0)
        .collect();
    let widened: Vec<f32> = bf16
        .chunks_exact(2)
        .map(|p| f32::from_bits(u32::from(u16::from_le_bytes([p[0], p[1]])) << 16))
        .collect();
    for act in [None, Some(0.25f32)] {
        let mut b = Backend::cpu().unwrap();
        b.set_threads(2);
        let ctx = Context::new(16, 64);
        let c = ctx.new_tensor(types::I8, &[k, m]);
        let s = ctx.new_tensor(types::F32, &[m]);
        let x = ctx.new_tensor(types::F32, &[k, n]);
        ctx.alloc_tensors(b.buffer_type()).unwrap();
        c.set_bytes(&codes);
        s.set_f32(&scales);
        x.set_f32(&x_f);
        let y = dense_mv::mul_mat_w8(&ctx, c, s, x, act);
        let mut g = ctx.new_graph(16);
        g.expand(y);
        ctx.alloc_graph(&g, ComputeAllocator::new(b.buffer_type()))
            .unwrap();
        b.compute(&g).unwrap();
        let got = y.to_f32();
        for r in 0..m as usize {
            for t in 0..n as usize {
                let mut v: f32 = (0..k as usize)
                    .map(|j| widened[r * k as usize + j] * x_f[t * k as usize + j])
                    .sum();
                if let Some(sc) = act {
                    v = super::super::hc_fp8::lo_act(v, sc);
                }
                let g = got[t * m as usize + r];
                assert!(
                    (g - v).abs() <= 1e-4 * v.abs().max(1.0),
                    "{r}, {t}: {g} vs {v}"
                );
            }
        }
    }
}

/// Timings (prints, asserts nothing): a mixer's down (with the activation) and up matmuls at
/// steps of 2-8 tokens, Qwen4-35B-A3B's shapes, 40 mixers with their own weights: the BF16 path
/// (Legion's `dense_mv` down with the activation, ggml's up) and the FP8 rows
/// ([`crate::model::dense_mv::mul_mat_w8`]).
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU; timing"]
fn cuda_speed_verify_mixer_matmuls() {
    use crate::ggml::{DeviceKind, device_by_kind};
    use crate::model::dense_mv;
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    if !dense_mv::device_supported() {
        return;
    }
    const CALLS: usize = 40;
    let (k, rank) = (8192i64, 256i64);
    for n in [2i64, 4, 5, 8] {
        let mut line = String::new();
        for w8 in [false, true] {
            let ctx = Context::new(8 * CALLS + 8, 8 * CALLS + 8);
            let xn = ctx.new_tensor(types::F32, &[k, n]).as_input();
            let mut graph = ctx.new_graph(8 * CALLS + 8);
            let mut scales = Vec::new();
            for _ in 0..CALLS {
                let g = if w8 {
                    let dc = ctx.new_tensor(types::I8, &[k, rank]).as_input();
                    let ds = ctx.new_tensor(types::F32, &[rank]).as_input();
                    let uc = ctx.new_tensor(types::I8, &[rank, k]).as_input();
                    let us = ctx.new_tensor(types::F32, &[k]).as_input();
                    scales.push((ds, us));
                    let lo = dense_mv::mul_mat_w8(&ctx, dc, ds, xn, Some(0.25));
                    dense_mv::mul_mat_w8(&ctx, uc, us, lo, None)
                } else {
                    let db = ctx.new_tensor(types::BF16, &[k, rank]).as_input();
                    let ub = ctx.new_tensor(types::BF16, &[rank, k]).as_input();
                    let lo = dense_mv::mul_mat_act(&ctx, db, xn, 0.25);
                    ctx.mul_mat(ub, lo)
                };
                graph.expand(g.as_output());
            }
            ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
                .unwrap();
            xn.set_f32(&noise((k * n) as usize, 5));
            for (ds, us) in &scales {
                ds.set_f32(&vec![0.01; rank as usize]);
                us.set_f32(&vec![0.01; k as usize]);
            }
            gpu.compute(&graph).unwrap();
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t = std::time::Instant::now();
                gpu.compute(&graph).unwrap();
                best = best.min(t.elapsed().as_secs_f64() * 1e6 / CALLS as f64);
            }
            line += &format!(" {}={best:.1}", if w8 { "fp8" } else { "bf16" });
        }
        eprintln!("hc mixer down+up 8192 x 256, {n} tokens (us per mixer):{line}");
    }
}
