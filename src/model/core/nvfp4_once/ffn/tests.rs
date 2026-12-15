//! The fused FFN op's shape checks, kernel table and CPU reference (the GPU bits against
//! ggml's chain: `legion nvfp4-once-bench --variants "ffn def"` on the GPU box).

use super::super::bench::{nvfp4_bytes, routing};
use super::*;
use crate::ggml::{Backend, ComputeAllocator};

fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

#[test]
fn ffn_fits_takes_qwen4_35b_a3b_steps_of_2_to_8_tokens() {
    let ctx = Context::new(64, 0);
    let gate = ctx.new_tensor(types::NVFP4, &[2048, 512, 256]);
    let up = ctx.new_tensor(types::NVFP4, &[2048, 512, 256]);
    let down = ctx.new_tensor(types::NVFP4, &[512, 2048, 256]);
    let s = ctx.new_tensor(types::F32, &[256]);
    let x = |k, n_x, n| ctx.new_tensor(types::F32, &[k, n_x, n]);
    let ids = |n| ctx.new_tensor(types::I32, &[8, n]);
    let (g, u, d) = ((gate, Some(s)), (up, Some(s)), (down, Some(s)));
    for n in 2..=8 {
        assert!(ffn_fits(g, u, d, x(2048, 1, n), ids(n)), "{n} tokens");
        assert!(ffn_fits(
            (gate, None),
            (up, None),
            (down, None),
            x(2048, 1, n),
            ids(n)
        ));
    }
    // One token, ggml's MMQ steps, x per slot, a down stack of another width.
    assert!(!ffn_fits(g, u, d, x(2048, 1, 1), ids(1)));
    assert!(!ffn_fits(g, u, d, x(2048, 1, 9), ids(9)));
    assert!(!ffn_fits(g, u, d, x(2048, 8, 4), ids(4)));
    let wide = ctx.new_tensor(types::NVFP4, &[640, 2048, 256]);
    assert!(!ffn_fits(g, u, (wide, None), x(2048, 1, 4), ids(4)));
    // Experts wider than the kernel's buffers.
    let (g2, u2) = (
        ctx.new_tensor(types::NVFP4, &[2048, 2048, 16]),
        ctx.new_tensor(types::NVFP4, &[2048, 2048, 16]),
    );
    let d2 = ctx.new_tensor(types::NVFP4, &[2048, 2048, 16]);
    assert!(!ffn_fits(
        (g2, None),
        (u2, None),
        (d2, None),
        x(2048, 1, 4),
        ids(4)
    ));
    // Off by default and on no GPU: never used.
    assert!(!default_on());
    set_nvfp4_ffn(true);
    assert!(!ffn_usable(g, u, d, x(2048, 1, 4), ids(4)));
    reset_nvfp4_ffn();
}

#[test]
fn ffn_kernels_cover_the_table() {
    let mut seen: Vec<usize> = ffns().iter().map(|f| f.kernel()).collect();
    seen.sort_unstable();
    assert_eq!(seen, (0..FFN_KERNELS).collect::<Vec<_>>());
    // Half warps only where a row has at most 8 blocks.
    let h = Ffn {
        gate_rows: 2,
        down_rows: 16,
    };
    assert_eq!(h.launched(512), h);
    assert_eq!(h.launched(640).down_rows, 0);
    assert_eq!(h.item_down_rows(), 32);
    assert_eq!(h.launched(640).item_down_rows(), 8);
    force_ffn(Some(Ffn {
        gate_rows: 4,
        down_rows: 16,
    }));
    assert_eq!(ffn_kernel(512).kernel(), 4);
    force_ffn(None);
    assert_eq!(ffn_kernel(512), default_ffn());
}

/// The op on the CPU is the dequantized FFN with the scales: `sd * down(silu(sg * gate(x)) *
/// su * up(x))`, per pair.
#[test]
fn cpu_op_is_the_dequantized_ffn() {
    let (k, f, rows, n_expert, n_used, n) = (128usize, 64usize, 8usize, 5usize, 2usize, 3usize);
    let (rk, rf) = (
        crate::ggml::row_size(types::NVFP4, k),
        crate::ggml::row_size(types::NVFP4, f),
    );
    let wq = [
        nvfp4_bytes(rk * f * n_expert, 7),
        nvfp4_bytes(rk * f * n_expert, 9),
        nvfp4_bytes(rf * rows * n_expert, 11),
    ];
    let xs = noise(k * n, 13);
    let ids = routing(n_used, n, n_expert, 3, 17);
    let sv = [
        noise(n_expert, 19),
        noise(n_expert, 23),
        noise(n_expert, 29),
    ];
    let mut be = Backend::cpu().unwrap();
    let wctx = Context::new(8, 0);
    let (wg, wu, wd) = (
        wctx.new_tensor(types::NVFP4, &[k as i64, f as i64, n_expert as i64]),
        wctx.new_tensor(types::NVFP4, &[k as i64, f as i64, n_expert as i64]),
        wctx.new_tensor(types::NVFP4, &[f as i64, rows as i64, n_expert as i64]),
    );
    let ss = [0, 1, 2].map(|_| wctx.new_tensor(types::F32, &[n_expert as i64]));
    wctx.alloc_tensors(be.buffer_type()).unwrap();
    wg.set_bytes(&wq[0]);
    wu.set_bytes(&wq[1]);
    wd.set_bytes(&wq[2]);
    for (t, v) in ss.iter().zip(&sv) {
        t.set_f32(v);
    }
    let ctx = Context::new(8, 16);
    let x = ctx.new_tensor(types::F32, &[k as i64, 1, n as i64]);
    let it = ctx.new_tensor(types::I32, &[n_used as i64, n as i64]);
    ctx.alloc_tensors(be.buffer_type()).unwrap();
    x.set_f32(&xs);
    it.set_i32(&ids);
    let out = ffn_id(
        &ctx,
        (wg, Some(ss[0])),
        (wu, Some(ss[1])),
        (wd, Some(ss[2])),
        x,
        it,
    );
    assert_eq!(out.ne(), [rows as i64, n_used as i64, n as i64, 1]);
    let mut g = ctx.new_graph(16);
    g.expand(out);
    ctx.alloc_graph(&g, ComputeAllocator::new(be.buffer_type()))
        .unwrap();
    be.compute(&g).unwrap();
    let got = out.to_f32();
    for t in 0..n {
        for j in 0..n_used {
            let e = ids[t * n_used + j] as usize;
            let col = &xs[t * k..][..k];
            let dot = |w: &[u8], bytes: usize, width: usize, r: usize, v: &[f32]| -> f32 {
                let at = (e * (w.len() / bytes / n_expert) + r) * bytes;
                let wr = crate::ggml::dequantize(types::NVFP4, &w[at..at + bytes], width);
                wr.iter().zip(v).map(|(a, b)| a * b).sum()
            };
            let act: Vec<f32> = (0..f)
                .map(|r| {
                    let gate = dot(&wq[0], rk, k, r, col) * sv[0][e];
                    let up = dot(&wq[1], rk, k, r, col) * sv[1][e];
                    up * (gate / (1.0 + (-gate).exp()))
                })
                .collect();
            for r in 0..rows {
                let want = dot(&wq[2], rf, f, r, &act) * sv[2][e];
                let v = got[(t * n_used + j) * rows + r];
                assert_eq!(v.to_bits(), want.to_bits(), "t {t} j {j} r {r}");
            }
        }
    }
}
