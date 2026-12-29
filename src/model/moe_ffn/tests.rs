//! The fused expert op against an f64 oracle of the same weights, and against the graph's
//! `mul_mat_id` path as a wiring check.

use super::*;
use crate::ggml::{Backend, BufferType, ComputeAllocator};

/// Held by the tests that set or read the process-wide [`set_down_sum`] flag, so a test that
/// turns it on for a while can't flip it under another test's build and assert.
static DOWN_SUM_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn down_sum_lock() -> std::sync::MutexGuard<'static, ()> {
    DOWN_SUM_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Deterministic values in [-1, 1).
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

struct Case {
    gu: ffi::ggml_type,
    down: ffi::ggml_type,
    n_embd: usize,
    n_ff: usize,
    n_expert: usize,
    n_used: usize,
    n_tok: usize,
    /// Extra slots of 0xFF bytes (NaN when read as weights), half before the experts and half
    /// after them: the kernels must never read a slot the table does not name, nor past an
    /// expert's last row (ggml's MMQ reads up to 512 values past a row's end).
    spare: usize,
    /// How the CUDA kernels keep per-pair outputs.
    pair: PairOut,
    /// Whether the op may take GLM-5.3-Flash's IQ2 GEMMs ([`glm_kernels`]); such cases are
    /// Maya-S-sized and skip the f64 oracle (an empty one).
    glm: bool,
    /// ... and their int8 prompt GEMMs ([`glm_q8`]).
    q8: bool,
    /// A step's distinct tokens, repeated over it (0: all differ), so that the f64 oracle of a
    /// big step stays affordable while every output row is compared. Their routing is uneven:
    /// every token picks expert 0, and expert 1 only a period's first.
    distinct: usize,
}

/// Random blocks of the low-bit formats (whose quantizers want an importance matrix), every
/// F16 scale set to about 0.01: any codes are valid, and the oracle reads the dequantized values.
fn random_blocks(ty: ffi::ggml_type, n: usize, seed: u64) -> Option<Vec<u8>> {
    // (values per block, bytes per block, byte offsets of F16 scales)
    let (qk, bytes): (usize, usize) = match ty {
        types::IQ2_XXS => (256, 66),
        types::IQ2_S => (256, 82),
        types::IQ2_XS => (256, 74),
        types::IQ1_M => (256, 56),
        types::IQ1_S => (256, 50),
        types::Q2_0 => (64, 18),
        types::IQ4_NL => (32, 18),
        // Project Maya's GLM-5.3-Flash formats (#559).
        types::IQ3_XXS => (256, 98),
        types::IQ3_S => (256, 110),
        types::IQ4_XS => (256, 136),
        types::Q2_K => (256, 84),
        types::Q3_K => (256, 110),
        _ => return None,
    };
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut out: Vec<u8> = (0..n / qk * bytes)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 32) as u8
        })
        .collect();
    // 0.01 in F16; 0.01 / 32 for IQ4_XS, whose block scales of up to 32 would make weights of 40
    // and gate * up products past F16's 65,504, which the kernels' SwiGLU rows are.
    let d = if ty == types::IQ4_XS {
        0x0D1Fu16
    } else {
        0x211Fu16
    };
    for b in out.chunks_mut(bytes) {
        if ty == types::IQ1_M {
            // The block scale lives in the top nibbles of the four u16 scale words.
            for (i, w) in b[48..56].chunks_mut(2).enumerate() {
                let nib = (d >> (4 * i)) & 0xF;
                let v = (u16::from_le_bytes([w[0], w[1]]) & 0x0FFF) | (nib << 12);
                w.copy_from_slice(&v.to_le_bytes());
            }
        } else if ty == types::Q2_K {
            // d and dmin after the scales and quants.
            b[80..82].copy_from_slice(&d.to_le_bytes());
            b[82..84].copy_from_slice(&d.to_le_bytes());
        } else if ty == types::Q3_K {
            b[108..110].copy_from_slice(&d.to_le_bytes());
        } else {
            b[..2].copy_from_slice(&d.to_le_bytes());
        }
    }
    Some(out)
}

/// Weights of `n_slots` slots, quantized, plus their dequantized values per slot.
fn weights(
    ty: ffi::ggml_type,
    k: usize,
    m: usize,
    n_slots: usize,
    seed: u64,
) -> (Vec<u8>, Vec<f32>) {
    let q = match random_blocks(ty, k * m * n_slots, seed) {
        Some(q) => q,
        None => {
            let vals: Vec<f32> = noise(k * m * n_slots, seed)
                .iter()
                .map(|v| v * 0.1)
                .collect();
            crate::ggml::quantize_threaded(ty, &vals, k)
        }
    };
    let deq = crate::ggml::dequantize(ty, &q, k * m * n_slots);
    (q, deq)
}

/// Runs the op (and the mul_mat_id path) on `backend` and returns (op, graph path, oracle).
fn run(
    c: &Case,
    backend: &mut Backend,
    weights_buft: BufferType,
) -> (Vec<f32>, Vec<f32>, Vec<f64>) {
    let n_slots = c.n_expert + c.spare;
    let lo = c.spare / 2;
    let poison = |(mut q, d): (Vec<u8>, Vec<f32>), slot_bytes: usize| {
        q[..lo * slot_bytes].fill(0xFF);
        q[(lo + c.n_expert) * slot_bytes..].fill(0xFF);
        (q, d)
    };
    let gu_slot = crate::ggml::row_size(c.gu, c.n_embd) * c.n_ff;
    let d_slot = crate::ggml::row_size(c.down, c.n_ff) * c.n_embd;
    let (uq, ud) = poison(weights(c.gu, c.n_embd, c.n_ff, n_slots, 1), gu_slot);
    let (gq, gd) = poison(weights(c.gu, c.n_embd, c.n_ff, n_slots, 2), gu_slot);
    let (dq, dd) = poison(weights(c.down, c.n_ff, c.n_embd, n_slots, 3), d_slot);
    // Expert e lives in slot table[e]: reversed, between the spare slots.
    let table: Vec<i32> = (0..c.n_expert)
        .map(|e| (lo + c.n_expert - 1 - e) as i32)
        .collect();

    let wctx = Context::new(8, 0);
    let (e, f, s) = (c.n_embd as i64, c.n_ff as i64, n_slots as i64);
    let up = wctx.new_tensor(c.gu, &[e, f, s]);
    let gate = wctx.new_tensor(c.gu, &[e, f, s]);
    let down = wctx.new_tensor(c.down, &[f, e, s]);
    wctx.alloc_tensors(weights_buft).unwrap();
    up.set_bytes(&uq);
    gate.set_bytes(&gq);
    down.set_bytes(&dq);

    let period = if c.distinct > 0 {
        c.distinct.min(c.n_tok)
    } else {
        c.n_tok
    };
    let over_step = |v: Vec<f32>, per_token: usize| -> Vec<f32> {
        v.iter()
            .cycle()
            .take(per_token * c.n_tok)
            .copied()
            .collect()
    };
    let x = over_step(noise(c.n_embd * period, 4), c.n_embd);
    let mut ids = Vec::new();
    for t in 0..period {
        // distinct experts per token, skewed toward the high ids
        let mut picked = Vec::new();
        if c.distinct > 0 {
            picked.push(0);
            if t == 0 {
                picked.push(1);
            }
        }
        let mut h = t as u64 * 7 + 3;
        while picked.len() < c.n_used {
            h = h
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let r = (h >> 33) as usize % (c.n_expert * c.n_expert);
            let ex = ((r as f64).sqrt() as usize).min(c.n_expert - 1);
            if !picked.contains(&(ex as i32)) && (c.distinct == 0 || ex != 1) {
                picked.push(ex as i32);
            }
        }
        ids.extend(picked);
    }
    let ids: Vec<i32> = ids
        .iter()
        .cycle()
        .take(c.n_used * c.n_tok)
        .copied()
        .collect();
    let w: Vec<f32> = noise(c.n_used * period, 5)
        .iter()
        .map(|v| v.abs() + 0.1)
        .collect();
    let w = over_step(w, c.n_used);

    let ctx = Context::new(64, 64);
    let (nt, nu) = (c.n_tok as i64, c.n_used as i64);
    let xt = ctx.new_tensor(types::F32, &[e, nt]).as_input();
    let idt = ctx.new_tensor(types::I32, &[nu, nt]).as_input();
    let wt = ctx.new_tensor(types::F32, &[nu, nt]).as_input();
    let tab = ctx.new_tensor(types::I32, &[c.n_expert as i64]).as_input();
    let refs = ExpertRefs {
        up,
        gate,
        down,
        table: Some(tab),
        scale: None,
    };
    let op = glm_kernels(moe_ffn(&ctx, xt, idt, wt, refs, c.pair), c.glm);
    let op = glm_q8(op, c.q8).as_output();
    // The graph's path (qwen35's moe), with the router ids mapped through the table.
    let slots = ctx.reshape_2d(
        ctx.get_rows(
            ctx.reshape_2d(tab, 1, c.n_expert as i64),
            ctx.reshape_1d(idt, nu * nt),
        ),
        nu,
        nt,
    );
    let x3 = ctx.reshape_3d(xt, e, 1, nt);
    let graph_path = {
        let u = ctx.mul_mat_id(up, x3, slots);
        let g = ctx.mul_mat_id(gate, x3, slots);
        let act = ctx.mul(ctx.silu(g), u);
        let ex = ctx.mul(
            ctx.mul_mat_id(down, act, slots),
            ctx.reshape_3d(wt, 1, nu, nt),
        );
        let nb = ex.nb();
        let mut out = ctx.view_2d(ex, [e, nt], nb[2], 0);
        for j in 1..c.n_used {
            out = ctx.add(out, ctx.view_2d(ex, [e, nt], nb[2], j * nb[1]));
        }
        ctx.cont(out).as_output()
    };
    let mut graph = ctx.new_graph(64);
    graph.expand(op);
    graph.expand(graph_path);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    xt.set_f32(&x);
    idt.set_i32(&ids);
    wt.set_f32(&w);
    tab.set_i32(&table);
    backend.compute(&graph).unwrap();

    if c.glm {
        return (op.to_f32(), graph_path.to_f32(), Vec::new());
    }
    // f64 oracle on the dequantized weights
    let (ue, de) = (c.n_embd * c.n_ff, c.n_ff * c.n_embd);
    let want = crate::test_threads::rows(period, |t| {
        let mut want = vec![0f64; c.n_embd];
        let xr = &x[t * c.n_embd..(t + 1) * c.n_embd];
        for j in 0..c.n_used {
            let slot = table[ids[t * c.n_used + j] as usize] as usize;
            let wgt = w[t * c.n_used + j] as f64;
            let h: Vec<f64> = (0..c.n_ff)
                .map(|r| {
                    let row = |d: &[f32]| -> f64 {
                        let base = slot * ue + r * c.n_embd;
                        (0..c.n_embd)
                            .map(|i| d[base + i] as f64 * xr[i] as f64)
                            .sum()
                    };
                    let (g, u) = (row(&gd), row(&ud));
                    g / (1.0 + (-g).exp()) * u
                })
                .collect();
            for r in 0..c.n_embd {
                let base = slot * de + r * c.n_ff;
                let y: f64 = (0..c.n_ff).map(|i| dd[base + i] as f64 * h[i]).sum();
                want[r] += wgt * y;
            }
        }
        want
    });
    let want = want
        .iter()
        .cycle()
        .take(c.n_embd * c.n_tok)
        .copied()
        .collect();
    (op.to_f32(), graph_path.to_f32(), want)
}

/// Max |a - b| over max |b|.
fn rel(a: &[f32], b: &[f64]) -> f64 {
    let scale = b.iter().fold(0f64, |m, v| m.max(v.abs()));
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x as f64 - y).abs())
        .fold(0f64, f64::max)
        / scale
}

fn cases() -> Vec<Case> {
    let base = Case {
        gu: types::Q4_K,
        down: types::Q5_1,
        n_embd: 256,
        n_ff: 128,
        n_expert: 8,
        n_used: 3,
        n_tok: 70,
        spare: 4,
        pair: PairOut::F32,
        glm: false,
        q8: false,
        distinct: 0,
    };
    vec![
        Case { ..base },
        Case {
            gu: types::Q5_K,
            down: types::Q8_0,
            n_tok: 5,
            ..base
        },
        Case {
            gu: types::Q8_0,
            down: types::Q5_1,
            n_embd: 128,
            spare: 0,
            ..base
        },
        // Q8_0 down rows of 6 blocks (204 bytes): every other row starts only 4-byte aligned,
        // which moves the GEMM's 64-bit Q8_0 word loads onto its 32-bit path (#808).
        Case {
            gu: types::Q8_0,
            down: types::Q8_0,
            n_ff: 192,
            n_tok: 40,
            ..base
        },
        // The low-bit formats of an IQ2_XS-class Qwen3.8-Flash-Next GGUF.
        Case {
            gu: types::IQ2_S,
            down: types::Q2_0,
            ..base
        },
        Case {
            gu: types::IQ2_XXS,
            down: types::Q2_0,
            n_tok: 5,
            ..base
        },
        Case {
            gu: types::IQ1_M,
            down: types::Q2_0,
            ..base
        },
        // Project Maya's GLM-5.3-Flash formats (#559): Maya-S's experts, its NextN block's,
        // Maya-M/L's; down rows of whole 256-value super-blocks.
        Case {
            gu: types::IQ2_XXS,
            down: types::IQ3_XXS,
            n_ff: 256,
            ..base
        },
        Case {
            gu: types::Q2_K,
            down: types::Q3_K,
            n_ff: 256,
            n_tok: 5,
            ..base
        },
        Case {
            gu: types::IQ3_S,
            down: types::IQ4_XS,
            n_ff: 256,
            ..base
        },
        // The IQ3 GGUFs of Qwen3.8-Flash-Next (#1431): IQ4_NL down (its rows of 640 values hold no
        // whole 256-value blocks), full tiles and a few tokens, and IQ4_NL gate/up.
        Case {
            gu: types::IQ3_S,
            down: types::IQ4_NL,
            ..base
        },
        Case {
            gu: types::IQ3_XXS,
            down: types::IQ4_NL,
            n_tok: 5,
            ..base
        },
        Case {
            gu: types::IQ4_NL,
            down: types::Q2_0,
            ..base
        },
        // DeepSeek-V4.1-Flash GSQ-RCO's IQ2_XS among its IQ2_XXS / IQ1_M experts (#584).
        Case {
            gu: types::IQ2_XS,
            down: types::IQ1_M,
            n_ff: 256,
            ..base
        },
        Case {
            gu: types::IQ2_XXS,
            down: types::IQ2_XS,
            n_ff: 256,
            n_tok: 5,
            ..base
        },
        // The BF16 experts of imported models (#1446): full tiles and a few tokens, and BF16 on one
        // side only.
        Case {
            gu: types::BF16,
            down: types::BF16,
            ..base
        },
        Case {
            gu: types::BF16,
            down: types::BF16,
            n_embd: 1024,
            n_ff: 512,
            n_tok: 5,
            ..base
        },
        Case {
            gu: types::BF16,
            down: types::Q8_0,
            ..base
        },
        // The unsloth DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS's IQ1_S gate/up (#1408).
        Case {
            gu: types::IQ1_S,
            down: types::IQ2_S,
            n_ff: 256,
            ..base
        },
        Case {
            gu: types::IQ1_S,
            down: types::IQ3_XXS,
            n_ff: 256,
            n_tok: 5,
            ..base
        },
    ]
}

#[test]
fn cpu_matches_oracle_and_graph_path() {
    let mut backend = Backend::cpu().unwrap();
    backend.set_threads(4);
    for c in cases() {
        let buft = backend.buffer_type();
        let (op, graph, want) = run(&c, &mut backend, buft);
        let label = format!("types {}/{}, {} tokens", c.gu, c.down, c.n_tok);
        // The reference: F32 weights and activations, F32 sums.
        let r = rel(&op, &want);
        assert!(r < 1e-5, "{label}: op vs oracle {r:e}");
        // ggml's CPU path quantizes the activations (Q8_K / Q8_0): a wiring check only.
        // Random Q2_K blocks' mins cancel much of each sum, and random IQ1_S blocks' 1.5-bit
        // codes (Q8_K activations round as much as they): a looser bound there.
        let g = rel(&graph, &want);
        let tol = if matches!(c.gu, types::Q2_K | types::IQ1_S) {
            5e-2
        } else {
            2e-2
        };
        assert!(g < tol, "{label}: graph path vs oracle {g:e}");
    }
}

/// The CUDA kernels: FP16 activations and SwiGLU rows, F32 sums; weights in VRAM through a
/// permuted table.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_matches_oracle() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut backend = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    let mut all = cases();
    all.push(Case {
        n_tok: 300,
        ..cases().remove(0)
    });
    all.push(wide_case());
    for c in all {
        let buft = backend.buffer_type();
        let (op, graph, want) = run(&c, &mut backend, buft);
        let label = format!("types {}/{}, {} tokens", c.gu, c.down, c.n_tok);
        let r = rel(&op, &want);
        let g = rel(&graph, &want);
        eprintln!("{label}: op vs oracle {r:e}, graph path vs oracle {g:e}");
        assert!(r < 2e-3, "{label}: op vs oracle {r:e}");
    }
}

/// Q4_K gate/up two super-blocks wide and 512 interleaved rows, Q5_1 down two 128-value stages
/// long (the GB10's fragment kernels take both: whole stages along K, whole row blocks), full and
/// partial tiles.
#[cfg(feature = "cuda")]
fn wide_case() -> Case {
    Case {
        n_embd: 512,
        n_ff: 256,
        n_tok: 300,
        ..cases().remove(0)
    }
}

/// The op's output bits on the current GPU, as one hash.
#[cfg(feature = "cuda")]
fn cuda_output_hash(c: &Case) -> u64 {
    use crate::ggml::{DeviceKind, device_by_kind};
    use std::hash::{Hash, Hasher};
    let mut backend = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    let buft = backend.buffer_type();
    let (op, _, _) = run(c, &mut backend, buft);
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for v in &op {
        v.to_bits().hash(&mut h);
    }
    h.finish()
}

/// The GEMM kernels the dispatch picks for the same weights give the same bits: the default
/// (sm_80+: the fragment kernels on the GB10 for Q4_K / Q5_K gate/up and Q5_1 / Q8_0 down,
/// gemm_raw_kernel elsewhere) against [`set_raw_staging`]`(false)` (`--no-moe-raw-staging`:
/// gemm_kernel, loads straight from global memory). Q5_K / Q8_0 (#836 part 10) at
/// Qwen3.8-Flash-Next's n_ff of 640 (Q8_0 rows of 680 bytes, only 8-byte aligned), at verify
/// step sizes and a prompt step.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_kernels_agree_bitwise() {
    // Back to the default even when an assert fails.
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            set_raw_staging(true);
        }
    }
    let _reset = Reset;
    // the F32 per-pair outputs (the default) and the 16-bit ones (--moe-pair-out, #825: the
    // fragment down kernel stores them from its registers)
    let q5k = |n_tok| Case {
        gu: types::Q5_K,
        down: types::Q8_0,
        n_ff: 640,
        n_tok,
        ..wide_case()
    };
    let mut all = vec![wide_case(), q5k(16), q5k(80), q5k(300)];
    all.push(Case {
        n_ff: 256,
        ..q5k(80)
    });
    for c in all {
        for pair in [PairOut::F32, PairOut::F16, PairOut::Bf16] {
            let case = Case { pair, ..c };
            let label = format!(
                "types {}/{}, n_ff {}, {} tokens, {pair:?}",
                c.gu, c.down, c.n_ff, c.n_tok
            );
            set_raw_staging(true);
            let mine = cuda_output_hash(&case);
            set_raw_staging(false);
            let theirs = cuda_output_hash(&case);
            eprintln!("{label}: default kernels: {mine:016x}; --no-moe-raw-staging: {theirs:016x}");
            assert_eq!(mine, theirs, "{label}");
        }
    }
}

/// [`glm_kernels`] marks the op's node; the op leaves it unmarked by default.
#[test]
fn glm_kernels_marks_the_node() {
    let ctx = Context::new(128, 0);
    let (e, f, s, n) = (4096, 2048, 8, 5);
    let refs = || ExpertRefs {
        up: ctx.new_tensor(types::IQ2_XXS, &[e, f, s]),
        gate: ctx.new_tensor(types::IQ2_XXS, &[e, f, s]),
        down: ctx.new_tensor(types::IQ2_S, &[f, e, s]),
        table: None,
        scale: None,
    };
    let op = || {
        let x = ctx.new_tensor(types::F32, &[e, n]);
        let ids = ctx.new_tensor(types::I32, &[2, n]);
        let w = ctx.new_tensor(types::F32, &[2, n]);
        moe_ffn(&ctx, x, ids, w, refs(), PairOut::F32)
    };
    // SAFETY: views of fresh moe_ffn nodes.
    let marked = |t: Tensor<'_>| unsafe { (*(*t.raw()).view_src).op_params[P_GLM] };
    assert_eq!(marked(op()), 0);
    assert_eq!(marked(glm_kernels(op(), true)), 1);
    assert_eq!(marked(glm_kernels(glm_kernels(op(), true), false)), 0);
    // the int8 GEMMs (#603): their own mark, off by default, independent of the kernels' one
    // SAFETY: as above.
    let q8 = |t: Tensor<'_>| unsafe { (*(*t.raw()).view_src).op_params[P_GLM_Q8] };
    assert_eq!(q8(glm_kernels(op(), true)), 0);
    let both = glm_q8(glm_kernels(op(), true), true);
    assert_eq!((marked(both), q8(both)), (1, 1));
    assert_eq!(q8(glm_q8(glm_q8(op(), true), false)), 0);
    // the back-to-back launches (#1172 r6): a second bit, only on a node of GLM's kernels
    assert_eq!(marked(glm_pdl(op(), true)), 0);
    assert_eq!(marked(glm_pdl(glm_kernels(op(), true), true)), 1 | GLM_PDL);
    assert_eq!(
        marked(glm_pdl(glm_pdl(glm_kernels(op(), true), true), false)),
        1
    );
}

/// GLM-5.3-Flash's int8 prompt GEMMs (#603, opt-in; IQ2_S and IQ3_XXS down, #594): within the
/// activations' 8-bit rounding of the F16 GEMMs over full and partial tiles (the table, poisoned
/// spare slots), not their bits; a 16-token step (the decode kernels' size) keeps the F16 path's
/// bits.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU (compute capability 8.0+)"]
fn cuda_glm_q8_close_to_f16() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut backend = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    let buft = backend.buffer_type();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for (down, n_tok) in [
        (types::IQ2_S, 16),
        (types::IQ2_S, 17),
        (types::IQ2_S, 150),
        (types::IQ2_S, 700),
        (types::IQ3_XXS, 16),
        (types::IQ3_XXS, 150),
        (types::IQ3_XXS, 700),
    ] {
        let base = Case {
            gu: types::IQ2_XXS,
            down,
            n_embd: 4096,
            n_ff: 2048,
            n_used: 4,
            n_tok,
            spare: 2,
            glm: true,
            ..cases().remove(0)
        };
        let (f16, _, _) = run(&base, &mut backend, buft);
        let (q8, _, _) = run(&Case { q8: true, ..base }, &mut backend, buft);
        assert!(
            q8.iter().all(|v| v.is_finite()),
            "{down:?} down, {n_tok} tokens: non-finite outputs"
        );
        if n_tok <= 16 {
            assert_eq!(
                bits(&q8),
                bits(&f16),
                "{down:?} {n_tok} tokens: not the F16 path"
            );
            continue;
        }
        let scale = f16.iter().fold(0f32, |m, v| m.max(v.abs()));
        let diff = q8
            .iter()
            .zip(&f16)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!(
            "{down:?} down, {n_tok} tokens: int8 vs F16 GEMMs max |diff| {diff:e} of max |out| {scale:e}"
        );
        assert!(
            diff < 2e-2 * scale,
            "{down:?} {n_tok} tokens: {diff:e} vs {scale:e}"
        );
        assert!(q8 != f16, "{down:?} {n_tok} tokens: no effect");
    }
}

/// GLM-5.3-Flash's IQ2 GEMMs (#571; sm_80+, Maya-S's row sizes: IQ2_XXS gate/up 4096 wide, IQ2_S
/// or IQ3_XXS down 2048 wide) give the shared kernels' bits, over full and partial tiles, with
/// the table and poisoned spare slots; 1-16 token steps take the decode kernel (#594), longer
/// ones gemm_glm_kernel, IQ3_XXS down included (#853).
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_glm_kernels_agree_bitwise() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut backend = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    let buft = backend.buffer_type();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for down in [types::IQ2_S, types::IQ3_XXS] {
        for n_tok in [150, 700, 1, 3, 16] {
            let base = Case {
                gu: types::IQ2_XXS,
                down,
                n_embd: 4096,
                n_ff: 2048,
                n_used: 4,
                n_tok,
                spare: 2,
                glm: true,
                ..cases().remove(0)
            };
            let (glm, graph, _) = run(&base, &mut backend, buft);
            let (shared, _, _) = run(&Case { glm: false, ..base }, &mut backend, buft);
            let diff = glm
                .iter()
                .zip(&graph)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            eprintln!(
                "{down:?} down, {n_tok} tokens: GLM kernels vs graph path: max |diff| {diff:e}"
            );
            assert!(glm.iter().all(|v| v.is_finite()), "non-finite outputs");
            assert_eq!(bits(&glm), bits(&shared), "{down:?} down, {n_tok} tokens");
        }
    }
}

/// The decode kernel's IQ2_S decoder (#871, `GlmIq2sDec` in `moe_gemm_glm.cuh`) computes the
/// selectors `GlmIq2s`'s table held from its per-row spread code words, and each row's copy of
/// the codebook stays in its own four banks. A host model of the device expressions.
#[test]
fn glm_iq2s_dec_selectors_and_layout() {
    // GlmIq2s::tables' entry for a 16-bit code; glm_spread, glm_sel
    let sel_table = |code: u32, tg: u32| {
        let cc = (code >> (4 * tg)) & 15;
        0x1010 + (cc & 3) * 0x22 + (cc >> 2) * 0x2200
    };
    let spread = |code: u32| {
        (0..4).fold(0u32, |w, tg| {
            w | (((code >> (4 * tg)) & 3) << (2 * tg))
                | (((code >> (4 * tg + 2)) & 3) << (8 + 2 * tg))
        })
    };
    let sel = |w: u32, tg: u32| ((w >> (2 * tg)) & 0x303) * 0x22 + 0x1010;
    for code in 0..1u32 << 16 {
        let w = spread(code);
        assert!(w <= 0xFFFF);
        for tg in 0..4 {
            assert_eq!(sel(w, tg), sel_table(code, tg), "code {code:#x} tg {tg}");
        }
    }

    // row g's entry e at byte 16 g + 2 e + 14 (e & ~7) of the 16 KB table
    let mut used = [false; 8 * 1024 * 2];
    for g in 0..8usize {
        for e in 0..1024usize {
            let a = 16 * g + 2 * e + 14 * (e & !7);
            assert!(a + 2 <= used.len(), "row {g} entry {e} past the table");
            assert!(
                (4 * g..4 * g + 4).contains(&(a / 4 % 32)),
                "row {g} entry {e} bank"
            );
            assert!(!used[a] && !used[a + 1], "row {g} entry {e} overlaps");
            used[a] = true;
            used[a + 1] = true;
        }
    }
}

/// Per-pair outputs kept in F16 / BF16 (`--moe-pair-out`): the same sums with each pair's
/// output rounded once, so within a few roundings of 16 bits of the F32 path's error.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_pair_out_formats() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut backend = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    let base = Case {
        n_tok: 300,
        ..cases().remove(0)
    };
    let buft = backend.buffer_type();
    let (f32_out, _, want) = run(&base, &mut backend, buft);
    let r32 = rel(&f32_out, &want);
    for (pair, bound) in [(PairOut::F16, 2e-3), (PairOut::Bf16, 1e-2)] {
        let (out, _, _) = run(&Case { pair, ..base }, &mut backend, buft);
        let r = rel(&out, &want);
        eprintln!("{pair:?}: op vs oracle {r:e} (F32: {r32:e})");
        assert!(r < bound, "{pair:?}: op vs oracle {r:e}");
        assert!(out != f32_out, "{pair:?}: no effect");
    }
}

/// Times the CUDA op at Qwen3.8-Flash-Next's shape (2560 -> 640, 512 experts, 10 per token,
/// Q4_K gate/up, Q5_1 down) for 256-8K-token steps, with skewed and with uniform routing.
/// Prints milliseconds and the products' rate.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU; timing"]
fn cuda_moe_speed() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut backend = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    let (n_embd, n_ff, n_expert, n_used) = (2560usize, 640usize, 512usize, 10usize);
    // The model's types (Q4_K / Q5_1 in most layers), or LEGION_MOE_SPEED_TYPES=gu,down (GGML
    // type numbers) for the others (Q5_K = 13, Q8_0 = 8).
    let (gu_ty, down_ty) = std::env::var("LEGION_MOE_SPEED_TYPES")
        .ok()
        .and_then(|v| {
            let (a, b) = v.split_once(',')?;
            Some((a.parse().ok()?, b.parse().ok()?))
        })
        .unwrap_or((types::Q4_K, types::Q5_1));
    let wctx = Context::new(8, 0);
    let (e, f, s) = (n_embd as i64, n_ff as i64, n_expert as i64);
    let up = wctx.new_tensor(gu_ty, &[e, f, s]);
    let gate = wctx.new_tensor(gu_ty, &[e, f, s]);
    let down = wctx.new_tensor(down_ty, &[f, e, s]);
    wctx.alloc_tensors(backend.buffer_type()).unwrap();
    for (i, (t, k)) in [(up, n_embd), (gate, n_embd), (down, n_ff)]
        .into_iter()
        .enumerate()
    {
        let rows = t.elements() / k;
        // 61 quantized rows, picked by a hash of the row's index: the timing does not depend on
        // the values, and the output hash below sees rows and experts mixed up.
        let pool: Vec<Vec<u8>> = (0..61)
            .map(|s| crate::ggml::quantize(t.ty(), &noise(k, 9 + 100 * i as u64 + s), k))
            .collect();
        let mut all = Vec::with_capacity(pool[0].len() * rows);
        for r in 0..rows as u64 {
            let h = r.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
            all.extend_from_slice(&pool[(h % 61) as usize]);
        }
        t.set_bytes(&all);
    }
    for skewed in [true, false] {
        for n_tok in [256usize, 1024, 4096, 8192] {
            let ctx = Context::new(64, 128); // room for the four graphs below
            let xt = ctx.new_tensor(types::F32, &[e, n_tok as i64]).as_input();
            let idt = ctx
                .new_tensor(types::I32, &[n_used as i64, n_tok as i64])
                .as_input();
            let wt = ctx
                .new_tensor(types::F32, &[n_used as i64, n_tok as i64])
                .as_input();
            let act = ctx
                .new_tensor(types::F32, &[f, n_used as i64, n_tok as i64])
                .as_input();
            let refs = ExpertRefs {
                up,
                gate,
                down,
                table: None,
                scale: None,
            };
            let op = moe_ffn(&ctx, xt, idt, wt, refs, PairOut::F32).as_output();
            // ggml's mul_mat_id (MMQ) on the same weights and routing, gate/up and down apart:
            // the graph path's rates for the same products.
            let x3 = ctx.reshape_3d(xt, e, 1, n_tok as i64);
            let mm_up = ctx.mul_mat_id(up, x3, idt).as_output();
            let mm_gate = ctx.mul_mat_id(gate, x3, idt).as_output();
            let mm_down = ctx.mul_mat_id(down, act, idt).as_output();
            fn graph_of<'a>(ctx: &'a Context, nodes: &[Tensor<'a>]) -> crate::ggml::Graph<'a> {
                let mut g = ctx.new_graph(16);
                for n in nodes {
                    g.expand(*n);
                }
                g
            }
            let all = graph_of(&ctx, &[op, mm_up, mm_gate, mm_down]);
            ctx.alloc_graph(&all, ComputeAllocator::new(backend.buffer_type()))
                .unwrap();
            xt.set_f32(&noise(n_embd * n_tok, 4));
            act.set_f32(&noise(n_ff * n_used * n_tok, 7));
            let r = noise(n_tok * n_used * 4, 6);
            let mut ids = Vec::new();
            for t in 0..n_tok {
                let mut picked: Vec<i32> = Vec::new();
                let mut i = 0;
                while picked.len() < n_used {
                    // Skewed: squares of uniform numbers favour low ids.
                    let u = r[(t * n_used * 4 + i) % r.len()].abs();
                    let u = if skewed { u * u } else { u };
                    let ex = ((u * n_expert as f32) as usize).min(n_expert - 1) as i32;
                    let ex = if picked.contains(&ex) {
                        (ex + 1 + i as i32 * 37) % n_expert as i32
                    } else {
                        ex
                    };
                    if !picked.contains(&ex) {
                        picked.push(ex);
                    }
                    i += 1;
                }
                ids.extend(picked);
            }
            idt.set_i32(&ids);
            wt.set_f32(&vec![0.1; n_used * n_tok]);
            let routing = if skewed { "skewed" } else { "uniform" };
            let flop = 2.0 * (n_embd * n_ff * n_used * n_tok) as f64;
            for (name, nodes, flop) in [
                ("moe_ffn", &[op][..], 3.0 * flop),
                ("mul_mat_id gate/up", &[mm_up, mm_gate][..], 2.0 * flop),
                ("mul_mat_id down", &[mm_down][..], flop),
            ] {
                let g = graph_of(&ctx, nodes);
                backend.compute(&g).unwrap();
                let t0 = std::time::Instant::now();
                for _ in 0..5 {
                    backend.compute(&g).unwrap();
                }
                let ms = t0.elapsed().as_secs_f64() * 1e3 / 5.0;
                // The op's output: FNV-1a over its bits, equal across builds when the kernels
                // are bitwise the same.
                let hash = if name == "moe_ffn" {
                    let h = op.to_f32().iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| {
                        (h ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3)
                    });
                    format!(", output hash {h:016x}")
                } else {
                    String::new()
                };
                println!(
                    "{name} {routing} {n_tok} tokens: {ms:.2} ms, {:.1} TFLOP/s{hash}",
                    flop / ms / 1e9
                );
            }
        }
    }
}

/// Routing entries the weights don't hold (ids -1 and `n_expert`, and an expert whose table
/// slot is past the weights) are left out on CUDA instead of indexing the counters and the
/// weights out of bounds: each token's output equals that of the same routing with those
/// pairs pointed at a real expert and weighted 0, bit for bit. Run it under
/// `compute-sanitizer --tool memcheck` as well.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_skips_experts_out_of_range() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut backend = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    skips_experts_out_of_range(&mut backend);
}

/// The CPU implementation leaves the same pairs out ([`cuda_skips_experts_out_of_range`]).
#[test]
fn cpu_skips_experts_out_of_range() {
    let mut backend = Backend::cpu().unwrap();
    backend.set_threads(4);
    skips_experts_out_of_range(&mut backend);
}

fn skips_experts_out_of_range(backend: &mut Backend) {
    let (n_embd, n_ff, n_expert, n_used, n_tok) = (256usize, 128usize, 8usize, 3usize, 70usize);
    let n_slots = n_expert;
    let (uq, _) = weights(types::Q4_K, n_embd, n_ff, n_slots, 1);
    let (gq, _) = weights(types::Q4_K, n_embd, n_ff, n_slots, 2);
    let (dq, _) = weights(types::Q5_1, n_ff, n_embd, n_slots, 3);
    // Expert 7's slot is past the weights.
    let mut table: Vec<i32> = (0..n_expert as i32).collect();
    table[7] = n_slots as i32;
    let x = noise(n_embd * n_tok, 4);
    let good: Vec<i32> = (0..n_tok * n_used)
        .map(|i| ((i / n_used * 5 + i % n_used * 3) % (n_expert - 1)) as i32)
        .collect();
    let w0 = noise(n_used * n_tok, 5)
        .iter()
        .map(|v| v.abs() + 0.1)
        .collect::<Vec<_>>();
    // Every fifth pair broken three ways; the reference weights those pairs 0 instead.
    let (mut bad, mut w_ref) = (good.clone(), w0.clone());
    for i in (0..n_tok * n_used).step_by(5) {
        bad[i] = [-1, n_expert as i32, 7][i / 5 % 3];
        w_ref[i] = 0.0;
    }
    let run = |backend: &mut Backend, ids: &[i32], w: &[f32]| {
        let wctx = Context::new(4, 0);
        let (e, f, s) = (n_embd as i64, n_ff as i64, n_slots as i64);
        let up = wctx.new_tensor(types::Q4_K, &[e, f, s]);
        let gate = wctx.new_tensor(types::Q4_K, &[e, f, s]);
        let down = wctx.new_tensor(types::Q5_1, &[f, e, s]);
        wctx.alloc_tensors(backend.buffer_type()).unwrap();
        up.set_bytes(&uq);
        gate.set_bytes(&gq);
        down.set_bytes(&dq);
        let ctx = Context::new(16, 16);
        let (nt, nu) = (n_tok as i64, n_used as i64);
        let xt = ctx.new_tensor(types::F32, &[e, nt]).as_input();
        let idt = ctx.new_tensor(types::I32, &[nu, nt]).as_input();
        let wt = ctx.new_tensor(types::F32, &[nu, nt]).as_input();
        let tab = ctx.new_tensor(types::I32, &[n_expert as i64]).as_input();
        let refs = ExpertRefs {
            up,
            gate,
            down,
            table: Some(tab),
            scale: None,
        };
        let op = moe_ffn(&ctx, xt, idt, wt, refs, PairOut::F32).as_output();
        let mut graph = ctx.new_graph(16);
        graph.expand(op);
        ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
            .unwrap();
        xt.set_f32(&x);
        idt.set_i32(ids);
        wt.set_f32(w);
        tab.set_i32(&table);
        backend.compute(&graph).unwrap();
        op.to_f32()
    };
    let got = run(backend, &bad, &w0);
    let want = run(backend, &good, &w_ref);
    assert!(got.iter().all(|v| v.is_finite()), "non-finite output");
    assert_eq!(got.len(), want.len());
    let differ = got
        .iter()
        .zip(&want)
        .filter(|(a, b)| a.to_bits() != b.to_bits() && !(**a == 0.0 && **b == 0.0))
        .count();
    assert_eq!(differ, 0, "{differ} values differ");
}

/// What [`shexp_case`] computes.
#[derive(Clone, Copy, PartialEq)]
enum ShexpPath {
    /// [`moe_ffn_shexp`].
    Fold,
    /// ggml's `add(moe_ffn, mul(sh, sigmoid(g)))` (the GPU test's reference).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    Chain,
    /// [`moe_ffn`] alone.
    Plain,
    /// [`moe_ffn_shexp`] with its sum handed to a reader ([`defer_sum`]; the CPU writes it
    /// anyway).
    Deferred,
}

/// [`shexp_case`]'s shared expert and gate logits (`[2, n]`, of which row 1 is read).
fn shexp_inputs(n_embd: usize, n_tok: usize) -> (Vec<f32>, Vec<f32>) {
    // Gate logits over a wide range: sigmoid saturates at both ends.
    let g2 = noise(2 * n_tok, 17).iter().map(|v| v * 24.0).collect();
    (noise(n_embd * n_tok, 16), g2)
}

/// The op with a gated shared expert ([`Shexp`]) on `backend`, `n_tok` tokens of 256 values,
/// through a table or not, as `path` computes it (each in a graph of its own: the allocator
/// may reuse a view's node once the view is read). The gate logits are a strided view (row 1
/// of `[2, n]`), as a joined matmul's are.
fn shexp_case(backend: &mut Backend, n_tok: usize, table: bool, path: ShexpPath) -> Vec<f32> {
    let (n_embd, n_ff, n_expert, n_used) = (256usize, 128usize, 8usize, 3usize);
    let (uq, _) = weights(types::Q8_0, n_embd, n_ff, n_expert, 11);
    let (gq, _) = weights(types::Q8_0, n_embd, n_ff, n_expert, 12);
    let (dq, _) = weights(types::Q5_1, n_ff, n_embd, n_expert, 13);
    let wctx = Context::new(4, 0);
    let (e, f, s) = (n_embd as i64, n_ff as i64, n_expert as i64);
    let up = wctx.new_tensor(types::Q8_0, &[e, f, s]);
    let gate = wctx.new_tensor(types::Q8_0, &[e, f, s]);
    let down = wctx.new_tensor(types::Q5_1, &[f, e, s]);
    wctx.alloc_tensors(backend.buffer_type()).unwrap();
    up.set_bytes(&uq);
    gate.set_bytes(&gq);
    down.set_bytes(&dq);
    let ctx = Context::new(32, 32);
    let (nt, nu) = (n_tok as i64, n_used as i64);
    let xt = ctx.new_tensor(types::F32, &[e, nt]).as_input();
    let idt = ctx.new_tensor(types::I32, &[nu, nt]).as_input();
    let wt = ctx.new_tensor(types::F32, &[nu, nt]).as_input();
    let tab = ctx.new_tensor(types::I32, &[n_expert as i64]).as_input();
    let sht = ctx.new_tensor(types::F32, &[e, nt]).as_input();
    let g2 = ctx.new_tensor(types::F32, &[2, nt]).as_input();
    let g = ctx.view_2d(g2, [1, nt], 8, 4);
    let refs = ExpertRefs {
        up,
        gate,
        down,
        table: table.then_some(tab),
        scale: None,
    };
    let shexp = Shexp { sh: sht, g };
    assert!(shexp_fits(&shexp, e, nt));
    let out = match path {
        ShexpPath::Fold => moe_ffn_shexp(&ctx, xt, idt, wt, refs, PairOut::F32, Some(shexp)),
        ShexpPath::Plain => moe_ffn(&ctx, xt, idt, wt, refs, PairOut::F32),
        ShexpPath::Deferred => {
            let out = moe_ffn_shexp(&ctx, xt, idt, wt, refs, PairOut::F32, Some(shexp));
            defer_sum(out);
            out
        }
        ShexpPath::Chain => {
            let plain = moe_ffn(&ctx, xt, idt, wt, refs, PairOut::F32);
            ctx.add(plain, ctx.mul(sht, ctx.sigmoid(ctx.cont(g))))
        }
    }
    .as_output();
    let mut graph = ctx.new_graph(32);
    graph.expand(out);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    xt.set_f32(&noise(n_embd * n_tok, 14));
    let ids: Vec<i32> = (0..n_tok * n_used)
        .map(|i| ((i / n_used * 5 + i % n_used * 3) % n_expert) as i32)
        .collect();
    idt.set_i32(&ids);
    let w: Vec<f32> = noise(n_used * n_tok, 15)
        .iter()
        .map(|v| v.abs() + 0.1)
        .collect();
    wt.set_f32(&w);
    if table {
        tab.set_i32(&(0..n_expert as i32).collect::<Vec<_>>());
    }
    let (sh, gv) = shexp_inputs(n_embd, n_tok);
    if path != ShexpPath::Plain {
        sht.set_f32(&sh);
        g2.set_f32(&gv);
    }
    backend.compute(&graph).unwrap();
    out.to_f32()
}

/// On the CPU the op adds the shared expert as its reference says: the plain op's sum plus
/// `sh · sigmoid(g)`, the product and the sum rounded apart.
#[test]
fn cpu_adds_the_shared_expert() {
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(3);
    let (n_embd, n_tok) = (256, 7);
    let (sh, g2) = shexp_inputs(n_embd, n_tok);
    for table in [false, true] {
        let fold = shexp_case(&mut cpu, n_tok, table, ShexpPath::Fold);
        let plain = shexp_case(&mut cpu, n_tok, table, ShexpPath::Plain);
        for (i, (got, p)) in fold.iter().zip(&plain).enumerate() {
            let s = 1.0 / (1.0 + (-g2[2 * (i / n_embd) + 1]).exp());
            let want = p + sh[i] * s;
            assert_eq!(got.to_bits(), want.to_bits(), "value {i}, table {table}");
        }
    }
}

/// A deferred sum (#774, `--hc-fuse`): [`deferrable`] takes a fresh op's whole F32 sum only,
/// [`defer_sum`] marks it once, and the CPU op still writes the sum, the same bits.
#[test]
fn defer_sum_marks_the_node_and_the_cpu_still_sums() {
    let ctx = Context::new(64, 0);
    let (e, f, s, n) = (256, 128, 8, 5);
    let refs = || ExpertRefs {
        up: ctx.new_tensor(types::Q8_0, &[e, f, s]),
        gate: ctx.new_tensor(types::Q8_0, &[e, f, s]),
        down: ctx.new_tensor(types::Q8_0, &[f, e, s]),
        table: None,
        scale: None,
    };
    let op = |pair| {
        let x = ctx.new_tensor(types::F32, &[e, n]);
        let ids = ctx.new_tensor(types::I32, &[2, n]);
        let w = ctx.new_tensor(types::F32, &[2, n]);
        moe_ffn(&ctx, x, ids, w, refs(), pair)
    };
    let out = op(PairOut::F32);
    assert!(deferrable(out) && !sum_deferred(out));
    // not the op's whole sum: a later view, another tensor, F16 pair rows
    assert!(!deferrable(ctx.view_2d(
        out,
        [e, n - 1],
        e as usize * 4,
        e as usize * 4
    )));
    assert!(!deferrable(ctx.new_tensor(types::F32, &[e, n])));
    assert!(!deferrable(ctx.scale(out, 2.0)));
    assert!(!deferrable(op(PairOut::F16)));
    defer_sum(out);
    assert!(sum_deferred(out) && !deferrable(out));
    // the shared expert's bit stays apart
    // SAFETY: a view of a fresh moe_ffn node.
    assert_eq!(
        unsafe { (*(*out.raw()).view_src).op_params[P_SHEXP] },
        SUM_DEFERRED
    );
    // what the reader must keep alive: the ids, then the table and the shared expert's two
    let raw = |ts: Vec<Tensor<'_>>| ts.iter().map(|t| t.raw()).collect::<Vec<_>>();
    let node = out.srcs()[0];
    assert_eq!(raw(sum_srcs(out)), raw(vec![node.srcs()[1]]));
    let x = ctx.new_tensor(types::F32, &[e, n]);
    let ids = ctx.new_tensor(types::I32, &[2, n]);
    let w = ctx.new_tensor(types::F32, &[2, n]);
    let table = ctx.new_tensor(types::I32, &[16]);
    let (sh, g) = (
        ctx.new_tensor(types::F32, &[e, n]),
        ctx.new_tensor(types::F32, &[1, n]),
    );
    let tabled = ExpertRefs {
        table: Some(table),
        scale: None,
        ..refs()
    };
    let out = moe_ffn_shexp(&ctx, x, ids, w, tabled, PairOut::F32, Some(Shexp { sh, g }));
    defer_sum(out);
    assert_eq!(raw(sum_srcs(out)), raw(vec![ids, table, sh, g]));

    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(3);
    for table in [false, true] {
        let fold = shexp_case(&mut cpu, 7, table, ShexpPath::Fold);
        let deferred = shexp_case(&mut cpu, 7, table, ShexpPath::Deferred);
        let same = fold
            .iter()
            .zip(&deferred)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(same, "table {table}");
    }
}

/// On CUDA the op with the shared expert is ggml's sigmoid, mul and add after the op, bit for
/// bit, from 70 to 4096 tokens.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_shexp_sum_is_ggml_bit_for_bit() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    for n in [70, 300, 4096] {
        for table in [false, true] {
            let fold = shexp_case(&mut gpu, n, table, ShexpPath::Fold);
            let chain = shexp_case(&mut gpu, n, table, ShexpPath::Chain);
            let moved = fold
                .iter()
                .zip(&chain)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(moved, 0, "{n} tokens, table {table}: {moved} values moved");
        }
    }
}

/// The down GEMM's own per-token sums ([`set_down_sum`], opt-in; #826: on the GB10's
/// fragment down kernel) give the sum kernel's bits: Q5_1 and Q8_0 down, full and partial tiles,
/// with and without a gated shared expert and a slot table. Elsewhere both runs take the sum
/// kernel.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_down_sum_is_the_reduce_bit_for_bit() {
    use crate::ggml::{DeviceKind, device_by_kind};
    // Declared first, so it's released after the flag is back to the default.
    let _lock = down_sum_lock();
    // Back to the default even when an assert fails.
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            set_down_sum(false);
        }
    }
    let _reset = Reset;
    let q5k = |n_tok| Case {
        gu: types::Q5_K,
        down: types::Q8_0,
        n_ff: 640,
        n_tok,
        ..wide_case()
    };
    for c in [wide_case(), q5k(16), q5k(80), q5k(300)] {
        set_down_sum(true);
        let mine = cuda_output_hash(&c);
        set_down_sum(false);
        let theirs = cuda_output_hash(&c);
        assert_eq!(
            mine, theirs,
            "types {}/{}, {} tokens",
            c.gu, c.down, c.n_tok
        );
    }
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    for n in [70, 300, 4096] {
        for table in [false, true] {
            for path in [ShexpPath::Fold, ShexpPath::Plain] {
                set_down_sum(true);
                let mine = shexp_case(&mut gpu, n, table, path);
                set_down_sum(false);
                let theirs = shexp_case(&mut gpu, n, table, path);
                let moved = mine
                    .iter()
                    .zip(&theirs)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(moved, 0, "{n} tokens, table {table}: {moved} values moved");
            }
        }
    }
}

/// Project Maya's quants (#559) are GLM-only: [`supported_glm`] takes them, [`supported`] (every
/// other model's check) refuses them as before; both take the formats they took before.
#[test]
fn maya_types_are_glm_only() {
    let check = |gu, down| {
        let ctx = Context::new(8, 0);
        let up = ctx.new_tensor(gu, &[512, 256, 4]);
        let gate = ctx.new_tensor(gu, &[512, 256, 4]);
        let down = ctx.new_tensor(down, &[256, 512, 4]);
        let e = ExpertRefs {
            up,
            gate,
            down,
            table: None,
            scale: None,
        };
        (supported(&e), supported_glm(&e))
    };
    assert_eq!(check(types::Q4_K, types::Q6_K), (true, true));
    assert_eq!(check(types::IQ2_XXS, types::IQ2_S), (true, true));
    for (gu, down) in [
        (types::IQ2_XXS, types::IQ3_XXS),
        (types::Q2_K, types::Q3_K),
        (types::IQ3_S, types::IQ4_XS),
        // Not a Maya quant: DeepSeek-V4.1-Flash's (#584), also through supported_glm only.
        (types::IQ2_XS, types::IQ2_XXS),
        (types::IQ1_M, types::IQ2_XS),
        (types::IQ1_S, types::IQ2_S),
    ] {
        assert_eq!(check(gu, down), (false, true), "{gu}/{down}");
    }
    assert_eq!(check(types::IQ4_NL, types::IQ2_S), (false, true));
    // Still not a format the kernels read.
    assert_eq!(check(types::Q4_0, types::IQ2_S), (false, false));
    // BF16 has a check of its own (`supported_bf16`), which no model written by hand asks.
    assert_eq!(check(types::BF16, types::BF16), (false, false));
}

/// BF16 experts (#1446) need the model's word and a GPU they were measured on: the shapes and the
/// permission here, on tensors without memory, which are on no GPU.
#[test]
fn bf16_experts_need_a_permission_and_a_gpu() {
    let ctx = Context::new(16, 0);
    let stack = |gu, down, n_ff: i64| ExpertRefs {
        up: ctx.new_tensor(gu, &[1024, n_ff, 4]),
        gate: ctx.new_tensor(gu, &[1024, n_ff, 4]),
        down: ctx.new_tensor(down, &[n_ff, 1024, 4]),
        table: None,
        scale: None,
    };
    let e = stack(types::BF16, types::BF16, 512);
    assert!(supported_as(&e, false, true));
    assert!(!supported_as(&e, false, false) && !supported_as(&e, true, false));
    assert!(!supported_bf16(&e));
    // 96 rows are no whole steps of 64 values for down.
    assert!(!supported_as(
        &stack(types::BF16, types::BF16, 96),
        false,
        true
    ));
    // The permission is for BF16 alone.
    assert!(!supported_as(
        &stack(types::BF16, types::F16, 512),
        false,
        true
    ));
}

/// #1430: the layers whose prompt steps run on ggml's `mul_mat_id` are the stacks the fused op
/// refuses (Qwen4-35B-A3B's shapes: the IQ4_XS layers of a UD-Q4_K_M GGUF, the IQ2_XS / IQ3_S
/// ones of a GSQ-RCO GGUF), every stack with `--moe-kernel graph`, and never an NVFP4 stack
/// (Legion's NVFP4 kernels).
#[test]
fn ggml_layers_are_the_refused_stacks() {
    let stacks = |gu, down| {
        [
            (gu, vec![2048, 512, 256]),
            (gu, vec![2048, 512, 256]),
            (down, vec![512, 2048, 256]),
        ]
    };
    let on = |gu, down, glm, graph| on_ggml(stacks(gu, down), glm, graph);
    for (gu, down) in [
        (types::Q4_K, types::Q5_K),
        (types::Q5_K, types::Q6_K),
        (types::IQ2_S, types::Q4_K),
    ] {
        assert!(!on(gu, down, false, false), "{gu}/{down}");
        assert!(on(gu, down, false, true), "{gu}/{down} --moe-kernel graph");
    }
    for (gu, down) in [
        (types::IQ4_XS, types::IQ4_XS),
        (types::IQ4_XS, types::Q5_K),
        (types::Q4_K, types::IQ4_XS),
        (types::IQ2_XS, types::IQ3_S),
        (types::IQ4_NL, types::Q8_0),
        (types::Q4_0, types::Q4_0),
        (types::BF16, types::BF16),
    ] {
        assert!(on(gu, down, false, false), "{gu}/{down}");
    }
    // NVFP4 never counts.
    assert!(!on(types::NVFP4, types::NVFP4, false, false));
    assert!(!on(types::NVFP4, types::NVFP4, false, true));
}

/// #1430: routed experts without a gate stack (NemoChonk, Nemotron-H) always count: the fused op
/// is a gated one, so their graphs call `mul_mat_id` whatever the types. Never an NVFP4 stack.
#[test]
fn gateless_layers_run_on_ggml() {
    for ty in [types::MXFP4, types::Q4_K, types::IQ4_XS, types::BF16] {
        assert!(gateless_on_ggml([ty, ty], false), "{ty}");
        assert!(!gateless_on_ggml([ty, ty], true), "{ty} own dispatch");
    }
    assert!(!gateless_on_ggml([types::NVFP4, types::NVFP4], false));

    // A NemoChonk file: every MoE layer, with and without `--moe-kernel graph`.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nc.gguf");
    crate::model::nemochonk::tiny::write(&path, 3, 4096).unwrap();
    let g = crate::gguf::GgufFile::open(&path).unwrap();
    assert_eq!(ggml_layers(&g, false, false, &[]), vec![2, 3, 5]);
    assert_eq!(ggml_layers(&g, false, true, &[]), vec![2, 3, 5]);
    assert!(ggml_layers(&g, true, false, &[]).is_empty());
}

/// #1430: GLM-5.3-Flash, GLM-5, DeepSeek-V4.1 and Kimi K3 dispatch their experts themselves,
/// with no ggml `mul_mat_id` path: `--moe-kernel graph` keeps them on the fused op, and the
/// BF16 MTP experts of GLM-5.3-Flash's NVFP4 release take Legion's BF16 expert matmul.
#[test]
fn own_expert_dispatch_never_counts() {
    for arch in ["glm5-next", "glm-dsa", "deepseek41", "kimi-k3"] {
        assert!(own_expert_dispatch(arch), "{arch}");
    }
    for arch in [
        "qwen35moe",
        "qwen4exp",
        "gemma4",
        "nemotron_h_moe",
        "nemochonk",
    ] {
        assert!(!own_expert_dispatch(arch), "{arch}");
    }
    let stacks = |gu, down| {
        [
            (gu, vec![6144, 2048, 256]),
            (gu, vec![6144, 2048, 256]),
            (down, vec![2048, 6144, 256]),
        ]
    };
    // GLM's and DeepSeek's Maya quants under --moe-kernel graph: still the fused op.
    assert!(!on_ggml(stacks(types::IQ4_XS, types::IQ3_S), true, true));
    assert!(!on_ggml(stacks(types::IQ2_XXS, types::Q4_K), true, true));
    assert!(on_ggml(stacks(types::IQ4_XS, types::IQ3_S), false, true));
    // GLM-5.3-Flash NVFP4's BF16 MTP experts: Legion's BF16 expert matmul, not ggml's.
    assert!(!on_ggml(stacks(types::BF16, types::BF16), true, false));
    assert!(on_ggml(stacks(types::BF16, types::BF16), false, false));
    // A stack none of GLM's kernels takes fails the graph build, it never reaches ggml.
    assert!(!on_ggml(stacks(types::IQ4_NL, types::IQ3_S), true, false));
}

/// NVFP4 experts reach the op only as a whole stack with its fused scalar pool, and only in CUDA
/// builds: without the pool (`--nvfp4-fused` off) or without CUDA they stay on the scaled
/// `mul_mat_id` products, since the CPU op never applies the per-expert `.scale` tensors. A
/// mixed stack, a pool on a self-describing quant, a table beside the pool and a pool of the
/// wrong shape are refused too.
#[test]
fn nvfp4_needs_cuda_and_its_pool() {
    let ctx = Context::new(64, 0);
    let (ne, nf, ns) = (512, 256, 4);
    let pool = ctx.new_tensor(types::F32, &[ns + 4, 3]);
    let short = ctx.new_tensor(types::F32, &[ns - 1, 3]);
    let two = ctx.new_tensor(types::F32, &[ns, 2]);
    let table = ctx.new_tensor(types::I32, &[ns]);
    let check = |gu, down, scale, table| {
        let refs = ExpertRefs {
            up: ctx.new_tensor(gu, &[ne, nf, ns]),
            gate: ctx.new_tensor(gu, &[ne, nf, ns]),
            down: ctx.new_tensor(down, &[nf, ne, ns]),
            table,
            scale,
        };
        (supported(&refs), supported_glm(&refs))
    };
    let cuda = cfg!(feature = "cuda");
    // The whole stack with its pool: CUDA builds only.
    assert_eq!(
        check(types::NVFP4, types::NVFP4, Some(pool), None),
        (cuda, cuda)
    );
    // No pool: refused in every build (the products keep their scalars).
    assert_eq!(
        check(types::NVFP4, types::NVFP4, None, None),
        (false, false)
    );
    for (gu, down) in [(types::NVFP4, types::Q8_0), (types::Q8_0, types::NVFP4)] {
        assert_eq!(check(gu, down, None, None), (false, false), "{gu}/{down}");
        assert_eq!(
            check(gu, down, Some(pool), None),
            (false, false),
            "{gu}/{down}"
        );
    }
    assert_eq!(
        check(types::NVFP4, types::NVFP4, Some(pool), Some(table)),
        (false, false)
    );
    assert_eq!(
        check(types::NVFP4, types::NVFP4, Some(short), None),
        (false, false)
    );
    assert_eq!(
        check(types::NVFP4, types::NVFP4, Some(two), None),
        (false, false)
    );
    // A pool beside an unscaled stack is not a stack the op knows.
    assert_eq!(
        check(types::Q4_K, types::Q6_K, Some(pool), None),
        (false, false)
    );
    assert_eq!(check(types::Q4_K, types::Q6_K, None, None), (true, true));
}

/// The fused NVFP4 arm (`--nvfp4-fused`) against separate scaled products: ggml's `mul_mat_id`
/// for up, gate and down, each times its kind's per-expert scalar (what the default path does
/// with the checkpoint's `.scale` tensors), and an f64 oracle of the same. Every kind and slot
/// has its own non-unit scalar, so a swapped kind or a wrong slot index moves the output well
/// past the bound; the router ids are already remapped into a reversed slot order between spare
/// slots whose weights are 0xFF and whose scalars are NaN, so a read of any slot the ids do not
/// name shows up as well. Decode, verify and prompt step sizes.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_nvfp4_pool_matches_scaled_products() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut backend = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    for (n_embd, n_ff, n_tok) in [
        (256, 128, 1),
        (256, 128, 5),
        (256, 128, 70),
        (512, 256, 300),
    ] {
        let (op, graph, want) = nvfp4_scaled_case(&mut backend, n_embd, n_ff, n_tok);
        let label = format!("{n_embd}x{n_ff}, {n_tok} tokens");
        assert!(
            op.iter().all(|v| v.is_finite()),
            "{label}: non-finite output"
        );
        let r = rel(&op, &want);
        let g = rel(&graph, &want);
        let og = rel(&op, &graph.iter().map(|&v| v as f64).collect::<Vec<_>>());
        eprintln!("{label}: op vs oracle {r:e}, products vs oracle {g:e}, op vs products {og:e}");
        // As `cuda_matches_oracle`; the products quantize the activations (Q8_1), so they are
        // the wiring reference at the graph path's bound.
        assert!(r < 2e-3, "{label}: op vs oracle {r:e}");
        assert!(g < 2e-2, "{label}: scaled products vs oracle {g:e}");
        assert!(og < 2e-2, "{label}: op vs scaled products {og:e}");
    }
}

/// [`cuda_nvfp4_pool_matches_scaled_products`]'s case: (op, scaled products, oracle).
#[cfg(feature = "cuda")]
fn nvfp4_scaled_case(
    backend: &mut Backend,
    n_embd: usize,
    n_ff: usize,
    n_tok: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f64>) {
    let (n_expert, n_used, spare) = (8usize, 3usize, 4usize);
    let n_slots = n_expert + spare;
    let lo = spare / 2;
    let ty = types::NVFP4;
    let poison = |(mut q, d): (Vec<u8>, Vec<f32>), slot_bytes: usize| {
        q[..lo * slot_bytes].fill(0xFF);
        q[(lo + n_expert) * slot_bytes..].fill(0xFF);
        (q, d)
    };
    let gu_slot = crate::ggml::row_size(ty, n_embd) * n_ff;
    let d_slot = crate::ggml::row_size(ty, n_ff) * n_embd;
    let (uq, ud) = poison(weights(ty, n_embd, n_ff, n_slots, 11), gu_slot);
    let (gq, gd) = poison(weights(ty, n_embd, n_ff, n_slots, 12), gu_slot);
    let (dq, dd) = poison(weights(ty, n_ff, n_embd, n_slots, 13), d_slot);
    // Expert e lives in slot slot_of[e]: reversed, between the spare slots.
    let slot_of = |e: usize| lo + n_expert - 1 - e;
    // Per-kind, per-slot scalars (kind order up, gate, down), none of them 1; NaN in the spare
    // slots, which no id names.
    let named = |s: usize| (lo..lo + n_expert).contains(&s);
    let scalar = |k: usize, s: usize| -> f32 {
        if !named(s) {
            return f32::NAN;
        }
        let s = s as f32;
        [0.5 + 0.03 * s, 1.3 + 0.04 * s, 2.1 - 0.05 * s][k]
    };
    let mut pool = Vec::with_capacity(3 * n_slots);
    for k in 0..3 {
        pool.extend((0..n_slots).map(|s| scalar(k, s)));
    }

    let wctx = Context::new(8, 0);
    let (e, f, s) = (n_embd as i64, n_ff as i64, n_slots as i64);
    let up = wctx.new_tensor(ty, &[e, f, s]);
    let gate = wctx.new_tensor(ty, &[e, f, s]);
    let down = wctx.new_tensor(ty, &[f, e, s]);
    let scale = wctx.new_tensor(types::F32, &[s, 3]);
    wctx.alloc_tensors(backend.buffer_type()).unwrap();
    up.set_bytes(&uq);
    gate.set_bytes(&gq);
    down.set_bytes(&dq);
    scale.set_f32(&pool);

    let x: Vec<f32> = noise(n_embd * n_tok, 14);
    // Distinct experts per token, as slot ids (the tiered arm remaps before the op).
    let mut ids = Vec::new();
    for t in 0..n_tok {
        let mut picked = Vec::new();
        let mut h = t as u64 * 11 + 5;
        while picked.len() < n_used {
            h = h
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let ex = (h >> 33) as usize % n_expert;
            let slot = slot_of(ex) as i32;
            if !picked.contains(&slot) {
                picked.push(slot);
            }
        }
        ids.extend(picked);
    }
    let w: Vec<f32> = noise(n_used * n_tok, 15)
        .iter()
        .map(|v| v.abs() + 0.1)
        .collect();
    // Each pair's scalar per kind, for the separate products.
    let pair_scale =
        |k: usize| -> Vec<f32> { ids.iter().map(|&s| scalar(k, s as usize)).collect() };

    let ctx = Context::new(64, 64);
    let (nt, nu) = (n_tok as i64, n_used as i64);
    let xt = ctx.new_tensor(types::F32, &[e, nt]).as_input();
    let idt = ctx.new_tensor(types::I32, &[nu, nt]).as_input();
    let wt = ctx.new_tensor(types::F32, &[nu, nt]).as_input();
    let sk: Vec<_> = (0..3)
        .map(|_| ctx.new_tensor(types::F32, &[1, nu, nt]).as_input())
        .collect();
    let refs = ExpertRefs {
        up,
        gate,
        down,
        table: None,
        scale: Some(scale),
    };
    assert!(supported(&refs), "the fused arm refused the scaled stack");
    let op = moe_ffn(&ctx, xt, idt, wt, refs, PairOut::F32).as_output();
    let x3 = ctx.reshape_3d(xt, e, 1, nt);
    // Q8 activations: by default CUDA's NVFP4 MMQ on Blackwell quantizes them to FP4 (W4A4)
    // at prompt step sizes, which puts the reference itself ~15% off the oracle.
    let mm = |w, a| {
        let t = ctx.mul_mat_id(w, a, idt);
        ctx.prec_set_src(t, ffi::ggml_prec_GGML_PREC_Q8, 1);
        t
    };
    let products = {
        let u = ctx.mul(mm(up, x3), sk[0]);
        let g = ctx.mul(mm(gate, x3), sk[1]);
        let act = ctx.mul(ctx.silu(g), u);
        let ex = ctx.mul(ctx.mul(mm(down, act), sk[2]), ctx.reshape_3d(wt, 1, nu, nt));
        let nb = ex.nb();
        let mut out = ctx.view_2d(ex, [e, nt], nb[2], 0);
        for j in 1..n_used {
            out = ctx.add(out, ctx.view_2d(ex, [e, nt], nb[2], j * nb[1]));
        }
        ctx.cont(out).as_output()
    };
    let mut graph = ctx.new_graph(64);
    graph.expand(op);
    graph.expand(products);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    xt.set_f32(&x);
    idt.set_i32(&ids);
    wt.set_f32(&w);
    for (k, t) in sk.iter().enumerate() {
        t.set_f32(&pair_scale(k));
    }
    backend.compute(&graph).unwrap();

    // f64 oracle on the dequantized weights, each product times its kind's scalar.
    let mut want = vec![0f64; n_embd * n_tok];
    let (ue, de) = (n_embd * n_ff, n_ff * n_embd);
    for t in 0..n_tok {
        let xr = &x[t * n_embd..(t + 1) * n_embd];
        for j in 0..n_used {
            let slot = ids[t * n_used + j] as usize;
            let [su, sg, sd] = [0, 1, 2].map(|k| scalar(k, slot) as f64);
            let wgt = w[t * n_used + j] as f64;
            let h: Vec<f64> = (0..n_ff)
                .map(|r| {
                    let row = |d: &[f32]| -> f64 {
                        let base = slot * ue + r * n_embd;
                        (0..n_embd).map(|i| d[base + i] as f64 * xr[i] as f64).sum()
                    };
                    let (g, u) = (sg * row(&gd), su * row(&ud));
                    g / (1.0 + (-g).exp()) * u
                })
                .collect();
            for r in 0..n_embd {
                let base = slot * de + r * n_ff;
                let y: f64 = (0..n_ff).map(|i| dd[base + i] as f64 * h[i]).sum();
                want[t * n_embd + r] += wgt * sd * y;
            }
        }
    }
    (op.to_f32(), products.to_f32(), want)
}

/// The fragment GEMMs' block-row cap: decode and verify steps of Qwen3.8-Flash-Next's 512
/// experts (10 used) get it where the uncapped grid is larger; prefill keeps one row per tile.
#[cfg(feature = "cuda")]
#[test]
fn frag_ycap_policy() {
    let cap = |rows: i64| {
        let pairs = rows * 10;
        cuda::frag_ycap(pairs, 512, pairs / TILE_PAIRS + pairs.min(512))
    };
    // 1 row (+ 8 drafts): 91 tiles at most, under the cap
    assert_eq!(cap(9), 0);
    // C=4 and C=16 verify steps (36 and 144 rows)
    assert_eq!(cap(36), 256 + 5);
    assert_eq!(cap(144), 256 + 22);
    // prefill: at least four pairs per expert
    assert_eq!(cap(205), 0);
    assert_eq!(cap(8192), 0);
}

/// 16-bit pair rows take half of the scratch's last part: the other parts' offsets stay, the
/// rows fit, and F32 keeps the whole scratch.
#[test]
fn pair_rows_16_bit_halve_d() {
    for n in [64, 4095, 32768] {
        let s = Scratch::new(512, 10, 2560, 640, n);
        let pairs = n as usize * 10;
        assert_eq!(s.bytes(PairOut::F32), s.total);
        for p in [PairOut::F16, PairOut::Bf16] {
            let b = s.bytes(p);
            assert!(b >= s.d + 2 * pairs * 2560, "{n} tokens: rows fit");
            assert!(
                b - s.d <= (s.total - s.d) / 2 + 256,
                "{n} tokens: half of d"
            );
            assert_eq!(b % 256, 0);
        }
    }
}

/// Steps of [`SPLIT_SUM_TOKENS`] or more (#37): the sum a [`MOE_FFN_SUM`] node over the op's
/// node (marked) and what the sum reads besides; fewer tokens keep the view. The helpers that
/// mark the op find its node either way.
#[test]
fn big_steps_sum_in_a_node_of_their_own() {
    // The flag stays put from the read below through the split assert.
    let _lock = down_sum_lock();
    let ctx = Context::new(64, 0);
    let (e, f, s) = (256, 128, 8);
    let raw = |ts: Vec<Tensor<'_>>| ts.iter().map(|t| t.raw()).collect::<Vec<_>>();
    for n in [SPLIT_SUM_TOKENS - 1, SPLIT_SUM_TOKENS] {
        let x = ctx.new_tensor(types::F32, &[e, n]);
        let ids = ctx.new_tensor(types::I32, &[2, n]);
        let w = ctx.new_tensor(types::F32, &[2, n]);
        let table = ctx.new_tensor(types::I32, &[16]);
        let (sh, g) = (
            ctx.new_tensor(types::F32, &[e, n]),
            ctx.new_tensor(types::F32, &[1, n]),
        );
        let refs = ExpertRefs {
            up: ctx.new_tensor(types::Q8_0, &[e, f, s]),
            gate: ctx.new_tensor(types::Q8_0, &[e, f, s]),
            down: ctx.new_tensor(types::Q8_0, &[f, e, s]),
            table: Some(table),
            scale: None,
        };
        // (--moe-down-sum, which another test turns on for a while, keeps the view)
        let summing = down_sum();
        let out = moe_ffn_shexp(&ctx, x, ids, w, refs, PairOut::F32, Some(Shexp { sh, g }));
        let out = clamp(out, 7.0);
        assert_eq!(out.ne(), [e, n, 1, 1]);
        // SAFETY: a fresh moe_ffn result.
        let node = unsafe { op_node(out) };
        assert!(!node.is_null());
        // SAFETY: the op's fresh node.
        let p = unsafe { (*node).op_params };
        assert_eq!(p[P_CLAMP], 7.0f32.to_bits() as i32);
        let split = p[P_SHEXP] & SUM_SPLIT != 0;
        assert_eq!(p[P_SHEXP] & SHEXP_ADDED, SHEXP_ADDED);
        if n < SPLIT_SUM_TOKENS {
            assert!(!split && deferrable(out));
            continue;
        }
        if !summing && !down_sum() && !crate::model::qwen4::hc_fuse() {
            assert!(split);
        }
        assert_eq!(!split, deferrable(out));
        if split {
            assert_eq!(out.nb()[1], e as usize * 4);
            assert_eq!(out.srcs()[0].raw(), node);
            assert_eq!(raw(out.srcs()[1..].to_vec()), raw(vec![ids, table, sh, g]));
        }
    }
}

/// The low-bit types `--moe-low-bit` opens to every model (#1431), each as gate/up and as down
/// where the rows hold whole blocks, at the experts' real sizes: Qwen3.8-Flash-Next's 2560 x 640
/// (10 a token) and Qwen4-35B-A3B's 2048 x 512 (8 a token). Steps from one token to the GB10's
/// 16,384-token prompt step, unevenly routed ([`Case::distinct`]).
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_low_bit_types_match_oracle() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut backend = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    let flash_next = [
        (types::IQ1_S, types::IQ4_NL),
        (types::IQ2_S, types::IQ4_NL),
        (types::IQ2_XS, types::IQ4_NL),
        (types::IQ3_XXS, types::IQ4_NL),
        (types::IQ3_S, types::IQ4_NL),
        (types::IQ4_XS, types::IQ4_NL),
        (types::IQ3_XXS, types::Q2_0),
        (types::IQ4_NL, types::Q2_0),
    ];
    let a3b = [
        (types::IQ2_XS, types::IQ3_S),
        (types::IQ1_S, types::IQ3_XXS),
        (types::IQ3_XXS, types::IQ2_XS),
        (types::IQ3_S, types::IQ4_XS),
        (types::IQ4_XS, types::IQ1_S),
        (types::Q2_K, types::Q3_K),
        (types::Q3_K, types::Q2_K),
    ];
    let mut worst = 0f64;
    for (n_embd, n_ff, n_used, pairs) in
        [(2560, 640, 10, &flash_next[..]), (2048, 512, 8, &a3b[..])]
    {
        for &(gu, down) in pairs {
            for n_tok in [1usize, 16, 100, 16384] {
                let c = Case {
                    gu,
                    down,
                    n_embd,
                    n_ff,
                    n_expert: 24,
                    n_used,
                    n_tok,
                    spare: 2,
                    distinct: 100,
                    ..cases().remove(0)
                };
                let buft = backend.buffer_type();
                let (op, graph, want) = run(&c, &mut backend, buft);
                let (r, g) = (rel(&op, &want), rel(&graph, &want));
                println!(
                    "{n_embd} x {n_ff}, types {gu}/{down}, {n_tok} tokens: op {r:.1e}, ggml {g:.1e}"
                );
                assert!(op.iter().all(|v| v.is_finite()) && r < 2e-3, "{r:e}");
                worst = worst.max(r);
            }
        }
    }
    println!("worst {worst:.1e}");
}

/// `x` as a matvec with Q8_1 activations sees it (`quantize_q8_1`): blocks of 32 values in 8 bits,
/// each block's scale held in F16.
#[cfg(feature = "cuda")]
fn as_q8_1(x: &[f32]) -> Vec<f32> {
    use crate::cpu::gpu_exact::{f16_to_f32, f32_to_f16};
    x.chunks(32)
        .flat_map(|b| {
            let d = b.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
            let held = f16_to_f32(f32_to_f16(d));
            b.iter().map(move |&v| {
                if d == 0.0 {
                    0.0
                } else {
                    (v / d).round() * held
                }
            })
        })
        .collect()
}

/// What the GPU kernels add to all 32 weights of an IQ1_S group, per group: `scale * (±0.125 - 1)`,
/// their codes being 0 to 2 for -1 to 1. Empty for the other types, which have no such shift.
#[cfg(feature = "cuda")]
fn iq1_s_shifts(ty: ffi::ggml_type, q: &[u8]) -> Vec<f64> {
    if ty != types::IQ1_S {
        return Vec::new();
    }
    let u16_at = |b: &[u8], i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
    q.chunks(50)
        .flat_map(|b| {
            let d = crate::cpu::gpu_exact::f16_to_f32(u16_at(b, 0)) as f64;
            (0..8).map(move |g| {
                let h = u16_at(b, 34 + 2 * g);
                let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
                d * (2 * ((h >> 12) & 7) + 1) as f64 * (0.125 * sign - 1.0)
            })
        })
        .collect()
}

/// `silu(gate_e x_t) * (up_e x_t)` in f64, `[n_ff, n_used, n_tok]`, of gate and up (dequantized
/// weights, [`iq1_s_shifts`]) and the activations `x` read as `xq`. The shifts multiply the sums
/// of `x` itself: a Q8_1 block keeps the sum of its values from before the rounding.
#[cfg(feature = "cuda")]
fn glu_oracle(
    gate: (&[f32], &[f64]),
    up: (&[f32], &[f64]),
    x: &[f32],
    xq: &[f32],
    picks: &[i32],
    n_embd: usize,
) -> Vec<f64> {
    let n_tok = x.len() / n_embd;
    let (n_used, slot) = (picks.len() / n_tok, gate.0.len() / 24);
    // Per 32 values: what the rounding took from the sum.
    let lost: Vec<f64> = x
        .chunks(32)
        .zip(xq.chunks(32))
        .map(|(x, q)| x.iter().zip(q).map(|(&x, &q)| x as f64 - q as f64).sum())
        .collect();
    let token = |t: usize| -> Vec<f64> {
        let xt = &xq[t * n_embd..][..n_embd];
        let lost = &lost[t * n_embd / 32..][..n_embd / 32];
        let pairs = picks[t * n_used..][..n_used].iter();
        pairs
            .flat_map(|&e| {
                let at = e as usize * slot;
                let rows = |(w, shift): (&[f32], &[f64])| -> Vec<f64> {
                    let row = |i: usize| -> f64 {
                        let w = w[at + i * n_embd..][..n_embd].iter();
                        let sum: f64 = w.zip(xt).map(|(&w, &x)| w as f64 * x as f64).sum();
                        let shift = shift.iter().skip((at + i * n_embd) / 32);
                        sum + shift.zip(lost).map(|(s, l)| s * l).sum::<f64>()
                    };
                    (0..slot / n_embd).map(row).collect()
                };
                let (g, u) = (rows(gate), rows(up));
                g.into_iter()
                    .zip(u)
                    .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                    .collect::<Vec<f64>>()
            })
            .collect()
    };
    let part = n_tok.div_ceil(16);
    let mut out = vec![Vec::new(); n_tok];
    std::thread::scope(|s| {
        for (i, chunk) in out.chunks_mut(part).enumerate() {
            let token = &token;
            s.spawn(move || {
                for (j, o) in chunk.iter_mut().enumerate() {
                    *o = token(i * part + j);
                }
            });
        }
    });
    out.concat()
}

/// Gate and up of the 9 to 64 token steps [`few_tokens`] takes (#1431), for its types at both
/// models' experts, against an f64 oracle of the same weights and Q8_1 activations. ggml's
/// `mul_mat_id` runs beside it and is printed only: it rounds the activations to 8 bits as well
/// in its MMQ, but a V100 leaves MMQ at 64 tokens for FP16 GEMMs that don't, so there the two
/// differ by that rounding (6e-3 for IQ1_S, #1492) with both right.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_low_bit_types_few_tokens_match_oracle() {
    use crate::ggml::{DeviceKind, device_by_kind};
    use crate::model::core::expert_mv;
    expert_mv::set_enabled(true);
    let mut backend = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    let mut worst = 0f64;
    for (n_embd, n_ff, n_used) in [(2560usize, 640usize, 10usize), (2048, 512, 8)] {
        for ty in [
            types::IQ1_S,
            types::IQ2_XXS,
            types::IQ2_XS,
            types::IQ2_S,
            types::IQ3_XXS,
            types::IQ3_S,
        ] {
            let (e, f) = (n_embd as i64, n_ff as i64);
            let wctx = Context::new(4, 0);
            let up = wctx.new_tensor(ty, &[e, f, 24]);
            let gate = wctx.new_tensor(ty, &[e, f, 24]);
            wctx.alloc_tensors(backend.buffer_type()).unwrap();
            let (uq, ud) = weights(ty, n_embd, n_ff, 24, 1);
            let (gq, gd) = weights(ty, n_embd, n_ff, 24, 2);
            let (us, gs) = (iq1_s_shifts(ty, &uq), iq1_s_shifts(ty, &gq));
            up.set_bytes(&uq);
            gate.set_bytes(&gq);
            for n_tok in [9usize, 16, 32, FEW_MAX_TOKENS as usize] {
                let ctx = Context::new(64, 64);
                let input = |t, ne: &[i64]| ctx.new_tensor(t, ne).as_input().as_output();
                let x = input(types::F32, &[e, 1, n_tok as i64]);
                let ids = input(types::I32, &[n_used as i64, n_tok as i64]);
                assert!(expert_mv::glu_fits_ds41_up_to(
                    gate,
                    up,
                    x,
                    ids,
                    FEW_MAX_TOKENS
                ));
                let few = expert_mv::glu_tiered(&ctx, gate, up, x, ids, 0).as_output();
                let g = ctx.silu(ctx.mul_mat_id(gate, x, ids));
                let ggml = ctx.mul(g, ctx.mul_mat_id(up, x, ids)).as_output();
                let mut graph = ctx.new_graph(64);
                graph.expand(few);
                graph.expand(ggml);
                ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
                    .unwrap();
                let xv = noise(n_embd * n_tok, 4);
                x.set_f32(&xv);
                // Every token picks expert 0, the rest go round.
                let picks: Vec<i32> = (0..n_tok)
                    .flat_map(|t| {
                        (0..n_used).map(move |j| {
                            if j == 0 {
                                0
                            } else {
                                1 + ((t * 5 + j) % 23) as i32
                            }
                        })
                    })
                    .collect();
                ids.set_i32(&picks);
                backend.compute(&graph).unwrap();
                let (a, b) = (few.to_f32(), ggml.to_f32());
                let oracle =
                    |xq: &[f32]| glu_oracle((&gd, &gs), (&ud, &us), &xv, xq, &picks, n_embd);
                let (q8, exact) = (oracle(&as_q8_1(&xv)), oracle(&xv));
                let r = rel(&a, &q8);
                // ggml's rows of the expert every token picks: the one with a row per token.
                let (first, first_exact): (Vec<f32>, Vec<f64>) = b
                    .iter()
                    .zip(&exact)
                    .enumerate()
                    .filter(|(i, _)| i / n_ff % n_used == 0)
                    .map(|(_, (&b, &e))| (b, e))
                    .unzip();
                println!(
                    "few {n_embd} type {ty}, {n_tok} tokens: {r:.1e} (exact activations {:.1e}); \
                     ggml {:.1e} (exact activations {:.1e}, expert 0 {:.1e})",
                    rel(&a, &exact),
                    rel(&b, &q8),
                    rel(&b, &exact),
                    rel(&first, &first_exact)
                );
                assert!(a.iter().all(|v| v.is_finite()));
                worst = worst.max(r);
            }
        }
    }
    assert!(worst < 2e-3, "{worst:e}");
}

/// Where `--moe-low-bit`'s types leave ggml (#1431): the later limit of gate/up and down decides, and the
/// types the op always took have no floor of their own.
#[test]
fn low_bit_stacks_have_their_own_floor() {
    let floor = |gu, down| {
        let ctx = Context::new(4, 0);
        let up = ctx.new_tensor(gu, &[2560, 512, 4]);
        let gate = ctx.new_tensor(gu, &[2560, 512, 4]);
        let down = ctx.new_tensor(down, &[512, 2560, 4]);
        let e = ExpertRefs {
            up,
            gate,
            down,
            table: None,
            scale: None,
        };
        // Off, no stack takes the few-token matmul.
        assert!(!few_tokens(&e, 16));
        min_tokens(&e)
    };
    assert_eq!(floor(types::Q4_K, types::Q5_1), 0);
    assert_eq!(floor(types::IQ2_S, types::IQ4_NL), 0);
    assert_eq!(floor(types::IQ3_S, types::IQ4_NL), 128);
    assert_eq!(floor(types::IQ2_S, types::IQ3_XXS), 128);
    assert_eq!(floor(types::IQ3_S, types::IQ4_XS), 128);
    assert_eq!(floor(types::IQ4_XS, types::IQ4_NL), 1024);
    assert_eq!(floor(types::IQ4_NL, types::IQ4_NL), 1024);
    assert_eq!(floor(types::Q2_K, types::Q3_K), 128);
    assert_eq!(floor(types::Q3_K, types::Q3_K), 4096);
}

/// The limits go by the compute capability of the GPU that holds the experts (#1431): an L40S's
/// (8.9) are its own, every other GPU has the GB10's.
#[test]
fn low_bit_limits_go_by_compute_capability() {
    let ada = |gu, down| min_tokens_on(Some((8, 9)), gu, down);
    let gb10 = |gu, down| min_tokens_on(Some((12, 1)), gu, down);
    for (gu, down, on_ada, on_gb10) in [
        (types::Q4_K, types::Q5_1, 0, 0),
        (types::IQ2_S, types::IQ4_NL, 0, 0),
        (types::IQ2_S, types::IQ3_XXS, 0, 128),
        (types::IQ2_XS, types::IQ2_S, 96, 0),
        (types::IQ1_S, types::IQ2_XXS, 192, 128),
        (types::IQ3_XXS, types::IQ3_S, 256, 128),
        (types::IQ3_S, types::IQ4_NL, 256, 128),
        (types::IQ4_XS, types::Q4_K, 1536, 1024),
        (types::IQ4_NL, types::IQ4_NL, 4096, 1024),
        (types::Q2_K, types::Q3_K, 192, 128),
        (types::Q2_K, types::Q2_K, 0, 128),
        (types::Q3_K, types::Q3_K, i64::MAX, 4096),
        (types::BF16, types::BF16, 192, 192),
        (types::Q4_K, types::BF16, 192, 192),
    ] {
        assert_eq!(ada(gu, down), on_ada, "types {gu}/{down} on 8.9");
        assert_eq!(gb10(gu, down), on_gb10, "types {gu}/{down} on 12.1");
        for cc in [
            None,
            Some((7, 0)),
            Some((8, 0)),
            Some((8, 6)),
            Some((9, 0)),
            Some((12, 0)),
        ] {
            assert_eq!(
                min_tokens_on(cc, gu, down),
                on_gb10,
                "{gu}/{down} on {cc:?}"
            );
        }
    }
    // What keeps the cap on ggml's steps (#1430): Q3_K gate and up where one of the GPUs is an 8.9.
    let (ada, gb10) = (Some((8, 9)), Some((12, 1)));
    assert!(never_fused(&[ada], types::Q3_K, types::Q3_K));
    assert!(never_fused(&[gb10, ada], types::Q3_K, types::Q4_K));
    assert!(!never_fused(&[gb10, None], types::Q3_K, types::Q3_K));
    assert!(!never_fused(&[ada], types::Q2_K, types::Q3_K));
    assert!(!never_fused(&[ada], types::IQ4_NL, types::IQ4_NL));
    assert!(!never_fused(&[], types::Q3_K, types::Q3_K));
    for (cc, max) in [
        (Some((8, 9)), 64),
        (Some((12, 0)), 32),
        (Some((12, 1)), 32),
        (Some((8, 0)), 0),
        (Some((7, 0)), 0),
        (None, 0),
    ] {
        assert_eq!(few_max_on(cc), max, "{cc:?}");
    }
}

/// Times a step's routed experts in GPU memory for the low-bit types of real GGUFs: ggml's three
/// `mul_mat_id`s, gate and up on Legion's few-token matmul ([`crate::model::core::expert_mv`])
/// with ggml's down, and the fused op. Every graph holds `REPS` steps with their own routing, so
/// that the experts come from memory, not from the cache; the kernels take turns and the median
/// round counts.
#[cfg(feature = "cuda")]
fn low_bit_sweep(shape: [usize; 4], pairs: &[(ffi::ggml_type, ffi::ggml_type)]) {
    use crate::ggml::{DeviceKind, device_by_kind};
    use crate::model::core::expert_mv;
    const REPS: usize = 8;
    const ROUNDS: usize = 5;
    expert_mv::set_enabled(true);
    let mut backend = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    let [n_embd, n_ff, n_expert, n_used] = shape;
    let (e, f, s) = (n_embd as i64, n_ff as i64, n_expert as i64);
    println!("gate/up down routing tokens: us of ggml, few-token gate+up with ggml down, fused op");
    for &(gu_ty, down_ty) in pairs {
        let wctx = Context::new(8, 0);
        let up = wctx.new_tensor(gu_ty, &[e, f, s]);
        let gate = wctx.new_tensor(gu_ty, &[e, f, s]);
        let down = wctx.new_tensor(down_ty, &[f, e, s]);
        wctx.alloc_tensors(backend.buffer_type()).unwrap();
        for (i, (t, k)) in [(up, n_embd), (gate, n_embd), (down, n_ff)]
            .into_iter()
            .enumerate()
        {
            // Four experts over and over: the timing does not depend on the values.
            let (q, _) = weights(t.ty(), k, n_embd * n_ff / k, 4, 11 + i as u64);
            t.set_bytes(&q.repeat(n_expert / 4));
        }
        let refs = ExpertRefs {
            up,
            gate,
            down,
            table: None,
            scale: None,
        };
        for skewed in [false, true] {
            for n_tok in [8usize, 12, 16, 24, 32, 64, 128, 256, 512, 1024, 4096] {
                let n = n_tok as i64;
                let ctx = Context::new(64 * REPS, 4 * 32 * REPS);
                let (mut fill, mut ggml, mut few, mut fused) = (vec![], vec![], vec![], vec![]);
                let input = |ty, ne: &[i64]| ctx.new_tensor(ty, ne).as_input().as_output();
                for _ in 0..REPS {
                    let x = input(types::F32, &[e, n]);
                    let ids = input(types::I32, &[n_used as i64, n]);
                    let wt = input(types::F32, &[n_used as i64, n]);
                    fill.push((x, ids, wt));
                    let x3 = ctx.reshape_3d(x, e, 1, n);
                    let u = ctx.mul_mat_id(up, x3, ids);
                    let g = ctx.silu(ctx.mul_mat_id(gate, x3, ids));
                    ggml.push(ctx.mul_mat_id(down, ctx.mul(g, u), ids).as_output());
                    if expert_mv::glu_fits_ds41_up_to(gate, up, x3, ids, 64) {
                        let act = expert_mv::glu_tiered(&ctx, gate, up, x3, ids, 0);
                        few.push(ctx.mul_mat_id(down, act, ids).as_output());
                    }
                    fused.push(moe_ffn(&ctx, x, ids, wt, refs, PairOut::F32).as_output());
                }
                fn graph_of<'a>(ctx: &'a Context, nodes: &[Tensor<'a>]) -> crate::ggml::Graph<'a> {
                    let mut g = ctx.new_graph(32 * REPS);
                    for n in nodes {
                        g.expand(*n);
                    }
                    g
                }
                let every: Vec<_> = [&ggml[..], &few, &fused].concat();
                let all = graph_of(&ctx, &every);
                ctx.alloc_graph(&all, ComputeAllocator::new(backend.buffer_type()))
                    .unwrap();
                for (r, (x, ids, wt)) in fill.iter().enumerate() {
                    x.set_f32(&noise(n_embd * n_tok, 4 + r as u64));
                    wt.set_f32(&vec![0.1; n_used * n_tok]);
                    let u = noise(n_used * n_tok, 77 + r as u64);
                    let mut picks: Vec<i32> = Vec::with_capacity(u.len());
                    for t in 0..n_tok {
                        for j in 0..n_used {
                            let v = (u[t * n_used + j] + 1.0) * 0.5;
                            let v = if skewed { v * v * v } else { v };
                            let mut ex = (v * n_expert as f32) as i32;
                            while ex >= n_expert as i32 || picks[t * n_used..].contains(&ex) {
                                ex = (ex + 1) % n_expert as i32;
                            }
                            picks.push(ex);
                        }
                    }
                    ids.set_i32(&picks);
                }
                // (A graph's nodes live in the context: each is made once.)
                let sets =
                    [&ggml, &few, &fused].map(|n| (!n.is_empty()).then(|| graph_of(&ctx, n)));
                let mut us = [const { Vec::new() }; 3];
                for round in 0..=ROUNDS {
                    for (graph, us) in sets.iter().zip(&mut us) {
                        let Some(g) = graph else {
                            continue;
                        };
                        let t0 = std::time::Instant::now();
                        backend.compute(g).unwrap();
                        // The first round warms up. Idle as long as it ran: a sweep would
                        // otherwise heat a small box up for minutes.
                        let ran = t0.elapsed();
                        std::thread::sleep(ran);
                        if round > 0 {
                            us.push(ran.as_secs_f64() * 1e6 / REPS as f64);
                        }
                    }
                }
                let us = us.map(|mut v| {
                    v.sort_by(f64::total_cmp);
                    v.get(ROUNDS / 2)
                        .map_or("-".to_string(), |v| format!("{v:.0}"))
                });
                let routing = if skewed { "skewed" } else { "uniform" };
                println!(
                    "{gu_ty} {down_ty} {routing} {n_tok}: {} {} {}",
                    us[0], us[1], us[2]
                );
            }
        }
    }
}

/// [`low_bit_sweep`] at Qwen3.8-Flash-Next's experts.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU; timing"]
fn cuda_low_bit_speed_flash_next() {
    low_bit_sweep(
        [2560, 640, 512, 10],
        &[
            (types::IQ2_S, types::IQ4_NL),
            (types::IQ3_XXS, types::IQ4_NL),
            (types::IQ3_S, types::IQ4_NL),
            (types::IQ4_XS, types::IQ4_NL),
            (types::IQ3_XXS, types::Q2_0),
            (types::IQ3_S, types::Q2_0),
            (types::IQ2_S, types::Q2_0),
            (types::IQ2_XXS, types::Q2_0),
        ],
    );
}

/// [`low_bit_sweep`] with BF16 experts at Granite-3.1-1B-A400M's and Qwen4-35B-A3B's shapes.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU; timing"]
fn cuda_bf16_speed() {
    low_bit_sweep([1024, 512, 32, 8], &[(types::BF16, types::BF16)]);
    low_bit_sweep([2048, 512, 128, 8], &[(types::BF16, types::BF16)]);
}

/// [`low_bit_sweep`] at Qwen4-35B-A3B's.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU; timing"]
fn cuda_low_bit_speed_a3b() {
    low_bit_sweep(
        [2048, 512, 256, 8],
        &[
            (types::IQ1_S, types::IQ3_XXS),
            (types::IQ2_XS, types::IQ3_S),
            (types::IQ2_XS, types::IQ2_XS),
            (types::IQ3_XXS, types::IQ3_S),
            (types::IQ3_S, types::IQ4_XS),
            (types::IQ4_XS, types::IQ4_XS),
            (types::IQ4_NL, types::IQ4_NL),
            (types::Q4_K, types::IQ4_XS),
            (types::Q2_K, types::Q3_K),
            (types::Q3_K, types::Q3_K),
        ],
    );
}
