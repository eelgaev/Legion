use super::*;
use crate::ggml::Backend;

#[test]
fn every_nth_layer_is_global() {
    let swa = swa_layers(8, 4);
    assert_eq!(
        swa,
        [true, true, true, false, true, true, true, false].to_vec()
    );
    assert!(swa_layers(3, 0).iter().all(|&s| s));
    assert!(swa_layers(3, 1).iter().all(|&s| !s));
}

#[test]
fn parses_the_tiny_model() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    tiny::write(&path, 3).unwrap();
    let gguf = GgufFile::open(&path).unwrap();
    let hp = Hparams::from_gguf(&gguf).unwrap();
    assert_eq!(hp.arch.name(), ARCH);
    let p = params(&hp).unwrap();
    assert_eq!(p.swa, swa_layers(tiny::N_LAYER, tiny::PATTERN as usize));
    assert_eq!(p.window, tiny::WINDOW as usize);
    assert_eq!(p.logit_scale, tiny::LOGIT_SCALE);
    assert_eq!(p.softcap, tiny::SOFTCAP);
    assert_eq!(p.rope_base_swa, tiny::ROPE_BASE);
    assert_eq!(hp.head_dim, tiny::HEAD);
    assert_eq!(hp.n_head_kv, tiny::N_HEAD_KV);
    assert_eq!(hp.n_vocab, tiny::n_vocab());
    assert!(hp.arch.sliding_layer(&hp, 0));
    assert!(!hp.arch.sliding_layer(&hp, 3));
}

/// The tiny model's forward pass in plain Rust (f64), from the weights as written: logits for
/// every position of `tokens`, `[n][n_vocab]`.
fn reference(seed: u64, tokens: &[u32]) -> Vec<f32> {
    use std::collections::HashMap;
    let w: HashMap<String, Vec<f64>> = tiny::tensors(seed)
        .into_iter()
        .map(|(n, _, v)| (n, v.into_iter().map(f64::from).collect()))
        .collect();
    let (e, nh, nkv, d, nff) = (
        tiny::E as usize,
        tiny::N_HEAD as usize,
        tiny::N_HEAD_KV as usize,
        tiny::HEAD as usize,
        tiny::N_FF as usize,
    );
    let nv = tiny::n_vocab() as usize;
    let eps = f64::from(tiny::RMS_EPS);
    let rms = |x: &[f64], eps: f64, wt: Option<&[f64]>| -> Vec<f64> {
        let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
        let s = 1.0 / (ms + eps).sqrt();
        x.iter()
            .enumerate()
            .map(|(i, v)| v * s * wt.map_or(1.0, |w| w[i]))
            .collect()
    };
    // `W [n_in, n_out] @ x`.
    let mv = |wt: &[f64], x: &[f64]| -> Vec<f64> {
        let n_in = x.len();
        wt.chunks(n_in)
            .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    };
    let lw = |il: usize, n: &str| w[&format!("blk.{il}.{n}")].as_slice();
    let rope = |x: &mut [f64], p: usize| {
        for i in 0..d / 2 {
            let theta = p as f64 * f64::from(tiny::ROPE_BASE).powf(-2.0 * i as f64 / d as f64);
            let (s, c) = theta.sin_cos();
            let (a, b) = (x[2 * i], x[2 * i + 1]);
            x[2 * i] = a * c - b * s;
            x[2 * i + 1] = a * s + b * c;
        }
    };
    let swa = swa_layers(tiny::N_LAYER, tiny::PATTERN as usize);
    let window = tiny::WINDOW as usize;
    let n = tokens.len();
    let mut xs: Vec<Vec<f64>> = tokens
        .iter()
        .map(|&t| {
            let t = t as usize;
            rms(&w["token_embd.weight"][t * e..(t + 1) * e], eps, None)
        })
        .collect();
    for (il, &swa) in swa.iter().enumerate() {
        // Per position: normed input, queries (per head), keys and values (per kv head).
        let mut qs = Vec::new();
        let mut ks = Vec::new();
        let mut vs = Vec::new();
        let mut gates = Vec::new();
        for (p, x) in xs.iter().enumerate() {
            let h = rms(x, eps, Some(lw(il, "attn_norm.weight")));
            let mut q = mv(lw(il, "attn_q.weight"), &h);
            let mut k = mv(lw(il, "attn_k.weight"), &h);
            let v = mv(lw(il, "attn_v.weight"), &h);
            for (t, nw) in [
                (&mut q, "attn_q_norm.weight"),
                (&mut k, "attn_k_norm.weight"),
            ] {
                for head in t.chunks_mut(d) {
                    let normed = rms(head, eps, Some(lw(il, nw)));
                    head.copy_from_slice(&normed);
                    if swa {
                        rope(head, p);
                    }
                }
            }
            gates.push(mv(lw(il, "attn_gate.weight"), &h));
            qs.push(q);
            ks.push(k);
            vs.push(v);
        }
        let scale = 1.0 / (d as f64).sqrt();
        for p in 0..n {
            let lo = if swa {
                (p + 1).saturating_sub(window)
            } else {
                0
            };
            let mut o = vec![0.0; nh * d];
            for hd in 0..nh {
                let kh = hd / (nh / nkv);
                let q = &qs[p][hd * d..(hd + 1) * d];
                let s: Vec<f64> = (lo..=p)
                    .map(|j| {
                        let k = &ks[j][kh * d..(kh + 1) * d];
                        scale * q.iter().zip(k).map(|(a, b)| a * b).sum::<f64>()
                    })
                    .collect();
                let m = s.iter().cloned().fold(f64::MIN, f64::max);
                let ex: Vec<f64> = s.iter().map(|v| (v - m).exp()).collect();
                let z: f64 = ex.iter().sum();
                for (j, a) in (lo..=p).zip(&ex) {
                    let v = &vs[j][kh * d..(kh + 1) * d];
                    for (oi, vi) in o[hd * d..(hd + 1) * d].iter_mut().zip(v) {
                        *oi += a / z * vi;
                    }
                }
            }
            for (oi, g) in o.iter_mut().zip(&gates[p]) {
                *oi *= 1.0 / (1.0 + (-g).exp());
            }
            let o = mv(lw(il, "attn_output.weight"), &o);
            let o = rms(&o, 1e-8, Some(lw(il, "post_attention_norm.weight")));
            let inp: Vec<f64> = o.iter().zip(&xs[p]).map(|(a, b)| a + b).collect();
            let h = rms(&inp, eps, Some(lw(il, "ffn_norm.weight")));
            let g = mv(lw(il, "ffn_gate.weight"), &h);
            let u = mv(lw(il, "ffn_up.weight"), &h);
            let a: Vec<f64> = g
                .iter()
                .zip(&u)
                .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                .collect();
            assert_eq!(a.len(), nff);
            let f = mv(lw(il, "ffn_down.weight"), &a);
            let f = rms(&f, 1e-8, Some(lw(il, "post_ffw_norm.weight")));
            xs[p] = f.iter().zip(&inp).map(|(a, b)| a + b).collect();
        }
    }
    let c = f64::from(tiny::SOFTCAP);
    let mut out = Vec::with_capacity(n * nv);
    for x in &xs {
        let h = rms(x, eps, Some(&w["output_norm.weight"]));
        for l in mv(&w["output.weight"], &h) {
            let l = l * f64::from(tiny::LOGIT_SCALE);
            out.push((c * (l / c).tanh()) as f32);
        }
    }
    out
}

pub(super) fn max_diff(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    // `f32::max` passes over a NaN.
    assert!(a.iter().chain(b).all(|x| x.is_finite()), "not finite");
    let diff = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    (diff, a.iter().fold(0f32, |m, v| m.max(v.abs())))
}

/// The whole prompt in one pass, past the window: every position's logits match the plain
/// Rust forward pass.
#[test]
fn prompt_matches_reference() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    tiny::write(&path, 3).unwrap();
    let gguf = GgufFile::open(&path).unwrap();
    let mut b = Backend::cpu().unwrap();
    b.set_threads(1);
    let m = Model::load(&gguf, |_| b.buffer_type()).unwrap();
    let prompt: Vec<u32> = (0..24).map(|i| (i * 7 + 3) % 50).collect();
    let got = m.prompt_logits_all(&mut b, &prompt).unwrap();
    let want = reference(3, &prompt);
    let (diff, scale) = max_diff(&want, &got);
    assert!(
        diff <= 2e-3 * scale.max(1.0),
        "max |diff| {diff} of {scale}"
    );
}

/// A short prompt, then decode token by token past the window: each step's logits match the
/// reference over the whole sequence.
#[test]
fn decode_matches_reference() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    tiny::write(&path, 5).unwrap();
    let gguf = GgufFile::open(&path).unwrap();
    let mut b = Backend::cpu().unwrap();
    b.set_threads(1);
    let m = Model::load(&gguf, |_| b.buffer_type()).unwrap();
    let toks: Vec<u32> = (0..20).map(|i| (i * 11 + 5) % 60).collect();
    let mut st = m.new_state(b.buffer_type(), 64).unwrap();
    let mut alloc = None;
    let mut got = m
        .forward(&mut b, &mut alloc, &mut st, &toks[..4], true)
        .unwrap();
    for &t in &toks[4..] {
        got.extend(m.forward(&mut b, &mut alloc, &mut st, &[t], false).unwrap());
    }
    let want = reference(5, &toks);
    let (diff, scale) = max_diff(&want, &got);
    assert!(
        diff <= 2e-3 * scale.max(1.0),
        "max |diff| {diff} of {scale}"
    );
}

/// The executor with rings on the sliding-window layers (window 8) against the whole span:
/// the same greedy tokens and last hidden states, through prompts longer than a ring.
#[test]
fn windowed_ring_gather_matches_whole_span() {
    use crate::model::core::{Attention, Executor, Group, Logits, SeqInput};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    tiny::write(&path, 3).unwrap();
    let gguf = GgufFile::open(&path).unwrap();
    let run = |windowed: bool| -> (Vec<u32>, Vec<f32>) {
        let mut b = Backend::cpu().unwrap();
        b.set_threads(1);
        let host = Backend::cpu().unwrap().buffer_type();
        let mut m = Model::load(&gguf, |info| match Model::placement(&info.name, false) {
            crate::model::core::Placement::Host => host,
            crate::model::core::Placement::Device => b.buffer_type(),
        })
        .unwrap();
        m.set_cell_gather(true);
        let n_layer = m.hp.n_layer;
        let ring = windowed.then(|| crate::model::core::state::KvRing::for_window(8, 64, 1));
        let mut exec =
            Executor::new_staged_ring(m, vec![(b, 0..n_layer)], 8, 2, 0, ring, Default::default())
                .unwrap();
        exec.set_attention(Attention::Gather);
        exec.capture_hidden(vec![n_layer - 1]);
        let blocks: Vec<u32> = (0..8).collect();
        let prompt: Vec<u32> = (0..200).map(|i| ((i * 7 + 3) % 50) as u32).collect();
        let mut out = Vec::new();
        let mut hidden = Vec::new();
        let mut n_past = 0;
        let mut last = 0;
        let step = |exec: &mut Executor, toks: &[u32], n_past: usize| {
            let r = exec
                .step(&[Group {
                    slot: 0,
                    verify: false,
                    seqs: vec![SeqInput {
                        tokens: toks,
                        n_past,
                        blocks: &blocks,
                        ring: 0,
                        logits: Logits::Greedy,
                        media: None,
                        tree: None,
                    }],
                }])
                .unwrap();
            (r.argmax[0], r.hidden[0].clone())
        };
        for chunk in prompt.chunks(64) {
            (last, _) = step(&mut exec, chunk, n_past);
            n_past += chunk.len();
        }
        for _ in 0..16 {
            let (t, h) = step(&mut exec, &[last], n_past);
            out.push(t);
            hidden.extend(h);
            n_past += 1;
            last = t;
        }
        (out, hidden)
    };
    let (whole, hb) = run(false);
    let (windowed, hw) = run(true);
    assert_eq!(whole, windowed);
    let (diff, scale) = max_diff(&hb, &hw);
    assert!(
        diff <= 1e-3 * scale.max(1.0),
        "max |diff| {diff} of {scale}"
    );
}

/// Layers captured for a drafter in an early pipeline stage come out of that stage: two CPU
/// stages capture the same hidden states as one.
#[test]
fn captures_span_pipeline_stages() {
    use crate::model::core::{Attention, Executor, Group, Logits, SeqInput};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    tiny::write(&path, 3).unwrap();
    let gguf = GgufFile::open(&path).unwrap();
    let run = |split: bool| -> (Vec<u32>, Vec<Vec<f32>>) {
        let cpu = || {
            let mut b = Backend::cpu().unwrap();
            b.set_threads(1);
            b
        };
        let b = cpu();
        let m = Model::load(&gguf, |_| b.buffer_type()).unwrap();
        let n_layer = m.hp.n_layer;
        let stages = if split {
            vec![(b, 0..3), (cpu(), 3..n_layer)]
        } else {
            vec![(b, 0..n_layer)]
        };
        let mut exec =
            Executor::new_staged_ring(m, stages, 8, 2, 0, None, Default::default()).unwrap();
        exec.set_attention(Attention::Gather);
        exec.capture_hidden(vec![0, 2, 4]);
        let blocks: Vec<u32> = (0..8).collect();
        let prompt: Vec<u32> = (0..30).map(|i| ((i * 7 + 3) % 50) as u32).collect();
        let r = exec
            .step(&[Group {
                slot: 0,
                verify: false,
                seqs: vec![SeqInput {
                    tokens: &prompt,
                    n_past: 0,
                    blocks: &blocks,
                    ring: 0,
                    logits: Logits::Greedy,
                    media: None,
                    tree: None,
                }],
            }])
            .unwrap();
        (r.argmax, r.hidden)
    };
    let (one, h1) = run(false);
    let (two, h2) = run(true);
    assert_eq!(one, two);
    assert_eq!(h1.len(), 3);
    assert_eq!(h2.len(), 3);
    for (a, b) in h1.iter().zip(&h2) {
        let (diff, scale) = max_diff(a, b);
        assert!(
            diff <= 1e-5 * scale.max(1.0),
            "max |diff| {diff} of {scale}"
        );
    }
}

/// An NVFP4 table's rows times its per-tensor scale (Meta's NVFP4 package, `hf::muse`), on the
/// CPU: ggml's dequantized rows times the scale.
#[test]
fn nvfp4_embedding_rows_take_the_tensor_scale() {
    use crate::ggml::{ComputeAllocator, types};
    let (k, m) = (128usize, 5usize);
    let w: Vec<u8> = (0..m * k / 2).map(|i| (i * 29 % 256) as u8).collect();
    let s: Vec<u8> = (0..m * k / 16).map(|i| (i * 7 % 120) as u8).collect();
    let q = crate::hf::nvfp4::repack_nvfp4(&w, &s, m, k);
    let mut backend = Backend::cpu().unwrap();
    let ctx = Context::new(16, 16);
    let table = ctx
        .new_tensor(types::NVFP4, &[k as i64, m as i64])
        .as_input();
    let scale = ctx.new_tensor(types::F32, &[1]).as_input();
    let tokens = ctx.new_tensor(types::I32, &[3]).as_input();
    let out = embed_rows(&ctx, table, Some(scale), tokens).as_output();
    let mut graph = ctx.new_graph(16);
    graph.expand(out);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    table.set_bytes(&q);
    scale.set_f32(&[0.25]);
    tokens.set_i32(&[4, 0, 4]);
    backend.compute(&graph).unwrap();
    assert_eq!(out.ne(), [k as i64, 3, 1, 1]);
    let full = crate::ggml::dequantize(types::NVFP4, &q, k * m);
    let row = |r: usize| {
        full[r * k..][..k]
            .iter()
            .map(|v| v * 0.25)
            .collect::<Vec<_>>()
    };
    let want: Vec<f32> = [4, 0, 4].iter().flat_map(|&r| row(r)).collect();
    assert_eq!(out.to_f32(), want);
}

/// The NVFP4 head with one scale for the whole tensor as two ranks compute it (`--tp-head-split`),
/// in a decode and a verify step: the logits of both shares are the whole head's, bit for bit,
/// also in the half tile the second share ends in, and their candidates join to its argmax.
#[test]
fn head_shares_with_a_tensor_scale_are_the_whole_head() {
    use crate::ggml::{ComputeAllocator, types};
    use crate::model::cluster_select::{argmax_row, join_best};
    use crate::model::core::head_split;
    const SCALE: f32 = 0.004;
    let (k, n) = (tiny::E as usize, 4 * 1024 + 64);
    assert!(!head_split::vocab_fits(n) && head_split::vocab_fits_half_tile(n));
    // Codes of all values, block scales around 1.
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut byte = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 32) as u8
    };
    let codes: Vec<u8> = (0..n * k / 2).map(|_| byte()).collect();
    let scales: Vec<u8> = (0..n * k / 16).map(|_| 0x30 + byte() % 16).collect();
    let head = tiny::Nvfp4Head {
        rows: n as i64,
        blocks: crate::hf::nvfp4::repack_nvfp4(&codes, &scales, n, k),
        scale: SCALE,
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    tiny::write_with_head(&path, 3, Some(&head)).unwrap();
    let mut b = Backend::cpu().unwrap();
    b.set_threads(1);
    let m = Model::load(&GgufFile::open(&path).unwrap(), |_| b.buffer_type()).unwrap();
    let w = crate::ggml::dequantize(types::NVFP4, &head.blocks, n * k);

    for rows in [1usize, 4] {
        let ctx = Context::new(64, 64);
        let x = ctx
            .new_tensor(types::F32, &[k as i64, rows as i64])
            .as_input();
        let mut graph = ctx.new_graph(64);
        let [whole, first, second] = [0, 1, 2].map(|half| {
            let (logits, picks) = m.head_of(&ctx, x, half).unwrap();
            let out = (logits.as_output(), picks.as_output());
            graph.expand(out.0);
            graph.expand(out.1);
            out
        });
        ctx.alloc_graph(&graph, ComputeAllocator::new(b.buffer_type()))
            .unwrap();
        let xs: Vec<f32> = (0..k * rows)
            .map(|i| (i * 37 % 101) as f32 / 50.0 - 1.0)
            .collect();
        x.set_f32(&xs);
        b.compute(&graph).unwrap();

        let want = whole.0.to_f32();
        // The scale is in them: `c tanh(logit_scale · scale · (w · x) / c)`.
        let exact: Vec<f32> = xs
            .chunks(k)
            .flat_map(|x| {
                w.chunks(k).map(move |w| {
                    let dot: f32 = w.iter().zip(x).map(|(a, b)| a * b).sum();
                    let c = tiny::SOFTCAP;
                    c * (tiny::LOGIT_SCALE * SCALE * dot / c).tanh()
                })
            })
            .collect();
        let (diff, most) = max_diff(&exact, &want);
        assert!(diff <= 2e-2 * most, "max |diff| {diff} of {most}");

        let share = |half: u8, (logits, picks): (Tensor<'_>, Tensor<'_>)| {
            let (off, len) = head_split::range(n, half);
            let got = logits.to_f32();
            assert_eq!(got.len(), len * rows);
            for (r, got) in got.chunks(len).enumerate() {
                let want = &want[r * n + off..][..len];
                for (c, (a, b)) in got.iter().zip(want).enumerate() {
                    let c = off + c;
                    assert_eq!(a.to_bits(), b.to_bits(), "{rows} rows, row {r}, column {c}");
                }
            }
            let best: Vec<u32> = picks.to_i32().iter().map(|&v| v as u32).collect();
            let (cols, vals) = join_best(&best, rows);
            let cols: Vec<u32> = cols.iter().map(|c| c + off as u32).collect();
            (cols, vals)
        };
        assert_eq!(head_split::range(n, 2).1 % 128, 64);
        let (a, b) = (share(1, first), share(2, second));
        let got = head_split::join((&a.0, &a.1), (&b.0, &b.1), false).unwrap();
        let argmax: Vec<u32> = want.chunks(n).map(|r| argmax_row(r) as u32).collect();
        assert_eq!(got, argmax, "{rows} rows");
    }
}
