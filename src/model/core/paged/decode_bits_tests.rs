//! The one-token kernel (`paged_decode`) over every shape, cache type and length: a hash of the
//! output's bits and the time of a launch, one line a case, for comparing two builds. Within a
//! build: a quantized cache gives the bits of an F16 cache of the same values, whatever loads
//! them. A device's own split counts give `paged_decode`'s values to 1e-4. The f64 oracle checks the values (`tests.rs`, `quant_tests.rs`).
//!
//! A graph here runs many times on inputs set once: they are marked as outputs too, or ggml gives
//! their memory to later nodes after their last use.

use super::tests::noise;
use super::*;
use crate::ggml::{Backend, ComputeAllocator, DeviceKind, device_by_kind, quantize, row_size};
use crate::model::core::{KV_BLOCK, KvType};

fn gpu() -> Backend {
    device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap()
}

/// `rows` cache rows of `row` values of `ty`: 256 made-up ones over and over.
fn cache(ty: KvType, row: usize, rows: usize, seed: u64) -> Vec<u8> {
    let few = noise(256 * row, seed);
    let bytes = match ty {
        KvType::F16 => super::tests::f16_bytes(&few),
        _ => quantize(ty.ggml(), &few, row),
    };
    assert_eq!(bytes.len(), 256 * row_size(ty.ggml(), row));
    let one = bytes.len() / 256;
    bytes.iter().copied().cycle().take(rows * one).collect()
}

struct Case {
    d: usize,
    ratio: usize,
    kv_heads: usize,
    types: (KvType, KvType),
    window: usize,
    len: usize,
    seqs: usize,
}

/// The hash of the output and microseconds a launch.
fn run(gpu: &mut Backend, c: &Case) -> (u64, f64) {
    let (n_head, row) = (c.ratio * c.kv_heads, c.d * c.kv_heads);
    let each = c.len.div_ceil(KV_BLOCK) + 1;
    let blocks = each * c.seqs;
    let (ctx, mem) = (Context::new(64, 64), Context::new(8, 0));
    let k = mem.new_tensor(c.types.0.ggml(), &[row as i64, (blocks * KV_BLOCK) as i64]);
    let v = mem.new_tensor(c.types.1.ggml(), &[row as i64, (blocks * KV_BLOCK) as i64]);
    mem.alloc_tensors(gpu.buffer_type()).unwrap();
    k.set_bytes(&cache(c.types.0, row, blocks * KV_BLOCK, 41));
    v.set_bytes(&cache(c.types.1, row, blocks * KV_BLOCK, 43));
    let input = |ne: &[i64], ty| ctx.new_tensor(ty, ne).as_input().as_output();
    let q = input(&[c.d as i64, n_head as i64, 1, c.seqs as i64], types::F32);
    let width = each - 1;
    let table = input(&[width as i64, c.seqs as i64], types::I32);
    let past = input(&[c.seqs as i64], types::I32);
    let ne = scratch_shape(c.d as i64, n_head as i64, c.kv_heads as i64, 1, c.seqs);
    let scratch = input(&ne, types::F32);
    let scale = 1.0 / (c.d as f32).sqrt();
    let out = attention_with(&ctx, q, k, v, table, past, scratch, scale, c.window, 0).as_output();
    let mut g = ctx.new_graph(64);
    g.expand(out);
    ctx.alloc_graph(&g, ComputeAllocator::new(gpu.buffer_type()))
        .unwrap();
    q.set_f32(
        &noise(q.elements(), 47)
            .iter()
            .map(|x| 2.0 * x)
            .collect::<Vec<_>>(),
    );
    // Sequence s has blocks of its own, last one first; each is a few positions shorter.
    let t: Vec<i32> = (0..c.seqs)
        .flat_map(|s| (0..width).map(move |i| (s * each + width - i) as i32))
        .collect();
    table.set_i32(&t);
    past.set_i32(
        &(0..c.seqs)
            .map(|s| (c.len - 1 - s % c.len.min(9)) as i32)
            .collect::<Vec<_>>(),
    );
    gpu.compute(&g).unwrap();
    let hash = out.bytes().iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    let values = out.to_f32();
    assert!(values.iter().all(|x| x.is_finite()));
    gpu.compute(&g).unwrap();
    assert!(out.to_f32() == values, "another output the second time");
    // SAFETY: a thread-local choice of the kernels.
    unsafe { legion_paged_attn_set_decode_f16(0) };
    gpu.compute(&g).unwrap();
    unsafe { legion_paged_attn_set_decode_f16(-1) };
    let off = values.iter().zip(out.to_f32()).map(|(a, b)| (a - b).abs());
    let off = off.fold(0.0, f32::max);
    assert!(off < 1e-4, "off by {off}");
    let mut us: Vec<f64> = (0..7)
        .map(|_| {
            let t = std::time::Instant::now();
            for _ in 0..20 {
                gpu.compute_async(&g).unwrap();
            }
            gpu.synchronize();
            t.elapsed().as_secs_f64() * 1e6 / 20.0
        })
        .collect();
    us.sort_by(f64::total_cmp);
    (hash, us[3])
}

#[test]
#[ignore = "needs a GPU; timing"]
fn cuda_decode_bits_and_times() {
    use KvType::*;
    let mut gpu = gpu();
    println!("head ratio kv-heads k v window length users: hash, us a launch");
    let mut say = |c: Case| {
        let (hash, us) = run(&mut gpu, &c);
        println!(
            "{} {} {} {:?} {:?} {} {} {}: {hash:016x} {us:.1}",
            c.d, c.ratio, c.kv_heads, c.types.0, c.types.1, c.window, c.len, c.seqs
        );
        hash
    };
    // Every instance, short.
    for d in [128, 256, 512] {
        for ratio in [1, 2, 4, 6, 8, 12, 16] {
            let kv_heads = if d == 512 { 2 } else { 4 };
            for types in [
                (F16, F16),
                (Q8_0, Q8_0),
                (Q4_0, Q4_0),
                (Q8_0, Q4_0),
                (F16, Q8_0),
            ] {
                for (window, len, seqs) in [(0, 1, 1), (0, 270, 1), (100, 333, 3), (0, 129, 8)] {
                    let c = |types| Case {
                        d,
                        ratio,
                        kv_heads,
                        types,
                        window,
                        len,
                        seqs,
                    };
                    say(c(types));
                }
            }
        }
    }
    // Shapes of real models over short and long contexts.
    for (d, ratio, kv_heads) in [
        (128, 1, 16),
        (128, 8, 2),
        (128, 4, 4),
        (256, 4, 2),
        (256, 8, 4),
        (512, 8, 1),
    ] {
        for types in [(F16, F16), (Q8_0, Q8_0)] {
            for (len, seqs) in [
                (270, 1),
                (270, 8),
                (4096, 1),
                (4096, 8),
                (16384, 1),
                (65536, 1),
            ] {
                // (What a 6 GB card holds.)
                if len * seqs * d * kv_heads * 4 > 3 << 30 {
                    continue;
                }
                say(Case {
                    d,
                    ratio,
                    kv_heads,
                    types,
                    window: 0,
                    len,
                    seqs,
                });
            }
        }
    }
}

/// The paged kernel beside ggml's flash attention over the same keys, F16, one token a user:
/// microseconds a launch, taking turns so that both see the same clock. ggml's for one user only:
/// with more streams its mask scan (`flash_attn_mask_to_KV_max`) reads rows past a one-token mask.
/// None at head size 512, where it aborts at 8 query heads a kv head.
#[test]
#[ignore = "needs a GPU; timing"]
fn cuda_paged_beside_flash() {
    let mut gpu = gpu();
    println!("head/ratio/kv-heads length users: paged, flash with one user (us)");
    for (d, ratio, kvh) in [
        (128, 1, 16),
        (128, 8, 2),
        (128, 4, 4),
        (256, 4, 2),
        (256, 8, 4),
        (512, 8, 1),
    ] {
        for (len, seqs) in [
            (270usize, 1usize),
            (270, 8),
            (1024, 8),
            (4096, 1),
            (16384, 1),
        ] {
            let (nh, row) = (ratio * kvh, d * kvh);
            let width = len.div_ceil(KV_BLOCK);
            let n_kv = width * KV_BLOCK;
            let cells = n_kv * seqs;
            let mem = Context::new(8, 0);
            let t = |ne: &[i64]| mem.new_tensor(types::F16, ne);
            let (k, v) = (
                t(&[row as i64, cells as i64]),
                t(&[row as i64, cells as i64]),
            );
            mem.alloc_tensors(gpu.buffer_type()).unwrap();
            k.set_bytes(&cache(KvType::F16, row, cells, 41));
            v.set_bytes(&cache(KvType::F16, row, cells, 43));
            let scale = 1.0 / (d as f32).sqrt();
            let (dl, nhl, sl) = (d as i64, nh as i64, seqs as i64);
            let forms = if seqs == 1 && d != 512 { 2 } else { 1 };
            let ctxs: Vec<Context> = (0..forms).map(|_| Context::new(64, 64)).collect();
            let mut graphs = vec![];
            for (form, ctx) in ctxs.iter().enumerate() {
                let q = ctx
                    .new_tensor(types::F32, &[dl, nhl, 1, sl])
                    .as_input()
                    .as_output();
                let (kw, vw) = (ctx.wrap(k.raw()), ctx.wrap(v.raw()));
                let mut set: Vec<(Tensor<'_>, Vec<i32>)> = vec![];
                let mut mask = None;
                let out = if form == 0 {
                    let tab = ctx
                        .new_tensor(types::I32, &[width as i64, sl])
                        .as_input()
                        .as_output();
                    let past = ctx.new_tensor(types::I32, &[sl]).as_input().as_output();
                    let ne = scratch_shape(dl, nhl, kvh as i64, 1, seqs);
                    let scratch = ctx.new_tensor(types::F32, &ne).as_input().as_output();
                    set.push((tab, (0..(width * seqs) as i32).collect()));
                    set.push((past, vec![len as i32 - 1; seqs]));
                    attention_with(ctx, q, kw, vw, tab, past, scratch, scale, 0, 0)
                } else {
                    // [d, keys, kv heads] by strides; queries [d, tokens, heads].
                    let ne = [dl, n_kv as i64, kvh as i64, 1];
                    let nb = [row * 2, d * 2, n_kv * row * 2];
                    let view = |t| ctx.view_4d(t, ne, nb, 0);
                    let q = ctx.permute(q, [0, 2, 1, 3]);
                    let m = ctx
                        .new_tensor(types::F16, &[n_kv as i64, 1, 1, 1])
                        .as_input()
                        .as_output();
                    let bytes = (0..n_kv)
                        .flat_map(|c| if c < len { 0u16 } else { 0xfc00 }.to_ne_bytes())
                        .collect::<Vec<u8>>();
                    mask = Some((m, bytes));
                    ctx.flash_attn_ext(q, view(kw), view(vw), m, scale)
                };
                let out = out.as_output();
                let mut g = ctx.new_graph(64);
                g.expand(out);
                ctx.alloc_graph(&g, ComputeAllocator::new(gpu.buffer_type()))
                    .unwrap();
                q.set_f32(&noise(q.elements(), 47));
                set.iter().for_each(|(t, v)| t.set_i32(v));
                if let Some((m, b)) = &mask {
                    m.set_bytes(b);
                }
                graphs.push((g, out));
            }
            let mut us = vec![vec![]; forms];
            for round in 0..9 {
                for (form, (g, _)) in graphs.iter().enumerate() {
                    let t = std::time::Instant::now();
                    for _ in 0..100 {
                        gpu.compute_async(g).unwrap();
                    }
                    gpu.synchronize();
                    if round > 1 {
                        us[form].push(t.elapsed().as_secs_f64() * 1e4);
                    }
                }
            }
            let mut line = format!("{d}/{ratio}/{kvh} {len} {seqs}:");
            for u in &mut us {
                u.sort_by(f64::total_cmp);
                line += &format!(" {:.1}", u[u.len() / 2]);
            }
            println!("{line}");
            if let [ours, flash] = &graphs[..] {
                // The same attention: the values agree to the flash kernel's F16 roundings.
                let (a, b) = (ours.1.to_f32(), flash.1.to_f32());
                let off = a.iter().zip(&b).map(|(x, y)| (x - y).abs());
                let off = off.fold(0.0, f32::max);
                assert!(off < 0.02, "off by {off}");
            }
        }
    }
}
