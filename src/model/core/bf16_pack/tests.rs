//! The packed layout gives every value back, and its matvec is ggml's: on the CPU with values
//! whose sums are exact in any order; on CUDA (ignored tests) bit for bit. The same for the
//! matmul of several tokens, alone and grouped.

use super::*;
use crate::ggml::{Backend, ComputeAllocator};

/// `n` BF16 values shaped like a trained row: a bell of magnitudes, with zeros, subnormals and
/// outliers among them.
fn values(n: usize, seed: u64) -> Vec<u16> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    };
    (0..n)
        .map(|i| match i % 997 {
            5 => 0,
            6 => 0x8000,
            7 => 0x0003,
            8 => 0x807f,
            9 => 0x4640,
            _ => ((next() * next() * next() * 0.1).to_bits() >> 16) as u16,
        })
        .collect()
}

#[test]
fn unpack_gives_the_packed_bits() {
    for k in ROW_LENGTHS {
        for rows in [1, 3, 40] {
            let w = values(k * rows, (k + rows) as u64);
            let p = pack(k, &w).unwrap();
            assert_eq!(unpack(&p, k, rows), w, "k {k}, {rows} rows");
        }
    }
    // Rows of zeros only, and of the largest exponents.
    for v in [0u16, 0x8000, 0x7f7f, 0xff80] {
        let w = vec![v; 512];
        assert_eq!(unpack(&pack(256, &w).unwrap(), 256, 2), w);
    }
}

#[test]
fn places_are_a_permutation() {
    for k in ROW_LENGTHS {
        let mut p: Vec<usize> = (0..k).map(|c| place(k, c)).collect();
        p.sort_unstable();
        assert!(p.into_iter().eq(0..k), "k {k}");
    }
}

/// The threads of a CTA are ggml's: the fewest pairs of values each, from as few as that takes.
#[test]
fn block_sizes_are_ggmls() {
    let want = [
        128, 160, 256, 160, 256, 256, 256, 256, 256, 256, 256, 256, 256,
    ];
    assert_eq!(ROW_LENGTHS.map(block_size), want);
}

/// A thread's pairs lie where its loads read them: 5376 values are 10 rounds of 256 pairs, read
/// as 4, 4 and 2, and half a round.
#[test]
fn a_threads_pairs_are_together() {
    let at = |round: usize, tid: usize| place(5376, (round * 256 + tid) * 2) / 2;
    for tid in [0, 1, 127] {
        for round in 0..4 {
            assert_eq!(at(round, tid), tid * 4 + round);
            assert_eq!(at(4 + round, tid), 1024 + tid * 4 + round);
        }
        assert_eq!([at(8, tid), at(9, tid)], [0, 1].map(|i| 2048 + tid * 2 + i));
        assert_eq!(at(10, tid), 2560 + tid);
    }
}

#[test]
fn what_does_not_fit_is_not_packed() {
    assert!(pack(300, &[0; 600]).is_none());
    assert!(pack(256, &[0; 300]).is_none());
    assert!(pack(256, &[]).is_none());
    // Exponents spread evenly over the whole range: most of a row would be exceptions.
    let w: Vec<u16> = (0..2048).map(|i| (i % 255) << 7).collect();
    assert!(pack(2048, &w).is_none());
}

/// The op's results for `w` and `x` and ggml's `mul_mat`'s, as bits.
fn case(backend: &mut Backend, k: usize, w: &[u16], x: &[f32], rpc: i32) -> [Vec<u32>; 2] {
    let rows = w.len() / k;
    let p = pack(k, w).unwrap();
    let ctx = Context::new(16, 16);
    let raw = ctx
        .new_tensor(types::BF16, &[k as i64, rows as i64])
        .as_input();
    let packed = ctx.new_tensor(types::I32, &[p.len() as i64 / 4]).as_input();
    let xt = ctx.new_tensor(types::F32, &[k as i64, 1]).as_input();
    let got = mul_mat(&ctx, packed, rows, xt, rpc).as_output();
    let want = ctx.mul_mat(raw, xt).as_output();
    let mut graph = ctx.new_graph(16);
    graph.expand(got);
    graph.expand(want);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    raw.set_bytes(&w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    packed.set_bytes(&p);
    xt.set_f32(x);
    backend.compute(&graph).unwrap();
    [got, want].map(|t| t.to_f32().into_iter().map(f32::to_bits).collect())
}

#[test]
fn cpu_matvec_is_ggmls() {
    let mut backend = Backend::cpu().unwrap();
    backend.set_threads(2);
    for k in [256, 2048, 5376] {
        let w: Vec<u16> = (0..k * 8)
            .map(|i| ((((i * 7) % 16) as f32 - 7.5).to_bits() >> 16) as u16)
            .collect();
        let x: Vec<f32> = (0..k).map(|i| ((i * 5) % 9) as f32 - 4.0).collect();
        let [got, want] = case(&mut backend, k, &w, &x, 1);
        assert_eq!(got, want, "k {k}");
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU (compute capability 9.0+)"]
fn cuda_matvec_has_ggmls_bits() {
    let mut gpu = crate::ggml::backend_by_name("CUDA0").unwrap();
    for k in ROW_LENGTHS {
        let w = values(k * 64, k as u64);
        let x: Vec<f32> = values(k, 77)
            .iter()
            .map(|v| f32::from_bits(u32::from(*v) << 16) * 3.7)
            .collect();
        for rpc in [1, 2] {
            let [got, want] = case(&mut gpu, k, &w, &x, rpc);
            assert_eq!(got, want, "k {k}, {rpc} rows a CTA");
        }
    }
}

/// Weights of these rows in one [`mul_mats`] launch for `n` tokens, and ggml's matmuls. As bits.
fn case_mm(backend: &mut Backend, k: usize, rows: &[usize], n: usize, gpu: bool) -> [Vec<u32>; 2] {
    let ws: Vec<Vec<u16>> = (rows.iter())
        .map(|&r| match gpu {
            true => values(k * r, (k + r) as u64),
            false => (0..k * r)
                .map(|i| ((((i * 7) % 17) as f32 - 8.0).to_bits() >> 16) as u16)
                .collect(),
        })
        .collect();
    let x: Vec<f32> = match gpu {
        true => (values(k * n, 77).iter())
            .map(|v| f32::from_bits(u32::from(*v) << 16) * 3.7)
            .collect(),
        false => (0..k * n).map(|i| ((i * 5) % 9) as f32 - 4.0).collect(),
    };
    let ctx = Context::new(64, 64);
    let xt = ctx.new_tensor(types::F32, &[k as i64, n as i64]).as_input();
    let mut graph = ctx.new_graph(64);
    let (mut raws, mut packs) = (vec![], vec![]);
    for (w, &r) in ws.iter().zip(rows) {
        let p = pack(k, w).unwrap();
        let raw = ctx.new_tensor(types::BF16, &[k as i64, r as i64]);
        raws.push(raw.as_input());
        let t = ctx.new_tensor(types::I32, &[p.len() as i64 / 4]).as_input();
        packs.push((t, r, p));
    }
    let ps: Vec<_> = packs.iter().map(|(t, r, _)| (*t, *r)).collect();
    let got = mul_mats(&ctx, &ps, xt);
    let want: Vec<_> = raws.iter().map(|&w| ctx.mul_mat(w, xt)).collect();
    for t in got.iter().chain(&want) {
        graph.expand(t.as_output());
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    for (raw, w) in raws.iter().zip(&ws) {
        raw.set_bytes(&w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    }
    for (t, _, p) in &packs {
        t.set_bytes(p);
    }
    xt.set_f32(&x);
    backend.compute(&graph).unwrap();
    let bits = |ts: &[Tensor<'_>]| {
        (ts.iter().flat_map(|t| t.to_f32()))
            .map(f32::to_bits)
            .collect()
    };
    [bits(&got), bits(&want)]
}

#[test]
fn cpu_matmul_of_several_tokens_is_ggmls() {
    let mut backend = Backend::cpu().unwrap();
    backend.set_threads(2);
    for n in [2, 5] {
        let [got, want] = case_mm(&mut backend, 256, &[32, 64], n, false);
        assert_eq!(got, want, "{n} tokens");
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU (compute capability 9.0+)"]
fn cuda_matmul_of_several_tokens_has_ggmls_bits() {
    let mut gpu = crate::ggml::backend_by_name("CUDA0").unwrap();
    for k in ROW_LENGTHS.into_iter().filter(|&k| mm_built_for(k)) {
        for n in 2..=dense_mv::MAX_TOKENS as usize {
            for rows in [&[64][..], &[96, 32, 64], &[32, 64, 32, 96]] {
                let [got, want] = case_mm(&mut gpu, k, rows, n, true);
                assert_eq!(got, want, "k {k}, {n} tokens, rows {rows:?}");
            }
        }
    }
}
