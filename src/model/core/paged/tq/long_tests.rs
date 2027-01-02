//! Long chats on a GPU (#1538): the TurboQuant attention op at the shapes one GPU of two holds of
//! Gemma 4 31B (`--tp 2`): a global layer (heads of 512, 16 query heads over 2 kv heads) and a
//! sliding-window layer (heads of 256, 16 over 8, window 1024 in a ring). Its results against the
//! CPU op's for every path a V100 takes, and its time against the F16 op's.

use super::tests::{hparams, kv, noise};
use super::*;
use crate::ggml::{Backend, ComputeAllocator, DeviceKind, device_by_kind};
use crate::model::core::{KvPool, KvType};

fn gpu() -> Backend {
    device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap()
}

/// Launches of the m8n8k4 prompt kernel from this thread so far (0 in a build without CUDA).
fn m884_launches() -> i64 {
    #[cfg(feature = "cuda")]
    return super::super::m884_launches();
    #[cfg(not(feature = "cuda"))]
    0
}

/// A step: a global or a sliding-window layer, cached tokens, tokens and sequences of the step.
#[derive(Clone, Copy, Debug)]
struct Case {
    local: bool,
    n_past: usize,
    n_tok: usize,
    n_seqs: usize,
}

impl Case {
    /// Head size, query heads, kv heads, window, ring entries.
    fn shape(&self) -> (usize, usize, usize, usize, usize) {
        if self.local {
            (256, 16, 8, 1024, 26)
        } else {
            (512, 16, 2, 0, 0)
        }
    }
}

/// A pool of `n_blocks` blocks of type `ty`: with `distinct` noise of its own in every block (a
/// block read from the wrong place shows), else the same block over and over (quick to fill).
fn pool(backend: &Backend, c: &Case, ty: KvType, n_blocks: usize, distinct: bool) -> KvPool {
    let (d, n_head, n_kv, ..) = c.shape();
    let hp = hparams(d as i64, n_head as i64, n_kv as i64);
    let types = kv(ty, ty);
    let pool = KvPool::new_ring(&hp, backend.buffer_type(), n_blocks, &[0], None, types).unwrap();
    let row = d * n_kv;
    let (kp, vp) = pool.pools(0);
    for (t, seed) in [(kp, 1), (vp, 2)] {
        let block = |b: usize| -> Vec<u8> {
            let x = noise(KV_BLOCK * row, seed + 10 * b as u64);
            match pool.tq(0) {
                Some(tq) => {
                    let cache = tq.any();
                    let bytes = cache.layout.bytes();
                    let mut raw = vec![0u8; KV_BLOCK * bytes];
                    for (x, cell) in x.chunks_exact(row).zip(raw.chunks_exact_mut(bytes)) {
                        cache.layout.encode(cache.seed, cache.fit, x, cell);
                    }
                    raw
                }
                None => {
                    let mut h = vec![0u16; x.len()];
                    // SAFETY: equal lengths.
                    unsafe {
                        ffi::ggml_fp32_to_fp16_row(x.as_ptr(), h.as_mut_ptr(), x.len() as i64)
                    };
                    h.iter().flat_map(|v| v.to_ne_bytes()).collect()
                }
            }
        };
        let bytes = if distinct {
            (0..n_blocks).flat_map(block).collect()
        } else {
            block(0).repeat(n_blocks)
        };
        t.set_bytes(&bytes);
    }
    pool
}

/// The op's output over a cache of type `ty` (F16: the paged op) and milliseconds per run
/// (the best of two rounds of `reps`). `distinct`: see [`pool`].
fn run(
    backend: &mut Backend,
    c: &Case,
    ty: KvType,
    reps: usize,
    distinct: bool,
) -> (Vec<f32>, f64) {
    let (d, n_head, n_kv, window, ring) = c.shape();
    let blocks = (c.n_past + c.n_tok).div_ceil(KV_BLOCK);
    let per_seq = if ring > 0 { ring } else { blocks };
    let kvp = pool(backend, c, ty, per_seq * c.n_seqs, distinct);
    let (kp, vp) = kvp.pools(0);
    let ctx = Context::new(64, 64);
    let (dd, nh) = (d as i64, n_head as i64);
    let q = ctx
        .new_tensor(types::F32, &[dd, nh, c.n_tok as i64, c.n_seqs as i64])
        .as_input();
    let table = ctx
        .new_tensor(types::I32, &[per_seq as i64, c.n_seqs as i64])
        .as_input();
    let past = ctx.new_tensor(types::I32, &[c.n_seqs as i64]).as_input();
    let scale = 1.0 / (d as f32).sqrt();
    let out = match kvp.tq(0) {
        Some(tq) => ctx.cont(attention(
            &ctx, q, kp, vp, table, past, tq, scale, window, ring,
        )),
        None => {
            let shape = super::super::scratch_shape(dd, nh, n_kv as i64, c.n_tok, c.n_seqs);
            let scratch = ctx.new_tensor(types::F32, &shape).as_input();
            super::super::attention_with(&ctx, q, kp, vp, table, past, scratch, scale, window, ring)
        }
    }
    .as_output();
    let mut graph = ctx.new_graph(64);
    graph.expand(out);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    q.set_f32(&noise(q.elements(), 3));
    table.set_i32(&(0..(per_seq * c.n_seqs) as i32).collect::<Vec<_>>());
    past.set_i32(&vec![c.n_past as i32; c.n_seqs]);
    backend.compute(&graph).unwrap();
    let mut best = f64::INFINITY;
    for _ in 0..2 {
        let start = std::time::Instant::now();
        for _ in 0..reps {
            backend.compute(&graph).unwrap();
        }
        let _ = out.bytes_prefix(4);
        best = best.min(start.elapsed().as_secs_f64() * 1e3 / reps as f64);
    }
    (out.to_f32(), best)
}

/// Every path of the op on this GPU against the CPU op: decode steps (on a V100 split 64
/// ways), a short question (on a V100 the direct kernel, elsewhere pieces), prompt chunks (on a
/// V100 pieces through the m8n8k4 kernel, which the launch counter shows), one and several
/// sequences, a global layer and a sliding-window ring.
#[test]
#[ignore = "needs a GPU"]
fn gpu_paths_match_the_cpu_op() {
    let mut gpu = gpu();
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(16);
    let volta = crate::model::dense_mv::compute_capability() == Some(70);
    let case = |local, n_past, n_tok, n_seqs| Case {
        local,
        n_past,
        n_tok,
        n_seqs,
    };
    // Whether the group's launches should count m8n8k4 ones on a V100: its pieces.
    let cases = [
        (case(false, 5000, 1, 1), false),
        (case(false, 5000, 1, 3), false),
        (case(false, 5000, 8, 1), false),
        (case(false, 5000, 24, 1), false),
        (case(false, 5000, 40, 1), true),
        (case(false, 5000, 24, 2), false),
        (case(false, 5000, 40, 2), true),
        (case(false, 20_000, 100, 1), true),
        (case(true, 5000, 1, 2), false),
        (case(true, 5000, 12, 1), false),
        (case(true, 5000, 24, 1), true),
        (case(true, 5000, 100, 2), true),
    ];
    for (c, pieces) in cases {
        for ty in [KvType::Tq4, KvType::Tq3] {
            let before = m884_launches();
            let (got, _) = run(&mut gpu, &c, ty, 1, true);
            let m884 = m884_launches() > before;
            let (want, _) = run(&mut cpu, &c, ty, 1, true);
            assert_eq!(got.len(), want.len());
            // `f32::max` below drops NaN.
            let finite = got.iter().chain(&want).all(|x| x.is_finite());
            assert!(finite, "{c:?} {ty:?}: not finite");
            let max = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            let diff = (got.iter().zip(&want)).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            // The prompt kernels round Q and P to F16; the direct kernel is F32.
            assert!(diff <= 2e-3 * max, "{c:?} {ty:?}: {diff} of {max}");
            assert_eq!(m884, volta && pieces, "{c:?} {ty:?}: m8n8k4 launches");
        }
    }
}

/// `tq_long layer cached tokens sequences: ms over F16 (the paged op), tq4, tq3`.
#[test]
#[ignore = "needs a GPU; timing"]
fn long_chat_timing() {
    let mut backend = gpu();
    for local in [false, true] {
        for n_past in [2048, 27_000, 113_000] {
            for (n_tok, n_seqs) in [
                (512, 1),
                (56, 1),
                (32, 1),
                (16, 1),
                (8, 1),
                (1, 1),
                (1, 4),
                (1, 16),
            ] {
                if (n_seqs > 1 || local) && n_past > 27_000 {
                    continue;
                }
                let c = Case {
                    local,
                    n_past,
                    n_tok,
                    n_seqs,
                };
                let reps = if n_tok >= 512 { 2 } else { 10 };
                let ms = [KvType::F16, KvType::Tq4, KvType::Tq3]
                    .map(|ty| run(&mut backend, &c, ty, reps, false).1);
                println!(
                    "tq_long {} {n_past} {n_tok} {n_seqs}: {:.3} {:.3} {:.3}",
                    if local { "local" } else { "global" },
                    ms[0],
                    ms[1],
                    ms[2]
                );
            }
        }
    }
}
