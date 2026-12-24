//! The plan, the GPU scratch's layout, and the CPU op against the products written out.

use std::sync::{Barrier, Mutex};

use super::*;
use crate::ggml::{Backend, ComputeAllocator};

/// Two ranks' models on two threads telling each other where their experts are.
pub(crate) struct Meet {
    told: Mutex<[Option<HalfStacks>; 2]>,
    both: Barrier,
}

impl Meet {
    pub(crate) fn new() -> Self {
        Self {
            told: Mutex::default(),
            both: Barrier::new(2),
        }
    }

    /// Makes rank `rank`'s `m` compute whole experts in steps of at least `min` tokens.
    pub(crate) fn join(&self, m: &mut Model, rank: usize, min: usize) {
        self.told.lock().unwrap()[rank] = Some(m.half_stacks(1 - rank).unwrap());
        self.both.wait();
        let peer = self.told.lock().unwrap()[1 - rank].take().unwrap();
        m.set_whole_experts(rank, peer, min).unwrap();
    }
}

#[test]
fn pairs_are_grouped_by_the_ranks_own_experts() {
    // Experts 0 and 1 of four are this rank's, their halves at ids (5, 7) and (6, 8).
    let map = [5, 7, 6, 8, -1, -1, -1, -1];
    let ids = [1, 3, 0, 1, 2, 1];
    let p = plan(&ids, &map).unwrap();
    assert_eq!(p.pairs, [2, 0, 3, 5]);
    assert_eq!(p.experts, [([5, 7], 0..1), ([6, 8], 1..4)]);
    assert_eq!(p.place, [1, -1, 0, 2, -1, 3]);
    for (at, &i) in p.pairs.iter().enumerate() {
        assert_eq!(p.place[i as usize], at as i32);
    }
    // No pair for this rank, and choices that are no experts.
    let none = plan(&[2, 3], &map).unwrap();
    assert!(none.pairs.is_empty() && none.experts.is_empty());
    assert_eq!(none.place, [-1, -1]);
    assert!(plan(&[4], &map).is_none() && plan(&[-1], &map).is_none());
}

/// What a GPU cannot compute is refused by its type or shape, which the load error names.
#[test]
fn a_gpu_refuses_experts_that_are_not_mxfp4() {
    let ctx = Context::new(8, 0);
    let stacks = |ty, [k, half]: [i64; 2]| {
        let up = ctx.new_tensor(ty, &[k, half, 4]);
        (up, ctx.new_tensor(ty, &[half, k, 4]))
    };
    let (up, down) = stacks(types::MXFP4, [768, 2048]);
    assert_eq!(refused(up, down), None);
    let (q_up, q_down) = stacks(types::Q4_K, [768, 2048]);
    let e = refused(q_up, q_down).unwrap();
    assert!(e.contains("up experts are q4_K"), "{e}");
    // One stack of another type is enough.
    let e = refused(up, q_down).unwrap();
    assert!(e.contains("down experts are q4_K"), "{e}");
    let (up, down) = stacks(types::MXFP4, [768, 128]);
    let e = refused(up, down).unwrap();
    assert!(e.contains("768 x 128 up"), "{e}");
}

#[test]
fn the_scratchs_parts_do_not_overlap() {
    for (pairs, width, rows) in [(10, 768, 4096), (81_920, 768, 4096), (1, 256, 512)] {
        let s = scratch(pairs, width, rows);
        let chunk = pairs.min(CHUNK);
        let ends = [
            (s.plan, 8 * pairs, s.x),
            (s.x, 2 * pairs * width, s.out),
            (s.out, 4 * pairs * width, s.w),
            (s.w, 2 * rows * width, s.h32),
            (s.h32, 4 * chunk * rows, s.h16),
            (s.h16, 2 * chunk * rows, s.total),
        ];
        for (at, bytes, next) in ends {
            assert!(at.is_multiple_of(256) && at + bytes <= next);
        }
        assert!(s.total.is_multiple_of(4));
    }
}

/// Both ranks' parts together are `Σ w · down(act(up · x))` over every choice.
#[test]
fn two_ranks_parts_make_the_sum() {
    let (k, half, n_expert, used, n) = (8usize, 6usize, 5usize, 2usize, 7usize);
    let val = |i: usize, m: usize| ((i * 37 + m * 11) % 23) as f32 / 11.0 - 1.0;
    // Per half and expert: up [half][k], down [k][half].
    let up: Vec<Vec<f32>> = (0..2)
        .map(|h| (0..n_expert * half * k).map(|i| val(i, h)).collect())
        .collect();
    let down: Vec<Vec<f32>> = (0..2)
        .map(|h| (0..n_expert * half * k).map(|i| val(i, h + 5)).collect())
        .collect();
    let x: Vec<f32> = (0..n * k).map(|i| 3.0 * val(i, 9)).collect();
    let w: Vec<f32> = (0..n * used).map(|i| val(i, 3).abs()).collect();
    let ids: Vec<i32> = (0..n)
        .flat_map(|t| [(t % n_expert) as i32, ((t + 1 + t % 3) % n_expert) as i32])
        .collect();
    let clamp = 1.5f32;

    let mut want = vec![0f32; n * k];
    for t in 0..n {
        for j in 0..used {
            let e = ids[t * used + j] as usize;
            for h in 0..2 {
                for r in 0..half {
                    let v: f32 = (0..k)
                        .map(|i| up[h][(e * half + r) * k + i] * x[t * k + i])
                        .sum();
                    let a = ((v / clamp).tanh() * clamp).max(0.0).powi(2);
                    for i in 0..k {
                        want[t * k + i] += w[t * used + j] * a * down[h][(e * k + i) * half + r];
                    }
                }
            }
        }
    }

    let mut backend = Backend::cpu().unwrap();
    backend.set_threads(3);
    let mut got = vec![0f32; n * k];
    for rank in 0..2 {
        let data = Context::new(8, 0);
        let new = |ty, ne: &[usize]| {
            let ne: Vec<i64> = ne.iter().map(|&v| v as i64).collect();
            data.new_tensor(ty, &ne)
        };
        let ups = [0; 2].map(|_| new(types::F32, &[k, half, n_expert]));
        let downs = [0; 2].map(|_| new(types::F32, &[half, k, n_expert]));
        let (xt, wt) = (new(types::F32, &[k, n]), new(types::F32, &[1, used, n]));
        let (it, map) = (new(types::I32, &[used, n]), new(types::I32, &[2, n_expert]));
        data.alloc_tensors(backend.buffer_type()).unwrap();
        for h in 0..2 {
            ups[h].set_f32(&up[h]);
            downs[h].set_f32(&down[h]);
        }
        xt.set_f32(&x);
        wt.set_f32(&w);
        it.set_i32(&ids);
        let own = whole::own_range(rank, n_expert);
        map.set_i32(&whole::plan_in_place(n_expert, &own));
        let s = Halves {
            up: ups,
            down: downs,
            map,
        };
        let ctx = Context::new(16, 16);
        let y = sum(&ctx, &s, xt, it, wt, clamp);
        let mut g = ctx.new_graph(16);
        g.expand(y);
        ctx.alloc_graph(&g, ComputeAllocator::new(backend.buffer_type()))
            .unwrap();
        backend.compute(&g).unwrap();
        for (a, b) in got.iter_mut().zip(y.to_f32()) {
            *a += b;
        }
    }
    for (i, (a, b)) in want.iter().zip(&got).enumerate() {
        assert!((a - b).abs() <= 1e-4 * a.abs().max(1.0), "{i}: {a} {b}");
    }
}
