//! The one-token kernel with batched loads (`paged_decode_f16`, #1482) against `paged_decode`,
//! bit for bit, over F16 caches: every head size and ratio the kernels are built for, last blocks
//! with 1 to 64 keys in them, several users, windows and rings.

use super::tests::{f16_bytes, noise};
use super::*;
use crate::ggml::{Backend, ComputeAllocator, DeviceKind, device_by_kind};
use crate::model::core::KV_BLOCK;

struct Case {
    d: usize,
    ratio: usize,
    kv_heads: usize,
    len: usize,
    users: usize,
    window: usize,
    ring: usize,
}

/// `paged_decode`'s output and `paged_decode_f16`'s.
fn both(gpu: &mut Backend, c: &Case) -> [Vec<u8>; 2] {
    let (n_head, row) = (c.ratio * c.kv_heads, c.d * c.kv_heads);
    let width = if c.ring > 0 {
        c.ring
    } else {
        c.len.div_ceil(KV_BLOCK)
    };
    let cells = width * c.users * KV_BLOCK;
    let (ctx, mem) = (Context::new(64, 64), Context::new(8, 0));
    let pool = |seed| {
        let t = mem.new_tensor(types::F16, &[row as i64, cells as i64]);
        (t, f16_bytes(&noise(row * cells, seed)))
    };
    let ((k, kb), (v, vb)) = (pool(41), pool(43));
    mem.alloc_tensors(gpu.buffer_type()).unwrap();
    k.set_bytes(&kb);
    v.set_bytes(&vb);
    let users = c.users as i64;
    let input = |ty, ne: &[i64]| ctx.new_tensor(ty, ne).as_input();
    let q = input(types::F32, &[c.d as i64, n_head as i64, 1, users]);
    let table = input(types::I32, &[width as i64, users]);
    let past = input(types::I32, &[users]);
    let ne = scratch_shape(c.d as i64, n_head as i64, c.kv_heads as i64, 1, c.users);
    let scratch = input(types::F32, &ne);
    let scale = 1.0 / (c.d as f32).sqrt();
    let out = attention_with(&ctx, q, k, v, table, past, scratch, scale, c.window, c.ring);
    let out = out.as_output();
    let mut g = ctx.new_graph(64);
    g.expand(out);
    ctx.alloc_graph(&g, ComputeAllocator::new(gpu.buffer_type()))
        .unwrap();
    [0, 1].map(|batched| {
        // Before every run: ggml may give an input's memory to later nodes.
        q.set_f32(&noise(q.elements(), 47));
        // Blocks back to front, so that they do not follow each other in the pool.
        table.set_i32(&(0..(width * c.users) as i32).rev().collect::<Vec<_>>());
        let lens = (0..c.users).map(|u| (c.len - 1 - u % c.len.min(5)) as i32);
        past.set_i32(&lens.collect::<Vec<_>>());
        // SAFETY: a thread-local choice and counter of the kernels.
        let launches = unsafe {
            legion_paged_attn_set_decode_f16(batched);
            let before = legion_paged_attn_decode_f16_launches();
            gpu.compute(&g).unwrap();
            legion_paged_attn_set_decode_f16(-1);
            legion_paged_attn_decode_f16_launches() - before
        };
        assert_eq!(launches, i64::from(batched));
        assert!(out.to_f32().iter().all(|x| x.is_finite()));
        out.bytes()
    })
}

#[test]
#[ignore = "needs a GPU"]
fn cuda_batched_loads_keep_the_bits() {
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    for d in [128, 256, 512] {
        for ratio in [1, 2, 4, 6, 8, 12, 16] {
            for (kv_heads, len, users, window, ring) in [
                (2, 1, 1, 0, 0),
                (2, 64, 1, 0, 0),
                (1, 270, 1, 0, 0),
                (2, 2100, 1, 0, 0),
                (2, 5000, 3, 0, 0),
                (4, 333, 3, 0, 0),
                (2, 129, 16, 0, 0),
                (2, 700, 2, 100, 0),
                (2, 700, 2, 100, 3),
            ] {
                let [one, batched] = both(
                    &mut gpu,
                    &Case {
                        d,
                        ratio,
                        kv_heads,
                        len,
                        users,
                        window,
                        ring,
                    },
                );
                assert!(
                    one == batched,
                    "{d}/{ratio}/{kv_heads}, {len} keys, {users} users, window {window}, ring {ring}"
                );
            }
        }
    }
}

/// The default: batched loads on 12.x and 7.0, and on 8.9 for heads of 128 and 256.
#[test]
#[ignore = "needs a GPU"]
fn cuda_the_default_batches_where_measured() {
    let cc = crate::model::dense_mv::compute_capability().unwrap();
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    for d in [128, 256, 512] {
        let row = 2 * d;
        let ctx = Context::new(64, 64);
        let input = |ty, ne: &[i64]| ctx.new_tensor(ty, ne).as_input();
        let q = input(types::F32, &[d, 8, 1, 1]);
        let k = input(types::F16, &[row, KV_BLOCK as i64]);
        let v = input(types::F16, &[row, KV_BLOCK as i64]);
        let table = input(types::I32, &[1, 1]);
        let past = input(types::I32, &[1]);
        let scratch = input(types::F32, &scratch_shape(d, 8, 2, 1, 1));
        let out = attention_with(&ctx, q, k, v, table, past, scratch, 0.1, 0, 0).as_output();
        let mut g = ctx.new_graph(64);
        g.expand(out);
        ctx.alloc_graph(&g, ComputeAllocator::new(gpu.buffer_type()))
            .unwrap();
        q.set_f32(&noise(q.elements(), 47));
        let cells = f16_bytes(&noise(k.elements(), 41));
        k.set_bytes(&cells);
        v.set_bytes(&cells);
        table.set_i32(&[0]);
        past.set_i32(&[9]);
        // SAFETY: reads a thread-local counter.
        let launches = || unsafe { legion_paged_attn_decode_f16_launches() };
        let before = launches();
        gpu.compute(&g).unwrap();
        let batched = cc / 10 == 12 || cc == 70 || (cc == 89 && d <= 256);
        assert_eq!(
            launches() - before,
            i64::from(batched),
            "{cc}, heads of {d}"
        );
    }
}
