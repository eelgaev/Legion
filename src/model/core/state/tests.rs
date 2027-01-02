//! Slot copies between state pools: the host-link path (a pool in pinned host memory, #441)
//! against the graph path.

use super::*;
use crate::ggml::Backend;

/// Two layers, the first a delta-net (recurrent) layer.
pub(super) fn hparams() -> Hparams {
    Hparams {
        n_layer: 2,
        n_embd: 32,
        n_head: 2,
        n_head_kv: 1,
        head_dim: 16,
        n_rot: 16,
        rope_sections: [0; 4],
        rope_freq_base: 1e4,
        n_ctx_train: 4096,
        rms_eps: 1e-6,
        moe: false,
        n_expert: 0,
        n_expert_used: 0,
        full_attention_interval: 2,
        ssm_d_conv: 4,
        ssm_d_state: 8,
        ssm_n_group: 2,
        ssm_dt_rank: 2,
        ssm_d_inner: 16,
        n_vocab: 16,
        arch: crate::model::core::ArchRef::new(crate::model::qwen35::Qwen35),
    }
}

/// Fills every state tensor of `pool` with bytes that differ per tensor and per position.
pub(super) fn fill(pool: &StatePool, seed: u8) {
    for (i, t) in pool.tensors().enumerate() {
        let b: Vec<u8> = (0..t.nbytes())
            .map(|j| (j as u8).wrapping_mul(31).wrapping_add(seed ^ i as u8))
            .collect();
        t.set_bytes(&b);
    }
}

fn contents(pool: &StatePool) -> Vec<Vec<u8>> {
    pool.tensors().map(|t| t.bytes()).collect()
}

#[test]
fn host_link_copies_match_the_graph_copies() {
    let hp = hparams();
    assert!(hp.is_recurrent(0) && !hp.is_recurrent(1));
    let mut backend = Backend::cpu().unwrap();
    let buft = backend.buffer_type();
    let src = StatePool::new(&hp, buft, 2).unwrap();
    fill(&src, 7);
    let by_graph = StatePool::new(&hp, buft, 3).unwrap();
    let mut by_link = StatePool::new(&hp, buft, 3).unwrap();
    fill(&by_graph, 99);
    fill(&by_link, 99);
    // Stands for a pool in device memory: copies between it and `src` take the host link.
    by_link.host = false;
    StatePool::copy_slots(
        &mut backend,
        &[(&src, 1, &by_graph, 2), (&src, 0, &by_graph, 0)],
    )
    .unwrap();
    StatePool::copy_slots(
        &mut backend,
        &[(&src, 1, &by_link, 2), (&src, 0, &by_link, 0)],
    )
    .unwrap();
    assert_eq!(contents(&by_graph), contents(&by_link));
    // And back: device to host.
    let back = StatePool::new(&hp, buft, 2).unwrap();
    StatePool::copy_slots(
        &mut backend,
        &[(&by_link, 2, &back, 1), (&by_link, 0, &back, 0)],
    )
    .unwrap();
    assert_eq!(contents(&back), contents(&src));
}

#[test]
fn copies_between_host_pools_stay_on_the_graph() {
    let hp = hparams();
    let mut backend = Backend::cpu().unwrap();
    let buft = backend.buffer_type();
    let a = StatePool::new(&hp, buft, 2).unwrap();
    let b = StatePool::new(&hp, buft, 2).unwrap();
    assert!(a.is_host() && b.is_host());
    fill(&a, 3);
    StatePool::copy_slots(&mut backend, &[(&a, 0, &b, 0), (&a, 1, &b, 1)]).unwrap();
    assert_eq!(contents(&a), contents(&b));
    assert!(a.bytes() > 0 && a.bytes() == b.bytes());
}

#[test]
fn clear_slot_zeroes_that_slot_only() {
    let hp = hparams();
    let backend = Backend::cpu().unwrap();
    let pool = StatePool::new(&hp, backend.buffer_type(), 3).unwrap();
    fill(&pool, 5);
    let before = contents(&pool);
    pool.clear_slot(1);
    let ranges = pool.slot_ranges(1);
    assert_eq!(ranges.len(), pool.tensors().count());
    for ((t, off, n), (old, new)) in ranges.iter().zip(before.iter().zip(contents(&pool))) {
        assert_eq!(*n * 3, t.nbytes());
        assert_eq!(*off, *n);
        assert!(new[*off..*off + *n].iter().all(|&b| b == 0));
        assert_eq!(new[..*off], old[..*off]);
        assert_eq!(new[*off + *n..], old[*off + *n..]);
    }
}

/// A meta buffer's view pool with the padding: 16 views per tensor it holds, so `views` per
/// one of the tensors it was given (#1403: Gemma 4 31B's 100 ring tensors had 1,600 views,
/// 588,800 bytes of ggml objects, one view short).
#[test]
fn view_room_pad_gives_the_views_asked_for() {
    for (tensors, views) in [(100, 256), (10, 256), (1, 16), (7, 100)] {
        let pad = view_room_pad(tensors, views);
        assert!((tensors + pad) * META_VIEWS_PER_TENSOR >= tensors * views);
        // Whole pads per tensor: at most one pool of 16 more per tensor than asked.
        assert!((tensors + pad) * META_VIEWS_PER_TENSOR < tensors * (views + 16));
    }
    assert_eq!(view_room_pad(100, 256), 1500);
    assert_eq!(view_room_pad(100, 16), 0);
    assert_eq!(view_room_pad(0, 256), 0);
    // SAFETY: a size query.
    let overhead = unsafe { crate::ggml::ffi::ggml_tensor_overhead() };
    assert_eq!(100 * META_VIEWS_PER_TENSOR * overhead, 588_800);
}

/// A growing tier's range: the pieces mapped so far and the gaps between them (#1528).
#[test]
fn a_growing_range_is_cut_where_its_memory_ends() {
    let maps = vec![(48, 16), (16, 8), (0, 16)];
    assert_eq!(
        parts_of(1000, 64, maps),
        vec![
            (1000, 1016, true),
            (1016, 1024, true),
            (1024, 1048, false),
            (1048, 1064, true)
        ]
    );
    assert_eq!(
        parts_of(0, 8, vec![(0, 4)]),
        vec![(0, 4, true), (4, 8, false)]
    );
}

#[test]
fn a_piece_of_a_growing_tier_is_whole_granules() {
    let g = 2 << 20;
    // 256 bytes a cell: 128 blocks a granule; 100 doubles past what divides, so 64 x 2.
    assert_eq!(grow_piece(128, 1024, &[256, 256], g), Some(128));
    assert_eq!(grow_piece(64, 1024, &[256], g), Some(128));
    // The smallest row decides; a tier of one piece is pinned at once.
    assert_eq!(grow_piece(128, 1024, &[256, 64], g), Some(512));
    assert_eq!(grow_piece(128, 128, &[256], g), None);
    assert_eq!(grow_piece(100, 1024, &[256], g), None);
}

/// A pool of 4 blocks in VRAM and `pieces` pieces of a growing tier, with rows of `width` values.
#[cfg(feature = "cuda")]
fn grown_pool(width: usize, types: KvTypes, piece: usize, pieces: usize) -> Option<KvPool> {
    let caps = crate::residency::cuda::caps(0).expect("CUDA0");
    if !caps.host_numa_vmm || caps.host_numa_id < 0 {
        eprintln!("skipped: no host NUMA memory through cuMemCreate on this driver");
        return None;
    }
    let backend = crate::ggml::gpu_device()
        .expect("no GPU device")
        .init()
        .unwrap();
    let hp = Hparams {
        n_head: 4,
        n_head_kv: 4,
        head_dim: width as i64 / 4,
        ..hparams()
    };
    let tier = KvTier {
        grow_blocks: piece,
        grow_keys: false,
        lends: false,
        device: 0,
        node: caps.host_numa_id as u32,
        hbm_blocks: 4,
        stage_blocks: 0,
        split: None,
        alias: None,
    };
    let n = 4 + piece * pieces;
    let buft = backend.buffer_type();
    Some(KvPool::new_tiered(&hp, buft, n, &[1], None, types, Some(tier)).unwrap())
}

/// Rows of a quantized type that are no multiple of 512 values: ggml pads a tensor of them by a
/// row, which has room past the last piece and is not laid over the next one.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU; note: the driver must map host NUMA memory"]
fn padded_rows_grow_piece_by_piece() {
    let q8 = KvTypes {
        k: crate::model::core::KvType::Q8_0,
        v: crate::model::core::KvType::Q8_0,
    };
    // 272 bytes a row: 2,048 blocks are whole granules of 2 MiB.
    let piece = 2048;
    let Some(mut kv) = grown_pool(256, q8, piece, 3) else {
        return;
    };
    assert_eq!(kv.backed_blocks(), 4);
    assert_eq!(kv.backed_upto(5), 4 + piece);
    for p in 1..=3 {
        kv.back_host(5 + (p - 1) * piece).unwrap();
        // The last piece has its memory from the start: with the second all have.
        assert_eq!(
            kv.backed_blocks(),
            4 + if p == 1 { piece } else { 3 * piece }
        );
        for t in [kv.pools(1).0, kv.pools(1).1] {
            let row = t.nbytes() / (kv.n_blocks() * KV_BLOCK);
            let at = (4 + p * piece) * KV_BLOCK * row - row;
            let bytes: Vec<u8> = (0..row).map(|i| (i * 7 + p) as u8).collect();
            t.set_bytes_at(at, &bytes);
            assert!(t.bytes_at(at, row) == bytes);
        }
    }
}

/// A piece that cannot be mapped for one cache is mapped for none, so the next try can.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU; note: the driver must map host NUMA memory"]
fn a_piece_that_fails_leaves_nothing_mapped() {
    use crate::residency::cuda;
    let piece = 2048;
    let Some(mut kv) = grown_pool(256, KvTypes::default(), piece, 3) else {
        return;
    };
    assert_eq!(kv.tiers.len(), 2);
    // Something lies where V's first piece goes.
    let g = kv.grow.as_ref().unwrap();
    let v = &g.caches[1..];
    let other = KvPool::host_arena(g.device, g.node, v, piece, false, true).unwrap();
    let host = other.tensor(&format!("host_{}", v[0].0)).unwrap();
    let t = kv.tiers[1].tensor(&v[0].0).unwrap();
    let n = cuda::tiered_rows_back(t, 0, host).unwrap();
    assert!(kv.back_host(5).is_err());
    assert_eq!(kv.backed_blocks(), 4);
    let t = kv.tiers[1]
        .tensor(&kv.grow.as_ref().unwrap().caches[1].0)
        .unwrap();
    cuda::tiered_rows_undo(t, n);
    kv.back_host(5).unwrap();
    assert_eq!(kv.backed_blocks(), 4 + piece);
}
