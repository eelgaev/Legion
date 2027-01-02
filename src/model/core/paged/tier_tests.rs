//! A KV pool with a host tier (#352, [`crate::model::core::KvTier`]): the paged kernels read
//! blocks wherever they live, so attention over a tiered pool equals attention over the same
//! values in device memory, bit for bit, for decode and prefill, with sequences whose blocks
//! sit in both tiers. Prefill through staging slots (whole host blocks copied to VRAM once per
//! step) gives the same bits when one piece holds them all, and the same values to rounding
//! when the step runs in pieces.

use super::tests::{f16_bytes, hparams, noise};
use super::*;
use crate::ggml::{Backend, ComputeAllocator, DeviceKind, device_by_kind, gpu_device};
use crate::model::Hparams;
use crate::model::core::{KV_BLOCK, KvPool, KvTier};

/// The paged op over `kv` for one batch: `n_tok` tokens per sequence after `n_past`.
#[allow(clippy::too_many_arguments)]
fn run(
    backend: &mut Backend,
    kv: &KvPool,
    d: usize,
    n_head: usize,
    n_head_kv: usize,
    n_tok: usize,
    n_past: &[usize],
    tables: &[Vec<u32>],
    qv: &[f32],
) -> Vec<f32> {
    let (kp, vp) = kv.pools(0);
    let ns = n_past.len();
    let width = tables.iter().map(Vec::len).max().unwrap();
    let ctx = Context::new(64, 64);
    let q = ctx
        .new_tensor(
            types::F32,
            &[d as i64, n_head as i64, n_tok as i64, ns as i64],
        )
        .as_input();
    let tab = ctx
        .new_tensor(types::I32, &[width as i64, ns as i64])
        .as_input();
    let past = ctx.new_tensor(types::I32, &[ns as i64]).as_input();
    let tier = kv.paged_tier(0);
    let scratch_ne = match tier {
        Some(t) if n_tok > 1 => [
            tier_scratch_len(n_head, n_tok, ns, width, t.stage_blocks) as i64,
            1,
            1,
            1,
        ],
        _ => scratch_shape(d as i64, n_head as i64, n_head_kv as i64, n_tok, ns),
    };
    let scratch = ctx.new_tensor(types::F32, &scratch_ne).as_input();
    let scale = 1.0 / (d as f32).sqrt();
    let out = attention_tiered(&ctx, q, kp, vp, tab, past, scratch, scale, 0, 0, tier).as_output();
    let mut graph = ctx.new_graph(64);
    graph.expand(out);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    q.set_f32(qv);
    let mut t = Vec::new();
    for (s, tb) in tables.iter().enumerate() {
        t.extend(tb.iter().map(|&x| x as i32));
        t.resize((s + 1) * width, 0);
    }
    tab.set_i32(&t);
    past.set_i32(&n_past.iter().map(|&p| p as i32).collect::<Vec<_>>());
    backend.compute(&graph).unwrap();
    out.to_f32()
}

#[test]
#[ignore = "needs a GPU; note: the driver must map host NUMA memory"]
fn tiered_pool_reads_like_device_memory() {
    let mut backend = gpu_device().expect("no GPU device").init().unwrap();
    let caps = crate::residency::cuda::caps(0).expect("CUDA0");
    if !caps.host_numa_vmm || caps.host_numa_id < 0 {
        eprintln!("skipped: no host NUMA memory through cuMemCreate on this driver");
        return;
    }
    let (d, n_head, n_head_kv) = (256, 16, 8);
    let hp = hparams(d as i64, n_head as i64, n_head_kv as i64);
    // 12 blocks, the first 4 in device memory and 8 in the host tier.
    let n_blocks = 12;
    let tier = KvTier {
        grow_blocks: 0,
        grow_keys: false,
        lends: false,
        device: 0,
        node: caps.host_numa_id as u32,
        hbm_blocks: 4,
        stage_blocks: 0,
        split: None,
        alias: None,
    };
    let buft = backend.buffer_type();
    let plain = KvPool::new(&hp, buft, n_blocks).unwrap();
    let tiered = KvPool::new_tiered(
        &hp,
        buft,
        n_blocks,
        &[0],
        None,
        Default::default(),
        Some(tier),
    )
    .unwrap();
    assert_eq!(tiered.hbm_blocks(), 4);
    for kv in [&plain, &tiered] {
        let (kp, vp) = kv.pools(0);
        kp.set_bytes(&f16_bytes(&noise(kp.elements(), 31)));
        vp.set_bytes(&f16_bytes(&noise(vp.elements(), 32)));
    }
    // Sequences over blocks of both tiers, out of order.
    let tables = vec![vec![9u32, 1, 6, 3, 11], vec![0, 7], vec![10, 2, 8, 5]];
    for (n_tok, n_past) in [(1usize, vec![300usize, 70, 200]), (37, vec![190, 3, 120])] {
        assert!(
            tables
                .iter()
                .zip(&n_past)
                .all(|(t, &p)| t.len() * KV_BLOCK >= p + n_tok)
        );
        let qv: Vec<f32> = noise(d * n_head * n_tok * n_past.len(), 33)
            .iter()
            .map(|x| 0.5 * x)
            .collect();
        let want = run(
            &mut backend,
            &plain,
            d,
            n_head,
            n_head_kv,
            n_tok,
            &n_past,
            &tables,
            &qv,
        );
        let got = run(
            &mut backend,
            &tiered,
            d,
            n_head,
            n_head_kv,
            n_tok,
            &n_past,
            &tables,
            &qv,
        );
        assert_eq!(got, want, "{n_tok} tokens");
    }
}

/// A draft tree's key moves (#1494) inside either memory and from one to the other: the same
/// cells as in a pool in device memory.
#[test]
#[ignore = "needs a GPU; note: the driver must map host NUMA memory"]
fn moved_keys_cross_the_tiers() {
    let mut backend = gpu_device().expect("no GPU device").init().unwrap();
    let caps = crate::residency::cuda::caps(0).expect("CUDA0");
    if !caps.host_numa_vmm || caps.host_numa_id < 0 {
        eprintln!("skipped: no host NUMA memory through cuMemCreate on this driver");
        return;
    }
    let hp = hparams(256, 16, 8);
    let tier = KvTier {
        grow_blocks: 0,
        grow_keys: false,
        lends: false,
        device: 0,
        node: caps.host_numa_id as u32,
        hbm_blocks: 4,
        stage_blocks: 0,
        split: None,
        alias: None,
    };
    let buft = backend.buffer_type();
    let plain = KvPool::new(&hp, buft, 12).unwrap();
    let types = Default::default();
    let tiered = KvPool::new_tiered(&hp, buft, 12, &[0], None, types, Some(tier)).unwrap();
    let cell = |block: usize, at: usize| (block * KV_BLOCK + at) as u32;
    // Host to VRAM, VRAM to host, and within each.
    let moves = [
        [cell(9, 2), cell(1, KV_BLOCK - 1), 0, 0],
        [cell(3, 1), cell(6, 0), 0, 0],
        [cell(11, 7), cell(11, 3), 0, 0],
        [cell(0, 9), cell(0, 8), 0, 0],
    ];
    let mut all = Vec::new();
    for kv in [&plain, &tiered] {
        let (kp, vp) = kv.pools(0);
        kp.set_bytes(&f16_bytes(&noise(kp.elements(), 31)));
        vp.set_bytes(&f16_bytes(&noise(vp.elements(), 32)));
        let before = kp.bytes();
        kv.move_cells(&backend, &moves).unwrap();
        backend.synchronize();
        assert_ne!(kp.bytes(), before);
        all.push((kp.bytes(), vp.bytes()));
    }
    assert!(all[0] == all[1], "a tiered pool's moved keys differ");
}

/// Prefill over a tiered pool through staging slots: one piece (every host block of the step
/// staged at once) matches the device pool bit for bit; pieces of 3 and of 1 host block (the
/// rows merged across launches) match it to the F16 rounding of the weights. On the device's default prefill
/// kernel, on the m8n8k4 one (sm_70's, run emulated past it) and on the FP32 FMA one.
#[test]
#[ignore = "needs a GPU; note: the driver must map host NUMA memory"]
fn staged_prefill_reads_like_device_memory() {
    let mut backend = gpu_device().expect("no GPU device").init().unwrap();
    let caps = crate::residency::cuda::caps(0).expect("CUDA0");
    if !caps.host_numa_vmm || caps.host_numa_id < 0 {
        eprintln!("skipped: no host NUMA memory through cuMemCreate on this driver");
        return;
    }
    let (d, n_head, n_head_kv) = (256, 16, 8);
    let hp = hparams(d as i64, n_head as i64, n_head_kv as i64);
    let n_blocks = 12;
    let buft = backend.buffer_type();
    let plain = KvPool::new(&hp, buft, n_blocks).unwrap();
    let tiered = |stage_blocks| {
        let tier = KvTier {
            grow_blocks: 0,
            grow_keys: false,
            lends: false,
            device: 0,
            node: caps.host_numa_id as u32,
            hbm_blocks: 4,
            stage_blocks,
            split: None,
            alias: None,
        };
        KvPool::new_tiered(
            &hp,
            buft,
            n_blocks,
            &[0],
            None,
            Default::default(),
            Some(tier),
        )
        .unwrap()
    };
    let pools = [tiered(8), tiered(3), tiered(1)];
    for kv in std::iter::once(&plain).chain(&pools) {
        let (kp, vp) = kv.pools(0);
        kp.set_bytes(&f16_bytes(&noise(kp.elements(), 41)));
        vp.set_bytes(&f16_bytes(&noise(vp.elements(), 42)));
    }
    assert_eq!(pools[0].stage_blocks(), 8);
    // Host blocks (4..) in every sequence but the second, out of order; 37 tokens of 2 query
    // heads per kv head are two query tiles, which stage.
    let tables = vec![vec![9u32, 1, 6, 3, 11], vec![0, 7], vec![10, 2, 8, 5]];
    let (n_tok, n_past) = (37usize, vec![190usize, 3, 120]);
    let qv: Vec<f32> = noise(d * n_head * n_tok * n_past.len(), 43)
        .iter()
        .map(|x| 0.5 * x)
        .collect();
    for (m884, ffma) in [(false, false), (true, false), (false, true)] {
        super::set_m884_prefill_here(m884);
        if ffma {
            super::set_ffma_prefill_here(true);
        }
        let launches = super::m884_launches();
        let ffma_launches = super::ffma_launches();
        let go = |backend: &mut Backend, kv: &KvPool| {
            run(
                backend, kv, d, n_head, n_head_kv, n_tok, &n_past, &tables, &qv,
            )
        };
        let want = go(&mut backend, &plain);
        assert_eq!(
            go(&mut backend, &pools[0]),
            want,
            "one piece, m884 {m884}, ffma {ffma}"
        );
        for kv in &pools[1..] {
            let got = go(&mut backend, kv);
            let worst = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            // P is rounded to F16 against each piece's own running max.
            eprintln!(
                "{} staging blocks, m884 {m884}, ffma {ffma}: worst {worst}",
                kv.stage_blocks()
            );
            assert!(
                worst < 2e-3,
                "{} staging blocks, m884 {m884}, ffma {ffma}: off by {worst}",
                kv.stage_blocks()
            );
        }
        assert_eq!(super::m884_launches() > launches, m884);
        assert_eq!(super::ffma_launches() > ffma_launches, ffma);
    }
    super::set_m884_prefill_here(false);
    super::set_ffma_prefill_here(false);
}

/// `--kv-vmm` (#814): a pool in a reserved virtual range (each cache tensor on a granule of its
/// own, in VRAM allocations of at most 32 MiB) reads like one in ggml's CUDA buffer, bit for
/// bit, for decode and prefill.
#[test]
#[ignore = "needs a GPU; note: the GPU must have virtual memory management"]
fn vmm_pool_reads_like_device_memory() {
    let mut backend = gpu_device().expect("no GPU device").init().unwrap();
    let vmm = crate::residency::cuda::kv_vmm_type(0).expect("CUDA0 with VMM");
    let (d, n_head, n_head_kv) = (256, 16, 8);
    let hp = hparams(d as i64, n_head as i64, n_head_kv as i64);
    // 256 KiB per block of K or V: 40 MiB per tensor, two allocations.
    let n_blocks = 160;
    let plain = KvPool::new(&hp, backend.buffer_type(), n_blocks).unwrap();
    let mapped = KvPool::new(&hp, vmm, n_blocks).unwrap();
    let gran = crate::residency::cuda::caps(0).unwrap().device_granularity;
    for kv in [&plain, &mapped] {
        let (kp, vp) = kv.pools(0);
        kp.set_bytes(&f16_bytes(&noise(kp.elements(), 41)));
        vp.set_bytes(&f16_bytes(&noise(vp.elements(), 42)));
    }
    let (kp, vp) = mapped.pools(0);
    for t in [kp, vp] {
        // SAFETY: reading the address of a live tensor.
        let at = unsafe { (*t.raw()).data as usize };
        assert!(at.is_multiple_of(gran), "a cache tensor off its granule");
    }
    // Blocks in both allocations (the second from block 128 on), out of order.
    let tables = vec![
        vec![150u32, 1, 130, 3, 159],
        vec![0, 127],
        vec![128, 2, 140, 5],
    ];
    for (n_tok, n_past) in [(1usize, vec![300usize, 70, 200]), (37, vec![190, 3, 120])] {
        let qv: Vec<f32> = noise(d * n_head * n_tok * n_past.len(), 43)
            .iter()
            .map(|x| 0.5 * x)
            .collect();
        let want = run(
            &mut backend,
            &plain,
            d,
            n_head,
            n_head_kv,
            n_tok,
            &n_past,
            &tables,
            &qv,
        );
        let got = run(
            &mut backend,
            &mapped,
            d,
            n_head,
            n_head_kv,
            n_tok,
            &n_past,
            &tables,
            &qv,
        );
        assert_eq!(got, want, "{n_tok} tokens");
    }
}

/// A K-only layer's cache in a `--kv-vmm` pool is mapped, lent and mapped again once: its
/// `cache_v` is an alias of `cache_k` (LEG-1545: the pool mapped both, which the driver refuses,
/// and the server did not start).
#[test]
#[ignore = "needs a GPU; note: the GPU must have virtual memory management"]
fn a_k_only_layer_is_mapped_once() {
    use crate::gguf::GgufFile;
    use crate::model::{deepseek41, glm_dsa};
    use crate::residency::cuda::{kv_vmm_remap, kv_vmm_type, kv_vmm_unmap};
    // Loads the CUDA backend.
    let _gpu = device_by_kind(DeviceKind::Gpu)
        .expect("no GPU device")
        .init();
    let vmm = kv_vmm_type(0).expect("CUDA0 with VMM");
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    glm_dsa::tiny::write_gguf(&path("glm-dsa"), 5, glm_dsa::tiny::Form::Plain).unwrap();
    deepseek41::tiny::write(&path("deepseek41"), 5).unwrap();
    let mut failed = Vec::new();
    for name in ["glm-dsa", "deepseek41"] {
        let hp = Hparams::from_gguf(&GgufFile::open(path(name)).unwrap()).unwrap();
        let n_blocks = 16384;
        let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            KvPool::new(&hp, vmm, n_blocks).unwrap()
        }));
        let Ok(kv) = made else {
            failed.push(name);
            continue;
        };
        let k_only: Vec<usize> = (0..hp.n_layer)
            .filter(|&il| hp.owns_kv(il) && !hp.kv_has_v(il))
            .collect();
        assert!(!k_only.is_empty(), "{name} has a K-only layer");
        let tensors = kv.block_tensors();
        // SAFETY: allocated tensors; only their addresses are read.
        let at = |t: &Tensor<'_>| unsafe { t.data_addr() };
        for il in k_only {
            let (k, v) = kv.pools(il);
            assert_eq!(at(&k), at(&v), "{name} layer {il}");
            let listed = tensors.iter().filter(|t| at(t) == at(&k)).count();
            assert_eq!(listed, 1, "{name} layer {il}");
        }
        for t in tensors {
            let half = t.nbytes() / 2;
            t.memset(0, t.nbytes(), 7);
            let (pieces, _) = kv_vmm_unmap(t, half, t.nbytes(), &[], 0).unwrap();
            let lent: usize = pieces.iter().map(|p| p.1).sum();
            assert!(lent > 0, "{name} `{}` lends its tail", t.name());
            let back = kv_vmm_remap(t, None, usize::MAX, 0).unwrap();
            assert_eq!(back.vram, lent, "{name} `{}`", t.name());
            let bytes = t.bytes();
            let first = pieces[0].0;
            assert!(bytes[..first].iter().all(|&b| b == 7), "the kept rows");
            assert!(bytes[first..].iter().all(|&b| b == 0), "the tail is new");
        }
    }
    assert!(failed.is_empty(), "no pool for {failed:?}");
}

/// #1528: a host tier pinned piece by piece: no memory at the start but its last piece's, whole
/// pieces when asked, and the blocks keep what was written when the next piece comes.
#[test]
#[ignore = "needs a GPU; note: the driver must map host NUMA memory"]
fn a_growing_tier_reads_like_device_memory() {
    growing_tier(false);
}

/// The same beside blocks in VRAM whose end is lent: it loses its memory and has it back, and the
/// kept blocks and the tier's keep what they had.
#[test]
#[ignore = "needs a GPU; note: the driver must map host NUMA memory"]
fn a_growing_tier_outlives_a_lend_of_its_vram() {
    growing_tier(true);
}

fn growing_tier(lends: bool) {
    let mut backend = gpu_device().expect("no GPU device").init().unwrap();
    let caps = crate::residency::cuda::caps(0).expect("CUDA0");
    if !caps.host_numa_vmm || caps.host_numa_id < 0 {
        eprintln!("skipped: no host NUMA memory through cuMemCreate on this driver");
        return;
    }
    let (d, n_head, n_head_kv) = (256, 16, 8);
    let hp = hparams(d as i64, n_head as i64, n_head_kv as i64);
    // 16 KiB of K a block, so 128 blocks a granule.
    let hbm = if lends { 4 + 1024 } else { 4 };
    let n_blocks = hbm + 1024;
    let tier = KvTier {
        grow_blocks: 128,
        grow_keys: false,
        lends,
        device: 0,
        node: caps.host_numa_id as u32,
        hbm_blocks: hbm,
        stage_blocks: 0,
        split: None,
        alias: None,
    };
    let buft = backend.buffer_type();
    let plain = KvPool::new(&hp, buft, n_blocks).unwrap();
    let mut tiered = KvPool::new_tiered(
        &hp,
        buft,
        n_blocks,
        &[0],
        None,
        Default::default(),
        Some(tier),
    )
    .unwrap();
    assert_eq!(tiered.backed_blocks(), hbm);
    tiered.back_host(hbm + 1).unwrap();
    let first = tiered.backed_blocks();
    assert!(first > hbm && first < n_blocks, "{first} blocks");
    let (last, past) = (first as u32 - 1, first as u32);
    let fill = |kv: &KvPool, blocks: &[u32]| {
        let (kp, vp) = kv.pools(0);
        for (t, seed) in [(kp, 41), (vp, 42)] {
            let bytes = t.nbytes() / n_blocks;
            for &b in blocks {
                let x = f16_bytes(&noise(bytes / 2, seed + 100 * b as u64));
                t.set_bytes_at(b as usize * bytes, &x);
            }
        }
    };
    let mut check = |tiered: &KvPool, tables: &[Vec<u32>]| {
        let n_past: Vec<usize> = tables.iter().map(|t| t.len() * KV_BLOCK - 40).collect();
        let qv = noise(d * n_head * 37 * n_past.len(), 43);
        let [want, got] = [&plain, tiered].map(|kv| {
            run(
                &mut backend,
                kv,
                d,
                n_head,
                n_head_kv,
                37,
                &n_past,
                tables,
                &qv,
            )
        });
        assert_eq!(got, want);
    };
    fill(&plain, &[1, 5, last, past, n_blocks as u32 - 1]);
    fill(&tiered, &[1, 5, last]);
    check(&tiered, &[vec![last, 1], vec![5]]);
    tiered.back_host(n_blocks).unwrap();
    assert_eq!(tiered.backed_blocks(), n_blocks);
    fill(&tiered, &[past, n_blocks as u32 - 1]);
    check(
        &tiered,
        &[vec![past, 1, n_blocks as u32 - 1], vec![5, last]],
    );
    assert_eq!(tiered.block_tensors().is_empty(), !lends);
    for t in tiered.block_tensors() {
        let (b, end) = (t.nbytes() / n_blocks, hbm * (t.nbytes() / n_blocks));
        let (gone, _) = crate::residency::cuda::kv_vmm_unmap(t, 6 * b, end, &[], 0).unwrap();
        let bytes: usize = gone.iter().map(|p| p.1).sum();
        assert!(bytes > end / 2, "{bytes} of {end} bytes");
    }
    check(
        &tiered,
        &[vec![past, 1, last], vec![5, n_blocks as u32 - 1]],
    );
    for t in tiered.block_tensors() {
        let end = hbm * (t.nbytes() / n_blocks);
        crate::residency::cuda::kv_vmm_remap(t, None, end, 0).unwrap();
    }
    fill(&plain, &[hbm as u32 - 1]);
    fill(&tiered, &[hbm as u32 - 1]);
    check(&tiered, &[vec![hbm as u32 - 1, 1, past], vec![5, last]]);
}

/// #1528: NemoChonk's index keys take VRAM with the blocks in system memory they are of: none at
/// the start but the last piece's, whole pieces when asked, and what was written stays.
#[test]
#[ignore = "needs a GPU; note: the driver must map host NUMA memory"]
fn index_keys_take_vram_as_the_tier_grows() {
    let backend = gpu_device().expect("no GPU device").init().unwrap();
    let caps = crate::residency::cuda::caps(0).expect("CUDA0");
    if !caps.host_numa_vmm || caps.host_numa_id < 0 {
        eprintln!("skipped: no host NUMA memory through cuMemCreate on this driver");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let hp = crate::model::nemochonk::tests::tiny_hparams(&dir);
    let il = (0..hp.n_layer).find(|&il| hp.arch.indexed(il)).unwrap();
    let hbm = 4;
    let make = |n_blocks: usize, grow_blocks: usize| {
        let tier = KvTier {
            grow_blocks,
            grow_keys: true,
            lends: false,
            device: 0,
            node: caps.host_numa_id as u32,
            hbm_blocks: hbm,
            stage_blocks: 0,
            split: None,
            alias: None,
        };
        let buft = backend.buffer_type();
        KvPool::new_tiered(
            &hp,
            buft,
            n_blocks,
            &[il],
            None,
            Default::default(),
            Some(tier),
        )
        .unwrap()
    };
    let row = 2 * hp.arch.index_dim() as usize * KV_BLOCK;
    // Pieces of whole granules for the narrowest row.
    let g = 2 << 20;
    let piece = g / row.min(KvPool::layer_block_bytes(&hp, il, Default::default()) - row);
    let n_blocks = hbm + 8 * piece;
    let mut kv = make(n_blocks, piece);
    let (all, now) = kv.keys_at(n_blocks);
    assert_eq!(now, 0);
    assert!(
        all > 0 && all < 8 * piece * row,
        "the last piece has its own"
    );
    let t = kv.idx_cache(il);
    let bytes = |b: usize| f16_bytes(&noise(row / 2, 50 + b as u64));
    let write = |t: crate::ggml::Tensor<'_>, b: usize| t.set_bytes_at(b * row, &bytes(b));
    // The first block, the last and the scratch rows have memory; what is new reads as zeros.
    write(t, 1);
    write(t, n_blocks - 1);
    assert!(t.bytes_at(n_blocks * row, 256).iter().all(|&x| x == 0));
    let (one, _) = kv.keys_at(hbm + 1);
    assert!(one > 0 && one < all);
    kv.back_host(hbm + 1).unwrap();
    assert_eq!(kv.keys_at(hbm + 1), (one, one));
    let t = kv.idx_cache(il);
    assert!(t.bytes_at(hbm * row, row).iter().all(|&x| x == 0));
    write(t, hbm);
    kv.back_host(n_blocks).unwrap();
    assert_eq!(kv.keys_at(n_blocks), (all, all));
    let t = kv.idx_cache(il);
    write(t, n_blocks / 2);
    for b in [1, hbm, n_blocks / 2, n_blocks - 1] {
        assert!(t.bytes_at(b * row, row) == bytes(b), "block {b}");
    }
    // A tier of one piece has all of them at once.
    let small = make(hbm + 8, piece);
    assert_eq!(small.keys_at(hbm + 8), (0, 0));
    write(small.idx_cache(il), hbm + 7);
}
