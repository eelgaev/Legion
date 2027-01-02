use crate::ggml::{Backend, Context, types};

use super::{Kind, StepRoom, StepsGrow, missing, next_dropped, slots_went};

const MIB: usize = 1 << 20;

#[test]
fn a_buffer_misses_what_neither_free_vram_nor_the_old_buffer_gives() {
    let short = |need, reuse, free| missing(need * MIB, reuse * MIB, free * MIB, 64 * MIB) / MIB;
    assert_eq!(short(300, 0, 400), 0);
    assert_eq!(short(300, 0, 300), 64);
    // The buffer it takes over is freed for it.
    assert_eq!(short(300, 280, 84), 0);
    assert_eq!(short(300, 280, 80), 4);
    // It fits the old one: only the pool's room counts.
    assert_eq!(short(300, 400, 64), 0);
    assert_eq!(short(300, 400, 20), 44);
}

/// The steps' buffers grow with the blocks in use past those the cache was sized for, per stage.
#[test]
fn steps_take_more_as_chats_fill_system_memory() {
    let g = StepsGrow {
        from: 4097,
        all: 33_887,
        bytes: vec![505 << 20, 0],
    };
    assert_eq!((g.at(0, 1_111), g.at(0, 4_097)), (0, 0));
    assert_eq!(g.at(0, 4_097 + (33_887 - 4_097) / 2), (505 << 20) / 2);
    assert_eq!((g.at(0, 33_887), g.at(0, 99_999)), (505 << 20, 505 << 20));
    assert_eq!((g.at(1, 33_887), g.at(2, 33_887)), (0, 0));
}

/// An error on the way leaves some slots without VRAM and out of the tables: graphs built to read
/// slots alone do not outlive it.
#[test]
fn graphs_over_slots_go_when_the_cache_gave_or_failed_giving() {
    assert!(slots_went(&Ok(2 << 20)));
    assert!(slots_went(&Err("cuMemUnmap".into())));
    assert!(!slots_went(&Ok(0)));
}

#[test]
fn a_graph_is_planned_unless_twice_its_kind_fits() {
    let mut r = StepRoom {
        longest: 100_000,
        ..Default::default()
    };
    assert!(!r.surely_fits(Kind::Prompt, 512, usize::MAX, 0));
    r.note(Kind::Prompt, 300 * MIB, 512);
    r.note(Kind::Verify, 5 * MIB, 3);
    assert!(r.surely_fits(Kind::Prompt, 512, 664 * MIB, 64 * MIB));
    assert!(!r.surely_fits(Kind::Prompt, 512, 663 * MIB, 64 * MIB));
    // The writing steps of a full GPU stay cheap.
    assert!(r.surely_fits(Kind::Verify, 3, 74 * MIB, 64 * MIB));
    assert!(!r.surely_fits(Kind::Decode, 1, 74 * MIB, 64 * MIB));
}

/// Two L40S: 282 MiB at 123K tokens, 189 for 309 tokens at 520K, then 1,245 for 512 at 521K.
#[test]
fn a_planned_buffer_speaks_for_no_bigger_step_and_no_longer_chat() {
    let mut r = StepRoom {
        longest: 123_000,
        ..Default::default()
    };
    let free = 1_100 * MIB;
    r.note(Kind::Prompt, 282 * MIB, 512);
    assert!(r.surely_fits(Kind::Prompt, 512, free, 64 * MIB));
    r.longest = 520_000;
    assert!(!r.surely_fits(Kind::Prompt, 309, free, 64 * MIB));
    r.note(Kind::Prompt, 189 * MIB, 309);
    assert!(r.surely_fits(Kind::Prompt, 309, free, 64 * MIB));
    assert!(!r.surely_fits(Kind::Prompt, 512, free, 64 * MIB));
    r.note(Kind::Prompt, 1_245 * MIB, 512);
    assert!(!r.surely_fits(Kind::Prompt, 512, free, 64 * MIB));
    // A short chat after it is planned for itself again.
    r.longest = 1_000;
    r.note(Kind::Prompt, 100 * MIB, 512);
    assert!(r.surely_fits(Kind::Prompt, 512, free, 64 * MIB));
}

#[test]
fn the_cache_has_its_vram_back_once_the_chats_are_half_as_long() {
    let mut r = StepRoom {
        longest: 1_000,
        ..Default::default()
    };
    assert!(!r.short_again());
    r.given_at = 500_000;
    assert!(r.short_again());
    r.longest = 250_000;
    assert!(!r.short_again());
    // Between two turns no chat runs.
    r.longest = 0;
    assert!(!r.short_again());
}

/// Three chats of 300K, 3K and 2K tokens writing in groups: the long one ends and the groups go
/// on without a whole step between.
#[test]
fn every_round_of_the_groups_says_whether_the_cache_waits() {
    let mut r = StepRoom::default();
    assert!(!r.reach(300_000, 0));
    r.given_at = 300_000;
    assert!(!r.reach(300_001, 40));
    assert!(r.reach(3_000, 40));
    // Asked again before the cache has it back.
    assert!(r.reach(3_000, 40));
    // Not all of it came back: not every round tries again.
    r.given_at = 3_000;
    assert!(!r.reach(3_001, 10));
    r.given_at = 0;
    assert!(!r.reach(3_002, 0));
    // An image being read has VRAM of the cache: `take_image_room` gives that back.
    (r.given_at, r.image) = (300_000, Some(0));
    assert!(!r.reach(3_003, 40));
}

/// A refill without room for some slots counts as given at the length of the chat before.
#[test]
fn slots_a_refill_left_out_are_taken_back_too() {
    let mut r = StepRoom::default();
    assert!(!r.reach(400_000, 0));
    assert!(!r.reach(400_100, 12));
    assert_eq!(r.given_at, 400_100);
    assert!(r.reach(1_000, 12));
}

/// Not all slots came back after a long chat; a second long chat costs some more. They are taken
/// back when it ends, and not again while no more are missing.
#[test]
fn a_second_long_chats_slots_are_taken_back_too() {
    let mut r = StepRoom::default();
    assert!(!r.reach(400_000, 60));
    assert!(r.reach(1_000, 60));
    // 40 are left (`chats_reach`).
    (r.given_at, r.without) = (1_000, 40);
    assert!(!r.reach(1_100, 40));
    assert!(!r.reach(400_000, 40));
    assert!(!r.reach(400_100, 55));
    assert!(r.reach(1_000, 55));
    // All came back, then the next long prompt's refill leaves fewer out than before.
    (r.given_at, r.without) = (0, 0);
    assert!(!r.reach(400_000, 30));
    assert!(r.reach(1_000, 30));
    // 30 are left: no more missing, no more tries.
    (r.given_at, r.without) = (1_000, 30);
    assert!(!r.reach(1_100, 30));
    assert!(!r.reach(900, 30));
}

/// 40 slots of an earlier long chat are missing when a 400K-token one borrows the whole cache; its
/// refill leaves out 30.
#[test]
fn a_lent_long_chats_slots_are_taken_back_though_fewer_are_missing() {
    let mut r = StepRoom {
        given_at: 1_000,
        without: 40,
        ..Default::default()
    };
    assert!(!r.reach(400_000, 40));
    r.restored();
    assert!(!r.reach(400_100, 30));
    assert_eq!(r.given_at, 400_100);
    assert!(r.reach(1_000, 30));
}

/// A prompt's last chunk left its rows on the device; the chunk before it is taken in first, from
/// host memory. That pass must not free the buffer they are in.
#[test]
fn rows_left_on_the_device_are_kept_through_passes_that_read_others() {
    let backend = Backend::cpu().unwrap();
    let ctxs = [Context::new(1, 0), Context::new(1, 0)];
    let [last, before] = ctxs.each_ref().map(|c| {
        let t = c.new_tensor(types::F32, &[4, 3]);
        c.alloc_tensors(backend.buffer_type()).unwrap();
        t
    });
    // SAFETY: live tensors.
    let buffers = [last, before].map(|t| [unsafe { (*t.raw()).buffer } as usize]);
    let r = StepRoom {
        unread: vec![last.rows_at().unwrap()],
        ..Default::default()
    };
    let kept = |r: &StepRoom| next_dropped(buffers.iter().map(|b| (false, r.holds_unread(b))));
    assert_eq!(kept(&r), Some(1));
    assert_eq!(kept(&StepRoom::default()), Some(0));
}

#[test]
fn the_graph_whose_rows_are_read_is_not_dropped() {
    let (prompt, verify, read) = ((false, false), (true, false), (false, true));
    assert_eq!(next_dropped([verify, prompt, prompt]), Some(1));
    // The prompt step just run, and one built ahead behind it.
    assert_eq!(next_dropped([prompt, read, prompt]), Some(0));
    assert_eq!(next_dropped([read, prompt]), Some(1));
    assert_eq!(next_dropped([verify, read]), None);
    assert_eq!(next_dropped([]), None);
}

/// The executor keeps them so: from the step that left them until the next one, past an MTP pass
/// on rows from host memory.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn a_steps_rows_on_the_device_are_unread_until_the_next_step() {
    use crate::ggml::{DeviceKind, device_by_kind};
    use crate::gguf::GgufFile;
    use crate::model::core::{Executor, Group, Logits, Model, SeqInput};

    let dir = tempfile::tempdir().unwrap();
    let (tiny, mtp) = (dir.path().join("tiny.gguf"), dir.path().join("mtp.gguf"));
    crate::model::qwen4::tiny::write_cuda_indexer(&tiny, Some(&mtp), 13).unwrap();
    let gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU")
        .init()
        .unwrap();
    let cpu = device_by_kind(DeviceKind::Cpu).unwrap().buffer_type();
    let mut m = Model::load(&GgufFile::open(&tiny).unwrap(), |t| {
        match t.name.starts_with("per_layer_token_embd") {
            true => cpu,
            false => gpu.buffer_type(),
        }
    })
    .unwrap();
    m.load_mtp(&GgufFile::open(&mtp).unwrap(), |_| gpu.buffer_type())
        .unwrap();
    let n_layer = m.hp.n_layer;
    let mut e = Executor::new(m, gpu, 16, 4, 0).unwrap();
    e.enable_mtp().unwrap();
    e.capture_hidden(vec![n_layer - 1]);

    let tokens: Vec<u32> = (1..=24).collect();
    let group = |at: usize, n: usize, logits| Group {
        slot: 0,
        seqs: vec![SeqInput {
            tokens: &tokens[at..at + n],
            n_past: at,
            blocks: &[0, 1, 2, 3],
            ring: 0,
            logits,
            media: None,
            tree: None,
        }],
        verify: false,
    };
    // Read back whole: nothing is left to read.
    let first = e.step(&[group(0, 8, Logits::Last)]).unwrap();
    assert!(first.hidden_dev.is_empty() && e.room.unread.is_empty());
    let device = e.mtp_rows_device().expect("one stage on a CUDA device");
    e.set_hidden_on_device(Some(device));
    e.set_hidden_on_device_from(0);
    let last = e.step(&[group(8, 8, Logits::Last)]).unwrap();
    assert_eq!(last.hidden_dev.len(), 1);
    let held = |e: &Executor| {
        let mixed = e.stages[0].mixed.iter();
        mixed
            .filter(|(_, g)| e.room.holds_unread(g.used_buffers()))
            .count()
    };
    assert_eq!(held(&e), 1);
    // The chunk before it is taken in first.
    e.mtp_step(&[group(0, 8, Logits::None)], &first.hidden[0])
        .unwrap();
    assert_eq!((e.room.unread.clone(), held(&e)), (last.hidden_dev, 1));
    e.step(&[group(16, 1, Logits::Last)]).unwrap();
    assert!(e.room.unread.is_empty() && !e.keeps_unread(0));

    // A lend keeps the decode step's graph, but not where the cache gave the steps VRAM.
    e.drop_over_given();
    assert_eq!(e.stages[0].decode.len(), 1);
    e.room.given_at = 24;
    e.drop_over_given();
    assert_eq!(e.stages[0].decode.len(), 0);
    // A prompt's last step of one token: its rows are in a decode step's graph.
    e.set_hidden_on_device(Some(device));
    e.set_hidden_on_device_from(0);
    let one = e.step(&[group(17, 1, Logits::Last)]).unwrap();
    assert_eq!(one.hidden_dev.len(), 1);
    assert!(e.keeps_unread(0) && held(&e) == 0);
    e.drop_over_given();
    assert_eq!(e.stages[0].decode.len(), 1);
}

/// Two L40S with 700 MiB free and 1.2 GiB the steps had not taken yet: the slots an image had
/// stayed out, and were tried again four times a second.
#[test]
fn the_cache_has_an_images_vram_back_on_a_gpu_fuller_than_planned() {
    let mut r = StepRoom {
        image: Some(700 * MIB),
        ..Default::default()
    };
    assert_eq!(r.image_back(1_412 * MIB, 1_228 * MIB), Some(700 * MIB));
    // Never less than the steps need where that was free.
    r.image = Some(1_500 * MIB);
    assert_eq!(r.image_back(2_034 * MIB, 1_228 * MIB), Some(1_228 * MIB));
    // Not all came back: only once more is free again.
    r.image_tried = Some(900 * MIB);
    assert_eq!(r.image_back(900 * MIB, 1_228 * MIB), None);
    assert_eq!(r.image_back(964 * MIB, 1_228 * MIB), Some(1_228 * MIB));
}

/// The cache of an MTP head that attends sparsely (Qwen4-35B-A3B's) gets its index keys with the
/// last stage's, so the expert cache gives the VRAM of both. Only the stages' were counted.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU; note: the driver must map host NUMA memory"]
fn a_sparse_heads_index_keys_take_vram_with_the_last_stages() {
    use crate::model::core::{Executor, KvPool, KvTier, Model};

    let gpu = crate::ggml::gpu_device().expect("no GPU").init().unwrap();
    let caps = crate::residency::cuda::caps(0).expect("CUDA0");
    if !caps.host_numa_vmm || caps.host_numa_id < 0 {
        eprintln!("skipped: no host NUMA memory through cuMemCreate on this driver");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    crate::model::qwen4::tiny::write_cuda_indexer(&path, None, 13).unwrap();
    let cpu = Backend::cpu().unwrap().buffer_type();
    let buft = gpu.buffer_type();
    let gguf = crate::gguf::GgufFile::open(&path).unwrap();
    let m = Model::load(&gguf, |t| {
        match t.name.starts_with("per_layer_token_embd") {
            true => cpu,
            false => buft,
        }
    })
    .unwrap();
    let hp = m.hp.clone();
    let il = (0..hp.n_layer)
        .find(|&il| hp.owns_kv(il) && hp.arch.indexed(il))
        .expect("an indexed layer");
    let n_blocks = 2 + 4 * 512;
    let tier = KvTier {
        grow_blocks: 256,
        grow_keys: true,
        lends: false,
        device: 0,
        node: caps.host_numa_id as u32,
        hbm_blocks: 2,
        stage_blocks: 0,
        split: None,
        alias: None,
    };
    let mut e = Executor::new(m, gpu, 4, 1, 0).unwrap();
    e.set_kv_tiers(vec![Some(tier)]);
    e.resize_kv(n_blocks).unwrap();
    let stage = e.kv_keys_to_come()[0];
    assert!(stage > 0);
    // The tiny head's own layer is dense: a sparse one's cache in its place.
    let types = Default::default();
    let head = KvPool::new_tiered(&hp, buft, n_blocks, &[il], None, types, Some(tier)).unwrap();
    let (all, now) = head.keys_at(n_blocks);
    assert!(all > now);
    e.mtp_kv = Some(head);
    assert_eq!(e.kv_keys_to_come(), [stage + all - now]);
    // The first piece has its keys: 512 blocks are a granule.
    e.back_kv_host(2 + 512).unwrap();
    let left = e.kv_keys_to_come()[0];
    assert!(left > 0 && left < stage + all - now);
    // None of them waits where the cache cannot give it.
    e.back_kv_keys().unwrap();
    assert_eq!(e.kv_keys_to_come(), [0]);
    let (all, now) = e.mtp_kv.as_ref().unwrap().keys_at(n_blocks);
    assert_eq!(all, now);
}
