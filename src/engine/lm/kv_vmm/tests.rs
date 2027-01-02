mod engine;

use super::*;
use crate::engine::saved_states::Kind;
use crate::kv::BlockTable;

const MIB: usize = 1 << 20;

/// Two cache tensors of 1 KiB and 2 KiB rows whose blocks 8.. are lent, in 1 MiB pieces:
/// 16 blocks a piece for the first, 8 for the second.
fn tails() -> Vec<Tail> {
    let lent = |row: usize, n: usize| Tail {
        row,
        pieces: (0..n)
            .map(|i| (8 * KV_BLOCK * row + i * MIB, MIB))
            .collect(),
    };
    vec![lent(1024, 4), lent(2048, 8)]
}

/// #37: a partial grow maps each tensor's pieces that start below the blocks asked for; the
/// pool may then hand out blocks up to the first one some tensor has no memory for.
#[test]
fn a_partial_grow_covers_up_to_the_first_unmapped_piece() {
    let t = tails();
    // Nothing past the kept blocks asked: their first pieces start there.
    assert_eq!(covered_blocks(&t, 8, KV_BLOCK, 72), 8);
    // Block 10: the first tensor maps its piece of blocks 8..24, the second 8..16.
    assert_eq!(covered_blocks(&t, 10, KV_BLOCK, 72), 16);
    assert_eq!(covered_blocks(&t, 16, KV_BLOCK, 72), 16);
    assert_eq!(covered_blocks(&t, 30, KV_BLOCK, 72), 32);
    // The first tensor is all mapped; the second up to its last piece.
    assert_eq!(covered_blocks(&t, 60, KV_BLOCK, 72), 64);
    assert_eq!(covered_blocks(&t, 70, KV_BLOCK, 72), 72);
    assert_eq!(covered_blocks(&t, 100, KV_BLOCK, 72), 72);
    assert_eq!(covered_blocks(&[], 10, KV_BLOCK, 72), 72);
}

#[test]
fn only_the_pieces_holding_blocks_in_use_move() {
    let t = tails();
    // Nothing held: nothing kept, as a lend without host memory.
    assert_eq!(
        host_plan(&t, &[]),
        HostPlan {
            offsets: vec![vec![], vec![]],
            bytes: 0
        }
    );
    // Block 8 (the first lent one) and block 30.
    let p = host_plan(&t, &[8, 30]);
    let (a, b) = (8 * KV_BLOCK * 1024, 8 * KV_BLOCK * 2048);
    // First tensor: blocks 8..24 in piece 0, 24..40 in piece 1.
    assert_eq!(p.offsets[0], vec![a, a + MIB]);
    // Second: blocks 8..16 in piece 0, 24..32 in piece 2.
    assert_eq!(p.offsets[1], vec![b, b + 2 * MIB]);
    assert_eq!(p.bytes, 4 * MIB);
}

/// A pool of 8 fast blocks and 56 past them, with a radix cache and saved states, as the
/// worker holds them.
struct Held {
    pool: BlockPool,
    radix: RadixCache,
    saved: SavedStates,
    /// Warm sequences: (stamp, table).
    warm: Vec<(u64, BlockTable)>,
    evictions: usize,
    /// The kept blocks, all in use: what a chat caches next lands past them.
    _busy: BlockTable,
}

impl Held {
    fn new() -> Self {
        let mut pool = BlockPool::with_fast(64, KV_BLOCK as u32, 8);
        let mut busy = BlockTable::new();
        busy.append(&mut pool, 8 * KV_BLOCK as u32).unwrap();
        Self {
            pool,
            radix: RadixCache::new(KV_BLOCK as u32),
            saved: SavedStates::new(4),
            warm: Vec::new(),
            evictions: 0,
            _busy: busy,
        }
    }

    /// A finished chat of `blocks` full blocks and a partly filled one: its full blocks in
    /// the radix cache, its state with the tail block in the saved states.
    fn chat(&mut self, first_token: u32, blocks: usize) -> Vec<u32> {
        let tokens: Vec<u32> = (0..(blocks * KV_BLOCK + 3) as u32)
            .map(|i| first_token + i)
            .collect();
        let mut table = BlockTable::new();
        table.append(&mut self.pool, tokens.len() as u32).unwrap();
        let ids = table.blocks().to_vec();
        self.radix.insert(&mut self.pool, &tokens, &ids);
        let tail = ids[blocks];
        self.pool.incref(tail);
        self.saved.store(&tokens, Kind::Anchor, Some(tail)).unwrap();
        table.release(&mut self.pool);
        ids.iter().map(|b| b.0).collect()
    }

    fn evict(&mut self) -> bool {
        self.evictions += 1;
        let warm = &mut self.warm;
        evict_tail_holder(
            &mut self.pool,
            Some(&mut self.radix),
            &mut self.saved,
            8,
            |pool| {
                let Some(i) = (0..warm.len()).min_by_key(|&i| warm[i].0) else {
                    return false;
                };
                warm.swap_remove(i).1.release(pool);
                true
            },
        )
    }
}

/// One tensor of 1 KiB rows, blocks 8..64 lent in 64 KiB pieces (one block each): a
/// piece's bytes are a block's.
fn block_tails() -> Vec<Tail> {
    let row = 1024;
    let bytes = KV_BLOCK * row;
    vec![Tail {
        row,
        pieces: (8..64).map(|b| (b * bytes, bytes)).collect(),
    }]
}

#[test]
fn chats_that_fit_the_budget_stay_whole() {
    let tails = block_tails();
    let block = KV_BLOCK * 1024;
    let mut h = Held::new();
    let a = h.chat(1000, 5);
    let b = h.chat(5000, 7);
    // 6 + 8 blocks held past the kept ones.
    assert_eq!(h.pool.slow_in_use(), 14);
    let plan = fit_host(
        14 * block,
        &mut h,
        |h| host_plan(&tails, &h.pool.slow_used()),
        Held::evict,
    )
    .unwrap();
    assert_eq!(h.evictions, 0);
    assert_eq!(plan.bytes, 14 * block);
    // Every block of both chats is kept, the tails included.
    let kept: Vec<usize> = plan.offsets[0].iter().map(|o| o / block).collect();
    let mut all: Vec<usize> = a.iter().chain(&b).map(|&x| x as usize).collect();
    all.sort_unstable();
    assert_eq!(kept, all);
    // The prefixes still match their blocks: a resume finds them.
    let m = h
        .radix
        .match_prefix(&(5000..5000 + 7 * KV_BLOCK as u32).collect::<Vec<_>>());
    assert_eq!(m.blocks.iter().map(|x| x.0).collect::<Vec<_>>(), b[..7]);
    h.radix.unlock(&m);
}

#[test]
fn the_least_recently_used_chat_goes_first_when_the_budget_is_short() {
    let tails = block_tails();
    let block = KV_BLOCK * 1024;
    let mut h = Held::new();
    let a = h.chat(1000, 5);
    let b = h.chat(5000, 7);
    // `a` is resumed again: `b` is now the least recently used.
    let m = h
        .radix
        .match_prefix(&(1000..1000 + 5 * KV_BLOCK as u32).collect::<Vec<_>>());
    h.radix.unlock(&m);
    // Room for `a`'s 6 blocks and a few more, not for `b`'s 8.
    let plan = fit_host(
        10 * block,
        &mut h,
        |h| host_plan(&tails, &h.pool.slow_used()),
        Held::evict,
    )
    .unwrap();
    assert!(plan.bytes <= 10 * block);
    // `a` stays whole (its full blocks; its tail block too until the saved tails go).
    let m = h
        .radix
        .match_prefix(&(1000..1000 + 5 * KV_BLOCK as u32).collect::<Vec<_>>());
    assert_eq!(m.blocks.iter().map(|x| x.0).collect::<Vec<_>>(), a[..5]);
    h.radix.unlock(&m);
    let kept: Vec<u32> = plan.offsets[0].iter().map(|o| (o / block) as u32).collect();
    assert!(a[..5].iter().all(|x| kept.contains(x)));
    // `b`'s prefix is gone.
    let m = h
        .radix
        .match_prefix(&(5000..5000 + 7 * KV_BLOCK as u32).collect::<Vec<_>>());
    assert!(m.blocks.is_empty());
    h.radix.unlock(&m);
    assert!(b[..7].iter().all(|x| !kept.contains(x)));
}

#[test]
fn warm_sequences_and_saved_tails_go_after_the_radix_entries() {
    let tails = block_tails();
    let block = KV_BLOCK * 1024;
    let mut h = Held::new();
    h.chat(1000, 2);
    // Two warm sequences of 3 blocks each past the kept ones; the first finished first.
    for stamp in [1, 2] {
        let mut t = BlockTable::new();
        t.append(&mut h.pool, 3 * KV_BLOCK as u32).unwrap();
        h.warm.push((stamp, t));
    }
    assert_eq!(h.pool.slow_in_use(), 3 + 6);
    // Room for one warm sequence: the radix entry, the saved tail and the older warm
    // sequence go, in that order.
    let plan = fit_host(
        3 * block,
        &mut h,
        |h| host_plan(&tails, &h.pool.slow_used()),
        Held::evict,
    )
    .unwrap();
    assert_eq!(plan.bytes, 3 * block);
    assert_eq!(h.evictions, 3);
    assert_eq!(h.warm.len(), 1);
    assert_eq!(h.warm[0].0, 2);
    assert_eq!(h.radix.cached_blocks(), 0);
}

#[test]
fn a_budget_nothing_fits_in_falls_back_to_evicting_everything() {
    let tails = block_tails();
    let block = KV_BLOCK * 1024;
    let mut h = Held::new();
    h.chat(1000, 3);
    // A block held by something no eviction reaches (a sequence still running).
    let mut running = BlockTable::new();
    running.append(&mut h.pool, KV_BLOCK as u32).unwrap();
    assert!(running.blocks()[0].0 >= 8);
    let plan = fit_host(
        0,
        &mut h,
        |h| host_plan(&tails, &h.pool.slow_used()),
        Held::evict,
    );
    assert_eq!(plan, None);
    // Every cached holder went: the shrink then evicts as without host memory.
    assert_eq!(h.radix.cached_blocks(), 0);
    assert_eq!(h.pool.slow_in_use(), 1);
    // With the running block's piece within the budget, it is kept.
    let plan = fit_host(
        block,
        &mut h,
        |h| host_plan(&tails, &h.pool.slow_used()),
        Held::evict,
    )
    .unwrap();
    assert_eq!(
        plan.offsets[0],
        vec![running.blocks()[0].0 as usize * block]
    );
    running.release(&mut h.pool);
}

#[test]
fn a_zero_budget_with_nothing_held_lends_as_before() {
    let mut h = Held::new();
    let plan = fit_host(
        0,
        &mut h,
        |h| host_plan(&block_tails(), &h.pool.slow_used()),
        Held::evict,
    )
    .unwrap();
    assert_eq!(plan.bytes, 0);
    assert_eq!(h.evictions, 0);
}

#[test]
fn the_host_tier_lends_the_tail_with_no_flag_only_on_its_one_gpu() {
    assert!(tier_default(true, None, true, 1, false, 0));
    // No bounded host tier (an AC922, a Spark): as before.
    assert!(!tier_default(false, None, true, 1, false, 0));
    // --kv-vmm and --no-kv-vmm decide for themselves.
    assert!(!tier_default(true, Some(false), true, 1, false, 0));
    assert!(!tier_default(true, Some(true), true, 1, false, 0));
    // No VRAM expert cache, a layer split, tensor parallelism, a KV host tier.
    assert!(!tier_default(true, None, false, 1, false, 0));
    assert!(!tier_default(true, None, true, 2, false, 0));
    assert!(!tier_default(true, None, true, 1, true, 0));
    assert!(!tier_default(true, None, true, 1, false, 4096));
}

#[test]
fn the_host_tiers_mapped_tail_waits_for_a_cached_chats_next_turn() {
    let s = std::time::Duration::from_secs;
    assert!(tier_holds(true, true, s(0)));
    assert!(tier_holds(true, true, TIER_HOLD - s(1)));
    // Idle long enough: lent again (the chat moves to host memory).
    assert!(!tier_holds(true, true, TIER_HOLD));
    // Nothing cached on it: lent again at once.
    assert!(!tier_holds(true, false, s(0)));
    // --kv-vmm as a flag, an AC922: as before.
    assert!(!tier_holds(false, true, s(0)));
}

#[test]
fn the_host_tier_counts_the_blocks_its_sequences_will_still_take() {
    assert_eq!(tier_blocks_ahead(std::iter::empty()), 0);
    // A new 7.9K prompt with a 600-token reply (34 blocks, none held yet) beside a chat that
    // holds 3 of its 5: 36 to come, more than 32 kept blocks hold.
    assert_eq!(tier_blocks_ahead([(34, 0), (5, 3)].into_iter()), 36);
    // A sequence that holds more than it was admitted for (a resumed prefix) counts as none.
    assert_eq!(tier_blocks_ahead([(2, 4), (1, 0)].into_iter()), 1);
}

#[test]
fn a_run_of_long_chats_turns_the_next_loads_lend_off_and_short_ones_on_again() {
    let dir = tempfile::tempdir().unwrap();
    let heat = dir.path().join("legion/expert-heat/m.gguf.1.heat");
    let file = tier_long_file(&heat);
    assert_eq!(
        file,
        dir.path().join("legion/expert-heat/m.gguf.1.long-chats")
    );
    let run = |long: u64, short: u64, file: Option<&std::path::Path>| {
        let mut u = TierUse {
            file: file.map(Into::into),
            total: 160,
            keep: 32,
            ..Default::default()
        };
        // Idle turns count nothing; 33 blocks in use is past the 32 kept, 32 is not.
        u.note(0, 0);
        (0..long).for_each(|_| u.note(1, 160 - 33));
        (0..short).for_each(|_| u.note(2, 160 - 32));
        assert_eq!(
            (u.long, u.steps),
            if file.is_some() {
                (long, long + short)
            } else {
                (0, 0)
            }
        );
    };
    // Too few steps to tell: nothing written.
    run(TIER_USE_STEPS - 1, 0, Some(&file));
    assert!(!file.exists());
    // Mostly long: noted (its directory made).
    run(TIER_USE_STEPS, TIER_USE_STEPS - 1, Some(&file));
    assert!(file.exists());
    // Too few steps: it stays. Half or fewer long: removed, and removing nothing is fine.
    run(0, 3, Some(&file));
    assert!(file.exists());
    run(TIER_USE_STEPS, TIER_USE_STEPS, Some(&file));
    assert!(!file.exists());
    run(0, TIER_USE_STEPS, Some(&file));
    // No bounded host tier: nothing counted or written.
    run(TIER_USE_STEPS, 0, None);
    assert!(!file.exists());
    assert_eq!(tier_chats_long(1, 2), None);
    assert_eq!(tier_chats_long(TIER_USE_STEPS, TIER_USE_STEPS), Some(true));
}

/// After a shrink that failed on some rank the pool hands out no block of the tail, though this
/// rank's may still be mapped, until a grow.
#[test]
fn a_failed_shrink_leaves_no_tail_to_hand_out() {
    let mut lend = KvLend {
        dry: None,
        keep: 4,
        n_blocks: 10,
        tiered: false,
        grown: true,
        leave: vec![(0, 64)],
        tails: Vec::new(),
        host_budget: 0,
        share: HostShare::new(0, &HOST_SHARES),
        host_held: 0,
        host_ok: false,
        partial: true,
        mapped: 10,
        stages: vec![(Some(0), 64, 0)],
        vram_reserve: vec![0],
    };
    assert!(lend.full());
    let mut pool = BlockPool::with_fast(10, 64, 4);
    pool.set_slow_limit(lend.mapped as u32);
    assert_eq!(pool.allocatable(), 10);
    lend.unsure();
    pool.set_slow_limit(lend.mapped as u32);
    assert!(!lend.full() && !lend.grown);
    assert_eq!(pool.allocatable(), 4);
}

/// The host pieces of every lend are one pool of the process, so its cap is their budgets'
/// sum: a chat's tail that fits one lend's budget fits beside the other rank's of its pair and
/// another replica's, also while those budgets differ (free memory shrinks from load to load).
#[test]
fn every_lends_host_pieces_fit_the_process() {
    static TOTAL: AtomicUsize = AtomicUsize::new(0);
    let mib = 1 << 20;
    let one = HostShare::new(384 * mib, &TOTAL);
    assert_eq!(one.cap(), 384 * mib);
    let rank1 = HostShare::new(384 * mib, &TOTAL);
    assert_eq!((one.cap(), rank1.cap()), (768 * mib, 768 * mib));
    let replica1 = [200, 200].map(|n| HostShare::new(n * mib, &TOTAL));
    assert_eq!(replica1[0].cap(), 1168 * mib);
    // A lend that ends takes its budget with it.
    drop(replica1);
    drop(rank1);
    assert_eq!(one.cap(), 384 * mib);
}

#[test]
fn the_default_host_budget_is_an_eighth_of_available_memory_at_most_the_tail() {
    let gib = 1usize << 30;
    // 574 GB free, a 119 GiB tail: an eighth of the memory.
    assert_eq!(default_host_budget(119 * gib, 560 * gib as u64), 70 * gib);
    // A small tail fits whole.
    assert_eq!(default_host_budget(3 * gib, 560 * gib as u64), 3 * gib);
    // Unreadable meminfo (0): nothing.
    assert_eq!(default_host_budget(3 * gib, 0), 0);
}

#[test]
fn cached_chats_never_make_a_mapped_tier_tail_grow() {
    // #1232: the tail is mapped and the last batch's cached replies hold its blocks; the next
    // batch's 4 x 17 blocks fit once they are evicted: evict, map nothing more.
    assert!(tier_evicts(true, 68, 0, 70));
    assert!(tier_evicts(true, 68, 30, 38));
    // Saved reply tails count with the cached chats (the eviction drops them too): 64 radix
    // blocks + 4 tails cover 65.
    assert!(tier_evicts(true, 65, 0, 64 + 4));
    // Room already (the caller only asks when short): nothing to lose either way.
    assert!(tier_evicts(true, 4, 10, 0));
    // The sequences need more than the cached chats free: the tail grows, nothing evicted.
    assert!(!tier_evicts(true, 68, 10, 57));
    // A reply without max_tokens asks for the whole context: never evicts the cache for it.
    assert!(!tier_evicts(true, 256, 0, 200));
    // Nothing mapped yet: the first mapping keeps the cached chats, as before.
    assert!(!tier_evicts(false, 68, 0, 70));
    // No overflow.
    assert!(tier_evicts(true, usize::MAX, usize::MAX, 1));
}

/// #1399: a grow keeps `--keep-vram-free` free. With host memory to fall back on it joins the
/// step buffers' reserve; without, it is the floor that fails the grow. Both 0: as before.
#[test]
fn grow_never_maps_into_the_keep_vram_free() {
    assert_eq!(grow_bounds(true, 0, 0), (Some(0), 0));
    assert_eq!(grow_bounds(true, 5 * MIB, 0), (Some(5 * MIB), 0));
    assert_eq!(grow_bounds(true, 5 * MIB, 3 * MIB), (Some(8 * MIB), 0));
    assert_eq!(grow_bounds(false, 5 * MIB, 0), (None, 0));
    assert_eq!(grow_bounds(false, 5 * MIB, 3 * MIB), (None, 3 * MIB));
}

/// #1399: a grow with no host fallback checks `--keep-vram-free` for all of it up front.
#[test]
fn floor_short_names_the_device_that_cannot_keep_its_reserve() {
    let free = |d: usize| Some(if d == 0 { 10 * MIB } else { 4 * MIB });
    // Fits beside the reserve on both.
    assert_eq!(
        floor_short(&[(0, 6 * MIB, 4 * MIB), (1, MIB, 3 * MIB)], free),
        None
    );
    // Device 1 would map into its reserve.
    assert_eq!(
        floor_short(&[(0, 6 * MIB, 4 * MIB), (1, 2 * MIB, 3 * MIB)], free),
        Some((1, 2 * MIB, 4 * MIB))
    );
    // No reserve, or nothing to map: never refused here.
    assert_eq!(
        floor_short(&[(1, 8 * MIB, 0), (0, 0, 20 * MIB)], free),
        None
    );
    // Unknown free VRAM counts as none.
    assert_eq!(floor_short(&[(2, MIB, MIB)], |_| None), Some((2, MIB, 0)));
}

/// #1399: a grow whose third tensor fails takes back what the first two mapped new, the
/// latest first; one that maps every tensor keeps it all and undoes nothing.
#[test]
fn remap_all_undoes_a_failed_grow() {
    use std::cell::RefCell;
    let undone = RefCell::new(Vec::new());
    let map = |fail: usize| {
        move |i: usize| {
            if i == fail {
                Err(format!("tensor {i}"))
            } else {
                Ok((i * 10, vec![i]))
            }
        }
    };
    let undo = |i: usize, fresh: &Vec<usize>| undone.borrow_mut().push((i, fresh.clone()));
    let e = remap_all(&[0, 1, 2, 3], map(2), undo).unwrap_err();
    assert_eq!(e, "tensor 2");
    assert_eq!(*undone.borrow(), vec![(1, vec![1]), (0, vec![0])]);
    undone.borrow_mut().clear();
    assert_eq!(remap_all(&[0, 1, 2], map(9), undo), Ok(vec![0, 10, 20]));
    assert!(undone.borrow().is_empty());
}

#[test]
fn blocks_move_to_the_tail_as_far_as_the_host_budget_goes() {
    let bytes = |n: usize| 100 + 10 * n;
    assert_eq!(movable(8, 180, bytes), 8);
    assert_eq!(movable(8, 179, bytes), 4);
    assert_eq!(movable(8, 100, bytes), 0);
    assert_eq!(movable(0, 0, bytes), 0);
}

/// #804 gave every automatic cache a growing host tier, and the expert cache lost the KV pools'
/// tail to it: the lend goes beside such a tier, not beside a given one.
#[test]
fn the_tail_is_lent_beside_an_automatic_host_tier() {
    assert_eq!(given_tier(4096, true), 0);
    assert_eq!(given_tier(4096, false), 4096);
    assert_eq!(tail_end(100, 1000, true, false), Some((100, true)));
    assert_eq!(tail_end(100, 1000, true, true), None);
    assert_eq!(tail_end(100, 1000, false, false), None);
    assert_eq!(tail_end(1000, 1000, false, false), Some((1000, false)));
    assert_eq!(tail_end(1000, 1000, true, false), Some((1000, false)));
    assert_eq!(tail_end(1000, 1000, false, true), None);
}

#[test]
fn a_tail_takes_the_blocks_that_fit_its_room() {
    // 10 bytes a block past the 8 kept ones.
    let fits = |room: usize| move |b: usize| (b - 8) * 10 <= room;
    assert_eq!(most_blocks(8, 40, fits(105)), 18);
    assert_eq!(most_blocks(8, 40, fits(9)), 8);
    assert_eq!(most_blocks(8, 40, fits(1000)), 40);
}

/// A 101K chat had all of a 262K tail mapped: 5.0 GiB less for the experts instead of 1.5.
#[test]
fn a_tail_is_mapped_as_far_as_the_chats_need() {
    assert_eq!(map_to(512, 1600, 1664, 4096), Some(1664));
    assert_eq!(
        map_to(512, 1600, 1664, 1620),
        Some(1620),
        "fewer for the reply"
    );
    assert_eq!(map_to(512, 1600, 1664, 1200), Some(1200), "what there is");
    assert_eq!(map_to(512, 1600, 1664, 600), None, "too little of it");
    assert_eq!(map_to(1664, 1600, 1664, 4096), None, "mapped already");
}

/// A short chat after a long one took its blocks on the long one's tail, and wrote 7-14% slower.
#[test]
fn a_short_chat_leaves_the_tail_to_the_experts() {
    assert!(leaves_tail(0, 34, 512));
    assert!(!leaves_tail(3, 34, 512), "its own blocks are there");
    assert!(!leaves_tail(0, 513, 512), "it needs the tail");
}

#[test]
fn a_long_chats_tail_stays_while_nobody_writes() {
    assert!(waits_on_tail(true, true, 0));
    assert!(!waits_on_tail(true, true, 1));
    assert!(!waits_on_tail(true, false, 0));
    assert!(!waits_on_tail(false, true, 0));
}

/// Three chats of 140K tokens at once on one L40S: the last step's 10 GB held the VRAM of the second
/// one's tail, and prompt steps read 2 GB of KV from host memory.
#[test]
fn a_kept_steps_buffer_makes_way_for_the_tail() {
    use crate::ggml::Backend;
    use crate::model::core::{Attention, Group, Logits, Model, SeqInput};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    crate::model::gemma4::tiny::write(&path, 3).unwrap();
    let gguf = crate::gguf::GgufFile::open(&path).unwrap();
    let mut b = Backend::cpu().unwrap();
    b.set_threads(1);
    let m = Model::load(&gguf, |_| b.buffer_type()).unwrap();
    let mut exec = Executor::new(m, b, 8, 2, 0).unwrap();
    exec.set_attention(Attention::Gather);
    let blocks: Vec<u32> = (0..8).collect();
    let prompt: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % 50).collect();
    exec.step(&[Group {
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
    let held = exec.compute_bytes_all();
    let free = |_: usize| Some(10 * MIB);
    // Room for the tail, its floor and the reserve, or nothing to map: the buffer stays.
    for (n, reserve) in [(6 * MIB, MIB), (0, 99 * MIB)] {
        let freed = clear_steps(&mut exec, &[(0, n, 3 * MIB)], reserve, free).unwrap();
        assert_eq!((freed, exec.compute_bytes_all()), (0, held));
    }
    // Short of the tail on the second GPU alone.
    let need = [(0, MIB, 0), (1, 11 * MIB, 0)];
    let freed = clear_steps(&mut exec, &need, 0, free).unwrap();
    assert!(freed > 0, "{held}");
    assert_eq!(exec.compute_bytes_all(), held - freed);
}

/// The reserve of a lend measured before the tail was mapped kept its KV out of VRAM.
#[test]
fn a_step_that_is_cut_leaves_the_tail_its_vram() {
    assert_eq!(tail_reserve(true, 10_240 * MIB, None), 0);
    // Steps sized once a lend (layer splits, `--tp`) keep what was measured for them.
    assert_eq!(tail_reserve(false, 10_240 * MIB, None), 10_240 * MIB);
    // Without a lend: what the refill leaves.
    assert_eq!(tail_reserve(true, 0, Some(512 * MIB)), 512 * MIB);
}
