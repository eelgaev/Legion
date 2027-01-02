use super::*;

const K: usize = 1024 / KV_BLOCK;
const QWEN: Reads = Reads {
    top: 512,
    ctx: 1 << 20,
    experts_used: 8,
    experts: 256,
    copied: true,
};
const NONE: Keys = Keys { host: 0, block: 1 };
const DENSE: Reads = Reads { top: 0, ..QWEN };

fn room(fit: usize, beside_experts: usize) -> Room {
    Room {
        fit,
        beside_experts,
    }
}

#[test]
fn sparse_attention_puts_experts_first_and_dense_kv() {
    assert!(QWEN.experts_first());
    assert!(!DENSE.experts_first());
    // A context so short that a token reads much of it: the KV saves more.
    assert!(!Reads { ctx: 8192, ..QWEN }.experts_first());
    // Prompts that would read the chat in place (a V100): the KV.
    let in_place = Reads {
        copied: false,
        ..QWEN
    };
    assert!(!in_place.experts_first());
    let chats = (4, 1024 * K);
    let split = device_blocks(
        chats,
        1024 * K,
        room(400 * K, 0),
        Some(in_place),
        usize::MAX,
        NONE,
    );
    assert_eq!(split, 400 * K);
}

#[test]
fn without_an_expert_cache_vram_takes_all_it_holds() {
    let chats = (4, 1024 * K);
    assert_eq!(
        device_blocks(chats, 4096 * K, room(900 * K, 0), None, usize::MAX, NONE),
        900 * K
    );
    assert_eq!(
        device_blocks(chats, 4096 * K, room(9000 * K, 0), None, 0, NONE),
        4096 * K
    );
}

#[test]
fn experts_first_keep_the_running_chats_in_vram() {
    let chats = (4, 1024 * K);
    let split = |r, reads, host| device_blocks(chats, 1024 * K, r, Some(reads), host, NONE);
    assert_eq!(split(room(400 * K, 0), QWEN, usize::MAX), 8 * K);
    // VRAM no expert needs goes to the KV.
    assert_eq!(split(room(800 * K, 600 * K), QWEN, usize::MAX), 300 * K);
    // Dense attention keeps a whole context, as far as half the room goes.
    assert_eq!(split(room(400 * K, 0), DENSE, usize::MAX), 400 * K);
    // Never more than the chats can fill.
    let small = device_blocks(
        (1, 4 * K),
        32 * K,
        room(400 * K, 600 * K),
        Some(QWEN),
        0,
        NONE,
    );
    assert_eq!(small, 4 * K);
}

#[test]
fn too_little_system_memory_leaves_a_context_in_vram() {
    let split = |host| {
        let r = room(1500 * K, 0);
        device_blocks((4, 1024 * K), 1024 * K, r, Some(QWEN), host, NONE)
    };
    assert_eq!(split(0), 1024 * K);
    assert_eq!(split(1000 * K), 24 * K);
    assert_eq!(split(1024 * K), 8 * K);
}

#[test]
fn a_cache_that_fitted_beside_every_expert_stays_in_vram() {
    // NemoChonk on two L40S, in blocks: one context of 1M tokens fitted beside every expert.
    let keys = Keys {
        host: 256,
        block: 832,
    };
    let r = room(24173, 20226);
    let ctx = 16385;
    let split = |budget| {
        let (host, reach) = host_blocks((4, ctx), ctx, r, Some(QWEN), budget, keys);
        let device = device_blocks((4, ctx), ctx, r, Some(QWEN), host, keys);
        assert!(device + keys.cost(host) <= 18305);
        (host, device, reach)
    };
    // System memory has no room for a second full-length chat: the KV in VRAM is worth more.
    assert_eq!(split(15_000), (6240, ctx, 28_689));
    // It has: two fit, and VRAM keeps what the keys leave.
    let two = split(31_649);
    assert_eq!(two, (31_649, 8566, 31_649 + 8566));
    assert_eq!((two.0 + two.1) / ctx, 2);
    // Contexts of 262,144: more than one was ever there, and all four have room.
    let ctx = 4096;
    let host = host_blocks((4, ctx), ctx, r, Some(QWEN), 31_649, keys).0;
    let device = device_blocks((4, ctx), ctx, r, Some(QWEN), host, keys);
    assert_eq!(device, 10_284);
    assert!(device + host >= 4 * ctx);
    assert!(device + keys.cost(4 * ctx - device) <= 12161);
    // Sixteen of them: the keys of nine full-length chats had left a lone one 777 blocks. It has
    // its context in VRAM, and the step buffers a fifth of what the experts leave.
    let r = room(24035, 19758);
    let host = host_blocks((16, ctx), ctx, r, Some(QWEN), 36_237, keys).0;
    let device = device_blocks((16, ctx), ctx, r, Some(QWEN), host, keys);
    assert_eq!((host, device), (36_237, ctx));
    assert!(device + keys.cost(host) <= r.beside_experts - r.beside_experts / 5);
}

#[test]
fn what_every_expert_leaves() {
    assert_eq!(beside_experts(100, 40), 60);
    assert_eq!(beside_experts(30, 40), 0);
    assert_eq!(beside_experts(100, 0), 0);
}

#[test]
fn the_note_counts_full_length_chats() {
    let chats = (4, 1024 * K);
    let more = More::Memory(1096 * K as u64 * (64 << 10));
    let note = |total, shorter| short_note(chats, 1 << 20, total, more, shorter);
    assert_eq!(note(4096 * K, None), None);
    let n = note(3000 * K, Some(767_000)).unwrap();
    assert!(
        n.starts_with("2 of 4 chats fit at the full 1048576 tokens"),
        "{n}"
    );
    assert!(n.contains("1.1 GiB more system memory"), "{n}");
    assert!(n.contains("or --ctx-size 767000, or --max-seqs 2"), "{n}");
    assert!(!note(3000 * K, None).unwrap().contains("--ctx-size"));
    // A few blocks are not "0.0 GiB".
    let n = short_note(chats, 1 << 20, 3000 * K, More::Memory(1 << 20), None).unwrap();
    assert!(n.contains("0.1 GiB more system memory"), "{n}");
}

/// Dense attention without an expert cache, `seqs` chats of `ctx_size` tokens, `fit` blocks of VRAM.
fn dense(seqs: usize, ctx_size: usize, spec_k: usize, fit: usize) -> Split {
    let ctx = crate::engine::lm::kv_fit::context_blocks(ctx_size, spec_k);
    Split {
        chats: (seqs, ctx),
        before: seqs * ctx,
        room: room(fit, 0),
        reads: None,
        keys: NONE,
        given: None,
    }
}

/// The `--ctx-size` that the start names fits every chat as the load then sizes the cache: with the
/// staging slots' blocks and the drafts' positions, and above 0.
#[test]
fn the_context_named_fits_every_chat() {
    let none = |_: usize| 0;
    // 4,096 blocks in VRAM, 8 of them for staging, and 4,096 in system memory.
    let staged = |host: usize| host.min(256).div_ceil(32);
    let named = |k| ctx_for_all(65_536, |c| dense(8, c, k, 4_096).holds_all(4_096, staged));
    assert!(!dense(8, 65_536, 0, 4_096).holds_all(4_096, staged));
    assert_eq!(named(0), Some(64_512));
    // The system memory it takes without a shorter context: those 8 blocks.
    let all = dense(8, 65_536, 0, 4_096).host_for_all(4_096, staged);
    assert_eq!(all, Some(4_096 + 8));
    // 6,144 blocks are 8 chats of 49,152 tokens, but not with 4 drafts each.
    let named = |k| ctx_for_all(65_536, |c| dense(8, c, k, 6_144).holds_all(0, none));
    assert_eq!((named(0), named(4)), (Some(49_152), Some(48_128)));
    // 8 blocks a chat.
    let named = |seqs| ctx_for_all(4_096, |c| dense(seqs, c, 0, 1_024).holds_all(0, none));
    assert_eq!((named(128), named(1_025)), (Some(512), None));
}

#[test]
fn a_chat_that_goes_on_comes_back_to_vram() {
    // Room for all of it: every block it has in system memory comes.
    assert_eq!(come_back(100, 80, 100, 400, true, 0), Some(80));
    assert_eq!(come_back(100, 80, 100, 400, true, 1024), Some(80));
    // Too little: dense attention waits for the chats that run, sparse reads it where it is.
    assert_eq!(come_back(100, 80, 60, 400, true, 0), None);
    assert_eq!(come_back(100, 80, 60, 400, false, 0), Some(40));
    assert_eq!(come_back(100, 80, 60, 400, true, 1024), Some(0));
    // A chat longer than VRAM never fits: it waits for nobody.
    assert_eq!(come_back(500, 480, 60, 400, true, 0), Some(40));
    assert_eq!(come_back(500, 480, 10, 400, true, 0), Some(0));
}

#[test]
fn index_keys_of_chats_in_system_memory_take_vram() {
    // 4 of 13 KB a token (NemoChonk's, when its index cache had an unused half).
    let keys = Keys { host: 4, block: 13 };
    assert_eq!(keys.cost(1300), 400);
    // As much VRAM as the cache had before, or half of what it may have.
    assert_eq!(keys.cheap_host(400, room(600, 0), 100), 1300);
    assert_eq!(keys.cheap_host(100, room(800, 0), 100), 1300);
    assert_eq!(keys.cheap_host(900, room(400, 0), 100), 1300);
    // One context always.
    assert_eq!(keys.cheap_host(4, room(8, 0), 100), 100);
    assert_eq!(NONE.cheap_host(4, room(8, 0), 100), usize::MAX);
    // They come off what every expert leaves, and off all of VRAM without an expert cache.
    let chats = (4, 1024 * K);
    let r = room(800 * K, 1000 * K);
    let split = |r, reads| device_blocks(chats, 1024 * K, r, reads, 1300 * K, keys);
    assert_eq!(split(r, Some(QWEN)), 500 * K);
    assert_eq!(split(r, None), 400 * K);
    // Where every chat fits in VRAM nothing goes to system memory, and no keys.
    let all = device_blocks(
        (1, 1024 * K),
        1024 * K,
        room(1100 * K, 0),
        None,
        9999 * K,
        keys,
    );
    assert_eq!(all, 1024 * K);
    let more = More::Vram(1096 * K as u64 * (1 << 20));
    let n = short_note(chats, 1 << 20, 3000 * K, more, None).unwrap();
    assert!(n.contains("17.2 GiB more free VRAM a GPU"), "{n}");
}

#[test]
fn every_chat_gets_its_full_length_where_the_memory_is_there() {
    let keys = Keys {
        host: 256,
        block: 832,
    };
    let r = room(24173, 20226);
    let ctx = 16385;
    let split = |budget| {
        let (host, reach) = host_blocks((4, ctx), ctx, r, Some(QWEN), budget, keys);
        let device = device_blocks((4, ctx), ctx, r, Some(QWEN), host, keys);
        assert!(device + keys.cost(host.min(4 * ctx - device)) <= r.fit);
        assert!(device >= running(4));
        ((device + host) / ctx, reach / ctx)
    };
    // One, then every one as system memory grows, whatever VRAM their keys take.
    assert_eq!(split(15_000), (1, 1));
    assert_eq!(split(3 * ctx), (3, 3));
    assert_eq!(split(100_000), (4, 4));
    // No system memory at all: what VRAM has.
    assert_eq!(split(0), (1, 1));
}

#[test]
fn a_given_cache_size_that_is_short_is_named() {
    let chats = (4, 1024 * K);
    assert_eq!(given_note(chats, 1 << 20, 4096 * K, |_| 0), None);
    let n = given_note(chats, 1 << 20, 256 * K, |_| 0).unwrap();
    assert!(n.starts_with("--kv-cache-tokens 262144 holds less"), "{n}");
    assert!(n.contains("--kv-host-tokens 3932160 adds"), "{n}");
    // And what its staging slots take in VRAM.
    let n = given_note(chats, 1 << 20, 256 * K, |_| 8).unwrap();
    assert!(n.contains("--kv-host-tokens 3932672 adds"), "{n}");
}

/// VRAM for little more than one context's keys: a block of the cache has room beside them.
#[test]
fn the_keys_leave_the_cache_a_block() {
    let keys = Keys {
        host: 208,
        block: 832,
    };
    let ctx = 4096;
    for fit in [ctx / 4, ctx / 4 - 100, ctx / 4 + 1] {
        let r = room(fit, 0);
        let host = host_blocks((4, ctx), ctx, r, Some(QWEN), usize::MAX, keys).0;
        let device = device_blocks((4, ctx), ctx, r, Some(QWEN), host, keys);
        assert!(
            device >= 1 && device + keys.cost(host) <= fit,
            "{fit}: {device} {host}"
        );
    }
}

#[test]
fn one_gpu_has_slots_to_give_to_index_keys() {
    assert!(sizes_long_step(1, false, true));
    assert!(!sizes_long_step(1, false, false));
    assert!(sizes_long_step(2, false, false) && sizes_long_step(1, true, false));
}

/// Flash-Next on two 16 GB GPUs: the keys alone fit what the cache gives, not beside a long chat's
/// mapped tail, and the host tier then never grew (three 140K chats were read whole every turn).
#[test]
fn index_keys_wait_only_where_the_tail_fits_too() {
    let mib = |n: usize| n << 20;
    let has = mib(2100) as u64;
    assert!(gives_keys(has, mib(1440), mib(226), 0));
    assert!(!gives_keys(has, mib(1440), mib(226), mib(2148)));
    assert!(gives_keys(has, mib(1440), mib(226), mib(304)));
    assert!(gives_keys(0, 0, mib(226), mib(2148)), "no keys to come");
}

/// NemoChonk, 16 chats of 262,144 tokens: on a 16 GB V100 the keys, a chat's tail and a long
/// prompt's step are more than the experts have; on a 48 GB card they fit.
#[test]
fn one_gpu_lends_no_tail_that_a_long_step_needs() {
    let keys = Keys {
        host: 2048 * KV_BLOCK,
        block: 11264 * KV_BLOCK,
    };
    let (mib, tail) = (1usize << 20, (262_208 - 32_768) / KV_BLOCK);
    let fit = |room_mib: usize| room_mib * mib / 2 / keys.block;
    let of = |room, tail, host| TailFit::new(fit(room), keys, tail, host / KV_BLOCK, 2048 * mib);
    let lends = |room, tail, host| of(room, tail, host).lends();
    assert!(!lends(7_180, tail, 1_573_248));
    assert!(lends(36_000, tail, 3_932_160));
    // Each of the three counts.
    assert!(lends(7_180, 0, 1_573_248) && lends(7_180, tail, 262_144));
    assert!(!TailFit::new(fit(7_180), keys, tail, 4_096, 5_000 * mib).lends());
    let note = of(7_180, tail, 1_573_248).note();
    for part in [
        "3072 MiB of index keys",
        "2464 MiB of tail",
        "2048 MiB for a long",
    ] {
        assert!(note.contains(part), "{note}");
    }
}

/// The same V100: chats in system memory as long as their keys and the KV in VRAM take what one
/// chat's KV took before.
#[test]
fn a_small_gpu_adds_chats_until_a_long_step_would_lose_room() {
    let keys = Keys {
        host: 2048 * KV_BLOCK,
        block: 11264 * KV_BLOCK,
    };
    let (ctx, had) = (4_097, 4_097);
    let (device, host) = beside_steps((16, ctx), had, 24_582, keys);
    assert!(device >= running(16) && device + keys.cost(host) <= had);
    assert_eq!((device + host) / ctx, 4);
    // Nothing left unused: one block more there would not fit.
    assert!(running(16) + keys.cost(host + 6) > had);
    // Fewer chats than that: VRAM has the rest.
    let (device, host) = beside_steps((2, ctx), had, 4_097, keys);
    assert_eq!((device, host), (had - keys.cost(4_097), 4_097));
    // No room for a whole chat in VRAM: system memory has the rest of one.
    let (device, host) = beside_steps((4, ctx), 128, 30_000, keys);
    assert!(device + host >= ctx, "{device} {host}");
    // No keys: all that system memory has, and the KV in VRAM as before.
    let none = Keys { host: 0, ..keys };
    assert_eq!(beside_steps((16, ctx), had, 24_582, none), (had, 24_582));
}

#[test]
fn a_small_gpu_says_why_and_which_flag_overrides_it() {
    let more = More::Steps(19_488);
    let n = short_note((16, 4_096), 262_144, 20_000, more, None).unwrap();
    for part in [
        "4 of 16 chats fit",
        "a long prompt's steps",
        "--kv-host-tokens N",
        "1247232 now",
    ] {
        assert!(n.contains(part), "{n}");
    }
}

#[test]
fn a_given_size_in_system_memory_is_named_as_the_limit() {
    // 1,281 blocks: 1,025 in VRAM, 256 (16,384 tokens) given in system memory.
    let more = More::Given(16_384, Some(7_168 + 256));
    let n = short_note((8, 1_024), 65_536, 1_281, more, None).unwrap();
    assert!(n.starts_with("1 of 8 chats fit"), "{n}");
    assert!(n.contains("with --kv-host-tokens 16384"), "{n}");
    assert!(n.contains("about 475136 makes room"), "{n}");
    assert!(!n.contains("more system memory"), "{n}");
}

/// More blocks in system memory leave fewer in VRAM, for their keys: the size named for every chat
/// holds them all with those counted, and no smaller one does.
#[test]
fn the_size_named_for_every_chat_counts_its_keys() {
    let keys = Keys { host: 2, block: 11 };
    let want = 8_192;
    let split = |keys| Split {
        keys,
        ..dense(8, 65_536, 0, 4_096)
    };
    let device = |host| split(keys).device(host, &|_| 0);
    assert_eq!(device(256), 4_049);
    // What is missing now is not enough.
    let short = 256 + want - (4_049 + 256);
    assert!(device(short) + short < want);
    let host = split(keys).host_for_all(256, |_| 0).unwrap();
    assert!(device(host) + host >= want);
    assert!(device(host - 2) + host - 2 < want, "{host}");
    // Staging slots take 9 blocks of VRAM.
    let less = split(keys).host_for_all(256, |_| 9).unwrap();
    assert!(device(less) - 9 + less >= want && less > host);
    // No keys: what is missing.
    assert_eq!(split(NONE).host_for_all(256, |_| 0), Some(4_096));
    // 64 blocks have staging slots of 2 blocks of VRAM, 256 and more of 8.
    let staged = |host: usize| host.min(256).div_ceil(32);
    assert_eq!(split(NONE).host_for_all(64, staged), Some(4_096 + 8));
    // A given cache in VRAM stays as it is.
    let given = Split {
        given: Some(1_000),
        ..split(keys)
    };
    assert_eq!(given.host_for_all(64, staged), Some(7_192 + 8));
    // The keys of that many take all that the KV has in VRAM.
    let wide = Keys { host: 10, ..keys };
    assert_eq!(split(wide).host_for_all(256, |_| 0), None);
}

/// A GPU so small that one chat's keys and what short chats fill are more than the KV had: the chat
/// has its full length within that all the same, where a split of it fits.
#[test]
fn a_smaller_gpu_keeps_its_steps_room_beside_one_chat() {
    let keys = Keys { host: 2, block: 11 };
    let (ctx, had) = (4_097, 800);
    let (device, host) = beside_steps((16, ctx), had, 4_394, keys);
    assert!(device + host >= ctx, "{device} {host}");
    assert!(device + keys.cost(host) <= had, "{device} {host}");
    assert!(device > 0);
    // The 16 GB V100's split stays as it was measured.
    let split = beside_steps((16, ctx), ctx, 24_582, keys);
    assert_eq!(split, (32_768 / KV_BLOCK, 1_261_888 / KV_BLOCK));
}

/// A GPU whose room is too small for one chat and its keys: system memory takes the rest of that
/// chat, not of every one's full length, whose keys have no VRAM.
#[test]
fn a_gpu_too_small_for_one_chat_plans_no_others() {
    let keys = Keys { host: 2, block: 11 };
    let ctx = 4_097;
    // Memory for 10,000 blocks and more.
    let node = Node {
        node: 0,
        block_bytes: 1 << 20,
        free: 1 << 40,
        cache: 0,
        mapped: 0,
        total: 1 << 40,
        planned: 0,
        planned_lazy: 0,
        lazy: false,
    };
    let (device, most) = beside_steps((16, ctx), 700, 3_844, keys);
    assert!(device + most < ctx, "{device} {most}");
    let host = rest_of_chats((16, ctx), 4_096, device, most, &[node]).unwrap();
    assert_eq!(device + host, ctx);
    // One that fits: what the split gives, or the rest of every chat.
    let of = |most| rest_of_chats((2, ctx), 4_096, 4_000, most, &[]);
    assert_eq!((of(1_000), of(9_000)), (Ok(1_000), Ok(2 * ctx - 4_000)));
}
