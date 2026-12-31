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
    assert_eq!(
        short_note(chats, 1 << 20, (4096 * K, 4096 * K), 1 << 20, None),
        None
    );
    let n = short_note(chats, 1 << 20, (3000 * K, 3000 * K), 64 << 10, None).unwrap();
    assert!(
        n.starts_with("2 of 4 chats fit at the full 1048576 tokens"),
        "{n}"
    );
    assert!(n.contains("1.1 GiB more free system memory"), "{n}");
    assert!(n.contains("--ctx-size 768000"), "{n}");
    assert!(n.contains("--max-seqs 2"), "{n}");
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
    let n = short_note(
        chats,
        1 << 20,
        (3000 * K, 3000 * K),
        64 << 10,
        Some(Keys {
            host: 1 << 20,
            ..keys
        }),
    );
    let n = n.unwrap();
    assert!(n.contains("17.1 GiB more free VRAM a GPU"), "{n}");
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
    assert_eq!(given_note(chats, 1 << 20, 4096 * K), None);
    let n = given_note(chats, 1 << 20, 256 * K).unwrap();
    assert!(n.starts_with("--kv-cache-tokens 262144 holds less"), "{n}");
    assert!(n.contains("--kv-host-tokens 3932160 adds"), "{n}");
}
