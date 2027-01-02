mod engine;

use super::*;

#[test]
fn sha256_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    // A 1e6-byte-ish multi-block input, the FIPS stream case (also covers the pad path
    // whose buffer crosses a block boundary).
    let big = vec![b'a'; 1000];
    assert_eq!(
        sha256_hex(&big),
        "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3"
    );
}

/// The rolling 16-word schedule (measured on an AC922) ships on this table, not on the argument that
/// the slots line up: every transcription of it that disagreed with the 64-word form turned
/// out to be broken in the *harness* - one of them forgot `h += IV` in its own wrapper - so
/// the vectors are the gate, and they are the ones a digest is checked against, not generated
/// by this code. Lengths straddle both pad shapes (55/56/57: the final block has room for the
/// length field, exactly none, and one byte less) and the block edges (63/64/65, 127/128),
/// and the last case is the chain's own 256 B chunked update over a 300 KB body.
#[test]
fn sha256_vectors_hold_across_block_shapes() {
    fn rng(seed: u64, n: usize) -> Vec<u8> {
        let mut s = seed;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            v.push((s & 0xff) as u8);
        }
        v
    }
    let want: &[(usize, &str)] = &[
        (
            1,
            "86be9a55762d316a3026c2836d044f5fc76e34da10e1b45feee5f18be7edb177",
        ),
        (
            55,
            "6c96c83a81a3e03671f7cd5f164e4faa30a0e97e0403f3d65196bdf822952e45",
        ),
        (
            56,
            "adc6b1358c819fca6fff03a5629358d0deb5843d345556dff57bb32b01d6da94",
        ),
        (
            57,
            "aa710997f0dbcc436ae9df8b1d5e433182c5ec14893064ec00022a443fd64a80",
        ),
        (
            63,
            "33d5178b448563ed679cf1030dec39a9f9ef4117836c2f7438c8c8b5cfcfb5df",
        ),
        (
            64,
            "0ea2195ceecb8014ca361e24b22360e774a2893a483ef7a5d59dc27bfe5a755e",
        ),
        (
            65,
            "4aec05ad9e1f8a9d8c955c736099830f341783ee5db5d1d4f5037f048d29bcab",
        ),
        (
            119,
            "2774040679a0f762832156c29842136bc64aa9b1c6a7d3162876ae48fc694243",
        ),
        (
            120,
            "ba29394917acc3ab8648341c48afe945bf05bbea8944298f04b4f3323d7ae6eb",
        ),
        (
            127,
            "143cb7348fd0fca9de545e5212283c9eeea7acb7a89204ac82a6b192860cf10a",
        ),
        (
            128,
            "3aa48a64a94b1bbe752268dba3c5c5dc0a578a5e976a3c2a43c5f653e9af8d59",
        ),
        (
            4095,
            "b4950cf9f2282cba3257ca344468b1e1503326b6a18906487005e1c1198fba96",
        ),
        (
            4096,
            "e1d88cdf82cdfecea2f7f3778a72acd49b852d409cedba4824464a3577b33965",
        ),
        (
            4097,
            "de9fcaeb7ce7510c6cd21d22602a9043d02d4d725a108326765b7e40cd3576ea",
        ),
        (
            65536,
            "30031bc6a0d4303843b5856845260c9bc7e97d650744979339d53b823b714000",
        ),
        (
            131071,
            "67b37e0d8ae2812c728d1fdb7e009d2a944ac5a4a938ced3b5f3ba5d3d32fa10",
        ),
    ];
    for (n, hex) in want {
        let data = rng(0x9e37_79b9 ^ (*n as u64), *n);
        assert_eq!(&sha256_hex(&data), hex, "xorshift buffer of {} bytes", n);
    }
    // The manifest walks a chain in 256-byte steps; one-shot and chunked must agree.
    let body = rng(42, 300_000);
    assert_eq!(
        sha256_hex(&body),
        "fb988008408d4ede54e673e70045a2f8b9ce62ac869635f088354dc57311a98e"
    );
    let mut h = Sha256::new();
    for chunk in body.chunks(256) {
        h.update(chunk);
    }
    assert_eq!(
        h.finish_hex(),
        sha256_hex(&body),
        "256 B chunked update == one-shot"
    );
}

#[test]
fn chains_snapshot_per_block() {
    let t: Vec<u32> = (0..200).collect();
    let c = block_chains(&t, 64);
    assert_eq!(c.len(), 3); // 192 tokens of whole blocks
    assert_eq!(c[0], chain_of(&t[..64]));
    assert_eq!(c[2], chain_of(&t[..192]));
    assert_ne!(c[0], c[1]);
}

/// The invariant the production tier was violating: a blob is write-once, so the entry
/// must always attest the bytes that are actually on disk. A second body under one chain
/// used to rename the shard with *its* key over a file it never wrote, and every later
/// revive of that chain then died in verification - permanently, and silently for the
/// 10 of 35 states already poisoned this way.
#[test]
fn a_late_writer_keeps_the_index_on_disk() {
    let dir = std::env::temp_dir().join(format!("ct-test-{}", uuid::Uuid::new_v4()));
    let cfg = ConvDiskCfg {
        dir: dir.clone(),
        gib: 1.0,
        ttl_min: 0,
        restore: true,
        verify_threads: 1,
        state_stride: 8,
        pending_gib: 64.0,
        state_cache_mib: 0,
    };
    let sig = Signature {
        model: "test".into(),
        pack: "p".into(),
        digest: "d".into(),
        quant: "q".into(),
        block_bytes: 64,
        block_tokens: 64,
    };
    // `ConvTier::start` deliberately does not create its layout: production builds the
    // config through the opener that does. Mirror that here, because a missing `pending/`
    // makes every dump fail in the silent `Err` arm instead of in the assertions below.
    for sub in ["blocks", "states", "pending"] {
        fs::create_dir_all(dir.join(sub)).unwrap();
    }
    let tier =
        ConvTier::start(cfg, HashMap::new(), Foreign::default(), sig).expect("free directory");
    let chain = chain_of(&[7u32; 64]);
    let on_disk = state_path(&dir, &chain);
    let first = vec![1u8; 4096];
    dump_state(
        &tier.inner,
        StateJob {
            bytes: first.clone(),
            tokens: 64,
            chain: chain.clone(),
        },
        &mut HashSet::new(),
    );
    let key_first = sha256_hex(&first);
    assert_eq!(tier.inner.states.lock().unwrap()[&chain].key, key_first);

    dump_state(
        &tier.inner,
        StateJob {
            bytes: vec![2u8; 4096],
            tokens: 64,
            chain: chain.clone(),
        },
        &mut HashSet::new(),
    );
    let e = tier.inner.states.lock().unwrap()[&chain].clone();
    assert_eq!(
        e.bytes as usize,
        first.len(),
        "the loser's size may not be indexed"
    );
    assert_eq!(
        e.key, key_first,
        "the index must keep describing the bytes on disk"
    );
    assert_eq!(
        sha256_hex(&fs::read(&on_disk).unwrap()),
        e.key,
        "and match them"
    );
    assert_eq!(tier.inner.stats.index_conflicts.load(Ordering::Relaxed), 1);

    // The read path's half: an entry that stopped matching its blob is retired, file and
    // all, so the chain is free to be re-dumped instead of failing every future revive.
    fs::write(&on_disk, vec![3u8; 4096]).unwrap();
    tier.inner
        .states
        .lock()
        .unwrap()
        .get_mut(&chain)
        .unwrap()
        .key = "stale".into();
    tier.repair_state(&chain);
    assert!(tier.inner.states.lock().unwrap().get(&chain).is_none());
    assert!(!tier.inner.state_chains.lock().unwrap().contains(&chain));
    assert!(
        !on_disk.exists(),
        "the blob that cannot be attested goes with the entry"
    );
    assert_eq!(tier.inner.stats.states_repaired.load(Ordering::Relaxed), 1);
    assert!(
        tier.inner
            .extra_dirty
            .lock()
            .unwrap()
            .contains(&chain[..2].to_string())
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn scan_drops_missing_and_counts_foreign() {
    let dir = std::env::temp_dir().join(format!("ct-test-{}", uuid::Uuid::new_v4()));
    let cfg = ConvDiskCfg {
        dir: dir.clone(),
        gib: 1.0,
        ttl_min: 0,
        restore: true,
        verify_threads: 2,
        state_stride: 8,
        pending_gib: 64.0,
        state_cache_mib: 0,
    };
    boot(&dir, 1.0, 0, true, 2, 8, 64.0, 0).unwrap();
    let sig = Signature {
        model: "m".into(),
        pack: "p".into(),
        digest: "d".into(),
        quant: "q".into(),
        block_bytes: 8,
        block_tokens: 64,
    };
    let chain = "ab1234";
    fs::create_dir_all(dir.join("blocks").join("ab")).unwrap();
    fs::write(blob_path(&dir, chain), [7u8; 8]).unwrap();
    let m = Manifest {
        format: FORMAT,
        blocks: vec![
            BlockEntry {
                chain: chain.into(),
                key: "k".into(),
                prev: None,
                tokens: vec![1; 64],
                bytes: 8,
                sig: sig.clone(),
                last_used_ms: 0,
                hits: 0,
            },
            BlockEntry {
                chain: "ff0001".into(),
                key: "g".into(),
                prev: None,
                tokens: vec![2; 64],
                bytes: 8,
                sig: sig.clone(),
                last_used_ms: 0,
                hits: 0,
            },
            BlockEntry {
                chain: "cd0002".into(),
                key: "h".into(),
                prev: None,
                tokens: vec![3; 64],
                bytes: 8,
                sig: Signature {
                    model: "other".into(),
                    ..sig.clone()
                },
                last_used_ms: 0,
                hits: 0,
            },
        ],
        states: Vec::new(),
    };
    fs::write(dir.join(shard_name("ab")), serde_json::to_vec(&m).unwrap()).unwrap();
    // The foreign chain has a blob on the fly too: foreign means another signature, not
    // a hole, and its bytes must come back named rather than stranded.
    fs::create_dir_all(dir.join("blocks").join("cd")).unwrap();
    fs::write(blob_path(&dir, "cd0002"), [9u8; 8]).unwrap();
    let (map, foreign, st) = scan(&cfg, Some(&sig));
    assert_eq!(map.len(), 1);
    assert!(map.contains_key(chain));
    assert_eq!((st.blocks, st.missing, st.foreign), (1, 1, 1));
    assert_eq!(foreign.blocks.len(), 1);
    assert!(foreign.blocks.contains_key("cd0002"));
    assert_eq!(st.foreign_bytes, 8);
    // The scan's byte total is the directory, which is what the cap measures.
    assert_eq!(st.bytes, 16);
    // Without a live signature (the boot report) nothing is foreign: every named blob that
    // is really there counts as on disk, which is the point of that line.
    let (_, f0, st0) = scan(&cfg, None);
    assert!(f0.is_empty() && st0.foreign == 0);
    assert_eq!((st0.blocks, st0.missing, st0.bytes), (2, 1, 16));
    let _ = fs::remove_dir_all(&dir);
}

/// The AC922 incident: 264 GiB of blobs under a 128 GiB cap, with the boot line swearing
/// 34.1 GiB. `flush` rewrites a whole shard from what this boot indexes, so an entry the
/// live signature does not cover was dropped from the manifest while its blob stayed on the
/// fly - unreachable, invisible to the cap, and unbounded across geometry changes. A
/// neighbour's entries therefore ride through the rewrite and count toward the wall, and
/// when the wall is reached they are the LRU's first victims.
#[test]
fn a_foreign_entry_rides_through_flush_and_counts_to_the_cap() {
    let dir = std::env::temp_dir().join(format!("ct-test-{}", uuid::Uuid::new_v4()));
    for sub in ["blocks", "states", "pending"] {
        fs::create_dir_all(dir.join(sub)).unwrap();
    }
    fs::create_dir_all(dir.join("blocks").join("ab")).unwrap();
    let live = Signature {
        model: "test".into(),
        pack: "p".into(),
        digest: "d".into(),
        quant: "q".into(),
        block_bytes: 8,
        block_tokens: 64,
    };
    let other = Signature {
        model: "other".into(),
        ..live.clone()
    };
    let ours = BlockEntry {
        chain: "ab0001".into(),
        key: "k1".into(),
        prev: None,
        tokens: vec![1; 64],
        bytes: 8,
        sig: live.clone(),
        last_used_ms: 40,
        hits: 0,
    };
    let theirs = BlockEntry {
        chain: "ab0002".into(),
        key: "k2".into(),
        prev: None,
        tokens: vec![2; 64],
        bytes: 8,
        sig: other.clone(),
        last_used_ms: 10,
        hits: 0,
    };
    fs::write(blob_path(&dir, "ab0001"), [1u8; 8]).unwrap();
    fs::write(blob_path(&dir, "ab0002"), [2u8; 8]).unwrap();
    let m = Manifest {
        format: FORMAT,
        blocks: vec![ours, theirs],
        states: Vec::new(),
    };
    fs::write(dir.join(shard_name("ab")), serde_json::to_vec(&m).unwrap()).unwrap();
    // A wall exactly as wide as the two entries: nothing to trim, but a flush must not
    // lose the neighbour's row.
    let cfg = ConvDiskCfg {
        dir: dir.clone(),
        gib: 16.0 / (1u64 << 30) as f64,
        ttl_min: 0,
        restore: true,
        verify_threads: 1,
        state_stride: 8,
        pending_gib: 64.0,
        state_cache_mib: 0,
    };
    let (blocks, foreign, st) = scan(&cfg, Some(&live));
    assert_eq!((blocks.len(), foreign.blocks.len(), st.bytes), (1, 1, 16));
    let tier = ConvTier::start(cfg, blocks, foreign, live.clone()).unwrap();
    let mut dirty = HashSet::new();
    dirty.insert("ab".to_string());
    flush(&tier.inner, &mut dirty);
    let kept: Manifest =
        serde_json::from_slice(&fs::read(dir.join(shard_name("ab"))).unwrap()).unwrap();
    assert_eq!(
        kept.blocks.len(),
        2,
        "a shard rewrite may not un-index a neighbour"
    );
    assert!(
        kept.blocks
            .iter()
            .any(|e| e.chain == "ab0002" && e.sig == other)
    );
    assert!(dirty.is_empty());

    // Narrow the wall to one entry: the older bytes go, and the older bytes are theirs.
    // `take_writer`'s flock is one writer per directory, so the first tier goes first.
    tier.close();
    drop(tier);
    let cfg2 = ConvDiskCfg {
        dir: dir.clone(),
        gib: 8.0 / (1u64 << 30) as f64,
        ttl_min: 0,
        restore: true,
        verify_threads: 1,
        state_stride: 8,
        pending_gib: 64.0,
        state_cache_mib: 0,
    };
    let (blocks, foreign, _) = scan(&cfg2, Some(&live));
    let tier = ConvTier::start(cfg2, blocks, foreign, live).unwrap();
    let mut dirty = HashSet::new();
    trim(&tier.inner, &mut dirty);
    assert_eq!(
        *tier.inner.bytes.lock().unwrap(),
        8,
        "the wall is the directory, not our share"
    );
    assert!(tier.inner.foreign_blocks.lock().unwrap().is_empty());
    assert!(
        !blob_path(&dir, "ab0002").exists(),
        "a dropped entry takes its blob with it"
    );
    assert!(blob_path(&dir, "ab0001").exists(), "and leaves ours alone");
    assert!(dirty.contains("ab"));
    flush(&tier.inner, &mut dirty);
    let after: Manifest =
        serde_json::from_slice(&fs::read(dir.join(shard_name("ab"))).unwrap()).unwrap();
    assert_eq!(
        after
            .blocks
            .iter()
            .map(|e| e.chain.as_str())
            .collect::<Vec<_>>(),
        vec!["ab0001"]
    );
    let _ = fs::remove_dir_all(&dir);
}

/// What the live tier actually hit: an entry signed for the running pool whose blob is a
/// different length than that pool places - the shape of a dump interrupted by a geometry
/// change. `conv_hydrate_block` refuses it mid-placement, and a refusal aborted the *whole*
/// revive, so such a chain must not be in the walk at all.
#[test]
fn scan_drops_a_blob_the_pool_cannot_place() {
    let dir = std::env::temp_dir().join(format!("ct-test-{}", uuid::Uuid::new_v4()));
    let cfg = ConvDiskCfg {
        dir: dir.clone(),
        gib: 1.0,
        ttl_min: 0,
        restore: true,
        verify_threads: 2,
        state_stride: 8,
        pending_gib: 64.0,
        state_cache_mib: 0,
    };
    boot(&dir, 1.0, 0, true, 2, 8, 64.0, 0).unwrap();
    let sig = Signature {
        model: "m".into(),
        pack: "p".into(),
        digest: "d".into(),
        quant: "q".into(),
        block_bytes: 8,
        block_tokens: 64,
    };
    fs::create_dir_all(dir.join("blocks").join("ab")).unwrap();
    fs::create_dir_all(dir.join("states").join("ab")).unwrap();
    fs::write(blob_path(&dir, "ab0001"), [7u8; 8]).unwrap();
    fs::write(blob_path(&dir, "ab0002"), [7u8; 6]).unwrap();
    fs::write(state_path(&dir, "ab0001"), [9u8; 4096]).unwrap();
    let entry = |chain: &str, bytes: u64| BlockEntry {
        chain: chain.into(),
        key: "k".into(),
        prev: None,
        tokens: vec![1; 64],
        bytes,
        sig: sig.clone(),
        last_used_ms: 0,
        hits: 0,
    };
    let m = Manifest {
        format: FORMAT,
        blocks: vec![entry("ab0001", 8), entry("ab0002", 6)],
        states: vec![StateEntry {
            chain: "ab0001".into(),
            key: "s".into(),
            tokens: 64,
            bytes: 4096,
            sig: Signature {
                block_bytes: 6,
                ..sig.clone()
            },
            last_used_ms: 0,
            hits: 0,
        }],
    };
    fs::write(dir.join(shard_name("ab")), serde_json::to_vec(&m).unwrap()).unwrap();
    let (map, _foreign, st) = scan(&cfg, Some(&sig));
    assert_eq!(
        map.len(),
        1,
        "the short block is not hydratable: it may not enter the walk"
    );
    assert!(!map.contains_key("ab0002"));
    assert_eq!(
        (st.blocks, st.stranded),
        (1, 1),
        "the short blob is stranded, the good one lives"
    );
    // And the dead entry's blob must not be deleted behind the argument: `Foreign` carries
    // what this pool cannot use, so a shard rewrite cannot un-index a neighbour's cache.
    assert_eq!(
        st.states, 0,
        "a state signed for another geometry cannot apply here"
    );
    assert_eq!(
        st.foreign, 1,
        "that state is held by Foreign, not erased by the next flush"
    );
    assert_eq!(_foreign.states.len(), 1);
    let _ = fs::remove_dir_all(&dir);
}

/// `--conv-disk-gib` is compared against the tier's byte ledger by `trim`. Seeding it with
/// the block side alone let a directory sit a whole state tier over its cap and stay there
/// (measured on the AC922: 512 nominal against 744 on disk, 196 GiB of it invisible states).
#[test]
fn the_cap_ledger_seeds_with_both_sides() {
    let dir = std::env::temp_dir().join(format!("ct-test-{}", uuid::Uuid::new_v4()));
    for sub in ["blocks", "states", "pending"] {
        fs::create_dir_all(dir.join(sub).join("ab")).unwrap();
    }
    let cfg = ConvDiskCfg {
        dir: dir.clone(),
        gib: 1.0,
        ttl_min: 0,
        restore: true,
        verify_threads: 1,
        state_stride: 8,
        pending_gib: 64.0,
        state_cache_mib: 0,
    };
    let sig = Signature {
        model: "m".into(),
        pack: "p".into(),
        digest: "d".into(),
        quant: "q".into(),
        block_bytes: 8,
        block_tokens: 64,
    };
    let block = BlockEntry {
        chain: "ab0001".into(),
        key: "k".into(),
        prev: None,
        tokens: vec![1; 64],
        bytes: 8,
        sig: sig.clone(),
        last_used_ms: 0,
        hits: 0,
    };
    let state = StateEntry {
        chain: "ab0001".into(),
        key: "s".into(),
        tokens: 64,
        bytes: 4096,
        sig: sig.clone(),
        last_used_ms: 0,
        hits: 0,
    };
    // `start` re-reads the state sidecars from the manifest shards, not from the fly, so the
    // row has to be attested for the seed to see it: a state file no shard names is litter,
    // and litter is exactly what the cap is not supposed to be counting.
    fs::write(blob_path(&dir, "ab0001"), [7u8; 8]).unwrap();
    fs::write(state_path(&dir, "ab0001"), [9u8; 4096]).unwrap();
    let m = Manifest {
        format: FORMAT,
        blocks: vec![block.clone()],
        states: vec![state],
    };
    fs::write(dir.join(shard_name("ab")), serde_json::to_vec(&m).unwrap()).unwrap();
    let mut scanned = HashMap::new();
    scanned.insert(block.chain.clone(), block);
    let tier = ConvTier::start(cfg, scanned, Foreign::default(), sig).expect("free directory");
    assert_eq!(
        *tier.inner.bytes.lock().unwrap(),
        8 + 4096,
        "the wall counts states too"
    );
    tier.close();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn chain_run_agrees_and_stops() {
    let toks: Vec<u32> = (0..200).collect();
    let all = block_chains(&toks, 64);
    assert_eq!(all.len(), 3);
    // All present: the run counts every whole block, and hands back the same addresses.
    let (n, got) = chain_run(&toks, 64, |c| all.iter().any(|x| x == c));
    assert_eq!((n, got.as_slice()), (3, all.as_slice()));
    // The second chain missing: the run stops at one, with identical strings.
    let (n, got) = chain_run(&toks, 64, |c| c != all[1] && all.contains(&c.to_string()));
    assert_eq!((n, got.as_slice()), (1, &all[..1]));
    // A short tail chunk never joins the run, and the predicate must not be what stops it:
    // 200 tokens at block 64 is three whole blocks plus eight tokens, so accepting everything
    // still has to stop at three. (`toks[..192]` would be three exact blocks and prove
    // nothing.)
    assert_eq!(chain_run(&toks, 64, |_| true).0, 3);
    assert_eq!(chain_run(&toks, 64, |_| false).0, 0);
}

/// A format-3 manifest (no `pack` in its signatures) enters the index re-signed with
/// the live fingerprint - the tier survives the upgrade - while a live-pack mismatch
/// is still foreign, and a v4 entry from another pack never matches.
#[test]
fn scan_migrates_v3_and_gates_by_pack() {
    let dir = std::env::temp_dir().join(format!("ct-test-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(dir.join("blocks").join("ab")).unwrap();
    let cfg = ConvDiskCfg {
        dir: dir.clone(),
        gib: 1.0,
        ttl_min: 0,
        restore: true,
        verify_threads: 2,
        state_stride: 8,
        pending_gib: 0.0,
        state_cache_mib: 0,
    };
    let legacy = Signature {
        model: "m".into(),
        pack: String::new(),
        digest: "d".into(),
        quant: "q".into(),
        block_bytes: 8,
        block_tokens: 64,
    };
    let live = Signature {
        pack: "p-live".into(),
        ..legacy.clone()
    };
    let other = Signature {
        pack: "p-other".into(),
        ..legacy.clone()
    };
    fs::write(dir.join("blocks").join("ab").join("ab1234.bin"), [7u8; 8]).unwrap();
    let m = Manifest {
        format: FORMAT_LEGACY,
        blocks: vec![
            BlockEntry {
                chain: "ab1234".into(),
                key: "k".into(),
                prev: None,
                tokens: vec![1, 2],
                bytes: 8,
                sig: legacy.clone(),
                last_used_ms: 1,
                hits: 0,
            },
            BlockEntry {
                chain: "ab5678".into(),
                key: "k".into(),
                prev: None,
                tokens: vec![3, 4],
                bytes: 8,
                sig: other.clone(),
                last_used_ms: 1,
                hits: 0,
            },
        ],
        states: Vec::new(),
    };
    fs::write(dir.join(shard_name("ab")), serde_json::to_vec(&m).unwrap()).unwrap();
    let (blocks, _foreign, st) = scan(&cfg, Some(&live));
    assert_eq!(blocks.len(), 1);
    assert_eq!(st.migrated, 1);
    assert_eq!(st.foreign, 1);
    assert_eq!(blocks["ab1234"].sig, live);
    // A v4 manifest indexes only live-pack entries: a different pack is foreign, and
    // an empty pack (which only a v3 writer ever produced) is no longer trusted.
    let mut v4ok = m.blocks[0].clone();
    v4ok.sig = live.clone();
    let v4other = m.blocks[1].clone();
    let mut v4blank = m.blocks[0].clone();
    v4blank.chain = "ab4321".into();
    let m4 = Manifest {
        format: FORMAT,
        blocks: vec![v4ok, v4other, v4blank],
        states: Vec::new(),
    };
    fs::write(dir.join(shard_name("ab")), serde_json::to_vec(&m4).unwrap()).unwrap();
    let (blocks, _foreign, st) = scan(&cfg, Some(&live));
    assert_eq!(blocks.len(), 1);
    assert_eq!(st.migrated, 0);
    assert_eq!(st.foreign, 2);
    let _ = fs::remove_dir_all(&dir);
}

/// The fingerprint follows the file's bytes where the signature must: head or tail
/// changes move it, an unrelated rename of the same bytes does not (name is hashed,
/// so a rename DOES move it - by design: the path is part of the model's identity).
#[test]
fn pack_fingerprint_tracks_content() {
    let dir = std::env::temp_dir().join(format!("ct-test-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&dir).unwrap();
    let f = dir.join("model-00001-of-00001.gguf");
    fs::write(&f, vec![1u8; 1 << 18]).unwrap();
    let a = pack_fingerprint(&f);
    assert!(!a.is_empty());
    let mut bytes = vec![1u8; 1 << 18];
    bytes[(1 << 18) - 8..].copy_from_slice(&[9u8; 8][..]);
    fs::write(&f, &bytes).unwrap();
    let b = pack_fingerprint(&f);
    assert_ne!(a, b, "a tail change must move the fingerprint");
    // Split shards all count: touching a sibling moves the whole fingerprint.
    fs::write(&f, vec![1u8; 1 << 18]).unwrap();
    let s = dir.join("model-00002-of-00002.gguf");
    fs::write(&s, vec![3u8; 1 << 17]).unwrap();
    let c = pack_fingerprint(&f);
    fs::write(&s, vec![4u8; 1 << 17]).unwrap();
    let d = pack_fingerprint(&f);
    assert_ne!(c, d, "a shard change must move the fingerprint");
    assert_eq!(
        shard_stem("model-00001-of-00002.gguf").as_deref(),
        Some("model")
    );
    assert_eq!(shard_stem("plain.gguf"), None);
    let _ = fs::remove_dir_all(&dir);
}

/// The verified-state cache holds its budget, orders by use, and is off at 0.
#[test]
fn state_cache_is_lru_and_holds_the_budget() {
    // The log identity is a prefix, and it must never split a character: chain and key are
    // hex here, but the function is called on strings this file does not own.
    assert_eq!(ident("0123456789abcdef"), "0123456789ab");
    assert_eq!(ident("abc"), "abc");
    assert_eq!(ident("ééééééééééééé"), "éééééééééééé");
    let entry = vec![7u8; 2 << 20];
    // 5 MiB of budget, 2 MiB states: the third put must evict the least-recently-used.
    let mut c = StateCache::new(5);
    c.put("a", "ka", Arc::new(entry.clone()));
    c.put("b", "kb", Arc::new(entry.clone()));
    assert_eq!(c.bytes, 4 << 20);
    assert!(c.get("a", "ka").is_some(), "a held state must come back");
    // The touch above makes `b` the oldest, so `c` evicts `b` and not `a`.
    c.put("c", "kc", Arc::new(entry.clone()));
    assert_eq!(c.bytes, 4 << 20, "the budget must hold after the eviction");
    assert!(
        c.get("b", "kb").is_none(),
        "the least recently used state is the one evicted"
    );
    assert!(c.get("a", "ka").is_some() && c.get("c", "kc").is_some());
    // Re-putting a held (chain, key) is a no-op, not a second copy of the same bytes.
    c.put("a", "ka", Arc::new(entry.clone()));
    assert_eq!(c.bytes, 4 << 20, "a duplicate put must not double-count");
    c.drop_chain("c");
    assert!(c.get("c", "kc").is_none(), "the dropped chain is gone");
    assert!(c.get("a", "ka").is_some(), "other chains are untouched");
    assert_eq!(c.bytes, 2 << 20, "drop_chain must recompute the ledger");
    // Two keys for one chain are two facts: `drop_chain` clears the whole chain, which is
    // what `trim` needs when the tier no longer has an index entry to name either.
    let mut d = StateCache::new(64);
    d.put("x", "k1", Arc::new(entry.clone()));
    d.put("x", "k2", Arc::new(entry.clone()));
    assert!(d.get("x", "k1").is_some() && d.get("x", "k2").is_some());
    d.drop_chain("x");
    assert!(d.get("x", "k1").is_none() && d.get("x", "k2").is_none());
    assert_eq!(d.bytes, 0, "the ledger must reach zero with the chain");
    // One state larger than the whole budget still survives: a small budget is not a
    // second way to say off, so the loop keeps the newest entry rather than emptying.
    let mut t = StateCache::new(1);
    t.put("big", "k", Arc::new(entry.clone()));
    assert!(
        t.get("big", "k").is_some(),
        "an over-budget single state must not self-evict"
    );
    t.put("next", "k", Arc::new(vec![7u8; 1 << 20]));
    assert!(t.get("big", "k").is_none() && t.get("next", "k").is_some());
    assert_eq!(
        t.bytes,
        1 << 20,
        "the eviction must return the ledger to the budget"
    );
    // 0 is off: nothing is held, so every revive reads and hashes exactly as today.
    let mut off = StateCache::default();
    off.put("a", "ka", Arc::new(entry));
    assert!(off.get("a", "ka").is_none());
    assert_eq!(off.bytes, 0);
}

#[test]
fn revive_unit_is_the_grid_else_the_step() {
    // A DGX Spark's default steps: 16,384-token steps on a 4,096-token grid.
    assert_eq!(revive_unit(4096, 16384, 64), 4096);
    // No grid: the step itself.
    assert_eq!(revive_unit(0, 2048, 64), 2048);
    // A step that is no multiple of a block: the least common multiple.
    assert_eq!(revive_unit(0, 1000, 64), 8000);
    assert_eq!(revive_unit(0, 0, 64), 64);
}

#[test]
fn revive_point_stops_at_the_last_aligned_state() {
    // The 28,811-token prompt: 450 whole blocks on disk, states after 320, 448 and 450
    // blocks (20,480, 28,672 and 28,800 tokens). On a 4,096-token unit the revive stops at
    // 448 blocks, the last grid cell's start, not at 450.
    let states = [320usize, 448, 450];
    let has = |i: usize| states.contains(&i);
    assert_eq!(revive_point(0, 450, 64, 4096, has), 448);
    // Memory already holds 448 blocks: nothing aligned past it, no revive.
    assert_eq!(revive_point(448, 450, 64, 4096, has), 448);
    // Without the 28,672 state the walk goes back to 20,480.
    assert_eq!(
        revive_point(0, 450, 64, 4096, |i| i == 320 || i == 450),
        320
    );
    // A model without recurrent state stops at the last aligned block.
    assert_eq!(revive_point(0, 450, 64, 4096, |_| true), 448);
    // A unit of one block is the old walk: the deepest state.
    assert_eq!(revive_point(0, 450, 64, 64, has), 450);
}

#[test]
fn snapshot_due_follows_the_step_that_ran() {
    // Two stages, paged attention: a lone 6,000-token prompt runs pipelined as 4,096 + 1,904
    // with 512-token chunks. The first step's end is a revive point; by the 512-token step
    // alone it was not, and the prompt's end never is.
    assert!(snapshot_due(4096, 6000, 4096, 512, 512));
    assert!(!snapshot_due(4096, 6000, 512, 512, 512));
    assert!(!snapshot_due(6000, 6000, 1904, 512, 512));
    // 10,000 tokens: 4,096 + 4,096 + 1,808. Only the second end has the rest within a step.
    assert!(!snapshot_due(4096, 10000, 4096, 512, 512));
    assert!(snapshot_due(8192, 10000, 4096, 512, 512));
    // A DGX Spark's 28,811-token prompt on a 4,096-token grid: the last cell's start, not
    // the block boundary past it.
    assert!(snapshot_due(28672, 28811, 4096, 16384, 4096));
    assert!(!snapshot_due(28800, 28811, 128, 16384, 4096));
    // The default step still counts when a shared step ran smaller.
    assert!(snapshot_due(4096, 6000, 1024, 2048, 1024));
}

#[test]
fn lent_cut_leaves_a_lent_rest() {
    // Two V100s, expert cache lent to a lone prompt from 2,048 tokens, 512-token unit: one
    // big step would hold the whole prompt.
    assert_eq!(lent_cut(0, 28811, 512, 2048), Some(26624));
    assert!(snapshot_due(26624, 28811, 26624, 512, 512));
    assert_eq!(lent_cut(0, 9003, 512, 2048), Some(6656));
    assert_eq!(lent_cut(0, 6046, 512, 2048), Some(3584));
    // The resumed rest (and the cold run's second step) is not cut again.
    assert_eq!(lent_cut(26624, 28811, 512, 2048), None);
    // A prompt whose rest would not fit in the step before it: no cut (no snapshot there).
    assert_eq!(lent_cut(0, 4000, 512, 2048), None);
    assert_eq!(lent_cut(0, 4096, 512, 2048), Some(2048));
    // A revive that resumed early still cuts where the rest is lent and fits.
    assert_eq!(lent_cut(8192, 28811, 512, 2048), Some(26624));
    assert_eq!(lent_cut(0, 1000, 512, 2048), None);
}

/// The prompt steps a lone lent prompt runs (`Worker::plan` with the tier on, no prefix saves):
/// the big step's cap, then `--prefill-even`'s equal steps.
fn lent_plan(prompt_len: usize, unit: usize, min_rest: usize, prefill_even: bool) -> Vec<usize> {
    let max_batch = 262_144;
    let mut steps = Vec::new();
    let mut n_past = 0;
    while n_past < prompt_len {
        let take = lent_cap(max_batch, n_past, prompt_len, unit, min_rest, prefill_even);
        let take = if prefill_even {
            crate::engine::lm::even::even_take(prompt_len - n_past, take, 16)
        } else {
            take
        };
        let end = (n_past + take).min(prompt_len);
        steps.push(end - n_past);
        n_past = end;
    }
    steps
}

#[test]
fn lent_cap_keeps_prefill_even_in_one_step() {
    // The cut: two steps, the first ends at a unit multiple (where the snapshot lands).
    assert_eq!(lent_plan(28811, 512, 2048, false), vec![26624, 2187]);
    assert_eq!(lent_plan(9003, 512, 2048, false), vec![6656, 2347]);
    // `--prefill-even`: no cut, one step as before (no step end the tier could save at).
    assert_eq!(lent_plan(28811, 512, 2048, true), vec![28811]);
    assert_eq!(lent_plan(9003, 512, 2048, true), vec![9003]);
    assert_eq!(lent_cap(262_144, 0, 28811, 512, 2048, true), 262_144);
    // A smaller cap than the cut stays.
    assert_eq!(lent_cap(8192, 0, 28811, 512, 2048, false), 8192);
}

#[test]
fn plan_tag_retires_the_one_step_blocks() {
    // Lending from 2,048 tokens: the cut plan's blocks carry the tag, the old one-step
    // plan's (untagged digest) do not match and count as foreign.
    assert_eq!(plan_tag(2048, false), "-lc2048");
    // Another lend threshold cuts elsewhere: another tag.
    assert_ne!(plan_tag(4096, false), plan_tag(2048, false));
    // No cut: the plan is as before, the digest too.
    assert_eq!(plan_tag(2048, true), "");
    assert_eq!(plan_tag(0, false), "");
    assert_eq!(plan_tag(usize::MAX, false), "");

    let dir = std::env::temp_dir().join(format!("ct-test-{}", uuid::Uuid::new_v4()));
    let cfg = ConvDiskCfg {
        dir: dir.clone(),
        gib: 1.0,
        ttl_min: 0,
        restore: true,
        verify_threads: 2,
        state_stride: 8,
        pending_gib: 64.0,
        state_cache_mib: 0,
    };
    boot(&dir, 1.0, 0, true, 2, 8, 64.0, 0).unwrap();
    let old = Signature {
        model: "m".into(),
        pack: "p".into(),
        digest: "8-8-pk3".into(),
        quant: "q".into(),
        block_bytes: 8,
        block_tokens: 64,
    };
    let live = Signature {
        digest: format!("8-8-pk3{}", plan_tag(2048, false)),
        ..old.clone()
    };
    let chain = "ab1234";
    fs::create_dir_all(dir.join("blocks").join("ab")).unwrap();
    fs::write(blob_path(&dir, chain), [7u8; 8]).unwrap();
    let m = Manifest {
        format: FORMAT,
        blocks: vec![BlockEntry {
            chain: chain.into(),
            key: "k".into(),
            prev: None,
            tokens: vec![1; 64],
            bytes: 8,
            sig: old.clone(),
            last_used_ms: 0,
            hits: 0,
        }],
        states: Vec::new(),
    };
    fs::write(dir.join(shard_name("ab")), serde_json::to_vec(&m).unwrap()).unwrap();
    let (map, foreign, st) = scan(&cfg, Some(&live));
    assert!(
        map.is_empty(),
        "an old one-step block may not serve the cut plan"
    );
    assert!(foreign.blocks.contains_key(chain));
    assert_eq!(st.foreign, 1);
    // The old binary's own signature still reads it (a downgrade keeps its cache).
    let (map, _, _) = scan(&cfg, Some(&old));
    assert!(map.contains_key(chain));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn det_salt_keeps_the_default_addresses() {
    let t: Vec<u32> = (0..200).collect();
    // Without --deterministic: no salt, the addresses of before.
    let none = det_salt(false, t.len());
    assert!(none.is_empty());
    assert_eq!(block_chains_salted(&none, &t, 64), block_chains(&t, 64));
    assert_eq!(chain_of_salted(&none, &t[..128]), chain_of(&t[..128]));
    assert_eq!(det_tag(false, "plan"), "");
    // Salted: other addresses, per prompt length, and the walk and the state agree.
    let salt = det_salt(true, t.len());
    let c = block_chains_salted(&salt, &t, 64);
    assert_eq!(c.len(), 3);
    assert_ne!(c[0], block_chains(&t, 64)[0]);
    assert_ne!(c, block_chains_salted(&det_salt(true, 201), &t, 64));
    assert_eq!(c[1], chain_of_salted(&salt, &t[..128]));
    let (n, run) = chain_run_salted(&salt, &t, 64, |x| c.iter().any(|y| y == x));
    assert_eq!((n, run), (3, c));
    // Other step settings: another digest.
    assert!(det_tag(true, "512 512").starts_with("-det"));
    assert_ne!(det_tag(true, "512 512"), det_tag(true, "512 1024"));
    // Only a lone prompt's steps feed the tier under --deterministic.
    assert!(det_step_fit(true, 0, 1));
    assert!(!det_step_fit(true, 1, 1));
    assert!(!det_step_fit(true, 0, 2));
    assert!(det_step_fit(false, 3, 2));
}

/// The step ends a lone lent prompt reaches from `n_past` (`lent_plan` from a resume).
fn lent_ends(n_past: usize, prompt_len: usize) -> Vec<usize> {
    let mut ends = Vec::new();
    let mut at = n_past;
    while at < prompt_len {
        at = (at + lent_cap(262_144, at, prompt_len, 512, 2048, false)).min(prompt_len);
        ends.push(at);
    }
    ends
}

/// What a lone prompt `w` leaves on the tier (salted for `det`): its blocks, and the states at
/// its step ends that [`snapshot_due`] takes (two V100s, lent expert cache, 512-token unit).
fn written(w: &[u32], det: bool) -> (HashSet<String>, HashSet<String>) {
    let salt = det_salt(det, w.len());
    let blocks = block_chains_salted(&salt, w, 64).into_iter().collect();
    let mut states = HashSet::new();
    let mut at = 0;
    for end in lent_ends(0, w.len()) {
        if snapshot_due(end, w.len(), end - at, 512, 512) {
            states.insert(chain_of_salted(&salt, &w[..end]));
        }
        at = end;
    }
    (blocks, states)
}

/// Where prompt `p` resumes from the tier, as `HydrateTask::plan` walks it.
fn resumes_at(p: &[u32], det: bool, tier: &(HashSet<String>, HashSet<String>)) -> usize {
    let salt = det_salt(det, p.len());
    let (n, chains) = chain_run_salted(&salt, p, 64, |c| tier.0.contains(c));
    let m = n.min((p.len() - 1) / 64);
    revive_point(0, m, 64, 512, |i| tier.1.contains(&chains[i - 1])) * 64
}

#[test]
fn det_revive_runs_the_cold_steps() {
    let a: Vec<u32> = (0..28_811u32)
        .map(|i| i.wrapping_mul(2_654_435_761) % 151_000)
        .collect();
    // The same prompt again (a retry, a rerun after a restart): it resumes where its cold run
    // ended a step, and the rest runs the cold run's last step.
    let cold = lent_ends(0, a.len());
    assert_eq!(cold, vec![26_624, 28_811]);
    let tier = written(&a, true);
    let at = resumes_at(&a, true, &tier);
    assert_eq!(at, 26_624);
    assert!(cold.contains(&at));
    assert_eq!(
        lent_ends(at, a.len()),
        cold[cold.iter().position(|&e| e == at).unwrap() + 1..]
    );
    // A longer prompt over the same prefix (a chat's next turn) cuts its one lent step
    // elsewhere (37,888), so its cold run computes the shared prefix in another step: A's
    // blocks are not its cold bits. Unsalted, the walk would revive it from A's state at
    // 26,624, which is no step end of its cold run.
    let b: Vec<u32> = a.iter().copied().chain(1..=11_189).collect();
    let cold_b = lent_ends(0, b.len());
    assert_eq!(cold_b, vec![37_888, 40_000]);
    let shared = written(&a, false);
    let unsalted = resumes_at(&b, false, &shared);
    assert_eq!(unsalted, 26_624);
    assert!(!cold_b.contains(&unsalted));
    // Under --deterministic the length salts every address: B finds nothing of A's and runs
    // cold, the steps above.
    assert_eq!(resumes_at(&b, true, &tier), 0);
    // B's own revive, once a lone run of B wrote it, resumes at B's own cut.
    let tier_b = written(&b, true);
    assert_eq!(resumes_at(&b, true, &tier_b), 37_888);
}

/// A tier directory with `blocks`/`states`/`pending` and one `ab` shard holding `m`.
fn tier_dir(m: &Manifest) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ct-test-{}", uuid::Uuid::new_v4()));
    for sub in ["blocks", "states", "pending"] {
        fs::create_dir_all(dir.join(sub)).unwrap();
    }
    fs::create_dir_all(dir.join("blocks").join("ab")).unwrap();
    fs::create_dir_all(dir.join("states").join("ab")).unwrap();
    fs::write(dir.join(shard_name("ab")), serde_json::to_vec(m).unwrap()).unwrap();
    dir
}

fn tier_cfg(dir: &Path) -> ConvDiskCfg {
    ConvDiskCfg {
        dir: dir.to_path_buf(),
        gib: 1.0,
        ttl_min: 0,
        restore: true,
        verify_threads: 1,
        state_stride: 8,
        pending_gib: 64.0,
        state_cache_mib: 0,
    }
}

/// A restart under other `--deterministic` step settings (another `det_tag`) over the same
/// directory: the old run's block and state sit at the addresses the new cold run writes, and
/// the scan marks them foreign. The writer must put its own bytes there, not sign the old ones
/// with the new signature (a later revive would then return the old step plan's bytes). The
/// same holds without `--deterministic` for any foreign signature (another model, pack or
/// lent-cut plan): chains are token addresses and collide across all of them. A file nobody
/// attests (a draining boot's not yet flushed write) is still adopted, as before.
#[test]
fn a_foreign_file_is_replaced_not_adopted() {
    let live = Signature {
        model: "test".into(),
        pack: "p".into(),
        digest: format!("8-8{}", det_tag(true, "512 512 micro 256")),
        quant: "q".into(),
        block_bytes: 8,
        block_tokens: 64,
    };
    let old = Signature {
        digest: format!("8-8{}", det_tag(true, "512 512 micro 128")),
        ..live.clone()
    };
    let m = Manifest {
        format: FORMAT,
        blocks: vec![BlockEntry {
            chain: "ab0001".into(),
            key: sha256_hex(&[9u8; 8]),
            prev: None,
            tokens: vec![1; 64],
            bytes: 8,
            sig: old.clone(),
            last_used_ms: 10,
            hits: 0,
        }],
        states: vec![StateEntry {
            chain: "ab0002".into(),
            key: sha256_hex(&[9u8; 16]),
            tokens: 64,
            bytes: 16,
            sig: old,
            last_used_ms: 10,
            hits: 0,
        }],
    };
    let dir = tier_dir(&m);
    fs::write(blob_path(&dir, "ab0001"), [9u8; 8]).unwrap();
    fs::write(state_path(&dir, "ab0002"), [9u8; 16]).unwrap();
    // Unattested: no manifest row names it.
    fs::write(blob_path(&dir, "ab0003"), [7u8; 8]).unwrap();
    let cfg = tier_cfg(&dir);
    let (blocks, foreign, st) = scan(&cfg, Some(&live));
    assert_eq!((blocks.len(), st.foreign, st.bytes), (0, 2, 24));
    let tier = ConvTier::start(cfg, blocks, foreign, live.clone()).unwrap();

    let ours = [5u8; 8];
    let host = |b: &[u8; 8]| Slice {
        ptr: b.as_ptr() as usize,
        len: b.len(),
        mem: Mem::Host,
    };
    let mut dirty = HashSet::new();
    let mut streams = HashMap::new();
    for chain in ["ab0001", "ab0003"] {
        dump_block(
            &tier.inner,
            &mut streams,
            BlockJob {
                id: 0,
                slices: vec![host(&ours)],
                tokens: vec![1; 64],
                chain: chain.into(),
                prev: None,
            },
            &mut dirty,
        );
    }
    let state = vec![6u8; 16];
    dump_state(
        &tier.inner,
        StateJob {
            bytes: state.clone(),
            tokens: 64,
            chain: "ab0002".into(),
        },
        &mut dirty,
    );

    // The foreign block and state: our bytes on disk, our key, our signature.
    let b = tier.block("ab0001").expect("ours now");
    assert_eq!(fs::read(blob_path(&dir, "ab0001")).unwrap(), ours);
    assert_eq!(
        (b.key.as_str(), &b.sig),
        (sha256_hex(&ours).as_str(), &live)
    );
    let s = tier.state("ab0002").expect("ours now");
    assert_eq!(fs::read(state_path(&dir, "ab0002")).unwrap(), state);
    assert_eq!(
        (s.key.as_str(), &s.sig),
        (sha256_hex(&state).as_str(), &live)
    );
    assert!(tier.inner.foreign_blocks.lock().unwrap().is_empty());
    assert!(tier.inner.foreign_states.lock().unwrap().is_empty());
    // The unattested file: adopted under its own bytes' key, as before (one index conflict).
    let a = tier.block("ab0003").unwrap();
    assert_eq!(a.key, sha256_hex(&[7u8; 8]));
    assert_eq!(fs::read(blob_path(&dir, "ab0003")).unwrap(), [7u8; 8]);
    assert_eq!(tier.inner.stats.index_conflicts.load(Ordering::Relaxed), 1);
    // The ledger counts each file once: the replaced ones moved from their side to ours.
    assert_eq!(*tier.inner.bytes.lock().unwrap(), 8 + 16 + 8);

    // And it lasts: the flushed shard names only ours, which a rescan takes as live.
    flush(&tier.inner, &mut dirty);
    tier.close();
    drop(tier);
    let (blocks, foreign, st) = scan(&tier_cfg(&dir), Some(&live));
    assert_eq!((blocks.len(), st.states, foreign.count()), (2, 1, 0));
    assert_eq!(blocks["ab0001"].key, sha256_hex(&ours));
    let _ = fs::remove_dir_all(&dir);
}

/// A revive-only boot writes nothing, so the only manifest change it makes is the recency its
/// revives refresh. `touch` marks those shards dirty and the writer's flush (here the one at
/// close) carries the new clock to disk; a restart then evicts by it, not by the write times.
#[test]
fn a_touch_survives_a_restart() {
    let live = Signature {
        model: "test".into(),
        pack: "p".into(),
        digest: "d".into(),
        quant: "q".into(),
        block_bytes: 8,
        block_tokens: 64,
    };
    let m = Manifest {
        format: FORMAT,
        blocks: vec![BlockEntry {
            chain: "ab0001".into(),
            key: sha256_hex(&[1u8; 8]),
            prev: None,
            tokens: vec![1; 64],
            bytes: 8,
            sig: live.clone(),
            last_used_ms: 40,
            hits: 0,
        }],
        states: vec![StateEntry {
            chain: "ab0001".into(),
            key: sha256_hex(&[2u8; 16]),
            tokens: 64,
            bytes: 16,
            sig: live.clone(),
            last_used_ms: 40,
            hits: 0,
        }],
    };
    let dir = tier_dir(&m);
    fs::write(blob_path(&dir, "ab0001"), [1u8; 8]).unwrap();
    fs::write(state_path(&dir, "ab0001"), [2u8; 16]).unwrap();
    let (blocks, foreign, _) = scan(&tier_cfg(&dir), Some(&live));
    let tier = ConvTier::start(tier_cfg(&dir), blocks, foreign, live.clone()).unwrap();
    // Nothing is written this boot: the touch alone has to reach the manifest. (Not checked
    // on `extra_dirty` itself: the writer drains it on its own clock.)
    tier.touch(&["ab0001".to_string()]);
    tier.close();
    drop(tier);
    let kept: Manifest =
        serde_json::from_slice(&fs::read(dir.join(shard_name("ab"))).unwrap()).unwrap();
    assert!(
        kept.blocks[0].last_used_ms > 40,
        "the block's touch reached disk"
    );
    assert!(kept.states[0].last_used_ms > 40, "and the state's");
    let (blocks, _, _) = scan(&tier_cfg(&dir), Some(&live));
    assert!(blocks["ab0001"].last_used_ms > 40);
    // The sighting rides the manifest too: protection survives the restart it was earned for.
    assert_eq!(kept.blocks[0].hits, 1);
    assert_eq!(kept.states[0].hits, 1);
    let (b2, f2, _) = scan(&tier_cfg(&dir), Some(&live));
    assert_eq!(
        b2["ab0001"].hits, 1,
        "the sighting came back on the next boot's scan"
    );
    let tier2 = ConvTier::start(tier_cfg(&dir), b2, f2, live.clone()).unwrap();
    tier2.touch(&["ab0001".to_string()]);
    tier2.close();
    drop(tier2);
    let kept2: Manifest =
        serde_json::from_slice(&fs::read(dir.join(shard_name("ab"))).unwrap()).unwrap();
    assert_eq!(kept2.blocks[0].hits, 2, "sightings accumulate across boots");
    let _ = fs::remove_dir_all(&dir);
}

/// The production shape (§63.1): a second revive sighting protects an entry. A cold storm
/// lands megabytes of blocks a scan reads once - under a clock-only wall their fresh write
/// times bury the resident set, which by then holds the oldest clocks, and the working set is
/// what dies first. Under the segment ranking the one-pass entries are what churns out.
#[test]
fn a_second_sighting_shields_the_working_set_from_a_cold_scan() {
    let dir = std::env::temp_dir().join(format!("ct-test-{}", uuid::Uuid::new_v4()));
    for sub in ["blocks", "states", "pending"] {
        fs::create_dir_all(dir.join(sub).join("ab")).unwrap();
    }
    let mib = 1u64 << 20;
    let sig = Signature {
        model: "m".into(),
        pack: "p".into(),
        digest: "d".into(),
        quant: "q".into(),
        block_bytes: 8,
        block_tokens: 64,
    };
    let block = |chain: &str, hits: u32, bytes: u64, clock: u64| BlockEntry {
        chain: chain.into(),
        key: "k".into(),
        prev: None,
        tokens: vec![1; 64],
        bytes,
        sig: sig.clone(),
        last_used_ms: clock,
        hits,
    };
    fs::write(blob_path(&dir, "abold"), vec![7u8; 900 * 1024]).unwrap();
    fs::write(blob_path(&dir, "abnew"), vec![7u8; 300 * 1024]).unwrap();
    let mut scanned = HashMap::new();
    for e in [
        block("abold", 2, 900 * 1024, 10), // two sightings: protected, older clock
        block("abnew", 0, 300 * 1024, 20), // a single write: probationary, fresher clock
    ] {
        scanned.insert(e.chain.clone(), e);
    }
    let m = Manifest {
        format: FORMAT,
        blocks: scanned.values().cloned().collect(),
        states: vec![],
    };
    fs::write(dir.join(shard_name("ab")), serde_json::to_vec(&m).unwrap()).unwrap();
    let cfg = ConvDiskCfg {
        dir: dir.clone(),
        gib: 1.0 * mib as f64 / (1u64 << 30) as f64,
        ttl_min: 0,
        restore: true,
        verify_threads: 1,
        state_stride: 8,
        pending_gib: 64.0,
        state_cache_mib: 0,
    };
    let tier = ConvTier::start(cfg, scanned, Foreign::default(), sig).expect("free directory");
    let mut dirty = HashSet::new();
    trim(&tier.inner, &mut dirty);
    let b = tier.inner.blocks.lock().unwrap();
    assert!(
        b.contains_key("abold"),
        "the working set outlives the scan's bytes under a clock-only wall"
    );
    assert!(
        !b.contains_key("abnew"),
        "the one-pass entry churns out first"
    );
    drop(b);
    tier.close();
    let _ = fs::remove_dir_all(&dir);
}

/// The other production shape (§63.1): a cap full of state sidecars, and a chain that dies
/// whole. Sidecars go first once they hold >= STATE_PARTITION of the cap - a revive walks
/// blocks, never sidecars, and the 07-30 tier was 512.0 GiB of sidecars with 41 blocks under
/// it - and a retired block cascades its descendants: the walk stops at its first miss, so a
/// block behind a dead ancestor is quota named by nobody.
#[test]
fn trim_partitions_states_and_cascades_orphans() {
    let dir = std::env::temp_dir().join(format!("ct-test-{}", uuid::Uuid::new_v4()));
    for sub in ["blocks", "states", "pending"] {
        fs::create_dir_all(dir.join(sub).join("ab")).unwrap();
    }
    let mib = 1u64 << 20;
    let sig = Signature {
        model: "m".into(),
        pack: "p".into(),
        digest: "d".into(),
        quant: "q".into(),
        block_bytes: 8,
        block_tokens: 64,
    };
    let block = |chain: &str, prev: Option<String>, clock: u64, bytes: u64| BlockEntry {
        chain: chain.into(),
        key: "k".into(),
        prev,
        tokens: vec![1; 64],
        bytes,
        sig: sig.clone(),
        last_used_ms: clock,
        hits: 0,
    };
    let state = |chain: &str, bytes: u64, clock: u64| StateEntry {
        chain: chain.into(),
        key: "s".into(),
        tokens: 64,
        bytes,
        sig: sig.clone(),
        last_used_ms: clock,
        hits: 0,
    };
    // Pass one: a 1.5 MiB cap held 2.0 MiB - a fresh 1.2 MiB sidecar (80% of the cap) plus a
    // two-block chain (400 KiB each) with the oldest clocks. Clock order alone would bury the
    // chain; the partition gauge kills the sidecar pile and the blocks the walk needs live.
    for (c, n) in [("ab0001", 400 * 1024), ("ab0002", 400 * 1024)] {
        fs::write(blob_path(&dir, c), vec![7u8; n]).unwrap();
    }
    fs::write(state_path(&dir, "ab0003"), vec![9u8; 1200 * 1024]).unwrap();
    let mut scanned = HashMap::new();
    for e in [
        block("ab0001", None, 10, 400 * 1024),
        block("ab0002", Some("ab0001".into()), 20, 400 * 1024),
    ] {
        scanned.insert(e.chain.clone(), e);
    }
    let m = Manifest {
        format: FORMAT,
        blocks: scanned.values().cloned().collect(),
        states: vec![state("ab0003", 1200 * 1024, 30)],
    };
    fs::write(dir.join(shard_name("ab")), serde_json::to_vec(&m).unwrap()).unwrap();
    let cfg = ConvDiskCfg {
        dir: dir.clone(),
        gib: 1.5 * mib as f64 / (1u64 << 30) as f64,
        ttl_min: 0,
        restore: true,
        verify_threads: 1,
        state_stride: 8,
        pending_gib: 64.0,
        state_cache_mib: 0,
    };
    let tier = ConvTier::start(
        cfg.clone(),
        scanned.clone(),
        Foreign::default(),
        sig.clone(),
    )
    .expect("free dir");
    let mut dirty = HashSet::new();
    trim(&tier.inner, &mut dirty);
    assert!(
        !tier.inner.states.lock().unwrap().contains_key("ab0003"),
        "the sidecar pile is what the cap was full of"
    );
    let b = tier.inner.blocks.lock().unwrap();
    assert!(
        b.contains_key("ab0001") && b.contains_key("ab0002"),
        "the blocks the next walk needs outlive the sidecars behind the partition gauge"
    );
    drop(b);
    tier.close();
    drop(tier);
    // Pass two: the same files with the sidecar under the gauge (300 KiB of a 1 MiB cap) and
    // the cap below the chain: the clock-oldest probationary block dies, its tail cascades
    // with it, and the sidecar - which no chain walk needs - is what is left.
    fs::write(blob_path(&dir, "ab0001"), vec![7u8; 512 * 1024]).unwrap();
    fs::write(blob_path(&dir, "ab0002"), vec![7u8; 512 * 1024]).unwrap();
    fs::write(state_path(&dir, "ab0003"), vec![9u8; 300 * 1024]).unwrap();
    let mut scanned2 = HashMap::new();
    for e in [
        block("ab0001", None, 10, 512 * 1024),
        block("ab0002", Some("ab0001".into()), 20, 512 * 1024),
    ] {
        scanned2.insert(e.chain.clone(), e);
    }
    let m = Manifest {
        format: FORMAT,
        blocks: scanned2.values().cloned().collect(),
        states: vec![state("ab0003", 300 * 1024, 5)],
    };
    fs::write(dir.join(shard_name("ab")), serde_json::to_vec(&m).unwrap()).unwrap();
    let cfg2 = ConvDiskCfg {
        gib: 1.0 * mib as f64 / (1u64 << 30) as f64,
        ..cfg.clone()
    };
    let tier = ConvTier::start(cfg2, scanned2, Foreign::default(), sig).expect("free dir");
    let mut dirty = HashSet::new();
    trim(&tier.inner, &mut dirty);
    let b = tier.inner.blocks.lock().unwrap();
    assert!(
        !b.contains_key("ab0001"),
        "the oldest probationary block dies under the cap"
    );
    assert!(
        !b.contains_key("ab0002"),
        "a chain cut retires its orphans with it"
    );
    drop(b);
    assert_eq!(*tier.inner.bytes.lock().unwrap(), 300 * 1024);
    assert!(
        tier.inner.states.lock().unwrap().contains_key("ab0003"),
        "300 KiB of sidecars does not trip the partition gauge, and fits once the chain dies"
    );
    tier.close();
    let _ = fs::remove_dir_all(&dir);
}
/// Review follow-up (capacity victim): a dead block's cascade must settle its bytes
/// before the loop picks the next victim, or unrelated sessions die for the debt the
/// cascade would pay.
#[test]
fn trim_drains_the_cascade_before_the_next_victim() {
    let dir = std::env::temp_dir().join(format!("ct-test-{}", uuid::Uuid::new_v4()));
    for sub in ["blocks", "states", "pending"] {
        fs::create_dir_all(dir.join(sub).join("ab")).unwrap();
    }
    let sig = Signature {
        model: "m".into(),
        pack: "p".into(),
        digest: "d".into(),
        quant: "q".into(),
        block_bytes: 8,
        block_tokens: 64,
    };
    let block = |chain: &str, prev: Option<String>, clock: u64, hits: u32, bytes: u64| BlockEntry {
        chain: chain.into(),
        key: "k".into(),
        prev,
        tokens: vec![1; 64],
        bytes,
        sig: sig.clone(),
        last_used_ms: clock,
        hits,
    };
    // A (oldest probationary) owns the child B; C and D are unrelated roots. The cap
    // leaves room for two of the three chains, and only the cascade's bytes make the
    // debt payable by A+B alone: deferring it past the cap check evicts C for nothing.
    let mut scanned = HashMap::new();
    for e in [
        block("ab000a", None, 10, 0, 400 * 1024),
        block("ab000b", Some("ab000a".into()), 20, 3, 400 * 1024),
        block("ab000c", None, 30, 0, 400 * 1024),
        block("ab000d", None, 40, 0, 400 * 1024),
    ] {
        fs::write(blob_path(&dir, &e.chain), vec![7u8; e.bytes as usize]).unwrap();
        scanned.insert(e.chain.clone(), e);
    }
    let m = Manifest {
        format: FORMAT,
        blocks: scanned.values().cloned().collect(),
        states: vec![],
    };
    fs::write(dir.join(shard_name("ab")), serde_json::to_vec(&m).unwrap()).unwrap();
    let cfg = ConvDiskCfg {
        dir: dir.clone(),
        gib: 1000.0 * 1024.0 / (1u64 << 30) as f64,
        ttl_min: 0,
        restore: true,
        verify_threads: 1,
        state_stride: 8,
        pending_gib: 64.0,
        state_cache_mib: 0,
    };
    let tier = ConvTier::start(cfg, scanned, Foreign::default(), sig).expect("free dir");
    let mut dirty = HashSet::new();
    trim(&tier.inner, &mut dirty);
    let b = tier.inner.blocks.lock().unwrap();
    assert!(
        !b.contains_key("ab000a") && !b.contains_key("ab000b"),
        "A and its chain die"
    );
    assert!(
        b.contains_key("ab000c") && b.contains_key("ab000d"),
        "the cascade pays the debt: unrelated roots survive"
    );
    drop(b);
    assert_eq!(*tier.inner.bytes.lock().unwrap(), 800 * 1024);
    tier.close();
    let _ = fs::remove_dir_all(&dir);
}

/// Review follow-up (stranded chains): a repair that retired an intermediate block
/// leaves its descendants named under a parent no index row holds. No victim's cascade
/// reaches them, so the sweep must: a block whose prev names nothing live, nothing
/// foreign, and nothing pending is quota nobody can ever read again.
#[test]
fn trim_sweeps_chains_stranded_by_a_midchain_repair() {
    let dir = std::env::temp_dir().join(format!("ct-test-{}", uuid::Uuid::new_v4()));
    for sub in ["blocks", "states", "pending"] {
        fs::create_dir_all(dir.join(sub).join("ab")).unwrap();
    }
    let sig = Signature {
        model: "m".into(),
        pack: "p".into(),
        digest: "d".into(),
        quant: "q".into(),
        block_bytes: 8,
        block_tokens: 64,
    };
    let block = |chain: &str, prev: Option<String>, clock: u64, bytes: u64| BlockEntry {
        chain: chain.into(),
        key: "k".into(),
        prev,
        tokens: vec![1; 64],
        bytes,
        sig: sig.clone(),
        last_used_ms: clock,
        hits: 0,
    };
    // A exists at scan time; the read repair retires it before this trim pass. B names
    // A as its parent, C names B: B is stranded, C is unreachable behind B. The cap
    // sweep alone could cover, so E is only at risk if the stranded reclaim is forgotten.
    let mut scanned = HashMap::new();
    for e in [
        block("ab000e", None, 10, 400 * 1024),
        block("ab000b", Some("ab000a".into()), 20, 400 * 1024),
        block("ab000c", Some("ab000b".into()), 30, 400 * 1024),
    ] {
        fs::write(blob_path(&dir, &e.chain), vec![7u8; e.bytes as usize]).unwrap();
        scanned.insert(e.chain.clone(), e);
    }
    fs::write(blob_path(&dir, "ab000a"), vec![7u8; 400 * 1024]).unwrap();
    scanned.insert("ab000a".into(), block("ab000a", None, 5, 400 * 1024));
    let m = Manifest {
        format: FORMAT,
        blocks: scanned.values().cloned().collect(),
        states: vec![],
    };
    fs::write(dir.join(shard_name("ab")), serde_json::to_vec(&m).unwrap()).unwrap();
    let cfg = ConvDiskCfg {
        dir: dir.clone(),
        gib: 1000.0 * 1024.0 / (1u64 << 30) as f64,
        ttl_min: 0,
        restore: true,
        verify_threads: 1,
        state_stride: 8,
        pending_gib: 64.0,
        state_cache_mib: 0,
    };
    let tier = ConvTier::start(cfg, scanned, Foreign::default(), sig).expect("free dir");
    tier.repair_block("ab000a");
    let mut dirty = HashSet::new();
    trim(&tier.inner, &mut dirty);
    let b = tier.inner.blocks.lock().unwrap();
    assert!(
        !b.contains_key("ab000b") && !b.contains_key("ab000c"),
        "a chain stranded by a mid-chain repair is reclaimed whole, child cascades with it"
    );
    assert!(
        b.contains_key("ab000e"),
        "the stranded sweep runs before capacity selection: B+C settle the cap debt, so no
         live session has to die for bytes nobody can read again"
    );
    drop(b);
    assert_eq!(*tier.inner.bytes.lock().unwrap(), 400 * 1024);
    tier.close();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cascade_terminates_on_a_cyclic_prev_manifest() {
    // A hand-edited or corrupt shard can name prev pointers in a cycle. The sweep must visit
    // each chain at most once instead of requeueing forever: the test passing at all is the
    // assertion (an unbounded walk would hang the suite until timeout).
    let dir = std::env::temp_dir().join(format!("ct-test-{}", uuid::Uuid::new_v4()));
    for sub in ["blocks", "states", "pending"] {
        fs::create_dir_all(dir.join(sub).join("ab")).unwrap();
    }
    let sig = Signature {
        model: "m".into(),
        pack: "p".into(),
        digest: "d".into(),
        quant: "q".into(),
        block_bytes: 8,
        block_tokens: 64,
    };
    let block = |chain: &str, prev: &str, clock: u64, bytes: u64| BlockEntry {
        chain: chain.into(),
        key: "k".into(),
        prev: Some(prev.into()),
        tokens: vec![1; 64],
        bytes,
        sig: sig.clone(),
        last_used_ms: clock,
        hits: 0,
    };
    // X -> Y -> Z -> X: a root-less cycle plus one real victim to trigger the cascade.
    let mut scanned = HashMap::new();
    for e in [
        block("ab000x", "ab000z", 10, 400 * 1024),
        block("ab000y", "ab000x", 20, 400 * 1024),
        block("ab000z", "ab000y", 30, 400 * 1024),
    ] {
        fs::write(blob_path(&dir, &e.chain), vec![7u8; e.bytes as usize]).unwrap();
        scanned.insert(e.chain.clone(), e);
    }
    let m = Manifest {
        format: FORMAT,
        blocks: scanned.values().cloned().collect(),
        states: vec![],
    };
    fs::write(dir.join(shard_name("ab")), serde_json::to_vec(&m).unwrap()).unwrap();
    let cfg = ConvDiskCfg {
        dir: dir.clone(),
        gib: 1000.0 * 1024.0 / (1u64 << 30) as f64,
        ttl_min: 0,
        restore: true,
        verify_threads: 1,
        state_stride: 8,
        pending_gib: 64.0,
        state_cache_mib: 0,
    };
    // 1.2 MiB held against a 1000 KiB cap: the sweep must take at least one victim, walk the
    // cycle, and return. If `cascade` had no visited set this call would spin forever.
    let tier = ConvTier::start(cfg, scanned, Foreign::default(), sig).expect("free dir");
    let mut dirty = HashSet::new();
    trim(&tier.inner, &mut dirty);
    tier.close();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn stranded_sweep_spares_children_of_an_in_flight_dump() {
    // A parent claimed for a dump has no index entry yet - `queue_blocks` claims the chain
    // before the writer makes it real - so the sweep must read that as in flight, not as a
    // stranded chain. The shard under test names only B: A is exactly the claimed-but-not-yet-
    // indexed case. With TTL age fresh and the cap untripped, the sweep is the only thing
    // trim() can do, so a lost `pending` check shows up as B disappearing.
    let dir = std::env::temp_dir().join(format!("ct-test-{}", uuid::Uuid::new_v4()));
    for sub in ["blocks", "states", "pending"] {
        fs::create_dir_all(dir.join(sub).join("ab")).unwrap();
    }
    let sig = Signature {
        model: "m".into(),
        pack: "p".into(),
        digest: "d".into(),
        quant: "q".into(),
        block_bytes: 8,
        block_tokens: 64,
    };
    let now = now_ms();
    let b = BlockEntry {
        chain: "ab000b".into(),
        key: "k".into(),
        prev: Some("ab000a".into()),
        tokens: vec![1; 64],
        bytes: 400 * 1024,
        sig: sig.clone(),
        last_used_ms: now,
        hits: 0,
    };
    fs::write(blob_path(&dir, &b.chain), vec![7u8; b.bytes as usize]).unwrap();
    let mut scanned = HashMap::new();
    scanned.insert(b.chain.clone(), b);
    let m = Manifest {
        format: FORMAT,
        blocks: vec![scanned["ab000b"].clone()],
        states: vec![],
    };
    fs::write(dir.join(shard_name("ab")), serde_json::to_vec(&m).unwrap()).unwrap();
    let cfg = ConvDiskCfg {
        dir: dir.clone(),
        gib: 64.0,
        ttl_min: 1,
        restore: true,
        verify_threads: 1,
        state_stride: 8,
        pending_gib: 64.0,
        state_cache_mib: 0,
    };
    let tier = ConvTier::start(cfg, scanned, Foreign::default(), sig).expect("free dir");
    // Start clears pending/ (interrupted writes from a previous boot), so stage the in-flight
    // dump after the tier owns the directory: A's file exists, A is not indexed.
    fs::write(dir.join("pending").join("ab000a.bin"), vec![7u8; 8]).unwrap();
    let mut dirty = HashSet::new();
    trim(&tier.inner, &mut dirty);
    let bs = tier.inner.blocks.lock().unwrap();
    assert!(
        bs.contains_key("ab000b"),
        "B's parent is an in-flight dump, not a loss: the writer's own pass indexes A and B \
         revives normally afterwards"
    );
    drop(bs);
    tier.close();
    let _ = fs::remove_dir_all(&dir);
}

/// A stop (#1473): what is on disk when [`ConvTier::stop_by`]'s time comes is in the index of the
/// next start, the rest of the queue is dropped with its block references given back, and nothing
/// half-written is left. With time to spare, or without a limit, the whole queue is written.
#[test]
fn a_stop_drops_the_queue_when_its_time_is_up() {
    let live = Signature {
        model: "m".into(),
        pack: "p".into(),
        digest: "d".into(),
        quant: "q".into(),
        block_bytes: 8,
        block_tokens: 64,
    };
    let bytes = [[1u8; 8], [2u8; 8], [3u8; 8]];
    let job = |i: usize| BlockJob {
        id: i as u32,
        slices: vec![Slice {
            ptr: bytes[i].as_ptr() as usize,
            len: 8,
            mem: Mem::Host,
        }],
        tokens: vec![1; 64],
        chain: format!("ab000{i}"),
        prev: (i > 0).then(|| format!("ab000{}", i - 1)),
    };
    let state = |i: usize| StateJob {
        bytes: vec![9; 16],
        tokens: 64,
        chain: format!("ab000{i}"),
    };
    let hour = Duration::from_secs(3600);
    for (limit, blocks, states) in [
        (Some(Duration::ZERO), 1, 0),
        (Some(hour), 3, 1),
        (None, 3, 1),
    ] {
        let dir = tier_dir(&Manifest {
            format: FORMAT,
            blocks: vec![],
            states: vec![],
        });
        // No ceiling on the queue: its byte count still has to be right.
        let cfg = ConvDiskCfg {
            pending_gib: 0.0,
            ..tier_cfg(&dir)
        };
        let tier = ConvTier::start(cfg, HashMap::new(), Foreign::default(), live.clone()).unwrap();
        tier.queue_blocks(vec![job(0)]);
        let mut acks = Vec::new();
        while acks.is_empty() {
            std::thread::sleep(Duration::from_millis(5));
            acks = tier.drain_acks();
        }
        if let Some(limit) = limit {
            tier.stop_by(Instant::now() + limit);
        }
        tier.queue_blocks(vec![job(1), job(2)]);
        tier.queue_state(state(2));
        tier.close();
        acks.extend(tier.drain_acks());
        acks.sort_unstable();
        assert_eq!(acks, [0, 1, 2], "every block reference comes back");
        assert_eq!(tier.stats_snapshot().pending_bytes, 0);
        drop(tier);

        let (found, foreign, st) = scan(&tier_cfg(&dir), Some(&live));
        assert_eq!((found.len(), st.missing), (blocks, 0), "{limit:?}");
        assert!(foreign.is_empty());
        for (chain, e) in &found {
            assert!(read_verified(&dir, chain, &e.key, 8).is_some());
        }
        let kept: Manifest =
            serde_json::from_slice(&fs::read(dir.join(shard_name("ab"))).unwrap()).unwrap();
        assert_eq!(kept.states.len(), states, "{limit:?}");
        assert_eq!(fs::read_dir(dir.join("pending")).unwrap().count(), 0);
        let _ = fs::remove_dir_all(&dir);
    }
}

/// A dump past `--conv-disk-pending-gib` is skipped, not taken for stored: its chain can be queued
/// again.
#[test]
fn a_skipped_dump_can_be_queued_again() {
    let live = Signature {
        model: "m".into(),
        pack: "p".into(),
        digest: "d".into(),
        quant: "q".into(),
        block_bytes: 8,
        block_tokens: 64,
    };
    let bytes = [7u8; 8];
    let job = || BlockJob {
        id: 5,
        slices: vec![Slice {
            ptr: bytes.as_ptr() as usize,
            len: 8,
            mem: Mem::Host,
        }],
        tokens: vec![1; 64],
        chain: "ab0005".into(),
        prev: None,
    };
    let dir = tier_dir(&Manifest {
        format: FORMAT,
        blocks: vec![],
        states: vec![],
    });
    let cfg = ConvDiskCfg {
        // Four bytes: less than one block.
        pending_gib: 4.0 / (1u64 << 30) as f64,
        ..tier_cfg(&dir)
    };
    let tier = ConvTier::start(cfg, HashMap::new(), Foreign::default(), live).unwrap();
    for tries in 1..=2 {
        tier.queue_blocks(vec![job()]);
        assert_eq!(tier.drain_acks(), [5]);
        let skipped = tier.inner.stats.dumps_backpressured.load(Ordering::Relaxed);
        assert_eq!(skipped, tries, "try {tries} was not looked at");
        assert!(tier.inner.chains.lock().unwrap().is_empty());
    }
    assert_eq!(tier.stats_snapshot().pending_bytes, 0);
    tier.close();
    drop(tier);
    let _ = fs::remove_dir_all(&dir);
}

/// #1496: a poisoned sequence's blocks and states go, those stored and those still queued; its
/// prefix that stays and other chains are kept.
#[test]
fn forget_drops_stored_and_queued_chains() {
    let sig = Signature {
        model: "m".into(),
        pack: "p".into(),
        digest: "d".into(),
        quant: "q".into(),
        block_bytes: 8,
        block_tokens: 64,
    };
    let bytes = [[1u8; 8], [2u8; 8], [3u8; 8]];
    let chain = |i: usize| format!("ab000{i}");
    let job = |i: usize| BlockJob {
        id: i as u32,
        slices: vec![Slice {
            ptr: bytes[i].as_ptr() as usize,
            len: 8,
            mem: Mem::Host,
        }],
        tokens: vec![1; 64],
        chain: chain(i),
        prev: (i > 0).then(|| chain(i - 1)),
    };
    let dir = tier_dir(&Manifest {
        format: FORMAT,
        blocks: vec![],
        states: vec![],
    });
    let cfg = tier_cfg(&dir);
    let tier = ConvTier::start(cfg, HashMap::new(), Foreign::default(), sig.clone()).unwrap();
    tier.queue_blocks(vec![job(0), job(1)]);
    let mut acks = Vec::new();
    while acks.len() < 2 {
        std::thread::sleep(Duration::from_millis(5));
        acks.extend(tier.drain_acks());
    }
    tier.queue_blocks(vec![job(2)]);
    tier.queue_state(StateJob {
        bytes: vec![9; 16],
        tokens: 64,
        chain: chain(2),
    });
    tier.forget(vec![chain(1), chain(2)]);
    tier.close();
    assert_eq!(tier.drain_acks(), [2], "its block reference comes back");
    drop(tier);
    let (found, _, st) = scan(&tier_cfg(&dir), Some(&sig));
    assert_eq!(found.keys().collect::<Vec<_>>(), [&chain(0)]);
    assert_eq!(st.missing, 0);
    let kept: Manifest =
        serde_json::from_slice(&fs::read(dir.join(shard_name("ab"))).unwrap()).unwrap();
    assert_eq!((kept.blocks.len(), kept.states.len()), (1, 0));
    assert!(!blob_path(&dir, &chain(1)).exists() && !state_path(&dir, &chain(2)).exists());
    let _ = fs::remove_dir_all(&dir);
}

/// Blocks kept before TurboQuant's fitted scale carry the bare types and stay foreign; those of the
/// other cache types keep their signature.
#[test]
fn only_turboquant_blocks_name_their_scale() {
    use crate::model::core::{KvType, KvTypes};
    let plain = |t: KvTypes| format!("{t:?}");
    let of = |k, v| KvTypes { k, v };
    for t in [of(KvType::F16, KvType::F16), of(KvType::Q8_0, KvType::Q4_0)] {
        assert_eq!(quant_tag(t), plain(t));
    }
    for t in [of(KvType::Tq4, KvType::Tq4), of(KvType::F16, KvType::Tq3)] {
        assert_ne!(quant_tag(t), plain(t));
    }
}
