use super::*;
use crate::kv::BlockTable;
use proptest::prelude::*;

fn insert(cache: &mut RadixCache, pool: &mut BlockPool, tokens: &[u32]) -> Vec<BlockId> {
    let mut table = BlockTable::new();
    table.append(pool, tokens.len() as u32).unwrap();
    let blocks = table.blocks().to_vec();
    cache.insert(pool, tokens, &blocks);
    table.release(pool);
    blocks
}

fn check_match(cache: &mut RadixCache, tokens: &[u32], expected: &[BlockId]) {
    let matched = cache.match_prefix(tokens);
    assert_eq!(matched.blocks, expected);
    assert_eq!(matched.num_tokens, expected.len() as u32 * cache.block_size);
    cache.unlock(&matched);
}

#[test]
fn insert_match_and_duplicate_preserve_original_ownership() {
    let mut pool = BlockPool::new(12, 2);
    let mut cache = RadixCache::new(2);
    check_match(&mut cache, &[1, 2], &[]);
    let blocks = insert(&mut cache, &mut pool, &[1, 2, 3, 4, 5, 6]);
    assert_eq!(cache.nodes.len(), 2, "a new path is one compressed edge");
    assert_eq!(cache.cached_blocks(), 3);
    let duplicates = insert(&mut cache, &mut pool, &[1, 2, 3, 4, 5, 6]);
    for block in duplicates {
        assert_eq!(pool.ref_count(block), 0);
    }
    for &block in &blocks {
        assert_eq!(pool.ref_count(block), 1);
    }
    check_match(&mut cache, &[1, 2, 3, 4, 5, 6, 7, 8], &blocks);
    check_match(&mut cache, &[], &[]);
    check_match(&mut cache, &[1, 9], &[]);
    assert_eq!(cache.evict(&mut pool, 1), 3, "whole edges are evicted");
    assert_eq!(cache.cached_blocks(), 0);
    assert_eq!(pool.free_blocks(), 12);
}

#[test]
fn divergence_splits_only_at_full_block_boundaries() {
    let mut pool = BlockPool::new(12, 2);
    let mut cache = RadixCache::new(2);
    let a = insert(&mut cache, &mut pool, &[1, 2, 3, 4, 5, 6]);
    let b = insert(&mut cache, &mut pool, &[1, 2, 3, 9, 7, 8]);
    assert_eq!(cache.nodes.len(), 4);
    assert_eq!(cache.cached_blocks(), 5);
    assert_eq!(pool.ref_count(b[0]), 0);
    check_match(&mut cache, &[1, 2, 3, 4, 5, 6], &a);
    check_match(&mut cache, &[1, 2, 3, 9, 7, 8], &[a[0], b[1], b[2]]);
    check_match(&mut cache, &[1, 2, 3, 5], &a[..1]);
    assert_eq!(cache.evict(&mut pool, u32::MAX), 5);
    assert_eq!(pool.free_blocks(), 12);
}

#[test]
fn partial_last_blocks_are_neither_stored_nor_matched() {
    let mut pool = BlockPool::new(8, 2);
    let mut cache = RadixCache::new(2);
    insert(&mut cache, &mut pool, &[1]);
    assert_eq!(cache.cached_blocks(), 0);
    let blocks = insert(&mut cache, &mut pool, &[1, 2, 3, 4, 5]);
    assert_eq!(cache.cached_blocks(), 2);
    assert_eq!(pool.ref_count(blocks[2]), 0);
    check_match(&mut cache, &[1, 2, 3, 4, 5, 6], &blocks[..2]);
    check_match(&mut cache, &[1, 2, 3], &blocks[..1]);
    check_match(&mut cache, &[1], &[]);
}

#[test]
fn locks_survive_insert_and_match_splits_and_unlock_independently() {
    let mut pool = BlockPool::new(16, 1);
    let mut cache = RadixCache::new(1);
    let blocks = insert(&mut cache, &mut pool, &[1, 2, 3, 4]);
    let full = cache.match_prefix(&[1, 2, 3, 4]);
    let prefix = cache.match_prefix(&[1, 2]);
    let another = cache.match_prefix(&[1, 2]);
    insert(&mut cache, &mut pool, &[1, 8, 9]);
    assert_eq!(cache.evict(&mut pool, u32::MAX), 2);
    assert_eq!(cache.cached_blocks(), 4);
    cache.unlock(&full);
    assert_eq!(cache.evict(&mut pool, u32::MAX), 2);
    assert_eq!(cache.cached_blocks(), 2);
    cache.unlock(&prefix);
    assert_eq!(cache.evict(&mut pool, u32::MAX), 0);
    check_match(&mut cache, &[1, 2, 3, 4], &blocks[..2]);
    cache.unlock(&another);
    assert_eq!(cache.evict(&mut pool, u32::MAX), 2);
    assert_eq!(pool.free_blocks(), 16);
}

#[test]
fn matching_a_short_prefix_leaves_the_suffix_evictable() {
    let mut pool = BlockPool::new(8, 1);
    let mut cache = RadixCache::new(1);
    let blocks = insert(&mut cache, &mut pool, &[1, 2, 3, 4]);
    let prefix = cache.match_prefix(&[1, 2]);
    assert_eq!(cache.evict(&mut pool, 1), 2);
    assert_eq!(prefix.blocks, blocks[..2]);
    assert_eq!(cache.cached_blocks(), 2);
    cache.unlock(&prefix);
    assert_eq!(cache.evict(&mut pool, 1), 2);
}

#[test]
fn lru_refreshes_matches_and_inserts_and_reconsiders_parent_leaves() {
    let mut pool = BlockPool::new(16, 1);
    let mut cache = RadixCache::new(1);
    let a = insert(&mut cache, &mut pool, &[1, 2]);
    let b = insert(&mut cache, &mut pool, &[1, 3]);
    let c = insert(&mut cache, &mut pool, &[4]);
    check_match(&mut cache, &[1, 2], &a);
    assert_eq!(cache.evict(&mut pool, 1), 1);
    assert_eq!(pool.ref_count(b[1]), 0);
    insert(&mut cache, &mut pool, &[4]);
    assert_eq!(cache.evict(&mut pool, 2), 2);
    for block in a {
        assert_eq!(pool.ref_count(block), 0);
    }
    check_match(&mut cache, &[4], &c);
    assert_eq!(cache.evict(&mut pool, 0), 0);
    assert_eq!(cache.cached_blocks(), 1);
}

#[test]
fn eviction_counts_only_blocks_returned_to_the_pool() {
    let mut pool = BlockPool::new(8, 1);
    let mut cache = RadixCache::new(1);
    let mut table = BlockTable::new();
    table.append(&mut pool, 2).unwrap();
    cache.insert(&mut pool, &[1, 2], table.blocks());
    let freeable = insert(&mut cache, &mut pool, &[3]);
    assert_eq!(cache.evict(&mut pool, 1), 1);
    assert_eq!(cache.cached_blocks(), 0);
    assert_eq!(pool.ref_count(freeable[0]), 0);
    for &block in table.blocks() {
        assert_eq!(pool.ref_count(block), 1);
    }
    cache.insert(&mut pool, &[1, 2], table.blocks());
    assert_eq!(cache.evict(&mut pool, 1), 0);
    assert_eq!(cache.cached_blocks(), 0);
    table.release(&mut pool);
    assert_eq!(pool.free_blocks(), 8);
}

#[test]
#[should_panic(expected = "block size must be nonzero")]
fn zero_block_size_is_rejected() {
    RadixCache::new(0);
}

// Independent flat-prefix oracle. Every complete prefix maps to its final block.
// Endpoints record historical split boundaries only, so eviction can remove the
// same whole edges without using the implementation's tree or traversal.
#[derive(Default)]
struct Reference {
    blocks: HashMap<Vec<u32>, BlockId>,
    access: HashMap<Vec<u32>, u64>,
    locks: HashMap<Vec<u32>, u32>,
    endpoints: HashMap<Vec<u32>, usize>,
    next_id: usize,
    tick: u64,
}

impl Reference {
    fn endpoint(&mut self, tokens: &[u32]) {
        if !tokens.is_empty() && !self.endpoints.contains_key(tokens) {
            self.next_id += 1;
            self.endpoints.insert(tokens.to_vec(), self.next_id);
        }
    }

    fn walk(&mut self, tokens: &[u32], size: usize) -> usize {
        self.tick += 1;
        let mut matched = 0;
        for end in (size..=tokens.len()).step_by(size) {
            if !self.blocks.contains_key(&tokens[..end]) {
                break;
            }
            self.access.insert(tokens[..end].to_vec(), self.tick);
            matched = end;
        }
        self.endpoint(&tokens[..matched]);
        matched
    }

    fn insert(&mut self, tokens: &[u32], blocks: &[BlockId], size: usize) {
        self.walk(tokens, size);
        let full = tokens.len() / size * size;
        for end in (size..=full).step_by(size) {
            self.blocks
                .entry(tokens[..end].to_vec())
                .or_insert(blocks[end / size - 1]);
            self.access.insert(tokens[..end].to_vec(), self.tick);
            self.locks.entry(tokens[..end].to_vec()).or_default();
        }
        self.endpoint(&tokens[..full]);
    }

    fn match_prefix(&mut self, tokens: &[u32], size: usize) -> (Vec<BlockId>, Vec<u32>) {
        let matched = self.walk(tokens, size);
        let mut blocks = Vec::new();
        for end in (size..=matched).step_by(size) {
            blocks.push(self.blocks[&tokens[..end]]);
            *self.locks.get_mut(&tokens[..end]).unwrap() += 1;
        }
        (blocks, tokens[..matched].to_vec())
    }

    fn unlock(&mut self, tokens: &[u32], size: usize) {
        for end in (size..=tokens.len()).step_by(size) {
            *self.locks.get_mut(&tokens[..end]).unwrap() -= 1;
        }
    }

    fn evict(&mut self, n: u32, tables: &[BlockTable], size: usize) -> u32 {
        let mut freed = 0;
        while freed < n {
            let leaf = self
                .endpoints
                .iter()
                .filter(|(key, _)| {
                    self.locks[*key] == 0
                        && !self
                            .endpoints
                            .keys()
                            .any(|other| other.len() > key.len() && other.starts_with(key))
                })
                .min_by_key(|(key, id)| (self.access[*key], **id))
                .map(|(key, _)| key.clone());
            let Some(leaf) = leaf else { break };
            let parent_len = self
                .endpoints
                .keys()
                .filter(|key| key.len() < leaf.len() && leaf.starts_with(key))
                .map(Vec::len)
                .max()
                .unwrap_or(0);
            self.endpoints.remove(&leaf);
            for end in (parent_len + size..=leaf.len()).step_by(size) {
                let key = &leaf[..end];
                let block = self.blocks.remove(key).unwrap();
                self.access.remove(key);
                self.locks.remove(key);
                if !self.blocks.values().any(|&b| b == block)
                    && !tables.iter().any(|table| table.blocks().contains(&block))
                {
                    freed += 1;
                }
            }
        }
        freed
    }
}

fn assert_invariants(
    cache: &RadixCache,
    reference: &Reference,
    pool: &BlockPool,
    tables: &[BlockTable],
    total: u32,
) {
    let mut actual = HashMap::new();
    let mut stack = vec![(0, Vec::new())];
    let mut visited = 0;
    while let Some((id, prefix)) = stack.pop() {
        visited += 1;
        let node = &cache.nodes[&id];
        assert_eq!(
            node.tokens.len(),
            node.blocks.len() * cache.block_size as usize
        );
        if id != 0 {
            assert!(!node.blocks.is_empty());
        }
        let mut key = prefix;
        for (chunk, &block) in node
            .tokens
            .chunks_exact(cache.block_size as usize)
            .zip(&node.blocks)
        {
            key.extend_from_slice(chunk);
            assert!(actual.insert(key.clone(), block).is_none());
            assert_eq!(node.locks, reference.locks[&key]);
            assert_eq!(node.last_access, reference.access[&key]);
        }
        for (first_block, &child) in &node.children {
            assert_eq!(cache.nodes[&child].parent, id);
            assert_eq!(
                first_block,
                &cache.nodes[&child].tokens[..cache.block_size as usize]
            );
            stack.push((child, key.clone()));
        }
    }
    assert_eq!(visited, cache.nodes.len());
    assert_eq!(actual, reference.blocks);
    assert_eq!(cache.cached_blocks() as usize, reference.blocks.len());
    let mut owners = vec![0; total as usize];
    for &block in reference
        .blocks
        .values()
        .chain(tables.iter().flat_map(|t| t.blocks()))
    {
        owners[block.0 as usize] += 1;
    }
    assert_eq!(
        pool.free_blocks() as usize + owners.iter().filter(|&&n| n > 0).count(),
        total as usize
    );
    for (id, count) in owners.into_iter().enumerate() {
        assert_eq!(pool.ref_count(BlockId(id as u32)), count);
    }
}

proptest! {
    #[test]
    fn random_operations_match_flat_prefix_reference(
        size in 1u32..5,
        operations in prop::collection::vec(
            (0u8..6, 0usize..4, prop::collection::vec(0u32..3, 0..17), 0u32..8), 1..200),
    ) {
        const TOTAL: u32 = 48;
        let mut pool = BlockPool::new(TOTAL, size);
        let mut cache = RadixCache::new(size);
        let mut reference = Reference::default();
        let mut tables: Vec<_> = (0..4).map(|_| BlockTable::new()).collect();
        let mut table_tokens = vec![Vec::new(); 4];
        let mut matches: Vec<Option<(PrefixMatch, Vec<u32>)>> = (0..4).map(|_| None).collect();
        for (op, index, tokens, amount) in operations {
            match op {
                0 => {
                    std::mem::take(&mut tables[index]).release(&mut pool);
                    table_tokens[index].clear();
                    if tables[index].append(&mut pool, tokens.len() as u32).is_ok() {
                        cache.insert(&mut pool, &tokens, tables[index].blocks());
                        reference.insert(&tokens, tables[index].blocks(), size as usize);
                        table_tokens[index] = tokens;
                    }
                }
                1 => {
                    if let Some((m, key)) = matches[index].take() {
                        cache.unlock(&m);
                        reference.unlock(&key, size as usize);
                    }
                    let (expected, key) = reference.match_prefix(&tokens, size as usize);
                    let m = cache.match_prefix(&tokens);
                    prop_assert_eq!(&m.blocks, &expected);
                    prop_assert_eq!(m.num_tokens as usize, key.len());
                    matches[index] = Some((m, key));
                }
                2 => {
                    if let Some((m, key)) = matches[index].take() {
                        cache.unlock(&m);
                        reference.unlock(&key, size as usize);
                    }
                }
                3 => {
                    let expected = reference.evict(amount, &tables, size as usize);
                    prop_assert_eq!(cache.evict(&mut pool, amount), expected);
                }
                4 => {
                    std::mem::take(&mut tables[index]).release(&mut pool);
                    table_tokens[index].clear();
                }
                5 => {
                    cache.insert(&mut pool, &table_tokens[index], tables[index].blocks());
                    reference.insert(&table_tokens[index], tables[index].blocks(), size as usize);
                }
                _ => unreachable!(),
            }
            assert_invariants(&cache, &reference, &pool, &tables, TOTAL);
        }
        for (m, key) in matches.into_iter().flatten() {
            cache.unlock(&m);
            reference.unlock(&key, size as usize);
        }
        for table in &mut tables {
            std::mem::take(table).release(&mut pool);
        }
        let expected = reference.evict(u32::MAX, &tables, size as usize);
        prop_assert_eq!(cache.evict(&mut pool, u32::MAX), expected);
        assert_invariants(&cache, &reference, &pool, &tables, TOTAL);
        prop_assert_eq!(pool.free_blocks(), TOTAL);
    }
}

#[test]
fn evict_from_drops_entries_past_a_block_and_their_longer_prefixes() {
    // Blocks 0..4 fast, 4.. past the boundary.
    let mut pool = BlockPool::with_fast(12, 2, 4);
    let mut cache = RadixCache::new(2);
    // [1, 2 | 3, 4] in blocks 0, 1; held by the cache only.
    let a = insert(&mut cache, &mut pool, &[1, 2, 3, 4]);
    assert_eq!(a, [BlockId(0), BlockId(1)]);
    // Keep blocks 2, 3 busy so the next prefix lands past the boundary.
    let mut busy = BlockTable::new();
    busy.append(&mut pool, 4).unwrap();
    // [1, 2, 3, 4 | 5, 6] extends `a` in a block past the boundary; so is [7, 8].
    let b = insert(&mut cache, &mut pool, &[1, 2, 3, 4, 5, 6]);
    assert!(b[2].0 >= 4);
    let c = insert(&mut cache, &mut pool, &[7, 8]);
    assert!(c[0].0 >= 4);
    assert_eq!(cache.cached_blocks(), 4);
    assert_eq!(pool.slow_in_use(), 2);
    assert_eq!(cache.evict_from(&mut pool, 4), 2);
    assert_eq!(pool.slow_in_use(), 0);
    // The kept prefix stays.
    check_match(&mut cache, &[1, 2, 3, 4, 5, 6], &a);
    check_match(&mut cache, &[7, 8], &[]);
    assert_eq!(cache.evict_from(&mut pool, 4), 0);
    busy.release(&mut pool);
}

#[test]
fn evict_from_drops_the_longer_prefixes_under_a_past_entry() {
    let mut pool = BlockPool::with_fast(12, 2, 1);
    let mut cache = RadixCache::new(2);
    let mut busy = BlockTable::new();
    busy.append(&mut pool, 2).unwrap();
    // A root entry past the boundary (block 1) with a longer prefix under it.
    let a = insert(&mut cache, &mut pool, &[1, 2]);
    assert_eq!(a, [BlockId(1)]);
    insert(&mut cache, &mut pool, &[1, 2, 3, 4]);
    assert_eq!(cache.cached_blocks(), 2);
    assert_eq!(cache.evict_from(&mut pool, 1), 2);
    assert_eq!(cache.cached_blocks(), 0);
    // A locked entry stays.
    insert(&mut cache, &mut pool, &[5, 6]);
    let m = cache.match_prefix(&[5, 6]);
    assert_eq!(cache.evict_from(&mut pool, 1), 0);
    cache.unlock(&m);
    assert_eq!(cache.evict_from(&mut pool, 1), 1);
    busy.release(&mut pool);
}

#[test]
fn evict_lru_from_drops_one_past_leaf_least_recently_used_first() {
    // Blocks 0..2 fast, 2.. past the boundary.
    let mut pool = BlockPool::with_fast(16, 2, 2);
    let mut cache = RadixCache::new(2);
    // A fast-only prefix: never evicted here.
    let fast = insert(&mut cache, &mut pool, &[9, 9]);
    assert_eq!(fast, [BlockId(0)]);
    let mut busy = BlockTable::new();
    busy.append(&mut pool, 2).unwrap();
    // Two chats past the boundary; `a` grows by a turn (a longer entry under it).
    let a = insert(&mut cache, &mut pool, &[1, 2, 3, 4]);
    insert(&mut cache, &mut pool, &[1, 2, 3, 4, 5, 6]);
    let b = insert(&mut cache, &mut pool, &[7, 8, 7, 8]);
    assert!(a.iter().chain(&b).all(|x| x.0 >= 2));
    assert_eq!(pool.slow_in_use(), 5);
    // `b` is used again: `a` is the least recently used chat.
    check_match(&mut cache, &[7, 8, 7, 8], &b);
    // `a`'s turn first (its leaf), then `a` itself (a match would refresh it), then `b`.
    assert!(cache.evict_lru_from(&mut pool, 2));
    assert_eq!((cache.cached_blocks(), pool.slow_in_use()), (5, 4));
    assert!(cache.evict_lru_from(&mut pool, 2));
    assert_eq!((cache.cached_blocks(), pool.slow_in_use()), (3, 2));
    check_match(&mut cache, &[1, 2, 3, 4], &[]);
    check_match(&mut cache, &[7, 8, 7, 8], &b);
    // A locked leaf stays.
    let m = cache.match_prefix(&[7, 8, 7, 8]);
    assert!(!cache.evict_lru_from(&mut pool, 2));
    cache.unlock(&m);
    assert!(cache.evict_lru_from(&mut pool, 2));
    assert!(!cache.evict_lru_from(&mut pool, 2));
    assert_eq!(pool.slow_in_use(), 0);
    check_match(&mut cache, &[9, 9], &fast);
    assert_eq!(cache.cached_blocks(), 1);
    busy.release(&mut pool);
}

#[test]
fn sole_blocks_counts_what_evicting_everything_frees() {
    let mut pool = BlockPool::new(8, 1);
    let mut cache = RadixCache::new(1);
    assert_eq!(cache.sole_blocks(&pool), 0);
    // A running sequence's prompt, cached: the sequence holds its blocks too.
    let mut table = BlockTable::new();
    table.append(&mut pool, 2).unwrap();
    cache.insert(&mut pool, &[1, 2], table.blocks());
    // A finished chat's: only the cache holds it.
    insert(&mut cache, &mut pool, &[3, 4, 5]);
    assert_eq!(cache.cached_blocks(), 5);
    assert_eq!(cache.sole_blocks(&pool), 3);
    // A match locks its entry until unlocked: not evictable meanwhile.
    let m = cache.match_prefix(&[3, 4, 5]);
    assert_eq!(cache.sole_blocks(&pool), 0);
    cache.unlock(&m);
    let free = pool.free_blocks();
    assert_eq!(cache.evict(&mut pool, u32::MAX), 3);
    assert_eq!(pool.free_blocks(), free + 3);
    assert_eq!(cache.sole_blocks(&pool), 0);
    table.release(&mut pool);
}

/// #1451: a pool of 4 blocks handed out first and 12 past them, of which none can be handed out
/// now, with a long chat over both and a short one on the first blocks only.
fn lent_tail() -> (BlockPool, RadixCache, Vec<BlockId>, Vec<BlockId>) {
    let mut pool = BlockPool::with_fast(16, 1, 4);
    let mut cache = RadixCache::new(1);
    let short = insert(&mut cache, &mut pool, &[9]);
    let long = insert(&mut cache, &mut pool, &[1, 2, 3, 4, 5, 6]);
    assert!(short[0].0 < 4);
    assert_eq!(long.iter().filter(|b| b.0 < 4).count(), 3);
    (pool, cache, short, long)
}

#[test]
fn a_chat_on_the_lent_tail_moves_there_whole_and_outlives_a_short_request() {
    let (mut pool, mut cache, short, long) = lent_tail();
    // Only the long chat needs the tail; the short one stays where it is.
    let from = cache.movable_past(&pool, 4);
    let mut kept: Vec<_> = long.iter().copied().filter(|b| b.0 < 4).collect();
    kept.sort_unstable_by_key(|b| b.0);
    assert_eq!(from, kept);
    let map: HashMap<_, _> = (from.iter().copied())
        .zip(pool.slow_free().into_iter().map(BlockId))
        .collect();
    cache.rename(&map);
    for (&a, &b) in &map {
        assert!(pool.take_slow(b));
        assert!(!pool.take_slow(b), "taken once");
        assert!(pool.decref(a));
    }
    pool.set_slow_limit(4);
    let moved: Vec<_> = long.iter().map(|b| *map.get(b).unwrap_or(b)).collect();
    check_match(&mut cache, &[1, 2, 3, 4, 5, 6], &moved);
    assert!(cache.movable_past(&pool, 4).is_empty());
    // The kept blocks are free for others; past them only the short chat gives one back, though
    // it was used last.
    check_match(&mut cache, &[9], &short);
    assert_eq!(pool.allocatable(), 3);
    assert_eq!(cache.evict_allocatable(&mut pool, 1), 1);
    check_match(&mut cache, &[9], &[]);
    check_match(&mut cache, &[1, 2, 3, 4, 5, 6], &moved);
    assert_eq!(cache.evict_allocatable(&mut pool, 1), 0);
    assert_eq!(
        (cache.sole_blocks(&pool), cache.evictable_blocks(&pool)),
        (0, 6)
    );
}

#[test]
fn eviction_for_kept_blocks_reaches_them_under_a_longer_entry() {
    let (mut pool, mut cache, _, long) = lent_tail();
    // The chat's start is an entry of its own now, its rest on the tail only.
    check_match(&mut cache, &[1, 2, 3], &long[..3]);
    // A running sequence holds its blocks: its entry gives nothing back and stays.
    let mut busy = BlockTable::new();
    busy.append(&mut pool, 1).unwrap();
    cache.insert(&mut pool, &[7], busy.blocks());
    pool.set_slow_limit(4);
    assert_eq!(cache.evict_allocatable(&mut pool, 4), 4);
    check_match(&mut cache, &[7], busy.blocks());
    assert_eq!(cache.cached_blocks(), 1);
    busy.release(&mut pool);
}

#[test]
fn a_start_shared_with_a_short_chat_does_not_move() {
    let mut pool = BlockPool::with_fast(16, 1, 4);
    let mut cache = RadixCache::new(1);
    let short = insert(&mut cache, &mut pool, &[1, 2, 3]);
    // The long chat shares its first two tokens with the short one.
    let mut table = BlockTable::from_shared(&mut pool, &short[..2]);
    table.append(&mut pool, 3).unwrap();
    cache.insert(&mut pool, &[1, 2, 6, 7, 8], table.blocks());
    let own = table.blocks()[2..].to_vec();
    table.release(&mut pool);
    assert!(own[0].0 < 4 && own[1].0 >= 4);
    assert_eq!(cache.movable_past(&pool, 4), own[..1]);
    let m = cache.match_prefix(&[1, 2, 6, 7, 8]);
    assert!(cache.movable_past(&pool, 4).is_empty(), "locked");
    cache.unlock(&m);
}

/// #1496: a sequence whose K/V may be bad leaves the cache, up to where another prompt goes on.
#[test]
fn forget_drops_an_entry_up_to_what_others_share() {
    let mut pool = BlockPool::new(16, 2);
    let mut cache = RadixCache::new(2);
    // A chat in two turns, and another prompt with its first block.
    let a = insert(&mut cache, &mut pool, &[1, 2, 3, 4]);
    insert(&mut cache, &mut pool, &[1, 2, 3, 4, 5, 6, 7, 8]);
    let b = insert(&mut cache, &mut pool, &[1, 2, 9, 9]);
    // A longer sequence than what is cached of it, with a part of a block.
    let long = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    assert_eq!(cache.forget(&mut pool, &long), 2);
    check_match(&mut cache, &long, &a[..1]);
    check_match(&mut cache, &[1, 2, 9, 9], &[a[0], b[1]]);
    assert_eq!(cache.cached_blocks(), 2);
    // Held by a match: it stays until that is over.
    let held = cache.match_prefix(&[1, 2, 9, 9]);
    assert_eq!(cache.forget(&mut pool, &[1, 2, 9, 9]), 4);
    cache.unlock(&held);
    assert_eq!(cache.forget(&mut pool, &[1, 2, 9, 9]), 0);
    assert_eq!(cache.forget(&mut pool, &[1, 2, 9, 9]), 0);
    assert_eq!((cache.cached_blocks(), pool.free_blocks()), (0, 16));
}

/// #1526: a pool of 8 kept blocks and 8 past them that cannot be handed out now, with three chats
/// on the kept ones, `[1..]` the least recently used.
fn three_kept_chats() -> (BlockPool, RadixCache, [Vec<BlockId>; 3]) {
    let mut pool = BlockPool::with_fast(16, 1, 8);
    pool.set_slow_limit(8);
    let mut cache = RadixCache::new(1);
    let a = insert(&mut cache, &mut pool, &[1, 2, 3]);
    let b = insert(&mut cache, &mut pool, &[4, 5]);
    let c = insert(&mut cache, &mut pool, &[6, 7, 8]);
    (pool, cache, [a, b, c])
}

#[test]
fn what_an_eviction_would_take_is_what_it_takes() {
    for n in 0..=9 {
        let (mut pool, mut cache, _) = three_kept_chats();
        // A later turn of the first chat: an entry under its start, used last.
        let m = cache.match_prefix(&[1, 2]);
        cache.unlock(&m);
        let (blocks, lost) = cache.would_evict(&pool, n);
        assert_eq!(cache.cached_blocks(), 8, "nothing evicted");
        let freed = cache.evict_allocatable(&mut pool, n);
        assert_eq!((blocks.len(), lost), (freed as usize, freed as usize));
        assert!(blocks.iter().all(|&b| pool.ref_count(b) == 0));
    }
}

#[test]
fn chats_moved_to_the_tail_leave_the_kept_blocks_and_stay_cached() {
    let (mut pool, mut cache, [a, b, c]) = three_kept_chats();
    let (from, lost) = cache.would_evict(&pool, 4);
    assert_eq!((from, lost), ([&a[..], &b[..]].concat(), 5));
    // The tail is mapped, the two chats move there, and it is lent again.
    pool.set_slow_limit(16);
    let from = [&a[..], &b[..]].concat();
    let to: Vec<_> = pool.slow_free().into_iter().map(BlockId).collect();
    let map: HashMap<_, _> = from.iter().copied().zip(to.iter().copied()).collect();
    cache.rename(&map);
    for (&old, &new) in &map {
        assert!(pool.take_slow(new));
        assert!(pool.decref(old));
    }
    pool.set_slow_limit(8);
    assert_eq!(pool.allocatable(), 5);
    check_match(&mut cache, &[1, 2, 3], &to[..3]);
    check_match(&mut cache, &[4, 5], &to[3..5]);
    check_match(&mut cache, &[6, 7, 8], &c);
    // Chats on the tail give no kept block back: only the third would go.
    assert_eq!(cache.would_evict(&pool, 8), (c, 3));
}

#[test]
fn a_locked_chat_would_not_be_evicted() {
    let (pool, mut cache, [_, b, c]) = three_kept_chats();
    let m = cache.match_prefix(&[1, 2, 3]);
    assert_eq!(cache.would_evict(&pool, 8), ([&b[..], &c[..]].concat(), 5));
    cache.unlock(&m);
}
