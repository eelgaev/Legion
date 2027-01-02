//! Block-aligned prefix sharing over a compressed radix tree.
//!
//! The cache owns one pool reference per stored block. Matches borrow that
//! ownership through explicit locks; call `unlock` once for each match. Use the
//! same pool throughout, and evict all entries before dropping the cache to
//! release its references. Cached KV contents must remain immutable.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use super::blocks::{BlockId, BlockPool};

#[derive(Debug, Default)]
struct Node {
    parent: usize,
    tokens: Vec<u32>,
    blocks: Vec<BlockId>,
    children: HashMap<Vec<u32>, usize>,
    locks: u32,
    last_access: u64,
}

#[derive(Debug)]
struct NodeHandle(usize);

/// A cached prefix, protected from eviction until passed to `unlock`.
/// Dropping this value does not unlock it or change pool reference counts.
#[derive(Debug)]
pub struct PrefixMatch {
    pub blocks: Vec<BlockId>,
    pub num_tokens: u32,
    handle: NodeHandle,
}

/// A radix tree whose edges contain one or more complete KV blocks.
#[derive(Debug)]
pub struct RadixCache {
    block_size: u32,
    nodes: HashMap<usize, Node>,
    next_node: usize,
    tick: u64,
    cached_blocks: u32,
}

impl RadixCache {
    /// Create an empty cache. `block_size` must be nonzero.
    pub fn new(block_size: u32) -> Self {
        assert!(block_size > 0, "block size must be nonzero");
        Self {
            block_size,
            nodes: HashMap::from([(0, Node::default())]),
            next_node: 1,
            tick: 0,
            cached_blocks: 0,
        }
    }

    /// Find and lock the longest cached prefix, refreshing its LRU ticks.
    /// A partial final block is ignored. Unlock the result on this cache exactly
    /// once, even if the match is empty. Locks do not add pool references.
    pub fn match_prefix(&mut self, tokens: &[u32]) -> PrefixMatch {
        let tokens = self.full_tokens(tokens);
        let (last, num_tokens) = self.walk(tokens);
        let mut path = Vec::new();
        let mut current = last;
        while current != 0 {
            let node = self.nodes.get_mut(&current).unwrap();
            node.locks = node
                .locks
                .checked_add(1)
                .expect("cache lock count overflow");
            path.push(current);
            current = node.parent;
        }
        let mut blocks = Vec::with_capacity(num_tokens / self.block_size as usize);
        for id in path.into_iter().rev() {
            blocks.extend_from_slice(&self.nodes[&id].blocks);
        }
        PrefixMatch {
            blocks,
            num_tokens: num_tokens as u32,
            handle: NodeHandle(last),
        }
    }

    /// How many of `tokens` are cached, in whole blocks. Unlike [`Self::match_prefix`] it is no
    /// use of them: no lock, and their age stays.
    pub fn cached_len(&self, tokens: &[u32]) -> usize {
        let tokens = self.full_tokens(tokens);
        let size = self.block_size as usize;
        let (mut at, mut n) = (0, 0);
        while n < tokens.len() {
            let Some(&child) = self.nodes[&at].children.get(&tokens[n..n + size]) else {
                break;
            };
            let edge = &self.nodes[&child].tokens;
            let common = (edge.chunks_exact(size))
                .zip(tokens[n..].chunks_exact(size))
                .take_while(|(a, b)| a == b)
                .count()
                * size;
            n += common;
            if common < edge.len() {
                break;
            }
            at = child;
        }
        n
    }

    /// Release a match's path lock. `m` must be a still-locked match from this cache.
    pub fn unlock(&mut self, m: &PrefixMatch) {
        let mut current = m.handle.0;
        while current != 0 {
            let node = self
                .nodes
                .get_mut(&current)
                .expect("match belongs to this cache");
            node.locks = node.locks.checked_sub(1).expect("match already unlocked");
            current = node.parent;
        }
    }

    /// Store complete blocks, taking one reference only for newly cached entries.
    /// Existing prefixes retain their original block IDs. `blocks` must cover all
    /// complete token blocks and belong to `pool`, whose block size must match.
    pub fn insert(&mut self, pool: &mut BlockPool, tokens: &[u32], blocks: &[BlockId]) {
        assert_eq!(pool.block_size(), self.block_size, "block sizes must match");
        let tokens = self.full_tokens(tokens);
        let size = self.block_size as usize;
        assert!(blocks.len() >= tokens.len() / size, "missing full blocks");
        let (parent, matched) = self.walk(tokens);
        if matched == tokens.len() {
            return;
        }
        let blocks = &blocks[matched / size..tokens.len() / size];
        for &block in blocks {
            pool.incref(block);
        }
        let node = Node {
            parent,
            tokens: tokens[matched..].to_vec(),
            blocks: blocks.to_vec(),
            last_access: self.tick,
            ..Node::default()
        };
        let id = self.add_node(node);
        self.nodes
            .get_mut(&parent)
            .unwrap()
            .children
            .insert(tokens[matched..matched + size].to_vec(), id);
        self.cached_blocks += blocks.len() as u32;
    }

    /// Evict unlocked leaves in LRU order until at least `n` blocks become free,
    /// or no evictable leaves remain. Whole edges are removed, so this may free
    /// more than `n`. Blocks still owned by sequences do not count as freed.
    pub fn evict(&mut self, pool: &mut BlockPool, n: u32) -> u32 {
        assert_eq!(pool.block_size(), self.block_size, "block sizes must match");
        if n == 0 {
            return 0;
        }
        let mut leaves: BinaryHeap<_> = self
            .nodes
            .iter()
            .filter_map(|(&id, node)| {
                (id != 0 && node.locks == 0 && node.children.is_empty())
                    .then_some(Reverse((node.last_access, id)))
            })
            .collect();
        let mut freed = 0;
        while freed < n {
            let Some(Reverse((_, id))) = leaves.pop() else {
                break;
            };
            let node = self.nodes.remove(&id).unwrap();
            self.cached_blocks -= node.blocks.len() as u32;
            for block in node.blocks {
                freed += u32::from(pool.decref(block));
            }
            let parent = self.nodes.get_mut(&node.parent).unwrap();
            parent
                .children
                .remove(&node.tokens[..self.block_size as usize]);
            if node.parent != 0 && parent.locks == 0 && parent.children.is_empty() {
                leaves.push(Reverse((parent.last_access, node.parent)));
            }
        }
        freed
    }

    /// [`Self::evict`] for blocks that can be handed out ([`BlockPool::allocatable`]): evicts
    /// until at least `n` of them became free, least recently used first among the entries that
    /// give one back. An entry whose blocks are all in use by sequences or past the slow
    /// limit gives none back and stays, unless a shorter prefix under it does.
    pub fn evict_allocatable(&mut self, pool: &mut BlockPool, n: u32) -> u32 {
        let start = pool.allocatable();
        loop {
            let freed = pool.allocatable() - start;
            if freed >= n {
                return freed;
            }
            let gives = |node: &Node| {
                (node.blocks.iter()).any(|&b| pool.ref_count(b) == 1 && pool.frees_allocatable(b))
            };
            let victim = (self.nodes.iter())
                .filter(|(id, node)| **id != 0 && node.locks == 0 && node.children.is_empty())
                .filter_map(|(&id, node)| {
                    let mut at = node;
                    let mut depth = 0;
                    while !gives(at) {
                        if at.parent == 0 {
                            return None;
                        }
                        (at, depth) = (&self.nodes[&at.parent], 1);
                        if at.locks > 0 {
                            return None;
                        }
                    }
                    Some((depth, node.last_access, id))
                })
                .min();
            let Some((_, _, id)) = victim else {
                return freed;
            };
            self.remove_leaf(pool, id);
        }
    }

    /// Removes the unlocked leaf `id`, giving its blocks' references back.
    fn remove_leaf(&mut self, pool: &mut BlockPool, id: usize) {
        let node = self.nodes.remove(&id).unwrap();
        self.cached_blocks -= node.blocks.len() as u32;
        for block in node.blocks {
            pool.decref(block);
        }
        let parent = self.nodes.get_mut(&node.parent).unwrap();
        parent
            .children
            .remove(&node.tokens[..self.block_size as usize]);
    }

    /// Removes the entry of `tokens` and the shorter prefixes under it that no other entry goes
    /// on from (nor a match holds): a sequence whose cached K/V may be bad (#1496). Returns how
    /// many of its tokens stay cached. What another prompt shares stays: that prompt was read
    /// over it to a good row.
    pub fn forget(&mut self, pool: &mut BlockPool, tokens: &[u32]) -> usize {
        let tokens = self.full_tokens(tokens);
        let (mut at, mut left) = self.walk(tokens);
        while at != 0 {
            let node = &self.nodes[&at];
            if node.locks > 0 || !node.children.is_empty() {
                break;
            }
            let (parent, n) = (node.parent, node.tokens.len());
            self.remove_leaf(pool, at);
            (at, left) = (parent, left - n);
        }
        left
    }

    /// The blocks below `first` that only this cache holds, in the entries of prompts that reach
    /// past it: such a block is in the entry or in a shorter prefix of it, or all the longer ones
    /// hold one. Resuming the whole of one needs its blocks past `first` anyway, so moving the
    /// rest there ([`Self::rename`]) costs it nothing more. An earlier turn of a chat that
    /// has grown past `first` since is moved with it: going back to that turn then needs those
    /// blocks too, where it did not before. Leaving every earlier turn in place would leave most
    /// of a chat that grew turn by turn, to be evicted whole by the next short request (#1451).
    /// A start shared with a prompt that stays below `first` does not move. Ascending.
    pub fn movable_past(&self, pool: &BlockPool, first: u32) -> Vec<BlockId> {
        // With whether a shorter prefix moves, parents before children.
        let mut out = Vec::new();
        let mut stack: Vec<(usize, bool)> = (self.nodes[&0].children.values())
            .map(|&id| (id, false))
            .collect();
        while let Some((id, above)) = stack.pop() {
            let node = &self.nodes[&id];
            let past = above || self.needs_past(id, first);
            if past && node.locks == 0 {
                let own = node.blocks.iter().copied();
                out.extend(own.filter(|&b| b.0 < first && pool.ref_count(b) == 1));
            }
            stack.extend(node.children.values().map(|&c| (c, past)));
        }
        out.sort_unstable_by_key(|b| b.0);
        out
    }

    /// The blocks below `first` that only this cache holds, the least recently used entries'
    /// first: what may move out of the fast memory ([`Self::rename`]) for a running sequence.
    pub fn held_below(&self, pool: &BlockPool, first: u32) -> Vec<BlockId> {
        let mut nodes: Vec<_> = (self.nodes.values()).filter(|n| n.locks == 0).collect();
        nodes.sort_by_key(|n| n.last_access);
        (nodes.iter())
            .flat_map(|n| n.blocks.iter().copied())
            .filter(|&b| b.0 < first && pool.ref_count(b) == 1)
            .collect()
    }

    /// The blocks of `range` that only this cache and the saved states with the partly filled blocks
    /// `tails` hold, ascending: what may move to other blocks between steps.
    pub fn held_in(
        &self,
        pool: &BlockPool,
        range: std::ops::Range<u32>,
        tails: impl Iterator<Item = BlockId>,
    ) -> Vec<BlockId> {
        let mut holders = std::collections::BTreeMap::new();
        let own = (self.nodes.values().filter(|n| n.locks == 0)).flat_map(|n| &n.blocks);
        for b in own.copied().chain(tails).filter(|b| range.contains(&b.0)) {
            *holders.entry(b.0).or_insert(0) += 1;
        }
        (holders.into_iter())
            .filter(|&(b, n)| pool.ref_count(BlockId(b)) == n)
            .map(|(b, _)| BlockId(b))
            .collect()
    }

    /// Whether entry `id` holds a block from `first` on, or has longer ones that all do.
    fn needs_past(&self, id: usize, first: u32) -> bool {
        // Entries still to look at; a branch ends at the first one holding such a block.
        let mut stack = vec![id];
        while let Some(id) = stack.pop() {
            let node = &self.nodes[&id];
            if node.blocks.iter().any(|b| b.0 >= first) {
                continue;
            }
            if node.children.is_empty() {
                return false;
            }
            stack.extend(node.children.values());
        }
        true
    }

    /// Replaces each cached block that is a key of `to` by its value, whose reference this cache
    /// takes over; the caller copied the contents and gives the old blocks' references back.
    pub fn rename(&mut self, to: &HashMap<BlockId, BlockId>) {
        for node in self.nodes.values_mut() {
            for b in &mut node.blocks {
                if let Some(&new) = to.get(b) {
                    *b = new;
                }
            }
        }
    }

    /// Evicts every unlocked entry that holds a block from `first` on, and the longer cached
    /// prefixes under it (they cannot stay without it): a KV pool giving its blocks past
    /// `first` back (`--kv-vmm-keep`). Returns the blocks freed.
    pub fn evict_from(&mut self, pool: &mut BlockPool, first: u32) -> u32 {
        self.evict_in(pool, first..u32::MAX)
    }

    /// [`Self::evict_from`] for the blocks of `range` alone.
    pub fn evict_in(&mut self, pool: &mut BlockPool, range: std::ops::Range<u32>) -> u32 {
        let past = |node: &Node| node.blocks.iter().any(|b| range.contains(&b.0));
        let mut freed = 0;
        loop {
            // Unlocked leaves at or under an entry with such a block.
            let doomed: Vec<usize> = self
                .nodes
                .iter()
                .filter(|(id, node)| **id != 0 && node.locks == 0 && node.children.is_empty())
                .filter(|(id, _)| {
                    let mut at = **id;
                    while at != 0 {
                        let node = &self.nodes[&at];
                        if past(node) {
                            return true;
                        }
                        at = node.parent;
                    }
                    false
                })
                .map(|(&id, _)| id)
                .collect();
            if doomed.is_empty() {
                return freed;
            }
            for id in doomed {
                let node = self.nodes.remove(&id).unwrap();
                self.cached_blocks -= node.blocks.len() as u32;
                for block in node.blocks {
                    freed += u32::from(pool.decref(block));
                }
                let parent = self.nodes.get_mut(&node.parent).unwrap();
                parent
                    .children
                    .remove(&node.tokens[..self.block_size as usize]);
            }
        }
    }

    /// Evicts the least recently used unlocked leaf that holds a block from `first` on or lies
    /// under an entry that does: one step of [`Self::evict_from`] in LRU order, for a KV
    /// pool that keeps what fits of its blocks past `first` in host memory (#1196). False
    /// when there is no such leaf.
    pub fn evict_lru_from(&mut self, pool: &mut BlockPool, first: u32) -> bool {
        let past = |node: &Node| node.blocks.iter().any(|b| b.0 >= first);
        let victim = self
            .nodes
            .iter()
            .filter(|(id, node)| **id != 0 && node.locks == 0 && node.children.is_empty())
            .filter(|(id, _)| {
                let mut at = **id;
                while at != 0 {
                    let node = &self.nodes[&at];
                    if past(node) {
                        return true;
                    }
                    at = node.parent;
                }
                false
            })
            .min_by_key(|(id, node)| (node.last_access, **id))
            .map(|(&id, _)| id);
        let Some(id) = victim else {
            return false;
        };
        self.remove_leaf(pool, id);
        true
    }

    pub fn cached_blocks(&self) -> u32 {
        self.cached_blocks
    }

    /// The blocks only this cache holds (pool reference count 1) in unlocked entries that
    /// freeing makes allocatable ([`BlockPool::frees_allocatable`]): what evicting every entry
    /// adds to [`BlockPool::allocatable`] ([`Self::evict`] frees no block a sequence still
    /// holds, and a block past the slow limit stays out of reach).
    pub fn sole_blocks(&self, pool: &BlockPool) -> u32 {
        self.sole(pool)
            .filter(|&b| pool.frees_allocatable(b))
            .count() as u32
    }

    /// [`Self::sole_blocks`] with those past the slow limit: what evicting every entry adds to
    /// [`BlockPool::free_blocks`].
    pub fn evictable_blocks(&self, pool: &BlockPool) -> u32 {
        self.sole(pool).count() as u32
    }

    /// The blocks only this cache holds, in unlocked entries.
    fn sole<'a>(&'a self, pool: &'a BlockPool) -> impl Iterator<Item = BlockId> + 'a {
        (self.nodes.iter())
            .filter(|(id, node)| **id != 0 && node.locks == 0)
            .flat_map(|(_, node)| node.blocks.iter().copied())
            .filter(|&b| pool.ref_count(b) == 1)
    }

    fn full_tokens<'a>(&self, tokens: &'a [u32]) -> &'a [u32] {
        assert!(u32::try_from(tokens.len()).is_ok(), "token count overflow");
        let size = self.block_size as usize;
        &tokens[..tokens.len() / size * size]
    }

    fn add_node(&mut self, node: Node) -> usize {
        let id = self.next_node;
        self.next_node = id.checked_add(1).expect("cache node ID overflow");
        self.nodes.insert(id, node);
        id
    }

    // Return the last matched node, exposing an edge boundary when necessary.
    fn walk(&mut self, tokens: &[u32]) -> (usize, usize) {
        self.tick = self.tick.checked_add(1).expect("cache LRU tick overflow");
        let size = self.block_size as usize;
        let mut current = 0;
        let mut matched = 0;
        while matched < tokens.len() {
            let Some(&child) = self.nodes[&current]
                .children
                .get(&tokens[matched..matched + size])
            else {
                break;
            };
            let node = &self.nodes[&child];
            let common = node
                .tokens
                .chunks_exact(size)
                .zip(tokens[matched..].chunks_exact(size))
                .take_while(|(a, b)| a == b)
                .count()
                * size;
            current = if common < node.tokens.len() {
                self.split(child, common)
            } else {
                child
            };
            self.nodes.get_mut(&current).unwrap().last_access = self.tick;
            matched += common;
        }
        (current, matched)
    }

    // Keep the suffix's ID stable so outstanding handles still reach the root.
    // The new parent inherits its locks without taking additional pool refs.
    fn split(&mut self, child: usize, num_tokens: usize) -> usize {
        let size = self.block_size as usize;
        let node = self.nodes.get_mut(&child).unwrap();
        let suffix_tokens = node.tokens.split_off(num_tokens);
        let prefix_tokens = std::mem::replace(&mut node.tokens, suffix_tokens);
        let suffix_blocks = node.blocks.split_off(num_tokens / size);
        let prefix_blocks = std::mem::replace(&mut node.blocks, suffix_blocks);
        let parent = node.parent;
        let key = prefix_tokens[..size].to_vec();
        let prefix = Node {
            parent,
            tokens: prefix_tokens,
            blocks: prefix_blocks,
            children: HashMap::from([(node.tokens[..size].to_vec(), child)]),
            locks: node.locks,
            last_access: node.last_access,
        };
        let id = self.add_node(prefix);
        self.nodes.get_mut(&child).unwrap().parent = id;
        self.nodes
            .get_mut(&parent)
            .unwrap()
            .children
            .insert(key, id);
        id
    }
}

#[cfg(test)]
mod tests;
