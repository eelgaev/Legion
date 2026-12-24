//! Whole experts in long prompts on a GPU pair (`--tp 2 --tp-prefill experts`, #1465).
//!
//! Under `--tp 2` a rank holds half of every routed expert ([`crate::tp_net::shard::nemochonk`]),
//! and a step computes that half of every expert on each GPU. In a prompt step most of an
//! expert's cost does not depend on its rows (on two V100s one expert matmul of a 4K step took 41
//! ms at half the rows and 41 ms at all of them), so both GPUs paid it for every expert. In this
//! mode a prompt step's experts are shared out whole instead: rank 0 computes the first half of
//! the expert ids, rank 1 the rest ([`own_range`]), each reading both halves of an expert, and
//! the layer's exchange adds the ranks' sums as it adds the halves' sums.
//!
//! The bytes are where they are anyway: a rank's half in its cache slots or its host memory, the
//! other rank's half in that rank's host memory ([`HalfStacks`]), which both GPUs reach. A lend
//! ([`super::experts::ExpertResidency::lend_for`]) then stages, per layer, the rank's own halves
//! of its experts that have no slot and the other halves of all of them: at most as many halves as
//! a step by rows stages ([`plan`]).

use std::collections::BTreeMap;
use std::ops::Range;

#[cfg(test)]
mod tests;

/// Where a rank's halves of one layer's routed experts are, for the other rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HalfLayer {
    /// Per expert kind ([`super::experts::KINDS`]): the address of expert 0's half (0: the layer
    /// has no such kind), the experts one after the other.
    pub at: [usize; 3],
    /// Bytes of one expert's half, per kind.
    pub bytes: [usize; 3],
    /// Per kind, the ggml buffer that holds them, where graphs read them in place (the CPU).
    pub buffer: [usize; 3],
}

/// [`HalfLayer`] by layer index.
pub type HalfStacks = BTreeMap<usize, HalfLayer>;

/// The experts rank `rank` of two computes whole.
pub fn own_range(rank: usize, n_expert: usize) -> Range<u32> {
    crate::model::core::pair::half(rank, n_expert as u32)
}

/// What a layer stages for a pass with whole experts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WholePlan {
    /// The rank's own halves to stage (its experts without a slot), ascending: staged ids
    /// `first ..`. The other rank's halves of `own` follow them.
    pub miss: Vec<u32>,
    /// Per expert its first and its second half's id in the staged tensors, or -1 twice for an
    /// expert the other rank computes.
    pub map: Vec<i32>,
}

/// The plan of rank `rank`, which computes the experts `own`: `table` is the layer's lookup
/// table (an id below `n_slots`: a cache slot), `first` the first staged id.
pub fn plan(
    table: &[i32],
    n_slots: usize,
    first: usize,
    own: &Range<u32>,
    rank: usize,
) -> WholePlan {
    let cached = |e: u32| (table[e as usize] as usize) < n_slots;
    let miss: Vec<u32> = own.clone().filter(|&e| !cached(e)).collect();
    let mut map = vec![-1i32; 2 * table.len()];
    let mut next = first;
    for e in own.clone() {
        let mine = if cached(e) {
            table[e as usize]
        } else {
            next += 1;
            next as i32 - 1
        };
        let theirs = first + miss.len() + (e - own.start) as usize;
        map[2 * e as usize + rank] = mine;
        map[2 * e as usize + 1 - rank] = theirs as i32;
    }
    WholePlan { miss, map }
}

/// The plan where every half is read in place, own and other rank's stacks apart (the CPU): a
/// half's id is its expert.
pub fn plan_in_place(n_expert: usize, own: &Range<u32>) -> Vec<i32> {
    (0..n_expert as u32)
        .flat_map(|e| [if own.contains(&e) { e as i32 } else { -1 }; 2])
        .collect()
}
