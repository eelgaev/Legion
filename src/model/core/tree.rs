//! Draft trees in a verify step (#1494): a sequence's rows are a tree of drafted tokens instead of
//! a line, several tries for one position side by side.
//!
//! Row `i` keeps the key slot a line's row `i` has (position `n_past + i`: its KV cell, its ring
//! cell), but its *position* is `n_past + depth[i]`: that is what RoPE and the sliding window
//! count by. It sees every cached key before `n_past` its window allows, and of the step's own
//! slots its ancestors and itself ([`TreeRows::mask`]). A tree that is a line gives the line's
//! values exactly.
//!
//! After the round the kept path's keys sit in slots with gaps between them;
//! [`super::Executor::keep_tree_paths`] moves them together ([`path_moves`]), so the sequence is
//! an ordinary one again.

pub use super::exec::tree_moves::TreeKeep;

/// The most rows of a tree: a mask has a bit per row.
pub const MAX_ROWS: usize = 32;

/// The rows of one sequence's tree, parents before children; row 0 is the root (the last sampled
/// token).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeRows {
    /// Edges from the root.
    depth: Vec<i32>,
    /// Bit `j`: row `j` is an ancestor of this row, or the row itself.
    mask: Vec<u32>,
}

impl TreeRows {
    /// The tree whose row `i + 1` hangs under row `parents[i]`. `None`: a parent that does not
    /// come before its child, or more than [`MAX_ROWS`] rows.
    pub fn new(parents: &[usize]) -> Option<Self> {
        if parents.len() >= MAX_ROWS {
            return None;
        }
        let (mut depth, mut mask) = (vec![0], vec![1u32]);
        for (i, &p) in parents.iter().enumerate() {
            depth.push(*depth.get(p)? + 1);
            mask.push(mask[p] | 1 << (i + 1));
        }
        Some(Self { depth, mask })
    }

    /// A line of `n` rows.
    pub fn line(n: usize) -> Option<Self> {
        Self::new(&(0..n.checked_sub(1)?).collect::<Vec<_>>())
    }

    #[allow(clippy::len_without_is_empty)] // never empty: there is a root
    pub fn len(&self) -> usize {
        self.depth.len()
    }

    /// Row `i`'s position past the root's.
    pub fn depth(&self, i: usize) -> usize {
        self.depth[i] as usize
    }

    /// Whether row `i` sees row `j`'s key.
    pub fn sees(&self, i: usize, j: usize) -> bool {
        j < MAX_ROWS && self.mask[i] >> j & 1 == 1
    }

    /// The deepest row's depth.
    pub fn max_depth(&self) -> usize {
        self.depth.iter().copied().max().unwrap_or(0) as usize
    }

    /// The rows from the root to row `i`, both included.
    pub fn path(&self, i: usize) -> Vec<usize> {
        (0..=i).filter(|&j| self.sees(i, j)).collect()
    }

    /// The kernels' input: every row's depth, then every row's mask.
    pub(crate) fn data(&self) -> impl Iterator<Item = i32> + '_ {
        let mask = self.mask.iter().map(|&m| m as i32);
        self.depth.iter().copied().chain(mask)
    }
}

/// The key moves that put the rows of `path` ([`TreeRows::path`]) one after another:
/// `(from, to)` in rows, ascending, those already in place left out. Every `from` is past its
/// `to`, and past every earlier `to`: done in order, no move reads a key an earlier one wrote.
pub fn path_moves(path: &[usize]) -> Vec<(usize, usize)> {
    (path.iter().copied().enumerate())
        .filter(|&(to, from)| from != to)
        .map(|(to, from)| (from, to))
        .collect()
}

#[cfg(test)]
mod tests;
