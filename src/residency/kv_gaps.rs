//! Which stretches of a lazily backed KV range have no memory behind them (#1409). A chunk of a
//! sequence slot moves between VRAM and the host by unmapping it and mapping the other piece in
//! its place ([`Gaps::swap`]). If neither the new piece nor the old one can be mapped there,
//! the stretch is a gap: its rows are safe in the old piece, but nothing may read the range, and
//! attention reads every slot's (masked). So gaps are kept here and mapped again
//! ([`Gaps::mend`]) before any step runs; a step that finds one it cannot mend fails.

/// Maps physical pieces into a reserved range (the driver's calls; a fake in tests).
pub trait Mapper {
    /// Maps `piece` (`n` bytes) at the unmapped address `at`. On an error nothing is mapped.
    fn map(&mut self, at: u64, n: usize, piece: u64) -> Result<(), String>;
    /// Unmaps the `n` bytes at `at`. On an error they stay mapped.
    fn unmap(&mut self, at: u64, n: usize) -> Result<(), String>;
}

/// `n` bytes at `at` with nothing mapped there, where `piece` belongs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Gap {
    at: u64,
    n: usize,
    piece: u64,
}

/// A range's gaps: none, unless mapping memory failed twice in a row.
#[derive(Debug, Default)]
pub struct Gaps(Vec<Gap>);

impl Gaps {
    /// Maps `new` at `at` in place of `old`, `n` bytes each. On an error `old` belongs there
    /// still: mapped, or a gap until [`Self::mend`]; `new` is mapped nowhere.
    pub fn swap(
        &mut self,
        m: &mut impl Mapper,
        at: u64,
        n: usize,
        old: u64,
        new: u64,
    ) -> Result<(), String> {
        m.unmap(at, n)?;
        let Err(e) = m.map(at, n, new) else {
            return Ok(());
        };
        match self.fill(m, at, n, old) {
            Ok(()) => Err(e),
            Err(back) => Err(format!(
                "{e}; the memory that was there is not back either: {back}"
            )),
        }
    }

    /// Maps `piece` at the unmapped `at`, where it belongs from now on: a gap if that fails.
    pub fn fill(
        &mut self,
        m: &mut impl Mapper,
        at: u64,
        n: usize,
        piece: u64,
    ) -> Result<(), String> {
        self.0.retain(|g| g.at != at);
        m.map(at, n, piece)
            .inspect_err(|_| self.0.push(Gap { at, n, piece }))
    }

    /// Maps every gap's piece again. An error: some are left (the first one's).
    pub fn mend(&mut self, m: &mut impl Mapper) -> Result<(), String> {
        let mut first = None;
        self.0.retain(|g| {
            // Whatever a failed call left there, else an error that says nothing is mapped.
            let _ = m.unmap(g.at, g.n);
            match m.map(g.at, g.n, g.piece) {
                Ok(()) => false,
                Err(e) => {
                    first.get_or_insert(e);
                    true
                }
            }
        });
        first.map_or(Ok(()), Err)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

#[cfg(test)]
mod tests;
