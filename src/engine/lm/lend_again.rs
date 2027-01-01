//! When prompts may borrow the expert cache's VRAM ([`super::LongPrompts`]), also after a lend
//! that failed (#1528). One fails where the VRAM it needs is taken just then, such as by the steps
//! of a long chat. The cache has its slots back, the prompts being read run without staging, and
//! the next one that is long enough tries again. Under tensor parallelism none does: the ranks
//! would have to agree on it.

#[cfg(test)]
mod tests;

pub(super) struct CanLend {
    on: bool,
    /// The last lend failed: the prompts that read on without one (their `Seq::id`).
    failed: Option<Vec<u64>>,
}

impl CanLend {
    pub(super) fn new(on: bool) -> Self {
        Self { on, failed: None }
    }

    /// Nothing is lent from now on.
    pub(super) fn off(&mut self) {
        self.on = false;
    }

    pub(super) fn worked(&mut self) {
        self.failed = None;
    }

    /// A lend failed; `again`: a later prompt may try.
    pub(super) fn failed(&mut self, again: bool) {
        self.on &= again;
        self.failed = Some(Vec::new());
    }

    /// The step's prompts after a try to lend for them: if it failed, they do without.
    pub(super) fn tried(&mut self, prompts: impl Iterator<Item = u64>) {
        if let Some(f) = &mut self.failed {
            *f = prompts.collect();
        }
    }

    /// Whether prompt `id` may have the cache lent.
    pub(super) fn to_prompt(&self, id: u64) -> bool {
        self.on && self.failed.as_ref().is_none_or(|f| !f.contains(&id))
    }

    /// Whether it may be lent for the KV pools' tail alone: not after a failed lend, or each step
    /// that maps some of it would try.
    pub(super) fn to_tail(&self) -> bool {
        self.on && self.failed.is_none()
    }

    /// The prompt tokens the lend is for, of `tokens`. After one that failed it is the longest
    /// prompt's lend: where that frees every slot, its staging buffers need no other VRAM.
    pub(super) fn tokens(&self, tokens: usize) -> usize {
        match self.failed {
            Some(_) => usize::MAX,
            None => tokens,
        }
    }
}
