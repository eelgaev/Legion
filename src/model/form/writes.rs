//! What the blocks of an imported model write to its residual stream, found by the parts' shape
//! alone: where a control vector acts ([`crate::model::core::cvec`]), as in the hand-written
//! architectures on every sub-layer's output.
//!
//! The stream is the row a layer gets. A write is a sum of the stream and a row of the same length
//! that was computed from it; the sum is the stream from there on. What is added without having
//! been computed from it (a table of positions) is a part of the input. The last sum of a layer is
//! what it hands on, else the layer does something else to its stream and the form is refused.
//! With several streams ([`super::streams`]) the writes are what [`super::streams::Combine`] adds.

use std::collections::{BTreeMap, BTreeSet};

use super::parts::{Fit, Form, Op, Two, Val};
use super::streams::Made;
use crate::ggml::Tensor;
use crate::model::core::{Model, Pass};

impl Form {
    /// Each sum that writes to the one stream, with the stream it adds to; none with several
    /// streams. Or why the writes are not known.
    pub(super) fn find_writes(&self) -> Result<BTreeMap<Val, Val>, String> {
        let mut readers = vec![Vec::new(); self.ops.len()];
        for (at, op) in self.ops.iter().enumerate() {
            for v in BTreeSet::from_iter(op.reads()) {
                readers[v].push(at);
            }
        }
        let layers = 0..self.layers.len();
        if self.streams > 1 {
            for il in layers {
                let mut all = (self.fused.combines.range(self.layers[il].clone())).peekable();
                if all.peek().is_none() {
                    return Err(format!("what layer {il} adds to its streams was not found"));
                }
                // Steered in place: nothing else may read it.
                if let Some((_, c)) = all.find(|(_, c)| readers[c.out].len() != 1) {
                    return Err(format!("layer {il} reads the row {} it adds twice", c.out));
                }
            }
            return Ok(BTreeMap::new());
        }
        let mut writes = BTreeMap::new();
        let mut stream = self.embed;
        for il in layers {
            let first = writes.len();
            let end = self.layers[il].end;
            // What is computed from the stream as the layer gets it.
            let mut from = BTreeSet::from([stream]);
            for at in stream + 1..end {
                if self.ops[at].reads().iter().any(|v| from.contains(v)) {
                    from.insert(at);
                }
            }
            loop {
                let own = readers[stream].iter().copied().filter(|&at| at < end);
                let sums: Vec<(Val, Val)> = own
                    .clone()
                    .filter_map(|at| match self.ops[at] {
                        Op::Pair {
                            how: Two::Add,
                            a,
                            b,
                            fit: Fit::Tile,
                        } if a != b && self.size[a] == self.size[b] => {
                            Some((at, if a == stream { b } else { a }))
                        }
                        _ => None,
                    })
                    .collect();
                stream = match (sums[..].first(), sums.len()) {
                    (Some(&(at, out)), 1) => {
                        if from.contains(&out) {
                            writes.insert(at, stream);
                        }
                        at
                    }
                    (Some(_), _) => {
                        return Err(format!("layer {il} adds to its input in several places"));
                    }
                    // Before the first block the input may be scaled, normed or added to.
                    (None, _) if il == 0 && writes.is_empty() => {
                        match own.collect::<Vec<_>>()[..] {
                            [at] => at,
                            _ => break,
                        }
                    }
                    (None, _) => break,
                };
            }
            if writes.len() == first {
                return Err(format!("what layer {il} adds to its input was not found"));
            }
            let ends = if il + 1 < self.layers.len() {
                self.leaves(il) == Some(stream)
            } else {
                // Norms before the head: of the stream alone.
                let mut rest = self.ops[stream + 1..end].iter();
                rest.all(|o| o.reads().iter().all(|&v| v >= stream))
                    && self.across(end).iter().all(|&v| v >= stream)
            };
            if !ends {
                return Err(format!("layer {il} does more to its input than add to it"));
            }
            let other = |at: &Val| {
                self.fused.inner.contains(at)
                    || self.fused.same.contains(at)
                    || self.fused.scaled.contains_key(at)
            };
            if writes.keys().any(other) {
                return Err(format!("a sum of layer {il} is computed with other parts"));
            }
        }
        Ok(writes)
    }

    /// The value `at` of layer `il`, just made as `t`: steered if it is a write to the stream and
    /// the step steers.
    pub(super) fn written<'a>(
        &self,
        m: &'a Model,
        pass: &Pass<'a>,
        il: usize,
        at: Val,
        t: Tensor<'a>,
        made: &Made<'a>,
    ) -> Tensor<'a> {
        let Some(&stream) = self.known.writes.get(&at).filter(|_| pass.steers(m, il)) else {
            return t;
        };
        let rows = pass.out_rows.filter(|_| made.n != pass.n);
        let size = self.size[at] as i64;
        let flat = |t: Tensor<'a>| match t.ne() {
            [e, _, 1, 1] if e == size => t,
            _ => (pass.ctx).reshape_2d(t, size, t.elements() as i64 / size),
        };
        pass.added_rows(
            m,
            il,
            flat(super::whole(pass.ctx, made[&stream])),
            flat(t),
            rows,
        )
    }
}
