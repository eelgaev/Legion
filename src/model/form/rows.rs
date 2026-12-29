//! Rows of tables in host memory ([`Form::in_ram`]) for a step, side by side per token: they are copied
//! on several threads into a buffer that is kept for the next step ([`PleAhead::buffer`]). A step
//! of 512 tokens can have some 18 MB of them; a fresh vector for each cost up to 6 ms of page
//! faults with the GPU waiting.
//!
//! [`PleAhead::buffer`]: crate::model::qwen4::PleAhead

use std::borrow::Cow;

use super::fuse::InRam;
use super::parts::{Form, Num};
use crate::ggml::types;
use crate::model::core::Model;
use crate::model::qwen4::{self, E4M3};

/// One table's rows of a step.
struct Source<'t> {
    ty: crate::ggml::ffi::ggml_type,
    /// What its numbers are times.
    by: Option<f32>,
    /// Bytes and numbers of a row, and rows per token.
    each: usize,
    row: usize,
    many: usize,
    /// The table with the places of the rows in it, or only those rows, in order.
    bytes: Cow<'t, [u8]>,
    ids: Option<Vec<i32>>,
}

impl Source<'_> {
    /// The rows of token `at` into `out`.
    fn write(&self, at: usize, out: &mut [f32]) {
        for (i, out) in out.chunks_mut(self.row).enumerate() {
            let nth = at * self.many + i;
            let place = self.ids.as_ref().map_or(nth, |ids| ids[nth] as usize);
            let row = &self.bytes[place * self.each..][..self.each];
            match self.ty {
                types::F32 => {
                    for (x, b) in out.iter_mut().zip(row.as_chunks().0) {
                        *x = f32::from_le_bytes(*b);
                    }
                }
                types::BF16 => {
                    for (x, b) in out.iter_mut().zip(row.as_chunks().0) {
                        *x = f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16);
                    }
                }
                // The files' FP8 bytes.
                types::I8 => {
                    let value = &*E4M3;
                    for (x, b) in out.iter_mut().zip(row) {
                        *x = value[*b as usize];
                    }
                }
                ty => out.copy_from_slice(&crate::ggml::dequantize(ty, row, self.row)),
            }
            if let Some(by) = self.by {
                out.iter_mut().for_each(|x| *x *= by);
            }
        }
    }
}

impl Form {
    /// Rows `ids` of table `t`: through the engine's store where it has opened one, else from
    /// host memory.
    fn source<'m>(&self, m: &'m Model, t: &InRam, ids: Vec<i32>) -> Source<'m> {
        let name = self.name(Num::Weight(t.w));
        let table = || m.weights.get(&name).expect("a table of the form");
        let (ty, by) = match self.files.tables.get(&t.w) {
            Some(&(ty, by)) => (ty as crate::ggml::ffi::ggml_type, by),
            None => (table().ty(), None),
        };
        let hashed = self.hashed_table().is_some_and(|h| h.w == t.w);
        let (bytes, ids) = match m.ngram_table().filter(|_| hashed) {
            Some(store) => {
                let ids: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
                let rows = store.fetch(&ids).expect("rows of the model's own files");
                (Cow::Owned(rows), None)
            }
            None => {
                let all = table().host_bytes().expect("in host memory by its name");
                (Cow::Borrowed(all), Some(ids))
            }
        };
        Source {
            ty,
            by,
            each: crate::ggml::row_size(ty, t.row),
            row: t.row,
            many: self.size[t.at] / t.row,
            bytes,
            ids,
        }
    }

    /// The rows of all tables at the places `ids` (per table, of every token of the step) into
    /// `out`, a token's side by side.
    pub(super) fn gather(&self, m: &Model, ids: Vec<Vec<i32>>, out: &mut [f32]) {
        let wide: usize = self.in_ram.iter().map(|t| self.size[t.at]).sum();
        let tokens = out.len() / wide;
        let sources = self.in_ram.iter().zip(ids).map(|(t, mut ids)| {
            // Rows of texts that were left out are read by nothing.
            ids.resize(tokens * (self.size[t.at] / t.row), 0);
            self.source(m, t, ids)
        });
        let sources: Vec<Source<'_>> = sources.collect();
        let write = |first: usize, out: &mut [f32]| {
            for (at, mut row) in out.chunks_mut(wide).enumerate() {
                for s in &sources {
                    let (own, rest) = row.split_at_mut(s.many * s.row);
                    s.write(first + at, own);
                    row = rest;
                }
            }
        };
        let rows: usize = sources.iter().map(|s| s.many * tokens).sum();
        let threads = qwen4::ple_gather_threads(rows, sources.iter().all(|s| s.ids.is_none()));
        if threads == 1 {
            return write(0, out);
        }
        let per = tokens.div_ceil(threads);
        let (write, pin) = (&write, &crate::hw::host_core::off_host_core(&[]));
        std::thread::scope(|scope| {
            for (i, out) in out.chunks_mut(per * wide).enumerate() {
                scope.spawn(move || {
                    crate::hw::host_core::pin_helper(pin);
                    write(i * per, out)
                });
            }
        });
    }
}
