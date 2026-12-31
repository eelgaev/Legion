//! The ids of recent prompts, so the next turn of a long chat tokenizes only its new part (#1509).
//!
//! A prompt is cut into chunks of about [`CHUNK`] bytes, and a chunk's ids are reused where the
//! same chunk came after the same chunks. The ids are always those of the whole prompt:
//!
//! - The special tokens are searched in the whole new prompt, not remembered: a match far on can
//!   change one before it. Each stretch of text between them is tokenized on its own
//!   ([`Tokenizer::encode_text`]), so a prompt can be cut between two of them. A chunk's key
//!   holds its special tokens, so text that only spells one is another chunk. That is also all
//!   that the ranges a client's own spelling is read as text in (`plain`) change.
//! - Inside a stretch, only where [`Cuts`] says that no pre-token reaches over the place, whatever
//!   follows. A stretch without such a place is one chunk. A tokenizer nobody checked for this
//!   ([`super::cuts`]) reads every prompt whole.
//! - A regex that gives up (its backtracking limit) tokenizes the whole prompt again as before.
//! - Texts and special tokens are compared in full, the hash only finds them.
//!
//! What another client can learn from the time a prompt takes is what the KV prefix cache shows
//! too: a chunk is found only behind all the text before it, with the same control vector and the
//! same pictures, and is kept only once its request is in the engine's queue. Chunks can stay
//! longer than the KV blocks of the same prompt.

use std::collections::{BTreeMap, HashMap};
use std::hash::{BuildHasher, RandomState};
use std::sync::{Arc, Mutex, MutexGuard};

use super::{Fragment, Scratch, Tokenizer, parallel};

#[cfg(test)]
mod tests;

/// Bytes after which a chunk ends at the next place it can.
pub(super) const CHUNK: usize = 4 << 10;
/// What an entry takes beside its text and ids: the maps' slots and the allocations.
const ENTRY_BYTES: usize = 256;

/// Where a stretch of text can be cut without changing its ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Cuts {
    /// Before a space after a printable ASCII character, and before a space, newline, comma or
    /// full stop after an ASCII letter or digit or a common Chinese, Japanese or Korean one.
    ///
    /// In every expression of [`super::pre_regex`] and [`super::pre_splits`] a match that holds
    /// the first of the two cannot go on with the second, and the look-aheads end there as at
    /// the end of the text. So the matches before the place read nothing after it, and the next
    /// one starts at it; no expression looks back.
    Words,
    /// Before a newline after another character: Gemma 4 merges over whole lines.
    Lines,
}

impl Cuts {
    /// Whether text can be cut between the neighbours `a` and `b`.
    fn between(self, a: char, b: char) -> bool {
        match self {
            Cuts::Words => {
                let word = a.is_ascii_alphanumeric()
                    || matches!(a, '\u{4E00}'..='\u{9FA5}' | 'ぁ'..='ゖ' | 'ァ'..='ヺ' | '가'..='힣');
                (b == ' ' && a.is_ascii_graphic())
                    || (word && matches!(b, ' ' | '\n' | ',' | '.' | '，' | '。' | '、'))
            }
            Cuts::Lines => b == '\n' && a != '\n',
        }
    }

    /// The first cut of `text` at `from` or later with text on both sides.
    fn next(self, text: &str, from: usize) -> Option<usize> {
        let mut from = from.max(1);
        while from < text.len() && !text.is_char_boundary(from) {
            from += 1;
        }
        let mut before = text.get(..from)?.chars().next_back()?;
        for (i, c) in text[from..].char_indices() {
            if self.between(before, c) {
                return Some(from + i);
            }
            before = c;
        }
        None
    }
}

/// Some of a prompt: text, the special tokens in it, and what it stands for.
struct Chunk {
    text: Box<str>,
    /// Where each special token starts in `text`, and its id.
    specials: Box<[(u32, u32)]>,
    /// [`Context`]'s, as far as they concern this chunk.
    marks: Box<[u64]>,
    ids: Box<[u32]>,
}

impl Chunk {
    fn bytes(&self) -> usize {
        ENTRY_BYTES
            + self.text.len()
            + size_of_val(&*self.specials)
            + size_of_val(&*self.marks)
            + size_of_val(&*self.ids)
    }

    fn is(&self, text: &str, specials: &[(u32, u32)], marks: &[u64]) -> bool {
        *self.text == *text && *self.specials == *specials && *self.marks == *marks
    }
}

/// What sets a prompt apart in the KV prefix cache beside its text.
#[derive(Debug, Clone, Copy, Default)]
pub struct Context<'a> {
    /// The control vector's setting.
    pub salt: &'a [u64],
    /// The token that stands for a picture, and the hashes of the prompt's pictures in order.
    pub pictures: Option<(u32, &'a [u64])>,
}

/// The entry before a chunk (0: none), and the chunk's hash.
type Key = (u64, u64);

struct Entry {
    /// Never used again, so a chunk behind a dropped entry is never found.
    number: u64,
    used: u64,
    chunk: Arc<Chunk>,
}

#[derive(Default)]
struct Entries {
    map: HashMap<Key, Entry>,
    /// By [`Entry::used`], the least recent first. An entry is always newer than those behind it.
    order: BTreeMap<u64, Key>,
    bytes: usize,
    numbers: u64,
    clock: u64,
}

/// See the module. Shared by a model's requests; its lock is never held while tokenizing or
/// comparing a prompt.
pub struct RecentPrompts {
    limit: usize,
    /// [`CHUNK`], less in tests.
    chunk: usize,
    hasher: RandomState,
    entries: Mutex<Entries>,
}

/// A tokenized prompt's chunks, for [`Self::keep`] once the request is taken.
pub struct Seen {
    cache: Arc<RecentPrompts>,
    chunks: Vec<(u64, Arc<Chunk>)>,
    /// Chunks whose ids were there already.
    #[cfg(test)]
    found: usize,
}

impl Seen {
    /// Keeps the prompt's chunks, and drops the least recently used beyond the limit.
    pub fn keep(self) {
        let n = self.chunks.len() as u64;
        let mut e = self.cache.lock();
        let e = &mut *e;
        e.clock += n;
        let mut before = 0;
        for (i, (hash, chunk)) in self.chunks.into_iter().enumerate() {
            let used = e.clock - i as u64;
            let key = (before, hash);
            if let Some(old) = e.map.get_mut(&key) {
                // Another text with the same hash: the rest is not kept.
                if !Arc::ptr_eq(&old.chunk, &chunk)
                    && !old.chunk.is(&chunk.text, &chunk.specials, &chunk.marks)
                {
                    break;
                }
                e.order.remove(&old.used);
                old.used = used;
                before = old.number;
            } else {
                e.numbers += 1;
                before = e.numbers;
                e.bytes += chunk.bytes();
                let number = before;
                e.map.insert(
                    key,
                    Entry {
                        number,
                        used,
                        chunk,
                    },
                );
            }
            e.order.insert(used, key);
        }
        while e.bytes > self.cache.limit
            && let Some((_, key)) = e.order.pop_first()
        {
            if let Some(old) = e.map.remove(&key) {
                e.bytes -= old.chunk.bytes();
            }
        }
    }
}

/// A chunk of the prompt at hand: `frags` of the cut prompt, over `start..end` of its text.
struct Span {
    start: usize,
    end: usize,
    frags: std::ops::Range<usize>,
    specials: Vec<(u32, u32)>,
    marks: Vec<u64>,
}

impl RecentPrompts {
    /// Keeps up to `limit` bytes of text and ids; `None` for 0.
    pub fn new(limit: usize) -> Option<Arc<Self>> {
        (limit > 0).then(|| {
            Arc::new(RecentPrompts {
                limit,
                chunk: CHUNK,
                hasher: RandomState::new(),
                entries: Mutex::default(),
            })
        })
    }

    fn lock(&self) -> MutexGuard<'_, Entries> {
        // Only a panic between two of the maps' updates can poison it: start over.
        self.entries.lock().unwrap_or_else(|e| {
            self.entries.clear_poison();
            let mut e = e.into_inner();
            let (numbers, clock) = (e.numbers, e.clock);
            *e = Entries {
                numbers,
                clock,
                ..Entries::default()
            };
            e
        })
    }

    /// The kept chunks a prompt with these hashes starts with, texts not compared yet.
    fn find(&self, hashes: &[u64]) -> Vec<Arc<Chunk>> {
        let e = self.lock();
        let mut before = 0;
        hashes
            .iter()
            .map_while(|&hash| {
                let entry = e.map.get(&(before, hash))?;
                before = entry.number;
                Some(entry.chunk.clone())
            })
            .collect()
    }
}

impl Tokenizer {
    /// [`Self::encode_plain`]`(text, false, true, plain)`'s ids, with the chunks `cache` has not to be
    /// tokenized again. `None`: tokenize the whole text (short, no known cuts, or a regex gave up).
    pub(super) fn encode_recent(
        &self,
        text: &str,
        plain: &[std::ops::Range<usize>],
        cache: &Arc<RecentPrompts>,
        context: Context<'_>,
    ) -> Option<(Vec<u32>, Seen)> {
        let cuts = self.cuts?;
        // Offsets in a chunk are `u32`.
        if text.len() < cache.chunk || u32::try_from(text.len()).is_err() {
            return None;
        }
        let mut frags = Vec::new();
        let spans = self.spans(text, plain, cuts, cache.chunk, context, &mut frags);
        // The last one goes on in the next turn: not kept.
        let (last, whole) = spans.split_last()?;
        let of = |s: &Span| &text[s.start..s.end];
        let hashes: Vec<u64> = (whole.iter())
            .map(|s| cache.hasher.hash_one((of(s), &s.specials, &s.marks)))
            .collect();
        let mut chunks = cache.find(&hashes);
        let same = (chunks.iter().zip(whole))
            .take_while(|(c, s)| c.is(of(s), &s.specials, &s.marks))
            .count();
        chunks.truncate(same);

        let new = self.encode_spans(text, &frags, &spans[same..])?;
        let n = |ids: &[Vec<u32>]| ids.iter().map(Vec::len).sum::<usize>();
        let mut out = Vec::with_capacity(
            chunks.iter().map(|c| c.ids.len()).sum::<usize>() + n(&new) + 2, // BOS and EOS
        );
        for c in &chunks {
            out.extend_from_slice(&c.ids);
        }
        let mut new = new.into_iter();
        for (s, ids) in whole[same..].iter().zip(&mut new) {
            out.extend_from_slice(&ids);
            chunks.push(Arc::new(Chunk {
                text: of(s).into(),
                specials: s.specials.as_slice().into(),
                marks: s.marks.as_slice().into(),
                ids: ids.into(),
            }));
        }
        debug_assert_eq!(last.end, text.len());
        out.extend(new.flatten());
        let seen = Seen {
            cache: cache.clone(),
            chunks: hashes.into_iter().zip(chunks).collect(),
            #[cfg(test)]
            found: same,
        };
        Some((out, seen))
    }

    /// `text` in chunks; the last one is open and may be empty. A chunk's end depends on nothing
    /// after the character that follows it, so prompts that start alike are cut alike.
    fn spans(
        &self,
        text: &str,
        plain: &[std::ops::Range<usize>],
        cuts: Cuts,
        chunk: usize,
        context: Context<'_>,
        frags: &mut Vec<Fragment>,
    ) -> Vec<Span> {
        let open = |start, frag| Span {
            start,
            end: start,
            frags: frag..frag,
            specials: Vec::new(),
            marks: Vec::new(),
        };
        let mut spans = Vec::with_capacity(text.len() / chunk + 1);
        let mut span = open(0, 0);
        span.marks.extend(context.salt);
        let mut pictures = context.pictures.map_or(&[][..], |(_, h)| h).iter();
        let close = |span: &mut Span, end: usize, frag: usize| {
            let mut done = std::mem::replace(span, open(end, frag));
            (done.end, done.frags.end) = (end, frag);
            done
        };
        for frag in self.partition(text, true, plain) {
            let end = match frag {
                Fragment::Token(id) => {
                    let at = span.end;
                    span.specials.push(((at - span.start) as u32, id));
                    if context.pictures.is_some_and(|(pad, _)| pad == id) {
                        span.marks.extend(pictures.next());
                    }
                    frags.push(frag);
                    at + self.token_text[id as usize].len()
                }
                Fragment::Text(mut start, end) => {
                    while let Some(cut) =
                        cuts.next(&text[start..end], (span.start + chunk).max(start) - start)
                    {
                        let cut = start + cut;
                        frags.push(Fragment::Text(start, cut));
                        spans.push(close(&mut span, cut, frags.len()));
                        start = cut;
                    }
                    frags.push(Fragment::Text(start, end));
                    end
                }
            };
            span.end = end;
            if end - span.start >= chunk {
                spans.push(close(&mut span, end, frags.len()));
            }
        }
        let end = span.end;
        spans.push(close(&mut span, end, frags.len()));
        spans
    }

    /// The ids of each of `spans`, long ones on several threads; `None` if a regex gave up.
    fn encode_spans(
        &self,
        text: &str,
        frags: &[Fragment],
        spans: &[Span],
    ) -> Option<Vec<Vec<u32>>> {
        let run = |spans: &[Span]| -> Option<Vec<Vec<u32>>> {
            let mut scratch = Scratch::default();
            spans
                .iter()
                .map(|s| {
                    let mut ids = Vec::with_capacity((s.end - s.start) / 3 + 1);
                    for frag in &frags[s.frags.clone()] {
                        match *frag {
                            Fragment::Token(id) => ids.push(id),
                            Fragment::Text(s, e) => {
                                self.encode_text(&text[s..e], &mut scratch, &mut ids)
                            }
                        }
                    }
                    (!scratch.gave_up).then_some(ids)
                })
                .collect()
        };
        let bytes: usize = spans.iter().map(|s| s.end - s.start).sum();
        let threads = parallel::threads(bytes).min(bytes / parallel::CHUNK_BYTES);
        if threads < 2 || spans.len() < 2 {
            return run(spans);
        }
        let mut jobs = Vec::with_capacity(threads);
        let (mut rest, mut sum) = (spans, 0);
        let mut n = 0;
        for s in spans {
            n += 1;
            sum += s.end - s.start;
            if sum >= bytes.div_ceil(threads) {
                let (job, more) = rest.split_at(n);
                jobs.push(job);
                (rest, sum, n) = (more, 0, 0);
            }
        }
        if !rest.is_empty() {
            jobs.push(rest);
        }
        let run = &run;
        let parts: Vec<_> = std::thread::scope(|sc| {
            let jobs: Vec<_> = (jobs.into_iter())
                .map(|job| sc.spawn(move || run(job)))
                .collect();
            jobs.into_iter()
                .map(|j| j.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                .collect()
        });
        let mut out = Vec::with_capacity(spans.len());
        for part in parts {
            out.extend(part?);
        }
        Some(out)
    }
}
