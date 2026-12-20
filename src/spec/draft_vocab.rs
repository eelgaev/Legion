//! A fixed list of token ids an MTP head drafts over (`--spec-draft-vocab-list`, #1394): a
//! draft pass then scores only those rows of the output head (a copy of them, made at load)
//! instead of all of them, so it reads a tenth of the head on Qwen4 (24,000 of 248,320 rows).
//! Every draft is still verified by the target with its whole head, but the drafts and their
//! probabilities change, and with them the draft depth and the verify steps' width, which can
//! change the text (byte-identical to the full head's only at a fixed width:
//! `--deterministic`, or `--spec-fixed --spec-p-min 0`); a token outside the list is never drafted.
//!
//! Same idea as Basalt's MTP draft vocabulary (github.com/jesdga95/basalt, MIT): its converter
//! writes the list into the pack and its drafter scores those rows. The list shipped here
//! (`builtin`) is Basalt's `data/draft-vocab/qwen4-mtp.txt`: the 24,000 tokens Qwen4-35B-A3B
//! generates most over chat, writing, math, structured output, code and tool calls, plus the
//! control tokens.

/// The shipped list for Qwen4 vocabularies (`builtin`), from Basalt (see the module docs).
const QWEN4_MTP: &str = include_str!("../../data/draft-vocab/qwen4-mtp.txt");

/// The vocabulary size the shipped list is for (Qwen4-35B-A3B, Qwen3.8-Flash-Next).
pub const QWEN4_VOCAB: usize = 248_320;

/// The `--spec-draft-vocab-list` value that names the shipped list.
pub const BUILTIN: &str = "builtin";

/// The token ids of a list's text: decimal ids separated by white space, `#` starting a comment
/// to the end of its line. Returned ascending, each once.
pub fn parse(text: &str) -> Result<Vec<u32>, String> {
    let mut ids = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("");
        for word in line.split_whitespace() {
            let id = word
                .parse::<u32>()
                .map_err(|_| format!("line {}: {word:?} is not a token id", n + 1))?;
            ids.push(id);
        }
    }
    ids.sort_unstable();
    ids.dedup();
    Ok(ids)
}

/// The token ids `--spec-draft-vocab-list list` names for a vocabulary of `n_vocab` tokens:
/// the shipped list ([`BUILTIN`], Qwen4 vocabularies only) or a file's ([`parse`]). Every id
/// must be below `n_vocab`, and the list must leave some out (else it changes nothing).
pub fn load(list: &str, n_vocab: usize) -> Result<Vec<u32>, String> {
    let ids = if list == BUILTIN {
        if n_vocab != QWEN4_VOCAB {
            return Err(format!(
                "the builtin list is for Qwen4's {QWEN4_VOCAB}-token vocabulary, not {n_vocab} \
                 tokens: pass a file"
            ));
        }
        parse(QWEN4_MTP)?
    } else {
        let text = std::fs::read_to_string(list).map_err(|e| format!("reading {list}: {e}"))?;
        parse(&text).map_err(|e| format!("{list}: {e}"))?
    };
    check(ids, n_vocab)
}

/// The rows a list's head drafts over: `ids` (ascending, each below `n_vocab`) and the
/// vocabulary's first `n` tokens (`--spec-draft-vocab n` beside the list; 0: none), ascending,
/// each once. `None` when they cover the whole `n_vocab`-token vocabulary (then the head drafts
/// over all of it), `n` at or past it included, which is checked before anything is built.
pub fn rows(ids: Vec<u32>, n: usize, n_vocab: usize) -> Option<Vec<u32>> {
    if n >= n_vocab {
        return None;
    }
    let out = if n == 0 {
        ids
    } else {
        let mut out: Vec<u32> = (0..n as u32).collect();
        out.extend(ids.into_iter().filter(|&i| i as usize >= n));
        out
    };
    (out.len() < n_vocab).then_some(out)
}

/// `ids` (ascending) if they fit a vocabulary of `n_vocab` tokens and leave some out.
fn check(ids: Vec<u32>, n_vocab: usize) -> Result<Vec<u32>, String> {
    match ids.last() {
        None => Err("the list holds no token id".into()),
        Some(&last) if last as usize >= n_vocab => Err(format!(
            "token id {last} is past the {n_vocab}-token vocabulary"
        )),
        _ if ids.len() >= n_vocab => Err(format!(
            "the list holds the whole {n_vocab}-token vocabulary: no effect"
        )),
        _ => Ok(ids),
    }
}

/// `--spec-draft-vocab-conv on`: the conversation tokens each drafting sequence scores beside
/// the list. Basalt keeps 1,024 context rows; on one GB10 with Qwen4-35B-A3B, 256 drafted the
/// json answer as well (+10%) and cost each draft pass half as much (+0.03 ms, 1,024: +0.06).
pub const CONV_ON: usize = 256;

/// The `--spec-draft-vocab-conv` value: `off` (0), `on` ([`CONV_ON`]) or a number of rows.
pub fn parse_conv(s: &str) -> Result<usize, String> {
    match s {
        "off" => Ok(0),
        "on" => Ok(CONV_ON),
        _ => s
            .parse::<usize>()
            .ok()
            .filter(|&n| n <= 65_536)
            .ok_or_else(|| format!("{s:?}: expected off, on or a number of rows up to 65536")),
    }
}

/// The tokens of each sequence's conversation the draft list lacks (`--spec-draft-vocab-conv`,
/// #1394): the head scores them beside the list's rows, so a token outside the list stays
/// draftable once the prompt or the answer has used it. Basalt's MTP draft vocabulary keeps
/// such context rows the same way (github.com/jesdga95/basalt, MIT, jesdga95: "the tokens the
/// list lacks that the conversation used").
///
/// Per sequence, the last `k` distinct such tokens it took in, least recently used first.
pub struct ConvVocab {
    k: usize,
    /// Per token id: in the list (never a conversation row).
    listed: Vec<bool>,
    seqs: std::collections::HashMap<u64, SeqConv>,
}

#[derive(Default)]
struct SeqConv {
    /// The sequence's tokens taken in so far.
    seen: usize,
    /// The last of them ([`ConvVocab::update_from`]).
    last: Option<u32>,
    /// Distinct tokens outside the list, least recently used first, at most `k`.
    rows: Vec<u32>,
}

impl ConvVocab {
    /// `k` rows per sequence over a vocabulary of `n_vocab` tokens, `listed` (ascending, each
    /// below `n_vocab`) being the rows the head scores anyway.
    pub fn new(k: usize, listed: &[u32], n_vocab: usize) -> Self {
        let mut l = vec![false; n_vocab];
        for &i in listed {
            if let Some(b) = l.get_mut(i as usize) {
                *b = true;
            }
        }
        Self {
            k,
            listed: l,
            seqs: Default::default(),
        }
    }

    /// Takes in sequence `seq`'s tokens up to `tokens`' end (its whole conversation so far: the
    /// ones past what it took in before are new; a shorter one starts it again) and returns
    /// its rows, least recently used first.
    pub fn update(&mut self, seq: u64, tokens: &[u32]) -> &[u32] {
        let (k, listed) = (self.k, &self.listed);
        let s = self.seqs.entry(seq).or_default();
        if tokens.len() < s.seen {
            *s = SeqConv::default();
        }
        let new = &tokens[s.seen..];
        s.seen = tokens.len();
        s.last = tokens.last().copied();
        // The new tokens' last `k` distinct ones outside the list, newest first.
        let mut fresh: Vec<u32> = Vec::new();
        let mut set = std::collections::HashSet::new();
        for &t in new.iter().rev() {
            let out = listed.get(t as usize).is_some_and(|&l| !l);
            if out && set.insert(t) {
                fresh.push(t);
                if fresh.len() == k {
                    break;
                }
            }
        }
        if !fresh.is_empty() {
            s.rows.retain(|t| !set.contains(t));
            s.rows.extend(fresh.iter().rev());
            let over = s.rows.len().saturating_sub(k);
            s.rows.drain(..over);
        }
        &s.rows
    }

    /// [`Self::update`] for a [`crate::spec::ModelDrafter`], whose request's tokens from
    /// `start` on may differ from the ones taken in before (rows at or past `start` were
    /// rejected): a sequence that took in a token before `start`'s, or whose last token taken
    /// in changed, starts again from `tokens`. A step re-runs the last token taken in (its
    /// bonus token, at `start`), so plain decode keeps going on; a rebuild finds the same rows
    /// as taking the tokens in step by step would.
    pub fn update_from(&mut self, seq: u64, tokens: &[u32], start: usize) -> &[u32] {
        self.rewind(seq, tokens, start);
        self.update(seq, tokens)
    }

    /// The rollback half of [`Self::update_from`], for a request that only takes its tokens
    /// in (no drafts asked): a sequence whose tokens from `start` on rewrote ones it took in
    /// before starts again, so that its next draft rebuilds its rows from `tokens` instead of
    /// keeping the rejected ones.
    pub fn rewind(&mut self, seq: u64, tokens: &[u32], start: usize) {
        if let Some(s) = self.seqs.get_mut(&seq) {
            let rewritten =
                start + 1 < s.seen || (s.seen > 0 && tokens.get(s.seen - 1).copied() != s.last);
            if rewritten {
                *s = SeqConv::default();
            }
        }
    }

    /// Forgets `seq`.
    pub fn release(&mut self, seq: u64) {
        self.seqs.remove(&seq);
    }
}

/// A pass's conversation inputs for `rows` (per output row, up to `k` token ids; rows past
/// `rows` have none) over `n_out` output rows: the ids (padding 0), the ids as F32, and the
/// mask added to their logits (0, or -inf for padding).
pub fn conv_inputs(rows: &[Vec<u32>], k: usize, n_out: usize) -> (Vec<i32>, Vec<f32>, Vec<f32>) {
    let mut ids = vec![0i32; k * n_out];
    let mut tok = vec![0f32; k * n_out];
    let mut mask = vec![f32::NEG_INFINITY; k * n_out];
    for (r, row) in rows.iter().take(n_out).enumerate() {
        for (j, &t) in row.iter().take(k).enumerate() {
            ids[r * k + j] = t as i32;
            tok[r * k + j] = t as f32;
            mask[r * k + j] = 0.0;
        }
    }
    (ids, tok, mask)
}

#[cfg(test)]
mod tests;
