//! `form.json` as the importer writes it, read into the parts [`super`] builds graphs from. Every
//! value is one flat row of numbers per token. A part, or a detail of one, that has no graph here
//! is refused by name when the model loads, never skipped ([`super::read`]).
//!
//! The file is made from the model's own files on the machine that runs it. It names no model:
//! nothing here knows which one it is.

use std::collections::BTreeMap;
use std::ops::Range;

use super::folds::Fold;
use super::fuse::{Fused, InRam};
use crate::model::qwen4::NGRAM_TABLE;

/// The `format` this reads.
pub const FORMAT: u64 = 1;

/// How the names of tables begin that stay in host memory ([`Form::in_ram`],
/// [`crate::model::core::Model::placement`]).
pub const HOST_ROWS: &str = "host_rows.";

/// A value: the index of the part that makes it.
pub type Val = usize;

/// Numbers that are the same for every token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Num {
    /// A weight of the files, by its number.
    Weight(usize),
    /// Computed from weights when the model loads: into [`Form::folds`].
    Fold(usize),
    /// Written in the form itself: into [`Form::tables`].
    Table(usize),
}

/// How the numbers of a head turn together.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pairs {
    /// `i` with `i + dims / 2`.
    Half,
    /// `2 i` with `2 i + 1`.
    Next,
}

/// The frequencies of a rotation, half its `dims`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Turn {
    /// Stated in the form: into [`Form::freqs`].
    Known(usize),
    /// Made of weights at load: these are one over them.
    Made(Num),
}

impl Turn {
    fn made(self) -> Option<Num> {
        match self {
            Turn::Known(_) => None,
            Turn::Made(n) => Some(n),
        }
    }
}

/// Functions of one number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    Silu,
    Sigmoid,
    Relu,
    Tanh,
    Gelu,
    GeluTanh,
    Softplus,
    Exp,
    Sqrt,
    Abs,
    Sign,
    /// 1 above 0, else 0.
    Step,
    /// Its exponential less one.
    Expm1,
    Log,
    /// One over it.
    Over,
}

/// Two numbers into one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Two {
    Mul,
    Add,
    Sub,
    Div,
}

/// Which number of a shorter second row goes with each number of the first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fit {
    /// The row over and over; also a row of the same length.
    Tile,
    /// Each number stands for this many of the first row's.
    Stand(usize),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    Tokens,
    /// The token's row of weight `w`.
    Embed {
        w: usize,
    },
    /// The row of `table` at the token's position in its text; `last`: that one for every later
    /// position.
    Positions {
        table: Num,
        last: Option<usize>,
    },
    /// Weight `w` (`[out, in]`; `turned`: `[in, out]`) times `x`.
    Linear {
        x: Val,
        w: usize,
        turned: bool,
    },
    /// Matrix `i` of weight `w` (`[matrices, out, in]`; `turned`: `[matrices, in, out]`) times
    /// `x`, for each of the `n` numbers `i` of `ids`; `x` is one row for all, or one for each.
    Experts {
        x: Val,
        w: usize,
        ids: Val,
        n: usize,
        turned: bool,
    },
    /// Per block of `width` numbers: over the root of the mean square plus `eps`; with `center`,
    /// of the numbers less their mean.
    Norm {
        x: Val,
        width: usize,
        eps: f32,
        center: bool,
    },
    /// Rotary positions: of each block of `width`, the first `dims` numbers turn by position ×
    /// frequency and are then times `scale`.
    Rotate {
        x: Val,
        width: usize,
        dims: usize,
        pairs: Pairs,
        /// Added to the token's position.
        offset: i64,
        freq: Turn,
        scale: f32,
    },
    /// `x` and numbers `y`, one by one.
    Fixed {
        how: Two,
        x: Val,
        y: Num,
        fit: Fit,
    },
    Scale {
        x: Val,
        by: f32,
    },
    Shift {
        x: Val,
        by: f32,
    },
    Pair {
        how: Two,
        a: Val,
        b: Val,
        fit: Fit,
    },
    Act(Act, Val),
    Clamp {
        x: Val,
        min: f32,
        max: f32,
    },
    /// The numbers `at..to` of every block of `width`.
    Cut {
        x: Val,
        at: usize,
        to: usize,
        width: usize,
    },
    /// The first block of each row, then the second of each, ..; block widths beside the rows.
    Join(Vec<(Val, usize)>),
    /// The row `n` times.
    Repeat {
        x: Val,
        n: usize,
    },
    /// The row as a table `[a, b]` of blocks of `d`, rows and columns exchanged.
    Turn {
        x: Val,
        a: usize,
        b: usize,
        d: usize,
    },
    Softmax {
        x: Val,
        width: usize,
    },
    /// The sum of every block of `width`.
    Sum {
        x: Val,
        width: usize,
    },
    /// The sum of the row's `n` blocks.
    Fold {
        x: Val,
        n: usize,
    },
    /// Where the `n` largest numbers of every block of `width` are in it, the largest first.
    Top {
        x: Val,
        n: usize,
        width: usize,
    },
    /// The numbers of `x` at the places a [`Op::Top`] over blocks of `width` found.
    Take {
        x: Val,
        ids: Val,
        width: usize,
    },
    /// Rows `ids` of `table`.
    Rows {
        table: Num,
        ids: Val,
    },
    /// `x` in the blocks of `width` that `ids` names (`others`: in the others), `fill` elsewhere.
    Only {
        x: Val,
        ids: Val,
        width: usize,
        others: bool,
        fill: f32,
    },
    /// `x`, minus infinity where the number of `by` is above `above`.
    Drop {
        x: Val,
        by: Val,
        above: f32,
    },
    Attention(Attention),
    /// Block `i` of the row's `n` blocks times matrix `i` of weight `w` (`[n, out, in]`;
    /// `turned`: `[n, in, out]`), whatever shape the files give the same numbers.
    Blocks {
        x: Val,
        w: usize,
        n: usize,
        turned: bool,
    },
    /// Each number with its values at the last `n` tokens, the oldest first, 0 before the text.
    Recent {
        x: Val,
        n: usize,
    },
    /// Each number of the last `n` tokens times weights of its own (`w`: `[numbers, 1, n]`),
    /// summed. `step`: every so many tokens back only, from the token itself.
    ShortConv {
        x: Val,
        w: usize,
        n: usize,
        step: usize,
    },
    /// Per token the table `a` (`[rows, inner]`) times the table `b` (`[inner, numbers]`).
    Tables {
        a: Val,
        b: Val,
        inner: usize,
    },
    /// The token's row of weight `w`, whole numbers that are places in a row.
    Listed {
        w: usize,
    },
    Hash(Hash),
    Scan(Scan),
    Delta(Delta),
    /// Per head, the logarithm of the sum of the exponentials of attention `of`'s scores.
    Mass {
        of: Val,
    },
}

/// Sums that decay from token to token, one per head, width and depth: `S = decay · S + u · b`,
/// then `y` = the sum over the depth of `S · c`, `heads × width` numbers.
#[derive(Debug, Clone, PartialEq)]
pub struct Scan {
    /// `heads × width` numbers `u`.
    pub x: Val,
    /// One number per head: the decay itself, or with `rate` the time that passes, the decay
    /// being the exponential of `rate` times it.
    pub time: Result<Val, Num>,
    /// `b` and `c`, each `groups × depth` numbers; ones without.
    pub io: Option<(Val, Val)>,
    /// One per head, or per head and depth.
    pub rate: Option<Num>,
    /// Whether `u` is times the time that passes.
    pub timed: bool,
    pub heads: usize,
    pub width: usize,
    pub depth: usize,
    pub groups: usize,
}

/// A table `T` per head, `[keys, width]`, that learns every token: `T = exp(decay) · T`, then
/// `T += beta · k · (v - k · T)`, and `y = scale · q · T`.
#[derive(Debug, Clone, PartialEq)]
pub struct Delta {
    pub q: Val,
    pub k: Val,
    pub v: Val,
    pub beta: Val,
    /// One per head, or with `wide` per head and key.
    pub decay: Val,
    pub wide: bool,
    pub heads: usize,
    pub keys: usize,
    pub width: usize,
    pub scale: f32,
}

/// Places in a row made from the last `n` tokens' ids, one per `times`: `(t0 · times[0]) ^ (t1 ·
/// times[1]) ^ ..` in 64 bits, the token itself first, modulo `modulo` and `plus`. From the first
/// token `end` before the token itself on, and before the text, every id counts as `end`.
#[derive(Debug, Clone, PartialEq)]
pub struct Hash {
    pub n: usize,
    pub times: Vec<Vec<i64>>,
    pub modulo: Vec<i64>,
    pub plus: Vec<i64>,
    pub end: i64,
}

impl Hash {
    /// The places for `token` after `before` (the oldest first; `None`: before the text).
    pub fn places(&self, token: u32, before: &[Option<u32>], out: &mut Vec<i32>) {
        let mut ids = vec![i64::from(token)];
        let mut over = false;
        for b in before.iter().rev().take(self.n - 1) {
            let id = b.map_or(self.end, i64::from);
            over |= id == self.end;
            ids.push(if over { self.end } else { id });
        }
        ids.resize(self.n, self.end);
        let one = |times: &Vec<i64>| {
            let all = ids.iter().zip(times).map(|(t, by)| t.wrapping_mul(*by));
            all.fold(0, |a, b| a ^ b)
        };
        let rows = self.times.iter().zip(&self.modulo).zip(&self.plus);
        out.extend(rows.map(|((t, m), p)| (one(t).rem_euclid(*m) + p) as i32));
    }
}

/// Causal attention: `heads` queries over `stored` keys and values, softmax of `scale` × the
/// product.
#[derive(Debug, Clone, PartialEq)]
pub struct Attention {
    pub q: Val,
    pub k: Val,
    pub v: Val,
    pub heads: usize,
    pub stored: usize,
    pub scale: f32,
    /// The last so many tokens only, 0 for all.
    pub window: usize,
    /// Per head: times the distance to a token, taken off its score.
    pub slope: Option<Num>,
    pub sink: Option<Sink>,
    pub choose: Option<Choose>,
    pub also: Option<Also>,
}

/// A second list of keys and values in the same softmax, one entry for every `every` tokens: what
/// the parts make at the last of them. It counts from there on, however long ago that is.
#[derive(Debug, Clone, PartialEq)]
pub struct Also {
    pub k: Val,
    pub v: Val,
    pub every: usize,
}

/// One more score per head in the softmax, whose share goes nowhere.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Sink {
    Fixed(Num),
    Row(Val),
}

/// Attention to the `largest` tokens of a score of its own only: over its `heads`, the sum of
/// `weight` × the positive part of `scale` × `q` · `k` (one key for all of them). With `every`
/// above 1 it is groups of so many tokens that are chosen, each by the key at its last token and
/// only once that is there.
#[derive(Debug, Clone, PartialEq)]
pub struct Choose {
    pub q: Val,
    pub k: Val,
    pub weight: Option<Val>,
    pub heads: usize,
    pub scale: f32,
    pub largest: usize,
    pub every: usize,
    /// Whether the tokens of the group that is not full yet are attended to as well.
    pub rest: bool,
    /// Whether it chooses among the entries of [`Also`] rather than the tokens.
    pub listed: bool,
}

impl Op {
    /// The values it reads.
    pub fn reads(&self) -> Vec<Val> {
        match self {
            Op::Tokens
            | Op::Embed { .. }
            | Op::Positions { .. }
            | Op::Listed { .. }
            | Op::Hash(_) => vec![],
            Op::Linear { x, .. }
            | Op::Norm { x, .. }
            | Op::Rotate { x, .. }
            | Op::Fixed { x, .. }
            | Op::Scale { x, .. }
            | Op::Shift { x, .. }
            | Op::Act(_, x)
            | Op::Clamp { x, .. }
            | Op::Cut { x, .. }
            | Op::Repeat { x, .. }
            | Op::Turn { x, .. }
            | Op::Softmax { x, .. }
            | Op::Sum { x, .. }
            | Op::Fold { x, .. }
            | Op::Top { x, .. }
            | Op::Rows { ids: x, .. }
            | Op::Blocks { x, .. }
            | Op::Recent { x, .. }
            | Op::ShortConv { x, .. }
            | Op::Mass { of: x } => vec![*x],
            Op::Scan(s) => {
                let io = s.io.into_iter().flat_map(|(b, c)| [b, c]);
                [s.x].into_iter().chain(s.time.ok()).chain(io).collect()
            }
            Op::Delta(d) => vec![d.q, d.k, d.v, d.beta, d.decay],
            Op::Join(xs) => xs.iter().map(|x| x.0).collect(),
            Op::Experts { x, ids, .. } | Op::Take { x, ids, .. } | Op::Only { x, ids, .. } => {
                vec![*x, *ids]
            }
            Op::Pair { a, b, .. } | Op::Tables { a, b, .. } => vec![*a, *b],
            Op::Drop { x, by, .. } => vec![*x, *by],
            Op::Attention(a) => a.reads(),
        }
    }

    /// The numbers it reads.
    pub fn numbers(&self) -> Vec<Num> {
        match self {
            Op::Embed { w }
            | Op::Linear { w, .. }
            | Op::Experts { w, .. }
            | Op::Blocks { w, .. }
            | Op::Listed { w }
            | Op::ShortConv { w, .. } => vec![Num::Weight(*w)],
            Op::Scan(s) => s.time.err().into_iter().chain(s.rate).collect(),
            Op::Positions { table, .. } | Op::Rows { table, .. } => vec![*table],
            Op::Fixed { y, .. } => vec![*y],
            Op::Rotate { freq, .. } => freq.made().into_iter().collect(),
            Op::Attention(a) => {
                let sink = match a.sink {
                    Some(Sink::Fixed(n)) => Some(n),
                    _ => None,
                };
                a.slope.into_iter().chain(sink).collect()
            }
            _ => vec![],
        }
    }
}

impl Attention {
    fn reads(&self) -> Vec<Val> {
        let mut all = vec![self.q, self.k, self.v];
        if let Some(Sink::Row(x)) = self.sink {
            all.push(x);
        }
        if let Some(c) = &self.choose {
            all.extend([c.q, c.k].into_iter().chain(c.weight));
        }
        if let Some(l) = &self.also {
            all.extend([l.k, l.v]);
        }
        all
    }

    /// What it keeps of every token.
    fn keeps(&self) -> [Option<Val>; 5] {
        let also = self.also.as_ref();
        let choose = self.choose.as_ref().map(|c| c.k);
        let (k, v) = (also.map(|l| l.k), also.map(|l| l.v));
        [Some(self.k), Some(self.v), choose, k, v]
    }

    /// Whether some of it goes by groups of tokens. Then its cache has every token of the text,
    /// also where only the last ones are attended to one by one.
    pub fn grouped(&self) -> bool {
        self.also.is_some() || self.choose.as_ref().is_some_and(|c| c.every > 1)
    }

    /// The tokens before a query its cache needs; 0 for all.
    pub fn slides(&self) -> usize {
        if self.grouped() { 0 } else { self.window }
    }

    /// Whether the scores are more than a product: then Legion's shared attention does not
    /// compute it ([`super::attend`]).
    pub fn special(&self) -> bool {
        self.slope.is_some() || self.sink.is_some() || self.choose.is_some() || self.also.is_some()
    }
}

/// What a model computes for one token, in order.
#[derive(Debug, Clone, PartialEq)]
pub struct Form {
    pub ops: Vec<Op>,
    /// Numbers per token of each value.
    pub size: Vec<usize>,
    /// Weight -> its shape, as the files have it (rows first).
    pub weights: BTreeMap<usize, Vec<usize>>,
    /// Numbers made of weights at load.
    pub folds: Vec<Fold>,
    /// Numbers of the form's own, with their shapes.
    pub tables: Vec<(Vec<usize>, Vec<f32>)>,
    /// Frequencies of the rotations, half of [`Op::Rotate`]'s `dims` each.
    pub freqs: Vec<Vec<f32>>,
    /// The part that looks the token up for the first layer.
    pub embed: usize,
    /// Layer `il` is the parts `layers[il]`, one attention each at most. The last one ends where
    /// the output head begins.
    pub layers: Vec<Range<usize>>,
    /// Rows as wide as the embedding side by side in what a layer hands to the next one.
    pub streams: usize,
    /// Per layer, its attention, or if it has none the first other part that brings earlier tokens
    /// in: sums and tables carried from token to token; in a model with none of these its short
    /// convolutions.
    pub mixers: Vec<usize>,
    /// Per layer, what its parts carry from token to token ([`super::carried`]).
    pub states: Vec<Vec<[i64; 3]>>,
    /// The part that makes the logits from the last layer's value; what follows it are functions
    /// of the logits alone.
    pub head: usize,
    /// Longest text it is right for, where the model or the form has one.
    pub context: Option<usize>,
    /// The weights that are places in a row, each number of them below this.
    pub below: BTreeMap<usize, usize>,
    /// Parts that are computed together.
    pub fused: Fused,
    /// Tables whose rows the host looks up.
    pub in_ram: Vec<InRam>,
    /// How the files have some of the weights.
    pub files: Files,
    /// What every step asks for.
    pub known: Known,
}

/// What follows from all the parts of a form and is asked for at every step: found once, when it
/// is read ([`Form::find_known`]).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Known {
    /// The hashes whose places some part of the graph reads: more than tables in host memory do.
    pub seen: Vec<Val>,
    /// Whether some layer's attention only runs over a gathered cache.
    pub gathers: bool,
    /// Whether some part's scan may run in `ggml_ssm_scan`, which reads its slots by their ids.
    pub scans: bool,
    /// See [`Form::cache_of`], [`Form::first_reader`] and [`Form::leaves`].
    pub caches: Vec<usize>,
    pub first: BTreeMap<Num, Val>,
    pub leaves: Vec<Option<Val>>,
    /// See [`Form::starts_alone`].
    pub alone: Vec<bool>,
    /// See [`Form::find_writes`]; the reason if they are not known.
    pub writes: BTreeMap<Val, Val>,
    pub no_writes: Option<String>,
}

/// What of the files' own formats the graph has to know, beside the types and scales of the
/// loaded tensors.
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub struct Files {
    /// Stacks whose matrices are put together from rows with scales of their own.
    pub parted: std::collections::BTreeSet<usize>,
    /// Weights of codes with scales, which only the general matrix products read.
    #[serde(default)]
    pub scaled: std::collections::BTreeSet<usize>,
    /// Tables in host memory: ggml's type of their rows, and what those are times.
    pub tables: BTreeMap<usize, (i32, Option<f32>)>,
}

/// One layer's cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cache {
    /// Numbers per head: the wider of keys and values.
    pub head: usize,
    /// Heads of the keys and values, and those behind them: `also` of an [`Also`], then those
    /// that hold a [`Choose`]'s key.
    pub stored: usize,
    pub more: usize,
    pub also: usize,
}

impl Form {
    /// The attention of layer `il`, if it is one.
    pub fn attends(&self, il: usize) -> Option<&Attention> {
        match &self.ops[self.mixers[il]] {
            Op::Attention(a) => Some(a),
            _ => None,
        }
    }

    /// How many numbers `n` is.
    pub fn count(&self, n: Num) -> usize {
        match n {
            Num::Weight(w) => self.weights[&w].iter().product(),
            Num::Fold(i) => self.folds[i].shape.iter().product(),
            Num::Table(i) => self.tables[i].1.len(),
        }
    }

    /// Whether no layer attends. The engine counts a text's tokens in blocks of the KV cache, so
    /// the first layer then has the smallest one, which nothing reads.
    pub fn no_attention(&self) -> bool {
        (0..self.layers.len()).all(|il| self.attends(il).is_none())
    }

    /// What layer `il` keeps of every token.
    pub fn cache(&self, il: usize) -> Cache {
        let Some(a) = self.attends(il) else {
            return Cache {
                head: 1,
                stored: 1,
                more: 0,
                also: 0,
            };
        };
        let list = a.also.iter().flat_map(|l| [l.k, l.v]);
        let widths = [a.k, a.v].into_iter().chain(list);
        let head = widths.map(|x| self.size[x] / a.stored).max().unwrap_or(1);
        let also = if a.also.is_some() { a.stored } else { 0 };
        // A group's keys for its choice have a cache of their own.
        let choice = (a.choose.as_ref().filter(|_| !self.sparse_layer(il)))
            .map_or(0, |c| self.size[c.k].div_ceil(head));
        Cache {
            head,
            stored: a.stored,
            more: also + choice,
            also,
        }
    }

    /// The layer whose keys and values layer `il` reads: the first that keeps the same ones.
    pub fn cache_of(&self, il: usize) -> usize {
        self.known
            .caches
            .get(il)
            .copied()
            .unwrap_or_else(|| self.find_cache_of(il))
    }

    fn find_cache_of(&self, il: usize) -> usize {
        let Some(a) = self.attends(il) else {
            return il;
        };
        let same = |o: &Attention| o.keeps() == a.keeps() && o.window == a.window;
        (0..il)
            .find(|&o| self.attends(o).is_some_and(same))
            .unwrap_or(il)
    }

    /// Fills [`Form::known`].
    pub(super) fn find_known(&mut self) {
        let hashes = (self.ops.iter().enumerate()).filter(|(_, o)| matches!(o, Op::Hash(_)));
        let seen = hashes.map(|(h, _)| h).filter(|h| {
            let mut readers = (0..self.ops.len()).filter(|&o| self.ops[o].reads().contains(h));
            !readers.all(|o| self.in_ram.iter().any(|t| t.at == o))
        });
        self.known = Known {
            seen: seen.collect(),
            gathers: (0..self.layers.len()).any(|il| self.attends_itself(il)),
            scans: self.ops.iter().any(|o| matches!(o, Op::Scan(_))),
            caches: (0..self.layers.len())
                .map(|il| self.find_cache_of(il))
                .collect(),
            first: (self.ops.iter().enumerate().rev())
                .flat_map(|(at, o)| o.numbers().into_iter().map(move |n| (n, at)))
                .collect(),
            leaves: (0..self.layers.len())
                .map(|il| self.find_leaves(il))
                .collect(),
            alone: Vec::new(),
            writes: BTreeMap::new(),
            no_writes: None,
        };
        self.known.alone = (0..self.layers.len())
            .map(|il| self.find_alone(il))
            .collect();
        match self.find_writes() {
            Ok(w) => self.known.writes = w,
            Err(why) => self.known.no_writes = Some(why),
        }
    }

    /// Rows of the token table, and logits.
    pub fn vocab(&self) -> usize {
        self.size[self.head]
    }

    /// The layer part `at` belongs to.
    pub fn layer_of(&self, at: usize) -> Option<usize> {
        self.layers.iter().position(|l| l.contains(&at))
    }

    /// The first part that reads `n`.
    pub fn first_reader(&self, n: Num) -> Val {
        if let Some(&at) = self.known.first.get(&n) {
            return at;
        }
        (self.ops.iter())
            .position(|o| o.numbers().contains(&n))
            .expect("numbers of the form")
    }

    /// The layer that reads `n` first; `None` for the token table and the output matrix.
    fn first_layer(&self, n: Num) -> (Option<usize>, usize) {
        let at = self.first_reader(n);
        // Behind the head: with the last layer.
        let il = (at != self.embed && at != self.head)
            .then(|| self.layer_of(at).unwrap_or(self.layers.len() - 1));
        (il, at)
    }

    /// The name `n` has in the loaded model: `token_embd.weight` and `output.weight` for the ends
    /// (what the core's head and the layer split look for), [`HOST_ROWS`] before those of
    /// [`Form::in_ram`], else by its first layer.
    pub fn name(&self, n: Num) -> String {
        if let Some(t) = self.in_ram.iter().find(|t| Num::Weight(t.w) == n) {
            return match self.hashed_table() {
                Some(h) if h.w == t.w => NGRAM_TABLE.into(),
                _ => format!("{HOST_ROWS}{}.weight", t.w),
            };
        }
        if let Some(name) = self.fused.names.get(&n) {
            return name.clone();
        }
        let (il, at) = self.first_layer(n);
        match (il, n) {
            (None, _) if at == self.head => "output.weight".into(),
            (None, _) => "token_embd.weight".into(),
            (Some(il), Num::Weight(w)) => format!("blk.{il}.w{w}.weight"),
            (Some(il), Num::Fold(i)) => format!("blk.{il}.made{i}.weight"),
            (Some(il), Num::Table(i)) => format!("blk.{il}.table{i}.weight"),
        }
    }

    /// The one table looked up at hashed places, if there is one alone: the engine reads its rows
    /// through its store for such tables ([`crate::residency::lookup_table`]), from wherever they
    /// are in the files.
    pub fn hashed_table(&self) -> Option<&InRam> {
        let mut all = self.in_ram.iter().filter(|t| t.hash.is_some());
        all.next().filter(|_| all.next().is_none())
    }

    /// The name of the rows `part` of every matrix of weight `w`, which layer `il` reads alone.
    pub fn part_name(&self, il: usize, w: usize, part: &Range<usize>) -> String {
        let named = self.fused.part_names.get(&(w, part.start, part.end));
        (named.cloned())
            .unwrap_or_else(|| format!("blk.{il}.w{w}.{}-{}.weight", part.start, part.end))
    }

    /// The name of `n` for the parts of layer `il`. Numbers of the form's own are there once for
    /// every layer that reads them: with a layer split those are on different GPUs, and no GPU
    /// reads another one's memory. A weight has one place ([`Self::starts_alone`]).
    pub fn name_in(&self, n: Num, il: usize) -> String {
        match n {
            _ if self.fused.names.contains_key(&n) => self.name(n),
            Num::Weight(_) => self.name(n),
            Num::Fold(i) => format!("blk.{il}.made{i}.weight"),
            Num::Table(i) => format!("blk.{il}.table{i}.weight"),
        }
    }

    /// Every name `n` loads under.
    pub fn names(&self, n: Num) -> std::collections::BTreeSet<String> {
        let last = self.layers.len() - 1;
        (self.ops.iter().enumerate())
            .filter(|(_, o)| o.numbers().contains(&n))
            // Behind the head: with the last layer.
            .map(|(at, _)| self.name_in(n, self.layer_of(at).unwrap_or(last)))
            .collect()
    }

    /// The name of rotation frequencies `freq` in layer `il`.
    pub fn freq_name(&self, il: usize, freq: usize) -> String {
        format!("blk.{il}.turn{freq}.weight")
    }

    /// `(layer, frequencies)` of every rotation whose frequencies the form states.
    pub fn turns(&self) -> std::collections::BTreeSet<(usize, usize)> {
        (self.ops.iter().enumerate())
            .filter_map(|(i, o)| match *o {
                Op::Rotate {
                    freq: Turn::Known(freq),
                    ..
                } => Some((self.layer_of(i)?, freq)),
                _ => None,
            })
            .collect()
    }

    /// How `n` is read: as matrices or a table (then it loads in the files' own format), exchanged
    /// rows and columns first, or number by number. `None`: in more than one way.
    pub fn read_as(&self, n: Num) -> Option<ReadAs> {
        let mut all = (self.ops.iter().enumerate())
            .filter(|(_, o)| o.numbers().contains(&n))
            .map(|(_, o)| match o {
                Op::Linear { turned: true, .. } | Op::Experts { turned: true, .. } => {
                    ReadAs::Turned
                }
                Op::Fixed { .. }
                | Op::Rotate { .. }
                | Op::Attention(_)
                | Op::Blocks { .. }
                | Op::ShortConv { .. }
                | Op::Scan(_) => ReadAs::Numbers,
                Op::Listed { .. } => ReadAs::Places,
                _ => ReadAs::Matrix,
            });
        let first = all.next()?;
        all.all(|o| o == first).then_some(first)
    }

    /// The values made before part `at` and read at or after it; the tokens themselves are there
    /// for every layer.
    pub fn across(&self, at: usize) -> Vec<Val> {
        let mut live: Vec<Val> = (self.ops[at..].iter())
            .flat_map(Op::reads)
            .filter(|&v| v < at && self.ops[v] != Op::Tokens)
            .collect();
        live.sort_unstable();
        live.dedup();
        live
    }

    /// The one value layer `il` hands on, to the next layer or the output head; `None` if there
    /// are several.
    pub fn leaves(&self, il: usize) -> Option<Val> {
        let known = self.known.leaves.get(il).copied();
        known.unwrap_or_else(|| self.find_leaves(il))
    }

    fn find_leaves(&self, il: usize) -> Option<Val> {
        match self.across(self.layers[il].end)[..] {
            [v] => Some(v),
            _ => None,
        }
    }

    /// Numbers per token between the layers.
    pub fn wide(&self) -> usize {
        self.size[self.embed] * self.streams
    }

    /// Whether layer `il` can start on another device than the one before it: one value as wide as
    /// the embedding, or as all of its [`Self::streams`], comes in, and no layer from there on
    /// reads what one before `il` made or keeps, a weight one before `il` reads, or looks up
    /// tokens.
    pub fn starts_alone(&self, il: usize) -> bool {
        let known = self.known.alone.get(il).copied();
        known.unwrap_or_else(|| self.find_alone(il))
    }

    fn find_alone(&self, il: usize) -> bool {
        if il == 0 {
            return true;
        }
        let from = self.layers[il].start;
        let weights = |ops: &[Op]| -> Vec<Num> {
            let all = ops.iter().flat_map(Op::numbers);
            all.filter(|n| matches!(n, Num::Weight(_))).collect()
        };
        // An output matrix that is the token table has a copy where the last layer is.
        let before = weights(&self.ops[..from]);
        let shared = weights(&self.ops[from..self.head]);
        !shared.iter().any(|n| before.contains(n))
            && matches!(self.across(from)[..], [v] if self.size[v] == self.wide())
            && !(self.ops[from..].iter()).any(|o| {
                matches!(o, Op::Embed { .. } | Op::Listed { .. } | Op::Hash(_))
                    || o.reads().iter().any(|&v| self.ops[v] == Op::Tokens)
            })
            && (il..self.layers.len()).all(|o| self.cache_of(o) >= il)
            && self.apart(il)
    }

    /// Whether every tensor a part reads lies on its side of a split before layer `il`: tensors
    /// go to the device of the layer their names say, and a GPU that reads another one's memory
    /// fails.
    pub(super) fn apart(&self, il: usize) -> bool {
        let last = self.layers.len() - 1;
        let home = |name: &str| -> usize {
            let layer = name.strip_prefix("blk.").and_then(|n| n.split('.').next());
            // What is no layer's goes with the output head.
            layer.and_then(|n| n.parse().ok()).unwrap_or(last)
        };
        self.ops.iter().enumerate().all(|(at, op)| {
            // Both ends have copies where they are read.
            if at == self.embed || at == self.head {
                return true;
            }
            let first = at < self.layers[0].start;
            let own = self.layer_of(at).unwrap_or(if first { 0 } else { last });
            let there = |name: String| (home(&name) >= il) == (own >= il);
            // Tables in host memory are read there.
            let in_ram = |n: &Num| self.in_ram.iter().any(|t| Num::Weight(t.w) == *n);
            let mut numbers = op.numbers().into_iter().filter(|n| !in_ram(n));
            numbers.all(|n| match n {
                Num::Weight(w) if self.fused.parts.contains_key(&w) => {
                    let mut rows = self.fused.parts[&w].iter();
                    rows.all(|r| there(self.part_name(own, w, r)))
                }
                n => there(self.name_in(n, own)),
            })
        })
    }
}

/// See [`Form::read_as`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadAs {
    Matrix,
    Turned,
    Numbers,
    /// Whole numbers, each a place in a row ([`Form::below`]).
    Places,
}
