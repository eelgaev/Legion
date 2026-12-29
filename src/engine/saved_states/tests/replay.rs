//! Chat mixes played through both drop rules on the CPU (#1515), with the engine's save points
//! and a radix tree over a bounded pool, counting the prompt tokens read. No model runs.

use super::*;
use crate::kv::radix::RadixCache;
use crate::kv::{BlockPool, BlockTable};

const BLOCK: usize = 64;
/// Tokens a prompt step takes.
const STEP: usize = 4096;

struct Replay {
    saved: SavedStates,
    radix: RadixCache,
    pool: BlockPool,
    texts: u32,
    /// Prompt tokens read, by request.
    read: Vec<usize>,
}

impl Replay {
    fn new(rule: DropRule, kv_tokens: usize) -> Self {
        Self {
            saved: SavedStates::with_steps(8, STEP_SLOTS, 0).dropping(rule),
            radix: RadixCache::new(BLOCK as u32),
            pool: BlockPool::new((kv_tokens / BLOCK) as u32, BLOCK as u32),
            texts: 0,
            read: Vec::new(),
        }
    }

    /// `n` tokens nobody has sent before.
    fn text(&mut self, n: usize) -> Vec<u32> {
        self.texts += 1;
        let from = self.texts * 1_000_000;
        (from..from + n as u32).collect()
    }

    fn save(&mut self, prefix: &[u32], kind: Kind) {
        if self.saved.weighs() {
            let radix = &self.radix;
            (self.saved).look(|p| radix.cached_len(p) == p.len() / BLOCK * BLOCK);
        }
        self.saved.store(prefix, kind, None);
    }

    /// One request, alone: returns its reply's tokens after its prompt.
    fn ask(&mut self, prompt: &[u32], reply: usize) -> Vec<u32> {
        let len = prompt.len();
        let m = self.radix.match_prefix(prompt);
        let matched = m.num_tokens as usize;
        let found = self.saved.find(prompt, matched, BLOCK);
        let resumed = found.as_ref().map_or(0, |f| f.len);
        if let Some(f) = found.filter(|f| !f.len.is_multiple_of(BLOCK)) {
            self.saved.spend(f.slot);
        }
        self.read.push(len - resumed);
        let full = [prompt, &self.text(reply)[..]].concat();
        // Its own copy of every block, those it shares too: a little less room than in the engine.
        let need = full.len().div_ceil(BLOCK) as u32;
        let short = need.saturating_sub(self.pool.free_blocks());
        self.radix.evict(&mut self.pool, short);
        self.radix.unlock(&m);
        let mut table = BlockTable::new();
        table.append(&mut self.pool, full.len() as u32).unwrap();
        let mut saves = save_points(len, matched, resumed, BLOCK, 0);
        let mut at = resumed;
        while at < len {
            let mut end = (at + STEP).min(len);
            if let Some(&(p, _)) = saves.first() {
                end = end.min(p);
            }
            let ran = end - at;
            at = end;
            if saves.first().is_some_and(|&(p, _)| p == at) {
                let (_, kind) = saves.remove(0);
                self.save(&prompt[..at], kind);
            }
            if step_save_due(at, len, resumed, ran, BLOCK) {
                self.saved.store(&prompt[..at], Kind::Step, None);
            }
            if at == len {
                self.radix.insert(&mut self.pool, prompt, table.blocks());
                self.saved.read(prompt);
            }
            self.saved.settle();
        }
        self.radix.insert(&mut self.pool, &full, table.blocks());
        let prompt_end = len / BLOCK * BLOCK;
        self.save(&full, Kind::Reply { prompt_end });
        self.saved.settle();
        table.release(&mut self.pool);
        full
    }

    /// The chat `past` goes on with `n` more tokens.
    fn turn(&mut self, past: &[u32], n: usize, reply: usize) -> Vec<u32> {
        let next = [past, &self.text(n)[..]].concat();
        self.ask(&next, reply)
    }

    fn new_chat(&mut self, n: usize) -> Vec<u32> {
        self.turn(&[], n, 200)
    }
}

/// A 100K chat that comes back three times, each after `gap` chats of `len` tokens.
fn long_among(r: &mut Replay, gap: usize, len: usize) {
    let mut long = r.new_chat(100_000);
    for _ in 0..3 {
        for _ in 0..gap {
            r.new_chat(len);
        }
        long = r.turn(&long, 500, 300);
    }
}

/// `n` agents in turns from 6K tokens to about 30K; `strip`: a turn leaves the last reply out,
/// as chat templates do with reasoning.
fn agents(r: &mut Replay, n: usize, strip: bool) {
    let mut chats: Vec<_> = (0..n).map(|_| r.new_chat(6000)).collect();
    for _ in 0..10 {
        for c in &mut chats {
            let next = r.turn(c, 2000, 300);
            c.clear();
            c.extend_from_slice(&next[..next.len() - if strip { 300 } else { 0 }]);
        }
    }
}

/// `n` chats sharing a 3,000-token system prompt.
fn shared_start(r: &mut Replay, n: usize) {
    let system = r.text(3000);
    for _ in 0..n {
        r.turn(&system, 500, 150);
    }
}

type Mix = (&'static str, usize, fn(&mut Replay));

const MIXES: &[Mix] = &[
    ("100K after 5 of 2K", 1 << 20, |r| long_among(r, 5, 2000)),
    ("100K after 10 of 2K", 1 << 20, |r| long_among(r, 10, 2000)),
    ("100K after 20 of 2K", 1 << 20, |r| long_among(r, 20, 2000)),
    ("100K after 40 of 2K", 1 << 20, |r| long_among(r, 40, 2000)),
    ("100K after 5 of 5K", 1 << 20, |r| long_among(r, 5, 5000)),
    ("100K after 10 of 5K", 1 << 20, |r| long_among(r, 10, 5000)),
    ("100K after 20 of 5K", 1 << 20, |r| long_among(r, 20, 5000)),
    ("2 agents", 1 << 20, |r| agents(r, 2, false)),
    ("3 agents", 1 << 20, |r| agents(r, 3, false)),
    ("4 agents", 1 << 20, |r| agents(r, 4, false)),
    ("6 agents", 1 << 20, |r| agents(r, 6, false)),
    ("3 agents, no reasoning", 1 << 20, |r| agents(r, 3, true)),
    ("4 agents, no reasoning", 1 << 20, |r| agents(r, 4, true)),
    ("4 agents, 131K of KV", 1 << 17, |r| agents(r, 4, false)),
    ("shared system prompt", 1 << 20, |r| shared_start(r, 60)),
    ("abandoned 100K, 3 agents", 1 << 20, |r| {
        r.new_chat(100_000);
        agents(r, 3, false);
    }),
    ("abandoned 100K, 4 agents", 1 << 20, |r| {
        r.new_chat(100_000);
        agents(r, 4, true);
    }),
    ("abandoned 100K, 8K chats", 1 << 18, |r| {
        r.new_chat(100_000);
        for _ in 0..40 {
            r.new_chat(8000);
        }
    }),
];

/// `cargo test replay -- --nocapture` prints the table.
#[test]
fn no_mix_reads_more_under_the_cost_rule() {
    println!(
        "{:<26} {:>9} {:>9}  most by one, after the first",
        "", "age", "cost"
    );
    for &(name, kv, mix) in MIXES {
        let [age, cost] = [DropRule::Age, DropRule::Cost].map(|rule| {
            let mut r = Replay::new(rule, kv);
            mix(&mut r);
            let most = r.read[1..].iter().copied().max().unwrap();
            (r.read.iter().sum::<usize>(), most)
        });
        println!(
            "{name:<26} {:>9} {:>9}  {:>7} {:>7}",
            age.0, cost.0, age.1, cost.1
        );
        // 1%: a few hundred tokens either way where both keep what matters.
        assert!(cost.0 <= age.0 + age.0 / 100, "{name}: {cost:?}, {age:?}");
    }
}
