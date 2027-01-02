//! Where an automatic KV cache lives (#1528): a full-length context for every sequence, part in
//! VRAM and the rest in pinned system memory ([`super::host_tier`]).
//!
//! Without an expert cache VRAM takes all it holds. With one, a GiB of VRAM either keeps experts
//! or KV off the link, and the model says which saves more a token ([`Reads::experts_first`]):
//! with sparse attention a token reads its `top` picks of a chat, so a long chat's KV is read as
//! rarely as a cold expert; with dense attention it reads the whole chat. A prompt step reads its
//! picks for every one of its tokens: experts go first only where such a step copies the chat's
//! blocks to VRAM once (`qsa_attn::host_copy`), not where it reads them in place.
//!
//! Qwen4-35B-A3B (23.7 KB a token, 1.9 MB an expert, 20.5 GiB of VRAM): 24K more tokens in VRAM
//! cost 277 of 6,906 slots and 2.5 points of hit rate; a 112K chat wrote as fast from either.
//! On two V100s, which have no such copy, a 104K prompt took 43 s with 8K tokens in VRAM and 16 s
//! with 437K.

use super::vram;
use crate::model::core::KV_BLOCK;

#[cfg(test)]
mod tests;

/// Tokens per sequence that stay in VRAM beside the expert cache however little the KV there
/// saves: what short chats fill, so they write from VRAM alone (the cached ones move to system
/// memory, `Worker::kv_to_host`).
pub(crate) const RUNNING_TOKENS: usize = 2048;

/// What a decoded token reads of a model's chats and experts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Reads {
    /// The positions a token attends to at most; 0: all of them.
    pub top: usize,
    pub ctx: usize,
    pub experts_used: usize,
    pub experts: usize,
    /// Prompt steps copy the blocks they read from system memory to VRAM first, on every GPU.
    pub copied: bool,
}

impl Reads {
    /// Whether a byte of VRAM saves more over the link with an expert in it than with KV of a
    /// full-length chat: the share of the experts a token uses against that of the chat. Never
    /// where prompts would read the chat in place.
    pub fn experts_first(&self) -> bool {
        self.copied
            && self.top > 0
            && self.top as u128 * self.experts as u128
                <= self.ctx as u128 * self.experts_used as u128
    }
}

/// The blocks a load has room for, over its stages the least.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Room {
    /// Beside the expert cache's half, or all of the room without a cache.
    pub fit: usize,
    /// In what every expert in VRAM leaves; 0 where they do not fit.
    pub beside_experts: usize,
}

impl Room {
    /// The blocks that cost no expert its VRAM: half of what every expert leaves (the rest is the
    /// long prompts' step buffers'), or where the cache fitted there as it was (`before`), that
    /// and half of the rest.
    fn free_of_experts(&self, before: usize) -> usize {
        match self.beside_experts.checked_sub(before) {
            Some(rest) => before + rest / 2,
            None => self.beside_experts / 2,
        }
    }

    /// Where the cache fitted beside every expert (`before`): the most that it and the keys of
    /// system memory take there for a lone chat's sake. The long prompts' step buffers keep a
    /// fifth of what the experts leave (3 GiB on an L40S), or half of the rest where that is less.
    fn for_a_chat(&self, before: usize) -> usize {
        let rest = self.beside_experts.saturating_sub(before);
        self.beside_experts - (self.beside_experts / 5).min(rest.div_ceil(2))
    }
}

/// What a block in system memory leaves in VRAM (`host`, `KvPool::host_block_vram`), of the bytes a
/// block in VRAM takes there: sparse attention's index keys. Qwen4-35B-A3B's are 0.6 KB of 23.7 a
/// token, NemoChonk's 2 of 11 (every position's key): 2 GiB a card for four chats of 262,144
/// tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Keys {
    pub host: usize,
    pub block: usize,
}

impl Keys {
    /// The blocks of VRAM that `host` blocks' keys take.
    pub fn cost(&self, host: usize) -> usize {
        (host as u128 * self.host as u128).div_ceil(self.block.max(1) as u128) as usize
    }

    /// The blocks in system memory whose keys fill `vram` blocks.
    fn filling(&self, vram: usize) -> usize {
        let most = (vram as u128 * self.block as u128)
            .checked_div(self.host as u128)
            .unwrap_or(u128::MAX);
        usize::try_from(most).unwrap_or(usize::MAX)
    }

    /// The blocks in system memory that cost no speed: one context (`ctx`) always, more while their keys take no
    /// more VRAM than the cache had without system memory (`before`), or half of what it may
    /// have at most (`room.fit`; with an expert cache that is a quarter of what both share).
    /// Where the cache fitted beside every expert, their keys take neither's VRAM: NemoChonk on
    /// two L40S, a context of 1M tokens, wrote 103 tok/s in a long chat instead of 135 when 2M
    /// tokens' keys had pushed the KV out.
    fn cheap_host(&self, before: usize, room: Room, ctx: usize) -> usize {
        let before = before.min(room.fit);
        if before >= ctx && before <= room.beside_experts {
            return self.filling(room.free_of_experts(before) - before);
        }
        self.filling(before.max(room.fit / 2)).max(ctx)
    }

    /// The most of `want` blocks that `vram` blocks hold with the keys of the others, of which
    /// system memory takes `host` at most.
    fn beside_keys(&self, vram: usize, want: usize, host: usize) -> usize {
        let all_others = (vram as u128 * self.block as u128)
            .saturating_sub(want as u128 * self.host as u128)
            .checked_div(self.block.saturating_sub(self.host) as u128)
            .unwrap_or(0) as usize;
        vram.saturating_sub(self.cost(host.min(want)))
            .max(all_others)
            .min(want)
    }
}

/// The bytes of [`Room::beside_experts`] in a stage's `room`, with `experts` bytes of routed
/// experts (0: not known, so none).
pub(crate) fn beside_experts(room: usize, experts: u64) -> usize {
    match experts {
        0 => 0,
        e => vram::kv_fit(room, 1, vram::CacheShare::Bytes(e)).0,
    }
}

/// The blocks of running chats in VRAM ([`RUNNING_TOKENS`]).
fn running(seqs: usize) -> usize {
    seqs * RUNNING_TOKENS.div_ceil(KV_BLOCK)
}

/// The most blocks that go to system memory of the `budget` it has, and the blocks the cache can
/// hold in all at most: what costs no speed ([`Keys::cheap_host`]), or more where that makes
/// room for more full-length chats, every one if it can be (#1528). Their index keys then take
/// VRAM from the experts, or the KV there. The rest as [`device_blocks`].
pub(crate) fn host_blocks(
    chats: (usize, usize),
    before: usize,
    room: Room,
    reads: Option<Reads>,
    budget: usize,
    keys: Keys,
) -> (usize, usize) {
    let (seqs, ctx) = chats;
    let want = seqs.saturating_mul(ctx);
    let total = |host: usize| {
        let device = device_blocks(chats, before, room, reads, host, keys);
        device.saturating_add(host).min(want)
    };
    // Beside the keys a block of the cache has room in VRAM.
    let budget = budget.min(keys.filling(room.fit.saturating_sub(1)));
    let cheap = budget.min(keys.cheap_host(before, room, ctx));
    let vram = room.fit.saturating_sub(running(seqs));
    let most = budget.min(keys.filling(vram).max(ctx));
    let (few, all) = (total(cheap), total(most));
    let full = all / ctx.max(1);
    let host = if full > few / ctx.max(1) {
        (full * ctx).min(most)
    } else {
        cheap
    };
    (host, all.max(few))
}

/// The blocks an automatic cache of `seqs` contexts of `ctx` blocks keeps in VRAM, `host` blocks
/// at most in system memory, whose keys take VRAM too (`keys`). `before`: what it would be without
/// system memory ([`super::auto_kv_want`]). `reads`: with an expert cache sized after it.
pub(crate) fn device_blocks(
    (seqs, ctx): (usize, usize),
    before: usize,
    room: Room,
    reads: Option<Reads>,
    host: usize,
    keys: Keys,
) -> usize {
    let want = seqs.saturating_mul(ctx);
    // What does not fit in VRAM anyway: all that comes to system memory has its keys here.
    let all_fit = reads.is_none() && before.min(want) <= room.fit;
    let kept = if all_fit {
        0
    } else {
        keys.cost(host.min(want))
    };
    let had = before.min(room.fit);
    let before = before.min(room.fit.saturating_sub(kept).max(1));
    let Some(reads) = reads else {
        return before;
    };
    // Where the cache fitted beside every expert, no expert gains by a smaller one.
    let free = keys.beside_keys(room.free_of_experts(had), want, host);
    let least = if had <= room.beside_experts {
        // Nor does a lone chat write from system memory while there is room: the keys of every
        // chat's full length had pushed it out (NemoChonk on two L40S, 16 chats of 262,144
        // tokens: 50K tokens in VRAM, 86 tok/s at 93K instead of 108).
        let chat = keys.beside_keys(room.for_a_chat(had), want, host).min(had);
        chat.max(running(seqs).min(before))
    } else if reads.experts_first() {
        running(seqs).min(before)
    } else {
        before
    };
    // System memory that holds less than the rest of one context: VRAM has it, as before.
    let floor = before.min(ctx.saturating_sub(host));
    least.max(free).max(floor).min(want)
}

/// Whether a chat that needs `want` more blocks of VRAM goes on now, and how many of the `far`
/// blocks it has in system memory come to VRAM first. `room`: the free blocks there and those of
/// chats that wait for their next turn, less what the prompts being read still take.
///
/// With dense attention a token reads the whole chat: Qwen3.5-9B wrote 6 to 10 tok/s with 112K
/// tokens in system memory and 36 from VRAM, where a copy takes 0.3 s. So all that fits comes
/// back, and where `others` run and the chat fits VRAM by itself (`fast` blocks beside what it has there), it waits for
/// them as it would without system memory (`None`). With sparse attention (`top` above 0) only a
/// whole chat comes: the few picks of a token cost little from either.
pub(crate) fn come_back(
    want: usize,
    far: usize,
    room: usize,
    fast: usize,
    others: bool,
    top: usize,
) -> Option<usize> {
    if want <= room {
        return Some(far);
    }
    if top > 0 {
        return Some(0);
    }
    if others && want <= fast {
        return None;
    }
    // What is new of the chat is written in VRAM as far as it has room beside them.
    Some(far.min(room.saturating_sub(want - far)))
}

/// Whether the load measures a long prompt's step, which sizes the slots that each layer of the
/// expert cache keeps while it is lent, and so the slots past them: over several `stages`, where
/// `one_gpu` asks for it, and where index keys are to take VRAM as chats come (`keys_grow`). Those
/// come out of the slots past the kept ones. Without any, one GPU gave all keys their VRAM at the
/// start: 8 GiB, a fifth of NemoChonk's slots.
pub(crate) fn sizes_long_step(stages: usize, one_gpu: bool, keys_grow: bool) -> bool {
    stages > 1 || one_gpu || keys_grow
}

/// Whether the index keys (`keys` bytes) of a GPU's chats in system memory, and the step buffers
/// (`steps`) that grow with them, can take their VRAM as the chats come: the expert cache `has` it
/// to give while the KV pools' lent `tail` is mapped too. Else a long chat on that tail keeps the
/// host tier from growing, and the others are read again with every turn. 0 for a tail mapped in
/// parts: it leaves them room (`Worker::kv_tail_cap`).
pub(crate) fn gives_keys(has: u64, keys: usize, steps: usize, tail: usize) -> bool {
    keys == 0 || has >= (keys + steps + tail) as u64
}

/// Whether one GPU lends the end of its KV pool to the experts, in bytes: their VRAM then holds
/// the index keys of the chats in system memory, that tail while a long chat is on it, and a long
/// prompt's step together. NemoChonk on one 16 GB V100 had no room for all three: the tail left a
/// step 67 MiB, and a 104K prompt took 574 s in steps of 512 tokens instead of 129 to 167 s.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TailFit {
    keys: u64,
    tail: u64,
    step: u64,
    room: u64,
}

impl TailFit {
    /// `fit`: the blocks that the KV may take, half of what it shares with the experts. `tail` and
    /// `host`: the blocks to lend and those in system memory. `step`: a long prompt's step buffers.
    pub fn new(fit: usize, keys: Keys, tail: usize, host: usize, step: usize) -> Self {
        let bytes = |blocks: usize, per: usize| blocks as u64 * per as u64;
        Self {
            keys: bytes(host, keys.host),
            tail: bytes(tail, keys.block),
            step: step as u64,
            room: 2 * bytes(fit, keys.block),
        }
    }

    pub fn lends(&self) -> bool {
        self.keys + self.tail + self.step <= self.room
    }

    /// The startup's line where it does not.
    pub fn note(&self) -> String {
        let mib = |b: u64| b >> 20;
        format!(
            "KV cache: its tail is not lent to the expert cache: {} MiB of index keys, {} MiB of \
             tail and {} MiB for a long prompt's step are more than the {} MiB of VRAM that KV and \
             experts share; a long chat's KV past the tokens in VRAM stays in system memory",
            mib(self.keys),
            mib(self.tail),
            mib(self.step),
            mib(self.room)
        )
    }
}

/// The blocks in VRAM and in system memory of one GPU without room to lend the KV pool's end
/// ([`TailFit`]): at most `host` there, while their index keys and the KV in VRAM take no more than
/// the `had` blocks the cache took without system memory, so that a long prompt's step keeps its
/// room. A step takes as long with 1,000 tokens as with 1,500 where every expert comes over the
/// link: with the keys of six chats of 262,144 tokens NemoChonk on a 16 GB V100 read a 104K prompt
/// in 140 s, not 117. What short chats fill stays in VRAM ([`RUNNING_TOKENS`]).
pub(crate) fn beside_steps(
    (seqs, ctx): (usize, usize),
    had: usize,
    host: usize,
    keys: Keys,
) -> (usize, usize) {
    let least = running(seqs).min(had);
    // One full-length chat always.
    let most = keys.filling(had - least).max(ctx.saturating_sub(least));
    let host = host.min(most);
    (had.saturating_sub(keys.cost(host)).max(least), host)
}

/// The startup's line where a given `--kv-cache-tokens` of `total` blocks beside an expert cache
/// holds less than a full-length context for each of `seqs` chats.
pub(crate) fn given_note(
    (seqs, ctx): (usize, usize),
    ctx_size: usize,
    total: usize,
) -> Option<String> {
    let want = seqs.saturating_mul(ctx);
    (total < want).then(|| {
        format!(
            "--kv-cache-tokens {} holds less than {seqs} chats of the full {ctx_size} tokens: \
             --kv-host-tokens {} adds the rest in system memory, or leave --kv-cache-tokens out \
             and both are sized for it",
            total * KV_BLOCK,
            (want - total) * KV_BLOCK,
        )
    })
}

/// The startup's line where fewer full-length chats than `seqs` fit in `total` blocks: how many
/// do, and the memory (`keys`: VRAM for the index keys is what is short, else system memory) or
/// `--ctx-size` that would make room, from the most blocks there can be (`reach`,
/// [`host_blocks`]). `small`: the blocks in system memory where [`beside_steps`] set them. `given`:
/// the tokens of `--kv-host-tokens`, then the limit is that flag. `None`: all fit.
pub(crate) fn short_note(
    (seqs, ctx): (usize, usize),
    ctx_size: usize,
    (total, reach): (usize, usize),
    block_bytes: u64,
    keys: Option<Keys>,
    small: Option<usize>,
    given: Option<usize>,
) -> Option<String> {
    let want = seqs.saturating_mul(ctx);
    if total >= want {
        return None;
    }
    if let Some(given) = given {
        return Some(format!(
            "{} of {seqs} chats fit at the full {ctx_size} tokens ({} tokens of KV cache in all) \
             with --kv-host-tokens {given}: about {} makes room for every one where system memory \
             has it, or leave it out for the automatic size. Shorter chats share the cache; past \
             it a running chat waits for room, and the least recently used ones are read again",
            total / ctx.max(1),
            total * KV_BLOCK,
            given + (want - total) * KV_BLOCK,
        ));
    }
    let gib = |block: f64| want.saturating_sub(reach) as f64 * block / (1u64 << 30) as f64;
    let more = match keys {
        Some(k) => format!(
            "{:.1} GiB more free VRAM a GPU (the index keys of every token stay there)",
            gib(k.host as f64)
        ),
        None => format!("{:.1} GiB more free system memory", gib(block_bytes as f64)),
    };
    if let Some(host) = small {
        return Some(format!(
            "{} of {seqs} chats fit at the full {ctx_size} tokens ({} tokens of KV cache in all): \
             the index keys of more would take the VRAM of a long prompt's steps, which would read \
             slower. --kv-host-tokens N sets the tokens in system memory instead ({} now). Shorter \
             chats share the cache; past it a running chat waits for room, and the least recently \
             used ones are read again",
            total / ctx.max(1),
            total * KV_BLOCK,
            host * KV_BLOCK,
        ));
    }
    // Rounded down to whole thousands, for a flag to type.
    let fits = (reach.max(total) / seqs.max(1) * KV_BLOCK) / 1024 * 1024;
    Some(format!(
        "{} of {seqs} chats fit at the full {ctx_size} tokens ({} tokens of KV cache in all): \
         {more}, or --ctx-size {fits}, or --max-seqs {} makes room \
         for every one. Shorter chats share it; past it the least recently used are read again",
        total / ctx.max(1),
        total * KV_BLOCK,
        (total / ctx.max(1)).max(1),
    ))
}
