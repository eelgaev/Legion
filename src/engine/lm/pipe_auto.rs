//! `--pipeline-auto` (#1467): the micro-chunk of a prompt read alone over several GPUs that hold
//! every routed expert, chosen from the prompt's length instead of `--pipeline-micro`.
//!
//! Every micro-chunk reads all the experts it routes to, whatever its size, so a stage's time for
//! `m` tokens is about `a + b * m`: `a` the weights' read, `b` a token's work. A prompt of `n`
//! tokens over `s` stages takes `n / m + s - 1` rounds of it (the pipeline fills and drains), and
//! `(n / m + s - 1) * (a + b * m)` is smallest at `m = sqrt(n * (a / b) / (s - 1))`. Micro-chunks
//! of 512 tokens (the default) also keep a 10-of-512 MoE on the expert kernel made for decode
//! ([`crate::model::nvfp4_mm::MV_MAX_N`]).
//!
//! Only prompts alone: with others decoding, a step holds up their next tokens, and those steps
//! keep their sizes. Not over an expert cache: there a micro-chunk waits for the experts it misses,
//! and bigger ones were slower for short prompts (#1368).

/// Tokens a step takes at most where a request that arrives can end it between two micro-chunks
/// ([`crate::model::core::Executor::set_prompt_stop`]).
pub(crate) const STEP: usize = 32768;

/// Tokens a step takes at most where nothing can end it: a request that arrives waits for all of
/// it. Every further fill and drain costs: two such steps read a 32K prompt ~10% slower than one
/// of [`STEP`] (calculated from the times below).
pub(crate) const STEP_WHOLE: usize = 16384;

/// The largest micro-chunk.
pub(crate) const MAX: usize = 4096;

/// The smallest: the default's.
const MIN: usize = super::PREFILL_CHUNK;

/// `a / b`: the tokens whose own work takes a stage as long as reading its experts once. From
/// Qwen3.8-Flash-Next NVFP4 on two L40S, prompts of 7,886 and 31,825 tokens in micro-chunks of
/// 2048 and 4096: 49 ms a micro-chunk and 0.083 ms a token fit the four times within 4%.
const READ_TOKENS: usize = 590;

/// Memory a GPU keeps free beside the prompt graphs' buffers when [`cap`] picks the largest
/// micro-chunk: the decode and verify steps' buffers come later.
const MARGIN: usize = 1 << 30;

/// The tokens a prompt with `left` tokens to go takes in its next step: the fewest steps of at
/// most [`STEP`] (`stops`: a request can end it early) or [`STEP_WHOLE`], of equal size.
pub(crate) fn step(left: usize, stops: bool) -> usize {
    let most = if stops { STEP } else { STEP_WHOLE };
    super::even::even_take(left, most, crate::model::core::KV_BLOCK).min(left)
}

/// The micro-chunk for a step of `tokens` prompt tokens over `stages` stages, at most `cap`: the
/// length's best size, then equal parts of the step (whole KV blocks), as a short last one reads
/// about as many experts as a full one.
pub(crate) fn micro(tokens: usize, stages: usize, cap: usize) -> usize {
    let cap = cap.max(MIN);
    if stages < 2 {
        return cap;
    }
    let best = ((tokens * READ_TOKENS / (stages - 1)) as f64).sqrt() as usize;
    let best = best.clamp(MIN, cap);
    let parts = tokens.div_ceil(best).max(1);
    tokens
        .div_ceil(parts)
        .next_multiple_of(crate::model::core::KV_BLOCK)
        .clamp(MIN, cap)
}

/// Whether `graphs` prompt graphs' buffers of `bytes` each (per stage) fit in the stages' `free`
/// memory, with [`MARGIN`] left.
pub(crate) fn fits(bytes: &[usize], free: &[usize], graphs: usize) -> bool {
    bytes.len() == free.len()
        && (bytes.iter().zip(free))
            .all(|(&b, &f)| b.saturating_mul(graphs).saturating_add(MARGIN) <= f)
}

/// The largest micro-chunk up to [`MAX`] whose `graphs` kept graphs fit in the free memory of
/// every stage ([`fits`]), halving down to the default's size, and its bytes a stage:
/// `measure(tokens)` gives each stage's compute buffer, `free` each stage's free bytes. `None` when
/// only the default's size fits (or nothing could be measured).
pub(crate) fn cap(
    free: &[usize],
    graphs: usize,
    mut measure: impl FnMut(usize) -> Option<Vec<usize>>,
) -> Option<(usize, Vec<usize>)> {
    let mut tokens = MAX;
    while tokens > MIN {
        let bytes = measure(tokens)?;
        if fits(&bytes, free, graphs) {
            return Some((tokens, bytes));
        }
        tokens /= 2;
    }
    None
}

#[cfg(test)]
mod tests;
