//! `--warmup-prompt` (#760): one synthetic prompt run before the server takes requests. A step
//! larger than any before it grows its buffers, each allocated anew at its full size: the
//! step's compute buffer (each kept prompt-step graph has its own; a new shape takes over the
//! oldest one's), ggml-cuda's pool and, under `--tp-rank`, the pinned exchange buffers, which
//! are registered with the NIC again. On two DGX Sparks (Qwen3.8-Flash-Next, steps of up to
//! 4,608 tokens) the first 8K prompt took 4.1 s and the next one 3.3 s, its first step ~0.6 s
//! slower; a later 9K prompt (steps of 4,544) paid it again. A warmup of three full steps
//! (3 x `--max-batch-tokens`) grows them all once; #758's warmup of 8,192 tokens (two steps of
//! 4,096) left the next 8K prompt's 4,160-token step to grow them again.
//!
//! `--warmup-shapes` (#836, on by default for the model engine): short prompts of a few sizes
//! first. On one DGX Spark the first prompt of a new short size paid a one-time ~130 ms burst
//! (lazy CUDA module loads of the kernels only small steps use, ggml-cuda pool growth).

use std::time::Instant;

use anyhow::Context as _;
use futures::StreamExt as _;
use legion::engine::{Engine, GenerateRequest, Prompt, SamplingParams, TokenEvent, VerifyWarmup};

/// A request for a prompt of `words` repeated words, greedy, `max_tokens` output tokens.
fn request_for(model: &str, words: usize, max_tokens: u32) -> GenerateRequest {
    GenerateRequest {
        model: model.to_string(),
        prompt: Prompt::Text("the ".repeat(words)),
        sampling: SamplingParams {
            temperature: 0.0,
            ..Default::default()
        },
        max_tokens,
        stop: Vec::new(),
        ignore_eos: true,
        min_tokens: 0,
        thinking: None,
        response_format: None,
        template_kwargs: Default::default(),
        cancel: Default::default(),
        scheduling: Default::default(),
    }
}

/// Runs a prompt of about `tokens` tokens through `engine` and waits for it to finish. Returns
/// the prompt's token count.
pub(super) async fn run(engine: &dyn Engine, tokens: usize) -> anyhow::Result<u32> {
    run_for(engine, tokens, 1).await
}

/// [`run`], generating `max_tokens` greedy tokens after the prompt.
async fn run_for(engine: &dyn Engine, tokens: usize, max_tokens: u32) -> anyhow::Result<u32> {
    let model = engine
        .models()
        .first()
        .map(|m| m.id.clone())
        .context("the engine serves no model")?;
    // Most tokenizers make one token of each repeated word; scale once if not.
    let mut req = request_for(&model, tokens, max_tokens);
    if let Ok(n) = engine.count_tokens(&req)
        && n > 0
        && n as usize != tokens
    {
        req = request_for(&model, (tokens * tokens / n as usize).max(1), max_tokens);
    }
    let started = Instant::now();
    let mut stream = engine.generate(req)?;
    let mut prompt_tokens = 0;
    while let Some(event) = stream.next().await {
        match event {
            TokenEvent::Started { prompt_tokens: n } => prompt_tokens = n,
            TokenEvent::Error(e) => anyhow::bail!("warmup prompt failed: {e}"),
            TokenEvent::Finished { .. } => break,
            _ => {}
        }
    }
    tracing::info!(
        prompt_tokens,
        seconds = started.elapsed().as_secs_f64(),
        "warmup prompt done"
    );
    Ok(prompt_tokens)
}

/// The `--warmup-shapes` sizes when none are given: 1024, 256 and 128 tokens, then with W4A4
/// prompt kernels (`--nvfp4-a4`, `a4`) one full 4,096-token step at depth 0 (#1375). On one
/// DGX Spark (Qwen4-35B-A3B NVFP4 with the docs' prefill flags) the first 4,096-token step
/// after start took ~50-60 ms longer than later ones beyond its n-gram read wait (kernels only
/// steps that size load, pool growth); without those flags it did not.
pub(super) fn default_shapes(a4: bool) -> Vec<usize> {
    let mut sizes = vec![1024, 256, 128];
    if a4 {
        sizes.push(4096);
    }
    sizes
}

/// The `--warmup-shapes` sizes to run for a context of `context` tokens: in the given order,
/// without zeros, repeats and sizes above half the context (a warmup must never fail for lack
/// of room).
pub(super) fn shape_plan(sizes: &[usize], context: Option<u32>) -> Vec<usize> {
    let cap = context.map_or(usize::MAX, |c| c as usize / 2);
    let mut out: Vec<usize> = Vec::new();
    for &n in sizes {
        if n > 0 && n <= cap && !out.contains(&n) {
            out.push(n);
        }
    }
    out
}

/// `--warmup-shapes` (#836): one short prompt per size, so the first request of each size does
/// not pay the one-time kernel loads and buffer growth of its first prompt step. A failure only
/// logs a warning: the server starts either way.
pub(super) async fn shapes(engine: &dyn Engine, sizes: &[usize]) {
    let context = engine.models().first().and_then(|m| m.context_length);
    let plan = shape_plan(sizes, context);
    if plan.is_empty() {
        return;
    }
    let started = Instant::now();
    for n in plan.iter().copied() {
        if let Err(e) = run(engine, n).await {
            tracing::warn!(tokens = n, "warmup shape skipped: {e:#}");
        }
    }
    tracing::info!(
        sizes = ?plan,
        seconds = started.elapsed().as_secs_f64(),
        "warmup shapes done"
    );
}

/// An engine's startup warmup: [`shapes`] of `sizes`, [`verify`] and `--warmup-prompt`'s
/// `prompt` tokens (0: none), the only part whose failure is the caller's. The engine is left
/// warming ([`Engine::set_warming`]): the caller ends it.
pub(super) async fn startup(
    engine: &dyn Engine,
    sizes: &[usize],
    prompt: usize,
) -> anyhow::Result<()> {
    engine.set_warming(true);
    shapes(engine, sizes).await;
    if let Some(w) = engine.verify_warmup() {
        verify(engine, &w).await;
    }
    if prompt > 0 {
        run(engine, prompt).await?;
    }
    Ok(())
}

/// `--verify-warmup` (#1467): the requests that build one sequence's verify graphs, one after the
/// other. A failure only logs a warning.
pub(super) async fn verify(engine: &dyn Engine, w: &VerifyWarmup) {
    let started = Instant::now();
    engine.set_verify_warmup(true);
    for &n in &w.prompts {
        if let Err(e) = run_for(engine, n, w.tokens).await {
            tracing::warn!(tokens = n, "verify warmup skipped: {e:#}");
        }
    }
    engine.set_verify_warmup(false);
    tracing::info!(
        prompts = ?w.prompts,
        output_tokens = w.tokens,
        seconds = started.elapsed().as_secs_f64(),
        "verify graphs warmed up (--verify-warmup off: not)"
    );
}

/// Tokens each [`users`] request generates: enough for its decode steps to run as one batch of
/// every user, and with speculation for their verify steps too.
pub(super) const USER_TOKENS: u32 = 16;

/// The prompt of [`users`]' request `i`, in words: short, and each a different length.
pub(super) fn user_words(i: usize) -> usize {
    32 + 8 * i
}

/// [`long`]'s prompt for long prompts of `min_tokens` and more (0: none lend the cache) and a
/// context of `context` tokens: twice the threshold, so its last steps lend the cache too, at
/// most half the context; 0 when that is not a long prompt.
pub(super) fn long_tokens(min_tokens: usize, context: Option<u32>) -> usize {
    let cap = context.map_or(usize::MAX, |c| c as usize / 2);
    let n = min_tokens.saturating_mul(2).min(cap);
    if min_tokens == 0 || n < min_tokens {
        0
    } else {
        n
    }
}

/// The expert cache's refit (#1194): one long prompt ([`long_tokens`]), which lends the expert
/// cache and takes it back, as the first long prompt after start would. A failure only logs a
/// warning.
pub(super) async fn long(engine: &dyn Engine, min_tokens: usize) {
    let context = engine.models().first().and_then(|m| m.context_length);
    let n = long_tokens(min_tokens, context);
    if n == 0 {
        return;
    }
    // A few decode (and MTP) steps at that depth too: their buffers grow with the context.
    if let Err(e) = run_for(engine, n, USER_TOKENS).await {
        tracing::warn!(tokens = n, "warmup long prompt skipped: {e:#}");
    }
}

/// The expert cache's refit (#1194): `n` users at once, each a short prompt and [`USER_TOKENS`]
/// greedy tokens, so the full batch's decode (and verify) steps run before the server takes
/// requests. A failure only logs a warning. Returns how many finished.
pub(super) async fn users(engine: &dyn Engine, n: usize) -> usize {
    let Some(model) = engine.models().first().map(|m| m.id.clone()) else {
        return 0;
    };
    if n == 0 {
        return 0;
    }
    let started = Instant::now();
    let one = |i: usize| {
        let req = request_for(&model, user_words(i), USER_TOKENS);
        async move {
            let mut stream = engine.generate(req)?;
            while let Some(event) = stream.next().await {
                match event {
                    TokenEvent::Error(e) => anyhow::bail!("warmup user failed: {e}"),
                    TokenEvent::Finished { .. } => break,
                    _ => {}
                }
            }
            anyhow::Ok(())
        }
    };
    let results = futures::future::join_all((0..n).map(one)).await;
    let done = results.iter().filter(|r| r.is_ok()).count();
    if let Some(Err(e)) = results.iter().find(|r| r.is_err()) {
        tracing::warn!(users = n, done, "warmup users: {e:#}");
    }
    tracing::info!(
        users = n,
        done,
        seconds = started.elapsed().as_secs_f64(),
        "warmup users done"
    );
    done
}

/// [`staggered`]'s output tokens for user `i` of `n`: the earlier ones keep decoding while the
/// later ones arrive (about one step each, up to 3 tokens a step with speculation).
pub(super) fn staggered_tokens(i: usize, n: usize) -> u32 {
    USER_TOKENS + 3 * n.saturating_sub(i) as u32
}

/// The expert cache's refit (#1194): `n` users arriving one by one, each once the one before it
/// has its first output, so the decode (and verify) steps of every batch size from 1 to `n`
/// run, beside the prompt step of the user arriving, before the server takes requests (a
/// burst of [`users`] runs only the full batch). A failure only logs a warning. Returns how
/// many finished.
pub(super) async fn staggered(engine: &dyn Engine, n: usize) -> usize {
    let Some(model) = engine.models().first().map(|m| m.id.clone()) else {
        return 0;
    };
    if n == 0 {
        return 0;
    }
    let started = Instant::now();
    let (mut senders, mut receivers) = (Vec::new(), Vec::new());
    for _ in 0..n {
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        senders.push(Some(tx));
        receivers.push(Some(rx));
    }
    let one = |i: usize, after: Option<tokio::sync::oneshot::Receiver<()>>, out| {
        let req = request_for(&model, user_words(n + i), staggered_tokens(i, n));
        async move {
            let mut out: Option<tokio::sync::oneshot::Sender<()>> = out;
            if let Some(rx) = after {
                // The one before failed early: go on.
                let _ = rx.await;
            }
            let mut stream = engine.generate(req)?;
            while let Some(event) = stream.next().await {
                match event {
                    TokenEvent::Error(e) => anyhow::bail!("warmup user failed: {e}"),
                    TokenEvent::Finished { .. } => break,
                    TokenEvent::Started { .. } => {}
                    _ => {
                        if let Some(tx) = out.take() {
                            let _ = tx.send(());
                        }
                    }
                }
            }
            anyhow::Ok(())
        }
    };
    let users = (0..n).map(|i| {
        let after = if i == 0 {
            None
        } else {
            receivers[i - 1].take()
        };
        one(i, after, senders[i].take())
    });
    let results = futures::future::join_all(users.collect::<Vec<_>>()).await;
    let done = results.iter().filter(|r| r.is_ok()).count();
    if let Some(Err(e)) = results.iter().find(|r| r.is_err()) {
        tracing::warn!(users = n, done, "warmup staggered users: {e:#}");
    }
    tracing::info!(
        users = n,
        done,
        seconds = started.elapsed().as_secs_f64(),
        "warmup staggered users done"
    );
    done
}

#[cfg(test)]
mod tests;
