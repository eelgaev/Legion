//! `--deterministic` admission (#836): requests are admitted in waves, in a fixed order.
//!
//! Requests decoded together share steps, and a step's size and rows move the sums (#49), so
//! concurrent output follows which step each request joined, i.e. arrival timing. Under
//! `--deterministic` the engine therefore starts a wave only when it is idle: it waits until
//! no request has arrived for the gather window, orders what it holds by content (prompt,
//! then limits and effective generation fields; arrival order among equal ones), and admits
//! those. Requests that arrive while a wave runs are held until the engine is idle again.
//! Repeatability requires the same wave membership and configuration.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{RecvTimeoutError, TryRecvError};
use std::time::{Duration, Instant};

use super::ReplyStart;
use super::arrivals::Take;
use crate::engine::queue::ShareKey;
use crate::engine::{GenerateRequest, Prompt, ResponseFormat, SamplingParams, ToolChoice};

/// The fields missing from the original prompt-and-limits key. Built only for deterministic
/// waves, after template rendering resolves the effective inputs. The prompt (with its
/// images' hashes) is [`WaveKey::prompt`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct RequestKey {
    sampling: SamplingKey,
    stop: Vec<String>,
    format: Option<(u8, Vec<u8>)>,
    reasoning: Option<bool>,
    trim_content: bool,
    budget: Option<u32>,
    tools: Vec<(String, Option<String>, Vec<u8>, bool)>,
    /// A [`ToolChoice`] that asks for a call, as JSON.
    tool_choice: Option<String>,
    priority: i32,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct SamplingKey {
    seed: Option<u64>,
    temperature: u32,
    top_p: u32,
    top_k: u32,
    min_p: u32,
    presence_penalty: u32,
    frequency_penalty: u32,
    repetition_penalty: u32,
    logprobs: Option<u32>,
    prompt_logprobs: Option<crate::engine::PromptLogprobs>,
}

/// Float bits in total order, including signed zeros and distinct NaN payloads.
fn float_key(value: f32) -> u32 {
    let bits = value.to_bits();
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

impl RequestKey {
    pub(super) fn new(req: &GenerateRequest, start: ReplyStart, budget: Option<u32>) -> Self {
        // Exhaustive: new request or sampling fields must be considered here too. The
        // template's effects are in the prompt (WaveKey's), start, budget and tool choice, the model is
        // fixed by this worker, and cancellation is external state. Limits precede this key in WaveKey; fair-share
        // membership is compared by order, without comparing randomized identity hashes.
        let GenerateRequest {
            model: _,
            prompt: input,
            sampling,
            max_tokens: _,
            stop,
            ignore_eos: _,
            min_tokens: _,
            thinking: _,
            response_format,
            template_kwargs,
            cancel: _,
            scheduling,
        } = req;
        let SamplingParams {
            seed,
            temperature,
            top_p,
            top_k,
            min_p,
            presence_penalty,
            frequency_penalty,
            repetition_penalty,
            logprobs,
            prompt_logprobs,
        } = *sampling;
        // Preserve JSON object order: the grammar emits schema properties in that order.
        let json = |v: &serde_json::Value| serde_json::to_vec(v).expect("JSON value");
        let tools = match input {
            Prompt::Chat { tools, .. } => tools
                .iter()
                .map(|t| {
                    (
                        t.name.clone(),
                        t.description.clone(),
                        json(&t.parameters),
                        t.strict,
                    )
                })
                .collect(),
            Prompt::Text(_) => Vec::new(),
        };
        Self {
            sampling: SamplingKey {
                seed,
                temperature: float_key(temperature),
                top_p: float_key(top_p),
                top_k,
                min_p: float_key(min_p),
                presence_penalty: float_key(presence_penalty),
                frequency_penalty: float_key(frequency_penalty),
                repetition_penalty: float_key(repetition_penalty),
                logprobs,
                prompt_logprobs,
            },
            stop: stop.clone(),
            format: response_format.as_ref().map(|f| match f {
                ResponseFormat::JsonObject => (0, Vec::new()),
                ResponseFormat::JsonSchema(schema) => (1, json(schema)),
            }),
            reasoning: start.reasoning,
            trim_content: start.trim_content,
            budget,
            tools,
            tool_choice: ToolChoice::of(template_kwargs)
                .filter(ToolChoice::forces)
                .map(|c| serde_json::to_string(&c).expect("JSON value")),
            priority: scheduling.priority,
        }
    }
}

/// The gather window's cap, in windows: a client that keeps sending at shorter gaps than the
/// window still starts after this many.
pub(super) const MAX_WINDOWS: u32 = 20;

/// Receives from `rx` into `held` until nothing arrived for `quiet` (or `quiet` times
/// [`MAX_WINDOWS`] passed). False once the sender is gone.
pub(super) fn gather<T>(rx: &impl Take<T>, quiet: Duration, held: &mut Vec<T>) -> bool {
    let end = Instant::now() + quiet * MAX_WINDOWS;
    loop {
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return true;
        }
        match rx.recv_timeout(quiet.min(left)) {
            Ok(item) => held.push(item),
            Err(RecvTimeoutError::Timeout) => return true,
            Err(RecvTimeoutError::Disconnected) => return false,
        }
    }
}

/// The requests on their way to the worker: checked and tokenized on the server's threads, not
/// queued yet ([`gather_burst`]).
#[derive(Debug)]
pub(super) struct Coming {
    base: Instant,
    /// Requests between [`Self::enter`] and the end of their [`Arriving`].
    n: AtomicUsize,
    /// When the last one came in, ns after `base`.
    last: AtomicU64,
}

impl Default for Coming {
    fn default() -> Self {
        Self {
            base: Instant::now(),
            n: AtomicUsize::new(0),
            last: AtomicU64::new(0),
        }
    }
}

impl Coming {
    /// Counts a request that just came in, until the guard is dropped.
    pub fn enter(self: &Arc<Self>) -> Arriving {
        self.n.fetch_add(1, Ordering::AcqRel);
        let at = self.base.elapsed().as_nanos() as u64;
        self.last.fetch_max(at, Ordering::AcqRel);
        Arriving(self.clone())
    }

    /// The requests on their way, and whether any ever came in.
    #[cfg(test)]
    pub fn seen(&self) -> (usize, bool) {
        let last = self.last.load(Ordering::Acquire);
        (self.n.load(Ordering::Acquire), last > 0)
    }

    /// Which request came in last (its time, ns after `base`), and how long ago.
    fn last(&self) -> (u64, Duration) {
        let last = self.last.load(Ordering::Acquire);
        let since = self
            .base
            .elapsed()
            .saturating_sub(Duration::from_nanos(last));
        (last, since)
    }
}

/// A request on its way ([`Coming::enter`]).
#[derive(Debug)]
pub(super) struct Arriving(Arc<Coming>);

impl Drop for Arriving {
    fn drop(&mut self) {
        self.0.n.fetch_sub(1, Ordering::AcqRel);
    }
}

/// [`gather`] by when requests came in, not when they were queued: receives into `held` until
/// none came in for `quiet`, then what is still being tokenized for at most `quiet` more,
/// however many of them are queued meanwhile; only a newer request starts that window again. A
/// lone long prompt, whose tokenizing took longer than the window, starts at once.
pub(super) fn gather_burst<T>(
    rx: &impl Take<T>,
    quiet: Duration,
    coming: &Coming,
    held: &mut Vec<T>,
) -> bool {
    let end = Instant::now() + quiet * MAX_WINDOWS;
    // How often a wait for what is still being tokenized looks whether any of it is left: a
    // request that was refused, or received before its guard was dropped, wakes nobody.
    let look = (quiet / 16).max(Duration::from_micros(50));
    // When that wait ends, and the last request to come in as it was set (the arrivals had
    // fallen quiet).
    let mut patience: Option<(u64, Instant)> = None;
    loop {
        let now = Instant::now();
        let (last, since) = coming.last();
        let mut wait = quiet.saturating_sub(since);
        if wait.is_zero() && coming.n.load(Ordering::Acquire) > 0 {
            let until = match patience {
                Some((of, until)) if of == last => until,
                _ => now + quiet,
            };
            patience = Some((last, until));
            wait = until.saturating_duration_since(now).min(look);
        }
        wait = wait.min(end.saturating_duration_since(now));
        if wait.is_zero() {
            return drain(rx, held).1;
        }
        match rx.recv_timeout(wait) {
            Ok(item) => held.push(item),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return false,
        }
    }
}

/// Takes what is in `rx` now into `held`, without waiting: how many, and false once the
/// sender is gone.
pub(super) fn drain<T>(rx: &impl Take<T>, held: &mut Vec<T>) -> (usize, bool) {
    let mut n = 0;
    loop {
        match rx.try_recv() {
            Ok(item) => {
                held.push(item);
                n += 1;
            }
            Err(TryRecvError::Empty) => return (n, true),
            Err(TryRecvError::Disconnected) => return (n, false),
        }
    }
}

/// The original prompt/limits order stays first; only old ties use the additional fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct WaveKey<'a> {
    pub prompt: &'a [u32],
    pub max_tokens: u32,
    pub min_tokens: u32,
    pub ignore_eos: bool,
    pub request: Option<&'a RequestKey>,
}

/// Sorts a wave by `key`, stably (equal keys keep their arrival order).
pub(super) fn order<T>(
    held: &mut [T],
    key: impl Fn(&T) -> WaveKey<'_>,
    share: impl Fn(&T) -> Option<ShareKey>,
) {
    // A fair-share identity is salted per process. Describe each group by its members'
    // sorted content ranks instead, so those hashes never decide the order. Groups with
    // identical contents remain indistinguishable, like identical duplicate requests.
    let mut keys: Vec<_> = held.iter().map(&key).collect();
    keys.sort();
    keys.dedup();
    let mut groups = std::collections::HashMap::<_, Vec<usize>>::new();
    for item in held.iter() {
        groups
            .entry(share(item))
            .or_default()
            .push(keys.binary_search(&key(item)).expect("wave member"));
    }
    for members in groups.values_mut() {
        members.sort_unstable();
    }
    drop(keys);
    held.sort_by(|a, b| {
        key(a).cmp(&key(b)).then_with(|| {
            let (a, b) = (share(a), share(b));
            (a.is_some(), &groups[&a]).cmp(&(b.is_some(), &groups[&b]))
        })
    });
}

#[cfg(test)]
mod tests;
