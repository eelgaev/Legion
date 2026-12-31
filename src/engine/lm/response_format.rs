//! Grammar-constrained sampling: the per-model lazy compiler and bounded LRU of grammars, each
//! sequence's [`Constraint`] (`response_format`, or strict tool calls), and the mask threads
//! that compute a sequence's next mask while the model computes its next logits.
//!
//! # Off the critical path
//!
//! A step's sampled token fixes the grammar state of the next step. Right after it is accepted,
//! [`Constraint::accept`] hands that state to a [`MaskPool`] thread, which finds its mask (a
//! table lookup once the state was seen, a walk of the vocabulary's trie the first time) while
//! the engine thread prepares and runs the next forward pass. Sampling then only waits for a
//! mask that is almost always ready, and applies it. With `--grammar-threads 0` the mask is
//! found on the engine thread at sampling time instead.
//!
//! # Required calls
//!
//! A `tool_choice` that asks for a call uses the same call grammar, and until its first call is
//! written ([`FirstCall`]) the reply cannot be anything else: outside the reasoning only a little
//! whitespace and the token that opens a call are allowed, and an end of the reply that comes
//! up inside the reasoning closes it instead (`Active::advance`).
//!
//! A request with neither a response format nor strict tools has no `Constraint`: its steps
//! run exactly as before.

use std::collections::VecDeque;
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use super::LmEngine;
use crate::engine::{ResponseFormat, Tool, ToolChoice};
use crate::grammar::{Grammar, GrammarCompiler, GrammarError, Matcher, Rejected, ToolSpec};
use crate::tokenizer::Tokenizer;

impl LmEngine {
    /// (successful compilations, cache hits), for diagnostics and cache-sharing tests.
    pub fn grammar_cache_stats(&self) -> (usize, usize) {
        let cache = self.grammars.lock().unwrap_or_else(|e| e.into_inner());
        (cache.compilations, cache.hits)
    }

    pub(super) fn compile_format(
        &self,
        format: &ResponseFormat,
    ) -> Result<crate::grammar::Grammar, crate::grammar::GrammarError> {
        self.grammars
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .compile(&self.tokenizer, format)
    }

    /// The call grammar of a request's tools when one of them is `strict` and this vocabulary's
    /// tool-call format is enforced; `None` otherwise. A strict schema the grammar cannot
    /// express leaves the calls unconstrained, as before strict tools were enforced.
    ///
    /// `all` (`--tool-grammar`, and the request's `tool_choice` is not `none`): every call is
    /// constrained, to a declared tool's name and, where the grammar can follow it, its
    /// parameters' schema (the required ones present); other tools take any parameters.
    pub(super) fn compile_strict_tools(&self, tools: &[Tool], all: bool) -> Option<Grammar> {
        let all = all && !tools.is_empty();
        if !all && !tools.iter().any(|t| t.strict) {
            return None;
        }
        let Some((_, end)) = self.chat_format.strict_tools() else {
            if all {
                tracing::info!("--tool-grammar: no call grammar for this model's tool-call format");
            } else {
                tracing::debug!("strict tools are not enforced for this model's tool-call format");
            }
            return None;
        };
        let compiled = self
            .grammars
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .compile_tools(&self.tokenizer, tools, end, self.undeclared_tool_calls, all);
        match compiled {
            Ok(g) => Some(g),
            Err(e) => {
                tracing::warn!(%e, "strict tools left unconstrained");
                None
            }
        }
    }

    /// The call grammar of a request whose `tool_choice` asks for a call, and what holds until
    /// that call; `may_think`: the model may open its reasoning first. Unlike strict tools, a
    /// request this model's format or the grammar cannot serve is an error.
    pub(super) fn compile_required(
        &self,
        tools: &[Tool],
        choice: &ToolChoice,
        may_think: bool,
    ) -> Result<(Grammar, FirstCall), String> {
        let Some((open, end)) = self.chat_format.strict_tools() else {
            return Err(
                "tool_choice can't require a call with this model: Legion has no call grammar \
                 for its tool-call format, use \"auto\" or \"none\""
                    .into(),
            );
        };
        let tools: Vec<Tool> = (tools.iter())
            .filter(|t| choice.allows(&t.name))
            .cloned()
            .collect();
        let think = self.chat_format.think_marks().map(|m| m.open_close());
        let mut cache = self.grammars.lock().unwrap_or_else(|e| e.into_inner());
        let mut compile = || -> Result<_, GrammarError> {
            let calls = cache.compile_required_tools(&self.tokenizer, &tools, end)?;
            let first = FirstCall {
                call: cache.compile_blank(&self.tokenizer, vec![open])?,
                think: match think.filter(|_| may_think) {
                    Some((think, _)) => {
                        Some(cache.compile_blank(&self.tokenizer, vec![open, think])?)
                    }
                    None => None,
                },
                close: think.map(|(_, close)| close),
                one: !matches!(choice, ToolChoice::Required { one: false }),
                at: None,
            };
            Ok((calls, first))
        };
        compile().map_err(|e| format!("tool_choice can't require a call to these tools: {e}"))
    }
}

/// What holds until the first call of a reply that has to make one ([`ToolChoice::forces`]).
#[derive(Clone)]
pub(super) struct FirstCall {
    /// What may come before the call outside the reasoning: whitespace, then the call's opener.
    call: Grammar,
    /// The same, or the token that opens the reasoning, while the model has not reasoned yet.
    think: Option<Grammar>,
    /// The token that ends the reasoning: a step's drafts stop there.
    close: Option<u32>,
    /// The reply ends after the call.
    one: bool,
    /// Where the text before the call is; `None` inside the reasoning.
    at: Option<Matcher>,
}

#[derive(Default)]
pub(super) struct GrammarCache {
    compiler: Option<GrammarCompiler>,
    entries: VecDeque<(String, Grammar)>,
    pub hits: usize,
    pub compilations: usize,
}

impl GrammarCache {
    pub fn compile(
        &mut self,
        tokenizer: &Tokenizer,
        format: &ResponseFormat,
    ) -> Result<Grammar, GrammarError> {
        // The sentinel cannot collide with a serialized JSON schema.
        let key = match format {
            ResponseFormat::JsonObject => "json_object".to_string(),
            ResponseFormat::JsonSchema(schema) => {
                serde_json::to_string(schema).expect("JSON value")
            }
        };
        self.get_or_compile(key, tokenizer, |c| match format {
            ResponseFormat::JsonObject => c.compile_json_object(),
            ResponseFormat::JsonSchema(schema) => c.compile_json_schema(schema),
        })
    }

    /// The call grammar of `tools` (strict ones follow their schema), ending at `end`. `all`
    /// (`--tool-grammar`): the others follow theirs too where the grammar can express it; where
    /// that fails only the strict ones do, then none.
    pub fn compile_tools(
        &mut self,
        tokenizer: &Tokenizer,
        tools: &[Tool],
        end: u32,
        undeclared_names: bool,
        all: bool,
    ) -> Result<Grammar, GrammarError> {
        let strict: Vec<bool> = tools.iter().map(|t| t.strict).collect();
        if !all {
            return self.compile_tool_specs(tokenizer, tools, &strict, end, undeclared_names);
        }
        let by_name = vec![false; tools.len()];
        self.compile_first(tokenizer, tools, &[strict, by_name], end, undeclared_names)
    }

    /// The call grammar of a required call to one of `tools`: declared names only, every schema
    /// the grammar can express, and never without a strict tool's.
    pub fn compile_required_tools(
        &mut self,
        tokenizer: &Tokenizer,
        tools: &[Tool],
        end: u32,
    ) -> Result<Grammar, GrammarError> {
        let strict = tools.iter().map(|t| t.strict).collect();
        self.compile_first(tokenizer, tools, &[strict], end, false)
    }

    /// The call grammar that follows every schema of `tools` it can express or, where that one
    /// fails (too many states, say), the first of `fallbacks` (which tools follow theirs) that
    /// compiles: it still constrains the calls.
    fn compile_first(
        &mut self,
        tokenizer: &Tokenizer,
        tools: &[Tool],
        fallbacks: &[Vec<bool>],
        end: u32,
        undeclared_names: bool,
    ) -> Result<Grammar, GrammarError> {
        let compiler = self
            .compiler
            .get_or_insert_with(|| GrammarCompiler::new(tokenizer));
        let follows: Vec<bool> = (tools.iter())
            .map(|t| t.strict || compiler.expresses_tool_params(&t.parameters))
            .collect();
        let mut tried: Vec<&Vec<bool>> = Vec::new();
        let mut last = None;
        for pick in std::iter::once(&follows).chain(fallbacks) {
            if tried.contains(&pick) {
                continue;
            }
            match self.compile_tool_specs(tokenizer, tools, pick, end, undeclared_names) {
                Ok(g) => return Ok(g),
                Err(e) => {
                    tracing::warn!(%e, "the call grammar can't follow these tools' schemas");
                    last = Some(e);
                }
            }
            tried.push(pick);
        }
        Err(last.expect("one grammar was tried"))
    }

    /// [`GrammarCompiler::compile_blank`].
    fn compile_blank(
        &mut self,
        tokenizer: &Tokenizer,
        end: Vec<u32>,
    ) -> Result<Grammar, GrammarError> {
        self.get_or_compile(format!("blank:{end:?}"), tokenizer, |c| {
            c.compile_blank(end)
        })
    }

    /// [`Self::compile_tools`] with the tools `follow` marks following their schema.
    fn compile_tool_specs(
        &mut self,
        tokenizer: &Tokenizer,
        tools: &[Tool],
        follow: &[bool],
        end: u32,
        undeclared_names: bool,
    ) -> Result<Grammar, GrammarError> {
        let specs: Vec<ToolSpec<'_>> = (tools.iter().zip(follow))
            .map(|(t, &f)| ToolSpec {
                name: &t.name,
                strict: f.then_some(&t.parameters),
            })
            .collect();
        // A JSON array after the prefix: no collision with a response format's key.
        let key = format!(
            "tools:{end}:{}:u{}",
            serde_json::to_string(
                &(specs.iter())
                    .map(|s| (s.name, s.strict))
                    .collect::<Vec<_>>()
            )
            .expect("JSON value"),
            undeclared_names as u8
        );
        self.get_or_compile(key, tokenizer, |c| {
            c.compile_tool_calls(&specs, end, undeclared_names)
        })
    }

    fn get_or_compile(
        &mut self,
        key: String,
        tokenizer: &Tokenizer,
        compile: impl FnOnce(&GrammarCompiler) -> Result<Grammar, GrammarError>,
    ) -> Result<Grammar, GrammarError> {
        if let Some(i) = self.entries.iter().position(|(k, _)| k == &key) {
            let entry = self.entries.remove(i).unwrap();
            let grammar = entry.1.clone();
            self.entries.push_back(entry);
            self.hits += 1;
            return Ok(grammar);
        }
        let compiler = self
            .compiler
            .get_or_insert_with(|| GrammarCompiler::new(tokenizer));
        let grammar = compile(compiler)?;
        self.compilations += 1;
        if self.entries.len() == 64 {
            self.entries.pop_front();
        }
        self.entries.push_back((key, grammar.clone()));
        Ok(grammar)
    }
}

/// A sequence's grammar.
pub(super) struct Constraint {
    kind: Kind,
    /// The current state's mask, being found by a mask thread since the last token.
    pending: Option<Arc<Slot>>,
    pool: Arc<MaskPool>,
    /// The reply is complete with the token accepted last ([`Self::done`]).
    done: bool,
}

enum Kind {
    /// `response_format`: every token, from the first; the grammar's end ends the sequence.
    Format(Matcher),
    /// Strict tool calls: free text until `open` is sampled outside reasoning, then the call's
    /// grammar (`call`) up to its end token, then free text again.
    Tools {
        grammar: Grammar,
        open: u32,
        call: Option<Matcher>,
        /// A call opened inside the reasoning is constrained too (Fara1.5, whose calls often
        /// come before its reasoning closes, [`crate::engine::tool_parser::ToolQuirks`]).
        in_reasoning: bool,
        /// The request requires a call and none was written yet.
        first: Option<FirstCall>,
    },
}

impl Constraint {
    /// A response format's constraint; its first mask is found while the prompt is read.
    pub fn format(grammar: &Grammar, pool: &Arc<MaskPool>) -> Self {
        let mut c = Self {
            kind: Kind::Format(grammar.matcher()),
            pending: None,
            pool: pool.clone(),
            done: false,
        };
        c.prefetch();
        c
    }

    /// Strict tool calls (`grammar` from [`GrammarCache::compile_tools`]) opened by `open`;
    /// `in_reasoning`: also where the model is inside its reasoning.
    pub fn tools(grammar: &Grammar, open: u32, in_reasoning: bool, pool: &Arc<MaskPool>) -> Self {
        tracing::info!(
            open,
            in_reasoning,
            "tool grammar armed: calls are constrained once opened"
        );
        Self {
            kind: Kind::Tools {
                grammar: grammar.clone(),
                open,
                call: None,
                in_reasoning,
                first: None,
            },
            pending: None,
            pool: pool.clone(),
            done: false,
        }
    }

    /// Strict tool calls of a reply that has to make one; `inside`: it starts in its reasoning.
    pub fn requiring(mut self, required: &FirstCall, inside: bool) -> Self {
        if let Kind::Tools { first, .. } = &mut self.kind {
            *first = Some(required.clone());
        }
        self.wait_for_call(inside);
        self
    }

    /// Whether the reply still owes the call its request requires: it cannot end.
    pub fn owes_call(&self) -> bool {
        matches!(&self.kind, Kind::Tools { first: Some(_), .. })
    }

    /// Whether the reply ends after the token accepted last: its one call is complete.
    pub fn done(&self) -> bool {
        self.done
    }

    /// Whether a tool call is being written.
    pub fn in_call(&self) -> bool {
        matches!(&self.kind, Kind::Tools { call: Some(_), .. })
    }

    /// A reply that still owes its call goes on, `inside` its reasoning or not: outside, the
    /// next token is constrained to the call's start.
    pub fn wait_for_call(&mut self, inside: bool) {
        let Kind::Tools {
            call: None,
            first: Some(first),
            ..
        } = &mut self.kind
        else {
            return;
        };
        if inside {
            // It reasons once.
            first.think = None;
            first.at = None;
        } else if first.at.is_none() {
            first.at = Some(first.think.as_ref().unwrap_or(&first.call).matcher());
            self.prefetch();
        }
    }

    /// Whether the next token is constrained (it needs its full logits row and no drafts).
    pub fn active(&self) -> bool {
        match &self.kind {
            Kind::Format(_) => true,
            Kind::Tools { .. } => self.matcher().is_some(),
        }
    }

    /// The token that would start constraining, while strict tools wait for a call: drafts
    /// stop before it, so a call's tokens are never drafted unconstrained.
    pub fn trigger(&self) -> Option<u32> {
        match &self.kind {
            Kind::Tools {
                open, call: None, ..
            } => Some(*open),
            _ => None,
        }
    }

    /// The token that ends the reasoning of a reply that still owes its call, which is
    /// constrained from there on: drafts stop there as at [`Self::trigger`].
    pub fn reasoning_end(&self) -> Option<u32> {
        match &self.kind {
            Kind::Tools {
                call: None,
                first: Some(first),
                ..
            } => first.close,
            _ => None,
        }
    }

    fn matcher(&self) -> Option<&Matcher> {
        match &self.kind {
            Kind::Format(m) => Some(m),
            Kind::Tools { call, first, .. } => {
                (call.as_ref()).or_else(|| first.as_ref().and_then(|f| f.at.as_ref()))
            }
        }
    }

    /// Masks the tokens the grammar does not allow next out of `logits` (only while
    /// [`Self::active`]). Returns false when no allowed token has a usable logit (including
    /// min-token masking).
    pub fn mask(&mut self, logits: &mut [f32]) -> bool {
        let found = self.pending.take().and_then(|slot| slot.wait());
        // No mask thread, or it failed: find it here.
        let mask = found.or_else(|| self.matcher().and_then(Matcher::shared_mask));
        apply_mask(mask.as_deref().unwrap_or(&[]), logits)
    }

    /// Advances by the sampled `token`; `reasoning`: the model is inside its reasoning, where a
    /// tool call does not start. `Ok(true)`: a response format is complete and the sequence
    /// ends. The next state's mask is then found by a mask thread.
    pub fn accept(&mut self, token: u32, reasoning: bool) -> Result<bool, Rejected> {
        self.pending = None;
        match &mut self.kind {
            Kind::Format(m) => {
                m.accept_token(token)?;
                if m.is_finished() {
                    return Ok(true);
                }
            }
            Kind::Tools {
                grammar,
                open,
                call,
                in_reasoning,
                first,
            } => match call {
                Some(m) => {
                    m.accept_token(token)?;
                    if m.is_finished() {
                        *call = None;
                        // A required call inside the reasoning is one only at the reply's end
                        // ([`crate::engine::reasoning::ReasoningParser::with_calls`]).
                        if let Some(first) = first.take() {
                            self.done = first.one || reasoning;
                        }
                        return Ok(false);
                    }
                }
                None if token == *open && (!reasoning || *in_reasoning) => {
                    tracing::info!(reasoning, "tool grammar triggered: a call opened");
                    *call = Some(grammar.matcher());
                }
                None if token == *open => {
                    tracing::info!("tool grammar: a call opened inside the reasoning, left free");
                    return Ok(false);
                }
                None => {
                    let Some(first) = first else {
                        return Ok(false);
                    };
                    // A draft judged before the wait began may be off its grammar: it stays,
                    // and `wait_for_call` starts the wait again after it.
                    if let Some(m) = &mut first.at
                        && (m.accept_token(token).is_err() || m.is_finished())
                    {
                        // Finished without a call: the reasoning opened.
                        if m.is_finished() {
                            first.think = None;
                        }
                        first.at = None;
                    }
                }
            },
        }
        self.prefetch();
        Ok(false)
    }

    fn prefetch(&mut self) {
        if let Some(m) = self.matcher() {
            self.pending = self.pool.submit(m.clone());
        }
    }
}

/// Sets every logit the bitset `mask` (bit `id % 32` of word `id / 32`) does not allow to
/// minus infinity, a word at a time; ids past the mask are not allowed. Returns whether an
/// allowed logit is finite.
pub(super) fn apply_mask(mask: &[u32], logits: &mut [f32]) -> bool {
    let mut any = false;
    for (w, chunk) in logits.chunks_mut(32).enumerate() {
        let bits = mask.get(w).copied().unwrap_or(0);
        if bits == 0 {
            chunk.fill(f32::NEG_INFINITY);
            continue;
        }
        for (i, l) in chunk.iter_mut().enumerate() {
            if bits >> i & 1 == 0 {
                *l = f32::NEG_INFINITY;
            } else {
                any |= l.is_finite();
            }
        }
    }
    any
}

/// Where a mask thread leaves one mask.
#[derive(Default)]
struct Slot {
    /// `Some(found)` once the thread is done; `found` is `None` if it failed (or the grammar
    /// was finished).
    mask: Mutex<Option<Option<Arc<[u32]>>>>,
    ready: Condvar,
}

impl Slot {
    fn put(&self, found: Option<Arc<[u32]>>) {
        *self.mask.lock().unwrap_or_else(|e| e.into_inner()) = Some(found);
        self.ready.notify_one();
    }

    fn wait(&self) -> Option<Arc<[u32]>> {
        let mut g = self.mask.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(found) = g.take() {
                return found;
            }
            g = self.ready.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
}

type MaskJob = (Matcher, Arc<Slot>);

/// The mask threads (`--grammar-threads`), started by the engine thread when a sequence first
/// needs one, off its core (#250), and stopped with the engine.
pub(super) struct MaskPool {
    threads: usize,
    tx: OnceLock<Option<Mutex<mpsc::Sender<MaskJob>>>>,
}

impl MaskPool {
    pub fn new(threads: usize) -> Arc<Self> {
        Arc::new(Self {
            threads,
            tx: OnceLock::new(),
        })
    }

    /// Queues `m`'s mask; `None`: no threads, the caller finds it itself.
    fn submit(&self, m: Matcher) -> Option<Arc<Slot>> {
        if self.threads == 0 {
            return None;
        }
        let tx = self.tx.get_or_init(|| self.start()).as_ref()?;
        let slot = Arc::new(Slot::default());
        let sent = tx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .send((m, slot.clone()));
        sent.ok().map(|()| slot)
    }

    fn start(&self) -> Option<Mutex<mpsc::Sender<MaskJob>>> {
        let (tx, rx) = mpsc::channel::<MaskJob>();
        let rx = Arc::new(Mutex::new(rx));
        let pin = crate::hw::host_core::off_host_core(&[]);
        let mut started = 0;
        for i in 0..self.threads {
            let (rx, pin) = (rx.clone(), pin.clone());
            let spawned = std::thread::Builder::new()
                .name(format!("legion-mask-{i}"))
                .spawn(move || {
                    crate::hw::host_core::pin_helper(&pin);
                    loop {
                        let job = rx.lock().unwrap_or_else(|e| e.into_inner()).recv();
                        let Ok((m, slot)) = job else {
                            return;
                        };
                        let found = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            m.shared_mask()
                        }));
                        slot.put(found.ok().flatten());
                    }
                });
            match spawned {
                Ok(_) => started += 1,
                Err(e) => tracing::warn!(%e, "cannot start a grammar mask thread"),
            }
        }
        (started > 0).then(|| Mutex::new(tx))
    }
}

#[cfg(test)]
pub(super) mod tests;
