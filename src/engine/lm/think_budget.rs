//! A request's thinking budget (`thinking_budget_tokens`, Anthropic's `budget_tokens`): once
//! the reply's reasoning holds that many tokens, the engine writes the chat format's own end of
//! reasoning in place of the model's next tokens (`</think>`, Gemma 4's `<channel|>`, Inkling-2's
//! and Muse Glimmer's end of a message) and lets the answer run from there.
//!
//! The budget follows the tokens, not the text (which may be on its stream thread): [`Marks`]
//! are the format's markers as token ids, and [`ThinkBudget`] walks every token a sequence
//! keeps. Only the tokens inside the reasoning count, not its markers. The close goes in at a
//! point where the text is whole: never inside a character split over tokens. A step that
//! verifies drafts must not hold a token after the one that is replaced (the drafts after it
//! were drafted from the model's token), so [`ThinkBudget::cut`] ends the drafts there; the
//! close then takes a step per token. A request without a budget has no [`ThinkBudget`], so
//! nothing here runs for it.
//!
//! Strata (MIT) has the same per-request budget (its `reasoning_budget_tokens`, which works here
//! too); it closes Qwen's `<think>` the same way, at a whole character.

use crate::chat_template::caps::{Caps, Outcome};
use crate::engine::model_meta::{EffortLevel, Reasoning};
use crate::tokenizer::Tokenizer;

/// A chat format's reasoning markers, as token ids.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Marks {
    /// The token that opens the reasoning, or the header that decides ([`Header`]).
    open: u32,
    header: Option<Header>,
    /// The token the model ends its reasoning with.
    close: u32,
    /// What the budget writes to end it (it holds `close`; Qwen's ends in `\n\n` after it).
    inject: Vec<u32>,
    /// The reply starts in a header: Muse's generation prompt ends at `<|start|>assistant`.
    starts_in_header: bool,
}

/// After [`Marks::open`], text that says whether reasoning follows.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Header {
    /// Gemma 4's `<|channel>NAME`: reasoning when the name is this one.
    Name(&'static str),
    /// Muse's `<|start|>assistant to=RECIPIENT<|message|>`: reasoning when the header before
    /// the `end` token ends with this recipient.
    Until { end: u32, recipient: &'static str },
}

/// Text in a header past this length is not one (an unframed reply): outside.
const MAX_HEADER: usize = 64;

impl Marks {
    /// Reasoning between the tokens `open` and `close` (`<think>`...`</think>`), ended with the
    /// text `inject`.
    pub(super) fn tags(tok: &Tokenizer, open: &str, close: &str, inject: &str) -> Option<Self> {
        Self::new(tok, open, None, close, inject, false)
    }

    /// Gemma 4: a channel `open` + `name` up to `close`.
    pub(super) fn channel(
        tok: &Tokenizer,
        open: &str,
        name: &'static str,
        close: &str,
    ) -> Option<Self> {
        Self::new(tok, open, Some(Header::Name(name)), close, close, false)
    }

    /// Muse Glimmer: messages from `start` through the header to `message`, the ones to
    /// `recipient` reasoning, each ended by `close`; the reply starts in the first header.
    pub(super) fn messages(
        tok: &Tokenizer,
        start: &str,
        message: &str,
        recipient: &'static str,
        close: &str,
    ) -> Option<Self> {
        let end = tok.token_id(message)?;
        Self::new(
            tok,
            start,
            Some(Header::Until { end, recipient }),
            close,
            close,
            true,
        )
    }

    fn new(
        tok: &Tokenizer,
        open: &str,
        header: Option<Header>,
        close: &str,
        inject: &str,
        starts_in_header: bool,
    ) -> Option<Self> {
        let open = tok.token_id(open)?;
        let close = tok.token_id(close)?;
        let inject = tok.encode_with(inject, false, true);
        inject.contains(&close).then_some(Self {
            open,
            header,
            close,
            inject,
            starts_in_header,
        })
    }

    /// The tokens that open and close the reasoning (`<think>` and `</think>`).
    pub(super) fn open_close(&self) -> (u32, u32) {
        (self.open, self.close)
    }

    /// Whether what the budget writes ends in whitespace (Qwen's `\n\n` after `</think>`),
    /// which would start the answer.
    pub(super) fn ends_in_space(&self, tok: &Tokenizer) -> bool {
        (self.inject.last()).is_some_and(|&t| {
            (tok.token_to_piece(t).last()).is_some_and(|b| b.is_ascii_whitespace())
        })
    }

    /// The tokens the budget writes.
    #[cfg(test)]
    pub(super) fn inject(&self) -> &[u32] {
        &self.inject
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum State {
    Outside,
    /// In a header, its text so far.
    Header(String),
    Inside,
    /// Writing the close: the next one is `inject[i]`.
    Closing(usize),
}

/// One sequence's budget: where its reply is and how many reasoning tokens it has written.
#[derive(Clone)]
pub(super) struct ThinkBudget<'t> {
    marks: Marks,
    tok: &'t Tokenizer,
    budget: u32,
    used: u32,
    state: State,
    /// Bytes still to come of the last character (one split over tokens).
    pending: u8,
    /// A tool call's grammar decides the tokens ([`Self::pause`]).
    paused: bool,
}

impl<'t> ThinkBudget<'t> {
    /// `budget` reasoning tokens for a reply in `marks`' format; `inside`: the prompt opened
    /// the reasoning (`Job::reasoning`).
    pub(super) fn new(marks: &Marks, tok: &'t Tokenizer, budget: u32, inside: bool) -> Self {
        let state = if inside {
            State::Inside
        } else if marks.starts_in_header {
            State::Header(String::new())
        } else {
            State::Outside
        };
        Self {
            marks: marks.clone(),
            tok,
            budget,
            used: 0,
            state,
            pending: 0,
            paused: false,
        }
    }

    /// `paused`: a tool call opened inside the reasoning is under its grammar (Fara1.5 with
    /// `--tool-grammar`). Its tokens do not count and the close is not forced in the middle of
    /// it (the grammar would reject it and end the reply); the budget runs on after the call.
    pub(super) fn pause(&mut self, paused: bool) {
        self.paused = paused;
    }

    /// The token the sequence must take next instead of its own: the close is due or under way.
    pub(super) fn forced(&self) -> Option<u32> {
        if self.paused {
            return None;
        }
        match self.state {
            State::Inside if self.used >= self.budget && self.pending == 0 => {
                Some(self.marks.inject[0])
            }
            State::Closing(i) => Some(self.marks.inject[i]),
            _ => None,
        }
    }

    /// The reasoning tokens counted so far.
    #[cfg(test)]
    pub(super) fn used(&self) -> u32 {
        self.used
    }

    /// Closes the reasoning now, whatever is left of the budget: the token to take next.
    pub(super) fn close(&mut self) -> u32 {
        self.state = State::Closing(0);
        self.marks.inject[0]
    }

    /// Whether the sequence is in its reasoning (or closing it).
    pub(super) fn inside(&self) -> bool {
        matches!(self.state, State::Inside | State::Closing(_))
    }

    /// The sequence kept `token` (the [`Self::forced`] one when there was one).
    pub(super) fn accept(&mut self, token: u32) {
        if self.paused {
            return;
        }
        if self.forced().is_some() {
            let i = match self.state {
                State::Closing(i) => i + 1,
                _ => 1,
            };
            self.state = if i < self.marks.inject.len() {
                State::Closing(i)
            } else {
                State::Outside
            };
            self.pending = 0;
            return;
        }
        let marks = &self.marks;
        self.state = match std::mem::replace(&mut self.state, State::Outside) {
            State::Outside | State::Closing(_) if token == marks.open => match marks.header {
                Some(_) => State::Header(String::new()),
                None => {
                    self.pending = 0;
                    State::Inside
                }
            },
            State::Outside | State::Closing(_) => State::Outside,
            State::Inside if token == marks.close => State::Outside,
            State::Inside => {
                self.used = self.used.saturating_add(1);
                self.pending = pending_after(self.pending, self.tok.token_to_piece(token));
                State::Inside
            }
            State::Header(_) if token == marks.close => State::Outside,
            State::Header(_) if token == marks.open => State::Header(String::new()),
            State::Header(mut text) => match marks.header {
                Some(Header::Until { end, recipient }) => {
                    if token == end {
                        if text.trim_end().ends_with(recipient) {
                            self.pending = 0;
                            State::Inside
                        } else {
                            State::Outside
                        }
                    } else {
                        text.push_str(&String::from_utf8_lossy(self.tok.token_to_piece(token)));
                        if text.len() > MAX_HEADER {
                            State::Outside
                        } else {
                            State::Header(text)
                        }
                    }
                }
                Some(Header::Name(name)) => {
                    text.push_str(&String::from_utf8_lossy(self.tok.token_to_piece(token)));
                    if text.starts_with(name) {
                        self.pending = 0;
                        State::Inside
                    } else if name.starts_with(text.as_str()) {
                        State::Header(text)
                    } else {
                        State::Outside
                    }
                }
                None => State::Outside,
            },
        };
    }

    /// Ends `drafts` where a token of a step that verifies them would be replaced: the step's
    /// last token (the one after the drafts kept) is then the first replaced one.
    pub(super) fn cut(&self, drafts: &mut Vec<u32>) {
        if self.forced().is_some() {
            drafts.clear();
            return;
        }
        // Outside, only an opener among the drafts can start the reasoning.
        if self.state == State::Outside && !drafts.contains(&self.marks.open) {
            return;
        }
        let mut walk = self.clone();
        for (i, &t) in drafts.iter().enumerate() {
            walk.accept(t);
            if walk.forced().is_some() {
                drafts.truncate(i + 1);
                return;
            }
        }
    }
}

/// The bytes still to come of the last character after `piece`, `pending` before it.
fn pending_after(mut pending: u8, piece: &[u8]) -> u8 {
    for &b in piece {
        pending = if pending > 0 && b & 0xC0 == 0x80 {
            pending - 1
        } else if b & 0xE0 == 0xC0 {
            1
        } else if b & 0xF0 == 0xE0 {
            2
        } else if b & 0xF8 == 0xF0 {
            3
        } else {
            0
        };
    }
    pending
}

/// How a chat template takes a request's `reasoning_effort`, from its probe
/// ([`crate::chat_template::caps`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Switch {
    /// It reads `reasoning_effort` (or `reasoning_strength`): the effort goes there as sent,
    /// and one the template raises on is refused (llama.cpp's 400). Qwen4-35B-A3B, GLM-5.3,
    /// NemoChonk, Muse Glimmer, Inkling-2, DeepSeek-V4.1.
    Template(Box<Caps>),
    /// It reads only `enable_thinking` (Qwen3.x, Gemma 4): the effort is the request's
    /// `thinking`, on or off. `turns_off`: `false` does change the prompt.
    Native { turns_off: bool },
    /// None: the effort becomes a budget ([`effort_budget`]).
    None,
}

impl Switch {
    /// The switch of a template with the capabilities `caps` (`None`: no template).
    pub(super) fn of(caps: Option<&Caps>) -> Self {
        match caps {
            Some(c) if c.supports_reasoning_effort => Self::Template(Box::new(c.clone())),
            Some(c) if c.effort.reads_enable_thinking => Self::Native {
                turns_off: c.effort.turns_off,
            },
            _ => Self::None,
        }
    }

    /// Whether the template has an off of its own. Without one, a request that says no
    /// thinking ([`crate::engine::OFF_KWARG`]) gets a budget of 0.
    pub(super) fn turns_off(&self) -> bool {
        match self {
            Self::Template(caps) => caps.effort.turns_off,
            Self::Native { turns_off } => *turns_off,
            Self::None => false,
        }
    }
}

/// Puts a chat request's `reasoning_effort` as sent (`effort`) into the template variables
/// `kwargs` for a template that reads it ([`Switch::Template`]); a variable the client's own
/// `chat_template_kwargs` set keeps its value. `none` (and `off`) send the template's own value for no
/// reasoning
/// ([`crate::chat_template::caps::Effort::none_value`]); an effort the template raises on is an error, the
/// request's 400. Other switches get nothing here: `enable_thinking` is the request's
/// `thinking`, and a template without a switch gets a budget ([`effort_budget`]).
///
/// `off`: the request says no thinking ([`crate::engine::OFF_KWARG`]), however it said it, so an
/// effort level sent beside it does not count: `enable_thinking: false` is enough for a template
/// that switches on it, any other gets what `none` sends.
pub(super) fn effort_kwargs(
    kwargs: &mut serde_json::Map<String, serde_json::Value>,
    effort: Option<serde_json::Value>,
    off: bool,
    switch: &Switch,
) -> Result<(), String> {
    let Switch::Template(caps) = switch else {
        return Ok(());
    };
    let e = &caps.effort;
    let says_none = |v: &serde_json::Value| matches!(v.as_str(), Some("none" | "off"));
    let effort = match effort {
        effort if !off || effort.as_ref().is_some_and(says_none) => effort,
        _ if e.switches => None,
        _ => Some("none".into()),
    };
    let Some(effort) = effort else {
        return Ok(());
    };
    // The variables the template reads that the client's kwargs did not set.
    let keys: Vec<&str> = [
        (e.reads_effort, "reasoning_effort"),
        (e.reads_strength, "reasoning_strength"),
    ]
    .into_iter()
    .filter(|&(reads, k)| reads && !kwargs.contains_key(k))
    .map(|(_, k)| k)
    .collect();
    if keys.is_empty() {
        return Ok(());
    }
    let value = match effort.as_str() {
        Some("none" | "off") => match &e.none_value {
            Some(v) => serde_json::Value::from(v.as_str()),
            None => return Ok(()),
        },
        Some(v) if e.outcome(v) == Some(&Outcome::Rejected) => {
            return Err(format!(
                "reasoning_effort `{v}` is not supported by this model's chat template (supported levels: {})",
                caps.reasoning_effort_levels.join(", ")
            ));
        }
        _ => effort,
    };
    for k in keys {
        kwargs.insert(k.into(), value.clone());
    }
    Ok(())
}

/// Logs that a refused effort was left out ([`crate::engine::EFFORT_FALLBACK_KWARG`]); `refused` is
/// [`effort_kwargs`]' error. Once per message: such a client sends the level with every request.
pub(super) fn warn_refused(refused: &str) {
    static SAID: std::sync::Mutex<std::collections::BTreeSet<String>> =
        std::sync::Mutex::new(std::collections::BTreeSet::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.insert(refused.into()) {
        tracing::warn!("{refused}; /v1/responses leaves it out");
    }
}

/// Anthropic's effort levels, lowest first.
const LEVELS: [&str; 5] = ["low", "medium", "high", "xhigh", "max"];

/// What `/v1/models` says about the model's reasoning: `marks`, the format separates reasoning
/// (and a budget can end it); `switch` and `caps`, the template's.
pub(super) fn reasoning(switch: &Switch, caps: Option<&Caps>, marks: bool) -> Reasoning {
    let leaf = |name: &str, supported: bool, maps_to: Option<&str>| EffortLevel {
        name: name.into(),
        supported,
        maps_to: maps_to.map(Into::into),
        by_engine: false,
    };
    // The template's off, else the engine's where a budget can end the reasoning.
    let by_engine = marks && !switch.turns_off();
    let off = EffortLevel {
        by_engine,
        ..leaf("off", by_engine || switch.turns_off(), None)
    };
    match switch {
        Switch::Template(caps) => {
            let e = &caps.effort;
            let of = |name: &str| match e.outcome(name) {
                Some(Outcome::Level) => leaf(name, true, None),
                Some(Outcome::Alias(to)) => leaf(name, true, Some(to)),
                _ => leaf(name, false, None),
            };
            let mut levels: Vec<_> = LEVELS.into_iter().map(of).collect();
            for extra in ["none", "minimal"] {
                if matches!(e.outcome(extra), Some(Outcome::Level | Outcome::Alias(_))) {
                    levels.push(of(extra));
                }
            }
            levels.push(off);
            Reasoning {
                thinking: marks,
                effort: !caps.reasoning_effort_levels.is_empty(),
                levels,
                default: e.default.clone(),
            }
        }
        // Every level is only thinking on.
        Switch::Native { .. } => {
            let e = caps.map(|c| &c.effort);
            let mut levels: Vec<_> = LEVELS.into_iter().map(|l| leaf(l, false, None)).collect();
            levels.push(off);
            Reasoning {
                thinking: marks,
                effort: false,
                levels,
                default: e
                    .filter(|e| e.thinking_by_default == Some(false))
                    .map(|_| "off".into()),
            }
        }
        // The budgets of `effort_budget`: xhigh and max set none.
        Switch::None if marks => {
            let mut levels: Vec<_> = LEVELS
                .into_iter()
                .map(|l| match l {
                    "xhigh" => leaf(l, true, Some("max")),
                    _ => leaf(l, true, None),
                })
                .collect();
            levels.push(leaf("minimal", true, None));
            levels.push(off);
            Reasoning {
                thinking: true,
                effort: true,
                levels,
                default: Some("max".into()),
            }
        }
        Switch::None => Reasoning::default(),
    }
}

/// The budget an OpenAI effort stands for, for templates without a switch of their own
/// (`None`: no budget).
pub(super) fn effort_budget(effort: &str) -> Option<u32> {
    match effort {
        "none" | "off" => Some(0),
        "minimal" => Some(256),
        "low" => Some(1024),
        "medium" => Some(4096),
        "high" => Some(16384),
        _ => None,
    }
}

#[cfg(test)]
mod effort_tests;
#[cfg(test)]
mod off_tests;
#[cfg(test)]
mod required_tests;
#[cfg(test)]
mod tests;
