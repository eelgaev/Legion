//! `--stop-on-reasoning-close` (the default; `--no-stop-on-reasoning-close` turns it off): a
//! reply ends when the model writes its chat format's end of
//! reasoning (`</think>`, Gemma 4's `<channel|>`) where no reasoning is open: after its reasoning
//! has closed, or in content with thinking off.
//!
//! Some checkpoints end a reply with `</think>` before their end-of-turn token (Fara1.5's
//! `...</think><|endoftext|>`). Greedy picks the end token after it, but sampling often skips
//! it, and the reply runs on as a string of answers that each end in `</think>`, up to
//! `max_tokens`. The stray close then ends the reply as an end-of-turn token would: finish
//! reason `stop`, the token not in the text.
//!
//! It follows the tokens a sequence keeps, as the thinking budget does ([`super::think_budget`]):
//! an opener (`<think>`, `<|channel>`) opens the reasoning, a close closes it, and a close with
//! none open is the end. Formats whose close also ends other messages (Inkling-2's and Muse
//! Glimmer's end of a message) have no stray close, so the flag does nothing for them.
//!
//! Inside an open tool call both markers are the call's text (a file or a template that holds
//! `</think>`), so until the call closes they neither end the reply nor open or close anything.

/// One sequence's reasoning, open or not, as its kept tokens say.
#[derive(Clone, Debug)]
pub(super) struct ReasoningStop {
    open: u32,
    close: u32,
    inside: bool,
    /// The tokens that open and close a tool call, for a reply that can call tools
    /// ([`Self::with_calls`]).
    calls: Option<CallMarks>,
    in_call: bool,
}

/// The tokens that open and close a tool call. No close: the calls run to the reply's end
/// (Mistral's `[TOOL_CALLS]`).
pub(super) type CallMarks = (u32, Option<u32>);

impl ReasoningStop {
    /// The reasoning between `open` and `close`; `inside`: the prompt opened it
    /// (`Job::reasoning`).
    pub(super) fn new((open, close): (u32, u32), inside: bool) -> Self {
        Self {
            open,
            close,
            inside,
            calls: None,
            in_call: false,
        }
    }

    /// Follows the tool calls between `calls`' tokens too; `None` for a reply without tools.
    pub(super) fn with_calls(mut self, calls: Option<CallMarks>) -> Self {
        self.calls = calls;
        self
    }

    /// Whether `token` ends the reply: a close with no reasoning and no tool call open.
    pub(super) fn ends(&self, token: u32) -> bool {
        token == self.close && !self.inside && !self.in_call
    }

    /// Whether appending `tokens` may end the reply on one of them: any of them is the close.
    /// A superset of [`Self::ends`] over them, whatever opens or closes between them, for a
    /// verify step's early commit ([`super::early_commit::may_end`]).
    pub(super) fn may_end(&self, tokens: &[u32]) -> bool {
        tokens.contains(&self.close)
    }

    /// The sequence kept `token`.
    pub(super) fn accept(&mut self, token: u32) {
        if let Some((open, close)) = self.calls {
            if self.in_call {
                self.in_call = close != Some(token);
                return;
            }
            self.in_call = token == open;
        }
        if token == self.open {
            self.inside = true;
        } else if token == self.close {
            self.inside = false;
        }
    }
}

#[cfg(test)]
mod tests;
