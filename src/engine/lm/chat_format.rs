//! Chat output conventions detected once from a model's vocabulary. Architecture ids do not
//! determine the template or tokenizer a checkpoint ships with.

use std::sync::Arc;

use super::reasoning_stop::CallMarks;
use super::think_budget::Marks;
use crate::engine::Tool;
use crate::engine::reasoning::{CallCheck, ReasoningParser};
use crate::engine::tool_parser::{
    Gemma4Parser, GlmParser, InklingParser, KimiParser, MistralParser, MuseParser,
    Qwen3CoderParser, ToolParser, ToolQuirks, inkling, kimi, mistral, muse,
};
use crate::tokenizer::Tokenizer;

#[derive(Clone)]
pub(super) struct ChatFormat {
    reasoning: (&'static str, &'static str),
    prompt_reasoning: PromptReasoning,
    /// `(tools, hand undeclared names to the client) -> parser` ([`ChatFormat::tool_parser`]).
    tools: fn(&[Tool], bool) -> Box<dyn ToolParser>,
    extra_stop_tokens: Vec<u32>,
    /// Tokens that never end a reply, even when the vocabulary names one its end-of-turn
    /// token (Muse Glimmer's `<|eom|>`, which ends one message of a turn).
    not_stop: Vec<u32>,
    /// The `<tool_call>` and `</tool_call>` tokens of a vocabulary whose tool calls are in the
    /// Qwen3-Coder format, which strict tools constrain; `None`: strict is not enforced.
    strict_tools: Option<(u32, u32)>,
    /// Control tokens the detokenizer prints so the parsers can read them (Inkling-2's and
    /// Muse Glimmer's message markup) whatever parsers run; empty for the other formats ([`Self::shown_for`]).
    shown: Vec<u32>,
    /// Control tokens printed only for a reply with a reasoning parser (Mistral's `[THINK]`
    /// and `[/THINK]`, [`Self::shown_for`]).
    reasoning_shown: Vec<u32>,
    /// Control tokens printed only for a reply with a tool parser (Mistral's `[TOOL_CALLS]`
    /// and `[ARGS]`, [`Self::shown_for`]).
    tools_shown: Vec<u32>,
    /// The `<think>` and `</think>` tokens, printed only for a reply with a reasoning parser
    /// and only where they open or close its reasoning ([`Self::think_tags`]); some files mark
    /// them control tokens (Qwen4-35B-A3B's GGUF, where Flash-Next's has them user-defined).
    think_tags: Option<(u32, u32)>,
    /// The `<tool_call>` and `</tool_call>` tokens present, printed only for a reply with a
    /// tool parser ([`Self::shown_for`]).
    tool_tags: Vec<u32>,
    /// Whether [`Self::think_tags`] and the tool tags print at all: only for the architectures
    /// whose files mark them control tokens and need them read ([`TAG_ARCHS`],
    /// [`Self::for_arch`]); every other model's replies stay as before.
    show_tags: bool,
    /// Every reply is framed in markup the tool parser takes out, so it runs without tools
    /// too (Inkling-2, Muse Glimmer).
    framed: bool,
    /// A Qwen model's `<think>` format ([`ChatFormat::for_arch`]): a reply after a think block
    /// the template closed has its content's leading whitespace trimmed
    /// ([`ChatFormat::trims_content`]).
    qwen_think: bool,
    /// The reasoning markers a thinking budget follows and the close it writes
    /// ([`super::think_budget`]); `None`: requests' budgets do nothing.
    think: Option<Marks>,
    /// The reasoning's open and close tokens when the close ends nothing but reasoning
    /// (`<think>`/`</think>`, Gemma 4's channel): what `--stop-on-reasoning-close` follows
    /// ([`super::reasoning_stop`]). `None` for Inkling-2 and Muse Glimmer, whose close ends
    /// every message.
    stray_close: Option<(u32, u32)>,
    /// The tokens around a tool call, inside which a close is the call's text
    /// ([`super::reasoning_stop`]).
    call_marks: Option<CallMarks>,
    /// `--stop-on-reasoning-close` ([`Self::with_reasoning_stop`]).
    stop_on_close: bool,
    /// Qwen3-Coder `<tool_call>` blocks that end a reply inside its `<think>` block end the
    /// reasoning when the request has tools (#1267, [`ReasoningParser::with_calls`]).
    calls_end_reasoning: bool,
    /// The tool calls are in the Qwen3-Coder format ([`Qwen3CoderParser`]).
    coder: bool,
    /// The model's tool-call quirks ([`Self::with_tool_quirks`]); none by default.
    quirks: ToolQuirks,
}

/// The architectures (`general.architecture`) whose replies after a closed think block have
/// their content's leading whitespace trimmed: the Qwen ones.
const QWEN_ARCHS: [&str; 3] = ["qwen35", "qwen35moe", "qwen4exp"];

/// The architectures whose `<think>` and `<tool_call>` tags print for their parsers even where
/// the vocabulary marks them control tokens: qwen4exp (Qwen4-35B-A3B's GGUF and safetensors;
/// Flash-Next's vocabulary has them user-defined, so its replies do not change).
const TAG_ARCHS: [&str; 1] = ["qwen4exp"];

#[derive(Clone, Copy)]
enum PromptReasoning {
    Disabled,
    /// The template may already have opened the reasoning span.
    FromPrompt,
    /// The model opens its reasoning channel during generation, except when the prompt ends
    /// with an open channel (Gemma 4 after a tool response with thinking on).
    OpenAtEnd,
}

impl ChatFormat {
    pub(super) fn detect(tok: &Tokenizer) -> Self {
        // Inkling-2: `<|message_model|><|content_thinking|>...<|end_message|>` then
        // `<|message_model|><|content_text|>...<|end_message|>` or a JSON tool call, all of
        // it control tokens.
        let shown: Vec<u32> = inkling::MARKUP
            .iter()
            .map(|t| tok.token_id(t))
            .collect::<Option<_>>()
            .unwrap_or_default();
        if !shown.is_empty() {
            return Self {
                reasoning: (inkling::THINKING, inkling::END),
                // The prompt may hold earlier turns' closed thinking, never an open one.
                prompt_reasoning: PromptReasoning::FromPrompt,
                tools: |tools, _| Box::new(InklingParser::new(tools)),
                extra_stop_tokens: ["<|endoftext|>"]
                    .into_iter()
                    .filter_map(|t| tok.token_id(t))
                    .collect(),
                not_stop: Vec::new(),
                strict_tools: None,
                shown,
                reasoning_shown: Vec::new(),
                tools_shown: Vec::new(),
                think_tags: None,
                tool_tags: Vec::new(),
                show_tags: false,
                framed: true,
                qwen_think: false,
                think: Marks::tags(tok, inkling::THINKING, inkling::END, inkling::END),
                stray_close: None,
                call_marks: None,
                stop_on_close: false,
                calls_end_reasoning: false,
                coder: false,
                quirks: ToolQuirks::default(),
            };
        }
        // Kimi-K3: XTML, `<|open|>think<|sep|>...<|close|>think<|sep|>` then
        // `<|open|>response<|sep|>...` and the calls, each message closed by
        // `<|close|>message<|sep|>` and ended by `<|end_of_msg|>`. The reasoning markers are
        // several tokens each, so a thinking budget has no tokens to follow.
        let markup: Option<Vec<u32>> = kimi::MARKUP.iter().map(|t| tok.token_id(t)).collect();
        if let (Some(shown), Some(end)) = (markup, tok.token_id(kimi::END_OF_MSG)) {
            return Self {
                reasoning: (kimi::THINK_OPEN, kimi::THINK_CLOSE),
                prompt_reasoning: PromptReasoning::OpenAtEnd,
                tools: |tools, call_undeclared| Box::new(KimiParser::new(tools, call_undeclared)),
                extra_stop_tokens: vec![end],
                not_stop: Vec::new(),
                strict_tools: None,
                shown,
                reasoning_shown: Vec::new(),
                tools_shown: Vec::new(),
                think_tags: None,
                tool_tags: Vec::new(),
                show_tags: false,
                framed: true,
                qwen_think: false,
                think: None,
                stray_close: None,
                call_marks: None,
                stop_on_close: false,
                calls_end_reasoning: false,
                coder: false,
                quirks: ToolQuirks::default(),
            };
        }
        // Muse Glimmer: messages `<|start|>assistant to=RECIPIENT<|message|>...` ending in
        // `<|eom|>` (more of the turn follows) or `<|eot|>` (the turn's end). The parser takes
        // the reasoning (`to=self`) out too, so there is no reasoning parser.
        let markup: Option<Vec<u32>> = muse::MARKUP.iter().map(|t| tok.token_id(t)).collect();
        if let Some(mut shown) = markup {
            shown.extend(muse::ATEM.iter().filter_map(|t| tok.token_id(t)));
            return Self {
                reasoning: (" to=self<|message|>", muse::EOM),
                prompt_reasoning: PromptReasoning::Disabled,
                tools: |tools, _| Box::new(MuseParser::new(tools)),
                extra_stop_tokens: tok.token_id(muse::EOT).into_iter().collect(),
                not_stop: tok.token_id(muse::EOM).into_iter().collect(),
                strict_tools: None,
                shown,
                reasoning_shown: Vec::new(),
                tools_shown: Vec::new(),
                think_tags: None,
                tool_tags: Vec::new(),
                show_tags: false,
                framed: true,
                qwen_think: false,
                think: Marks::messages(tok, muse::START, muse::MESSAGE, "to=self", muse::EOM),
                stray_close: None,
                call_marks: None,
                stop_on_close: false,
                calls_end_reasoning: false,
                coder: false,
                quirks: ToolQuirks::default(),
            };
        }
        // Mistral (NemoChonk): `[THINK]...[/THINK]` then the answer or
        // `[TOOL_CALLS]NAME[ARGS]{...}` calls, the markup control tokens.
        let markup: Option<Vec<u32>> = mistral::MARKUP.iter().map(|t| tok.token_id(t)).collect();
        if let Some(markup) = markup {
            return Self {
                reasoning: (mistral::THINK, mistral::END_THINK),
                // Earlier turns' reasoning is closed in the prompt; the model opens its own.
                prompt_reasoning: PromptReasoning::FromPrompt,
                tools: |tools, call_undeclared| {
                    Box::new(MistralParser::new(tools, call_undeclared))
                },
                extra_stop_tokens: Vec::new(),
                not_stop: Vec::new(),
                strict_tools: None,
                shown: Vec::new(),
                // MARKUP is the reasoning pair, then the tool-call pair.
                reasoning_shown: markup[..2].to_vec(),
                tools_shown: markup[2..].to_vec(),
                think_tags: None,
                tool_tags: Vec::new(),
                show_tags: false,
                framed: false,
                qwen_think: false,
                think: Marks::tags(tok, mistral::THINK, mistral::END_THINK, mistral::END_THINK),
                stray_close: tok
                    .token_id(mistral::THINK)
                    .zip(tok.token_id(mistral::END_THINK)),
                call_marks: tok.token_id(mistral::TOOL_CALLS).map(|open| (open, None)),
                stop_on_close: false,
                calls_end_reasoning: false,
                coder: false,
                quirks: ToolQuirks::default(),
            };
        }
        let gemma4 = ["<|channel>", "<channel|>", "<|tool_call>"]
            .iter()
            .all(|t| tok.token_id(t).is_some());
        // GLM (4.5 and later) writes its arguments as `<arg_key>`/`<arg_value>` pairs.
        let glm = ["<tool_call>", "<arg_key>", "<arg_value>"]
            .iter()
            .all(|t| tok.token_id(t).is_some());
        let tools: fn(&[Tool], bool) -> Box<dyn ToolParser> = if gemma4 {
            |tools, call_undeclared| Box::new(Gemma4Parser::new(tools, call_undeclared))
        } else if glm {
            |tools, call_undeclared| Box::new(GlmParser::new(tools, call_undeclared))
        } else {
            |tools, call_undeclared| Box::new(Qwen3CoderParser::new(tools, call_undeclared))
        };
        let (reasoning, prompt_reasoning) = if gemma4 {
            // Gemma 4 opens its own thought channel; even a template with thinking off
            // closes an empty channel before generation starts. After a tool response with
            // thinking on, the template opens the channel itself.
            (
                ("<|channel>thought", "<channel|>"),
                PromptReasoning::OpenAtEnd,
            )
        } else {
            (
                ("<think>", "</think>"),
                if tok.token_id("<think>").is_some() {
                    PromptReasoning::FromPrompt
                } else {
                    PromptReasoning::Disabled
                },
            )
        };
        // Discover each end-of-generation token independently, as before, even when a
        // vocabulary lacks the full set of reasoning/tool markers. Gemma 4's tool-response
        // opener and GLM's `<|observation|>` (the turn of the tool's results, which ends a
        // reply that called tools) hand control to the caller just like an end-of-turn token.
        let extra_stop_tokens = [
            "<|im_end|>",
            "<|endoftext|>",
            "<turn|>",
            "<|tool_response>",
            "<|observation|>",
        ]
        .into_iter()
        .filter_map(|t| tok.token_id(t))
        .collect();
        // Strict tools constrain the Qwen3-Coder format only.
        let strict_tools = if gemma4 || glm {
            None
        } else {
            tok.token_id("<tool_call>")
                .zip(tok.token_id("</tool_call>"))
        };
        // The close of a thinking budget, as the templates write a closed reasoning: Qwen's
        // `<think>\n...\n</think>\n\n`, GLM's `<think>...</think>`.
        let think = if gemma4 {
            Marks::channel(tok, "<|channel>", "thought", "<channel|>")
        } else if glm {
            Marks::tags(tok, "<think>", "</think>", "</think>")
        } else {
            Marks::tags(tok, "<think>", "</think>", "\n</think>\n\n")
        };
        let call = if gemma4 {
            ("<|tool_call>", "<tool_call|>")
        } else {
            ("<tool_call>", "</tool_call>")
        };
        Self {
            reasoning,
            prompt_reasoning,
            tools,
            extra_stop_tokens,
            not_stop: Vec::new(),
            strict_tools,
            shown: Vec::new(),
            reasoning_shown: Vec::new(),
            tools_shown: Vec::new(),
            think_tags: (reasoning.0 == "<think>")
                .then(|| tok.token_id("<think>").zip(tok.token_id("</think>")))
                .flatten(),
            tool_tags: ["<tool_call>", "</tool_call>"]
                .into_iter()
                .filter_map(|t| tok.token_id(t))
                .collect(),
            framed: false,
            stray_close: think.as_ref().map(Marks::open_close),
            call_marks: tok
                .token_id(call.0)
                .map(|open| (open, tok.token_id(call.1))),
            think,
            qwen_think: false,
            show_tags: false,
            stop_on_close: false,
            calls_end_reasoning: !gemma4 && !glm && reasoning.0 == "<think>",
            coder: !gemma4 && !glm,
            quirks: ToolQuirks::default(),
        }
    }

    /// The model's tool-call quirks ([`ToolQuirks::for_model`]): they change the Qwen3-Coder
    /// parser only; other formats and models without quirks parse as before.
    pub(super) fn with_tool_quirks(mut self, quirks: ToolQuirks) -> Self {
        self.quirks = quirks;
        self
    }

    /// The model's tool-call quirks ([`Self::with_tool_quirks`]).
    pub(super) fn tool_quirks(&self) -> ToolQuirks {
        self.quirks
    }

    /// `--stop-on-reasoning-close`: `on` ends a reply on a reasoning close with no reasoning
    /// open ([`Self::reasoning_stop`]).
    pub(super) fn with_reasoning_stop(mut self, on: bool) -> Self {
        self.stop_on_close = on;
        self
    }

    /// The reasoning's open and close tokens a reply follows to end on a stray close, when
    /// `--stop-on-reasoning-close` is on and this format has one ([`super::reasoning_stop`]).
    pub(super) fn reasoning_stop(&self) -> Option<(u32, u32)> {
        self.stray_close.filter(|_| self.stop_on_close)
    }

    /// The tokens that open and close a tool call in this format, where a stray close can end a
    /// reply ([`super::reasoning_stop`]).
    pub(super) fn call_marks(&self) -> Option<CallMarks> {
        self.call_marks
    }

    /// The markers a thinking budget follows in this format, if it has them.
    pub(super) fn think_marks(&self) -> Option<&Marks> {
        self.think.as_ref()
    }

    /// The format for a model of architecture `arch` (`general.architecture`): a Qwen model's
    /// `<think>` format trims a reply's leading whitespace after a closed think block
    /// ([`Self::trims_content`]).
    pub(super) fn for_arch(mut self, arch: Option<&str>) -> Self {
        self.qwen_think = arch.is_some_and(|a| QWEN_ARCHS.contains(&a))
            && self.reasoning.0 == "<think>"
            && matches!(self.prompt_reasoning, PromptReasoning::FromPrompt)
            && !self.framed;
        self.show_tags = arch.is_some_and(|a| TAG_ARCHS.contains(&a));
        self
    }

    /// Whether the reply to `prompt` (the rendered chat) has its content's leading whitespace
    /// trimmed, as llama.cpp's chat parser does: a Qwen model's reply right after a think block
    /// the template closed (thinking off), which starts with the model's ` word` token.
    /// Reasoning is never trimmed, nor another model's reply.
    pub(super) fn trims_content(&self, prompt: &str) -> bool {
        self.qwen_think && prompt.trim_end().ends_with(self.reasoning.1)
    }

    /// Control tokens the detokenizer prints for a reply with a reasoning parser (`reasoning`)
    /// and a tool parser (`tools`): the format's markup, the `<think>` tags for the reasoning
    /// parser (only where they open or close the reasoning, [`Self::think_tags`]) and the
    /// `<tool_call>` tags for the tool parser. Tags of a parser that does not run stay hidden.
    pub(super) fn shown_for(&self, reasoning: bool, tools: bool) -> Vec<u32> {
        let mut shown = self.shown.clone();
        if reasoning {
            shown.extend_from_slice(&self.reasoning_shown);
            if let Some((open, close)) = self.think_tags() {
                shown.extend([open, close]);
            }
        }
        if tools {
            shown.extend_from_slice(&self.tools_shown);
            if self.show_tags {
                shown.extend_from_slice(&self.tool_tags);
            }
        }
        shown
    }

    /// The `<think>` and `</think>` tokens, when this format has them: a reply with a reasoning
    /// parser prints a control-token one only where it opens or closes the reasoning, so a
    /// stray one stays hidden as before ([`super::stream::TextSpec::think_tags`]).
    pub(super) fn think_tags(&self) -> Option<(u32, u32)> {
        self.think_tags.filter(|_| self.show_tags)
    }

    /// Whether the tool parser runs on every reply, tools or not (it also takes out the
    /// reply's framing).
    pub(super) fn framed(&self) -> bool {
        self.framed
    }

    /// The tokens that open and close a tool call, when strict tools are enforced for this
    /// vocabulary.
    pub(super) fn strict_tools(&self) -> Option<(u32, u32)> {
        self.strict_tools
    }

    /// Whether the reply to `prompt` (the rendered chat) may open its reasoning itself: the
    /// prompt neither opened it nor closed it right before the reply (thinking off).
    pub(super) fn may_think(&self, prompt: &str) -> bool {
        self.prompt_reasoning(prompt) == Some(false)
            && !prompt.trim_end().ends_with(self.reasoning.1)
    }

    pub(super) fn prompt_reasoning(&self, text: &str) -> Option<bool> {
        match self.prompt_reasoning {
            PromptReasoning::Disabled => None,
            PromptReasoning::OpenAtEnd => Some(text.trim_end().ends_with(self.reasoning.0)),
            PromptReasoning::FromPrompt => Some(
                match (text.rfind(self.reasoning.0), text.rfind(self.reasoning.1)) {
                    (Some(open), Some(close)) => open > close,
                    (Some(_), None) => true,
                    _ => false,
                },
            ),
        }
    }

    /// The reply's reasoning parser; `tools`: the request's tools (none with a response
    /// format), so tool calls that end a reply in its open reasoning end the reasoning
    /// (Qwen3-Coder formats only); `call_undeclared` as for [`Self::tool_parser`].
    pub(super) fn reasoning_parser(
        &self,
        inside: bool,
        tools: &[Tool],
        call_undeclared: bool,
    ) -> ReasoningParser {
        let parser = ReasoningParser::new(self.reasoning.0, self.reasoning.1, inside);
        if tools.is_empty() || !self.calls_end_reasoning {
            return parser;
        }
        let parser = parser.with_calls("<tool_call>", "</tool_call>");
        if !self.quirks.lenient {
            return parser;
        }
        // Fara1.5 ([`ToolQuirks`]): its bare and unclosed calls end the reasoning too, when
        // its own tool parser gets something out of them: a call, or the answer of a call to
        // a function it made up (the reply's text then). A trial run: its warnings are not
        // logged (the real parser logs them).
        let tools = tools.to_vec();
        let reads = CallCheck(Arc::new(move |text: &str| {
            tracing::dispatcher::with_default(&tracing::Dispatch::none(), || {
                let mut p = Qwen3CoderParser::lenient(&tools, call_undeclared);
                let mut events = p.push(text);
                events.extend(p.finish());
                p.had_calls() || !events.is_empty()
            })
        }));
        parser.with_lenient_calls("<function=", "</function>", reads)
    }

    /// The reply's parser for `tools`; `call_undeclared` is `--undeclared-tool-calls call`.
    pub(super) fn tool_parser(&self, tools: &[Tool], call_undeclared: bool) -> Box<dyn ToolParser> {
        if self.coder && self.quirks.lenient {
            return Box::new(Qwen3CoderParser::lenient(tools, call_undeclared));
        }
        (self.tools)(tools, call_undeclared)
    }

    pub(super) fn stop_tokens(&self, tok: &Tokenizer) -> Vec<u32> {
        [tok.eos_id(), tok.eot_id()]
            .into_iter()
            .flatten()
            .chain(self.extra_stop_tokens.iter().copied())
            .filter(|t| !self.not_stop.contains(t))
            .collect()
    }
}

#[cfg(test)]
mod tests;
