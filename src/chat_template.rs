//! Chat template rendering: turns a conversation into the model's prompt text with the Jinja
//! template stored in the GGUF (`tokenizer.chat_template`), the way HF transformers'
//! `apply_chat_template(..., tokenize=False)` does.
//!
//! HF compiles templates in a sandboxed Jinja environment with `trim_blocks` and `lstrip_blocks`,
//! a `raise_exception` function, a `strftime_now` function and a `tojson` filter that keeps
//! non-ASCII text and uses Python's default separators. This module reproduces those with
//! minijinja plus its Python-method compatibility layer (`str.startswith`, `split`, ...).

use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Kwargs, Serde, ValueKind};
use minijinja::{Environment, Error, ErrorKind, State, Value};
use serde_json::Map;

use crate::engine::{Message, Role, Tool};

pub mod caps;
mod client_text;

use client_text::Place;
pub use client_text::{Markup, Rendered};

const TEMPLATE_NAME: &str = "chat_template";
const RESERVED: [&str; 6] = [
    "messages",
    "tools",
    "documents",
    "add_generation_prompt",
    "bos_token",
    "eos_token",
];

#[derive(Debug, thiserror::Error)]
pub enum ChatTemplateError {
    /// The template source does not compile.
    #[error("invalid chat template: {0}")]
    Compile(String),
    /// Rendering failed, including `raise_exception(...)` calls made by the template.
    #[error("chat template error: {0}")]
    Render(String),
    /// A message cannot be mapped to the HF message shape.
    #[error("invalid message: {0}")]
    Message(String),
}

/// A compiled chat template.
pub struct ChatTemplate {
    env: Environment<'static>,
    bos: String,
    eos: String,
    markup: Markup,
}

impl std::fmt::Debug for ChatTemplate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatTemplate")
            .field("bos", &self.bos)
            .field("eos", &self.eos)
            .finish_non_exhaustive()
    }
}

impl ChatTemplate {
    /// Compiles `source`. `bos` and `eos` are the token texts exposed to the template as
    /// `bos_token` and `eos_token` (empty if the model has none).
    pub fn new(source: &str, bos: &str, eos: &str) -> Result<Self, ChatTemplateError> {
        let mut env = Environment::new();
        env.set_syntax(
            SyntaxConfig::builder()
                .trim_blocks(true)
                .lstrip_blocks(true)
                .build()
                .map_err(|e| ChatTemplateError::Compile(e.to_string()))?,
        );
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", raise_exception);
        env.add_function("strftime_now", strftime_now);
        env.add_filter("tojson", |v: Value, k: Kwargs| tojson(v, k, false));
        env.add_filter("int", int_filter);
        env.add_test("iterable", is_iterable);
        env.add_template_owned(TEMPLATE_NAME, generation_blocks(source))
            .map_err(|e| ChatTemplateError::Compile(format!("{e:#}")))?;
        Ok(Self {
            env,
            bos: bos.to_owned(),
            eos: eos.to_owned(),
            markup: Markup::default(),
        })
    }

    /// The tokens only the template may write: [`Self::render_chat`] says where the client's
    /// text spells one.
    pub fn with_markup(mut self, markup: Markup) -> Self {
        self.markup = markup;
        // Marks may not move a string or change how it is written.
        self.env
            .add_filter("tojson", |v: Value, k: Kwargs| tojson(v, k, true));
        self.env.add_filter("sort", sort);
        self.env.add_filter("dictsort", dictsort);
        self
    }

    /// Whether the template may write the current date into the prompt (`strftime_now`): the same
    /// request then has another prompt, and another greedy text, on another day.
    pub fn reads_date(&self) -> bool {
        self.env
            .get_template(TEMPLATE_NAME)
            .is_ok_and(|t| t.undeclared_variables(false).contains("strftime_now"))
    }

    /// Renders the conversation. `system`, if set, becomes a leading system message. `kwargs`
    /// are extra template variables such as `enable_thinking`; the built-in variables
    /// (`messages`, `tools`, `add_generation_prompt`, `bos_token`, `eos_token`) win over them.
    pub fn render(
        &self,
        system: Option<&str>,
        messages: &[Message],
        tools: &[Tool],
        add_generation_prompt: bool,
        kwargs: &Map<String, serde_json::Value>,
    ) -> Result<String, ChatTemplateError> {
        self.render_chat(system, messages, tools, add_generation_prompt, kwargs)
            .map(|r| r.text)
    }

    /// [`Self::render`], and where in the text the client spelled a token of the template's
    /// ([`Self::with_markup`]), which [`encode_chat_text`] reads as text.
    ///
    /// [`encode_chat_text`]: crate::tokenizer::Tokenizer::encode_chat_text
    pub fn render_chat(
        &self,
        system: Option<&str>,
        messages: &[Message],
        tools: &[Tool],
        add_generation_prompt: bool,
        kwargs: &Map<String, serde_json::Value>,
    ) -> Result<Rendered, ChatTemplateError> {
        let markup = &self.markup;
        let mut hf_messages = Vec::with_capacity(messages.len() + 1);
        if let Some(system) = system {
            let system = markup.mark(system, Place::System);
            hf_messages.push(Value::from_pairs([
                ("role", "system"),
                ("content", system.as_ref()),
            ]));
        }
        for m in messages {
            hf_messages.push(hf_message(m, markup)?);
        }
        let hf_tools = if tools.is_empty() {
            Value::from(())
        } else {
            tools.iter().map(|t| hf_tool(t, markup)).collect()
        };
        let kwargs = (kwargs.iter())
            .map(|(k, v)| (k.clone(), markup.mark_json(v)))
            .collect();
        self.render_values(
            Value::from(hf_messages),
            hf_tools,
            add_generation_prompt,
            &kwargs,
        )
        .map(|text| markup.unmark(text))
    }

    /// Where the latest user message's text starts in `text`, the render of the same arguments
    /// with the generation prompt: the template renders the conversation again with another text
    /// in that message, and the two agree up to there (or less far, where the template looks at
    /// the message earlier). `None` without a user message, or if that does not render.
    pub fn message_start(
        &self,
        text: &str,
        system: Option<&str>,
        messages: &[Message],
        tools: &[Tool],
        kwargs: &Map<String, serde_json::Value>,
    ) -> Option<usize> {
        let last = (messages.iter()).rposition(|m| m.role == Some(Role::User))?;
        // Another first character, past what a template may trim, in either case.
        let other = match (messages[last].content.trim_start()).starts_with(['x', 'X']) {
            true => "y",
            false => "x",
        };
        let mut messages = messages.to_vec();
        messages[last].content = other.into();
        let probe = self.render(system, &messages, tools, true, kwargs).ok()?;
        let same = text.bytes().zip(probe.bytes()).take_while(|(a, b)| a == b);
        let mut at = same.count();
        while !text.is_char_boundary(at) {
            at -= 1;
        }
        Some(at)
    }

    /// Renders HF-shaped `messages` and `tools` given as JSON as they are (no mapping from our
    /// [`Message`]), with the generation prompt: the capability probes ([`caps`]) send the
    /// same conversations llama.cpp's do.
    pub fn render_json(
        &self,
        messages: &serde_json::Value,
        tools: &serde_json::Value,
        kwargs: &Map<String, serde_json::Value>,
    ) -> Result<String, ChatTemplateError> {
        self.render_values(
            Value::from(Serde(messages)),
            Value::from(Serde(tools)),
            true,
            kwargs,
        )
    }

    fn render_values(
        &self,
        hf_messages: Value,
        hf_tools: Value,
        add_generation_prompt: bool,
        kwargs: &Map<String, serde_json::Value>,
    ) -> Result<String, ChatTemplateError> {
        let mut ctx: Vec<(String, Value)> = kwargs
            .iter()
            .map(|(k, v)| (k.clone(), Value::from(Serde(v))))
            .collect();
        ctx.retain(|(k, _)| !RESERVED.contains(&k.as_str()));
        ctx.extend([
            ("messages".to_owned(), hf_messages),
            ("tools".to_owned(), hf_tools),
            ("documents".to_owned(), Value::from(())),
            (
                "add_generation_prompt".to_owned(),
                Value::from(add_generation_prompt),
            ),
            ("bos_token".to_owned(), Value::from(self.bos.as_str())),
            ("eos_token".to_owned(), Value::from(self.eos.as_str())),
        ]);

        let render_err = |e: Error| ChatTemplateError::Render(format!("{e:#}"));
        let template = self.env.get_template(TEMPLATE_NAME).map_err(render_err)?;
        template.render(Value::from_pairs(ctx)).map_err(render_err)
    }
}

/// `source` with HF's `{% generation %}` ... `{% endgeneration %}` blocks (transformers'
/// `AssistantTracker` extension, which only marks the assistant's tokens for
/// `return_assistant_tokens_mask` and renders its body unchanged) as `{% if true %}` ...
/// `{% endif %}`, whitespace control kept. Inkling-2's template wraps assistant turns in one.
/// Literal text is left alone: `{% raw %}` blocks, `{# #}` comments and `{{ }}` expressions
/// are matched first and copied through unchanged.
fn generation_blocks(source: &str) -> String {
    if !source.contains("generation") {
        return source.to_owned();
    }
    let re = fancy_regex::Regex::new(
        r"(?s)(?P<lit>\{%[-+]?\s*raw\s*[-+]?%\}.*?\{%[-+]?\s*endraw\s*[-+]?%\}|\{#.*?#\}|\{\{.*?\}\})|\{%(?P<l>[-+]?)\s*(?P<end>end)?generation\s*(?P<r>[-+]?)%\}",
    )
    .unwrap();
    re.replace_all(source, |c: &fancy_regex::Captures| {
        if let Some(lit) = c.name("lit") {
            return lit.as_str().to_owned();
        }
        let tag = if c.name("end").is_some() {
            "endif"
        } else {
            "if true"
        };
        format!("{{%{} {tag} {}%}}", &c["l"], &c["r"])
    })
    .into_owned()
}

/// Our `Message` as the dict HF templates expect. Keys are kept in HF's insertion order (the
/// minijinja `preserve_order` feature), which matters when a template dumps a dict with `tojson`.
fn hf_message(m: &Message, markup: &Markup) -> Result<Value, ChatTemplateError> {
    let role = match m.role {
        Some(Role::System) => "system",
        Some(Role::User) => "user",
        Some(Role::Assistant) => "assistant",
        Some(Role::Tool) => "tool",
        None => return Err(ChatTemplateError::Message("message has no role".into())),
    };
    // A message with images is HF's list of content parts: the images first (in model order,
    // as [`Message::images`] says), then the text. Vision templates (Qwen3.5's) render each
    // image part as its placeholder, e.g. `<|vision_start|><|image_pad|><|vision_end|>`.
    let place = match m.role {
        // Tool definitions, protected like those in the tool list.
        Some(Role::System) if m.shows_tools => Place::Other,
        Some(Role::System) => Place::System,
        Some(Role::User) => Place::User,
        Some(Role::Assistant) => Place::Reply,
        _ => Place::Other,
    };
    let text = markup.mark(&m.content, place);
    let mark = |s: &str| Value::from(markup.mark(s, Place::Other).as_ref());
    let content: Value = if m.images.is_empty() {
        text.as_ref().into()
    } else {
        let mut parts: Vec<Value> = m
            .images
            .iter()
            .map(|_| Value::from_pairs([("type", "image")]))
            .collect();
        if !m.content.is_empty() {
            parts.push(Value::from_pairs([
                ("type", "text"),
                ("text", text.as_ref()),
            ]));
        }
        parts.into()
    };
    let mut d: Vec<(&str, Value)> = vec![("role", role.into()), ("content", content)];
    if let Some(reasoning) = &m.reasoning {
        d.push(("reasoning_content", mark(reasoning)));
    }
    if !m.tool_calls.is_empty() {
        let calls: Vec<Value> = m
            .tool_calls
            .iter()
            .map(|c| {
                // Templates iterate over the arguments, so they must be an object. Arguments
                // that are not valid JSON are passed through as the raw string.
                let arguments = if c.arguments.trim().is_empty() {
                    Value::from_pairs(Vec::<(&str, Value)>::new())
                } else {
                    match serde_json::from_str::<serde_json::Value>(&c.arguments) {
                        Ok(v) => Value::from(Serde(markup.mark_json(&v))),
                        Err(_) => mark(&c.arguments),
                    }
                };
                Value::from_pairs([
                    ("id", mark(&c.id)),
                    ("type", Value::from("function")),
                    (
                        "function",
                        Value::from_pairs([("name", mark(&c.name)), ("arguments", arguments)]),
                    ),
                ])
            })
            .collect();
        d.push(("tool_calls", calls.into()));
    }
    if let Some(id) = &m.tool_call_id {
        d.push(("tool_call_id", mark(id)));
    }
    Ok(Value::from_pairs(d))
}

/// A tool in the OpenAI shape that HF templates take.
fn hf_tool(t: &Tool, markup: &Markup) -> Value {
    let mark = |s: &str| Value::from(markup.mark(s, Place::Other).as_ref());
    let mut f: Vec<(&str, Value)> = vec![("name", mark(&t.name))];
    if let Some(description) = &t.description {
        f.push(("description", mark(description)));
    }
    f.push((
        "parameters",
        Value::from(Serde(markup.mark_json(&t.parameters))),
    ));
    Value::from_pairs([
        ("type", Value::from("function")),
        ("function", Value::from_pairs(f)),
    ])
}

/// A tool's definition on one line, as the templates that list JSON definitions write it.
pub(crate) fn tool_json(t: &Tool) -> String {
    let mut f = serde_json::json!({"name": t.name});
    if let Some(description) = &t.description {
        f["description"] = description.as_str().into();
    }
    f["parameters"] = t.parameters.clone();
    let none = Kwargs::from_iter(std::iter::empty::<(&str, Value)>());
    let json = tojson(Value::from(Serde(f)), none, false).expect("a tool definition serializes");
    json.to_string()
}

/// Jinja2's `iterable` test: `none` (what HF passes as `tools` when there are none) is not
/// iterable. minijinja's own test iterates `none` as empty, so templates that guard with
/// `tools is iterable and tools | length > 0` (Nemotron-H's) would then fail on `length`.
fn is_iterable(v: Value) -> bool {
    !v.is_none() && !v.is_undefined() && v.try_iter().is_ok()
}

/// Jinja2's `int`: a value that does not convert gives the default, 0 unless one is passed
/// (minijinja's raises without one), and strings may have spaces around the number, as for
/// Python's `int()`. DeepSeek-V4.1-Flash's template checks `reasoning_effort` with
/// `(x | int | string) == x` and raises its own message when that is false.
fn int_filter(
    state: &State,
    value: &Value,
    default: Option<Value>,
    base: Option<u32>,
    kwargs: Kwargs,
) -> Result<Value, Error> {
    let default = match default {
        Some(d) => d,
        None => kwargs
            .get::<Option<Value>>("default")?
            .unwrap_or(Value::from(0)),
    };
    let trimmed = value.as_str().map(|s| Value::from(s.trim()));
    let value = trimmed.as_ref().unwrap_or(value);
    minijinja::filters::int(state, value, Some(default), base, kwargs)
}

fn raise_exception(message: String) -> Result<Value, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, message))
}

/// `strftime_now(format)`: the current time in UTC (HF uses local time).
fn strftime_now(state: &State, format: String) -> Result<String, Error> {
    let kwargs = Kwargs::from_iter([("format", Value::from(format))]);
    minijinja_contrib::filters::datetimeformat(state, minijinja_contrib::globals::now(), kwargs)
}

/// HF's `tojson`: `json.dumps(x, ensure_ascii=False, indent=None, sort_keys=False)`, i.e.
/// `", "` and `": "` separators, no HTML escaping, and no `safe` marking beyond what Python does.
/// With `marks`, the strings may have a client text's marks in them.
fn tojson(value: Value, kwargs: Kwargs, marks: bool) -> Result<Value, Error> {
    let indent: Option<usize> = match kwargs.get::<Option<Value>>("indent")? {
        None => None,
        Some(v) if v.is_none() => None,
        Some(v) => Some(usize::try_from(v).map_err(|_| {
            Error::new(
                ErrorKind::InvalidOperation,
                "tojson: indent must be a non-negative integer",
            )
        })?),
    };
    let ensure_ascii = kwargs.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false);
    let sort_keys = kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
    // Python's `separators=(item, key)` (Inkling-2's template dumps compact JSON); the
    // defaults are `", "` and `": "`, or `","` and `": "` with an indent.
    let mut separators = None;
    if let Some(sep) = kwargs
        .get::<Option<Value>>("separators")?
        .filter(|v| !v.is_none())
    {
        let bad = || {
            Error::new(
                ErrorKind::InvalidOperation,
                "tojson: separators must be a pair of strings",
            )
        };
        let parts: Vec<String> = sep
            .try_iter()
            .map_err(|_| bad())?
            .map(|v| v.as_str().map(str::to_string).ok_or_else(bad))
            .collect::<Result<_, _>>()?;
        let [item, key] = <[String; 2]>::try_from(parts).map_err(|_| bad())?;
        separators = Some(SpacedFormatter { item, key });
    }
    kwargs.assert_all_used()?;

    let ser_err = |e: serde_json::Error| {
        Error::new(
            ErrorKind::InvalidOperation,
            format!("cannot serialize to JSON: {e}"),
        )
    };
    // Serialize the minijinja value directly: going through `serde_json::Value` would sort keys.
    let json = if sort_keys {
        let mut json = serde_json::to_value(&value).map_err(ser_err)?;
        sort_json_keys(&mut json, marks);
        Value::from(Serde(json))
    } else {
        value
    };
    let mut out = Vec::new();
    let result = match indent {
        Some(n) => {
            let pad = vec![b' '; n];
            let pretty = serde_json::ser::PrettyFormatter::with_indent(&pad);
            match separators {
                None => {
                    let mut ser = serde_json::Serializer::with_formatter(
                        &mut out,
                        PyFormatter {
                            ensure_ascii,
                            marks,
                            inner: pretty,
                        },
                    );
                    serde::Serialize::serialize(&json, &mut ser)
                }
                Some(sep) => {
                    let mut ser = serde_json::Serializer::with_formatter(
                        &mut out,
                        PyFormatter {
                            ensure_ascii,
                            marks,
                            inner: IndentFormatter { pretty, sep },
                        },
                    );
                    serde::Serialize::serialize(&json, &mut ser)
                }
            }
        }
        None => {
            let mut ser = serde_json::Serializer::with_formatter(
                &mut out,
                PyFormatter {
                    ensure_ascii,
                    marks,
                    inner: separators.unwrap_or_default(),
                },
            );
            serde::Serialize::serialize(&json, &mut ser)
        }
    };
    result.map_err(|e| {
        Error::new(
            ErrorKind::InvalidOperation,
            format!("cannot serialize to JSON: {e}"),
        )
    })?;
    let text = String::from_utf8(out).map_err(|e| {
        Error::new(
            ErrorKind::InvalidOperation,
            format!("cannot serialize to JSON: {e}"),
        )
    })?;
    // Python's tojson in HF output is plain text, not HTML-escaped.
    Ok(Value::from_safe_string(text))
}

/// minijinja's `sort`, blind to the marks in a client's strings.
fn sort(state: &State, value: Value, kwargs: Kwargs) -> Result<Value, Error> {
    let value = match value.kind() {
        // Maybe good for one pass only.
        ValueKind::Iterable => value.try_iter()?.collect(),
        _ => value,
    };
    if !matches!(value.kind(), ValueKind::Seq | ValueKind::Map) || !marked(&value) {
        return minijinja::filters::sort(state, value, kwargs);
    }
    // Each item goes behind its text at "0", where its attributes are then.
    let by = kwargs.get::<Option<&str>>("attribute")?.map(|attribute| {
        let paths = attribute.split(',').map(|path| match path {
            "" => String::new(),
            path => format!("0.{}", path.trim()),
        });
        paths.collect::<Vec<_>>().join(",")
    });
    let items = value.try_iter()?.map(|v| (v.clone(), v)).collect();
    sort_by_text(state, items, by.as_deref().unwrap_or("0"), &kwargs)
}

/// minijinja's `dictsort`, blind to the marks in a client's keys and values.
fn dictsort(state: &State, value: Value, kwargs: Kwargs) -> Result<Value, Error> {
    if value.kind() != ValueKind::Map || !marked(&value) {
        return minijinja::filters::dictsort(&value, kwargs);
    }
    let by_value = kwargs.get::<Option<&str>>("by")? == Some("value");
    let pairs = (value.try_iter()?)
        .map(|k| {
            let v = value.get_item(&k)?;
            let pair = Value::from((k.clone(), v.clone()));
            Ok((if by_value { v } else { k }, pair))
        })
        .collect::<Result<_, Error>>()?;
    sort_by_text(state, pairs, "0", &kwargs)
}

/// Whether a string in `v` has a mark, keys too.
fn marked(v: &Value) -> bool {
    match v.kind() {
        ValueKind::String => (v.as_str()).is_some_and(|s| s.contains(client_text::is_mark)),
        ValueKind::Seq => v
            .try_iter()
            .is_ok_and(|mut items| items.any(|v| marked(&v))),
        ValueKind::Map => (v.try_iter()).is_ok_and(|mut keys| {
            keys.any(|k| marked(&k) || v.get_item(&k).is_ok_and(|v| marked(&v)))
        }),
        _ => false,
    }
}

/// `v` without the marks in its strings.
fn unmarked(v: &Value) -> Result<Value, Error> {
    if !marked(v) {
        return Ok(v.clone());
    }
    if let Some(s) = v.as_str() {
        return Ok(client_text::without_marks(s).into());
    }
    if v.kind() == ValueKind::Seq {
        let items: Vec<Value> = v
            .try_iter()?
            .map(|v| unmarked(&v))
            .collect::<Result<_, _>>()?;
        return Ok(items.into());
    }
    let pairs = v
        .try_iter()?
        .map(|k| Ok((unmarked(&k)?, unmarked(&v.get_item(&k)?)?)));
    Ok(Value::from_pairs(
        pairs.collect::<Result<Vec<(Value, Value)>, Error>>()?,
    ))
}

/// The second of each pair, in the order `by` gives the pairs once the first has no marks.
fn sort_by_text(
    state: &State,
    pairs: Vec<(Value, Value)>,
    by: &str,
    kwargs: &Kwargs,
) -> Result<Value, Error> {
    let keyed: Vec<Value> = (pairs.into_iter())
        .map(|(key, item)| Ok(Value::from(vec![unmarked(&key)?, item])))
        .collect::<Result<_, Error>>()?;
    let mut args: Vec<(&str, Value)> = vec![("attribute", by.into())];
    for name in ["case_sensitive", "reverse"] {
        if let Some(v) = kwargs.get::<Option<bool>>(name)? {
            args.push((name, v.into()));
        }
    }
    kwargs.assert_all_used()?;
    let sorted = minijinja::filters::sort(state, keyed.into(), Kwargs::from_iter(args))?;
    let items = sorted.try_iter()?.map(|v| v.get_item_by_index(1));
    Ok(Value::from(items.collect::<Result<Vec<_>, _>>()?))
}

fn sort_json_keys(v: &mut serde_json::Value, marks: bool) {
    match v {
        serde_json::Value::Object(map) => {
            let mut entries: Vec<_> = std::mem::take(map).into_iter().collect();
            if marks {
                entries.sort_by_cached_key(|(k, _)| client_text::without_marks(k).into_owned());
            } else {
                entries.sort_by(|a, b| a.0.cmp(&b.0));
            }
            for (_, child) in &mut entries {
                sort_json_keys(child, marks);
            }
            map.extend(entries);
        }
        serde_json::Value::Array(items) => items.iter_mut().for_each(|v| sort_json_keys(v, marks)),
        _ => {}
    }
}

/// One-line output with Python's item and key separators (default `", "` / `": "`).
struct SpacedFormatter {
    item: String,
    key: String,
}

impl Default for SpacedFormatter {
    fn default() -> Self {
        Self {
            item: ", ".into(),
            key: ": ".into(),
        }
    }
}

impl serde_json::ser::Formatter for SpacedFormatter {
    fn begin_array_value<W: ?Sized + std::io::Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            w.write_all(self.item.as_bytes())
        }
    }
    fn begin_object_key<W: ?Sized + std::io::Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            w.write_all(self.item.as_bytes())
        }
    }
    fn begin_object_value<W: ?Sized + std::io::Write>(&mut self, w: &mut W) -> std::io::Result<()> {
        w.write_all(self.key.as_bytes())
    }
}

/// Indented output with custom separators: Python writes the item separator, then the newline
/// and indent (`PrettyFormatter`'s first-value path), and the key separator as given.
struct IndentFormatter<'a> {
    pretty: serde_json::ser::PrettyFormatter<'a>,
    sep: SpacedFormatter,
}

impl serde_json::ser::Formatter for IndentFormatter<'_> {
    fn begin_array<W: ?Sized + std::io::Write>(&mut self, w: &mut W) -> std::io::Result<()> {
        self.pretty.begin_array(w)
    }
    fn end_array<W: ?Sized + std::io::Write>(&mut self, w: &mut W) -> std::io::Result<()> {
        self.pretty.end_array(w)
    }
    fn begin_array_value<W: ?Sized + std::io::Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if !first {
            w.write_all(self.sep.item.as_bytes())?;
        }
        self.pretty.begin_array_value(w, true)
    }
    fn end_array_value<W: ?Sized + std::io::Write>(&mut self, w: &mut W) -> std::io::Result<()> {
        self.pretty.end_array_value(w)
    }
    fn begin_object<W: ?Sized + std::io::Write>(&mut self, w: &mut W) -> std::io::Result<()> {
        self.pretty.begin_object(w)
    }
    fn end_object<W: ?Sized + std::io::Write>(&mut self, w: &mut W) -> std::io::Result<()> {
        self.pretty.end_object(w)
    }
    fn begin_object_key<W: ?Sized + std::io::Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if !first {
            w.write_all(self.sep.item.as_bytes())?;
        }
        self.pretty.begin_object_key(w, true)
    }
    fn begin_object_value<W: ?Sized + std::io::Write>(&mut self, w: &mut W) -> std::io::Result<()> {
        w.write_all(self.sep.key.as_bytes())
    }
    fn end_object_value<W: ?Sized + std::io::Write>(&mut self, w: &mut W) -> std::io::Result<()> {
        self.pretty.end_object_value(w)
    }
}

/// Wraps a layout formatter and optionally escapes non-ASCII text as Python's `ensure_ascii`.
struct PyFormatter<F> {
    ensure_ascii: bool,
    /// The text may have marks, taken out of the render again: they stay as they are.
    marks: bool,
    inner: F,
}

macro_rules! forward {
    ($($name:ident($($arg:ident: $ty:ty),*);)*) => {$(
        fn $name<W: ?Sized + std::io::Write>(&mut self, w: &mut W $(, $arg: $ty)*) -> std::io::Result<()> {
            self.inner.$name(w $(, $arg)*)
        }
    )*};
}

impl<F: serde_json::ser::Formatter> serde_json::ser::Formatter for PyFormatter<F> {
    forward! {
        begin_array(); end_array(); begin_array_value(first: bool); end_array_value();
        begin_object(); end_object(); begin_object_key(first: bool); end_object_key();
        begin_object_value(); end_object_value();
    }

    fn write_string_fragment<W: ?Sized + std::io::Write>(
        &mut self,
        w: &mut W,
        fragment: &str,
    ) -> std::io::Result<()> {
        if !self.ensure_ascii || fragment.is_ascii() {
            return w.write_all(fragment.as_bytes());
        }
        let mut buf = [0u16; 2];
        let mut chars = fragment.chars();
        while let Some(mut ch) = chars.next() {
            if self.marks && client_text::is_mark(ch) {
                let own = (ch == client_text::ESCAPE).then(|| chars.next()).flatten();
                let Some(own) = own else {
                    write!(w, "{ch}")?;
                    continue;
                };
                ch = own;
            }
            if ch.is_ascii() {
                w.write_all(&[ch as u8])?;
            } else {
                for unit in ch.encode_utf16(&mut buf) {
                    write!(w, "\\u{unit:04x}")?;
                }
            }
        }
        Ok(())
    }
}
