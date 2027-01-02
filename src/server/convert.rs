//! Wire requests -> [`GenerateRequest`], including validation shared by all front ends.

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use tokio_util::sync::CancellationToken;

use agent_items::{ToolBlock, ToolPlace};
use tool_block::Native;

use super::AppState;
use super::config::DeferredTools;
use super::error::ApiError;
use super::steering::SteeringDefault;
use crate::api::{anthropic, openai};
use crate::engine::queue::Scheduling;
use crate::engine::sampling_defaults::SamplingDefaults;
use crate::engine::{
    BUDGET_KWARG, CONTROL_VECTOR_KWARG, EFFORT_FALLBACK_KWARG, EFFORT_KWARG, GenerateRequest,
    ImageInput, MAX_LOGPROBS, MAX_PROMPT_LOGPROBS_LAST, MAX_PROMPT_LOGPROBS_TOP, Message,
    OFF_KWARG, Prompt, PromptLogprobs, REST_OF_CONTEXT, Role, SamplingParams, ToolCall,
};

mod tool_choice;

pub(super) use tool_choice::requires_call;

/// The penalty parameters of a request; `None` keeps the engine default.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Penalties {
    pub presence: Option<f32>,
    pub frequency: Option<f32>,
    pub repetition: Option<f32>,
}

/// Range checks for sampling parameters, OpenAI's limits.
pub fn validate_sampling(
    temperature: Option<f32>,
    top_p: Option<f32>,
    min_p: Option<f32>,
    n: Option<u32>,
    penalties: Penalties,
) -> Result<(), ApiError> {
    if let Some(t) = temperature
        && !(0.0..=2.0).contains(&t)
    {
        return Err(ApiError::invalid_param(
            "temperature",
            format!("temperature must be between 0 and 2, got {t}"),
        ));
    }
    if let Some(p) = top_p
        && !(p > 0.0 && p <= 1.0)
    {
        return Err(ApiError::invalid_param(
            "top_p",
            format!("top_p must be in (0, 1], got {p}"),
        ));
    }
    if let Some(p) = min_p
        && !(0.0..=1.0).contains(&p)
    {
        return Err(ApiError::invalid_param(
            "min_p",
            format!("min_p must be between 0 and 1, got {p}"),
        ));
    }
    if let Some(p) = penalties.presence
        && !(-2.0..=2.0).contains(&p)
    {
        return Err(ApiError::invalid_param(
            "presence_penalty",
            format!("presence_penalty must be between -2 and 2, got {p}"),
        ));
    }
    if let Some(p) = penalties.frequency
        && !(-2.0..=2.0).contains(&p)
    {
        return Err(ApiError::invalid_param(
            "frequency_penalty",
            format!("frequency_penalty must be between -2 and 2, got {p}"),
        ));
    }
    if let Some(p) = penalties.repetition
        && !(p.is_finite() && p > 0.0)
    {
        return Err(ApiError::invalid_param(
            "repetition_penalty",
            format!("repetition_penalty must be greater than 0, got {p}"),
        ));
    }
    if let Some(n) = n
        && n != 1
    {
        return Err(ApiError::invalid_param("n", "only n=1 is supported"));
    }
    Ok(())
}

/// The request's sampling fields over the model's defaults `d`.
#[allow(clippy::too_many_arguments)]
fn sampling(
    d: &SamplingDefaults,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    min_p: Option<f32>,
    seed: Option<u64>,
    penalties: Penalties,
    logprobs: Option<u32>,
) -> SamplingParams {
    SamplingParams {
        temperature: temperature.unwrap_or(d.temperature.value),
        top_p: top_p.unwrap_or(d.top_p.value),
        top_k: top_k.unwrap_or(d.top_k.value),
        min_p: min_p.unwrap_or(d.min_p.value),
        seed,
        presence_penalty: penalties.presence.unwrap_or(d.presence_penalty.value),
        frequency_penalty: penalties.frequency.unwrap_or(d.frequency_penalty.value),
        repetition_penalty: penalties.repetition.unwrap_or(d.repetition_penalty.value),
        logprobs,
        prompt_logprobs: None,
    }
}

fn penalties(presence: Option<f32>, frequency: Option<f32>, repetition: Option<f32>) -> Penalties {
    Penalties {
        presence,
        frequency,
        repetition,
    }
}

fn max_tokens(value: Option<u32>, default: u32, param: &str) -> Result<u32, ApiError> {
    match value {
        Some(0) => Err(ApiError::invalid_param(
            param,
            format!("{param} must be at least 1"),
        )),
        Some(v) => Ok(v),
        None => Ok(default),
    }
}

/// `min_tokens` (vLLM extension): off by default, at most the effective `max_tokens`,
/// which the request calls `max_param`.
fn min_tokens(value: Option<u32>, max: u32, max_param: &str) -> Result<u32, ApiError> {
    match value {
        Some(n) if n > max => Err(ApiError::invalid_param(
            "min_tokens",
            format!("min_tokens must be at most {max_param} ({max}), got {n}"),
        )),
        Some(n) => Ok(n),
        None => Ok(0),
    }
}

/// Largest decoded image accepted, per image.
const MAX_IMAGE_BYTES: usize = 20 * 1024 * 1024;

/// Largest number of images in one request, across all messages.
const MAX_IMAGES: usize = 16;

/// Image mime types the server accepts.
const IMAGE_MIMES: [&str; 6] = [
    "image/png",
    "image/jpeg",
    "image/webp",
    "image/gif",
    "image/heic",
    "image/heif",
];

/// Decodes a `data:<mime>;base64,<data>` URL. Remote URLs are rejected outright: the server
/// never fetches.
fn image_from_data_url(param: &str, url: &str) -> Result<ImageInput, ApiError> {
    if url.starts_with("http://") || url.starts_with("https://") {
        return Err(ApiError::invalid_param(
            param,
            "remote image URLs are not supported; send a data: URL",
        ));
    }
    let (mime, data) = url
        .strip_prefix("data:")
        .and_then(|rest| rest.split_once(";base64,"))
        .ok_or_else(|| ApiError::invalid_param(param, "images must be sent as data: URLs"))?;
    decode_image(param, mime, data)
}

/// Checks the mime type and decodes the base64 payload of one image.
fn decode_image(param: &str, mime: &str, data: &str) -> Result<ImageInput, ApiError> {
    if !IMAGE_MIMES.contains(&mime) {
        return Err(ApiError::invalid_param(
            param,
            format!("unsupported image type {mime}"),
        ));
    }
    let bytes = BASE64
        .decode(data)
        .map_err(|_| ApiError::invalid_param(param, "invalid base64 image data"))?;
    if bytes.len() > MAX_IMAGE_BYTES {
        return Err(ApiError::invalid_param(param, "image too large"));
    }
    Ok(ImageInput {
        bytes,
        mime: mime.to_string(),
    })
}

/// Anthropic image block source: only base64 sources are accepted; a `url` source would make
/// the server fetch, which it never does.
fn anthropic_image(param: &str, source: &serde_json::Value) -> Result<ImageInput, ApiError> {
    let field = |name: &str| source.get(name).and_then(|v| v.as_str());
    match field("type") {
        Some("base64") => {}
        Some("url") => {
            return Err(ApiError::invalid_param(
                param,
                "remote image URLs are not supported; send a data: URL",
            ));
        }
        Some(other) => {
            return Err(ApiError::invalid_param(
                param,
                format!("image source type `{other}` is not supported; expected `base64`"),
            ));
        }
        None => {
            return Err(ApiError::invalid_param(
                param,
                "image source requires a `type`",
            ));
        }
    }
    decode_image(
        param,
        field("media_type").unwrap_or(""),
        field("data").unwrap_or(""),
    )
}

/// OpenAI chat `image_url`: an object with a `url` field, or the URL as a plain string.
fn openai_image_url(param: &str, value: &serde_json::Value) -> Result<ImageInput, ApiError> {
    let url = match value {
        serde_json::Value::String(s) => s.as_str(),
        serde_json::Value::Object(map) => map
            .get("url")
            .and_then(|u| u.as_str())
            .ok_or_else(|| ApiError::invalid_param(param, "image_url requires a `url`"))?,
        _ => {
            return Err(ApiError::invalid_param(
                param,
                "image_url must be an object with `url` or a URL string",
            ));
        }
    };
    image_from_data_url(param, url)
}

/// Per-request image checks, run once the messages are assembled: the total image count and,
/// when the request carries images, that the resolved model supports vision and that they do not
/// unpack too large (`--max-image-megapixels`).
fn check_images(state: &AppState, requested: &str, messages: &[Message]) -> Result<(), ApiError> {
    let total: usize = messages.iter().map(|m| m.images.len()).sum();
    if total > MAX_IMAGES {
        return Err(ApiError::invalid("too many images"));
    }
    if total == 0 {
        return Ok(());
    }
    let resolved = state.resolve_model(requested)?;
    let vision = state
        .engine
        .models()
        .iter()
        .any(|m| m.id == resolved.engine_id && m.vision);
    if !vision {
        return Err(ApiError::invalid(format!(
            "model {requested} does not accept images"
        )));
    }
    let images = messages.iter().flat_map(|m| &m.images);
    crate::vision::size::check(
        images.map(|i| i.bytes.as_slice()),
        state.config.max_image_megapixels,
    )
    .map_err(ApiError::invalid)
}

/// Where the prompt shows the tools that a search finds: `--deferred-tools`, else `default`.
fn tool_place(state: &AppState, requested: &str, default: DeferredTools) -> ToolPlace {
    let (block, native) = tool_block(state, requested);
    ToolPlace {
        deferred: state.config.deferred_tools.unwrap_or(default),
        chosen: state.config.deferred_tools.is_some(),
        block,
        native,
    }
}

/// What the model's chat template can show in the conversation, and its own text for found tools.
fn tool_block(state: &AppState, requested: &str) -> (ToolBlock, Option<Native>) {
    let Ok(resolved) = state.resolve_model(requested) else {
        return Default::default(); // refused where the request resolves its model
    };
    let models = state.engine.models();
    let model = models.iter().find(|m| m.id == resolved.engine_id);
    let Some(meta) = model.map(|m| &m.meta) else {
        return Default::default();
    };
    let block = match &meta.template_caps {
        Some(c) if c.system_after_result => ToolBlock::SystemTurn,
        _ => ToolBlock::Announced,
    };
    (block, Native::of(meta.chat_template.as_deref()))
}

pub fn chat_request(
    state: &AppState,
    req: &openai::ChatCompletionRequest,
) -> Result<GenerateRequest, ApiError> {
    validate_sampling(
        req.temperature,
        req.top_p,
        req.min_p,
        req.n,
        penalties(
            req.presence_penalty,
            req.frequency_penalty,
            req.repetition_penalty,
        ),
    )?;
    if req.messages.is_empty() {
        return Err(ApiError::invalid_param(
            "messages",
            "messages must not be empty",
        ));
    }
    let max = max_tokens(
        req.max_completion_tokens.or(req.max_tokens),
        state.config.default_max_tokens.unwrap_or(REST_OF_CONTEXT),
        "max_tokens",
    )?;
    let mut messages = Vec::with_capacity(req.messages.len());
    // As on `/v1/messages`, but a result always names what it found: no client of this endpoint
    // could send references before.
    let mut place = tool_place(state, &req.model, DeferredTools::Upfront);
    place.chosen = true;
    let mut shelf = tool_refs::chat_shelf(&req.tools, place);
    let mut first = true;
    for (i, m) in req.messages.iter().enumerate() {
        let at = messages.len();
        messages.extend(openai_message(i, m, at, &mut shelf, &mut first)?);
    }
    check_images(state, &req.model, &messages)?;
    let mut template_kwargs = req.chat_template_kwargs.clone().unwrap_or_default();
    let tools = shelf.finish(&mut template_kwargs, &mut messages);
    // The effort as sent, for the templates that read it themselves (no default here).
    if let Some(effort) = &req.reasoning_effort {
        template_kwargs.insert(
            EFFORT_KWARG.into(),
            serde_json::Value::String(effort.clone()),
        );
    }
    if let Some(budget) = req.thinking_budget_tokens {
        template_kwargs.insert(BUDGET_KWARG.into(), budget.into());
    }
    tool_choice::set(
        &mut template_kwargs,
        req.tool_choice.as_ref(),
        &tools,
        req.parallel_tool_calls,
        req.response_format.as_ref(),
    )?;
    let thinking = thinking(&mut template_kwargs, req.reasoning_effort.as_deref())?;
    Ok(GenerateRequest {
        model: state.resolve_model(&req.model)?.engine_id,
        prompt: Prompt::Chat {
            system: None,
            messages,
            tools,
        },
        sampling: sampling(
            &state.sampling_defaults(&req.model)?,
            req.temperature,
            req.top_p,
            req.top_k,
            req.min_p,
            req.seed,
            penalties(
                req.presence_penalty,
                req.frequency_penalty,
                req.repetition_penalty,
            ),
            chat_logprobs(req)?,
        ),
        max_tokens: max,
        stop: req.stop.clone().map(|s| s.into_vec()).unwrap_or_default(),
        ignore_eos: req.ignore_eos.unwrap_or(false),
        min_tokens: min_tokens(req.min_tokens, max, "max_tokens")?,
        thinking,
        response_format: super::response_format::parse(
            state,
            req.response_format.as_ref(),
            "response_format",
        )?,
        template_kwargs: steering_kwargs(&state.steering, req.control_vector, template_kwargs)?,
        cancel: CancellationToken::new(),
        scheduling: scheduling(req.priority),
    })
}

/// Whether the request asks for thinking, and marks `kwargs` when it asks for none at all.
/// `chat_template_kwargs.enable_thinking` wins over the effort.
fn thinking(
    kwargs: &mut serde_json::Map<String, serde_json::Value>,
    effort: Option<&str>,
) -> Result<Option<bool>, ApiError> {
    let (thinking, off) = match kwargs.get("enable_thinking") {
        Some(serde_json::Value::Bool(b)) => (Some(*b), !*b),
        Some(_) => {
            return Err(ApiError::invalid_param(
                "chat_template_kwargs.enable_thinking",
                "`enable_thinking` must be a boolean",
            ));
        }
        None => (
            effort.map(|e| !matches!(e, "none" | "minimal" | "off")),
            effort.is_some_and(is_off),
        ),
    };
    set_off(kwargs, off);
    // Thinking on wins: an effort of `none` would still refuse the request or close the reasoning.
    if thinking == Some(true) && effort.is_some_and(is_off) {
        kwargs.remove(EFFORT_KWARG);
    }
    Ok(thinking)
}

/// An effort that asks for no thinking at all (`minimal` asks for a little).
fn is_off(effort: &str) -> bool {
    matches!(effort, "none" | "off")
}

/// Marks a request that says no thinking for the engine ([`OFF_KWARG`]); any other, one with a
/// template variable of that name included, has no mark.
fn set_off(kwargs: &mut serde_json::Map<String, serde_json::Value>, off: bool) {
    kwargs.remove(OFF_KWARG);
    if off {
        kwargs.insert(OFF_KWARG.into(), true.into());
    }
}

/// `kwargs` with the request's `control_vector` for the engine ([`CONTROL_VECTOR_KWARG`]): only
/// the field sets it, never a template variable of that name. A request without the field gets
/// the default `/v1/control_vector` set, if any, here and nowhere later: the engine, its caches
/// and every other rank see one explicit setting that a later change cannot touch.
fn steering_kwargs(
    default: &SteeringDefault,
    ask: Option<crate::api::ControlVector>,
    mut kwargs: serde_json::Map<String, serde_json::Value>,
) -> Result<serde_json::Map<String, serde_json::Value>, ApiError> {
    kwargs.remove(CONTROL_VECTOR_KWARG);
    if let Some(ask) = ask.or_else(|| default.get()) {
        check_factor(ask)?;
        kwargs.insert(CONTROL_VECTOR_KWARG.into(), serde_json::json!(ask));
    }
    Ok(kwargs)
}

/// Refuses a factor that is no finite 32-bit float.
pub(super) fn check_factor(ask: crate::api::ControlVector) -> Result<(), ApiError> {
    match ask {
        crate::api::ControlVector::Scale(x) if !x.is_finite() => Err(ApiError::invalid_param(
            "control_vector",
            "control_vector must be true, false or a number a 32-bit float holds",
        )),
        _ => Ok(()),
    }
}

/// A request's place in the engine's queue: its `priority` (lower first, default 0). The
/// fair-share key is set by the route, which sees the caller (`super::fair_share`).
fn scheduling(priority: Option<i32>) -> Scheduling {
    Scheduling {
        priority: priority.unwrap_or(0),
        share_key: None,
    }
}

/// `logprobs` + `top_logprobs` -> `SamplingParams::logprobs`.
fn chat_logprobs(req: &openai::ChatCompletionRequest) -> Result<Option<u32>, ApiError> {
    if !req.logprobs {
        return match req.top_logprobs {
            Some(_) => Err(ApiError::invalid_param(
                "top_logprobs",
                "top_logprobs requires logprobs to be true",
            )),
            None => Ok(None),
        };
    }
    check_logprobs(req.top_logprobs.unwrap_or(0), "top_logprobs").map(Some)
}

fn completion_logprobs(req: &openai::CompletionRequest) -> Result<Option<u32>, ApiError> {
    req.logprobs
        .map(|n| check_logprobs(n, "logprobs"))
        .transpose()
}

/// `prompt_logprobs` (top alternatives per position) and `prompt_logprobs_last` (how many of the
/// prompt's last tokens are scored; [`MAX_PROMPT_LOGPROBS_LAST`] when omitted), extensions of
/// non-streaming completions.
fn prompt_logprobs(req: &openai::CompletionRequest) -> Result<Option<PromptLogprobs>, ApiError> {
    let Some(top) = req.prompt_logprobs else {
        return match req.prompt_logprobs_last {
            Some(_) => Err(ApiError::invalid_param(
                "prompt_logprobs_last",
                "prompt_logprobs_last needs prompt_logprobs",
            )),
            None => Ok(None),
        };
    };
    if top > MAX_PROMPT_LOGPROBS_TOP {
        return Err(ApiError::invalid_param(
            "prompt_logprobs",
            format!("prompt_logprobs must be between 0 and {MAX_PROMPT_LOGPROBS_TOP}, got {top}"),
        ));
    }
    let last = req.prompt_logprobs_last.unwrap_or(MAX_PROMPT_LOGPROBS_LAST);
    if !(1..=MAX_PROMPT_LOGPROBS_LAST).contains(&last) {
        return Err(ApiError::invalid_param(
            "prompt_logprobs_last",
            format!(
                "prompt_logprobs_last must be between 1 and {MAX_PROMPT_LOGPROBS_LAST}, got {last}"
            ),
        ));
    }
    if req.stream {
        return Err(ApiError::invalid_param(
            "prompt_logprobs",
            "prompt_logprobs needs a non-streaming request",
        ));
    }
    Ok(Some(PromptLogprobs { last, top }))
}

fn check_logprobs(n: u32, param: &str) -> Result<u32, ApiError> {
    if n > MAX_LOGPROBS {
        return Err(ApiError::invalid_param(
            param,
            format!("{param} must be between 0 and {MAX_LOGPROBS}, got {n}"),
        ));
    }
    Ok(n)
}

/// The message will be number `at`. `first`: nothing but system messages so far. Tools a system
/// message brings then join the prompt's tool list, and the message is left out if it has nothing
/// else.
fn openai_message(
    i: usize,
    m: &openai::ChatMessage,
    at: usize,
    shelf: &mut tool_refs::Shelf,
    first: &mut bool,
) -> Result<Option<Message>, ApiError> {
    let param = || format!("messages[{i}]");
    let role = match m.role.as_str() {
        "system" | "developer" => Role::System,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        other => {
            return Err(ApiError::invalid_param(
                &format!("messages[{i}].role"),
                format!("unknown role `{other}`"),
            ));
        }
    };
    *first &= role == Role::System;
    let mut later = Vec::new();
    if let Some(tools) = m
        .tools
        .as_ref()
        .filter(|t| role == Role::System && !t.is_null())
    {
        later = tool_refs::message_tools(&param(), tools)?;
        if *first {
            for (tool, deferred) in later.drain(..) {
                shelf.list(tool, deferred);
            }
            if m.content.is_none() {
                return Ok(None);
            }
        }
    }
    let mut images = Vec::new();
    let mut text = match role {
        Role::System => tool_refs::Parts::system(shelf, "", at),
        _ => tool_refs::Parts::result(shelf, "", at),
    };
    for (tool, deferred) in later {
        text.define(&param(), tool, deferred)?;
    }
    match &m.content {
        None => {}
        Some(openai::MessageContent::Text(t)) => text.text(t),
        Some(openai::MessageContent::Parts(parts)) => {
            for (j, p) in parts.iter().enumerate() {
                match p {
                    openai::ContentPart::Text { text: t } => text.text(t),
                    openai::ContentPart::ToolReference { name, tool_name } => {
                        let cparam = format!("messages[{i}].content[{j}]");
                        let name = name.as_ref().or(tool_name.as_ref());
                        let Some(name) = name.filter(|_| role == Role::Tool) else {
                            return Err(ApiError::invalid_param(
                                &cparam,
                                "a `tool_reference` belongs in a `tool` message and needs a `name`",
                            ));
                        };
                        text.reference(&cparam, name)?;
                    }
                    openai::ContentPart::ImageUrl { image_url } => {
                        let cparam = format!("messages[{i}].content[{j}]");
                        images.push(openai_image_url(&cparam, image_url)?);
                    }
                    _ => {
                        return Err(ApiError::invalid_param(
                            &param(),
                            "only text content is supported for now",
                        ));
                    }
                }
            }
        }
    }
    let shown = text.finish();
    Ok(Some(Message {
        role: Some(role),
        images,
        reasoning: m.reasoning_content.clone(),
        tool_calls: m
            .tool_calls
            .iter()
            .map(|c| ToolCall {
                id: c.id.clone(),
                name: c.function.name.clone(),
                arguments: c.function.arguments.clone(),
            })
            .collect(),
        tool_call_id: m.tool_call_id.clone(),
        ..shown
    }))
}

pub fn completion_request(
    state: &AppState,
    req: &openai::CompletionRequest,
) -> Result<GenerateRequest, ApiError> {
    validate_sampling(
        req.temperature,
        req.top_p,
        req.min_p,
        req.n,
        penalties(
            req.presence_penalty,
            req.frequency_penalty,
            req.repetition_penalty,
        ),
    )?;
    let prompt = match req.prompt.clone().into_vec().as_slice() {
        [one] => one.clone(),
        _ => {
            return Err(ApiError::invalid_param(
                "prompt",
                "exactly one prompt string is supported",
            ));
        }
    };
    // OpenAI's default for legacy completions.
    let max = max_tokens(req.max_tokens, 16, "max_tokens")?;
    Ok(GenerateRequest {
        model: state.resolve_model(&req.model)?.engine_id,
        prompt: Prompt::Text(prompt),
        sampling: SamplingParams {
            prompt_logprobs: prompt_logprobs(req)?,
            ..sampling(
                &state.sampling_defaults(&req.model)?,
                req.temperature,
                req.top_p,
                req.top_k,
                req.min_p,
                req.seed,
                penalties(
                    req.presence_penalty,
                    req.frequency_penalty,
                    req.repetition_penalty,
                ),
                completion_logprobs(req)?,
            )
        },
        max_tokens: max,
        stop: req.stop.clone().map(|s| s.into_vec()).unwrap_or_default(),
        ignore_eos: req.ignore_eos.unwrap_or(false),
        min_tokens: min_tokens(req.min_tokens, max, "max_tokens")?,
        thinking: None,
        response_format: super::response_format::parse(
            state,
            req.response_format.as_ref(),
            "response_format",
        )?,
        template_kwargs: steering_kwargs(&state.steering, req.control_vector, Default::default())?,
        cancel: CancellationToken::new(),
        scheduling: scheduling(req.priority),
    })
}

pub fn messages_request(
    state: &AppState,
    req: &anthropic::MessagesRequest,
) -> Result<GenerateRequest, ApiError> {
    validate_sampling(req.temperature, req.top_p, None, None, Penalties::default())?;
    if req.temperature.is_some_and(|t| t > 1.0) {
        return Err(ApiError::invalid_param(
            "temperature",
            "temperature must be between 0 and 1",
        ));
    }
    if req.messages.is_empty() {
        return Err(ApiError::invalid_param(
            "messages",
            "messages must not be empty",
        ));
    }
    let system = match &req.system {
        None => None,
        Some(anthropic::SystemPrompt::Text(t)) => Some(t.clone()),
        Some(anthropic::SystemPrompt::Blocks(blocks)) => Some(
            blocks
                .iter()
                .filter_map(|b| match b {
                    anthropic::InputBlock::Text { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n"),
        ),
    };
    let mut messages = Vec::new();
    // The request holds the deferred tools too, and clients defer them without being asked to.
    let place = tool_place(state, &req.model, DeferredTools::Upfront);
    let mut shelf = tool_refs::anthropic_shelf(req, place)?;
    for (i, m) in req.messages.iter().enumerate() {
        anthropic_message(i, m, &mut shelf, &mut messages)?;
    }
    check_images(state, &req.model, &messages)?;
    let mut template_kwargs = serde_json::Map::new();
    let tools = shelf.finish(&mut template_kwargs, &mut messages);
    // `thinking` decides; without it an effort of `none` (or `off`) is off too.
    let effort = req.output_config.as_ref().and_then(|c| c.effort.as_ref());
    let thinking = match &req.thinking {
        Some(t) => Some(t.kind != "disabled"),
        None => effort.is_some_and(|e| is_off(e)).then_some(false),
    };
    // `thinking: {type: "enabled", budget_tokens: N}`: N reasoning tokens at most.
    if let Some(anthropic::ThinkingConfig {
        kind,
        budget_tokens: Some(budget),
    }) = &req.thinking
        && kind == "enabled"
    {
        template_kwargs.insert(BUDGET_KWARG.into(), (*budget).into());
    }
    // `output_config: {"effort": ...}`, as `reasoning_effort` on chat completions.
    if let Some(effort) = effort {
        template_kwargs.insert(EFFORT_KWARG.into(), effort.as_str().into());
    }
    set_off(&mut template_kwargs, thinking == Some(false));
    let choice = req.tool_choice.as_ref();
    tool_choice::set(&mut template_kwargs, choice, &tools, None, None)?;
    Ok(GenerateRequest {
        model: state.resolve_model(&req.model)?.engine_id,
        prompt: Prompt::Chat {
            system,
            messages,
            tools,
        },
        sampling: sampling(
            &state.sampling_defaults(&req.model)?,
            req.temperature,
            req.top_p,
            req.top_k,
            None,
            None,
            Penalties::default(),
            None,
        ),
        max_tokens: max_tokens(Some(req.max_tokens), 0, "max_tokens")?,
        stop: req.stop_sequences.clone(),
        ignore_eos: false,
        min_tokens: 0,
        thinking,
        response_format: None,
        template_kwargs: steering_kwargs(&state.steering, req.control_vector, template_kwargs)?,
        cancel: CancellationToken::new(),
        scheduling: scheduling(req.priority),
    })
}

/// One Anthropic message can become several neutral ones: each `tool_result` block becomes a
/// `Role::Tool` message, placed before the user's remaining text. A `system` turn (sent by
/// Claude Code) stays one `Role::System` message at its position; only text and tool changes are
/// allowed in it.
fn anthropic_message(
    i: usize,
    m: &anthropic::InputMessage,
    shelf: &mut tool_refs::Shelf,
    out: &mut Vec<Message>,
) -> Result<(), ApiError> {
    let role = match m.role.as_str() {
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "system" => Role::System,
        other => {
            return Err(ApiError::invalid_param(
                &format!("messages[{i}].role"),
                format!("role must be `user` or `assistant`, got `{other}`"),
            ));
        }
    };
    if role == Role::System {
        let message = match &m.content {
            anthropic::InputContent::Text(t) => Message {
                content: t.clone(),
                ..Default::default()
            },
            anthropic::InputContent::Blocks(blocks) => tool_refs::system_message(
                &format!("messages[{i}].content"),
                blocks,
                shelf,
                out.len(),
            )?,
        };
        out.push(Message {
            role: Some(Role::System),
            ..message
        });
        return Ok(());
    }
    let mut msg = Message {
        role: Some(role),
        ..Default::default()
    };
    let blocks = match &m.content {
        anthropic::InputContent::Text(t) => {
            msg.content = t.clone();
            out.push(msg);
            return Ok(());
        }
        anthropic::InputContent::Blocks(b) => b,
    };
    for (j, b) in blocks.iter().enumerate() {
        match b {
            anthropic::InputBlock::Text { text } => msg.content.push_str(text),
            anthropic::InputBlock::Image { source } => {
                let cparam = format!("messages[{i}].content[{j}]");
                msg.images.push(anthropic_image(&cparam, source)?);
            }
            anthropic::InputBlock::Thinking { thinking, .. } => {
                msg.reasoning.get_or_insert_default().push_str(thinking)
            }
            anthropic::InputBlock::ToolUse { id, name, input } => msg.tool_calls.push(ToolCall {
                id: id.clone(),
                name: name.clone(),
                arguments: input.to_string(),
            }),
            anthropic::InputBlock::ToolResult {
                tool_use_id,
                content,
                is_error,
            } => {
                let mut text = match content {
                    None => String::new(),
                    Some(anthropic::ToolResultContent::Text(t)) => t.clone(),
                    Some(anthropic::ToolResultContent::Blocks(bs)) => {
                        let param = format!("messages[{i}].content[{j}].content");
                        tool_refs::result_text(&param, bs, shelf, out.len())?
                    }
                };
                if *is_error {
                    text = format!("Error: {text}");
                }
                out.push(Message {
                    role: Some(Role::Tool),
                    content: text,
                    tool_call_id: Some(tool_use_id.clone()),
                    ..Default::default()
                });
            }
            anthropic::InputBlock::Document { .. } => {
                return Err(ApiError::invalid_param(
                    &format!("messages[{i}].content"),
                    "only text content is supported for now",
                ));
            }
            anthropic::InputBlock::ToolReference { .. } => {
                return Err(ApiError::invalid_param(
                    &format!("messages[{i}].content[{j}]"),
                    "a `tool_reference` belongs in a `tool_result`'s content",
                ));
            }
            anthropic::InputBlock::ToolAddition { .. }
            | anthropic::InputBlock::ToolRemoval { .. } => {
                return Err(ApiError::invalid_param(
                    &format!("messages[{i}].content[{j}]"),
                    "`tool_addition` and `tool_removal` belong in a `system` message",
                ));
            }
            anthropic::InputBlock::RedactedThinking { .. } | anthropic::InputBlock::Unknown => {}
        }
    }
    let empty = msg.content.is_empty()
        && msg.images.is_empty()
        && msg.tool_calls.is_empty()
        && msg.reasoning.is_none();
    if !empty {
        out.push(msg);
    }
    Ok(())
}

/// Stateless Responses API request -> neutral request. `instructions` become the system prompt;
/// reasoning, assistant text and function calls that follow each other merge into one assistant
/// message, as chat templates expect.
pub fn responses_request(
    state: &AppState,
    req: &openai::ResponsesRequest,
) -> Result<GenerateRequest, ApiError> {
    use openai::{InputContent, InputItem, InputPart, ResponsesInput};

    validate_sampling(
        req.temperature,
        req.top_p,
        req.min_p,
        None,
        penalties(
            req.presence_penalty,
            req.frequency_penalty,
            req.repetition_penalty,
        ),
    )?;
    if req.previous_response_id.is_some() {
        return Err(ApiError::invalid_param(
            "previous_response_id",
            "previous_response_id is not supported: this server is stateless, send the full conversation in `input`",
        ));
    }
    if req.store == Some(true) {
        return Err(ApiError::invalid_param(
            "store",
            "store=true is not supported: this server is stateless, set `store` to false",
        ));
    }
    let items = match &req.input {
        ResponsesInput::Text(t) => {
            return responses_finish(state, req, vec![user_message(t.clone())]);
        }
        ResponsesInput::Items(items) if items.is_empty() => {
            return Err(ApiError::invalid_param("input", "input must not be empty"));
        }
        ResponsesInput::Items(items) => items,
    };

    let mut messages: Vec<Message> = Vec::new();
    let mut system: Vec<String> = req.instructions.iter().cloned().collect();
    // The assistant message being assembled from consecutive assistant-side items.
    let mut open: Option<Message> = None;
    let flush = |open: &mut Option<Message>, messages: &mut Vec<Message>| {
        if let Some(m) = open.take() {
            messages.push(m);
        }
    };
    let mut agent_items = agent_items::Reader::new(
        tool_place(state, &req.model, DeferredTools::ToolList),
        &req.tools,
    )?;
    let assistant = || Message {
        role: Some(Role::Assistant),
        ..Default::default()
    };
    for (i, item) in items.iter().enumerate() {
        let param = format!("input[{i}]");
        match item {
            InputItem::Message(m) => {
                let mut text = String::new();
                let mut images = Vec::new();
                match &m.content {
                    InputContent::Text(t) => text.push_str(t),
                    InputContent::Parts(parts) => {
                        for (j, p) in parts.iter().enumerate() {
                            match p {
                                InputPart::InputText { text: t }
                                | InputPart::OutputText { text: t } => text.push_str(t),
                                InputPart::InputImage { image_url } => {
                                    let cparam = format!("{param}.content[{j}]");
                                    images.push(image_from_data_url(&cparam, image_url)?);
                                }
                                InputPart::Unsupported => {
                                    return Err(ApiError::invalid_param(
                                        &param,
                                        "only text and image content are supported for now",
                                    ));
                                }
                            }
                        }
                    }
                }
                match m.role.as_str() {
                    "system" | "developer" => {
                        if !images.is_empty() {
                            return Err(ApiError::invalid_param(
                                &param,
                                "system messages may only contain text",
                            ));
                        }
                        flush(&mut open, &mut messages);
                        system.push(text);
                    }
                    "user" => {
                        flush(&mut open, &mut messages);
                        messages.push(Message {
                            images,
                            ..user_message(text)
                        });
                    }
                    "assistant" => {
                        let a = open.get_or_insert_with(assistant);
                        a.content.push_str(&text);
                        a.images.extend(images);
                    }
                    other => {
                        return Err(ApiError::invalid_param(
                            &format!("{param}.role"),
                            format!("unknown role `{other}`"),
                        ));
                    }
                }
            }
            InputItem::Reasoning { content, summary } => {
                let parts = if content.is_empty() { summary } else { content };
                let text: String = parts.iter().map(|p| p.text.as_str()).collect();
                if !text.is_empty() {
                    open.get_or_insert_with(assistant)
                        .reasoning
                        .get_or_insert_default()
                        .push_str(&text);
                }
            }
            InputItem::FunctionCall {
                call_id,
                namespace,
                name,
                arguments,
            } => open
                .get_or_insert_with(assistant)
                .tool_calls
                .push(ToolCall {
                    id: call_id.clone(),
                    name: agent_items::flat_name(namespace.as_deref(), name),
                    arguments: arguments.clone(),
                }),
            InputItem::FunctionCallOutput { call_id, output } => {
                flush(&mut open, &mut messages);
                let content = match output {
                    serde_json::Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                messages.push(Message {
                    role: Some(Role::Tool),
                    content,
                    tool_call_id: Some(call_id.clone()),
                    ..Default::default()
                });
            }
            InputItem::Agent(v) => {
                match agent_items.item(&param, messages.len() + usize::from(open.is_some()), v)? {
                    agent_items::Read::Nothing => {}
                    // What follows is a message of its own, but parallel calls stay together: the
                    // turn comes after their results.
                    agent_items::Read::Turn => {
                        if open.as_ref().is_some_and(|m| m.tool_calls.is_empty()) {
                            flush(&mut open, &mut messages);
                        }
                    }
                    agent_items::Read::Call(call) => {
                        open.get_or_insert_with(assistant).tool_calls.push(call)
                    }
                    agent_items::Read::Message(m) => {
                        flush(&mut open, &mut messages);
                        messages.push(m);
                    }
                }
            }
            InputItem::Unknown => {
                return Err(ApiError::invalid_param(
                    &format!("{param}.type"),
                    "unsupported input item type; supported: message, function_call, function_call_output, reasoning, agent_message, tool_search_call, tool_search_output, additional_tools, custom_tool_call, custom_tool_call_output",
                ));
            }
        }
    }
    flush(&mut open, &mut messages);
    responses_finish_with_system(state, req, system, messages, agent_items)
}

fn user_message(content: String) -> Message {
    Message {
        role: Some(Role::User),
        content,
        ..Default::default()
    }
}

fn responses_finish(
    state: &AppState,
    req: &openai::ResponsesRequest,
    messages: Vec<Message>,
) -> Result<GenerateRequest, ApiError> {
    let system = req.instructions.iter().cloned().collect();
    let agent_items = agent_items::Reader::new(
        tool_place(state, &req.model, DeferredTools::ToolList),
        &req.tools,
    )?;
    responses_finish_with_system(state, req, system, messages, agent_items)
}

/// The levels of OpenAI's `reasoning.effort`, without `none`.
const STANDARD_EFFORTS: [&str; 6] = ["minimal", "low", "medium", "high", "xhigh", "max"];

fn responses_finish_with_system(
    state: &AppState,
    req: &openai::ResponsesRequest,
    system: Vec<String>,
    mut messages: Vec<Message>,
    agent_items: agent_items::Reader,
) -> Result<GenerateRequest, ApiError> {
    let max = max_tokens(
        req.max_output_tokens,
        state.config.default_max_tokens.unwrap_or(REST_OF_CONTEXT),
        "max_output_tokens",
    )?;
    check_images(state, &req.model, &messages)?;
    let mut template_kwargs = req.chat_template_kwargs.clone().unwrap_or_default();
    if let Some(budget) = req.thinking_budget_tokens {
        template_kwargs.insert(BUDGET_KWARG.into(), budget.into());
    }
    let tools = agent_items.tools(&mut template_kwargs, &mut messages)?;
    let effort = req.reasoning.as_ref().and_then(|r| r.effort.as_deref());
    // `reasoning: {"effort": ...}`, as `reasoning_effort` on chat completions.
    if let Some(effort) = effort {
        template_kwargs.insert(EFFORT_KWARG.into(), effort.into());
        // Some clients send a level nobody chose: one of OpenAI's that the template refuses is
        // left out, any other word stays a 400.
        if STANDARD_EFFORTS.contains(&effort) {
            template_kwargs.insert(EFFORT_FALLBACK_KWARG.into(), true.into());
        }
    }
    let thinking = thinking(&mut template_kwargs, effort)?;
    // `none` has no effect here, as before.
    let choice = (req.tool_choice.as_ref()).filter(|c| tool_choice::kind(c) != Some("none"));
    if let Some(choice) = choice {
        tool_choice::check_member(choice, &agent_items::CallNames::read(req))?;
    }
    tool_choice::set(
        &mut template_kwargs,
        choice,
        &tools,
        req.parallel_tool_calls,
        req.text.as_ref().and_then(|t| t.get("format")),
    )?;
    Ok(GenerateRequest {
        model: state.resolve_model(&req.model)?.engine_id,
        prompt: Prompt::Chat {
            system: (!system.is_empty()).then(|| system.join("\n\n")),
            messages,
            tools,
        },
        sampling: sampling(
            &state.sampling_defaults(&req.model)?,
            req.temperature,
            req.top_p,
            req.top_k,
            req.min_p,
            req.seed,
            penalties(
                req.presence_penalty,
                req.frequency_penalty,
                req.repetition_penalty,
            ),
            None,
        ),
        max_tokens: max,
        stop: req.stop.clone().map(|s| s.into_vec()).unwrap_or_default(),
        ignore_eos: req.ignore_eos.unwrap_or(false),
        min_tokens: min_tokens(req.min_tokens, max, "max_output_tokens")?,
        thinking,
        response_format: super::response_format::responses(state, req.text.as_ref())?,
        template_kwargs: steering_kwargs(&state.steering, req.control_vector, template_kwargs)?,
        cancel: CancellationToken::new(),
        scheduling: scheduling(req.priority),
    })
}

pub(super) mod agent_items;
mod tool_block;
mod tool_refs;

#[cfg(test)]
mod budget_tests;
#[cfg(test)]
mod steering_tests;

#[cfg(test)]
mod sampling_tests;

#[cfg(test)]
mod responses_fields_tests;

#[cfg(test)]
mod prompt_logprobs_tests;

#[cfg(test)]
mod strict_tools_tests;
#[cfg(test)]
mod tool_choice_tests;

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use serde_json::json;

    use super::*;
    use crate::engine::mock::{MockConfig, MockEngine};

    fn state() -> AppState {
        AppState::new(Arc::new(MockEngine::new(MockConfig::default())))
    }

    fn pen(presence: Option<f32>, frequency: Option<f32>, repetition: Option<f32>) -> Penalties {
        Penalties {
            presence,
            frequency,
            repetition,
        }
    }

    /// name, expected `error.param` (`None` = accepted), [temperature, top_p, min_p], n, penalties
    type Case = (
        &'static str,
        Option<&'static str>,
        [Option<f32>; 3],
        Option<u32>,
        Penalties,
    );

    /// `None` = accepted, `Some(param)` = rejected with that `error.param`.
    #[test]
    fn validate_sampling_table() {
        let none = Penalties::default();
        let cases: Vec<Case> = vec![
            ("all unset", None, [None; 3], None, none),
            (
                "defaults",
                None,
                [Some(1.0), Some(1.0), Some(0.0)],
                Some(1),
                none,
            ),
            ("temperature 0", None, [Some(0.0), None, None], None, none),
            ("temperature 2", None, [Some(2.0), None, None], None, none),
            (
                "temperature -0.1",
                Some("temperature"),
                [Some(-0.1), None, None],
                None,
                none,
            ),
            (
                "temperature 2.1",
                Some("temperature"),
                [Some(2.1), None, None],
                None,
                none,
            ),
            (
                "temperature NaN",
                Some("temperature"),
                [Some(f32::NAN), None, None],
                None,
                none,
            ),
            ("top_p 1", None, [None, Some(1.0), None], None, none),
            (
                "top_p 0",
                Some("top_p"),
                [None, Some(0.0), None],
                None,
                none,
            ),
            (
                "top_p 1.1",
                Some("top_p"),
                [None, Some(1.1), None],
                None,
                none,
            ),
            ("min_p 0", None, [None, None, Some(0.0)], None, none),
            ("min_p 1", None, [None, None, Some(1.0)], None, none),
            (
                "min_p -0.1",
                Some("min_p"),
                [None, None, Some(-0.1)],
                None,
                none,
            ),
            (
                "min_p 1.1",
                Some("min_p"),
                [None, None, Some(1.1)],
                None,
                none,
            ),
            ("n 1", None, [None; 3], Some(1), none),
            ("n 2", Some("n"), [None; 3], Some(2), none),
            ("n 0", Some("n"), [None; 3], Some(0), none),
            (
                "presence -2",
                None,
                [None; 3],
                None,
                pen(Some(-2.0), None, None),
            ),
            (
                "presence 2",
                None,
                [None; 3],
                None,
                pen(Some(2.0), None, None),
            ),
            (
                "presence 2.1",
                Some("presence_penalty"),
                [None; 3],
                None,
                pen(Some(2.1), None, None),
            ),
            (
                "presence -2.1",
                Some("presence_penalty"),
                [None; 3],
                None,
                pen(Some(-2.1), None, None),
            ),
            (
                "presence NaN",
                Some("presence_penalty"),
                [None; 3],
                None,
                pen(Some(f32::NAN), None, None),
            ),
            (
                "frequency -2",
                None,
                [None; 3],
                None,
                pen(None, Some(-2.0), None),
            ),
            (
                "frequency 2",
                None,
                [None; 3],
                None,
                pen(None, Some(2.0), None),
            ),
            (
                "frequency 2.1",
                Some("frequency_penalty"),
                [None; 3],
                None,
                pen(None, Some(2.1), None),
            ),
            (
                "frequency -2.1",
                Some("frequency_penalty"),
                [None; 3],
                None,
                pen(None, Some(-2.1), None),
            ),
            (
                "frequency NaN",
                Some("frequency_penalty"),
                [None; 3],
                None,
                pen(None, Some(f32::NAN), None),
            ),
            (
                "repetition 1",
                None,
                [None; 3],
                None,
                pen(None, None, Some(1.0)),
            ),
            (
                "repetition 5",
                None,
                [None; 3],
                None,
                pen(None, None, Some(5.0)),
            ),
            (
                "repetition tiny",
                None,
                [None; 3],
                None,
                pen(None, None, Some(f32::MIN_POSITIVE)),
            ),
            (
                "repetition 0",
                Some("repetition_penalty"),
                [None; 3],
                None,
                pen(None, None, Some(0.0)),
            ),
            (
                "repetition -1",
                Some("repetition_penalty"),
                [None; 3],
                None,
                pen(None, None, Some(-1.0)),
            ),
            (
                "repetition inf",
                Some("repetition_penalty"),
                [None; 3],
                None,
                pen(None, None, Some(f32::INFINITY)),
            ),
            (
                "repetition NaN",
                Some("repetition_penalty"),
                [None; 3],
                None,
                pen(None, None, Some(f32::NAN)),
            ),
        ];
        for (name, want, [t, p, m], n, penalties) in cases {
            let got = validate_sampling(t, p, m, n, penalties);
            match (want, got) {
                (None, Ok(())) => {}
                (Some(param), Err(e)) => {
                    assert_eq!(e.param.as_deref(), Some(param), "{name}");
                    assert_eq!(
                        e.kind,
                        super::super::error::ErrorKind::InvalidRequest,
                        "{name}"
                    );
                }
                (want, got) => panic!("{name}: want {want:?}, got {got:?}"),
            }
        }
    }

    #[tokio::test]
    async fn chat_request_carries_penalties() {
        let req: openai::ChatCompletionRequest = serde_json::from_value(json!({
            "model": "mock",
            "messages": [{"role": "user", "content": "hi"}],
            "presence_penalty": 0.5,
            "frequency_penalty": -1.5,
            "repetition_penalty": 1.25,
        }))
        .unwrap();
        let s = chat_request(&state(), &req).unwrap().sampling;
        assert_eq!(
            (
                s.presence_penalty,
                s.frequency_penalty,
                s.repetition_penalty
            ),
            (0.5, -1.5, 1.25)
        );
    }

    #[tokio::test]
    async fn completion_request_carries_penalties() {
        let req: openai::CompletionRequest = serde_json::from_value(json!({
            "model": "mock",
            "prompt": "hi",
            "presence_penalty": 2.0,
            "frequency_penalty": 0.25,
            "repetition_penalty": 0.5,
        }))
        .unwrap();
        let s = completion_request(&state(), &req).unwrap().sampling;
        assert_eq!(
            (
                s.presence_penalty,
                s.frequency_penalty,
                s.repetition_penalty
            ),
            (2.0, 0.25, 0.5)
        );
    }

    #[tokio::test]
    async fn penalties_default_when_absent() {
        let req: openai::ChatCompletionRequest = serde_json::from_value(json!({
            "model": "mock",
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .unwrap();
        let s = chat_request(&state(), &req).unwrap().sampling;
        assert_eq!(s, SamplingParams::default());
        assert_eq!(
            (
                s.presence_penalty,
                s.frequency_penalty,
                s.repetition_penalty
            ),
            (0.0, 0.0, 1.0)
        );
    }

    fn chat_with(extra: serde_json::Value) -> Result<GenerateRequest, ApiError> {
        let mut v = json!({"model": "mock", "messages": [{"role": "user", "content": "hi"}]});
        v.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let req: openai::ChatCompletionRequest = serde_json::from_value(v).unwrap();
        chat_request(&state(), &req)
    }

    #[tokio::test]
    async fn enable_thinking_beats_reasoning_effort() {
        let r = chat_with(json!({
            "reasoning_effort": "high",
            "chat_template_kwargs": {"enable_thinking": false, "x": 1},
        }))
        .unwrap();
        assert_eq!(r.thinking, Some(false));
        assert_eq!(r.template_kwargs["x"], 1);
        let r = chat_with(json!({
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": true},
        }))
        .unwrap();
        assert_eq!(r.thinking, Some(true));
        assert!(!r.template_kwargs.contains_key(EFFORT_KWARG));
    }

    #[tokio::test]
    async fn thinking_falls_back_to_effort_then_none() {
        let r = chat_with(json!({
            "reasoning_effort": "high",
            "chat_template_kwargs": {"other": "a"},
        }))
        .unwrap();
        assert_eq!(r.thinking, Some(true));
        assert_eq!(r.template_kwargs[crate::engine::EFFORT_KWARG], "high");
        assert!(chat_with(json!({})).unwrap().thinking.is_none());
        assert!(chat_with(json!({})).unwrap().template_kwargs.is_empty());
    }

    #[tokio::test]
    async fn non_bool_enable_thinking_is_rejected() {
        let e = chat_with(json!({"chat_template_kwargs": {"enable_thinking": "no"}}))
            .err()
            .unwrap();
        assert_eq!(
            e.param.as_deref(),
            Some("chat_template_kwargs.enable_thinking")
        );
    }

    fn messages_with(v: serde_json::Value) -> Result<GenerateRequest, ApiError> {
        let req: anthropic::MessagesRequest = serde_json::from_value(v).unwrap();
        messages_request(&state(), &req)
    }

    #[tokio::test]
    async fn output_config_effort_is_the_effort() {
        let base = json!({"model": "mock", "max_tokens": 10, "messages": [{"role": "user", "content": "a"}]});
        let mut v = base.clone();
        v["output_config"] = json!({"effort": "xhigh"});
        let r = messages_with(v).unwrap();
        assert_eq!(r.template_kwargs[crate::engine::EFFORT_KWARG], "xhigh");
        assert!(r.thinking.is_none());
        assert!(messages_with(base).unwrap().template_kwargs.is_empty());
    }

    #[tokio::test]
    async fn inline_system_turn_keeps_its_position() {
        let r = messages_with(json!({
            "model": "mock",
            "max_tokens": 100,
            "system": "top level",
            "messages": [
                {"role": "user", "content": "a"},
                {"role": "system", "content": [
                    {"type": "text", "text": "one"},
                    {"type": "text", "text": "two"},
                ]},
                {"role": "user", "content": "b"},
            ],
        }))
        .unwrap();
        let Prompt::Chat {
            system, messages, ..
        } = &r.prompt
        else {
            panic!("expected a chat prompt");
        };
        assert_eq!(system.as_deref(), Some("top level"));
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[1].role, Some(Role::System));
        assert_eq!(messages[1].content, "one\ntwo");
    }

    #[tokio::test]
    async fn inline_system_turn_rejects_non_text_blocks() {
        let e = messages_with(json!({
            "model": "mock",
            "max_tokens": 100,
            "messages": [
                {"role": "user", "content": "a"},
                {"role": "system", "content": [
                    {"type": "text", "text": "ok"},
                    {"type": "image", "source": {}},
                ]},
            ],
        }))
        .err()
        .unwrap();
        assert_eq!(e.param.as_deref(), Some("messages[1].content"));
        assert_eq!(
            e.message,
            "system messages may only contain text, tool_addition and tool_removal"
        );
    }

    #[tokio::test]
    async fn unknown_anthropic_role_still_rejected() {
        let e = messages_with(json!({
            "model": "mock",
            "max_tokens": 100,
            "messages": [{"role": "tool", "content": "x"}],
        }))
        .err()
        .unwrap();
        assert_eq!(e.param.as_deref(), Some("messages[0].role"));
    }

    #[tokio::test]
    async fn vllm_extras_map_to_the_engine_request() {
        let r = chat_with(json!({"ignore_eos": true, "min_tokens": 8, "max_tokens": 40})).unwrap();
        assert!(r.ignore_eos);
        assert_eq!(r.min_tokens, 8);
        let r = chat_with(json!({})).unwrap();
        assert!(!r.ignore_eos);
        assert_eq!(r.min_tokens, 0);
    }

    #[tokio::test]
    async fn min_tokens_above_max_tokens_is_rejected() {
        let e = chat_with(json!({"min_tokens": 41, "max_tokens": 40}))
            .err()
            .unwrap();
        assert_eq!(e.param.as_deref(), Some("min_tokens"));
        // The effective `max_tokens` is `max_completion_tokens` when both are set.
        let e = chat_with(json!({
            "min_tokens": 11,
            "max_tokens": 100,
            "max_completion_tokens": 10,
        }))
        .err()
        .unwrap();
        assert_eq!(e.param.as_deref(), Some("min_tokens"));
        // Equal is fine.
        chat_with(json!({"min_tokens": 40, "max_tokens": 40})).unwrap();
    }

    #[tokio::test]
    async fn completion_vllm_extras() {
        let req: openai::CompletionRequest = serde_json::from_value(json!({
            "model": "mock", "prompt": "hi", "ignore_eos": true, "min_tokens": 16,
        }))
        .unwrap();
        let r = completion_request(&state(), &req).unwrap();
        assert!(r.ignore_eos);
        // The legacy-completions default of 16 is the effective maximum.
        assert_eq!(r.min_tokens, 16);
        let req: openai::CompletionRequest = serde_json::from_value(json!({
            "model": "mock", "prompt": "hi", "min_tokens": 17,
        }))
        .unwrap();
        let e = completion_request(&state(), &req).err().unwrap();
        assert_eq!(e.param.as_deref(), Some("min_tokens"));
    }
}
