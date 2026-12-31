//! What agents send `/v1/responses` beyond plain functions (#1505): `agent_message` items,
//! `namespace` tools, and tool search run by the client (`tool_search`, `tool_search_call`,
//! `tool_search_output`).
//!
//! A tool with `defer_loading` is in neither the prompt, the tool-call parser nor the grammar
//! until a search result brings it in. From then on it can be called, but the prompt shows it
//! where the result is ([`ToolBlock`]) and not in the tool list: chat formats put that list at
//! the start, so a tool added there loses the whole conversation's prefix cache
//! (`--deferred-tools tool-list` shows it in both, and `upfront` doesn't wait for a search).
//!
//! These shapes are read strictly: a field that isn't known is a 400, not ignored.

use std::collections::{HashMap, HashSet, VecDeque};

use serde_json::{Map, Value, json};

use super::{ApiError, image_from_data_url, user_message};
use crate::api::openai::{InputItem, ResponsesInput, ResponsesRequest};
use crate::chat_template::tool_json;
use crate::engine::{LOADED_TOOLS_KWARG, Message, Role, Tool, ToolCall};
use crate::server::config::DeferredTools;

/// The function the model calls to search.
pub(crate) const TOOL_SEARCH: &str = "tool_search";

/// The namespace that stands for none: Codex files plain functions under it in search results.
const NO_NAMESPACE: &str = "functions";

const SEARCH_DESCRIPTION: &str = "Search for tools that are not loaded yet. The matching tools \
     are returned with their parameters and can be called from then on.";

fn bad(param: &str, message: impl Into<String>) -> ApiError {
    ApiError::invalid_param(param, message)
}

/// `v` as an object whose fields are all `known` ones (a null counts as absent).
fn object<'a>(
    param: &str,
    v: &'a Value,
    known: &[&str],
) -> Result<&'a Map<String, Value>, ApiError> {
    let o = (v.as_object()).ok_or_else(|| bad(param, "expected an object"))?;
    match (o.iter()).find(|(k, v)| !v.is_null() && !known.contains(&k.as_str())) {
        Some((k, _)) => Err(bad(&format!("{param}.{k}"), format!("unknown field `{k}`"))),
        None => Ok(o),
    }
}

/// A field that is absent, null or a string.
fn text<'a>(
    param: &str,
    o: &'a Map<String, Value>,
    key: &str,
) -> Result<Option<&'a str>, ApiError> {
    match o.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s)),
        Some(_) => Err(bad(
            &format!("{param}.{key}"),
            format!("`{key}` must be a string"),
        )),
    }
}

/// A string field that must be there and say something.
fn required<'a>(param: &str, o: &'a Map<String, Value>, key: &str) -> Result<&'a str, ApiError> {
    text(param, o, key)?
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| bad(&format!("{param}.{key}"), format!("`{key}` is required")))
}

fn list<'a>(param: &str, o: &'a Map<String, Value>, key: &str) -> Result<&'a [Value], ApiError> {
    (o.get(key).and_then(Value::as_array).map(Vec::as_slice))
        .ok_or_else(|| bad(&format!("{param}.{key}"), format!("`{key}` must be a list")))
}

/// The one name a tool has in the prompt, the parser and the grammar.
pub(super) fn flat_name(namespace: Option<&str>, name: &str) -> String {
    match real_namespace(namespace) {
        Some(ns) => format!("{ns}__{name}"),
        None => name.to_string(),
    }
}

/// `namespace`, unless it is one that stands for none.
pub(super) fn real_namespace(namespace: Option<&str>) -> Option<&str> {
    namespace.filter(|ns| !ns.is_empty() && *ns != NO_NAMESPACE)
}

/// What a flat name stands for.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Origin {
    Function,
    Member { namespace: String, name: String },
    Search,
}

/// A tool as the request gives it.
struct Entry {
    param: String,
    tool: Tool,
    origin: Origin,
    deferred: bool,
}

/// One item, read.
pub(super) enum Read {
    /// A message of its own.
    Message(Message),
    /// A call of the assistant's.
    Call(ToolCall),
}

/// Reads a request's agent items in order, and collects the tools its searches found.
pub(super) struct Reader {
    shows: Found,
    /// The request's `tools`.
    declared: Vec<Entry>,
    /// Searches without a result so far.
    waiting: VecDeque<String>,
    /// Ids made up for searches that came without one.
    made: usize,
    found: Vec<Entry>,
}

impl Reader {
    pub(super) fn new(place: ToolPlace, tools: &[Value]) -> Result<Self, ApiError> {
        let mut declared = read_declared(tools, place.chosen)?;
        if place.upfront() {
            declared.iter_mut().for_each(|e| e.deferred = false);
        }
        Ok(Self {
            shows: Found::new(place),
            declared,
            waiting: VecDeque::new(),
            made: 0,
            found: Vec::new(),
        })
    }

    /// Reads the item `v`. A message it makes will be message `at`.
    pub(super) fn item(&mut self, param: &str, at: usize, v: &Value) -> Result<Read, ApiError> {
        match v.get("type").and_then(Value::as_str) {
            Some("agent_message") => agent_message(param, v).map(Read::Message),
            Some("tool_search_call") => self.search_call(param, v).map(Read::Call),
            _ => self.search_output(param, at, v).map(Read::Message),
        }
    }

    fn search_call(&mut self, param: &str, v: &Value) -> Result<ToolCall, ApiError> {
        let o = search_item(param, v, "arguments")?;
        let arguments = match o.get("arguments") {
            None | Some(Value::Null) => "{}".to_string(),
            Some(v @ Value::Object(_)) => v.to_string(),
            // Arguments the model wrote that were not JSON, as this server returned them.
            Some(Value::String(s)) => s.clone(),
            Some(_) => {
                let param = format!("{param}.arguments");
                return Err(bad(&param, "`arguments` must be an object"));
            }
        };
        let id = match text(param, o, "call_id")? {
            Some(id) => id.to_string(),
            None => {
                self.made += 1;
                format!("call_search_{}", self.made)
            }
        };
        self.waiting.push_back(id.clone());
        Ok(ToolCall {
            id,
            name: TOOL_SEARCH.into(),
            arguments,
        })
    }

    fn search_output(&mut self, param: &str, at: usize, v: &Value) -> Result<Message, ApiError> {
        let o = search_item(param, v, "tools")?;
        let id = match text(param, o, "call_id")? {
            Some(id) => {
                self.waiting.retain(|w| w != id);
                id.to_string()
            }
            None => self.waiting.pop_front().ok_or_else(|| {
                let param = format!("{param}.call_id");
                bad(
                    &param,
                    "no `tool_search_call` before this output is waiting for one",
                )
            })?,
        };
        let mut found = Vec::new();
        for (j, t) in list(param, o, "tools")?.iter().enumerate() {
            let param = format!("{param}.tools[{j}]");
            match t.get("type").and_then(Value::as_str) {
                Some("function") => found.push(function(&param, t, None)?),
                Some("namespace") => namespace(&param, t, &mut found)?,
                _ => {
                    return Err(bad(
                        &param,
                        "a search can only find tools of type `function` or `namespace`",
                    ));
                }
            }
        }
        // A tool the prompt lists keeps the definition it has there, in the result too: the model
        // reads the one that the parser and the grammar go by.
        let mut all_listed = true;
        for e in &mut found {
            let listed = |d: &&Entry| !d.deferred && d.tool.name == e.tool.name;
            match self.declared.iter().find(listed) {
                Some(d) => e.tool = d.tool.clone(),
                None => all_listed = false,
            }
        }
        let tools = found.iter().map(|e| e.tool.clone()).collect();
        let content = self.shows.text(at, tools, all_listed);
        self.found.extend(found);
        Ok(Message {
            role: Some(Role::Tool),
            content,
            tool_call_id: Some(id),
            ..Default::default()
        })
    }

    /// The tools the model can call: the request's declared ones that aren't deferred, then
    /// those its searches found, in that order. Where the conversation shows the found ones,
    /// `kwargs` keeps them out of the prompt's tool list and `messages` get the turns.
    pub(super) fn tools(
        self,
        kwargs: &mut Map<String, Value>,
        messages: &mut Vec<Message>,
    ) -> Result<Vec<Tool>, ApiError> {
        let place = self.shows.place;
        self.shows.add_turns(messages);
        let declared = self.declared;
        let mut origins: HashMap<String, Origin> = HashMap::new();
        for e in declared.iter().chain(&self.found) {
            let origin = origins
                .entry(e.tool.name.clone())
                .or_insert_with(|| e.origin.clone());
            if *origin != e.origin {
                let name = &e.tool.name;
                return Err(bad(
                    &e.param,
                    format!("two different tools are called `{name}`"),
                ));
            }
        }
        if let Some(e) = declared.iter().find(|e| e.deferred)
            && !declared.iter().any(|e| e.origin == Origin::Search)
        {
            return Err(bad(
                &format!("{}.defer_loading", e.param),
                "a tool with `defer_loading` needs a tool of type `tool_search` in `tools`",
            ));
        }
        let mut tools: Vec<Tool> = (declared.into_iter())
            .filter(|e| !e.deferred)
            .map(|e| e.tool)
            .collect();
        let shown: HashSet<String> = tools.iter().map(|t| t.name.clone()).collect();
        let first = tools.len();
        let mut at: HashMap<String, usize> = HashMap::new();
        for Entry { tool, .. } in self.found {
            if shown.contains(&tool.name) {
                continue;
            }
            // Found again: the later definition is the one the model saw last.
            match at.get(&tool.name) {
                Some(&i) => tools[i] = tool,
                None => {
                    at.insert(tool.name.clone(), tools.len());
                    tools.push(tool);
                }
            }
        }
        set_loaded(kwargs, place, &tools[first..]);
        Ok(tools)
    }
}

/// Lists `loaded` in `kwargs`, if there are any and the prompt's tool list is not to have them.
pub(super) fn set_loaded(kwargs: &mut Map<String, Value>, place: ToolPlace, loaded: &[Tool]) {
    kwargs.remove(LOADED_TOOLS_KWARG); // the client's own `chat_template_kwargs` don't hide tools
    if !loaded.is_empty() && place.deferred == DeferredTools::Chat {
        let names: Vec<&str> = loaded.iter().map(|t| t.name.as_str()).collect();
        kwargs.insert(LOADED_TOOLS_KWARG.into(), names.into());
    }
}

/// Where the prompt shows a request's deferred tools.
#[derive(Debug, Clone, Copy)]
pub(super) struct ToolPlace {
    /// `--deferred-tools`: when they are in the prompt's tool list.
    pub(super) deferred: DeferredTools,
    /// Whether the server was started with that option. Without it, `tool_reference` blocks add
    /// no text, and `defer_loading` is ignored where no `tool_search` tool is (as before #1505).
    pub(super) chosen: bool,
    /// Where the conversation shows the ones a search found.
    pub(super) block: ToolBlock,
}

impl ToolPlace {
    /// Whether the tool list has every tool of the request from the start.
    pub(super) fn upfront(self) -> bool {
        self.deferred == DeferredTools::Upfront
    }
}

/// Where the conversation has the definitions of the tools a search found.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum ToolBlock {
    /// In a system turn after the result, which only names them. In the result itself,
    /// Qwen4-35B-A3B mostly took them for data and called another tool.
    SystemTurn,
    /// In the result, after a line that says they can be called now: for templates that take no
    /// system turn there.
    #[default]
    Announced,
    /// In the result, the bare definitions: what GLM-5.3's own template writes for a tool that
    /// loads later.
    Bare,
}

/// `tools` as most templates list them: OpenAI's tool objects, one a line.
fn listing<'a>(tools: impl IntoIterator<Item = &'a Tool>) -> String {
    let line = |t: &Tool| {
        let json = tool_json(t);
        format!("{{\"type\": \"function\", \"function\": {json}}}\n")
    };
    let lines: String = tools.into_iter().map(line).collect();
    format!("<tools>\n{lines}</tools>")
}

fn names<'a>(tools: impl IntoIterator<Item = &'a Tool>) -> String {
    let names: Vec<&str> = tools.into_iter().map(|t| t.name.as_str()).collect();
    names.join(", ")
}

/// Shows the model the tools that searches found.
pub(super) struct Found {
    place: ToolPlace,
    /// For [`ToolBlock::SystemTurn`]: a result's place among the messages, and its tools.
    turns: Vec<(usize, Vec<Tool>)>,
}

impl Found {
    pub(super) fn new(place: ToolPlace) -> Self {
        Self {
            place,
            turns: Vec::new(),
        }
    }

    pub(super) fn upfront(&self) -> bool {
        self.place.upfront()
    }

    /// Whether `--deferred-tools` was given ([`ToolPlace::chosen`]).
    pub(super) fn chosen(&self) -> bool {
        self.place.chosen
    }

    /// The text that stands for the found `tools` in the result, which is message `at`.
    /// `all_listed`: the request holds each of them, not deferred ([`ToolPlace::upfront`]).
    pub(super) fn text(&mut self, at: usize, tools: Vec<Tool>, all_listed: bool) -> String {
        if tools.is_empty() {
            return "No tools found.".into();
        }
        if self.upfront() && all_listed {
            return format!("Found and loaded: {}", names(&tools));
        }
        match self.place.block {
            ToolBlock::Announced => {
                let list = listing(&tools);
                format!("These tools are loaded now. Call them like the ones above:\n{list}")
            }
            ToolBlock::Bare => {
                let lines: String = tools.iter().map(|t| tool_json(t) + "\n").collect();
                format!("<tools>\n{lines}</tools>")
            }
            ToolBlock::SystemTurn => {
                let text = format!("Found and loaded: {}", names(&tools));
                self.turns.push((at, tools));
                text
            }
        }
    }

    /// Adds the system turns: each after the last of the results that stand together, so that
    /// the results of parallel calls stay together. A turn depends on nothing after it: the next
    /// request has it again at the same place, and the prefix cache goes on matching.
    pub(super) fn add_turns(self, messages: &mut Vec<Message>) {
        if self.turns.is_empty() {
            return;
        }
        let mut turns = self.turns.into_iter().peekable();
        let mut tools: Vec<Tool> = Vec::new();
        let mut old = std::mem::take(messages).into_iter().enumerate().peekable();
        while let Some((i, m)) = old.next() {
            messages.push(m);
            while let Some((_, found)) = turns.next_if(|(at, _)| *at == i) {
                for t in found {
                    // Found by two of them: the later definition counts, as everywhere.
                    match tools.iter_mut().find(|o| o.name == t.name) {
                        Some(o) => *o = t,
                        None => tools.push(t),
                    }
                }
            }
            let more = old.peek().is_some_and(|(_, m)| m.role == Some(Role::Tool));
            if !more && !tools.is_empty() {
                messages.push(turn(&tools));
                tools.clear();
            }
        }
    }
}

/// The system turn that shows `tools`. Its wording counts: Qwen4-35B-A3B called a found tool far
/// less often with a "# Tools" heading like its template's, or with the names after the list.
fn turn(tools: &[Tool]) -> Message {
    let (list, names) = (listing(tools), names(tools));
    let (these, each) = match tools.len() {
        1 => ("this function".into(), "it"),
        n => (format!("these {n} functions"), "each of them"),
    };
    Message {
        role: Some(Role::System),
        content: format!(
            "Your function list now also has {these}. You can call {each} directly in your next \
             function call, by its full name: {names}.\n{list}"
        ),
        shows_tools: true,
        ..Default::default()
    }
}

/// The fields of a `tool_search_call` or `tool_search_output`, which carries `payload`.
fn search_item<'a>(
    param: &str,
    v: &'a Value,
    payload: &str,
) -> Result<&'a Map<String, Value>, ApiError> {
    let known = [
        "type",
        "id",
        "call_id",
        "status",
        "execution",
        payload,
        "agent",
        "encrypted_content",
        "internal_chat_message_metadata_passthrough",
    ];
    let o = object(param, v, &known)?;
    client_runs_it(param, text(param, o, "execution")?.unwrap_or("client"))?;
    Ok(o)
}

fn client_runs_it(param: &str, execution: &str) -> Result<(), ApiError> {
    if execution == "client" {
        return Ok(());
    }
    Err(bad(
        &format!("{param}.execution"),
        "tool search is run by the client: this server only supports `execution: \"client\"`",
    ))
}

/// A message from another agent: a user turn whose text starts with who it's from.
fn agent_message(param: &str, v: &Value) -> Result<Message, ApiError> {
    let known = [
        "type",
        "id",
        "author",
        "recipient",
        "content",
        "agent",
        "internal_chat_message_metadata_passthrough",
    ];
    let o = object(param, v, &known)?;
    let agent = |key: &str| match required(param, o, key)? {
        s if s.contains(char::is_control) => Err(bad(
            &format!("{param}.{key}"),
            format!("`{key}` must be one line"),
        )),
        s => Ok(s),
    };
    let (author, recipient) = (agent("author")?, agent("recipient")?);
    let mut body = String::new();
    let mut images = Vec::new();
    for (j, p) in list(param, o, "content")?.iter().enumerate() {
        let param = format!("{param}.content[{j}]");
        // Codex sends other models the message itself in `encrypted_content`, as plain text.
        let key = match p.get("type").and_then(Value::as_str) {
            Some("input_text") => "text",
            Some("encrypted_content") => "encrypted_content",
            Some("input_image") => {
                let o = object(&param, p, &["type", "image_url", "detail"])?;
                images.push(image_from_data_url(
                    &param,
                    required(&param, o, "image_url")?,
                )?);
                continue;
            }
            _ => {
                return Err(bad(
                    &param,
                    "agent messages take input_text, encrypted_content and input_image parts",
                ));
            }
        };
        let o = object(&param, p, &["type", key])?;
        let part = text(&param, o, key)?;
        body +=
            part.ok_or_else(|| bad(&format!("{param}.{key}"), format!("`{key}` is required")))?;
    }
    if !names_sender(&body, author) {
        body = format!("Message from agent {author} to {recipient}:\n{body}");
    }
    Ok(Message {
        images,
        ..user_message(body)
    })
}

/// Whether `body` starts with Codex's own header (`Message Type: ...`, more lines, `Payload:`)
/// and that says `author` sent it, and nobody else.
fn names_sender(body: &str, author: &str) -> bool {
    let Some((header, _)) = body.split_once("\nPayload:\n") else {
        return false;
    };
    let mut senders = header.lines().filter_map(|l| l.strip_prefix("Sender: "));
    header.starts_with("Message Type: ")
        && senders.next() == Some(author)
        && senders.next().is_none()
}

/// The request's `tools`. No two members of namespaces may share a name; a plain function sent
/// twice always worked and still does. So did a plain function with `defer_loading` and no search
/// to find it: the field is ignored there unless `--deferred-tools` was `chosen`.
fn read_declared(tools: &[Value], chosen: bool) -> Result<Vec<Entry>, ApiError> {
    let search = |t: &Value| t.get("type").and_then(Value::as_str) == Some(TOOL_SEARCH);
    let defers = chosen || tools.iter().any(search);
    let mut out = Vec::with_capacity(tools.len());
    for (i, t) in tools.iter().enumerate() {
        let param = format!("tools[{i}]");
        match t.get("type").and_then(Value::as_str) {
            Some("function") if !defers && t.get("defer_loading").is_some() => {
                let mut t = t.clone();
                if let Some(o) = t.as_object_mut() {
                    o.remove("defer_loading");
                }
                out.push(function(&param, &t, None)?);
            }
            Some("function") => out.push(function(&param, t, None)?),
            Some("namespace") => namespace(&param, t, &mut out)?,
            Some(TOOL_SEARCH) => {
                if out.iter().any(|e: &Entry| e.origin == Origin::Search) {
                    return Err(bad(
                        &param,
                        "only one tool of type `tool_search` is supported",
                    ));
                }
                out.push(search_tool(&param, t)?);
            }
            _ => {
                return Err(bad(
                    &param,
                    "only tools of type `function`, `namespace` and `tool_search` are supported",
                ));
            }
        }
    }
    let mut members = HashSet::new();
    for e in &out {
        if matches!(e.origin, Origin::Member { .. }) && !members.insert(&e.tool.name) {
            let name = &e.tool.name;
            return Err(bad(&e.param, format!("two tools are called `{name}`")));
        }
    }
    Ok(out)
}

fn search_tool(param: &str, v: &Value) -> Result<Entry, ApiError> {
    let o = object(
        param,
        v,
        &["type", "execution", "description", "parameters"],
    )?;
    // OpenAI's default is a search on the server.
    client_runs_it(param, text(param, o, "execution")?.unwrap_or("server"))?;
    let description = text(param, o, "description")?.unwrap_or(SEARCH_DESCRIPTION);
    let parameters = o.get("parameters").filter(|p| !p.is_null()).cloned();
    Ok(Entry {
        param: param.into(),
        tool: Tool {
            name: TOOL_SEARCH.into(),
            description: Some(description.into()),
            parameters: parameters.unwrap_or_else(|| {
                json!({
                    "type": "object",
                    "properties": {"query": {"type": "string", "description": "What to search for."}},
                    "required": ["query"],
                })
            }),
            strict: false,
        },
        origin: Origin::Search,
        deferred: false,
    })
}

/// A namespace's members, as tools with their flat names.
fn namespace(param: &str, v: &Value, out: &mut Vec<Entry>) -> Result<(), ApiError> {
    let o = object(param, v, &["type", "name", "description", "tools"])?;
    let ns = required(param, o, "name")?;
    for (j, t) in list(param, o, "tools")?.iter().enumerate() {
        let param = format!("{param}.tools[{j}]");
        if t.get("type").and_then(Value::as_str) != Some("function") {
            return Err(bad(
                &param,
                "a namespace can only hold tools of type `function`",
            ));
        }
        out.push(function(&param, t, Some(ns))?);
    }
    Ok(())
}

/// A function, alone or in `ns`. Unknown fields are ignored on a plain one, as always; the
/// members of a namespace and deferred tools are new here and read strictly.
fn function(param: &str, v: &Value, ns: Option<&str>) -> Result<Entry, ApiError> {
    let deferred = match v.get("defer_loading") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => {
            let param = format!("{param}.defer_loading");
            return Err(bad(&param, "`defer_loading` must be true or false"));
        }
    };
    if ns.is_some() || deferred {
        let known = [
            "type",
            "name",
            "description",
            "parameters",
            "strict",
            "defer_loading",
            "output_schema",
        ];
        object(param, v, &known)?;
    }
    let field = |key: &str| v.get(key).and_then(Value::as_str);
    let name = field("name").ok_or_else(|| bad(param, "function tool needs a `name`"))?;
    let tool = Tool {
        name: flat_name(ns, name),
        description: field("description").map(String::from),
        parameters: (v.get("parameters").cloned())
            .filter(|v| !v.is_null())
            .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
        // Only an explicit `strict: true` constrains the calls.
        strict: v.get("strict").and_then(Value::as_bool) == Some(true),
    };
    let origin = match ns.filter(|_| tool.name != name) {
        Some(ns) => Origin::Member {
            namespace: ns.into(),
            name: name.into(),
        },
        None => Origin::Function,
    };
    Ok(Entry {
        param: param.into(),
        tool,
        origin,
        deferred,
    })
}

/// How the model's calls go back to the client: under the names it gave its tools.
pub(crate) struct CallNames {
    /// Flat name -> namespace and name.
    members: HashMap<String, (String, String)>,
    search: bool,
}

/// A call's tool, as the client knows it.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum CallTarget {
    Search,
    Function {
        namespace: Option<String>,
        name: String,
    },
}

impl CallNames {
    /// The names of a request that was accepted.
    pub(crate) fn read(req: &ResponsesRequest) -> Self {
        let items: &[InputItem] = match &req.input {
            ResponsesInput::Items(items) => items,
            ResponsesInput::Text(_) => &[],
        };
        let found = items.iter().filter_map(|i| match i {
            InputItem::Agent(v) => v.get("tools")?.as_array(),
            _ => None,
        });
        let is = |t: &Value, kind: &str| t.get("type").and_then(Value::as_str) == Some(kind);
        let mut members = HashMap::new();
        for t in found
            .flatten()
            .chain(&req.tools)
            .filter(|t| is(t, "namespace"))
        {
            let Some(ns) = t.get("name").and_then(Value::as_str) else {
                continue;
            };
            for m in t
                .get("tools")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                if let Some(name) = m.get("name").and_then(Value::as_str)
                    && flat_name(Some(ns), name) != name
                {
                    members.insert(
                        flat_name(Some(ns), name),
                        (ns.to_string(), name.to_string()),
                    );
                }
            }
        }
        Self {
            members,
            search: req.tools.iter().any(|t| is(t, TOOL_SEARCH)),
        }
    }

    pub(crate) fn target(&self, called: String) -> CallTarget {
        if self.search && called == TOOL_SEARCH {
            return CallTarget::Search;
        }
        match self.members.get(&called) {
            Some((namespace, name)) => CallTarget::Function {
                namespace: Some(namespace.clone()),
                name: name.clone(),
            },
            None => CallTarget::Function {
                namespace: None,
                name: called,
            },
        }
    }
}

#[cfg(test)]
mod tests;
