//! Tool search and agent messages over HTTP (#1505): what a client like Codex reads back.

mod common;

use axum::http::StatusCode;
use common::*;
use serde_json::{Value, json};

/// The mock calls the tool a last user message `/tool NAME JSON` names.
fn body(ask: &str, found: bool, stream: bool) -> Value {
    let mut input = json!([{"role": "user", "content": "plan the review"}]);
    let list = input.as_array_mut().unwrap();
    if found {
        list.extend([
            json!({"type": "tool_search_call", "id": "tsc_1", "call_id": "call_0",
                   "execution": "client", "status": "completed", "arguments": {"query": "calendar"}}),
            json!({"type": "tool_search_output", "call_id": "call_0", "execution": "client",
                   "status": "completed", "tools": [
                {"type": "namespace", "name": "mcp__calendar", "description": "Calendar", "tools": [
                    {"type": "function", "name": "create_event", "description": "Creates",
                     "strict": false, "defer_loading": true,
                     "parameters": {"type": "object", "properties": {"title": {"type": "string"}}}}]}]}),
        ]);
    }
    list.push(json!({"role": "user", "content": ask}));
    json!({
        "model": "mock",
        "stream": stream,
        "input": input,
        "tools": [{"type": "tool_search", "execution": "client", "description": "Finds tools",
                   "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}],
    })
}

async fn events(body: Value) -> Vec<Value> {
    let (status, text) = send(post("/v1/responses", body)).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    sse_events(&text)
        .into_iter()
        .map(|(_, data)| serde_json::from_str(&data).unwrap())
        .collect()
}

fn kinds(events: &[Value]) -> Vec<&str> {
    events.iter().map(|e| e["type"].as_str().unwrap()).collect()
}

const SEARCH: &str = r#"/tool tool_search {"query": "calendar", "limit": 2}"#;
const CREATE: &str = r#"/tool mcp__calendar__create_event {"title": "Review"}"#;

#[tokio::test]
async fn a_search_streams_as_its_own_item() {
    let events = events(body(SEARCH, false, true)).await;
    assert_eq!(
        kinds(&events),
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.output_item.done",
            "response.completed",
        ]
    );
    let (added, done) = (&events[2]["item"], &events[3]["item"]);
    assert_eq!(added["type"], "tool_search_call");
    assert_eq!(added["status"], "in_progress");
    assert_eq!(added["arguments"], json!({}));
    assert!(done["id"].as_str().unwrap().starts_with("tsc_"));
    assert_eq!(added["id"], done["id"]);
    assert_eq!(added["call_id"], done["call_id"]);
    assert_eq!(
        done,
        &json!({"type": "tool_search_call", "id": done["id"], "call_id": "call_0",
                "execution": "client", "arguments": {"query": "calendar", "limit": 2},
                "status": "completed"})
    );
    assert_eq!(events[4]["response"]["output"][0], *done);
}

#[tokio::test]
async fn a_search_without_streaming() {
    let (status, v) = json_of(post("/v1/responses", body(SEARCH, false, false))).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(v["output"].as_array().unwrap().len(), 1, "{v}");
    assert_eq!(v["output"][0]["type"], "tool_search_call");
    assert_eq!(
        v["output"][0]["arguments"],
        json!({"query": "calendar", "limit": 2})
    );
}

#[tokio::test]
async fn a_found_tool_is_called_by_its_namespace() {
    // Not before the search: the mock only calls tools it was given.
    let (_, v) = json_of(post("/v1/responses", body(CREATE, false, false))).await;
    assert_eq!(v["output"][0]["type"], "message", "{v}");

    let events = events(body(CREATE, true, true)).await;
    assert_eq!(
        kinds(&events),
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "response.output_item.done",
            "response.completed",
        ]
    );
    for item in [&events[2]["item"], &events[5]["item"]] {
        assert_eq!(item["type"], "function_call");
        assert_eq!(item["namespace"], "mcp__calendar");
        assert_eq!(item["name"], "create_event");
    }
    assert_eq!(events[5]["item"]["arguments"], r#"{"title": "Review"}"#);
}

/// The items of a reply go back in the next request as they came.
#[tokio::test]
async fn returned_items_are_accepted_as_input() {
    let (_, first) = json_of(post("/v1/responses", body(SEARCH, false, false))).await;
    let mut next = body(CREATE, false, false);
    let search = first["output"][0].clone();
    let result = json!({"type": "tool_search_output", "call_id": search["call_id"],
        "execution": "client", "status": "completed", "tools": [
            {"type": "function", "name": "lookup", "defer_loading": true}]});
    let input = next["input"].as_array_mut().unwrap();
    input.splice(
        1..,
        [
            search,
            result,
            json!({"role": "user", "content": "/tool lookup {}"}),
        ],
    );
    let (status, second) = json_of(post("/v1/responses", next.clone())).await;
    assert_eq!(status, StatusCode::OK, "{second}");
    let call = second["output"][0].clone();
    assert_eq!(call["name"], "lookup", "{second}");
    assert!(call.get("namespace").is_none(), "{second}");
    let output =
        json!({"type": "function_call_output", "call_id": call["call_id"], "output": "42"});
    next["input"].as_array_mut().unwrap().extend([call, output]);
    let (status, v) = json_of(post("/v1/responses", next)).await;
    assert_eq!(status, StatusCode::OK, "{v}");
}

#[tokio::test]
async fn an_agent_message_is_answered() {
    let (status, v) = json_of(post(
        "/v1/responses",
        json!({"model": "mock", "input": [
            {"type": "agent_message", "author": "/root", "recipient": "/root/worker", "content": [
                {"type": "input_text", "text": "Message Type: NEW_TASK\nTask name: /root/worker\nSender: /root\nPayload:\n"},
                {"type": "encrypted_content", "encrypted_content": "Find the failing test"}]}]}),
    ))
    .await;
    assert_eq!(status, StatusCode::OK, "{v}");
    let text = v["output"][0]["content"][0]["text"].as_str().unwrap();
    assert!(text.contains("Sender: /root"), "{text}");
    assert!(text.contains("Find the failing test"), "{text}");
}

#[tokio::test]
async fn an_unknown_field_is_a_400() {
    let mut b = body("hi", true, false);
    b["input"][2]["ranking"] = json!([1]);
    let (status, v) = json_of(post("/v1/responses", b)).await;
    assert_openai_error(status, &v, StatusCode::BAD_REQUEST);
    assert_eq!(v["error"]["param"], "input[2].ranking");
}

/// The prompt lists deferred tools from the start unless `--deferred-tools` says otherwise.
#[tokio::test]
async fn anthropic_deferred_tools_are_counted_by_default() {
    let count = |tools: Value| async move {
        let body = json!({"model": "mock", "tools": tools,
                          "messages": [{"role": "user", "content": "hi"}]});
        let (status, v) = json_of(post("/v1/messages/count_tokens", body)).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        v["input_tokens"].as_u64().unwrap()
    };
    let find = json!({"name": "find_tools", "input_schema": {"type": "object"}});
    let mut weather = json!({"name": "get_weather", "input_schema": {"type": "object"}});
    let alone = count(json!([find])).await;
    let both = count(json!([find, weather])).await;
    assert!(both > alone);
    weather["defer_loading"] = true.into();
    assert_eq!(count(json!([find, weather])).await, both);
}

/// Search arguments that are JSON but no object come back as text, which can be sent back.
#[tokio::test]
async fn odd_search_arguments_can_go_back() {
    for args in ["[1]", "\"calendar\"", "3"] {
        let ask = format!("/tool tool_search {args}");
        let (status, v) = json_of(post("/v1/responses", body(&ask, false, false))).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        let call = v["output"][0].clone();
        assert_eq!(call["type"], "tool_search_call", "{v}");
        assert_eq!(call["arguments"], args, "{v}");
        let streamed = events(body(&ask, false, true)).await;
        assert_eq!(streamed[3]["item"]["arguments"], args);

        let mut next = body("hi", false, false);
        let result = json!({"type": "tool_search_output", "call_id": call["call_id"], "tools": []});
        let input = next["input"].as_array_mut().unwrap();
        input.splice(1..1, [call, result]);
        let (status, v) = json_of(post("/v1/responses", next)).await;
        assert_eq!(status, StatusCode::OK, "{v}");
    }
}

/// A `custom` tool's call streams as its own item, with the text it carries.
#[tokio::test]
async fn a_custom_tool_call_streams_its_text() {
    let mut b = body(r#"/tool notes__write {"input": "a \"b\""}"#, false, true);
    b["tools"].as_array_mut().unwrap().push(
        json!({"type": "namespace", "name": "notes", "tools": [{"type": "custom", "name": "write"}]}),
    );
    let events = events(b.clone()).await;
    assert_eq!(
        kinds(&events),
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.custom_tool_call_input.delta",
            "response.custom_tool_call_input.done",
            "response.output_item.done",
            "response.completed",
        ]
    );
    let (added, done) = (&events[2]["item"], &events[5]["item"]);
    assert_eq!(added["input"], "");
    assert_eq!(events[3]["delta"], "a \"b\"");
    assert_eq!(events[4]["input"], "a \"b\"");
    assert_eq!(
        done,
        &json!({"type": "custom_tool_call", "id": added["id"], "call_id": "call_0",
                "namespace": "notes", "name": "write", "input": "a \"b\"", "status": "completed"})
    );
    // It goes back as it came, followed by its output.
    let output =
        json!({"type": "custom_tool_call_output", "call_id": done["call_id"], "output": "ok"});
    let input = b["input"].as_array_mut().unwrap();
    input.extend([done.clone(), output]);
    b["stream"] = false.into();
    let (status, v) = json_of(post("/v1/responses", b)).await;
    assert_eq!(status, StatusCode::OK, "{v}");
}
