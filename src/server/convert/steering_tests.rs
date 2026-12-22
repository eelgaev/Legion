//! `control_vector` on each front end, carried to the engine under `CONTROL_VECTOR_KWARG`.

use super::*;
use serde_json::json;

fn kwarg(ask: serde_json::Value) -> Option<serde_json::Value> {
    let ask: Option<crate::api::ControlVector> = serde_json::from_value(ask).unwrap();
    steering_kwargs(ask, Default::default()).remove(CONTROL_VECTOR_KWARG)
}

#[test]
fn carries_switches_and_factors() {
    assert_eq!(kwarg(json!(null)), None);
    assert_eq!(kwarg(json!(true)), Some(json!(true)));
    assert_eq!(kwarg(json!(false)), Some(json!(false)));
    assert_eq!(kwarg(json!(0.5)), Some(json!(0.5)));
    assert_eq!(kwarg(json!(2)), Some(json!(2.0)));
    assert!(serde_json::from_value::<crate::api::ControlVector>(json!("on")).is_err());
}

#[test]
fn every_front_end_has_the_field() {
    let v = json!(0.5);
    let body = |extra: serde_json::Value| {
        let mut b = json!({"model": "m", "control_vector": v});
        b.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        b
    };
    let want = Some(crate::api::ControlVector::Scale(0.5));
    let msgs = json!([{"role": "user", "content": "hi"}]);
    let c: openai::ChatCompletionRequest =
        serde_json::from_value(body(json!({"messages": msgs}))).unwrap();
    assert_eq!(c.control_vector, want);
    let c: openai::CompletionRequest =
        serde_json::from_value(body(json!({"prompt": "x"}))).unwrap();
    assert_eq!(c.control_vector, want);
    let c: anthropic::MessagesRequest =
        serde_json::from_value(body(json!({"messages": msgs, "max_tokens": 5}))).unwrap();
    assert_eq!(c.control_vector, want);
    let c: openai::ResponsesRequest = serde_json::from_value(body(json!({"input": "x"}))).unwrap();
    assert_eq!(c.control_vector, want);
}
