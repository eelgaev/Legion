use super::*;
use serde_json::json;

mod engine;

fn vector(seed: u8, scale: f32, default_on: bool) -> Vector {
    Vector {
        digest: [seed; 32],
        scale,
        default_on,
        fixed: false,
    }
}

/// A vector in the weights: nothing or `true` works, nothing is left for the steps, and its
/// cache keys are neither the plain model's nor the per-request vector's.
#[test]
fn a_vector_in_the_weights_cannot_be_changed_per_request() {
    let v = Vector {
        fixed: true,
        ..vector(1, 1.5, true)
    };
    for ask in [json!(false), json!(0), json!(0.5), json!(2)] {
        let e = resolve(Some(&v), Some(&ask)).unwrap_err();
        assert!(e.contains("--control-vector-override"), "{e}");
    }
    let s = resolve(Some(&v), None).unwrap();
    assert_eq!(s.coef, 0.0);
    for ask in [json!(null), json!(true), json!(1)] {
        assert_eq!(resolve(Some(&v), Some(&ask)), Ok(s), "{ask}");
    }
    let prompt: Vec<u32> = (0..10).collect();
    let key = s.key(&prompt, None).unwrap();
    assert_eq!(key, s.keyed(&prompt));
    assert!((0..8).all(|i| key[i] != prompt[i]));
    // The digests differ too ([`Vector::new`]), here with one digest the scale tells them apart.
    let half = Vector { scale: 0.75, ..v };
    assert_ne!(resolve(Some(&half), None).unwrap().keyed(&prompt), key);
}

#[test]
fn requests_pick_their_factor() {
    let v = vector(1, 0.5, false);
    let coef =
        |v: &Vector, ask: Option<serde_json::Value>| resolve(Some(v), ask.as_ref()).unwrap().coef;
    assert_eq!(coef(&v, None), 0.0);
    assert_eq!(coef(&v, Some(json!(null))), 0.0);
    assert_eq!(coef(&v, Some(json!(true))), 0.5);
    assert_eq!(coef(&v, Some(json!(-2))), -1.0);
    let on = vector(1, 0.5, true);
    assert_eq!(coef(&on, None), 0.5);
    assert_eq!(coef(&on, Some(json!(false))), 0.0);
    assert_eq!(coef(&on, Some(json!(0))), 0.0);
    assert!(resolve(Some(&v), Some(&json!("on"))).is_err());
    assert!(resolve(Some(&vector(1, 1e30, true)), Some(&json!(1e30))).is_err());
    // Without a vector only "off" is served.
    assert_eq!(resolve(None, None), Ok(Steering::default()));
    assert_eq!(resolve(None, Some(&json!(false))), Ok(Steering::default()));
    assert!(resolve(None, Some(&json!(true))).is_err());
}

#[test]
fn keys_differ_by_vector_and_factor_and_off_is_plain() {
    let prompt: Vec<u32> = (0..10).collect();
    let key = |v: Vector, ask| {
        let s = resolve(Some(&v), Some(&ask)).unwrap();
        s.key(&prompt, None)
    };
    assert_eq!(key(vector(1, 1.0, true), json!(false)), None);
    let keys: Vec<Vec<u32>> = [
        key(vector(1, 1.0, false), json!(true)),
        key(vector(2, 1.0, false), json!(true)),
        key(vector(1, 1.0, false), json!(0.5)),
        key(vector(1, 1.0, false), json!(-1.0)),
    ]
    .map(Option::unwrap)
    .to_vec();
    for (i, k) in keys.iter().enumerate() {
        assert!(k[..8].iter().all(|&t| t >= 0x8000_0000), "{k:?}");
        assert_eq!(k[8..], prompt[8..]);
        for other in &keys[..i] {
            assert!((0..8).all(|j| k[j] != other[j]));
        }
    }
    // The conversation tier's addresses follow the key: none is shared, from the first block on.
    let chains = |k: &[u32]| crate::engine::lm::conv_tier::block_chains_salted(&[], k, 5);
    for k in &keys {
        assert!(chains(k).iter().all(|c| !chains(&prompt).contains(c)));
    }
    // The same factor however it is asked for: one cache.
    assert_eq!(
        key(vector(1, 0.5, false), json!(true)),
        Some(keys[2].clone())
    );
    // Images' stand-ins after the first tokens stay; the prompt with its reply is keyed alike.
    let s = resolve(Some(&vector(1, 1.0, true)), None).unwrap();
    let images = vec![7; 10];
    assert_eq!(s.key(&prompt, Some(images)).unwrap()[8..], [7; 2]);
    assert_eq!(s.keyed(&prompt), keys[0]);
    assert_eq!(s.keyed(&prompt[..2]), keys[0][..2]);
    assert_eq!(Steering::default().keyed(&prompt), prompt);
}

/// `POST /v1/control_vector` changes the default by sending it with each request that doesn't say
/// (`server/steering.rs`): two defaults never share a key or a chain on disk, and each has the
/// key of a request that asks for it itself, however the server was started.
#[test]
fn each_default_has_its_own_keys() {
    use crate::api::ControlVector as Ask;
    let prompt: Vec<u32> = (0..10).collect();
    let asks = [
        Ask::On(false),
        Ask::On(true),
        Ask::Scale(0.5),
        Ask::Scale(-1.0),
    ];
    let keys = |default_on| {
        let v = vector(1, 0.8, default_on);
        asks.map(|a| resolve(Some(&v), Some(&json!(a))).unwrap().keyed(&prompt))
    };
    let (off, on) = (keys(false), keys(true));
    assert_eq!(off, on);
    let own = |default_on| {
        let v = vector(1, 0.8, default_on);
        resolve(Some(&v), None).unwrap().keyed(&prompt)
    };
    assert_eq!((own(false), own(true)), (off[0].clone(), off[1].clone()));
    let chains = |k: &[u32]| crate::engine::lm::conv_tier::block_chains_salted(&[], k, 5);
    for (i, k) in off.iter().enumerate() {
        for other in &off[..i] {
            assert_ne!(k[0], other[0]);
            assert!(chains(k).iter().all(|c| !chains(other).contains(c)));
        }
    }
}

/// Prompts that differ in one of their first tokens only keep different keys, and different
/// chains on disk, under one setting.
#[test]
fn keys_keep_the_prompts_apart() {
    let s = resolve(Some(&vector(1, 1.0, true)), None).unwrap();
    let prompt: Vec<u32> = (100..110).collect();
    let key = s.keyed(&prompt);
    for i in 0..prompt.len() {
        for t in [0, 1, 99, 248_319] {
            let mut other = prompt.clone();
            other[i] = t;
            let other = s.keyed(&other);
            assert_ne!(other[i], key[i], "token {i}");
            let chains = |k: &[u32]| crate::engine::lm::conv_tier::block_chains_salted(&[], k, 10);
            assert_ne!(chains(&key), chains(&other));
        }
    }
}
