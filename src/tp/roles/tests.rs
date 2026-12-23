use std::path::Path;

use super::*;
use crate::gguf::GgufFile;
use crate::model::core::Hparams;
use crate::model::{muse, qwen35};
use crate::tp::{Limit, Program, compile, view};
use crate::tp_net::tests::tensor_bytes;

pub(crate) fn describe(g: &GgufFile) -> Program {
    let hp = Hparams::from_gguf(g).unwrap();
    let mut d = Describe::new(g, 0);
    hp.arch.describe(&hp, &mut d).unwrap();
    d.finish().unwrap()
}

fn even(n: usize) -> Vec<Limit> {
    let one = Limit {
        vram: u64::MAX,
        speed: 1000,
        sum_ns: 0,
    };
    vec![one; n]
}

fn tiny(dir: &Path, write: impl FnOnce(&Path)) -> GgufFile {
    let path = dir.join("m.gguf");
    write(&path);
    GgufFile::open(&path).unwrap()
}

/// The shares of the tiny dense Qwen3.5 over two ranks are the ones [`crate::tp_net::shard`]
/// cuts: the same tensors to the byte, the same counts.
#[test]
fn qwen35_is_cut_as_by_hand() {
    let dir = tempfile::tempdir().unwrap();
    let g = tiny(dir.path(), |p| {
        qwen35::tiny::write(p, &Default::default()).unwrap()
    });
    let plan = compile(describe(&g), &[[0; 32]], &even(2)).unwrap();
    // A sum after every mixer and every FFN.
    assert_eq!(plan.joins.len(), 2 * 4);
    for rank in 0..2 {
        let mine = view(&g, 0, &plan, rank).unwrap();
        let hand = crate::tp_net::shard::view(&g, rank, 2).unwrap();
        for t in hand.tensors() {
            assert_eq!(mine.tensor(&t.name).unwrap().shape, t.shape, "{}", t.name);
            let bytes = tensor_bytes(&mine, &t.name);
            assert_eq!(bytes, tensor_bytes(&hand, &t.name), "{}", t.name);
        }
        let of = |g| Hparams::from_gguf(g).unwrap();
        assert_eq!(of(&mine), of(&hand));
        let ff = "qwen35.feed_forward_length";
        assert_eq!(mine.get_u64(ff), hand.get_u64(ff));
    }
}

/// Muse's one key/value head stays whole on every rank, and its queries, their gate and the
/// output's columns go by query heads, over three uneven ranks too.
#[test]
fn muse_shares_its_queries() {
    let dir = tempfile::tempdir().unwrap();
    let g = tiny(dir.path(), |p| muse::tiny::write(p, 3).unwrap());
    let hp = Hparams::from_gguf(&g).unwrap();
    for n in 2..=4 {
        let plan = compile(describe(&g), &[[0; 32]], &even(n)).unwrap();
        assert_eq!(plan.joins.len(), 2 * hp.n_layer);
        let mut heads = 0;
        for rank in 0..n {
            let share = view(&g, 0, &plan, rank).unwrap();
            let s = Hparams::from_gguf(&share).unwrap();
            heads += s.n_head;
            assert_eq!((s.n_head_kv, s.head_dim), (hp.n_head_kv, hp.head_dim));
            let rows = |name: &str, d: usize| share.tensor(name).unwrap().shape[d] as i64;
            let mine = s.n_head * hp.head_dim;
            assert_eq!(rows("blk.0.attn_q.weight", 1), mine);
            assert_eq!(rows("blk.5.attn_gate.weight", 1), mine);
            assert_eq!(rows("blk.5.attn_output.weight", 0), mine);
            assert_eq!(rows("blk.0.attn_k.weight", 1), hp.head_dim);
        }
        assert_eq!(heads, hp.n_head);
    }
}

/// Weights nothing in the layers describes are the ones that are whole anyway.
#[test]
fn every_layer_tensor_is_described() {
    let dir = tempfile::tempdir().unwrap();
    for (i, g) in [
        tiny(dir.path(), |p| {
            qwen35::tiny::write(p, &Default::default()).unwrap()
        }),
        tiny(dir.path(), |p| muse::tiny::write(p, 3).unwrap()),
    ]
    .iter()
    .enumerate()
    {
        let p = describe(g);
        let known = |n: &str| p.params.iter().any(|x| x.name == n);
        let left = g
            .tensors()
            .into_iter()
            .map(|t| t.name)
            .filter(|n| !known(n));
        let left: Vec<String> = left.collect();
        assert!(left.iter().all(|n| !n.starts_with("blk.")), "{i}: {left:?}");
    }
}
