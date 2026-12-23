use std::path::Path;

use super::*;
use crate::model::qwen35::tiny::{self, TinyConfig};
use crate::tp::view;
use crate::tp_net::shard;
use crate::tp_net::tests::tensor_bytes;

/// The tiny dense Qwen3.5, with its MTP head in the same file (`mtp`), and the head alone.
fn files(dir: &Path, mtp: bool) -> [GgufFile; 2] {
    let (m, h) = (dir.join("m.gguf"), dir.join("h.gguf"));
    let cfg = TinyConfig {
        mtp,
        ..Default::default()
    };
    tiny::write(&m, &cfg).unwrap();
    tiny::write_mtp_head(&h, &cfg).unwrap();
    [m, h].map(|p| GgufFile::open(p).unwrap())
}

fn same(mine: &GgufFile, hand: &GgufFile) {
    assert_eq!(mine.tensors().len(), hand.tensors().len());
    for t in hand.tensors() {
        assert_eq!(mine.tensor(&t.name).unwrap().shape, t.shape, "{}", t.name);
        let bytes = tensor_bytes(mine, &t.name);
        assert_eq!(bytes, tensor_bytes(hand, &t.name), "{}", t.name);
    }
}

/// Both ranks' shares of the model and of its MTP head, in the model's file or in its own, are
/// to the byte those of the split by hand.
#[test]
fn the_head_is_cut_as_by_hand() {
    let dir = tempfile::tempdir().unwrap();
    let [m, h] = files(dir.path(), false);
    let p = plan(&[&m, &h], 2).unwrap();
    for rank in 0..2 {
        let hand = shard::view(&m, rank, 2).unwrap();
        same(&view(&m, 0, &p, rank).unwrap(), &hand);
        let hp = Hparams::from_gguf(&hand).unwrap();
        let hand = shard::qwen35::head_view(&h, &hp, rank, 2).unwrap();
        same(&view(&h, 1, &p, rank).unwrap(), &hand);
    }
    let [m, _] = files(dir.path(), true);
    let p = plan(&[&m], 2).unwrap();
    for rank in 0..2 {
        let hand = shard::view(&m, rank, 2).unwrap();
        same(&view(&m, 0, &p, rank).unwrap(), &hand);
    }
}

/// The report has every kind of cut once, the counts, and the sums of a step and of a draft.
#[test]
fn report_lines() {
    let dir = tempfile::tempdir().unwrap();
    let [m, h] = files(dir.path(), false);
    let all = [&m, &h];
    let p = plan(&all, 2).unwrap();
    let r = report(&all, &p);
    for line in [
        "  blk.*.ffn_down.weight x5: columns 0..64 | 64..128\n",
        "  blk.*.ffn_up.weight x5: rows 0..64 | 64..128\n",
        "  qwen35.attention.head_count: 2 | 2\n",
        "sums: 8 a step, 2 a drafted token",
    ] {
        assert!(r.contains(line), "{line:?} in\n{r}");
    }
}

/// Ranks make the same plan of the same files, and another one of others.
#[test]
fn digests() {
    let dir = tempfile::tempdir().unwrap();
    let [m, h] = files(dir.path(), false);
    let of = |files: &[&GgufFile], n| plan(files, n).unwrap().digest;
    assert_eq!(of(&[&m, &h], 2), of(&[&m, &h], 2));
    assert_ne!(of(&[&m, &h], 2), of(&[&m], 2));
    let wide = dir.path().join("w.gguf");
    let cfg = TinyConfig {
        extra_tokens: 1,
        ..Default::default()
    };
    tiny::write(&wide, &cfg).unwrap();
    assert_ne!(of(&[&GgufFile::open(&wide).unwrap()], 2), of(&[&m], 2));
}
