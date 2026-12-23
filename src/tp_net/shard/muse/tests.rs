//! The shares of a tiny Muse Glimmer: heads, metadata, shapes and bytes.

use super::*;
use crate::gguf::Recipe;
use crate::model::muse::tiny;

fn tiny_model(dir: &std::path::Path) -> GgufFile {
    let path = dir.join("muse.gguf");
    tiny::write(&path, 3).unwrap();
    GgufFile::open(&path).unwrap()
}

/// Tensor `name` as the loader reads it from `g`.
fn f32s(g: &GgufFile, name: &str) -> Vec<f32> {
    use std::os::unix::fs::FileExt;
    let t = g.tensor(name).unwrap();
    let bytes = match g.recipe(name) {
        Some(Recipe::Computed(f)) => f().unwrap(),
        Some(Recipe::Gather(_)) => panic!("{name}: gathered"),
        None => {
            let path = g.shard_paths().nth(t.file_index).unwrap();
            let mut b = vec![0u8; t.size as usize];
            let f = std::fs::File::open(path).unwrap();
            f.read_exact_at(&mut b, t.offset).unwrap();
            b
        }
    };
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_ne_bytes(b))
        .collect()
}

#[test]
fn heads_go_with_their_kv_head() {
    // Muse Glimmer 30B: 32 query heads over 2 kv heads.
    assert_eq!(heads_of(32, 2, 2, 0), Ok(((0, 16), (0, 1))));
    assert_eq!(heads_of(32, 2, 2, 1), Ok(((16, 16), (1, 1))));
    // Four ranks: two share each kv head.
    let four: Vec<_> = (0..4).map(|r| heads_of(32, 2, 4, r).unwrap()).collect();
    assert_eq!(
        four,
        [
            ((0, 8), (0, 1)),
            ((8, 8), (0, 1)),
            ((16, 8), (1, 1)),
            ((24, 8), (1, 1))
        ]
    );
    assert_eq!(heads_of(32, 8, 2, 1), Ok(((16, 16), (4, 4))));
    for (h, kv, n) in [(32, 2, 3), (32, 3, 2), (12, 4, 6), (0, 1, 2)] {
        assert!(heads_of(h, kv, n, 0).is_err(), "{h} over {kv}, {n} ranks");
    }
}

#[test]
fn shares_cut_heads_gates_and_ffn_rows() {
    let dir = tempfile::tempdir().unwrap();
    let whole = tiny_model(dir.path());
    let hp = Hparams::from_gguf(&whole).unwrap();
    let (e, d) = (tiny::E as usize, tiny::HEAD as usize);
    for n in [2usize, 4] {
        let q = tiny::N_HEAD as usize / n * d;
        let ffn: Vec<_> = (0..n)
            .map(|r| ffn_rows(tiny::N_FF as u64, 1, n, r).unwrap())
            .collect();
        assert_eq!(ffn.iter().map(|f| f.1).sum::<u64>(), tiny::N_FF as u64);
        for (rank, &(ff0, ff)) in ffn.iter().enumerate() {
            let share = super::super::view(&whole, rank, n).unwrap();
            let sp = Hparams::from_gguf(&share).unwrap();
            assert_eq!(sp.n_head * n as i64, hp.n_head);
            // One kv head: every rank reads it whole.
            assert_eq!(sp.n_head_kv, 1);
            assert_eq!((sp.head_dim, sp.n_rot), (hp.head_dim, hp.n_rot));
            assert_eq!((sp.n_embd, sp.n_layer), (hp.n_embd, hp.n_layer));
            assert_eq!(sp.arch, hp.arch);
            for name in ["token_embd.weight", "output.weight", "output_norm.weight"] {
                assert_eq!(f32s(&share, name), f32s(&whole, name), "{name}");
            }
            for il in 0..hp.n_layer {
                let t = |s: &str| format!("blk.{il}.{s}.weight");
                for s in [
                    "attn_k",
                    "attn_v",
                    "attn_q_norm",
                    "attn_k_norm",
                    "attn_norm",
                    "post_ffw_norm",
                ] {
                    assert_eq!(f32s(&share, &t(s)), f32s(&whole, &t(s)), "{s}");
                }
                let (ff0, ff) = (ff0 as usize, ff as usize);
                for (s, at, len) in [
                    ("attn_q", rank * q, q),
                    ("attn_gate", rank * q, q),
                    ("ffn_gate", ff0, ff),
                    ("ffn_up", ff0, ff),
                ] {
                    let all = f32s(&whole, &t(s));
                    assert_eq!(f32s(&share, &t(s)), all[at * e..(at + len) * e], "{s}");
                }
                for (s, at, len) in [("attn_output", rank * q, q), ("ffn_down", ff0, ff)] {
                    let all = f32s(&whole, &t(s));
                    let cols: Vec<f32> = (all.chunks_exact(all.len() / e))
                        .flat_map(|r| r[at..at + len].to_vec())
                        .collect();
                    assert_eq!(f32s(&share, &t(s)), cols, "{s}");
                }
            }
        }
    }
}

#[test]
fn an_odd_split_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let whole = tiny_model(dir.path());
    let e = view(&whole, 0, 3).err().expect("refused");
    assert!(e.contains("do not divide among 3 ranks"), "{e}");
}
