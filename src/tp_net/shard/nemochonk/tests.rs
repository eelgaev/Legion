//! The shares of the tiny NemoChonk (and its MTP head): shapes, metadata, and which rows of
//! the whole tensors each rank has.

use super::*;
use crate::gguf::Recipe;
use crate::model::nemochonk::{check, tiny};

/// Tensor `name` of `g` as the loader reads it.
fn values(g: &GgufFile, name: &str) -> Vec<f32> {
    use std::os::unix::fs::FileExt;
    let t = g.tensor(name).unwrap();
    let paths: Vec<PathBuf> = g.shard_paths().map(|p| p.to_path_buf()).collect();
    let read = |file: usize, offset: u64, len: u64| {
        let mut b = vec![0u8; len as usize];
        let f = std::fs::File::open(&paths[file]).unwrap();
        f.read_exact_at(&mut b, offset).unwrap();
        b
    };
    let b = match g.recipe(name) {
        Some(Recipe::Computed(f)) => f().unwrap(),
        Some(Recipe::Gather(parts)) => (parts.iter())
            .flat_map(|p| read(p.file, p.offset, p.len))
            .collect(),
        None => read(t.file_index, t.offset, t.size),
    };
    assert_eq!(b.len() as u64, t.size, "{name}");
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn write(dir: &tempfile::TempDir) -> (GgufFile, GgufFile) {
    let (m, h) = (dir.path().join("m.gguf"), dir.path().join("h.gguf"));
    tiny::write_with_mtp(&m, &h, 5, 8).unwrap();
    (GgufFile::open(&m).unwrap(), GgufFile::open(&h).unwrap())
}

#[test]
fn each_rank_has_the_tensors_of_a_smaller_model() {
    let dir = tempfile::tempdir().unwrap();
    let (g, _) = write(&dir);
    for rank in 0..2 {
        let share = view(&g, rank, 2).unwrap();
        let hp = Hparams::from_gguf(&share).unwrap();
        let p = params(&hp).unwrap();
        assert_eq!(p.gdp.heads, tiny::GDP_HEADS / 2);
        assert_eq!(p.gdp.d_value, tiny::D_VALUE);
        assert_eq!((hp.n_head, hp.n_head_kv), (tiny::N_HEAD / 2, 1));
        assert_eq!(p.ffn[0], Ffn::Dense(tiny::N_FF));
        assert_eq!(p.ffn[2], Ffn::Moe(tiny::N_FF_EXP / 2));
        // Every shape the graph reads, but the shared expert's: both ranks hold it whole.
        let r = check::check(&share).unwrap();
        assert!(r.missing.is_empty(), "{r:?}");
        assert!(r.shapes.iter().all(|s| s.contains("_shexp")), "{r:?}");
    }
}

#[test]
fn heads_keep_their_keys_values_and_conv_channels() {
    let dir = tempfile::tempdir().unwrap();
    let (g, _) = write(&dir);
    let (e, h) = (tiny::E as usize, tiny::GDP_HEADS as usize);
    let (dk, dv, r) = (tiny::D_KEY as usize, tiny::D_VALUE as usize, 3);
    // Row `row` of `width` values.
    let row = |v: &[f32], width: usize, row: usize| v[row * width..][..width].to_vec();
    for rank in 0..2 {
        let share = view(&g, rank, 2).unwrap();
        for (name, unit) in [("attn_k", dk), ("attn_v", dv), ("ssm_beta", 1)] {
            let name = format!("blk.0.{name}.weight");
            let (all, mine) = (values(&g, &name), values(&share, &name));
            for step in 0..r {
                for head in 0..h / 2 {
                    for i in 0..unit {
                        let there = (step * h + rank * (h / 2) + head) * unit + i;
                        let here = (step * (h / 2) + head) * unit + i;
                        assert_eq!(row(&mine, e, here), row(&all, e, there), "{name}");
                    }
                }
            }
        }
        // The conv's rows are the channels of the q, k and v projections, in that order.
        let name = "blk.0.ssm_conv1d.weight";
        let (all, mine) = (values(&g, name), values(&share, name));
        let first = |heads: usize, step: usize, head: usize| {
            [
                head * dk,
                heads * dk * (1 + step) + head * dk,
                heads * dk * (1 + r) + step * heads * dv + head * dv,
            ]
        };
        for step in 0..r {
            for head in 0..h / 2 {
                let there = first(h, step, rank * (h / 2) + head);
                let here = first(h / 2, step, head);
                for (a, b) in there.into_iter().zip(here) {
                    assert_eq!(row(&mine, 4, b), row(&all, 4, a), "step {step} head {head}");
                }
            }
        }
    }
}

#[test]
fn the_ranks_experts_are_rows_of_every_expert() {
    let dir = tempfile::tempdir().unwrap();
    let (g, head) = write(&dir);
    let il = tiny::MIXERS.len();
    let (l, f) = (tiny::LATENT as usize, tiny::N_FF_EXP as usize);
    for (g, il) in [(&g, 2), (&head, il)] {
        let up = format!("blk.{il}.ffn_up_exps.weight");
        let down = format!("blk.{il}.ffn_down_exps.weight");
        let (up_all, down_all) = (values(g, &up), values(g, &down));
        for rank in 0..2 {
            let share = view(g, rank, 2).unwrap();
            let (u, d) = (values(&share, &up), values(&share, &down));
            for x in 0..tiny::N_EXPERT as usize {
                let at = x * l * f + rank * l * f / 2;
                assert_eq!(u[x * l * f / 2..][..l * f / 2], up_all[at..][..l * f / 2]);
                for o in 0..l {
                    let at = x * l * f + o * f + rank * f / 2;
                    let here = (x * l + o) * f / 2;
                    assert_eq!(d[here..][..f / 2], down_all[at..][..f / 2]);
                }
            }
            // One KV head, which every rank keeps.
            if share
                .tensor(&format!("blk.{il}.nextn.eh_proj.weight"))
                .is_some()
            {
                for name in ["attn_k", "attn_v", "nextn.eh_proj"] {
                    let name = format!("blk.{il}.{name}.weight");
                    assert_eq!(values(&share, &name), values(g, &name));
                }
                let q = format!("blk.{il}.attn_q.weight");
                assert_eq!(values(&share, &q).len() * 2, values(g, &q).len());
            }
        }
    }
}

#[test]
fn heads_and_rows_must_divide() {
    let dir = tempfile::tempdir().unwrap();
    let (g, _) = write(&dir);
    let e = view(&g, 0, 3).err().unwrap();
    assert!(e.contains("do not divide among 3 ranks"), "{e}");
}
