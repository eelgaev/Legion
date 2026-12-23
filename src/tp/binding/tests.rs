use super::*;
use crate::tp::program::{Describe, Part, Relation, Site};
use crate::tp::proof::derive;

const HEADS: &str = "muse-glimmer.attention.head_count";
const WIDTH: &str = "muse-glimmer.attention.key_length";

/// The tiny Muse without a head width in its metadata, so that a reader divides the embedding
/// by the heads.
fn file(dir: &std::path::Path) -> GgufFile {
    let path = dir.join("m.gguf");
    crate::model::muse::tiny::write(&path, 3).unwrap();
    let g = GgufFile::open(&path).unwrap();
    let mut meta = GgufWriter::new();
    for (k, v) in g.metadata() {
        if k != WIDTH && k != "muse-glimmer.attention.value_length" {
            meta.set(&k, &v).unwrap();
        }
    }
    let paths = vec![path.clone()];
    GgufFile::synthetic(meta, path, paths, g.tensors(), HashMap::new()).unwrap()
}

/// A program of the query projections `names` of layers in the order given, each by its own
/// heads, whose count is one number.
fn queries(g: &GgufFile, names: &[&str]) -> (Program, Vec<Id>) {
    let hp = Hparams::from_gguf(g).unwrap();
    let mut d = Describe::new(g, 0);
    let mut heads = Vec::new();
    for (slot, name) in (0..).zip(names) {
        let param = d.param(0, name).unwrap();
        let e = d.axis(hp.n_embd as u64, Relation::Whole).unwrap();
        let rows = g.tensor(name).unwrap().shape[1];
        let width = rows / hp.n_head as u64;
        let width = d.axis(width, Relation::Whole).unwrap();
        let h = d.axis(hp.n_head as u64, Relation::Free).unwrap();
        let part = |dim, axes| Part {
            param,
            dim,
            base: 0,
            axes,
        };
        let site = Site {
            space: 0,
            slot,
            op: 0,
            occurrence: 0,
        };
        let parts = vec![part(0, vec![e]), part(1, vec![width, h])];
        d.node(site, &[], vec![], parts, vec![]).unwrap();
        heads.push(h);
    }
    let mut p = d.finish().unwrap();
    p.dims.push(Dim {
        file: 0,
        key: HEADS.into(),
        element: None,
        axes: heads.clone(),
        unit: 1,
    });
    p.facts.push((0, WIDTH.into(), hp.head_dim as u64));
    (p, heads)
}

fn plan(p: &Program, cuts: &[(Id, &[u64])]) -> Check<Plan> {
    let mut maps = Maps::new();
    for &(axis, lens) in cuts {
        let mut at = 0;
        let runs = lens.iter().map(|&len| {
            at += len;
            vec![Run { at: at - len, len }]
        });
        maps.insert(axis, runs.collect());
    }
    let joins = derive(p, &maps)?;
    let c = Candidate {
        maps,
        joins,
        ..Candidate::default()
    };
    bind(p.clone(), c, &[[7; 32]])
}

const Q: [&str; 2] = ["blk.0.attn_q.weight", "blk.1.attn_q.weight"];

/// Two layers that would need two numbers in one place: refused before anything is written.
#[test]
fn scalar_collision() {
    let dir = tempfile::tempdir().unwrap();
    let (p, h) = queries(&file(dir.path()), &Q);
    let n = p.axes[h[0] as usize].size;
    let e = plan(&p, &[(h[0], &[n / 2, n / 2])]).unwrap_err();
    assert!(e.contains(HEADS), "{e}");
    let both: &[u64] = &[n / 2, n / 2];
    assert!(plan(&p, &[(h[0], both), (h[1], both)]).is_ok());
}

/// A head width that is worked out from the count of heads stays the whole model's in every
/// share, whose rows are its heads'. No weight is read for it.
#[test]
fn implicit_width() {
    let dir = tempfile::tempdir().unwrap();
    let g = file(dir.path());
    let whole = Hparams::from_gguf(&g).unwrap();
    let (p, h) = queries(&g, &Q);
    let n = whole.n_head as u64;
    let lens = [n - 1, 1];
    let plan = plan(&p, &[(h[0], &lens), (h[1], &lens)]).unwrap();
    for (rank, len) in lens.into_iter().enumerate() {
        let share = view(&g, 0, &plan, rank).unwrap();
        let hp = Hparams::from_gguf(&share).unwrap();
        assert_eq!((hp.n_head as u64, hp.head_dim), (len, whole.head_dim));
        for name in Q {
            let rows = share.tensor(name).unwrap().shape[1];
            assert_eq!(rows * n, len * g.tensor(name).unwrap().shape[1]);
            let all = crate::tp_net::tests::tensor_bytes(&g, name);
            let mine = crate::tp_net::tests::tensor_bytes(&share, name);
            let row = all.len() / g.tensor(name).unwrap().shape[1] as usize;
            let at = if rank == 0 {
                0
            } else {
                all.len() - rows as usize * row
            };
            assert_eq!(mine, all[at..at + rows as usize * row]);
        }
    }
    // Without the width written out the share would be another model.
    let mut bare = plan.clone();
    bare.global.facts.clear();
    let e = view(&g, 0, &bare, 0).err().expect("another head size");
    assert!(e.contains("head size"), "{e}");
}

/// The order the parameters are described in does not matter for what the ranks agree on; the
/// cut does.
#[test]
fn canonical_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let g = file(dir.path());
    let of = |names: &[&str], lens: &[u64]| {
        let (p, h) = queries(&g, names);
        plan(&p, &[(h[0], lens), (h[1], lens)]).unwrap()
    };
    let n = Hparams::from_gguf(&g).unwrap().n_head as u64;
    let (a, b) = (of(&Q, &[n - 1, 1]), of(&[Q[1], Q[0]], &[n - 1, 1]));
    assert_eq!(canonical(&a), canonical(&b));
    assert_eq!(a.digest, b.digest);
    assert_ne!(a.digest, of(&Q, &[1, n - 1]).digest);
}
