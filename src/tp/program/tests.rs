use super::*;
use crate::gguf::GgufWriter;
use crate::model::core::Hparams;

/// A file with F32 matrices of `shapes`, called `w0`, `w1`, ..
fn file(shapes: &[[i64; 2]]) -> GgufFile {
    let dir = tempfile::tempdir().unwrap();
    let mut w = GgufWriter::new();
    for (i, s) in shapes.iter().enumerate() {
        let bytes = vec![0; (s[0] * s[1] * 4) as usize];
        w.add_tensor(&format!("w{i}"), crate::ggml::types::F32, s, &bytes)
            .unwrap();
    }
    let path = dir.path().join("w.gguf");
    w.write(&path).unwrap();
    GgufFile::open(&path).unwrap()
}

fn site(slot: u32, op: u16) -> Site {
    Site {
        space: 0,
        slot,
        op,
        occurrence: 0,
    }
}

/// A looped layer: two slots run one weight, each with a state of its own.
#[test]
fn tied_slots() {
    let g = file(&[[8, 8]]);
    let mut d = Describe::new(&g, 0);
    let mut x = d.whole(site(0, 0), &[], &[], vec![]).unwrap();
    for slot in 1..3 {
        let w = d.param(0, "w0").unwrap();
        let state = vec![Effect::Write(slot)];
        x = d.whole(site(slot, 1), &[x], &[w], state).unwrap();
    }
    let p = d.finish().unwrap();
    assert_eq!((p.params.len(), p.nodes.len()), (1, 3));
    assert_eq!(p.nodes[1].parts[0].param, p.nodes[2].parts[0].param);
    assert_ne!(p.nodes[1].effects, p.nodes[2].effects);
}

/// What cannot be a description says where it goes wrong.
#[test]
fn opaque() {
    // An architecture that does not describe itself.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("g.gguf");
    crate::model::gemma4::tiny::write_dense(&path, 1).unwrap();
    let g = GgufFile::open(&path).unwrap();
    let hp = Hparams::from_gguf(&g).unwrap();
    let e = hp
        .arch
        .describe(&hp, &mut Describe::new(&g, 0))
        .unwrap_err();
    assert!(e.contains("gemma4"), "{e}");

    let node = |op, inputs: &[Id], outputs: &[Id]| Node {
        site: site(3, op),
        inputs: inputs.to_vec(),
        outputs: outputs.to_vec(),
        parts: vec![],
        effects: vec![],
        variants: vec![Variant::full()],
    };
    let check = |nodes: Vec<Node>| {
        let p = Program {
            nodes,
            ..Default::default()
        };
        p.check().unwrap_err()
    };
    // Two nodes make one value; two read each other's; one is there twice; one does nothing.
    let e = check(vec![node(0, &[], &[0]), node(1, &[], &[0])]);
    assert!(e.starts_with("0:3:1.0") && e.contains("not its own"), "{e}");
    let e = check(vec![node(0, &[1], &[0]), node(1, &[0], &[1])]);
    assert!(e.starts_with("0:3:0.0") && e.contains("before"), "{e}");
    let e = check(vec![node(0, &[], &[0]), node(0, &[], &[1])]);
    assert!(e.contains("twice"), "{e}");
    let e = check(vec![node(0, &[], &[])]);
    assert!(e.contains("effect"), "{e}");
}

/// Relations between axes of sizes that do not fit are refused.
#[test]
fn axes_fit_their_parents() {
    let g = file(&[[8, 8]]);
    let mut d = Describe::new(&g, 0);
    let kv = d.axis(4, Relation::Free).unwrap();
    for (size, r, fits) in [
        (4, Relation::Same(kv), true),
        (5, Relation::Same(kv), false),
        (24, Relation::Group(kv, 6), true),
        (24, Relation::Group(kv, 5), false),
        (8, Relation::Mod(kv, 4), true),
        (6, Relation::Mod(kv, 4), false),
        (8, Relation::Mod(kv, 2), false),
        (12, Relation::Repeat(kv, 3), true),
        (u64::MAX, Relation::Repeat(kv, u64::MAX), false),
        (0, Relation::Whole, false),
        (4, Relation::Same(99), false),
    ] {
        assert_eq!(d.axis(size, r).is_ok(), fits, "{size} {r:?}");
    }
}

/// The parts of a dimension cover it once: queries, keys and values joined in one projection.
#[test]
fn parts_cover_a_dimension() {
    let g = file(&[[8, 12]]);
    let joined = |bases: [u64; 3]| {
        let mut d = Describe::new(&g, 0);
        let param = d.param(0, "w0").unwrap();
        let x = d.whole(site(0, 0), &[], &[], vec![]).unwrap();
        let heads = d.axis(2, Relation::Free).unwrap();
        let width = d.axis(2, Relation::Whole).unwrap();
        let part = |base| Part {
            param,
            dim: 1,
            base,
            axes: vec![width, heads],
        };
        let out = d.value().unwrap();
        d.push(Node {
            site: site(0, 1),
            inputs: vec![x, NONE],
            outputs: vec![out],
            parts: bases.map(part).to_vec(),
            effects: vec![],
            variants: vec![Variant::full()],
        })
        .unwrap();
        d.finish()
    };
    assert!(joined([0, 4, 8]).is_ok());
    assert!(joined([0, 4, 4]).is_err(), "an overlap");
    assert!(joined([0, 5, 8]).is_err(), "a gap");
}
