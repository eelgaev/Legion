use super::*;
use crate::ggml::types;
use crate::gguf::GgufWriter;
use crate::tp_net::tests::tensor_bytes;

fn info(ty: crate::ggml::ffi::ggml_type, shape: &[u64], size: u64) -> TensorInfo {
    TensorInfo {
        name: "t".into(),
        ggml_type: ty,
        shape: shape.to_vec(),
        file_index: 0,
        offset: 0,
        size,
    }
}

fn along(dim: u8, runs: &[(u64, u64)]) -> Cut {
    let runs = runs.iter().map(|&(at, len)| Run { at, len }).collect();
    Cut::Along { dim, runs }
}

/// Runs whose total is whole blocks but that are none themselves.
#[test]
fn fragment() {
    let t = info(types::Q8_0, &[96, 2], 2 * 3 * 34);
    let e = slices(&t, &along(0, &[(0, 48), (80, 16)])).unwrap_err();
    assert!(e.contains("whole blocks"), "{e}");
    let (shape, bytes) = slices(&t, &along(0, &[(0, 32), (64, 32)])).unwrap();
    assert_eq!(shape, [64, 2]);
    // The second row's first block follows the first row's last.
    let at: Vec<_> = bytes.iter().map(|b| (b.offset, b.count)).collect();
    assert_eq!(at, [(0, 34), (68, 68), (170, 34)]);
}

/// Starts and sizes past what fits are errors, not wrapped.
#[test]
fn overflow() {
    let t = info(types::F32, &[32, 6], 768);
    for run in [(u64::MAX - 1, 4), (0, u64::MAX), (6, 1), (2, 0)] {
        assert!(slices(&t, &along(1, &[run])).is_err(), "{run:?}");
    }
    let huge = info(types::F32, &[u64::MAX / 2, 6], 768);
    assert!(slices(&huge, &along(1, &[(0, 1)])).is_err());
    assert!(slices(&info(types::F32, &[32, 6], 700), &along(1, &[(0, 1)])).is_err());
    assert!(slices(&t, &along(2, &[(0, 1)])).is_err());
}

/// A stack `[32, 6, 3]` cut along each dimension at two and at five ranks, read from the file,
/// through the ranges of a gathered tensor and from a computed one: the bytes a plain loop
/// over the whole tensor keeps.
#[test]
fn stack() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.gguf");
    let ramp: Vec<u8> = (0..32 * 6 * 3)
        .flat_map(|i| (i as f32).to_le_bytes())
        .collect();
    let mut w = GgufWriter::new();
    w.add_tensor("t", types::F32, &[32, 6, 3], &ramp).unwrap();
    w.write(&path).unwrap();
    let direct = GgufFile::open(&path).unwrap();
    let t = direct.tensor("t").unwrap();
    let with = |r: Recipe| {
        let recipes = HashMap::from([("t".to_string(), r)]);
        let paths = vec![path.clone()];
        GgufFile::synthetic(
            GgufWriter::new(),
            path.clone(),
            paths,
            vec![t.clone()],
            recipes,
        )
        .unwrap()
    };
    // The tensor's bytes in three uneven pieces.
    let pieces = [(0, 100), (100, 1), (101, t.size - 101)].map(|(at, len)| FileRange {
        file: 0,
        offset: t.offset + at,
        len,
    });
    let bytes = ramp.clone();
    let computed = Recipe::Computed(Arc::new(move || Ok(bytes.clone())));
    let files = [
        with(Recipe::Gather(pieces.to_vec())),
        with(computed),
        direct,
    ];
    let cuts = [
        along(1, &[(1, 1), (4, 1)]),
        along(1, &[(4, 2), (0, 1)]),
        along(0, &[(0, 7), (14, 6)]),
        along(0, &[(25, 7)]),
        along(2, &[(2, 1), (0, 1)]),
        Cut::All,
    ];
    for cut in &cuts {
        let mut want = Vec::new();
        let kept = |d: u8, size: u64| -> Vec<u64> {
            match cut {
                Cut::Along { dim, runs } if *dim == d => {
                    runs.iter().flat_map(|r| r.at..r.at + r.len).collect()
                }
                _ => (0..size).collect(),
            }
        };
        for e in kept(2, 3) {
            for r in kept(1, 6) {
                for c in kept(0, 32) {
                    want.extend(((c + 32 * (r + 6 * e)) as f32).to_le_bytes());
                }
            }
        }
        for g in &files {
            let mut recipes = HashMap::new();
            let s = materialize(g, &t, cut, &mut recipes).unwrap();
            let paths = vec![path.clone()];
            let meta = GgufWriter::new();
            let share = GgufFile::synthetic(meta, path.clone(), paths, vec![s], recipes);
            assert_eq!(tensor_bytes(&share.unwrap(), "t"), want, "{cut:?}");
        }
    }
}

/// A computed tensor of the wrong size is an error when it is read.
#[test]
fn short() {
    let t = info(types::F32, &[32, 6], 768);
    let path = PathBuf::from("none");
    let recipe = Recipe::Computed(Arc::new(|| Ok(vec![0; 700])));
    let recipes = HashMap::from([("t".to_string(), recipe)]);
    let meta = GgufWriter::new();
    let g = GgufFile::synthetic(meta, path.clone(), vec![path], vec![t.clone()], recipes);
    let mut recipes = HashMap::new();
    materialize(&g.unwrap(), &t, &along(1, &[(5, 1)]), &mut recipes).unwrap();
    let Some(Recipe::Computed(f)) = recipes.get("t") else {
        panic!("a computed recipe");
    };
    assert!(f().is_err());
}
