use std::sync::Arc;

use super::*;
use crate::ggml::types;
use crate::gguf::{FileRange, GgufWriter, Nvfp4Source, Nvfp4Stack};
use crate::hf::nvfp4::repack_nvfp4;
use crate::tp_net::tests::tensor_bytes;

fn info(name: &str, shape: &[u64]) -> TensorInfo {
    TensorInfo {
        name: name.into(),
        ggml_type: types::F32,
        shape: shape.to_vec(),
        file_index: 0,
        offset: 0,
        size: 4 * shape.iter().product::<u64>(),
    }
}

fn along(dim: u8, runs: &[(u64, u64)]) -> Cut {
    let runs = runs.iter().map(|&(at, len)| Run { at, len }).collect();
    Cut::Along { dim, runs }
}

/// A scale per row goes with the rows and stays whole where columns are cut; so do scales per
/// expert; tiles go with both.
#[test]
fn channel() {
    let (w, s) = (info("w", &[64, 4]), info("s", &[4]));
    let rows = along(1, &[(1, 2)]);
    let row = |cut: &Cut| companion(Companion::Row, &w, &s, cut);
    assert_eq!(row(&rows), Ok(along(0, &[(1, 2)])));
    assert_eq!(row(&along(0, &[(0, 32)])), Ok(Cut::All));
    assert_eq!(row(&Cut::All), Ok(Cut::All));
    let codes = companion(Companion::Codes, &w, &info("c", &[64, 4]), &rows);
    assert_eq!(codes, Ok(rows.clone()));

    let (w, s) = (info("w", &[64, 8, 6]), info("s", &[6]));
    let expert = |cut: &Cut| companion(Companion::Expert, &w, &s, cut);
    let mine = along(2, &[(4, 2), (0, 1)]);
    assert_eq!(expert(&mine), Ok(along(0, &[(4, 2), (0, 1)])));
    assert_eq!(expert(&along(1, &[(0, 4)])), Ok(Cut::All));
    let tile = Companion::Block { k: 32, m: 1 };
    let grid = |cut: &Cut| companion(tile, &w, &info("g", &[2, 8, 6]), cut);
    assert_eq!(grid(&along(0, &[(32, 32)])), Ok(along(0, &[(1, 1)])));
    assert_eq!(grid(&along(1, &[(3, 2)])), Ok(along(1, &[(3, 2)])));
    assert!(grid(&along(0, &[(16, 32)])).is_err(), "inside a tile");
}

/// Scales that do not match their weight are refused, one for all of it is always whole.
#[test]
fn bad_scale() {
    let w = info("w", &[64, 5]);
    let cut = along(1, &[(0, 2)]);
    let with = |kind, shape: &[u64]| companion(kind, &w, &info("s", shape), &cut);
    assert!(with(Companion::Row, &[4]).unwrap_err().contains("[4]"));
    assert!(with(Companion::Scalar, &[5]).is_err());
    assert!(with(Companion::Codes, &[64, 4]).is_err());
    assert_eq!(with(Companion::Scalar, &[1]), Ok(Cut::All));
}

/// Three NVFP4 experts of 6 x 256 as a checkpoint ships them: rows, columns, experts and runs
/// of each are the whole stack's, and single runs do not read it.
#[test]
fn nibbles() {
    const ROWS: usize = 6;
    const K: usize = 256;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("experts.bin");
    let mut x = 0x9e37_79b9_u32;
    let mut next = || {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (x >> 24) as u8 & 0x7f
    };
    let (codes, scales) = (ROWS * K / 2, ROWS * K / 16);
    let data: Vec<u8> = (0..3 * (codes + scales)).map(|_| next()).collect();
    std::fs::write(&path, &data).unwrap();
    let one = data.chunks_exact(codes + scales);
    let whole: Vec<u8> = one
        .flat_map(|e| repack_nvfp4(&e[..codes], &e[codes..], ROWS, K))
        .collect();
    let range = |at: usize, len: usize| FileRange {
        file: 0,
        offset: at as u64,
        len: len as u64,
    };
    let experts = (0..3).map(|e| e * (codes + scales)).map(|at| Nvfp4Source {
        weight: range(at, codes),
        scale: range(at + codes, scales),
        scale2: 1.0,
    });
    let stack = Nvfp4Stack {
        rows: ROWS,
        k: K,
        experts: experts.collect(),
    };
    let t = TensorInfo {
        ggml_type: types::NVFP4,
        size: whole.len() as u64,
        ..info("t", &[K as u64, ROWS as u64, 3])
    };
    let share = |make: Recipe, cut: &Cut| {
        let paths = vec![path.clone()];
        let file = |t: TensorInfo, r: HashMap<String, Recipe>| {
            GgufFile::synthetic(GgufWriter::new(), path.clone(), paths.clone(), vec![t], r).unwrap()
        };
        let mut g = file(t.clone(), HashMap::from([("t".to_string(), make)]));
        let by_name = HashMap::from([("t".to_string(), Arc::new(stack.clone()))]);
        g.set_nvfp4_stacks(by_name);
        let mut recipes = HashMap::new();
        let s = repack(&g, &t, cut, &mut recipes).unwrap();
        tensor_bytes(&file(s, recipes), "t")
    };
    let all = whole.clone();
    let slow = Recipe::Computed(Arc::new(move || Ok(all.clone())));
    let fail = Recipe::Computed(Arc::new(|| Err("read whole".to_string())));
    let row = K / 64 * 36;
    for (cut, single) in [
        (along(1, &[(2, 3)]), true),
        (along(0, &[(64, 128)]), true),
        (along(2, &[(2, 1), (0, 1)]), true),
        (along(1, &[(4, 2), (0, 1)]), false),
        (along(0, &[(0, 64), (192, 64)]), false),
    ] {
        let Cut::Along { dim, runs } = &cut else {
            unreachable!()
        };
        let has = |d: u8, i: usize| {
            let i = i as u64;
            *dim != d || runs.iter().any(|r| (r.at..r.at + r.len).contains(&i))
        };
        // In the runs' order along the cut dim.
        let order = |d: u8, n: usize| -> Vec<usize> {
            if *dim != d {
                return (0..n).collect();
            }
            let all = runs.iter().flat_map(|r| r.at..r.at + r.len);
            all.map(|i| i as usize).collect()
        };
        let mut want = Vec::new();
        for e in order(2, 3) {
            for r in order(1, ROWS) {
                for b in (0..K / 64).filter(|b| has(0, b * 64)) {
                    let at = (e * ROWS + r) * row + b * 36;
                    want.extend_from_slice(&whole[at..at + 36]);
                }
            }
        }
        let make = if single { fail.clone() } else { slow.clone() };
        assert_eq!(share(make, &cut), want, "{cut:?}");
    }
}
