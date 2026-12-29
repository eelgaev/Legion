use super::*;

/// A tensor `name` of this shape.
fn whole(name: &str, shape: &[usize]) -> Pieces {
    Pieces {
        shape: shape.to_vec(),
        runs: vec![Run {
            src: name.into(),
            at: 0,
            n: shape.iter().product(),
        }],
    }
}

fn runs(p: &Pieces) -> Vec<(&str, usize, usize)> {
    p.runs.iter().map(|r| (&*r.src, r.at, r.n)).collect()
}

#[test]
fn tensors_put_together() {
    let (a, b) = (whole("a", &[2, 3]), whole("b", &[2, 3]));
    let s = Pieces::stack(0, vec![a.clone(), b.clone()]).unwrap();
    assert_eq!(s.shape, [2, 2, 3]);
    assert_eq!(runs(&s), [("a", 0, 6), ("b", 0, 6)]);
    // Along the columns the rows take turns.
    let c = Pieces::cat(1, vec![a.clone(), b.clone()]).unwrap();
    assert_eq!(c.shape, [2, 6]);
    assert_eq!(
        runs(&c),
        [("a", 0, 3), ("b", 0, 3), ("a", 3, 3), ("b", 3, 3)]
    );
    // And those again, one behind the other: neighbours become one piece.
    let d = Pieces::stack(0, vec![c.clone(), c]).unwrap();
    assert_eq!((d.shape.as_slice(), d.runs.len()), (&[2, 2, 6][..], 8));
    let whole_again = Pieces::cat(0, vec![a.clone(), whole("b", &[1, 3])]).unwrap();
    assert_eq!(whole_again.shape, [3, 3]);
    assert!(Pieces::cat(0, vec![a, whole("b", &[2, 4])]).is_err());
}

#[test]
fn rows_and_columns_exchanged() {
    // Two matrices of 2 × 3 numbers of two bytes.
    let x: Vec<u8> = (0..12u16).flat_map(u16::to_le_bytes).collect();
    let want: Vec<u8> = [0u16, 3, 1, 4, 2, 5, 6, 9, 7, 10, 8, 11]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    assert_eq!(turn(&x, 2, 3, 2), want);
}

#[test]
fn rows_and_columns_in_another_order() {
    let p = Pieces::cat(0, vec![whole("a", &[2, 3]), whole("b", &[2, 3])]).unwrap();
    let r = p.rows(&[0..1, 3..4, 1..3]).unwrap();
    assert_eq!(r.shape, [4, 3]);
    let want = [("a", 0, 3), ("b", 3, 3), ("a", 3, 3), ("b", 0, 3)];
    assert_eq!(runs(&r), want);
    assert_eq!(
        columns(b"aabbccddAABBCCDD", 8, &[2..4, 0..2], 2),
        b"ccddaabbCCDDAABB"
    );
}

#[test]
fn a_row_with_the_numbers_of_another() {
    let p = Pieces::cat(0, vec![whole("a", &[3, 2]), whole("b", &[2, 2])]).unwrap();
    let r = p.clone().with_rows(&[[4, 0], [1, 3]]).unwrap();
    assert_eq!(r.shape, [5, 2]);
    let want = [
        ("a", 0, 2),
        ("b", 0, 2),
        ("a", 4, 2),
        ("b", 0, 2),
        ("a", 0, 2),
    ];
    assert_eq!(runs(&r), want);
    // Two rows that change places read what was there before.
    let r = whole("a", &[2, 2]).with_rows(&[[0, 1], [1, 0]]).unwrap();
    assert_eq!(runs(&r), [("a", 2, 2), ("a", 0, 2)]);
    for wrong in [&[[5, 0]][..], &[[0, 5]], &[[1, 0], [1, 2]]] {
        assert!(p.clone().with_rows(wrong).is_err(), "{wrong:?}");
    }
    assert!(whole("a", &[4]).with_rows(&[[0, 1]]).is_err());
}

#[test]
fn a_part_of_a_tensor() {
    // Query, key and value as one tensor's rows: 4 + 2 + 2.
    let qkv = whole("qkv", &[8, 3]);
    let k = qkv.clone().take(0, &[[4, 6]]).unwrap();
    assert_eq!(
        (&k.shape[..], runs(&k)),
        (&[2, 3][..], vec![("qkv", 12, 6)])
    );
    // Columns: a run per row. All of them: the tensor again.
    let c = qkv.clone().take(1, &[[1, 3]]).unwrap();
    assert_eq!((&c.shape[..], c.runs.len()), (&[8, 2][..], 8));
    assert_eq!(runs(&c)[1], ("qkv", 4, 2));
    assert_eq!(qkv.clone().take(1, &[[0, 1], [1, 3]]).unwrap(), qkv);
    // Blocks of rows that take turns.
    let q = qkv.clone().take(0, &[[0, 2], [4, 6]]).unwrap();
    assert_eq!(
        (&q.shape[..], runs(&q)),
        (&[4, 3][..], vec![("qkv", 0, 6), ("qkv", 12, 6)])
    );
    // Across a seam of a weight that is several tensors itself, and in another order.
    let two = Pieces::cat(0, vec![whole("a", &[2, 3]), whole("b", &[2, 3])]).unwrap();
    let t = two.take(0, &[[1, 4], [0, 1]]).unwrap();
    assert_eq!(runs(&t), [("a", 3, 3), ("b", 0, 6), ("a", 0, 3)]);
    for (dim, wrong) in [(0, [7, 9]), (0, [2, 2]), (0, [3, 2]), (2, [0, 1])] {
        assert!(qkv.clone().take(dim, &[wrong]).is_err(), "{dim} {wrong:?}");
    }
    assert!(qkv.take(0, &[]).is_err());
}

#[test]
fn another_shape_keeps_the_files_type() {
    use crate::weights::{Fp16Load, WeightsFp16};
    let dir = tempfile::tempdir().unwrap();
    let head = r#"{"taps":{"dtype":"BF16","shape":[2,1,3],"data_offsets":[0,12]}}"#;
    let mut file = (head.len() as u64).to_le_bytes().to_vec();
    file.extend(head.as_bytes());
    file.extend([0u8; 12]);
    std::fs::write(dir.path().join("model.safetensors"), file).unwrap();
    let mut b = Builder::new(Arc::new(Checkpoint::open(dir.path()).unwrap()));
    let taps = whole("taps", &[2, 1, 3]);
    assert_eq!(taps.load_shaped(&mut b, "conv", &[3, 2]), Ok(true));
    let t = b.tensors.last().unwrap();
    assert_eq!((t.ggml_type, &t.shape[..]), (types::BF16, &[3, 2][..]));
    // Bytes of the file, not numbers computed at the load: `--weights-fp16` takes it.
    assert!(b.recipes.is_empty());
    let load = Fp16Load {
        mode: WeightsFp16::Load,
        ..Fp16Load::default()
    };
    assert!(load.wants(t));
    // A part of a tensor is left to the caller.
    let part = taps.take(0, &[[0, 1]]).unwrap();
    assert_eq!(part.load_shaped(&mut b, "part", &[3]), Ok(false));
    assert_eq!(b.tensors.len(), 1);
}
