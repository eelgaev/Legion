use std::path::Path;

use crate::ggml::types;
use crate::gguf::{GgufError, GgufFile, GgufWriter, Value};

const DIM: i64 = 4;

/// A `deepseek41` file with a two-layer PLE Engram: n-grams up to 2, one head, primes
/// `primes`, the heads' rows from `offsets`, a table of `rows` rows.
fn write(path: &Path, primes: [u64; 2], offsets: [u64; 2], rows: i64) {
    write_heads(path, primes, offsets, rows, 1);
}

/// [`write`] with `heads` heads per n-gram (the metadata as given, whatever the arrays hold).
fn write_heads(path: &Path, primes: [u64; 2], offsets: [u64; 2], rows: i64, heads: u64) {
    let a = |v: &[u64]| Value::Array(v.iter().map(|&x| Value::U64(x)).collect());
    let mut g = GgufWriter::new();
    let mut set = |k: &str, v: Value| {
        g.set(&format!("deepseek41.{k}"), &v).unwrap();
    };
    set(
        "ple.layers",
        Value::Array(vec![Value::U32(1), Value::U32(3)]),
    );
    set("ple.ngram_size", Value::U32(2));
    set("ple.heads_per_ngram", Value::U64(heads));
    set("embedding_length_per_layer_input", Value::U32(DIM as u32));
    set("ple.layer_multipliers", a(&[3, 5, 7, 11]));
    set("ple.head_offsets", a(&offsets));
    set("ple.head_vocab_sizes", a(&primes));
    set(
        "engram.token_map",
        Value::Array((0..8).map(Value::I32).collect()),
    );
    set("engram.pad_token_id", Value::U32(2));
    g.set("general.architecture", &Value::String("deepseek41".into()))
        .unwrap();
    let f32s = |n: i64| -> Vec<u8> { (0..n).flat_map(|i| (i as f32).to_le_bytes()).collect() };
    g.add_tensor(super::TABLE, types::F32, &[DIM, rows], &f32s(DIM * rows))
        .unwrap();
    for l in [1, 3] {
        g.add_tensor(
            &format!("blk.{l}.engram_gate.weight"),
            types::F32,
            &[8, 4],
            &f32s(32),
        )
        .unwrap();
        g.add_tensor(
            &format!("blk.{l}.engram_kv.weight"),
            types::F32,
            &[4, 40],
            &f32s(160),
        )
        .unwrap();
    }
    g.write(path).unwrap();
}

fn i64s(g: &GgufFile, name: &str) -> Vec<i64> {
    let Some(crate::gguf::Recipe::Computed(make)) = g.recipe(name) else {
        panic!("{name}: a computed tensor");
    };
    make()
        .unwrap()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| i64::from_le_bytes(*b))
        .collect()
}

#[test]
fn each_layer_gets_its_rows_and_local_offsets() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    write(&path, [5, 7], [0, 5], 12);
    let g = GgufFile::open(&path).unwrap();
    let row = 4 * DIM as u64;
    let a = g.tensor("blk.1.engram_embd.weight").unwrap();
    let b = g.tensor("blk.3.engram_embd.weight").unwrap();
    assert_eq!((a.shape.clone(), b.shape.clone()), (vec![4, 5], vec![4, 7]));
    assert_eq!(b.offset - a.offset, 5 * row);
    assert_eq!(i64s(&g, "engram_offsets.weight"), [0, 0]);
    assert_eq!(i64s(&g, "engram_primes.weight"), [5, 7]);
    assert_eq!(i64s(&g, "engram_multipliers.weight"), [3, 5, 7, 11]);
    let k = g.tensor("blk.3.engram_k.weight").unwrap();
    assert_eq!(k.shape, [8, 4]);
    assert_eq!(g.tensor("blk.3.engram_q.weight").unwrap().shape, [8, 4]);
    assert_eq!(g.tensor("blk.3.engram_wkv.weight").unwrap().shape, [4, 40]);
}

#[test]
fn heads_past_the_table_are_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    write(&path, [5, 7], [0, 5], 11);
    match GgufFile::open(&path) {
        Err(GgufError::Split { reason, .. }) => assert!(reason.contains("row 12"), "{reason}"),
        Err(e) => panic!("{e}"),
        Ok(_) => panic!("opened a table too short for its heads"),
    }
}

/// Malformed metadata whose counts' products overflow (heads_per_ngram 2^63: the layers times
/// the heads wrap to 0 in unchecked arithmetic, and the length checks would pass) is an error,
/// not a panic in the slicing after the checks.
#[test]
fn overflowing_metadata_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    for heads in [1u64 << 63, u64::MAX, 1 << 62] {
        write_heads(&path, [5, 7], [0, 5], 12, heads);
        match GgufFile::open(&path) {
            Err(GgufError::Split { .. }) => {}
            Err(e) => panic!("heads {heads}: {e}"),
            Ok(_) => panic!("heads {heads}: opened"),
        }
    }
    // Offsets whose ends wrap past u64.
    write_heads(&path, [5, 7], [0, u64::MAX - 2], 12, 1);
    assert!(matches!(
        GgufFile::open(&path),
        Err(GgufError::Split { .. })
    ));
}
