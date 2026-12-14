use super::{MAX_VALUES, takes};
use crate::ggml::types;

#[test]
fn takes_small_f32_sums_only() {
    let ok = |ne: i64| takes(types::F32, [ne, ne], true, true, true);
    // A decode or verify step's sums (a few 5376-wide rows) go through the pair.
    assert!(ok(5376));
    assert!(ok(6 * 5376));
    assert!(ok(MAX_VALUES - 1));
    // From NCCL's BF16 bound on, and empty sums, stay with ggml-cuda.
    assert!(!ok(MAX_VALUES));
    assert!(!ok(64 * 5376));
    assert!(!ok(0));
}

#[test]
fn takes_nothing_nccl_would_treat_otherwise() {
    assert!(!takes(types::F16, [4096, 4096], true, true, true));
    assert!(!takes(types::BF16, [4096, 4096], true, true, true));
    assert!(!takes(types::F32, [4096, 4100], true, true, true));
    assert!(!takes(types::F32, [4096, 4096], false, true, true));
    assert!(!takes(types::F32, [4096, 4096], true, false, true));
    // A part some device did not compute (a zero-sized slice): NCCL's path zeroes it first.
    assert!(!takes(types::F32, [4096, 4096], true, true, false));
}
