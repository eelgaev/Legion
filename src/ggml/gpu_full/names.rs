//! Which of ggml-cuda's kernels a model's steps choose between, by their mangled names.

/// `GGML_TYPE_F16`.
const F16: u32 = crate::ggml::types::F16 as u32;

/// Whether the kernel `name` is one a model may launch whose attention heads have `heads`
/// dimensions, with KV caches of ggml types `cache` and quantized weights of ggml types
/// `weights`: flash attention at each number of rows (also over F16: a gathered cache is F16
/// whatever its type) with its mask scan, whose name has no head size, and the quantized matrix
/// products.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn wanted(name: &str, heads: &[i64], cache: &[u32], weights: &[u32]) -> bool {
    let types = types(name);
    let of = |these: &[u32]| types.iter().all(|t| these.contains(t));
    if name.contains("flash_attn_mask_to_KV_max") {
        return true;
    }
    if name.contains("flash_attn") {
        return heads.iter().any(|d| name.contains(&format!("ILi{d}E")))
            && (of(cache) || of(&[F16]));
    }
    name.contains("mul_mat") && !types.is_empty() && of(weights)
}

/// The `ggml_type` template arguments in a mangled name: `L9ggml_type2E`, and `LS0_1E` for the
/// second one of two (a substitution).
fn types(name: &str) -> Vec<u32> {
    let mut found = Vec::new();
    for mark in ["L9ggml_type", "LS0_", "LS1_"] {
        for (at, _) in name.match_indices(mark) {
            let rest = &name[at + mark.len()..];
            let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
            if rest[digits..].starts_with('E')
                && let Ok(t) = rest[..digits].parse()
            {
                found.push(t);
            }
        }
    }
    found
}
