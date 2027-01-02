//! glm5-next hyperparameters from GGUF metadata (the layer stack is checked against llama.cpp
//! by `tests/glm5next.rs`).

use super::*;
use crate::ggml::ffi;
use crate::gguf::{GgufWriter, Value};
use crate::model::core::{KV_BLOCK, KvPool, KvTypes};

#[test]
fn per_layer_keys_take_arrays_or_one_value() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("keys.gguf");
    let mut w = GgufWriter::new();
    w.set("a", &Value::F32(10.0)).unwrap();
    w.set(
        "b",
        &Value::Array(vec![Value::F32(1.0), Value::F32(2.0), Value::F32(3.0)]),
    )
    .unwrap();
    w.write(&path).unwrap();
    let g = GgufFile::open(&path).unwrap();
    assert_eq!(per_layer_f(&g, "a", 3).unwrap(), vec![10.0; 3]);
    assert_eq!(per_layer_f(&g, "b", 3).unwrap(), vec![1.0, 2.0, 3.0]);
    // Too short for the layers, or missing: a metadata error.
    assert!(per_layer_f(&g, "b", 4).is_err());
    assert!(per_layer_f(&g, "c", 1).is_err());
}

#[test]
fn not_a_glm5_model_has_no_params() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("arch.gguf");
    let mut w = GgufWriter::new();
    w.set("general.architecture", &Value::String("glm5-next".into()))
        .unwrap();
    w.write(&path).unwrap();
    let g = GgufFile::open(&path).unwrap();
    // Required keys missing: the parser names one instead of guessing.
    assert!(matches!(parse(&g), Err(ModelError::Metadata(_))));
}

/// The arch hooks the MTP head runs by: the NextN layer is a DSA (indexed) layer, the head
/// reads one stream, pages sparsely, and the recurrent layers commit through KDA replays.
#[test]
fn mtp_hooks_take_the_nextn_layer_as_a_dsa_layer() {
    let p = Glm5Params {
        // Three decoder layers (KDA, KDA, DSA), then the NextN layer.
        mla: vec![false, false, true, true],
        n_dense: 1,
        n_ff: 8,
        q_lora: 4,
        kv_lora: 4,
        head_mla: 4,
        kda_head: 4,
        kda_lower: -5.0,
        idx_heads: 2,
        idx_dim: 4,
        top_k: 4,
        kpool: 2,
        hc: 4,
        hc_iters: 3,
        hc_eps: 1e-6,
        weights_norm: true,
        weights_scale: 1.0,
        clamp_exp: vec![0.0; 4],
        clamp_shexp: vec![0.0; 4],
        norm_eps: 1e-6,
        nextn: 1,
    };
    assert!(p.mtp() && p.mtp_sparse());
    assert_eq!(p.mtp_streams(), 1);
    assert_eq!(p.residual_streams(), 4);
    assert_eq!(p.recurrent(), Recurrent::Kda);
    assert!(p.indexed(3) && p.indexed(2) && !p.indexed(0));
    // A DFlash drafter may draft for it too (#1382), reading its own layers' taps.
    assert!(p.external_drafters());
    assert_eq!(p.capture_runs_in(2, 3), 2);
}

/// GLM-5.3-Flash's metadata at small widths: two KDA layers, a DSA layer and the NextN layer.
fn tiny_hparams() -> Hparams {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("glm.gguf");
    let mut w = GgufWriter::new();
    w.set("general.architecture", &Value::String("glm5-next".into()))
        .unwrap();
    for (k, v) in [
        ("block_count", 4),
        ("nextn_predict_layers", 1),
        ("embedding_length", 64),
        ("feed_forward_length", 64),
        ("leading_dense_block_count", 1),
        ("context_length", 4096),
        ("expert_count", 4),
        ("expert_used_count", 2),
        ("expert_gating_func", 2),
        ("ssm.conv_kernel", 4),
        ("kda.head_dim", 32),
        ("attention.head_count", 4),
        ("attention.q_lora_rank", 32),
        ("attention.kv_lora_rank", 64),
        ("attention.key_length_mla", 32),
        ("attention.indexer.head_count", 2),
        ("attention.indexer.key_length", 16),
        ("attention.indexer.top_k", 64),
        ("attention.indexer.kpool", 4),
        ("hyper_connection.count", 4),
        ("hyper_connection.sinkhorn_iterations", 3),
    ] {
        w.set(&format!("glm5-next.{k}"), &Value::U32(v)).unwrap();
    }
    for (k, v) in [
        ("kda.gate_lower_bound", -5.0),
        ("hyper_connection.epsilon", 1e-6),
        ("attention.layer_norm_rms_epsilon", 1e-5),
        ("swiglu_clamp_exp", 10.0),
        ("swiglu_clamp_shexp", 10.0),
    ] {
        w.set(&format!("glm5-next.{k}"), &Value::F32(v)).unwrap();
    }
    let heads = [0, 0, 1, 1].map(Value::U32).to_vec();
    w.set("glm5-next.attention.head_count_kv", &Value::Array(heads))
        .unwrap();
    for (name, shape) in [
        ("token_embd.weight", [64, 32]),
        ("blk.0.attn_q.weight", [64, 64]),
    ] {
        let zeros = vec![0; 4 * 64 * 64];
        let bytes = (4 * shape[0] * shape[1]) as usize;
        w.add_tensor(name, types::F32, &shape, &zeros[..bytes])
            .unwrap();
    }
    w.write(&path).unwrap();
    Hparams::from_gguf(&GgufFile::open(&path).unwrap()).unwrap()
}

/// The latents are keys and values at once: the DSA layers' caches, the MTP head's too, hold
/// them once (they held a V of the same size that nothing read), and the sizes the load fits
/// the pool by say so.
#[test]
fn the_latents_are_cached_once() {
    let hp = tiny_hparams();
    let f16 = KvTypes::default();
    let latent = 2 * 64;
    // The index row: raw key, gate and pool key, 16 values each.
    let index = 2 * 3 * 16;
    let buft = crate::ggml::Backend::cpu().unwrap().buffer_type();
    for il in [2, 3] {
        assert_eq!(hp.kv_cell_bytes(il, f16), latent, "layer {il}");
        let kv = KvPool::new_layers(&hp, buft, 2, &[il]).unwrap();
        let (k, v) = kv.pools(il);
        // SAFETY: allocated tensors; only their addresses are read.
        assert!(unsafe { k.data_addr() == v.data_addr() }, "layer {il}");
        let block = (latent + index) * KV_BLOCK;
        assert_eq!(kv.bytes_per_block(), block, "layer {il}");
        assert_eq!(KvPool::layer_block_bytes(&hp, il, f16), block);
    }
    let all = KvPool::block_bytes_paged(&hp, 0..hp.n_layer, false, f16);
    assert_eq!(all, (latent + index) * KV_BLOCK);
}

#[test]
fn prune_lists_read_layer_expert_pairs() {
    let text = "# REAP, least salient\n3 188\n3 97\n\n44 5 # last layer\n";
    assert_eq!(
        parse_prune_list(text).unwrap(),
        vec![(3, 188), (3, 97), (44, 5)]
    );
    assert!(parse_prune_list("3\n").unwrap_err().contains("line 1"));
    assert!(parse_prune_list("3 4 5\n").is_err());
    assert!(parse_prune_list("3 x\n").is_err());
}

#[test]
fn route_bias_is_off_by_default() {
    assert_eq!(route_bias(), 0.0);
}

/// #569: a verify step past `--expert-mv-max-tokens` (4 sequences at a fixed MTP k = 2: 12 rows)
/// keeps the tiered expert matvec, up to its exact range, instead of the fused op reading the
/// uncached experts in place; prompt steps and plain decode steps keep the matvec's own limit.
#[test]
fn verify_steps_raise_the_expert_matvec_limit() {
    use crate::model::core::expert_mv::{EXACT_MAX_TOKENS, MAX_TOKENS};
    let c4_k2 = [(true, 3); 4];
    assert!(mv_pass(c4_k2, false));
    assert_eq!(mv_tokens(true, MAX_TOKENS, 0), EXACT_MAX_TOKENS);
    assert!(mv_tokens(mv_pass(c4_k2, false), MAX_TOKENS, 0) >= 12);
    // 16 sequences at k = 3: the most a step takes by default
    assert!(mv_tokens(mv_pass([(true, 4); 16], false), MAX_TOKENS, 0) >= 64);
    // Verify groups beside one-token decode groups (sequences without drafts): a verify step.
    assert!(mv_pass([(true, 3), (false, 1), (true, 2)], false));
    // A prompt chunk, alone or beside verify groups, plain decoding, nothing: not one.
    assert!(!mv_pass([(false, 12)], false));
    assert!(!mv_pass([(true, 3), (false, 12)], false));
    assert!(!mv_pass([(false, 1); 16], false));
    assert!(!mv_pass([], false));
    // Other steps keep --expert-mv-max-tokens.
    assert_eq!(mv_tokens(false, MAX_TOKENS, 0), MAX_TOKENS);
    assert_eq!(mv_tokens(false, 16, 64), 16);
    // --glm-verify-mv-max-tokens 8: the limit before #569; never below --expert-mv-max-tokens.
    assert_eq!(mv_tokens(true, MAX_TOKENS, 8), 8);
    assert_eq!(mv_tokens(true, 16, 8), 16);
    assert_eq!(mv_tokens(true, 8, 32), 32);
}

/// #659: with --glm-decode-mv, plain decode steps of one-token groups take the verify limit too,
/// so 9-64 decoding sequences keep the tiered expert matvec; prompt chunks never do, and without
/// the switch nothing changes.
#[test]
fn decode_mv_raises_the_limit_for_plain_decode_only() {
    use crate::model::core::expert_mv::{EXACT_MAX_TOKENS, MAX_TOKENS};
    let c16 = [(false, 1); 16];
    assert!(!mv_pass(c16, false));
    assert_eq!(mv_tokens(mv_pass(c16, false), MAX_TOKENS, 0), MAX_TOKENS);
    assert!(mv_pass(c16, true));
    assert_eq!(
        mv_tokens(mv_pass(c16, true), MAX_TOKENS, 0),
        EXACT_MAX_TOKENS
    );
    // --glm-verify-mv-max-tokens bounds plain decode as it bounds verify steps.
    assert_eq!(mv_tokens(mv_pass(c16, true), MAX_TOKENS, 32), 32);
    // A prompt chunk, alone or beside decode groups, nothing: not one.
    assert!(!mv_pass([(false, 12)], true));
    assert!(!mv_pass([(false, 1), (false, 12)], true));
    assert!(!mv_pass([], true));
    // Verify steps stay verify steps either way.
    assert!(mv_pass([(true, 3), (false, 1)], true));
}

#[test]
fn share_levels_from_the_environment() {
    assert_eq!(share_level_of(None), SHARE_LEVEL_DEFAULT);
    assert_eq!(share_level_of(Some("0")), 0);
    assert_eq!(share_level_of(Some(" 2 ")), 2);
    assert_eq!(share_level_of(Some("3")), 3);
    assert_eq!(SHARE_LEVEL_DEFAULT, 4);
    assert_eq!(share_level_of(Some("9")), SHARE_LEVEL_DEFAULT);
    assert_eq!(share_level_of(Some("x")), SHARE_LEVEL_DEFAULT);
}

#[test]
fn the_qsa_cut_gives_the_later_tokens_fewer() {
    // A 32K prompt's 4th 4096-token step (pools of 4 positions, 4096 listed): rank 0 takes
    // more than half of the tokens, the costs about equal.
    let cut = qsa_cut(4096, 4096, 4);
    assert!((2150..2300).contains(&cut), "{cut}");
    let cost =
        |r: std::ops::Range<usize>| -> f64 { r.map(|i| 3584.0 - (4095 - i) as f64 / 4.0).sum() };
    let (a, b) = (cost(0..cut), cost(cut..4096));
    assert!((a - b).abs() / (a + b) < 0.002, "{a} {b}");
    // Later steps grow less unequal: the cut nears the middle.
    let later = qsa_cut(4096, 6144, 4);
    assert!(later < cut && later > 2048, "{later}");
    // Too few tokens for two shares of 8: the even shares.
    assert_eq!(qsa_cut(15, 4096, 4), 0);
    assert_eq!(qsa_cut(4096, 4096, 0), 0);
    // Every share keeps at least 8 tokens.
    let c = qsa_cut(16, 64, 4);
    assert!(c == 0 || c == 8, "{c}");
}

#[test]
fn draft_rows_takes_the_first_draft_vocab_rows_below_the_head() {
    use super::mtp::draft_rows;
    assert_eq!(draft_rows(0, 154880), 154880);
    assert_eq!(draft_rows(65536, 154880), 65536);
    assert_eq!(draft_rows(154880, 154880), 154880);
    assert_eq!(draft_rows(200000, 154880), 154880);
}

#[test]
fn draft_ids_add_the_number_tokens_past_the_first_rows() {
    use super::mtp::draft_ids;
    let pieces: [&[u8]; 10] = [
        b"a",
        b"1",
        b" the",
        b"12",
        b" 345",
        b"x9",
        b" ",
        b"",
        b"\xe4\xb8\x80",
        b"  7",
    ];
    let piece = |i: u32| pieces[i as usize];
    // The first 3, then the digit-only pieces with at most one leading space.
    assert_eq!(draft_ids(3, 10, piece), Some(vec![0, 1, 2, 3, 4]));
    // No number token past the first rows: just them, so none.
    assert_eq!(draft_ids(5, 10, piece), None);
    // 0 or the whole head: every row.
    assert_eq!(draft_ids(0, 10, piece), None);
    assert_eq!(draft_ids(10, 10, piece), None);
}

/// A GLM-5.3-Flash file of three DSA layers and `nextn` MTP layers with the tensors `names`.
fn tiny(path: &std::path::Path, nextn: u32, experts: u32, names: &[String]) -> GgufFile {
    let tensors: Vec<_> = names.iter().map(|n| (n.clone(), types::F32)).collect();
    tiny_typed(path, nextn, experts, &tensors)
}

/// The tensors of a head file for [`tiny_typed`]'s models, its routed experts of type `experts`.
pub(crate) fn tiny_head(experts: ffi::ggml_type) -> Vec<(String, ffi::ggml_type)> {
    (mtp::HEAD_TENSORS.iter())
        .map(|t| {
            let ty = if t.contains("_exps.") {
                experts
            } else {
                types::F32
            };
            (format!("blk.3.{t}"), ty)
        })
        .collect()
}

/// [`tiny`] with a type (F32 or BF16) per tensor.
pub(crate) fn tiny_typed(
    path: &std::path::Path,
    nextn: u32,
    experts: u32,
    tensors: &[(String, ffi::ggml_type)],
) -> GgufFile {
    let mut w = GgufWriter::new();
    let blocks = 3 + nextn;
    let limits = (0..blocks).map(|il| Value::F32(10.0 + il as f32)).collect();
    w.set("general.architecture", &Value::String("glm5-next".into()))
        .unwrap();
    for (k, v) in [
        ("attention.head_count_kv", Value::U32(1)),
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ("kda.gate_lower_bound", Value::F32(-5.0)),
        ("hyper_connection.epsilon", Value::F32(1e-6)),
        ("swiglu_clamp_exp", Value::Array(limits)),
        ("swiglu_clamp_shexp", Value::F32(7.0)),
    ] {
        w.set(&format!("glm5-next.{k}"), &v).unwrap();
    }
    for (k, v) in [
        ("block_count", blocks),
        ("nextn_predict_layers", nextn),
        ("embedding_length", 16),
        ("context_length", 64),
        ("feed_forward_length", 8),
        ("leading_dense_block_count", 1),
        ("expert_count", experts),
        ("expert_used_count", 2),
        ("expert_gating_func", 2),
        ("attention.head_count", 2),
        ("attention.q_lora_rank", 4),
        ("attention.kv_lora_rank", 4),
        ("attention.key_length_mla", 4),
        ("attention.indexer.head_count", 2),
        ("attention.indexer.key_length", 4),
        ("attention.indexer.top_k", 4),
        ("attention.indexer.kpool", 2),
        ("ssm.conv_kernel", 4),
        ("kda.head_dim", 4),
        ("hyper_connection.count", 4),
        ("hyper_connection.sinkhorn_iterations", 3),
    ] {
        w.set(&format!("glm5-next.{k}"), &Value::U32(v)).unwrap();
    }
    for (name, ty) in tensors {
        let bytes = if *ty == types::BF16 { 8 } else { 16 };
        w.add_tensor(name, *ty, &[2, 2], &vec![0; bytes]).unwrap();
    }
    w.write(path).unwrap();
    GgufFile::open(path).unwrap()
}

/// `--spec-draft` with a GLM-5.3-Flash head of its own file: one that fits the model brings its
/// layer's entries along, any other is refused with the reason.
#[test]
fn a_named_mtp_head_must_fit_the_model() {
    let dir = tempfile::tempdir().unwrap();
    let at = |name: &str| dir.path().join(name);
    let head: Vec<String> = (mtp::HEAD_TENSORS.iter())
        .map(|t| format!("blk.3.{t}"))
        .collect();
    // A model without an MTP layer: its per-layer lists end at layer 2.
    let model = tiny(&at("model.gguf"), 0, 4, &["token_embd.weight".into()]);
    let hp = parse(&model).unwrap();
    let fits = tiny(&at("head.gguf"), 1, 4, &head);
    let arch = hp.arch.mtp_head(&hp, &fits).unwrap();
    let p = arch.as_any().downcast_ref::<Glm5Params>().unwrap();
    assert_eq!(p.clamp_exp, [10.0, 11.0, 12.0, 13.0]);
    assert_eq!(p.clamp_shexp, [7.0; 4]);
    assert!(p.mla[3] && p.nextn == 1);

    let why = |g: &GgufFile| match hp.arch.mtp_head(&hp, g) {
        Ok(_) => panic!("taken"),
        Err(e) => e.to_string(),
    };
    let e = why(&tiny(&at("experts.gguf"), 1, 8, &head));
    assert!(e.contains("expert_count 8 (want 4)"), "{e}");
    let e = why(&tiny(&at("blocks.gguf"), 2, 4, &head[1..]));
    assert!(e.contains("without `blk.3.attn_norm.weight`"), "{e}");
    let e = why(&tiny(&at("none.gguf"), 0, 4, &head));
    assert!(e.contains("0 MTP layers after 3 blocks"), "{e}");
}
