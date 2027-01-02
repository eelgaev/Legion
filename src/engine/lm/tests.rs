use super::*;
use crate::model::core::Hparams;
use crate::model::{gemma4, nemotron_h, qwen4, qwen35};

#[test]
fn qwen4exp_drafts_two_tokens_by_default() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.gguf");
    qwen4::tiny::write(&path, None, 1).unwrap();
    let hp = Hparams::from_gguf(&GgufFile::open(&path).unwrap()).unwrap();
    assert_eq!(hp.arch.default_spec_k(), Some(2));
}

/// The error a file cache note goes on (#1523), wherever in the load the buffer was.
#[test]
fn a_buffer_without_memory_is_an_alloc_error_of_the_load() {
    use crate::ggml::GgmlError;
    use crate::model::core::ModelError;
    let alloc = || GgmlError::Alloc {
        bytes: 1,
        buffer: "CUDA0".into(),
    };
    assert!(LoadError::Ggml(alloc()).is_alloc());
    assert!(LoadError::Model(ModelError::Ggml(alloc())).is_alloc());
    let weights = crate::weights::LoadError::Ggml(alloc());
    assert!(LoadError::Model(ModelError::Load(weights)).is_alloc());
    assert!(!LoadError::Ggml(GgmlError::Init("CUDA0".into())).is_alloc());
    assert!(!LoadError::NoRoom("no room".into()).is_alloc());
}

#[test]
fn the_load_drops_its_page_cache_on_integrated_gpus_only() {
    use crate::ggml::DeviceKind;
    assert!(release_load_cache(false, Some(DeviceKind::IntegratedGpu)));
    assert!(!release_load_cache(true, Some(DeviceKind::IntegratedGpu)));
    assert!(!release_load_cache(false, Some(DeviceKind::Gpu)));
    assert!(!release_load_cache(false, Some(DeviceKind::Cpu)));
    assert!(!release_load_cache(false, None));
}

#[test]
fn qwen4exp_drafts_up_to_eight_on_integrated_gpus() {
    assert_eq!(default_spec_k("qwen4exp", Some(2), true, true, false), 8);
    assert_eq!(default_spec_k("qwen4exp", Some(2), false, true, false), 2);
    assert_eq!(default_spec_k("gemma4", Some(8), true, true, false), 8);
    assert_eq!(default_spec_k("qwen35", None, true, false, false), 4);
    assert_eq!(default_spec_k("qwen35", None, false, true, false), 4);
    // qwen35's own MTP head on an integrated GPU.
    assert_eq!(default_spec_k("qwen35", None, true, true, false), 8);
    assert_eq!(default_spec_k("qwen35moe", None, true, true, false), 8);
}

/// #1467: only the MTP head, only qwen4exp, and only a pair that sums through host memory.
#[test]
fn qwen4exps_head_drafts_four_on_a_pair_without_peer_access() {
    let k = |arch, own, mtp, far| default_spec_k(arch, own, false, mtp, far);
    assert_eq!(k("qwen4exp", Some(2), true, true), 4);
    assert_eq!(k("qwen4exp", Some(2), true, false), 2);
    assert_eq!(k("qwen4exp", Some(2), false, true), 2);
    assert_eq!(k("gemma4", Some(8), true, true), 8);
}

#[test]
fn qwen4exp_windows_the_mtp_head_on_integrated_gpus() {
    assert_eq!(default_mtp_window("qwen4exp", true, true), 32768);
    assert_eq!(default_mtp_window("qwen4exp", true, false), 0);
    assert_eq!(default_mtp_window("qwen4exp", false, true), 0);
    assert_eq!(default_mtp_window("gemma4", true, true), 0);
}

#[test]
fn qwen4exp_mtp_drafts_ungated_on_one_integrated_gpu() {
    let ungated = |arch, mtp, fixed, integrated, single| {
        default_mtp_ungated(arch, mtp, fixed, integrated, single, false)
    };
    assert!(ungated("qwen4exp", true, false, true, true));
    // A discrete GPU, a fixed depth, no MTP head, several GPUs or machines: the gate stays.
    assert!(!ungated("qwen4exp", true, false, false, true));
    assert!(!ungated("qwen4exp", true, true, true, true));
    assert!(!ungated("qwen4exp", false, false, true, true));
    assert!(!ungated("qwen4exp", true, false, true, false));
    // Other architectures keep it until measured.
    assert!(!ungated("qwen35", true, false, true, true));
    assert!(!ungated("gemma4", true, false, true, true));
}

/// `--tp 2` on two GPUs without peer access (#1467): two discrete GPUs, two ranks.
#[test]
fn qwen4exp_mtp_drafts_ungated_on_a_pair_without_peer_access() {
    let far = |arch, mtp, fixed| default_mtp_ungated(arch, mtp, fixed, false, false, true);
    assert!(far("qwen4exp", true, false));
    assert!(!far("qwen4exp", true, true), "a fixed depth");
    assert!(!far("qwen4exp", false, false), "no MTP head");
    assert!(!far("nemochonk", true, false));
}

#[test]
fn block_drafters_draft_ungated_on_one_integrated_gpu() {
    let ungated = |arch, block, fixed, integrated, single| {
        default_block_ungated(arch, block, fixed, integrated, single, false, false)
    };
    assert!(ungated("qwen4exp", true, false, true, true));
    // Not a block drafter, a fixed depth, a discrete GPU, several GPUs or machines: gated.
    assert!(!ungated("qwen4exp", false, false, true, true));
    assert!(!ungated("qwen4exp", true, true, true, true));
    assert!(!ungated("qwen4exp", true, false, false, true));
    assert!(!ungated("qwen4exp", true, false, true, false));
    // Other targets' DFlash commands keep the gate (#1373 is qwen4exp's).
    assert!(!ungated("gemma4", true, false, true, true));
    assert!(!ungated("qwen35", true, false, true, true));
}

/// #1460: a Q4_K Muse Glimmer's DFlash 2 drafter past the gate on one integrated GPU, with short
/// passes from the gate's batch size on; not with another target or a `--spec-max-batch` given.
#[test]
fn muse_block_drafter_drafts_ungated_on_one_integrated_gpu() {
    let muse = crate::model::muse::ARCH;
    let ungated = |block, fixed, integrated, single, one_muse| {
        default_block_ungated(muse, block, fixed, integrated, single, false, one_muse)
    };
    assert!(ungated(true, false, true, true, true));
    assert!(!ungated(true, false, true, true, false));
    assert!(!ungated(false, false, true, true, true), "DFlash 1.0");
    assert!(!ungated(true, true, true, true, true), "a fixed depth");
    assert!(!ungated(true, false, false, true, true), "a discrete GPU");
    assert!(!ungated(true, false, true, false, true), "several GPUs");

    let from = default_short_block_from;
    let some = Some(MUSE_DFLASH_MAX_BATCH);
    assert_eq!(from(muse, true, false, true, true), some);
    assert_eq!(from(muse, false, false, true, true), None);
    assert_eq!(from(muse, true, true, true, true), None);
    assert_eq!(from(muse, true, false, false, true), None);
    assert_eq!(from(muse, true, false, true, false), None);
    assert_eq!(from("qwen4exp", true, false, true, true), None);
}

#[test]
fn mostly_q4k_takes_a_mixed_file() {
    use crate::ggml::types;
    let mixed = |il: usize| Some(if il < 2 { types::Q5_K } else { types::Q4_K });
    assert!(mostly_q4k(6, mixed));
    assert!(!mostly_q4k(4, mixed), "half");
    assert!(!mostly_q4k(6, |_| Some(types::Q8_0)));
    assert!(!mostly_q4k(6, |_| None));
}

/// Held take-ins by default: not where a pair with peer access splits the drafter (#1428).
#[test]
fn split_drafters_hold_take_ins_by_default_without_peer_access_only() {
    assert!(default_hold_take_ins(true, false, false));
    assert!(default_hold_take_ins(false, true, false));
    assert!(!default_hold_take_ins(false, true, true));
    assert!(!default_hold_take_ins(false, false, false));
}

/// Plain steps are timed first for Muse Glimmer past the gate on such a pair only: not for
/// Flash-Next's DFlash 2, one GPU, a pair with peer access or a gated drafter (#1428).
#[test]
fn plain_steps_are_timed_first_where_muse_is_ungated_on_a_far_pair() {
    assert_eq!(plain_steps_from(true, true, 8), Some(8));
    assert_eq!(plain_steps_from(false, true, 8), None);
    assert_eq!(plain_steps_from(true, false, 8), None);
}

/// `--tp 2` on two GPUs without peer access: two discrete GPUs, two ranks.
#[test]
fn muse_block_drafter_drafts_ungated_on_a_pair_without_peer_access() {
    let far =
        |arch, block, fixed| default_block_ungated(arch, block, fixed, false, false, true, false);
    assert!(far("muse-glimmer", true, false));
    assert!(!far("muse-glimmer", false, false), "not a block drafter");
    assert!(!far("muse-glimmer", true, true), "a fixed depth");
    assert!(!far("gemma4", true, false));
    assert!(
        !far("qwen4exp", true, false),
        "its DFlash 2 is not measured on a pair"
    );
}

#[test]
fn ds41_dspark_drafts_only_for_one_decoding_sequence() {
    let ds41 = crate::model::deepseek41::ARCH;
    assert_eq!(default_dspark_max_batch(ds41, true), Some(2));
    // Another drafter, another target: the general gate.
    assert_eq!(default_dspark_max_batch(ds41, false), None);
    assert_eq!(default_dspark_max_batch("qwen4exp", true), None);
    // Muse's default is not this one's.
    assert_eq!(default_max_batch(ds41, true, true, false, true), None);
}

/// #1408: a DeepSeek-V4.1-Flash target's DSpark drafter drafts a fixed 3 below its gate; not
/// at a fixed depth already, nor for other drafters or targets.
#[test]
fn ds41_dspark_drafts_a_fixed_depth_below_the_gate() {
    let ds41 = crate::model::deepseek41::ARCH;
    assert_eq!(
        default_dspark_fixed_k(ds41, true, false),
        Some(DS41_DSPARK_K)
    );
    assert_eq!(default_dspark_fixed_k(ds41, true, true), None);
    assert_eq!(default_dspark_fixed_k(ds41, false, false), None);
    for arch in [
        "qwen4exp",
        "qwen35moe",
        "gemma4",
        "glm-dsa",
        crate::model::muse::ARCH,
    ] {
        assert_eq!(default_dspark_fixed_k(arch, true, false), None);
    }
}

/// #1414: a NemoChonk target's MTP head drafts its ceiling below the gate, from 2 sequences on
/// nothing; not at a fixed depth already, nor for other drafters or targets.
#[test]
fn nemochonk_mtp_drafts_a_fixed_depth_below_the_gate() {
    let nc = crate::model::nemochonk::ARCH;
    assert!(nemochonk_mtp_fixed_below_gate(nc, true, false));
    assert!(!nemochonk_mtp_fixed_below_gate(nc, true, true));
    assert!(!nemochonk_mtp_fixed_below_gate(nc, false, false));
    assert_eq!(default_nemochonk_mtp_max_batch(nc, true), Some(2));
    assert_eq!(default_nemochonk_mtp_max_batch(nc, false), None);
    assert!(nemochonk_mtp_gated_everywhere(nc));
    for arch in [
        "qwen4exp",
        "qwen35moe",
        "gemma4",
        crate::model::deepseek41::ARCH,
    ] {
        assert!(!nemochonk_mtp_fixed_below_gate(arch, true, false));
        assert_eq!(default_nemochonk_mtp_max_batch(arch, true), None);
        assert!(!nemochonk_mtp_gated_everywhere(arch));
    }
}

#[test]
fn muse_dflash_has_its_own_max_batch_default() {
    let muse = crate::model::muse::ARCH;
    assert_eq!(
        default_max_batch(muse, true, true, false, true),
        Some(MUSE_DFLASH_MAX_BATCH)
    );
    assert!(MUSE_DFLASH_MAX_BATCH > crate::spec::DEFAULT_MAX_BATCH);
    // Not DFlash, drafts one by one, a fixed depth, not one integrated GPU: the general 8.
    assert_eq!(default_max_batch(muse, false, true, false, true), None);
    assert_eq!(default_max_batch(muse, true, false, false, true), None);
    assert_eq!(default_max_batch(muse, true, true, true, true), None);
    assert_eq!(default_max_batch(muse, true, true, false, false), None);
    // Other models keep theirs.
    assert_eq!(default_max_batch("qwen4exp", true, true, false, true), None);
    assert_eq!(default_max_batch("gemma4", true, true, false, true), None);
}

/// #1377: a Muse Glimmer target's DFlash drafter (one pass, adaptive depth, one integrated GPU)
/// drafts two deep past its gate; elsewhere the gate drafts nothing.
#[test]
fn muse_dflash_gated_depth_default() {
    let muse = crate::model::muse::ARCH;
    assert_eq!(
        default_gated_depth(muse, true, true, false, true),
        Some(MUSE_DFLASH_GATED_DEPTH)
    );
    assert_eq!(default_gated_depth(muse, false, true, false, true), None);
    assert_eq!(default_gated_depth(muse, true, false, false, true), None);
    assert_eq!(default_gated_depth(muse, true, true, true, true), None);
    assert_eq!(default_gated_depth(muse, true, true, false, false), None);
    assert_eq!(
        default_gated_depth("qwen4exp", true, true, false, true),
        None
    );
}

#[test]
fn draft_head_type_flag_wins_over_the_default() {
    use crate::model::core::DraftHeadType as T;
    assert!(draft_head_q8(T::Q8_0, "qwen4exp", false, false));
    assert!(!draft_head_q8(T::Model, "qwen35", true, true));
    assert!(!draft_head_q8(T::Model, "qwen4exp", true, true));
    assert!(!draft_head_q8(T::Auto, "qwen4exp", false, true));
    assert!(draft_head_q8(T::Auto, "qwen35", true, false));
    assert!(!draft_head_q8(T::Auto, "qwen35", false, true));
}

#[test]
fn qwen35_mtp_head_runs_as_q8_on_integrated_gpus() {
    assert!(default_mtp_head_q8("qwen35", true, false));
    assert!(default_mtp_head_q8("qwen35moe", true, false));
    assert!(!default_mtp_head_q8("qwen35", false, true));
    // qwen4exp: only a head shipped 16-bit (the NVFP4 checkpoint's own, #823); the released
    // Q8_0 head GGUF stays as stored.
    assert!(!default_mtp_head_q8("qwen4exp", true, false));
    assert!(default_mtp_head_q8("qwen4exp", true, true));
    assert!(!default_mtp_head_q8("qwen4exp", false, true));
    assert!(!default_mtp_head_q8("gemma4", true, true));
}

#[test]
fn only_16_and_32_bit_floats_are_wide() {
    use crate::ggml::types;
    for ty in [types::BF16, types::F16, types::F32] {
        assert!(wide_float(ty));
    }
    for ty in [types::Q8_0, types::Q4_K, types::Q6_K, types::I8] {
        assert!(!wide_float(ty));
    }
}

#[test]
fn mtp_lm_head_auto_is_q4_for_a_wide_qwen4exp_head_on_integrated_gpus() {
    use crate::spec::DraftLmHead::{Auto, Model, Q4};
    assert_eq!(mtp_lm_head(Auto, "qwen4exp", true, true), Q4);
    // A quantized output head (the GGUF), a discrete GPU, another arch: as stored.
    assert_eq!(mtp_lm_head(Auto, "qwen4exp", true, false), Model);
    assert_eq!(mtp_lm_head(Auto, "qwen4exp", false, true), Model);
    assert_eq!(mtp_lm_head(Auto, "qwen35", true, true), Model);
    // An explicit choice wins.
    assert_eq!(mtp_lm_head(Model, "qwen4exp", true, true), Model);
    assert_eq!(mtp_lm_head(Q4, "qwen35", false, false), Q4);
}

/// `--tp 2 --spec mtp` on two GPUs without peer access drafts with the small copies by itself (#1467).
#[test]
fn flash_next_drafts_on_copies_on_a_pair_without_peer_access() {
    use crate::model::core::DraftHeadType as T;
    use crate::spec::DraftLmHead::{Auto, Model, Q4};
    let far = drafts_on_copies("qwen4exp", false, true);
    assert!(far && drafts_on_copies("qwen4exp", true, false));
    assert_eq!(mtp_lm_head(Auto, "qwen4exp", far, true), Q4);
    assert!(draft_head_q8(T::Auto, "qwen4exp", far, true));
    // An explicit choice wins, and a quantized head stays as stored.
    assert_eq!(mtp_lm_head(Model, "qwen4exp", far, true), Model);
    assert!(!draft_head_q8(T::Model, "qwen4exp", far, true));
    assert_eq!(mtp_lm_head(Auto, "qwen4exp", far, false), Model);
    assert!(!draft_head_q8(T::Auto, "qwen4exp", far, false));
    // Other discrete GPUs and other models: as before.
    assert!(!drafts_on_copies("qwen4exp", false, false));
    assert!(!drafts_on_copies("qwen35", false, true));
}

#[test]
fn gemma4_drafts_up_to_eight_tokens_by_default() {
    // The depth policy (`crate::spec::depth`) picks fewer where verify rows cost.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.gguf");
    gemma4::tiny::write(&path, 1).unwrap();
    let hp = Hparams::from_gguf(&GgufFile::open(&path).unwrap()).unwrap();
    assert_eq!(hp.arch.default_spec_k(), Some(8));
}

#[test]
fn other_architectures_use_the_engine_draft_default() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.gguf");
    for arch in ["qwen35", "nemotron_h_moe"] {
        match arch {
            // Dense and MoE Qwen3.5/3.6 share the same Arch implementation.
            "qwen35" => qwen35::tiny::write(&path, &Default::default()).unwrap(),
            "nemotron_h_moe" => nemotron_h::tiny::write(&path, 1).unwrap(),
            _ => unreachable!(),
        }
        let hp = Hparams::from_gguf(&GgufFile::open(&path).unwrap()).unwrap();
        assert_eq!(hp.arch.default_spec_k(), None, "{arch}");
        assert_eq!(hp.arch.default_spec_k().unwrap_or(4), 4, "{arch}");
    }
}

/// Long prompts' micro-chunks: about two per stage, 256-token steps, 2048..=4096 tokens.
#[test]
fn long_prompts_pick_their_micro_chunk() {
    let long = LongPrompts::default();
    // 10K tokens: 2 GPUs 10291 / 4 -> 2816; 4 GPUs -> the 2048 floor.
    assert_eq!(long.micro_for(10291, 2), 2816);
    assert_eq!(long.micro_for(10291, 4), 2048);
    // A 64K step keeps the full micro-chunk.
    assert_eq!(long.micro_for(65536, 2), 4096);
    assert_eq!(long.micro_for(65536, 4), 4096);
    // One stage, or adapting off: always the configured one.
    assert_eq!(long.micro_for(3000, 1), 4096);
    let fixed = LongPrompts {
        micro_per_stage: 0.0,
        ..long
    };
    assert_eq!(fixed.micro_for(10291, 2), 4096);
    // A configured micro-chunk under the floor stays the cap.
    let small = LongPrompts {
        micro: 1024,
        ..long
    };
    assert_eq!(small.micro_for(10291, 2), 1024);
}

/// Gateless experts on one GPU (NemoChonk): lent steps stay at the cap even when
/// `--max-batch-tokens` is bigger than the long steps (the plan takes the bigger of the two).
#[test]
fn lent_steps_keep_their_cap_past_max_batch_tokens() {
    let max_batch_tokens = 16384;
    let open = LongPrompts::default();
    assert_eq!(open.lent_step_cap, usize::MAX);
    let planned = |lp: &LongPrompts| lp.alone_tokens.max(lp.batch_tokens).max(max_batch_tokens);
    assert_eq!(open.lent_budget(planned(&open)), 262144);
    let mut capped = open;
    capped.cap_lent_steps(4096);
    assert_eq!((capped.batch_tokens, capped.alone_tokens), (4096, 4096));
    // The long steps alone would plan 4096, but --max-batch-tokens 16384 raises it: capped.
    assert_eq!(planned(&capped), 16384);
    assert_eq!(capped.lent_budget(planned(&capped)), 4096);
    // A host tier pass is capped too; smaller budgets pass through.
    assert_eq!(capped.lent_budget(9000), 4096);
    assert_eq!(capped.lent_budget(1024), 1024);
    // A second cap only lowers it.
    capped.cap_lent_steps(8192);
    assert_eq!(capped.lent_step_cap, 4096);
}

/// #1430: ggml's `mul_mat_id` keeps 4 bytes a token in shared memory: 24,576 tokens on the
/// 99 KiB of an RTX 4090 or a GB10 and the 96 KiB of a V100, in whole 1,024-token steps.
#[test]
fn mmid_token_cap_fits_shared_memory() {
    assert_eq!(mmid_token_cap(101_376), 24576);
    assert_eq!(mmid_token_cap(98_304), 24576);
    assert_eq!(mmid_token_cap(49_152), 12288);
    assert_eq!(mmid_token_cap(3_000), 0);
    for smem in [49_152, 98_304, 101_376, 232_448] {
        assert!(mmid_token_cap(smem) * MMID_BYTES_PER_TOKEN <= smem);
    }
}

/// #1430: on one stage a lone long prompt's step (262,144 tokens by default) and the batches
/// beside decoding are capped, plain steps under the cap keep their sizes; over several
/// stages only micro-chunks over the cap change.
#[test]
fn mmid_cap_bounds_one_stage_steps_and_micro_chunks() {
    let base = LmConfig::new("m.gguf", DeviceChoice::Cuda);
    let mut one = base.clone();
    assert!(cap_mmid_steps(&mut one, 1, 24576));
    assert_eq!(one.long_prompts.alone_tokens, 24576);
    assert_eq!(one.long_prompts.batch_tokens, 24576);
    assert_eq!(one.long_prompts.lent_step_cap, 24576);
    assert_eq!(one.max_batch_tokens, base.max_batch_tokens.min(24576));
    assert_eq!(one.prefill_chunk, base.prefill_chunk.min(24576));
    assert_eq!(one.long_prompts.micro, base.long_prompts.micro);
    // Capped already: nothing changes.
    assert!(!cap_mmid_steps(&mut one, 1, 24576));

    let mut big = base.clone();
    big.max_batch_tokens = 32768;
    big.prefill_chunk = 32768;
    cap_mmid_steps(&mut big, 1, 24576);
    assert_eq!((big.max_batch_tokens, big.prefill_chunk), (24576, 24576));

    // Several stages: the steps keep their sizes (their graphs hold micro-chunks).
    let mut two = base.clone();
    assert!(!cap_mmid_steps(&mut two, 2, 24576));
    assert_eq!(two.long_prompts, base.long_prompts);
    two.long_prompts.micro = 32768;
    two.pipeline_micro = 32768;
    assert!(cap_mmid_steps(&mut two, 2, 24576));
    assert_eq!((two.long_prompts.micro, two.pipeline_micro), (24576, 24576));
    assert_eq!(
        two.long_prompts.alone_tokens,
        base.long_prompts.alone_tokens
    );
    // A step of several prompts is one graph (micro-chunks split a lone prompt only): the
    // batch is capped, a lone prompt's chunks and lent steps keep their sizes.
    let mut multi = base.clone();
    multi.max_batch_tokens = 65536;
    multi.prefill_chunk = 32768;
    assert!(cap_mmid_steps(&mut multi, 2, 24576));
    assert_eq!(multi.max_batch_tokens, 24576);
    assert_eq!(multi.prefill_chunk, 32768);
    assert_eq!(multi.long_prompts, base.long_prompts);

    // Several stages with --pipeline-micro 0: plain steps are whole graphs, capped as on one
    // stage, lent steps too.
    let mut nomicro = base.clone();
    nomicro.pipeline_micro = 0;
    nomicro.max_batch_tokens = 32768;
    nomicro.prefill_chunk = 32768;
    assert!(cap_mmid_steps(&mut nomicro, 2, 24576));
    assert_eq!(nomicro.pipeline_micro, 0);
    assert_eq!(
        (nomicro.max_batch_tokens, nomicro.prefill_chunk),
        (24576, 24576)
    );
    assert_eq!(nomicro.long_prompts.alone_tokens, 24576);
    assert_eq!(nomicro.long_prompts.batch_tokens, 24576);
    assert_eq!(nomicro.long_prompts.lent_step_cap, 24576);
    assert!(!cap_mmid_steps(&mut nomicro, 2, 24576));
}
/// `--short-prompt-tokens` (#579): short prompts borrow the cache for staging, by default for
/// GLM-5.3-Flash over several stages and one GPU with routing-gated prompt steps (#37), and only
/// below `--long-prompt-tokens`.
#[test]
fn short_prompts_borrow_the_cache_for_staging() {
    // Qwen, Gemma and one-stage GLM without a gate: off.
    assert_eq!(short_prompt_default(false, 4, false), 0);
    assert_eq!(short_prompt_default(true, 1, false), 0);
    assert_eq!(short_prompt_default(true, 4, false), GLM_SHORT_PROMPT);
    assert_eq!(GLM_SHORT_PROMPT, crate::residency::STAGE_MIN_TOKENS);
    // One GPU with routing-gated steps.
    assert_eq!(short_prompt_default(false, 1, true), SHORT_GATE_PROMPT);
    assert_eq!(short_prompt_default(true, 4, true), GLM_SHORT_PROMPT);
    assert_eq!(SHORT_GATE_PROMPT, crate::residency::STAGE_MIN_TOKENS);
    // GLM's and DeepSeek's own graphs keep the fused op in a short lend.
    assert!(!short_gate_on(true));
    // The bounded tier only with RAM slots for at least half of each layer's experts.
    assert!(short_gate_ram(320, 512));
    assert!(short_gate_ram(256, 512));
    assert!(!short_gate_ram(255, 512));
    assert!(!short_gate_ram(111, 512));
    // A short lend's steps stage past every small step's own kernels.
    let floor = crate::residency::experts::short_stage_min();
    assert!(floor > crate::model::core::expert_mv::max_tokens());
    assert!(floor > crate::residency::cpu_share::ops::MAX_TOKENS as i64);
    assert!(floor <= crate::residency::STAGE_MIN_TOKENS as i64);
    assert_eq!(LongPrompts::default().short_from(), None);
    let with = |short: usize, min: usize| LongPrompts {
        short_min_tokens: Some(short),
        min_tokens: min,
        ..LongPrompts::default()
    };
    assert_eq!(with(0, 2048).short_from(), None);
    assert_eq!(with(128, 2048).short_from(), Some(128));
    // At or above the long-prompt threshold, a prompt is a long one.
    assert_eq!(with(2048, 2048).short_from(), None);
    assert_eq!(with(4096, 2048).short_from(), None);
}

/// `--short-image-tokens` (#1369): prompts with images borrow the cache for staging by
/// default over several stages, on the shared expert graph only, and only below
/// `--long-prompt-tokens`.
#[test]
fn image_prompts_borrow_the_cache_over_several_stages() {
    assert_eq!(short_image_default(2, true), SHORT_IMAGE_PROMPT);
    assert_eq!(short_image_default(4, true), SHORT_IMAGE_PROMPT);
    // One GPU, or GLM's and DeepSeek's own graphs: off.
    assert_eq!(short_image_default(1, true), 0);
    assert_eq!(short_image_default(2, false), 0);
    assert_eq!(LongPrompts::default().short_image_from(), None);
    let with = |image: usize, min: usize| LongPrompts {
        short_image_tokens: Some(image),
        min_tokens: min,
        ..LongPrompts::default()
    };
    assert_eq!(with(0, 2048).short_image_from(), None);
    assert_eq!(with(384, 2048).short_image_from(), Some(384));
    assert_eq!(with(384, 0).short_image_from(), None);
    assert_eq!(with(2048, 2048).short_image_from(), None);
}

/// #37: short prompts borrow the cache by default only where the prompt steps are
/// routing-gated: one stage with a route gate and no split waits (`--prefill-stage-pieces`,
/// which the residency's gate does not take either).
#[test]
fn short_lends_need_route_gated_steps() {
    assert!(short_gate_steps(8704, 0, 1));
    assert!(short_gate_steps(8704, crate::residency::STAGE_PIECES, 1));
    // Split waits: the steps wait for every uncached expert's copy, not gated.
    assert!(!short_gate_steps(8704, 4, 1));
    // No route gate, or several stages.
    assert!(!short_gate_steps(0, 0, 1));
    assert!(!short_gate_steps(8704, 0, 2));
    // So the default stays off there.
    let gated = short_gate_steps(8704, 4, 1);
    assert_eq!(short_prompt_default(false, 1, gated), 0);
}

/// `--long-micro-even`: micro_for's count of micro-chunks, of equal size in whole KV blocks.
#[test]
fn even_micro_chunks_share_a_step_out() {
    let long = LongPrompts {
        even: true,
        ..LongPrompts::default()
    };
    // The cut the executor makes with a micro-chunk size: full ones, then the rest.
    let cut = |tokens: usize, micro: usize| -> Vec<usize> {
        (0..tokens)
            .step_by(micro)
            .map(|at| micro.min(tokens - at))
            .collect()
    };
    // 123K over 2 GPUs: 30 x 4096 and 320 by default; 31 of 4032 and the rest evenly.
    let step = 123_200;
    assert_eq!(cut(step, long.micro_for(step, 2)).len(), 31);
    assert_eq!(*cut(step, long.micro_for(step, 2)).last().unwrap(), 320);
    let even = long.even_micro(step, 2);
    assert_eq!(even, 4032);
    let parts = cut(step, even);
    assert_eq!(parts.len(), 31);
    assert_eq!(*parts.last().unwrap(), 2240);
    // 10K over 2 GPUs (10,291 tokens left, a 10,240-token step to the last whole block):
    // 4 x 2560 rather than the default's 3 x 2816 and 1792 (sized from the tokens left);
    // over 4 GPUs 5 x 2048 either way.
    assert_eq!(long.even_micro(10_240, 2), 2560);
    assert_eq!(long.even_micro(10_240, 4), 2048);
    // 18K over 2 GPUs: 5 micro-chunks either way, of 3712 (the last 3584) not 4096 and 2048.
    assert_eq!(long.micro_for(18_432, 2), 4096);
    assert_eq!(long.even_micro(18_432, 2), 3712);
    assert_eq!(cut(18_432, 3712), vec![3712, 3712, 3712, 3712, 3584]);
    // Every size: never more micro-chunks than micro_for's, never more than its size, whole
    // blocks.
    for tokens in (1..140_000).step_by(97) {
        for stages in [1, 2, 4] {
            let cap = long.micro_for(tokens, stages);
            let m = long.even_micro(tokens, stages);
            assert!(m <= cap && m > 0, "{tokens} {stages}: {m} vs {cap}");
            assert!(
                cut(tokens, m).len() <= cut(tokens, cap).len(),
                "{tokens} {stages}"
            );
            if tokens > cap {
                assert_eq!(m % crate::model::core::KV_BLOCK, 0);
            }
        }
    }
    // Pipelining off stays off.
    let off = LongPrompts { micro: 0, ..long };
    assert_eq!(off.even_micro(10_240, 2), 0);
}

#[test]
fn ring_steps_are_whole_batches_on_integrated_gpus_unless_set() {
    let mut cfg = LmConfig::new("m.gguf", DeviceChoice::Cpu);
    cfg.max_batch_tokens = 1024;
    assert_eq!(ring_step(&cfg, true), 1024);
    assert_eq!(ring_step(&cfg, false), PREFILL_CHUNK);
    cfg.prefill_chunk = 256;
    assert_eq!(ring_step(&cfg, false), 256);
    // --prefill-chunk given: that on every device.
    cfg.ring_step = Some(384);
    assert_eq!(ring_step(&cfg, true), 384);
    assert_eq!(ring_step(&cfg, false), 384);
}

/// #1132: rings too big for the context get shorter steps, halved down to the floor; a step
/// that fits stays, and none fitting keeps the step (the fit check refuses as before).
#[test]
fn ring_steps_shrink_only_until_the_context_fits() {
    assert_eq!(fitting_ring_step(4096, 512, |_| true), 4096);
    assert_eq!(fitting_ring_step(4096, 512, |s| s <= 2048), 2048);
    assert_eq!(fitting_ring_step(4096, 512, |s| s <= 600), 512);
    assert_eq!(fitting_ring_step(4096, 512, |_| false), 4096);
    // Whole KV blocks: 4160 / 2 = 2080 rounds down to 2048.
    assert_eq!(fitting_ring_step(4160, 512, |s| s < 4160), 2048);
    // Never below the floor, never longer than asked.
    assert_eq!(fitting_ring_step(512, 512, |_| false), 512);
    assert_eq!(fitting_ring_step(300, 512, |_| false), 300);
}

/// #1217: with a Gemma 4 tower the sliding-window rings hold its largest image (1,120 tokens)
/// in one step; without one (0) the ring steps as before. Gemma 4 31B (a 1,024-position
/// window, 819,200 bytes a position over its sliding layers at F16): 512-token steps grow
/// from 1,600 to 2,240 positions, 500 MiB a sequence; 2,048- and 4,096-token steps (a GPU
/// sharing the host's memory) already hold it.
#[test]
fn rings_hold_the_largest_image() {
    assert_eq!(ring_hold(512, 0, 0), 512);
    assert_eq!(ring_hold(512, 3, 0), 512);
    assert_eq!(ring_hold(2, 3, 0), 4);
    assert_eq!(ring_hold(512, 3, 1120), 1120);
    assert_eq!(ring_hold(2048, 3, 1120), 2048);
    let positions = |step, image| KvRing::for_window(1024, ring_hold(step, 3, image), 16);
    assert_eq!(positions(512, 0).positions(), 1600);
    assert_eq!(positions(512, 1120).positions(), 2240);
    assert_eq!((2240 - 1600) * 819_200, 500 << 20);
    for step in [2048, 4096] {
        assert_eq!(positions(step, 1120), positions(step, 0));
    }
    assert_eq!(positions(2048, 1120).positions(), 3136);
    assert_eq!(positions(4096, 1120).positions(), 5184);
    // Rings sized so hold the image step, text-sized ones do not.
    assert!(positions(512, 1120).holds(1024, 1120));
    assert!(!positions(512, 0).holds(1024, 1120));
}

/// #1488: where an image's step reads its window before it writes over it (`--tp` on one
/// machine), images leave the rings of 512-token steps as they are for text, so the chat
/// history keeps the 500 MiB a sequence they took. The ring still has a cell for each token of
/// the largest image; only one past a full window of more than 576 tokens reads early.
#[test]
fn images_leave_tensor_parallel_rings_at_the_text_size() {
    let ring = |image, early| {
        KvRing::for_window(1024, ring_hold(512, 3, ring_image(1024, image, early)), 4)
    };
    assert_eq!(ring(1120, true), ring(0, true));
    assert_eq!(ring(1120, true).positions(), 1600);
    assert_eq!(ring(1120, false).positions(), 2240);
    // `--tp 2` under `--attention auto`, which picks paged attention for one GPU: the rings
    // stayed the image's there. One GPU's own rings hold the image, paged or not.
    for paged in [true, false] {
        let on = |tp, compact| ring(1120, reads_window_early(tp, paged, compact)).positions();
        assert_eq!(on(true, false), 1600, "paged {paged}");
        assert_eq!((on(true, true), on(false, false)), (2240, 2240));
    }
    let r = ring(1120, true);
    assert!(r.reads_early(1024, 1024, 1120) && r.reads_early(1024, 100_000, 577));
    assert!(!r.reads_early(1024, 100_000, 576) && !r.reads_early(1024, 480, 1120));
    // Text steps, verify steps and a prompt's first step never do.
    assert!(!r.reads_early(1024, 100_000, 512) && !r.reads_early(1024, 0, 1120));
    // Short steps and a small window: the image alone sizes the ring, a cell per token.
    for (window, step, image) in [(8, 2, 1120), (1024, 2, 1120), (1024, 512, 4096)] {
        let r = KvRing::for_window(
            window,
            ring_hold(step, 3, ring_image(window, image, true)),
            1,
        );
        assert!(r.positions() >= image, "{window} {step} {image}");
    }
}

/// `--tp` plans dense Gemma 4 here, and sizes the cache itself: other architectures, Gemma 4
/// with experts, drafter models and `--kv-cache-tokens` are load errors (before any GPU is
/// looked for).
#[test]
fn tensor_parallelism_rejects_what_it_does_not_support() {
    let dir = tempfile::tempdir().unwrap();
    let (qwen, gemma) = (dir.path().join("qwen.gguf"), dir.path().join("gemma.gguf"));
    qwen35::tiny::write(&qwen, &Default::default()).unwrap();
    gemma4::tiny::write(&gemma, 1).unwrap();
    let plan = |path: &std::path::Path, cfg: LmConfig| {
        layout::Layout::plan(&cfg, &GgufFile::open(path).unwrap())
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default()
    };
    let mut tp = LmConfig::new("unused", DeviceChoice::Cuda);
    tp.tp = 2;
    let e = plan(&qwen, tp.clone());
    assert!(e.contains("not this setup of qwen35"), "{e}");
    // The tiny Gemma 4 has routed experts (as the 26B-A4B).
    let e = plan(&gemma, tp.clone());
    assert!(e.contains("gemma4 with experts"), "{e}");
    let mut drafter = tp.clone();
    drafter.spec.kind = crate::spec::SpecKind::Dflash;
    let e = plan(&gemma, drafter);
    assert!(e.contains("not a drafter model"), "{e}");
    tp.kv_cache_tokens = Some(8192);
    let e = plan(&gemma, tp.clone());
    assert!(e.contains("not with --kv-cache-tokens"), "{e}");
    // Managed memory takes a given size (the plan then stops at the experts, as above).
    tp.kv_memory = KvMemory::Managed;
    let e = plan(&gemma, tp);
    assert!(
        !e.contains("--kv-cache-tokens") && e.contains("experts"),
        "{e}"
    );
}

#[test]
fn managed_kv_memory_needs_ggml_unified_memory_set() {
    assert!(check_kv_memory(KvMemory::Device, None).is_ok());
    assert!(check_kv_memory(KvMemory::Managed, Some("1")).is_ok());
    for v in [None, Some("0"), Some("")] {
        let e = check_kv_memory(KvMemory::Managed, v).unwrap_err();
        assert!(e.contains(UNIFIED_MEMORY_ENV), "{e}");
    }
}

#[test]
fn kv_pool_leaves_room_on_shared_memory() {
    use crate::ggml::DeviceKind;
    assert_eq!(
        kv_headroom(COMPUTE_HEADROOM, DeviceKind::Gpu, 8192, UMA_HEADROOM),
        COMPUTE_HEADROOM
    );
    let gib = 1usize << 30;
    // 16 GiB for the OS beside the compute headroom, the fixed buffers and 1.5 GiB per 1K
    // step tokens.
    assert_eq!(
        kv_headroom(
            COMPUTE_HEADROOM,
            DeviceKind::IntegratedGpu,
            1024,
            UMA_HEADROOM
        ),
        (2 + 16 + 2) * gib + gib * 3 / 2
    );
    assert_eq!(
        kv_headroom(
            COMPUTE_HEADROOM,
            DeviceKind::IntegratedGpu,
            4096,
            UMA_HEADROOM
        ),
        (2 + 16 + 2 + 6) * gib
    );
    assert_eq!(
        LmConfig::new("m.gguf", DeviceChoice::Cuda).uma_free,
        UMA_HEADROOM
    );
}

#[test]
fn uma_free_moves_only_the_shared_memory_reserve() {
    use crate::ggml::DeviceKind;
    let gib = 1usize << 30;
    // --uma-free-gib 8 (#1172): the OS's share drops by 8 GiB, the step buffers' stays.
    assert_eq!(
        kv_headroom(COMPUTE_HEADROOM, DeviceKind::IntegratedGpu, 4096, 8 * gib),
        (2 + 8 + 2 + 6) * gib
    );
    assert_eq!(
        kv_headroom(COMPUTE_HEADROOM, DeviceKind::IntegratedGpu, 4096, 0),
        (2 + 2 + 6) * gib
    );
    // Discrete GPUs keep only the compute headroom.
    assert_eq!(
        kv_headroom(COMPUTE_HEADROOM, DeviceKind::Gpu, 4096, 8 * gib),
        COMPUTE_HEADROOM
    );
}

#[test]
fn keep_vram_free_only_on_discrete_gpus() {
    use crate::ggml::DeviceKind;
    let gib = 1usize << 30;
    assert_eq!(reserve_on(DeviceKind::Gpu, gib), gib);
    assert_eq!(reserve_on(DeviceKind::IntegratedGpu, gib), 0);
    assert_eq!(reserve_on(DeviceKind::Cpu, gib), 0);
    let cfg = LmConfig::new("m.gguf", DeviceChoice::Cuda);
    assert_eq!(cfg.keep_vram_free, 0);
    assert!(!cfg.compute_headroom_auto);
}

#[test]
fn explicit_kv_pool_never_takes_the_keep_vram_free() {
    let gib = 1usize << 30;
    // #1399: with --keep-vram-free a given pool past the fit is refused, naming both.
    assert_eq!(kv_explicit(200, Some(200), false, gib), Ok(200));
    assert_eq!(kv_explicit(300, None, false, gib), Ok(300));
    let e = kv_explicit(300, Some(200), false, gib).unwrap_err();
    assert!(
        e.contains(&format!("--kv-cache-tokens {}", 300 * KV_BLOCK)),
        "{e}"
    );
    assert!(e.contains("--keep-vram-free (1024 MiB)"), "{e}");
    assert!(
        e.contains(&format!("room for {} tokens", 200 * KV_BLOCK)),
        "{e}"
    );
}

#[test]
fn reserve_most_ctx_counts_the_host_tier() {
    // #1399: without a host tier the VRAM-only estimate, as before.
    assert_eq!(reserve_most_ctx(100, 0, 0), 100 * KV_BLOCK);
    assert_eq!(reserve_most_ctx(100, 0, 3), 100 * KV_BLOCK - 3);
    // The host tier's blocks count with the fitting GPU blocks before the draft's tokens.
    assert_eq!(reserve_most_ctx(100, 50, 3), 150 * KV_BLOCK - 3);
    assert_eq!(reserve_most_ctx(0, 0, 3), 0);
}

#[test]
fn lent_micro_cap_never_runs_the_full_step_into_the_reserve() {
    // As before without a reserve: the full step fits, a cap, or too small for one.
    assert_eq!(lent_micro_cap(4096, 4096, false), 0);
    assert_eq!(lent_micro_cap(4096, 1280, false), 1280);
    assert_eq!(lent_micro_cap(4096, 256, false), 0);
    // #1399: with --keep-vram-free short of the smallest chunk, the smallest, not the full one.
    assert_eq!(lent_micro_cap(4096, 256, true), MIN_LENT_MICRO);
    assert_eq!(lent_micro_cap(4096, 1280, true), 1280);
    assert_eq!(lent_micro_cap(MIN_LENT_MICRO, 256, true), 0);
}

#[test]
fn lend_free_never_counts_the_keep_vram_free() {
    use crate::ggml::DeviceKind;
    let gib = 1usize << 30;
    // #1399: no reserve, as before.
    assert_eq!(lend_free(8 * gib, gib, DeviceKind::Gpu, 0), 7 * gib);
    assert_eq!(lend_free(8 * gib, gib, DeviceKind::Gpu, 2 * gib), 5 * gib);
    // Only on discrete GPUs.
    assert_eq!(
        lend_free(8 * gib, gib, DeviceKind::IntegratedGpu, 2 * gib),
        7 * gib
    );
    assert_eq!(lend_free(gib, gib, DeviceKind::Gpu, 2 * gib), 0);
}

#[test]
fn keep_vram_free_is_never_spent_by_the_context_floor() {
    // Without a reserve the floor raises a short pool as before; with one the load refuses.
    assert!(!reserve_spent(0, 100, 200));
    assert!(reserve_spent(1 << 30, 100, 200));
    assert!(!reserve_spent(1 << 30, 200, 200));
}

#[test]
fn auto_headroom_only_where_measured() {
    let mut cfg = LmConfig::new("m.gguf", DeviceChoice::Cuda);
    // Not asked for: never.
    assert!(!auto_headroom_fit(&cfg, false, true));
    cfg.compute_headroom_auto = true;
    assert!(auto_headroom_fit(&cfg, false, true));
    // Not beside the expert cache, not on a GPU sharing the host's memory.
    assert!(!auto_headroom_fit(&cfg, true, true));
    assert!(!auto_headroom_fit(&cfg, false, false));
    // Not with a given pool, a given host tier, managed memory or tensor parallelism.
    let with = |f: &dyn Fn(&mut LmConfig)| {
        let mut c = cfg.clone();
        f(&mut c);
        auto_headroom_fit(&c, false, true)
    };
    assert!(!with(&|c| c.kv_cache_tokens = Some(65536)));
    assert!(!with(&|c| c.kv_host_tokens = Some(65536)));
    assert!(with(&|c| c.kv_host_tokens = Some(0)));
    assert!(!with(&|c| c.kv_memory = KvMemory::Managed));
    assert!(!with(&|c| c.tp = 2));
    // Where it would measure, asked for or not.
    let mut plain = LmConfig::new("m.gguf", DeviceChoice::Cuda);
    assert!(auto_headroom_applies(&plain, false, true));
    plain.kv_cache_tokens = Some(65536);
    assert!(!auto_headroom_applies(&plain, false, true));
}

#[test]
fn headroom_sums_saturate() {
    use crate::ggml::DeviceKind;
    assert_eq!(
        kv_headroom(usize::MAX, DeviceKind::IntegratedGpu, 4096, usize::MAX),
        usize::MAX
    );
    assert_eq!(auto_headroom_bytes(usize::MAX, 1, 1, 1, 1), usize::MAX);
    assert_eq!(
        auto_headroom_blocks(&[(1 << 30, usize::MAX, 1 << 20)], usize::MAX, 100, 1),
        None
    );
}

#[test]
fn auto_headroom_sizes_the_pool_to_what_the_steps_leave() {
    let mib = 1usize << 20;
    let gib = 1usize << 30;
    // Two kept prompt graphs, a decode and a verify batch, the MTP head's passes, the vision
    // tower's scratch and the margin.
    assert_eq!(
        auto_headroom_bytes(300 * mib, 50 * mib, 0, 0, 0),
        650 * mib + AUTO_MARGIN
    );
    assert_eq!(
        auto_headroom_bytes(300 * mib, 50 * mib, 80 * mib, 20 * mib, 100 * mib),
        850 * mib + AUTO_MARGIN
    );
    // One GPU, 4 GiB free beside a 1 GiB headroom: 3 GiB of 1 MiB blocks.
    let per = mib;
    let one = [(4 * gib, gib, per)];
    assert_eq!(auto_headroom_blocks(&one, 0, usize::MAX, 64), Some(3072));
    // --keep-vram-free 1G takes another GiB.
    assert_eq!(auto_headroom_blocks(&one, gib, usize::MAX, 64), Some(2048));
    // At most the automatic pool, at least a context.
    assert_eq!(auto_headroom_blocks(&one, 0, 1000, 64), Some(1000));
    assert_eq!(auto_headroom_blocks(&one, 0, 10, 64), Some(64));
    // The tightest stage decides; a context that does not fit: none.
    let two = [(4 * gib, gib, per), (3 * gib, gib, per)];
    assert_eq!(auto_headroom_blocks(&two, 0, usize::MAX, 64), Some(2048));
    assert_eq!(auto_headroom_blocks(&one, gib, usize::MAX, 2049), None);
    assert_eq!(
        auto_headroom_blocks(&[(gib, gib, per)], 0, usize::MAX, 1),
        None
    );
}

#[test]
fn auto_headroom_finds_the_largest_fitting_context() {
    // Step buffers that grow with the context as the KV cache does (a gathered quantized
    // cache on a 6 GB card): 5 GiB free, 1 MiB of KV and 0.5 MiB of buffers per 16 tokens.
    let mib = 1usize << 20;
    let fits = |ctx: usize| -> Result<bool, ()> {
        let blocks = ctx.div_ceil(16);
        Ok(blocks * mib + blocks * mib / 2 <= 5 * 1024 * mib)
    };
    let most = largest_fitting(135_168, 1024, fits).unwrap();
    assert_eq!(most % 1024, 0);
    assert!(fits(most).unwrap() && !fits(most + 1024).unwrap(), "{most}");
    // None fits, or the search stops at the asked context (exclusive).
    assert_eq!(largest_fitting(65_536, 1024, |_| Ok::<_, ()>(false)), Ok(0));
    assert_eq!(
        largest_fitting(65_536, 1024, |_| Ok::<_, ()>(true)),
        Ok(64_512)
    );
    // Errors pass through.
    assert_eq!(
        largest_fitting(65_536, 1024, |_| Err::<bool, _>("x")),
        Err("x")
    );
    // An unaligned asked context: the last aligned one below it is tried too.
    assert_eq!(
        largest_fitting(2_500, 1024, |c| Ok::<_, ()>(c <= 2_048)),
        Ok(2_048)
    );
    assert_eq!(
        largest_fitting(2_048, 1024, |c| Ok::<_, ()>(c <= 2_048)),
        Ok(1_024)
    );
    let e = auto_no_room(135_168, 0, 0, 0);
    assert!(
        e.contains("more than could be allocated") && e.contains("fits is 0"),
        "{e}"
    );
    // The error names the largest context and the measured need.
    let e = auto_no_room(135_168, 45_056, 11_498 * mib, 1024 * mib);
    assert!(
        e.contains("135168-token") && e.contains("fits is 45056"),
        "{e}"
    );
    assert!(e.contains("11498 MiB") && e.contains("(1024 MiB)"), "{e}");
}

#[test]
fn compute_headroom_sizes_the_kv_reserve() {
    use crate::ggml::DeviceKind;
    let gib = 1usize << 30;
    let mib = 1usize << 20;
    // The default is the old fixed 2 GiB, so default loads size the pool as before.
    assert_eq!(COMPUTE_HEADROOM, 2 * gib);
    assert_eq!(
        LmConfig::new("m.gguf", DeviceChoice::Cuda).compute_headroom,
        COMPUTE_HEADROOM
    );
    // --compute-headroom on a discrete GPU: all of the reserve, whatever the step or kept
    // graphs.
    for h in [128 * mib, 512 * mib, gib, 3 * gib] {
        assert_eq!(kv_headroom(h, DeviceKind::Gpu, 8192, UMA_HEADROOM), h);
        assert_eq!(
            kv_headroom_step(h, DeviceKind::Gpu, 16384, UMA_HEADROOM, 1, true),
            h
        );
    }
    // On a GPU sharing the host's memory it replaces only the fixed 2 GiB: the OS's share and
    // the step charge stay.
    assert_eq!(
        kv_headroom(512 * mib, DeviceKind::IntegratedGpu, 4096, UMA_HEADROOM) + 2 * gib,
        kv_headroom(
            COMPUTE_HEADROOM,
            DeviceKind::IntegratedGpu,
            4096,
            UMA_HEADROOM
        ) + 512 * mib
    );
    assert_eq!(
        kv_headroom(0, DeviceKind::IntegratedGpu, 4096, 0),
        (2 + 6) * gib
    );
    // A smaller reserve leaves more of the same free memory to the pool: 1.5 GiB more room at
    // 512 MiB on a discrete GPU; a reserve above the free memory leaves none.
    let free = 6 * gib;
    let room = |h: usize| free.saturating_sub(kv_headroom(h, DeviceKind::Gpu, 512, UMA_HEADROOM));
    assert_eq!(room(512 * mib) - room(COMPUTE_HEADROOM), 3 * gib / 2);
    assert_eq!(room(8 * gib), 0);
}

#[test]
fn tower_scratch_is_kept_free_of_the_pool_with_every_expert_in_vram() {
    use crate::ggml::DeviceKind::{Gpu, IntegratedGpu};
    let s = 649usize << 20;
    // Every expert in a discrete GPU: the first stage keeps the tower's largest image's scratch.
    assert_eq!(tower_kv_reserve(ExpertMode::Device, Gpu, 0, s), s);
    // The tower runs on the first stage's GPU only.
    assert_eq!(tower_kv_reserve(ExpertMode::Device, Gpu, 1, s), 0);
    // The cache's and the kept step graphs' budgets keep it instead.
    assert_eq!(tower_kv_reserve(ExpertMode::Cache, Gpu, 0, s), 0);
    assert_eq!(tower_kv_reserve(ExpertMode::Host, Gpu, 0, s), 0);
    // A GPU sharing the host's memory: the OS's share covers it, the fit is unchanged.
    assert_eq!(tower_kv_reserve(ExpertMode::Device, IntegratedGpu, 0, s), 0);
    // No GPU tower (none loaded, or the CPU's): the fit is unchanged.
    assert_eq!(tower_kv_reserve(ExpertMode::Device, Gpu, 0, 0), 0);
}

#[test]
fn tower_loads_before_the_pool_on_a_discrete_gpu_only() {
    use crate::ggml::DeviceKind;
    assert!(tower_before_kv(Some(DeviceKind::Gpu)));
    assert!(!tower_before_kv(Some(DeviceKind::IntegratedGpu)));
    assert!(!tower_before_kv(None));
}

#[test]
fn request_timings_split_prompt_and_decode() {
    let t0 = Instant::now();
    let first = t0 + std::time::Duration::from_millis(500);
    let end = first + std::time::Duration::from_secs(2);
    let (p, d) = done_timings(t0, Some(first), end, 21);
    assert!((p.unwrap() - 0.5).abs() < 1e-9);
    assert!((d.unwrap() - 10.0).abs() < 1e-9);
    assert_eq!(done_timings(t0, None, end, 0), (None, None));
    assert_eq!(done_timings(t0, Some(first), end, 1).1, None);
}

#[test]
fn moe_kernel_auto_by_gpu_and_residency() {
    use crate::model::core::MoeKernel;
    let r = resolve_moe_kernel;
    // A GPU sharing the host's memory, every expert in device memory: ggml's MMQ while the
    // op only has Volta's MMA, the op once it runs on m16n8k16.
    assert_eq!(
        r(MoeKernel::Auto, ExpertMode::Device, true, Some(12), false),
        MoeKernel::Graph
    );
    assert_eq!(
        r(MoeKernel::Auto, ExpertMode::Device, true, Some(12), true),
        MoeKernel::Auto
    );
    // Discrete sm_80+ GPUs, Volta, host experts, the CPU: as asked.
    assert_eq!(
        r(MoeKernel::Auto, ExpertMode::Device, false, Some(12), false),
        MoeKernel::Auto
    );
    assert_eq!(
        r(MoeKernel::Auto, ExpertMode::Device, false, Some(7), false),
        MoeKernel::Auto
    );
    assert_eq!(
        r(MoeKernel::Auto, ExpertMode::Cache, true, Some(12), false),
        MoeKernel::Auto
    );
    assert_eq!(
        r(MoeKernel::Auto, ExpertMode::Device, true, None, false),
        MoeKernel::Auto
    );
    // An explicit choice stays.
    assert_eq!(
        r(MoeKernel::Fused, ExpertMode::Device, true, Some(12), false),
        MoeKernel::Fused
    );
    assert_eq!(
        r(MoeKernel::Graph, ExpertMode::Device, true, Some(12), true),
        MoeKernel::Graph
    );
}

#[test]
fn step_defaults_per_device() {
    assert_eq!(
        default_max_batch_tokens(DeviceChoice::Cuda, true),
        MAX_BATCH_TOKENS_INTEGRATED
    );
    assert_eq!(
        default_max_batch_tokens(DeviceChoice::Cuda, false),
        MAX_BATCH_TOKENS
    );
    assert_eq!(
        default_max_batch_tokens(DeviceChoice::Cpu, true),
        MAX_BATCH_TOKENS
    );
    assert_eq!(default_prefill_chunk(DeviceChoice::Cuda, true, 4096), 4096);
    assert_eq!(
        default_prefill_chunk(DeviceChoice::Cuda, true, 256),
        PREFILL_CHUNK
    );
    assert_eq!(
        default_prefill_chunk(DeviceChoice::Cuda, false, 4096),
        PREFILL_CHUNK
    );
    assert_eq!(
        default_prefill_chunk(DeviceChoice::Cpu, true, 4096),
        PREFILL_CHUNK
    );
}

#[test]
fn auto_kv_pool_is_capped_on_shared_memory() {
    let ctx = 262_144 / KV_BLOCK;
    assert_eq!(auto_kv_want(16, ctx, false, false), 16 * ctx);
    assert_eq!(auto_kv_want(16, ctx, false, true), ctx);
    // A context longer than the cap is still one context.
    assert_eq!(auto_kv_want(16, 2 * ctx, false, true), 2 * ctx);
    let small = 8192 / KV_BLOCK;
    assert_eq!(auto_kv_want(16, small, false, true), 16 * small);
    assert_eq!(
        auto_kv_want(16, small, true, false),
        CACHE_KV_TOKENS.div_ceil(KV_BLOCK)
    );
}

#[test]
fn kv_floor_never_overrides_the_reserve_on_shared_memory() {
    assert_eq!(
        kv_floor(100, 64, false, true, false, Default::default()).ok(),
        Some(100)
    );
    // Discrete GPUs: an automatic pool is raised to one context, as before.
    assert_eq!(
        kv_floor(10, 64, false, false, false, Default::default()).ok(),
        Some(64)
    );
    // A given size below a context, anywhere: an error (not the fit's: a retry cannot help).
    assert!(matches!(
        kv_floor(10, 64, true, false, false, Default::default()),
        Err(LoadError::Device(_))
    ));
    // Shared memory: no silent raise past the reserve.
    let e = kv_floor(10, 64, false, true, false, Default::default()).unwrap_err();
    assert!(matches!(e, LoadError::Device(_)), "{e}");
    assert!(e.to_string().contains("--ctx-size"), "{e}");
    // The model's native context (no --ctx-size): in full or an error, never raised past
    // what fits; the error names what fits and the options.
    assert_eq!(
        kv_floor(100, 64, false, false, true, Default::default()).ok(),
        Some(100)
    );
    let e = kv_floor(10, 64, false, false, true, Default::default()).unwrap_err();
    // The fit's own error: a GPU vision tower's room can make it fit (#1214).
    assert!(matches!(e, LoadError::NoRoom(_)), "{e}");
    let e = e.to_string();
    for part in [
        "native context of 4096",
        "room for 640",
        "--ctx-size 640",
        "q8_0",
        "--tp",
    ] {
        assert!(e.contains(part), "{part}: {e}");
    }
}

mod chat_text;
mod hc_inject_kl;
mod hc_norm_fma_kl;
mod hc_quant;
mod kv_quant_kl;
mod pair_out_kl;
mod ple_ops_kl;
mod stage_trim;

#[test]
fn explicit_kv_pool_respects_the_reserve_on_shared_memory() {
    assert_eq!(kv_explicit(100, Some(200), true, 0), Ok(100));
    assert_eq!(kv_explicit(300, None, true, 0), Ok(300));
    // Discrete GPUs: the user's call.
    assert_eq!(kv_explicit(300, Some(200), false, 0), Ok(300));
    let e = kv_explicit(300, Some(200), true, 0).unwrap_err();
    assert!(e.contains("room for"), "{e}");
    // The automatic path's hint no longer points at --kv-cache-tokens.
    assert!(
        !kv_floor(10, 64, false, true, false, Default::default())
            .unwrap_err()
            .to_string()
            .contains("--kv-cache-tokens")
    );
}

#[test]
fn draft_vocab_applies_to_qwen4exp_qwen35_and_glm_mtp_and_dflash_only() {
    assert_eq!(draft_vocab_unused(0, false, false, "gemma4", 1000), None);
    assert_eq!(
        draft_vocab_unused(65536, true, false, "glm5-next", 154880),
        None
    );
    assert!(draft_vocab_unused(154880, true, false, "glm5-next", 154880).is_some());
    assert_eq!(
        draft_vocab_unused(65536, true, false, "qwen4exp", 248320),
        None
    );
    assert_eq!(
        draft_vocab_unused(65536, true, false, "qwen35", 248320),
        None
    );
    assert_eq!(
        draft_vocab_unused(65536, true, false, "qwen35moe", 248320),
        None
    );
    assert!(draft_vocab_unused(65536, true, false, "gemma4", 262144).is_some());
    assert!(draft_vocab_unused(65536, false, false, "qwen4exp", 248320).is_some());
    assert!(draft_vocab_unused(248320, true, false, "qwen4exp", 248320).is_some());
    // A DFlash drafter borrows the target's head, whatever the architecture.
    assert_eq!(
        draft_vocab_unused(131072, false, true, "qwen35", 248320),
        None
    );
    assert_eq!(
        draft_vocab_unused(131072, false, true, "gemma4", 262144),
        None
    );
    assert!(draft_vocab_unused(248320, false, true, "qwen35", 248320).is_some());
}

#[test]
fn draft_vocab_list_applies_to_the_qwen4exp_mtp_head_on_one_machine() {
    assert_eq!(draft_vocab_list_unused(true, false, "qwen4exp", true), None);
    assert!(
        draft_vocab_list_unused(false, false, "qwen4exp", true)
            .unwrap()
            .contains("without --spec mtp")
    );
    assert!(draft_vocab_list_unused(true, false, "glm5-next", true).is_some());
    assert!(draft_vocab_list_unused(true, false, "qwen35", true).is_some());
    assert!(
        draft_vocab_list_unused(true, false, "qwen4exp", false)
            .unwrap()
            .contains("one machine")
    );
}

#[test]
fn draft_vocab_list_applies_to_dflash_drafters_on_one_machine() {
    assert_eq!(draft_vocab_list_unused(false, true, "qwen4exp", true), None);
    assert_eq!(draft_vocab_list_unused(false, true, "qwen35", true), None);
    assert!(
        draft_vocab_list_unused(false, true, "qwen4exp", false)
            .unwrap()
            .contains("one machine")
    );
}

#[test]
fn a_dflash_list_that_cannot_be_read_is_left_to_the_drafter() {
    // Not fatal here: the drafter decides once it knows whether it borrows the head.
    let e = dflash_list_rows("builtin", 0, 1000).unwrap_err();
    assert!(e.starts_with("--spec-draft-vocab-list: "), "{e}");
    assert!(dflash_list_rows("/nonexistent/list.txt", 0, 1000).is_err());
    let rows = dflash_list_rows("builtin", 0, crate::spec::draft_vocab::QWEN4_VOCAB).unwrap();
    assert!(rows.is_some_and(|r| !r.is_empty()));
}

#[test]
fn mtp_lm_head_applies_to_qwen4exp_qwen35_and_glm_only() {
    use crate::spec::DraftLmHead::{Auto, Model, Q4};
    for arch in ["qwen4exp", "qwen35", "qwen35moe", "glm5-next"] {
        assert!(mtp_lm_head_unused(Q4, arch).is_none(), "{arch}");
    }
    for arch in ["gemma4", "deepseek4"] {
        assert!(mtp_lm_head_unused(Q4, arch).is_some(), "{arch}");
        assert!(mtp_lm_head_unused(Model, arch).is_none(), "{arch}");
        // The default warns about nothing.
        assert!(mtp_lm_head_unused(Auto, arch).is_none(), "{arch}");
    }
}

#[test]
fn glm_skips_its_mtp_layer_when_not_drafting() {
    let names = [
        "token_embd.weight",
        "blk.0.attn_norm.weight",
        "blk.44.ffn_down_exps.weight",
        "blk.45.nextn.eh_proj.weight",
        "blk.45.ffn_down_exps.weight",
        "output.weight",
    ];
    assert_eq!(
        unused_mtp_tensors(names, "glm5-next", 45, false),
        ["blk.45.nextn.eh_proj.weight", "blk.45.ffn_down_exps.weight"]
    );
    // Drafting with it, or another architecture: nothing skipped.
    assert!(unused_mtp_tensors(names, "glm5-next", 45, true).is_empty());
    assert!(unused_mtp_tensors(names, "qwen35moe", 45, false).is_empty());
    assert!(unused_mtp_tensors(names, "qwen4exp", 45, false).is_empty());
}

/// A model's own MTP layer stays unread when `--spec-draft` names the head (#1394).
#[test]
fn a_named_head_leaves_the_models_own_mtp_layer_unread() {
    let names = [
        "token_embd.weight",
        "blk.39.ffn_down_exps.weight",
        "blk.40.nextn.eh_proj.weight",
        "blk.40.ffn_down_exps.weight",
        "output.weight",
    ];
    for arch in ["qwen4exp", "glm5-next"] {
        assert_eq!(
            replaced_mtp_tensors(names, arch, 40, true),
            ["blk.40.nextn.eh_proj.weight", "blk.40.ffn_down_exps.weight"],
            "{arch}"
        );
    }
    // No named head, or another architecture: nothing skipped.
    assert!(replaced_mtp_tensors(names, "qwen4exp", 40, false).is_empty());
    assert!(replaced_mtp_tensors(names, "glm5-next", 40, false).is_empty());
    assert!(replaced_mtp_tensors(names, "qwen35moe", 40, true).is_empty());
}

/// Placement budgets the head `--spec-draft` names, not the model's own (#1394): the model's
/// MTP layer leaves the planned tensors; the named head's tensors (all of them, as
/// `load_mtp` loads them) count on the stage its load puts them on.
#[test]
fn placement_budgets_the_named_mtp_head() {
    let t = |name: &str, size: u64| crate::gguf::TensorInfo {
        name: name.into(),
        ggml_type: crate::ggml::types::F32,
        shape: vec![size / 4],
        file_index: 0,
        offset: 0,
        size,
    };
    let model = vec![
        t("token_embd.weight", 100),
        t("blk.39.ffn_down_exps.weight", 10),
        t("blk.40.nextn.eh_proj.weight", 20),
        t("blk.40.ffn_down_exps.weight", 30),
        t("output.weight", 100),
    ];
    let names =
        |v: &[crate::gguf::TensorInfo]| v.iter().map(|t| t.name.clone()).collect::<Vec<_>>();
    assert_eq!(
        names(&without_replaced_head(model.clone(), "qwen4exp", 40, true)),
        [
            "token_embd.weight",
            "blk.39.ffn_down_exps.weight",
            "output.weight"
        ]
    );
    // No named head, or another architecture: the model's tensors as they are.
    assert_eq!(
        without_replaced_head(model.clone(), "qwen4exp", 40, false),
        model
    );
    assert_eq!(
        without_replaced_head(model.clone(), "qwen35moe", 40, true),
        model
    );

    // A head GGUF with its own embeddings and an extra lower block: everything lands on the
    // last stage (1 of 2), as `Layout::mtp_device_stage` puts it, the embeddings included.
    let head = vec![
        t("token_embd.weight", 100),
        t("blk.3.attn_norm.weight", 7),
        t("blk.40.nextn.eh_proj.weight", 200),
        t("output.weight", 100),
    ];
    let last = |_: &str| Some(1);
    assert_eq!(layout::mtp_stage_bytes(&head, last, 1), 407);
    assert_eq!(layout::mtp_stage_bytes(&head, last, 0), 0);
    // A tensor the load keeps in host memory counts on no stage.
    let host_embd = |n: &str| (n != "token_embd.weight").then_some(1);
    assert_eq!(layout::mtp_stage_bytes(&head, host_embd, 1), 307);
}

/// The sizes of a GLM-5.3-Flash `--spec-draft` head are those of the tensors `load_mtp` loads:
/// without its copies of the embeddings and the output head where the model has them.
#[test]
fn a_named_heads_shared_copies_count_only_when_loaded() {
    use crate::ggml::types;
    use crate::model::glm5next::tests::{tiny_head, tiny_typed};
    let dir = tempfile::tempdir().unwrap();
    let block = tiny_head(types::BF16);
    let mut all = block.clone();
    all.extend(
        NAMED_HEAD_SHARED
            .iter()
            .map(|n| (n.to_string(), types::F32)),
    );
    let head = dir.path().join("head.gguf");
    tiny_typed(&head, 1, 4, &all);
    let counted = |model: &[&str]| {
        let path = dir.path().join("model.gguf");
        let model: Vec<_> = model.iter().map(|n| (n.to_string(), types::F32)).collect();
        let gguf = tiny_typed(&path, 0, 4, &model);
        let hp = Hparams::from_gguf(&gguf).unwrap();
        let mut cfg = LmConfig::new(&path, DeviceChoice::Cpu);
        cfg.spec.kind = crate::spec::SpecKind::Mtp;
        cfg.spec.draft = Some(head.clone());
        let named = named_mtp_head(&cfg, &gguf, &hp).unwrap().unwrap();
        let mut names: Vec<String> = named.into_iter().map(|t| t.name).collect();
        names.sort();
        names
    };
    let want = |extra: &[&str]| {
        let mut names: Vec<String> = block.iter().map(|t| t.0.clone()).collect();
        names.extend(extra.iter().map(|n| n.to_string()));
        names.sort();
        names
    };
    assert_eq!(counted(NAMED_HEAD_SHARED), want(&[]));
    // What the model lacks loads from the head's file.
    assert_eq!(
        counted(&["token_embd.weight", "output.weight"]),
        want(&["output_norm.weight"])
    );
}

/// A qwen4exp `--spec-draft` head may carry only its MTP block and the shared tensors (#1394):
/// the forms of Basalt packs, safetensors heads and head GGUFs pass, anything else is refused
/// by name.
#[test]
fn a_named_head_carries_only_its_mtp_block() {
    // A Basalt pack's / a safetensors head's synthetic head: the block alone.
    assert_eq!(
        named_head_problem(
            ["blk.40.nextn.eh_proj.weight", "blk.40.ffn_down_exps.weight"],
            40
        ),
        None
    );
    // A head GGUF with its own embeddings and output head (Flash-Next's unshared head).
    assert_eq!(
        named_head_problem(
            [
                "token_embd.weight",
                "blk.48.nextn.eh_proj.weight",
                "output.weight"
            ],
            48
        ),
        None
    );
    // A lower or a later block, an unknown tensor, no block at all: refused, naming it.
    let lower = named_head_problem(["blk.40.nextn.eh_proj.weight", "blk.0.attn_q.weight"], 40);
    assert!(lower.unwrap().contains("`blk.0.attn_q.weight`"));
    let later = named_head_problem(["blk.40.nextn.eh_proj.weight", "blk.41.attn_q.weight"], 40);
    assert!(later.unwrap().contains("`blk.41.attn_q.weight`"));
    let other = named_head_problem(["blk.40.nextn.eh_proj.weight", "rope_freqs.weight"], 40);
    assert!(other.unwrap().contains("`rope_freqs.weight`"));
    assert!(named_head_problem(["output.weight"], 40).is_some());
}

/// `--spec mtp` without `--spec-k` drafts with the MTP head: `k` is still 0 when the load
/// decides which tensors to skip, before it gets its default.
#[test]
fn mtp_drafts_before_spec_k_gets_its_default() {
    let mut spec = SpecConfig::default();
    assert!(!drafts_with_mtp_head(&spec));
    spec.kind = crate::spec::SpecKind::Mtp;
    spec.k = 0;
    assert!(drafts_with_mtp_head(&spec));
    spec.k = 3;
    assert!(drafts_with_mtp_head(&spec));
}

/// `--glm-parallel-decode` drafts with the MTP head or not at all (#669).
#[test]
fn glm_par_drafts_with_the_mtp_head_only() {
    use crate::spec::SpecKind;
    let mut spec = SpecConfig::default();
    assert!(glm_par_spec_refusal(&spec).is_none());
    spec.kind = SpecKind::Mtp;
    assert!(glm_par_spec_refusal(&spec).is_none());
    for kind in [SpecKind::Ngram, SpecKind::Suffix, SpecKind::Dflash] {
        spec.kind = kind;
        assert!(glm_par_spec_refusal(&spec).is_some(), "{kind:?}");
    }
}

/// A parallel step's logits rows: a row per sequence and prompt slot, `k + 1` per sequence
/// verifying `k` drafts, at most a step's tokens (#669).
#[test]
fn glm_par_out_rows_grow_with_verify_rows() {
    let max = crate::model::glm5next::par::MAX_TOKENS;
    assert_eq!(glm_par_out_rows(4, PREFILL_SLOTS, None), 4 + PREFILL_SLOTS);
    assert_eq!(glm_par_out_rows(0, PREFILL_SLOTS, None), 1 + PREFILL_SLOTS);
    assert_eq!(
        glm_par_out_rows(4, PREFILL_SLOTS, Some(0)),
        4 + PREFILL_SLOTS
    );
    assert_eq!(
        glm_par_out_rows(4, PREFILL_SLOTS, Some(2)),
        3 * (4 + PREFILL_SLOTS)
    );
    assert_eq!(glm_par_out_rows(256, PREFILL_SLOTS, Some(4)), max);
}

/// `--glm-parallel-decode`: steps of at most 512 tokens, and prompts of 128 tokens or more in
/// steps of `--glm-prompt-step` over the lent expert cache (#686); 512 keeps the short-prompt
/// lend's chunks.
#[test]
fn glm_par_prompts_borrow_the_cache_for_long_steps() {
    use crate::model::glm5next::par::{MAX_TOKENS, PROMPT_TOKENS};
    let mut cfg = LmConfig::new("m.gguf", DeviceChoice::Cuda);
    assert_eq!(cfg.glm_prompt_step, PROMPT_TOKENS);
    glm_par_steps(&mut cfg);
    assert_eq!(cfg.max_batch_tokens, MAX_TOKENS);
    assert_eq!(cfg.prefill_chunk, MAX_TOKENS);
    assert_eq!((cfg.pipeline_micro, cfg.pipeline_prompt), (0, 0));
    assert_eq!(cfg.kv_host_tokens, Some(0));
    let long = cfg.long_prompts;
    assert_eq!(long.min_tokens, GLM_SHORT_PROMPT);
    assert_eq!(long.batch_tokens, 2048);
    assert_eq!(long.alone_tokens, 2048);
    // The startup measures a step of `micro` tokens for what a lend frees.
    assert_eq!(long.micro, 2048);
    assert_eq!(long.short_from(), None);

    let mut cfg = LmConfig::new("m.gguf", DeviceChoice::Cuda);
    cfg.glm_prompt_step = 512;
    glm_par_steps(&mut cfg);
    let long = cfg.long_prompts;
    assert_eq!(long.min_tokens, usize::MAX);
    assert_eq!(long.micro, MAX_TOKENS);
    assert_eq!(long.short_from(), Some(GLM_SHORT_PROMPT));
    assert_eq!(cfg.max_batch_tokens, MAX_TOKENS);
}

/// The tensor-parallel fit's margin grows with the prompt tokens a step can take.
#[test]
fn tp_margin_grows_with_batch_tokens() {
    const MIB: usize = 1 << 20;
    assert_eq!(tp_margin(512), 512 * MIB);
    assert_eq!(tp_margin(1024), 512 * MIB);
    assert_eq!(tp_margin(2048), 640 * MIB);
    assert_eq!(tp_margin(4096), 896 * MIB);
}

#[test]
fn mtp_window_applies_to_paged_dense_heads_only() {
    let on = |n| mtp_window_check(n, "qwen4exp", true, false, 262_144);
    assert_eq!(
        on(0),
        MtpWindow {
            window: 0,
            note: None
        }
    );
    assert_eq!(
        on(32_768),
        MtpWindow {
            window: 32_768,
            note: None
        }
    );
    // A tiny window applies, with a note.
    let tiny = on(16);
    assert_eq!(tiny.window, 16);
    assert!(tiny.note.is_some());
    // The whole context, Gemma 4, a gather path, a sparse head: off, with a reason.
    for c in [
        on(262_144),
        mtp_window_check(32_768, "gemma4", true, false, 262_144),
        mtp_window_check(32_768, "qwen4exp", false, false, 262_144),
        mtp_window_check(32_768, "qwen4exp", true, true, 262_144),
    ] {
        assert_eq!(c.window, 0, "{c:?}");
        assert!(c.note.is_some(), "{c:?}");
    }
}

#[test]
fn iq4_nl_caches_need_whole_super_blocks_per_gpu_under_tp() {
    use crate::model::core::{KvType, KvTypes};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.gguf");
    gemma4::tiny::write(&path, 1).unwrap();
    let hp = Hparams::from_gguf(&GgufFile::open(&path).unwrap()).unwrap();
    let iq4 = KvTypes {
        k: KvType::Q8_0,
        v: KvType::Iq4Nl,
    };
    // The tiny model's sliding-window layers: 2 KV heads of 128, one per GPU: 128 values.
    let e = tp_cache_rows_fit(&hp, iq4, 2).unwrap_err();
    assert!(e.contains("layer 0") && e.contains("128 values"), "{e}");
    // Other types need no such rows; neither does one GPU's whole row of 256 values.
    let q = KvTypes {
        k: KvType::Q8_0,
        v: KvType::Q4_0,
    };
    assert!(tp_cache_rows_fit(&hp, q, 2).is_ok());
    assert!(tp_cache_rows_fit(&hp, iq4, 1).is_ok());
}

#[test]
fn a_lone_long_prompt_steps_past_the_shared_batch() {
    // Alone, a 123K prompt is one step (one pipeline fill and drain); with sequences decoding
    // the step stays at the batch size they wait for.
    let long = LongPrompts::default();
    assert!(long.alone_tokens >= 131072);
    assert!(long.alone_tokens > long.batch_tokens);
    assert_eq!(long.batch_tokens, 65536);
}

/// The startup report's placement is the load's own: its stages' layers are `Layout::plan`'s,
/// and each stage's weight bytes are the tensors the layout puts on that stage's device.
#[test]
fn load_report_placement_matches_the_layout() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.gguf");
    qwen35::tiny::write(&path, &Default::default()).unwrap();
    let cfg = LmConfig {
        model_name: Some("tiny".into()),
        ctx_size: 256,
        threads: 1,
        max_seqs: 2,
        layer_split: vec![1, 3],
        ..LmConfig::new(&path, DeviceChoice::Cpu)
    };
    let gguf = GgufFile::open(&path).unwrap();
    let layout = layout::Layout::plan(&cfg, &gguf).unwrap();
    let engine = LmEngine::load(cfg).unwrap();
    let report = engine.load_report();
    let ranges: Vec<_> = report.stages.iter().map(|s| s.layers.clone()).collect();
    let planned: Vec<_> = layout.stages.iter().map(|(_, r)| r.clone()).collect();
    assert_eq!(ranges, planned);
    assert_eq!(ranges, vec![0..1, 1..3, 3..4]);
    let mut bytes = vec![0u64; planned.len()];
    for t in gguf.tensors() {
        if let Some(s) = layout.device_stage(&t.name) {
            bytes[s] += t.size;
        }
    }
    let weights: Vec<u64> = report.stages.iter().map(|s| s.weights).collect();
    assert_eq!(weights, bytes);
    // On the CPU every tensor is some stage's: none left out.
    let total: u64 = gguf.tensors().iter().map(|t| t.size).sum();
    assert_eq!(weights.iter().sum::<u64>(), total);
    for s in &report.stages {
        assert_eq!(s.device, "CPU");
        assert_eq!(s.kv_tokens, report.kv.device_tokens);
        assert!(s.free_bytes.is_none());
    }
    // Layer 0 is a recurrent (DeltaNet) layer: no KV on its stage, states only.
    assert_eq!(report.stages[0].kv_bytes, 0);
    assert!(report.stages[0].states_bytes > 0);
    assert!(report.stages[2].kv_bytes > 0);
    assert_eq!(report.kv.ctx_size, 256);
    assert!(!report.kv.native);
    assert_eq!(report.kv.host_tokens, 0);
    assert_eq!(report.kv.types, "f16/f16");
    assert!(report.ngram.is_none());
}

#[test]
fn saved_states_go_to_host_memory_with_the_expert_cache_on_discrete_gpus() {
    // The default with the expert cache on discrete GPUs (#441).
    assert!(saved_states_host(true, true, 8, true, 1, None));
    // `--prefix-states-vram` keeps them in VRAM.
    assert!(!saved_states_host(true, true, 8, true, 1, Some(true)));
    // Without the expert cache, on integrated GPUs or the CPU, under tensor parallelism, with
    // no saved slots or a model without recurrent state: unchanged.
    assert!(!saved_states_host(false, true, 8, true, 1, None));
    assert!(!saved_states_host(true, false, 8, true, 1, None));
    assert!(!saved_states_host(true, true, 8, true, 2, None));
    assert!(!saved_states_host(true, true, 0, true, 1, None));
    assert!(!saved_states_host(true, true, 8, false, 1, None));
}

/// #1528: an automatic count of saved states that system memory does not hold is halved down to the
/// eight of before; a given one (`least` the same) is that or an error.
#[test]
fn an_automatic_count_of_saved_states_takes_what_there_is() {
    let tried = std::cell::RefCell::new(Vec::new());
    let fits = |most: usize| {
        let tried = &tried;
        move |n: usize| {
            tried.borrow_mut().push(n);
            if n <= most { Ok(n) } else { Err("no memory") }
        }
    };
    assert_eq!(states_that_fit(32, LEAST_STATES, fits(40)), Ok((32, 32)));
    assert_eq!(states_that_fit(32, LEAST_STATES, fits(20)), Ok((16, 16)));
    assert_eq!(states_that_fit(12, LEAST_STATES, fits(8)), Ok((8, 8)));
    tried.borrow_mut().clear();
    assert_eq!(states_that_fit(32, LEAST_STATES, fits(7)), Err("no memory"));
    assert_eq!(*tried.borrow(), [32, 16, 8]);
    tried.borrow_mut().clear();
    assert!(states_that_fit(32, 32, fits(20)).is_err());
    assert_eq!(*tried.borrow(), [32]);
}

/// #1263: a context that does not fit beside the saved states in VRAM moves them to the host,
/// only when it then fits; a context that fits keeps them where they were.
#[test]
fn saved_states_make_room_only_for_a_context() {
    let room = |n: usize| move || Some(n);
    // A 6 GB card: no blocks with them in VRAM, 40 or 48 without, 48 needed.
    assert!(!saved_states_make_room(
        true,
        8,
        None,
        Some(0),
        room(40),
        48
    ));
    assert!(saved_states_make_room(true, 8, None, Some(0), room(48), 48));
    // A context that fits as it is: unchanged, and `without` is not asked.
    let never = || -> Option<usize> { panic!("asked") };
    assert!(!saved_states_make_room(true, 8, None, Some(48), never, 48));
    assert!(!saved_states_make_room(true, 8, None, None, never, 48));
    // Not eligible, no saved states, or `--prefix-states-vram`: unchanged.
    assert!(!saved_states_make_room(false, 8, None, Some(0), never, 48));
    assert!(!saved_states_make_room(true, 0, None, Some(0), never, 48));
    assert!(!saved_states_make_room(
        true,
        8,
        Some(true),
        Some(0),
        never,
        48
    ));
    assert!(saved_states_make_room(
        true,
        8,
        Some(false),
        Some(10),
        room(60),
        48
    ));
}

#[test]
fn draft_head_type_f16_copies_to_f16() {
    use crate::ggml::types;
    use crate::model::core::DraftHeadType as T;
    assert_eq!(
        draft_head_copy(T::F16, "qwen4exp", false, false),
        Some(types::F16)
    );
    assert_eq!(
        draft_head_copy(T::F16, "qwen35", true, true),
        Some(types::F16)
    );
    assert_eq!(
        draft_head_copy(T::Q8_0, "qwen4exp", false, false),
        Some(types::Q8_0)
    );
    assert_eq!(draft_head_copy(T::Model, "qwen35", true, true), None);
    // The default stays as it was: no copy on discrete GPUs.
    assert_eq!(draft_head_copy(T::Auto, "qwen4exp", false, true), None);
    assert_eq!(draft_head_copy(T::Auto, "qwen35", false, true), None);
    assert_eq!(
        draft_head_copy(T::Auto, "qwen35", true, false),
        Some(types::Q8_0)
    );
    // Flash-Next's Q8_0 head GGUF on a GB10: as stored, as before.
    assert_eq!(draft_head_copy(T::Auto, "qwen4exp", true, false), None);
    assert_eq!(
        draft_head_copy(T::Auto, "qwen4exp", true, true),
        Some(types::Q8_0)
    );
}

/// DeepSeek-V4.1-Flash's Engram tables load as a lookup table, not as weights (no stage holds
/// them), on the CPU as on GPUs, and the report says where they went.
#[test]
fn engram_tables_load_as_a_lookup_table() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.gguf");
    crate::model::deepseek41::tiny::write_with(
        &path,
        5,
        crate::model::deepseek41::tiny::Tables::Separate,
    )
    .unwrap();
    let cfg = LmConfig {
        ctx_size: 256,
        threads: 1,
        max_seqs: 2,
        ..LmConfig::new(&path, DeviceChoice::Cpu)
    };
    let gguf = GgufFile::open(&path).unwrap();
    let hp = Hparams::from_gguf(&gguf).unwrap();
    let (parts, names) = crate::model::deepseek41::engram::lookup_table(&gguf, &hp).unwrap();
    let engine = LmEngine::load(cfg).unwrap();
    let report = engine.load_report();
    let tables: u64 = names.iter().map(|n| gguf.tensor(n).unwrap().size).sum();
    assert_eq!(tables, parts.iter().map(|p| p.bytes()).sum::<u64>());
    let engram = report.engram.as_ref().expect("an Engram table");
    assert_eq!(engram.bytes, tables);
    assert_ne!(engram.io, "auto");
    assert!(report.ngram.is_none());
    let total: u64 = gguf.tensors().iter().map(|t| t.size).sum();
    let weights: u64 = report.stages.iter().map(|s| s.weights).sum();
    // Loaded as weights the tables would count in the stages' bytes.
    assert!(weights + tables <= total, "{weights} + {tables} > {total}");
}

#[test]
fn qwen4exp_keeps_more_graph_shapes_with_mtp() {
    assert_eq!(default_kept_graphs("qwen4exp", true), Some((256, 32)));
    assert_eq!(default_kept_graphs("qwen4exp", false), None);
    assert_eq!(default_kept_graphs("qwen35moe", true), None);
}

#[test]
fn kept_verify_graphs_have_a_byte_budget() {
    const GIB: usize = 1 << 30;
    // Given: as given (0: no limit).
    assert_eq!(verify_budget(Some(512), 40 * GIB), 512 << 20);
    assert_eq!(verify_budget(Some(0), 40 * GIB), 0);
    // Not given: an eighth of the free memory, at most 2 GiB, never "no limit".
    assert_eq!(verify_budget(None, 40 * GIB), 2 * GIB);
    assert_eq!(verify_budget(None, 8 * GIB), GIB);
    assert_eq!(verify_budget(None, 0), 1);
}

#[test]
fn verify_rows_pad_to_the_longest_draft_only_when_asked() {
    // Default, fixed depth: 1 + spec_k whatever was drafted.
    assert_eq!(verify_rows(2, None, 8, false), 9);
    // Default, depth policy: its depth, or the longest draft when deeper (n-gram drafts).
    assert_eq!(verify_rows(2, Some(4), 8, false), 5);
    assert_eq!(verify_rows(6, Some(4), 8, false), 7);
    // `--spec-pad-longest on`: the longest draft alone.
    assert_eq!(verify_rows(2, None, 8, true), 3);
    assert_eq!(verify_rows(2, Some(4), 8, true), 3);
    assert_eq!(verify_rows(6, Some(4), 8, true), 7);
}

#[test]
fn the_decode_state_spills_only_where_it_does_not_fit() {
    let gib = 1usize << 30;
    // Gemma 4 31B over 2 GPUs with 13 GiB free between them and a 2 GiB reserve each: 16
    // sequences' rings (19.5 GiB) spill, 4 sequences' (4.9 GiB) stay in VRAM, as before.
    let free = 13 * gib;
    assert!(spill_needed(
        (19 * gib + gib / 2, 19 * gib + gib / 2),
        free,
        2 * gib,
        2,
        true
    ));
    assert!(!spill_needed((5 * gib, 5 * gib), free, 2 * gib, 2, true));
    // Under tensor parallelism the reserve counts: 8 sequences' rings (9.8 GiB) spill.
    assert!(spill_needed(
        (9 * gib + gib * 4 / 5, 9 * gib + gib * 4 / 5),
        free,
        2 * gib,
        2,
        true
    ));
    // One GPU or a layer split: only once it would not fit at all.
    assert!(!spill_needed(
        (5 * gib, 5 * gib),
        6 * gib,
        2 * gib,
        1,
        false
    ));
    assert!(spill_needed((6 * gib, 6 * gib), 6 * gib, 2 * gib, 1, false));
    // Without rings nothing spills (the other states are small and stay where they were).
    assert!(!spill_needed((20 * gib, 0), free, 2 * gib, 2, true));
}

#[test]
fn lazily_backed_slots_leave_a_chunk_each_for_rounding() {
    assert_eq!(lazy_slot_cap(10_000, 16), 10_000 - 16 * LAZY_CHUNK_BLOCKS);
    assert_eq!(lazy_slot_cap(100, 16), 0);
}

#[test]
fn slot_prompt_copies_fit_in_the_asked_contexts_buffer() {
    // A mixed steps' buffer of 396 MiB at 32768 growing 3 KiB per position, 442 MiB with the
    // copies, growing 3 + 2.9 KiB per position; sized for 262144.
    let mib = 1 << 20;
    let (c, asked) = ((16_384, 32_768), 262_144);
    let (base, with) = ((396 * mib, 3072.0), (442 * mib, 6042.0));
    let at = |(b, s): (usize, f64), ctx: usize| b as f64 + s * (ctx as f64 - 32_768.0);
    let span = slot_stage_span(base, with, c, asked);
    assert_eq!(span % KV_BLOCK, 0);
    assert!(at(with, span) <= at(base, asked));
    assert!(at(with, span + KV_BLOCK) > at(base, asked));
    assert!(span > 122_880 && span < asked);
}

#[test]
fn slot_prompt_copies_that_do_not_grow() {
    let (c, mib) = ((16_384, 32_768), 1 << 20);
    assert_eq!(
        slot_stage_span((400 * mib, 0.0), (400 * mib, 0.0), c, 262_144),
        262_144
    );
    assert_eq!(
        slot_stage_span((400 * mib, 0.0), (401 * mib, 0.0), c, 262_144),
        0
    );
}

#[test]
fn slot_prompt_copies_never_below_the_first_measurement() {
    // The copies take the room only short of c0: none.
    let (c, mib) = ((16_384, 32_768), 1 << 20);
    assert_eq!(
        slot_stage_span((400 * mib, 1.0), (500 * mib, 4096.0), c, 40_960),
        0
    );
}

#[test]
fn ring_checkpoint_slots_by_free_memory() {
    let gib = 1usize << 30;
    // 16 rings of 1 GiB: 3 per ring where a third of the free memory holds them.
    assert_eq!(ring_checkpoint_slots(None, 16, gib, Some(300 << 30)), 48);
    assert_eq!(ring_checkpoint_slots(None, 16, gib, Some(90 << 30)), 30);
    // Never fewer than one per ring, nor more without knowing the free memory.
    assert_eq!(ring_checkpoint_slots(None, 16, gib, Some(1 << 30)), 16);
    assert_eq!(ring_checkpoint_slots(None, 16, gib, None), 16);
    assert_eq!(ring_checkpoint_slots(Some(5), 16, gib, None), 5);
    // Off: one per ring, the single copy at a prompt's end, whatever the memory.
    assert_eq!(ring_checkpoint_slots(Some(0), 16, gib, Some(300 << 30)), 16);
    // Which takes nothing from a lazily backed host tier.
    assert_eq!(
        ring_checkpoints_in_budget(16, 16, gib, Some(200 * 1024), 1 << 20, 1024),
        (16, Some(200 * 1024))
    );
}

#[test]
fn ring_checkpoints_come_out_of_a_lazy_host_tier() {
    let gib = 1usize << 30;
    let mib = 1usize << 20;
    // No lazily backed tier: as sized.
    assert_eq!(
        ring_checkpoints_in_budget(48, 16, gib, None, mib, 0),
        (48, None)
    );
    // 32 checkpoints past one per ring take 32 GiB of a 200 GiB budget.
    assert_eq!(
        ring_checkpoints_in_budget(48, 16, gib, Some(200 * 1024), mib, 1024),
        (48, Some(168 * 1024))
    );
    // The budget keeps `keep` blocks: only 4 more checkpoints fit.
    assert_eq!(
        ring_checkpoints_in_budget(48, 16, gib, Some(10 * 1024), mib, 6 * 1024),
        (20, Some(6 * 1024))
    );
    // One per ring was there before: never fewer.
    assert_eq!(
        ring_checkpoints_in_budget(48, 16, gib, Some(1024), mib, 2048),
        (16, Some(1024))
    );
}

#[test]
fn long_step_buffer_grows_with_the_past_up_to_its_measurement() {
    let mib = 1usize << 20;
    let s = LongStep {
        device: None,
        first: 1000 * mib,
        last: 2000 * mib,
    };
    let past = 100_000;
    assert_eq!(s.at(0, past), 1000 * mib);
    assert_eq!(s.at(50_000, past), 1500 * mib);
    assert_eq!(s.at(past, past), 2000 * mib);
    // Past the measurement (or an unknown end): the measured longest.
    assert_eq!(s.at(usize::MAX, past), 2000 * mib);
    // A buffer measured no bigger after a long past stays flat.
    let flat = LongStep {
        device: None,
        first: 700 * mib,
        last: 700 * mib,
    };
    assert_eq!(flat.at(12_345, past), 700 * mib);
}

#[test]
fn greedy_rows_below_min_tokens_are_picks() {
    // Sampled rows come back whole; greedy ones as argmaxes, below `min_tokens` as picks with
    // the stop tokens masked (#1176), so a stop token argmax is never taken there.
    assert_eq!(logits_kind(false, None, 0, 8), Logits::Last);
    assert_eq!(logits_kind(false, None, 9, 8), Logits::Last);
    assert_eq!(logits_kind(true, None, 0, 0), Logits::Greedy);
    assert_eq!(logits_kind(true, None, 8, 8), Logits::Greedy);
    assert_eq!(logits_kind(true, None, 7, 8), Logits::Pick);
    assert_eq!(logits_kind(true, None, 0, 8), Logits::Pick);
    // Sampled with a min-p: what it can keep, a stop token masked below `min_tokens` (#1537).
    let k = Keep::new(0.7, 0.005, 0, 1.0);
    assert_eq!(logits_kind(false, Some(k), 7, 8), Logits::Kept(k, true));
    assert_eq!(logits_kind(false, Some(k), 8, 8), Logits::Kept(k, false));
    assert_eq!(
        verify_logits(Logits::Kept(k, true), 3, 7, 8),
        Logits::FirstKept(3, 1, k)
    );
    assert_eq!(
        verify_logits(Logits::Kept(k, false), 3, 8, 8),
        Logits::FirstKept(3, 0, k)
    );
}

#[test]
fn verify_rows_mask_only_up_to_min_tokens() {
    assert_eq!(verify_logits(Logits::Last, 3, 0, 8), Logits::First(3));
    assert_eq!(
        verify_logits(Logits::Greedy, 3, 8, 8),
        Logits::FirstGreedy(3)
    );
    // Two tokens left below `min_tokens`: the first two of three rows are masked.
    assert_eq!(
        verify_logits(Logits::Pick, 3, 6, 8),
        Logits::FirstPick(3, 2)
    );
    assert_eq!(
        verify_logits(Logits::Pick, 3, 0, 8),
        Logits::FirstPick(3, 3)
    );
    assert_eq!(
        verify_logits(Logits::Pick, 3, 7, 8),
        Logits::FirstPick(3, 1)
    );
}

#[test]
fn groups_in_flight_over_two_nodes_draft_nothing() {
    if std::env::var_os("LEGION_DEBUG_NODE_GROUP_DRAFTS").is_some() {
        return;
    }
    assert!(groups_drafts(false), "whole steps and one machine draft");
    assert!(!groups_drafts(true));
}

#[test]
fn fewer_kept_prompt_graphs_leave_less_step_room() {
    use crate::ggml::DeviceKind;
    let gib = 1usize << 30;
    let mib = 1usize << 20;
    // Three kept graphs: the 1.5 GiB per 1K as before (#1183 splits it, same sum).
    assert_eq!(UMA_STEP_BYTES_PER_1K, 3 * gib / 2);
    for t in [1024, 4096, 8192, 16384] {
        assert_eq!(
            kv_headroom_kept(
                COMPUTE_HEADROOM,
                DeviceKind::IntegratedGpu,
                t,
                UMA_HEADROOM,
                PROMPT_GRAPHS
            ),
            kv_headroom(COMPUTE_HEADROOM, DeviceKind::IntegratedGpu, t, UMA_HEADROOM)
        );
    }
    // 8K steps: 12 GiB of step room with three kept graphs, 8 x (2 x 434 + 234) MiB with two,
    // 8 x (434 + 234) MiB with one.
    assert_eq!(
        kv_headroom(
            COMPUTE_HEADROOM,
            DeviceKind::IntegratedGpu,
            8192,
            UMA_HEADROOM
        ),
        (2 + 16 + 2 + 12) * gib
    );
    assert_eq!(
        kv_headroom_kept(
            COMPUTE_HEADROOM,
            DeviceKind::IntegratedGpu,
            8192,
            UMA_HEADROOM,
            2
        ),
        (2 + 16 + 2) * gib + 8 * 1102 * mib
    );
    assert_eq!(
        kv_headroom_kept(
            COMPUTE_HEADROOM,
            DeviceKind::IntegratedGpu,
            8192,
            UMA_HEADROOM,
            1
        ),
        (2 + 16 + 2) * gib + 8 * 668 * mib
    );
    // Out of range counts clamp; other devices keep the compute headroom only.
    assert_eq!(
        kv_headroom_kept(
            COMPUTE_HEADROOM,
            DeviceKind::IntegratedGpu,
            8192,
            UMA_HEADROOM,
            0
        ),
        kv_headroom_kept(
            COMPUTE_HEADROOM,
            DeviceKind::IntegratedGpu,
            8192,
            UMA_HEADROOM,
            1
        )
    );
    assert_eq!(
        kv_headroom_kept(
            COMPUTE_HEADROOM,
            DeviceKind::IntegratedGpu,
            8192,
            UMA_HEADROOM,
            9
        ),
        kv_headroom(
            COMPUTE_HEADROOM,
            DeviceKind::IntegratedGpu,
            8192,
            UMA_HEADROOM
        )
    );
    assert_eq!(
        kv_headroom_kept(COMPUTE_HEADROOM, DeviceKind::Gpu, 8192, UMA_HEADROOM, 1),
        COMPUTE_HEADROOM
    );
}

#[test]
fn chunked_charge_only_on_the_paged_path() {
    // `paged` is the load's resolved path (`auto` that falls back to gather passes false).
    assert!(paged_step_scores(1, true));
    assert!(!paged_step_scores(1, false));
    assert!(!paged_step_scores(2, true));
    assert!(!paged_step_scores(2, false));
}

#[test]
fn chunked_scores_charge_less_only_past_a_chunk() {
    use crate::ggml::DeviceKind;
    let gib = 1usize << 30;
    let mib = 1usize << 20;
    let igpu = DeviceKind::IntegratedGpu;
    // Up to 4,096 tokens the same bytes, chunked or not, for every kept count (#1183).
    for t in [1, 1024, 3000, LEAN_STEP_TOKENS] {
        for kept in 0..=PROMPT_GRAPHS + 1 {
            assert_eq!(
                kv_headroom_step(COMPUTE_HEADROOM, igpu, t, UMA_HEADROOM, kept, true),
                kv_headroom_kept(COMPUTE_HEADROOM, igpu, t, UMA_HEADROOM, kept),
                "{t} tokens, {kept} kept"
            );
        }
        assert_eq!(
            uma_step_graph_bytes(t, true),
            uma_step_graph_bytes(t, false)
        );
    }
    // Not chunked: the charge as before at any step.
    for t in [8192, 12288, 16384] {
        for kept in 1..=PROMPT_GRAPHS {
            assert_eq!(
                kv_headroom_step(COMPUTE_HEADROOM, igpu, t, UMA_HEADROOM, kept, false),
                kv_headroom_kept(COMPUTE_HEADROOM, igpu, t, UMA_HEADROOM, kept)
            );
        }
        assert_eq!(uma_step_graph_bytes(t, false), t / 1024 * 434 * mib);
    }
    // Chunked: a 4K step's graph plus 394 MiB per 1K past it, the once part as before.
    assert_eq!(uma_step_graph_bytes(8192, true), (4 * 434 + 4 * 394) * mib);
    assert_eq!(uma_step_graph_bytes(12288, true), (4 * 434 + 8 * 394) * mib);
    assert_eq!(
        uma_step_graph_bytes(16384, true),
        (4 * 434 + 12 * 394) * mib
    );
    // A partial 1K counts whole, as the unchunked charge does.
    assert_eq!(uma_step_graph_bytes(4097, true), (4 * 434 + 394) * mib);
    assert_eq!(
        kv_headroom_step(COMPUTE_HEADROOM, igpu, 16384, UMA_HEADROOM, 1, true),
        (2 + 16 + 2) * gib + (4 * 434 + 12 * 394 + 16 * 234) * mib
    );
    assert_eq!(
        kv_headroom_step(COMPUTE_HEADROOM, igpu, 8192, UMA_HEADROOM, 2, true),
        (2 + 16 + 2) * gib + (2 * (4 * 434 + 4 * 394) + 8 * 234) * mib
    );
    assert_eq!(
        kv_headroom_step(COMPUTE_HEADROOM, igpu, 8192, UMA_HEADROOM, 3, true),
        (2 + 16 + 2) * gib + (3 * (4 * 434 + 4 * 394) + 8 * 234) * mib
    );
    for t in [8192, 12288, 16384] {
        for kept in 1..=PROMPT_GRAPHS {
            assert!(
                kv_headroom_step(COMPUTE_HEADROOM, igpu, t, UMA_HEADROOM, kept, true)
                    < kv_headroom_kept(COMPUTE_HEADROOM, igpu, t, UMA_HEADROOM, kept)
            );
        }
    }
    // Other devices keep the compute headroom only.
    assert_eq!(
        kv_headroom_step(
            COMPUTE_HEADROOM,
            DeviceKind::Gpu,
            16384,
            UMA_HEADROOM,
            1,
            true
        ),
        COMPUTE_HEADROOM
    );
}

#[test]
fn big_steps_keep_the_most_prompt_graphs_that_fit() {
    // Not big (4K steps, a discrete GPU, ...): three, fitting or not.
    assert_eq!(lean_prompt_graphs(false, |_| false), PROMPT_GRAPHS);
    assert_eq!(lean_prompt_graphs(false, |k| k == 1), PROMPT_GRAPHS);
    // Big steps that fit with three keep three.
    assert_eq!(lean_prompt_graphs(true, |_| true), PROMPT_GRAPHS);
    // Else the most that fit: two, else one.
    assert_eq!(lean_prompt_graphs(true, |k| k <= 2), 2);
    assert_eq!(lean_prompt_graphs(true, |k| k <= 1), 1);
    // None fits: three, and the load fails as before.
    assert_eq!(lean_prompt_graphs(true, |_| false), PROMPT_GRAPHS);
}

#[test]
fn lean_steps_allowed_with_the_expert_cache() {
    // #1404: the expert cache no longer rules it out; a TP pair or a host KV tier do.
    assert!(lean_allowed(false, None));
    assert!(lean_allowed(false, Some(0)));
    assert!(!lean_allowed(true, None));
    assert!(!lean_allowed(false, Some(40960)));
    // The big steps' default falls back to the default steps below one kept graph, with the
    // expert cache below three (faster there than fewer graphs at the big step).
    assert_eq!(big_step_graphs(false), 1);
    assert_eq!(big_step_graphs(true), PROMPT_GRAPHS);
}

#[test]
fn tiered_pool_on_a_gb10_fits_with_two_kept_graphs_at_16k() {
    // #1404's refused load: Flash-Next NVFP4 with the expert cache on a GB10, 16,384-token
    // chunked steps, 42.16 GiB free, 0.88 GiB of states, a 40,960-token pool of ~2,010 MiB.
    let gib = |g: f64| (g * (1u64 << 30) as f64) as usize;
    let reserve = |kept| {
        kv_headroom_step(
            COMPUTE_HEADROOM,
            crate::ggml::DeviceKind::IntegratedGpu,
            16384,
            UMA_HEADROOM,
            kept,
            true,
        )
    };
    // Three kept graphs: the 42.59 GiB reserve the refused load logged.
    assert_eq!(reserve(PROMPT_GRAPHS), gib(42.59375));
    let room = |kept| gib(42.16).saturating_sub(reserve(kept) + gib(0.88));
    assert_eq!(room(PROMPT_GRAPHS), 0);
    let pool = 2010usize << 20;
    let fits = |kept: usize| room(kept) >= pool;
    assert_eq!(lean_prompt_graphs(true, fits), 2);
}

#[test]
fn only_big_steps_on_one_shared_memory_gpu_are_lean() {
    assert!(!lean_steps(true, 1, 1, MAX_BATCH_TOKENS_INTEGRATED));
    assert!(lean_steps(true, 1, 1, 8192));
    assert!(lean_steps(true, 1, 0, 16384));
    assert!(!lean_steps(false, 1, 1, 8192));
    assert!(!lean_steps(true, 2, 1, 8192));
    assert!(!lean_steps(true, 1, 2, 8192));
}

/// `--dense-fp8` runs under tensor parallelism over machines (#1183: each rank copies its
/// share), not under `--tp` on one machine.
#[test]
fn dense_fp8_runs_over_machines_not_one_machines_tp() {
    let base = || LmConfig {
        dense_fp8: true,
        ..LmConfig::new("model.gguf", DeviceChoice::Cuda)
    };
    assert!(check_dense_fp8(&base()).is_ok());
    let net = LmConfig {
        tp_net: Some(crate::tp_net::TpNetConfig {
            rank: 1,
            peers: vec!["192.0.2.1:7619".into(), "192.0.2.2:7619".into()],
            ..Default::default()
        }),
        dense_fp8_prompt: true,
        ..base()
    };
    assert!(check_dense_fp8(&net).is_ok());
    // `--head-fp8` and `--hc-fp8` (#1375): on one machine and, every rank with the whole head
    // and mixers, on several (#1418).
    for cfg in [base(), net] {
        assert!(
            check_dense_fp8(&LmConfig {
                head_fp8: true,
                hc_fp8: true,
                ..cfg
            })
            .is_ok()
        );
    }
    let e = check_dense_fp8(&LmConfig { tp: 2, ..base() }).unwrap_err();
    assert!(e.contains("--tp"), "{e}");
    // The head's and the mixers' copies by themselves are refused there too.
    let e = check_dense_fp8(&LmConfig {
        tp: 2,
        hc_fp8: true,
        ..LmConfig::new("model.gguf", DeviceChoice::Cuda)
    })
    .unwrap_err();
    assert!(e.starts_with("--hc-fp8 does not run"), "{e}");
    // Without the flag nothing is checked.
    assert!(
        check_dense_fp8(&LmConfig {
            tp: 2,
            ..LmConfig::new("model.gguf", DeviceChoice::Cuda)
        })
        .is_ok()
    );
}

#[test]
fn a_gpu_vision_tower_that_leaves_no_room_retries_on_the_cpu() {
    let mut cfg = LmConfig::new("m.gguf", DeviceChoice::Cuda);
    // Without a tower there is nothing to move.
    assert!(!vision_cpu_retry(&cfg));
    cfg.mmproj = Some("mmproj.gguf".into());
    assert!(vision_cpu_retry(&cfg));
    // Once only, and on CUDA only.
    let mut again = cfg.clone();
    again.mmproj_mode = MmprojMode::Cpu;
    assert!(!vision_cpu_retry(&again));
    // A mode asked for is kept: the load says what does not fit.
    for mode in [MmprojMode::Ram, MmprojMode::Vram] {
        again.mmproj_mode = mode;
        assert!(!vision_cpu_retry(&again));
    }
    let mut cpu = cfg.clone();
    cpu.device = DeviceChoice::Cpu;
    assert!(!vision_cpu_retry(&cpu));
    // Not with tensor-parallel ranks.
    let mut tp = cfg.clone();
    tp.tp_per_gpu = true;
    assert!(!vision_cpu_retry(&tp));
    // Local tensor parallelism is one process: the tower on its first GPU may move (#1217).
    let mut tp2 = cfg.clone();
    tp2.tp = 2;
    assert!(vision_cpu_retry(&tp2));
    // Nor over machines: a second load would connect to the peers again.
    let mut net = cfg.clone();
    net.tp_net = Some(crate::tp_net::TpNetConfig {
        rank: 0,
        peers: vec!["192.0.2.1:7619".into(), "192.0.2.2:7619".into()],
        ..Default::default()
    });
    assert!(!vision_cpu_retry(&net));
}

#[test]
fn a_local_tp_fit_without_room_is_no_room_so_the_vision_retry_runs() {
    let e = tp_fit_error(fit::FitError::NoRoom {
        ctx: 512,
        compute: 3 << 20,
    });
    match e {
        LoadError::NoRoom(m) => assert!(m.contains("512 tokens") && m.contains("3 MiB")),
        other => panic!("expected NoRoom, got {other}"),
    }
    let e = tp_fit_error(fit::FitError::Measure(LoadError::Device("x".into())));
    assert!(matches!(e, LoadError::Device(m) if m == "x"));
}

/// #1377: past `--spec-max-batch`, a verify step of a drafter following acceptance pads each
/// sequence to `--spec-gated-depth` drafts, not the whole `spec_k`; below it, under the depth
/// policy or at a fixed depth, `spec_k` as before.
#[test]
fn gated_steps_pad_to_the_gated_depth() {
    let cfg = SpecConfig {
        max_batch: 11,
        gated_depth: Some(1),
        ..Default::default()
    };
    assert_eq!(gated_pad_k(15, 10, &cfg, false), 15);
    assert_eq!(gated_pad_k(15, 11, &cfg, false), 1);
    assert_eq!(gated_pad_k(15, 16, &cfg, false), 1);
    assert_eq!(
        verify_rows(1, None, gated_pad_k(15, 16, &cfg, false), false),
        2
    );
    assert_eq!(gated_pad_k(15, 16, &cfg, true), 15);
    let fixed = SpecConfig {
        fixed: true,
        ..cfg.clone()
    };
    assert_eq!(gated_pad_k(15, 16, &fixed, false), 15);
    let none = SpecConfig {
        gated_depth: None,
        ..cfg
    };
    assert_eq!(gated_pad_k(15, 16, &none, false), 0);
}

/// #1377 review: `--spec-gated-depth` and `--spec-gate-queued` are for model drafters only;
/// n-gram drafters (and no drafter) keep the gate as before.
#[test]
fn gate_options_only_for_model_drafters() {
    assert!(!gate_options_apply(&Drafting::Off));
    let ngram: crate::spec::TokenDrafterFactory =
        std::sync::Arc::new(|| Box::new(crate::spec::ngram::NgramDrafter::default()));
    assert!(!gate_options_apply(&Drafting::Tokens(ngram)));
    assert!(gate_options_apply(&Drafting::Rank0(None)));
    assert!(gate_options_apply(&Drafting::Rank0(Some(16))));
}

/// #1377 review: the gated-depth head-row floor only where that depth is used (no depth
/// policy, no fixed depth).
#[test]
fn gated_depth_rows_only_without_the_depth_policy() {
    let cfg = SpecConfig {
        max_batch: 11,
        gated_depth: Some(2),
        ..Default::default()
    };
    assert_eq!(gated_depth_rows(&cfg, &Drafting::Rank0(None), 16, 15), 48);
    assert_eq!(
        gated_depth_rows(&cfg, &Drafting::Rank0(Some(16)), 16, 15),
        0
    );
    let fixed = SpecConfig { fixed: true, ..cfg };
    assert_eq!(gated_depth_rows(&fixed, &Drafting::Rank0(None), 16, 15), 0);
}

#[test]
fn context_long_step_bytes_are_charged_per_kept_buffer_on_shared_memory_only() {
    use crate::ggml::DeviceKind;
    let mib = 1usize << 20;
    // #1410: DeepSeek-V4.1's 656 MiB per buffer at a 204,800-token context, three kept graphs.
    assert_eq!(
        ctx_step_reserve(DeviceKind::IntegratedGpu, 3, 656 * mib),
        3 * 656 * mib
    );
    // Clamped as the per-1K charge is: at least one buffer, at most PROMPT_GRAPHS.
    assert_eq!(ctx_step_reserve(DeviceKind::IntegratedGpu, 0, mib), mib);
    assert_eq!(
        ctx_step_reserve(DeviceKind::IntegratedGpu, PROMPT_GRAPHS + 2, mib),
        PROMPT_GRAPHS * mib
    );
    // Discrete GPUs and the CPU keep their own headroom.
    assert_eq!(ctx_step_reserve(DeviceKind::Gpu, 3, 656 * mib), 0);
    assert_eq!(ctx_step_reserve(DeviceKind::Cpu, 3, 656 * mib), 0);
    // Architectures without context-long step buffers charge nothing.
    assert_eq!(ctx_step_reserve(DeviceKind::IntegratedGpu, 3, 0), 0);
}

#[test]
fn the_largest_fitting_context_counts_its_own_step_buffers() {
    // A linear model of the fit (#1410): `room` bytes beside the fixed reserve, `kv` bytes a
    // KV block, `step` bytes per block of context in each of `kept` buffers.
    let mib = 1usize << 20;
    let (room, kv, kept) = (10_600 * mib, 13 * mib / 4, 3usize);
    let step = 656 * mib / (204_800 / KV_BLOCK);
    let fits = |blocks: usize| blocks * kv + kept * step * blocks <= room;
    let Ok(most) = largest_fitting(262_144, KV_BLOCK, |t| {
        Ok::<_, std::convert::Infallible>(fits(t / KV_BLOCK))
    });
    let most = most / KV_BLOCK;
    assert!(fits(most) && !fits(most + 1));
    assert_eq!(most, room / (kv + kept * step));
    // Without the step buffers the same room holds more: the old "room for" number.
    assert!(room / kv > most);
}

/// A new chat that shares a template's first tokens with a warm one leaves it alone (#1471); an
/// early message edited in a long chat, under half of which stays, resumes before the edit
/// instead of reading thousands of tokens again.
#[test]
fn a_warm_chat_is_left_alone_only_when_little_is_shared() {
    // No ring and slot free, the usual state: `(resumed, oldest)`.
    assert!(leaves_alone(5, false, false));
    assert!(!leaves_alone(5, false, true));
    assert!(!leaves_alone(4804, false, false));
    assert!(!leaves_alone(24_000, false, false));
    // With one free the chat keeps its cache whatever is shared.
    assert!(leaves_alone(5, true, true));
    assert!(leaves_alone(24_000, true, false));
}

/// An NVFP4 checkpoint's experts outside the cache are said, with the flag that lets them in
/// (#1486).
#[test]
fn nvfp4_experts_outside_the_cache_name_the_flag() {
    assert_eq!(nvfp4_uncached(0, 900), None);
    let what = nvfp4_uncached(48, 0).unwrap();
    for part in ["48 layers", "(0 slots", "--nvfp4-cache", "--nvfp4-stage"] {
        assert!(what.contains(part), "{what}");
    }
}
