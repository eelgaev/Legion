use super::*;
use crate::engine::lm::DeviceChoice;
use crate::spec::SpecKind;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// Qwen3.8-Flash-Next UD-Q4_K_XL with its Q4_K_M head on a card with `free` bytes free.
fn flash_next(free: u64) -> Room {
    Room {
        free,
        weights: (4664 + 1750) * MIB,
        head_experts: 1750 * MIB,
        steps: 2 * GIB,
        kv: 1300 * MIB,
        cache: None,
    }
}

fn tensor(name: &str) -> TensorInfo {
    TensorInfo {
        name: name.into(),
        ggml_type: crate::ggml::types::Q4_K,
        shape: vec![256, 4, 2],
        file_index: 0,
        offset: 0,
        size: 128,
    }
}

#[test]
fn the_heads_experts_are_those_past_the_models_layers() {
    let model = [
        tensor("blk.47.ffn_up_exps.weight"),
        tensor("blk.48.ffn_up_exps.weight"),
    ];
    let head = [
        tensor("token_embd.weight"),
        tensor("blk.48.ffn_gate_exps.weight"),
        tensor("blk.48.ffn_down_exps.weight"),
        tensor("blk.48.ffn_down_shexp.weight"),
        tensor("blk.48.attn_q.weight"),
    ];
    assert_eq!(
        expert_names(model.iter().chain(&head), 48),
        [
            "blk.48.ffn_up_exps.weight",
            "blk.48.ffn_gate_exps.weight",
            "blk.48.ffn_down_exps.weight"
        ]
    );
    assert!(expert_names(&model[..1], 48).is_empty());
}

#[test]
fn the_cache_is_reckoned_after_the_head() {
    let room = flash_next(22 * GIB);
    let without = Room {
        weights: room.weights - room.head_experts,
        ..room
    };
    assert_eq!(without.cache_left() - room.cache_left(), room.head_experts);
    assert_eq!(
        room.cache_left(),
        room.free - room.weights - room.steps - room.kv
    );
    // A long context's KV cache takes at most half of what is left.
    let long = Room {
        kv: 40 * GIB,
        ..room
    };
    let left = room.free - room.weights - room.steps;
    assert_eq!(long.cache_left(), left - left / 2);
    // Nothing left is no underflow.
    assert_eq!(flash_next(GIB).cache_left(), 0);
}

#[test]
fn the_head_goes_to_vram_beside_a_useful_cache_only() {
    assert_eq!(flash_next(22 * GIB).place(), HeadExperts::Vram);
    assert_eq!(flash_next(15 * GIB).place(), HeadExperts::Vram);
    let HeadExperts::NoRoom(why) = flash_next(11 * GIB).place() else {
        panic!("a 12 GB card has no room");
    };
    assert!(why.contains("1750 MiB") && why.contains("3500 MiB needed"));
    // Right at the limit, and a byte under it.
    let mut room = flash_next(0);
    room.free = room.weights + room.steps + room.kv + room.cache_needed();
    assert_eq!(room.place(), HeadExperts::Vram);
    room.free -= 1;
    assert!(matches!(room.place(), HeadExperts::NoRoom(_)));
    // An expert cache of a given size: that one has to fit.
    let asked = |cache| Room {
        cache: Some(cache),
        ..flash_next(22 * GIB)
    };
    assert_eq!(asked(8 * GIB).place(), HeadExperts::Vram);
    assert!(matches!(asked(14 * GIB).place(), HeadExperts::NoRoom(_)));
}

#[test]
fn without_room_the_load_goes_on_as_without_spec() {
    let mut cfg = LmConfig {
        draft_vocab: 4096,
        draft_vocab_list: Some("list.txt".into()),
        draft_vocab_conv: 64,
        mtp_window: Some(1024),
        ..LmConfig::new("model.gguf", DeviceChoice::Cpu)
    };
    cfg.spec.kind = SpecKind::Mtp;
    cfg.spec.draft = Some("mtp.gguf".into());
    cfg.spec.k = 1;
    assert!(super::super::drafts_with_mtp_head(&cfg.spec));
    without_drafting(&mut cfg);
    assert_eq!(cfg.spec.kind, SpecKind::None);
    assert!(!super::super::drafts_with_mtp_head(&cfg.spec));
    assert!(cfg.spec.draft.is_none() && cfg.draft_vocab_list.is_none());
    assert_eq!((cfg.draft_vocab, cfg.draft_vocab_conv), (0, 0));
    assert_eq!(cfg.mtp_window, None);
}
