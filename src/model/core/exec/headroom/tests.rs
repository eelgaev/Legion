use super::{NoRoom, hopeless, leaves_scratch, lent_free, no_room, roomy};
use crate::ggml::DeviceKind;
use crate::model::core::LENT_SCRATCH;
use crate::model::core::{Group, GroupShape, Logits, SeqInput, batch_shape};

#[test]
fn integrated_prompt_graphs_get_headroom() {
    assert!(roomy(DeviceKind::IntegratedGpu, false));
}

#[test]
fn decode_graphs_and_discrete_gpus_stay_exact() {
    assert!(!roomy(DeviceKind::IntegratedGpu, true));
    for kind in [DeviceKind::Gpu, DeviceKind::Cpu, DeviceKind::Accelerator] {
        assert!(!roomy(kind, false));
        assert!(!roomy(kind, true));
    }
}

#[test]
fn hopeless_only_when_nothing_kept_could_make_it_fit() {
    const MIB: usize = 1 << 20;
    // The 4090's lent 32K-token prompt: 12,594 MiB allocated, 40 free, 36 kept: short of the
    // 13,106 with the scratch.
    assert!(hopeless(40 * MIB, 12_594 * MIB, 36 * MIB, 13_106 * MIB, 0));
    // The same buffer failing in cudaMalloc while lent: the scratch counts on top.
    assert!(hopeless(12_634 * MIB, 0, 36 * MIB, 12_594 * MIB, 512 * MIB));
    // A kept graph big enough to give the rest: the retries run.
    let (held, kept) = (12_594 * MIB, 600 * MIB);
    assert!(!hopeless(40 * MIB, held, kept, 13_106 * MIB, 0));
    // Within the slack: the retries run.
    assert!(!hopeless(12_600 * MIB, 0, 0, 12_650 * MIB, 0));
}

/// The shape of a 4,096-token prompt chunk that copies `host_copy` host KV blocks a layer.
fn chunk(host_copy: usize) -> Vec<GroupShape> {
    let (tokens, blocks) = (vec![0; 4096], (0..64).collect::<Vec<u32>>());
    let g = Group {
        slot: 0,
        seqs: vec![SeqInput {
            tokens: &tokens,
            n_past: 0,
            blocks: &blocks,
            ring: 0,
            logits: Logits::None,
            media: None,
            tree: None,
        }],
        verify: false,
    };
    let mut shape = batch_shape(&[g], Some(64), None);
    shape[0].host_copy = host_copy;
    shape
}

#[test]
fn copies_of_host_blocks_go_before_a_step_spills_or_fails() {
    let (copies, plain) = (chunk(64), chunk(0));
    // Also where the step may not spill (`--auto-recover-memory`).
    for may_spill in [true, false] {
        assert_eq!(
            no_room(&copies, false, false, may_spill),
            NoRoom::InPlace(plain.clone())
        );
    }
    // Once, and only where there are any.
    for (shape, in_place) in [(&copies, true), (&plain, false)] {
        assert_eq!(no_room(shape, in_place, false, true), NoRoom::Spill);
        assert_eq!(no_room(shape, in_place, false, false), NoRoom::Fail);
    }
    // A spilled buffer that found no room either.
    assert_eq!(no_room(&copies, false, true, false), NoRoom::Fail);
}

#[test]
fn a_lent_step_leaves_what_the_pool_still_grows_by() {
    const MIB: usize = 1 << 20;
    // Small steps: the lend's scratch.
    assert_eq!(lent_free(34 * MIB, 0, 0), LENT_SCRATCH);
    // #1530: a step of 108,544 tokens after one of 4,096.
    assert_eq!(lent_free(850 * MIB, 3 * MIB, 0), (847 + 64) * MIB);
    // The pool holds what a step as big took before.
    assert_eq!(lent_free(850 * MIB, 850 * MIB, 0), LENT_SCRATCH);
    // The MTP head takes the step in beside it: past the pool's growth, within the scratch.
    let mtp = 138 * MIB;
    assert_eq!(lent_free(598 * MIB, 3 * MIB, mtp), (595 + 64 + 138) * MIB);
    assert_eq!(lent_free(598 * MIB, 598 * MIB, mtp), LENT_SCRATCH);
}

#[test]
fn a_big_step_in_a_reused_buffer_leaves_its_scratch_too() {
    // (the buffer grew, a step that can run again smaller)
    assert!(leaves_scratch(true, false));
    assert!(leaves_scratch(false, true));
    // A small step that fits the buffer it was given runs as it is.
    assert!(!leaves_scratch(false, false));
}
