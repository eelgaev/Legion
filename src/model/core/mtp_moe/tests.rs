use super::*;

#[test]
fn head_block_is_past_the_target_layers() {
    assert!(!is_head(0, 48));
    assert!(!is_head(47, 48));
    assert!(is_head(48, 48));
}

#[test]
fn floor_off_keeps_the_target_rule() {
    for n in [1, 8, 16, 64] {
        assert_eq!(choose(MoeKernel::Auto, None, n, 0, true), None);
    }
    let big = Some(MoeKernel::Auto);
    assert_eq!(choose(MoeKernel::Auto, big, 64, 0, true), big);
}

#[test]
fn floor_sends_big_enough_passes_to_the_fused_op() {
    assert_eq!(choose(MoeKernel::Auto, None, 8, 9, true), None);
    assert_eq!(
        choose(MoeKernel::Auto, None, 9, 9, true),
        Some(MoeKernel::Auto)
    );
    assert_eq!(
        choose(MoeKernel::Auto, None, 16, 9, true),
        Some(MoeKernel::Auto)
    );
    // Not without CUDA, and not over a forced graph path.
    assert_eq!(choose(MoeKernel::Auto, None, 16, 9, false), None);
    assert_eq!(choose(MoeKernel::Graph, None, 16, 9, true), None);
}

#[test]
fn rows_round_trip() {
    let before = rows();
    set_rows(9);
    assert_eq!(rows(), 9);
    set_rows(before as usize);
}

#[test]
fn a_pass_counts_the_rows_its_experts_run_on() {
    let group = |n_seqs, n_tok, logits: &[usize]| crate::model::core::GroupShape {
        slot: 0,
        n_seqs,
        n_tok,
        n_kv: 0,
        table: 4,
        ring: 0,
        early: 0,
        logits: logits.to_vec(),
        last_only: false,
        verify: false,
        n_pool: 0,
        n_new: 0,
        pick_all: false,
        depth: 0,
        host_copy: 0,
        listed: 0,
        kv_slots: Vec::new(),
        par: false,
        pair: false,
        head_half: 0,
        img: 0,
        spans: false,
        captures: Vec::new(),
        fold_at: 0,
        steer: false,
        tail_apart: false,
        tree: false,
        upper: None,
    };
    // A take-in piece without outputs reads no expert, however many tokens it has.
    let piece = [group(1, 1024, &[0])];
    assert_eq!(moe_rows(&piece, false), 0);
    assert_eq!(moe_rows(&piece, true), 1024);
    // Its last piece beside two drafting sequences.
    let last = [group(1, 90, &[1]), group(2, 1, &[1, 1])];
    assert_eq!(moe_rows(&last, false), 3);
    assert_eq!(moe_rows(&last, true), 92);
}
