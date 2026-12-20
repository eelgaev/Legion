use super::*;

fn group(n_tok: usize, verify: bool) -> GroupShape {
    GroupShape {
        slot: 0,
        n_seqs: 1,
        n_tok,
        n_kv: 0,
        table: 4,
        ring: 0,
        logits: vec![n_tok],
        last_only: false,
        verify,
        n_pool: 64,
        n_new: 0,
        pick_all: false,
        depth: 0,
        kv_slots: Vec::new(),
        par: false,
        pair: false,
        head_half: 0,
        img: 0,
        spans: false,
        captures: Vec::new(),
        fold_at: 0,
    }
}

#[test]
fn only_verify_groups_over_16_tokens_take_it() {
    // --spec-k 8 and below: 9 rows a sequence at most, untouched.
    assert!(!takes(&[group(9, true)]));
    assert!(!takes(&[group(16, true)]));
    assert!(takes(&[group(17, true)]));
    assert!(takes(&[group(3, true), group(17, true)]));
    // Prompt steps of any size keep their kernels.
    assert!(!takes(&[group(17, false)]));
    assert!(!takes(&[group(512, false)]));
}

#[test]
fn the_guard_marks_the_build_and_puts_back_the_state() {
    assert!(!active());
    {
        let _g = step(&[group(17, true)]);
        assert!(active());
        {
            let _inner = step(&[group(4, true)]);
            assert!(!active());
        }
        assert!(active());
    }
    assert!(!active());
}
