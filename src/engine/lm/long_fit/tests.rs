use super::{BigSteps, MIN_FIT, MOST_CUT, fit_step, parts, reach};
use crate::model::core::KV_BLOCK;
use crate::model::core::grid_y::MAX_GRID_Y;

const MIB: usize = 1 << 20;

/// Qwen4-35B-A3B on an L40S (#1530): 0.307 MiB a token and the pool's scratch.
fn l40s(tokens: usize) -> Option<(usize, usize)> {
    let scratch = (tokens * 8_800).max(512 * MIB);
    Some((tokens * 321_955 + scratch, 35_860 * MIB))
}

#[test]
fn a_step_that_fits_keeps_its_size() {
    for want in [2_048, 60_029, 100_017, 113_000] {
        let mut plans = 0;
        let got = fit_step(want, |t| {
            plans += 1;
            l40s(t)
        });
        assert_eq!((got, plans), (want, 1));
    }
}

#[test]
fn a_step_that_does_not_fit_is_cut_to_what_does() {
    for want in [115_200, 134_976, 200_000, 262_144] {
        let got = fit_step(want, l40s);
        let (need, room) = l40s(got).unwrap();
        assert!(need <= room, "{want}: {got}");
        // 113,000 would fit: no more than the fused kernels take.
        assert_eq!(got, MOST_CUT, "{want}");
    }
}

#[test]
fn a_cut_step_is_the_biggest_the_fused_kernels_take() {
    assert_eq!(MOST_CUT, 65_472);
    assert_eq!(MOST_CUT % KV_BLOCK, 0);
    let (most, block) = (MAX_GRID_Y as usize, KV_BLOCK);
    assert!(MOST_CUT <= most && MOST_CUT + block > most);
    // Where less fits, nearly all of that: within 1%.
    let small = |t: usize| Some((t * 321_955 + 512 * MIB, 6_000 * MIB));
    let got = fit_step(200_000, small);
    let (need, room) = small(got).unwrap();
    assert!(need <= room && got % KV_BLOCK == 0);
    assert!(got > 17_600, "{got}");
}

#[test]
fn a_big_constant_part_still_ends_in_a_step_that_fits() {
    // Half the room is taken whatever the step: in proportion is too much at first.
    let plan = |t: usize| Some((500 * MIB + t * 10_000, 1_000 * MIB));
    let got = fit_step(200_000, plan);
    let (need, room) = plan(got).unwrap();
    assert!(need <= room && got > MIN_FIT, "{got}");
}

#[test]
fn nothing_fits_or_nothing_is_known() {
    // Down to the smallest, which spills as before.
    assert_eq!(fit_step(100_000, |_| Some((2 * MIB, MIB))), MIN_FIT);
    assert_eq!(fit_step(100_000, |_| Some((2 * MIB, 0))), MIN_FIT);
    assert_eq!(fit_step(100, |_| Some((2 * MIB, 0))), 100);
    // A graph that cannot be planned: the step as wanted.
    assert_eq!(fit_step(100_000, |_| None), 100_000);
}

#[test]
fn a_small_step_is_not_planned_again() {
    let mut b = BigSteps::default();
    assert!(!b.surely_fits(4_096, 4_096, usize::MAX));
    b.note_plan(4_096, 32_768, 1_800 * MIB);
    assert!(b.surely_fits(4_096, 4_096, 3_600 * MIB));
    assert!(b.surely_fits(2_048, 2_048, 3_600 * MIB));
    assert!(!b.surely_fits(2_048, 2_048, 3_599 * MIB));
    assert!(b.surely_fits(32_768, 32_768, 35_860 * MIB));
    assert!(!b.surely_fits(65_536, 32_768, 35_860 * MIB));
}

/// The same few thousand tokens read further into a chat take a bigger buffer.
#[test]
fn a_step_further_into_a_chat_is_planned_again() {
    let reach_at = |n_past| reach(&parts(4_096, Some((1, 9_000)), &[(n_past, 4_095)]));
    // The longest of the prompt and the chat writing beside it.
    assert_eq!((reach_at(0), reach_at(100_000)), (9_001, 104_095));
    let mut b = BigSteps::default();
    b.note_plan(4_096, reach_at(100_000), 1_800 * MIB);
    let fits = |b: &BigSteps, n_past| b.surely_fits(4_096, reach_at(n_past), 35_860 * MIB);
    assert!(fits(&b, 0) && fits(&b, 100_000) && fits(&b, 120_000));
    assert!(!fits(&b, 130_000) && !fits(&b, 500_000));
    b.note_plan(4_096, reach_at(500_000), 9_000 * MIB);
    assert!(fits(&b, 500_000));
}

#[test]
fn a_step_without_a_buffer_is_halved_until_the_cache_is_back() {
    let mut b = BigSteps::default();
    assert_eq!(b.cap(), 0);
    assert_eq!(b.shrink(113_664), Some(56_832));
    assert_eq!(b.shrink(56_832), Some(28_416));
    assert_eq!(b.cap(), 28_416);
    // The cap did not cut the step (an image read whole): the same step would run again.
    assert_eq!(b.shrink(100_000), None);
    b.restored();
    assert_eq!(b.cap(), 0);
    // Down to the smallest step, then no more.
    let mut tokens = 113_664;
    while let Some(next) = b.shrink(tokens) {
        assert!(next < tokens && next % KV_BLOCK == 0);
        tokens = next;
    }
    assert_eq!(tokens, super::auto_recover::MIN_STEP);
}

/// Two prompts of 40,000 tokens in a 65,536-token context: each is planned as itself, none as one
/// prompt of 80,000 that no context holds.
#[test]
fn each_prompt_is_planned_in_its_own_context() {
    let of = |tokens, writing, prompts: &[(usize, usize)]| -> Vec<_> {
        (parts(tokens, writing, prompts).iter())
            .map(|p| (p.n_seqs, p.n_tok, p.n_past))
            .collect()
    };
    let two = [(0, 40_000), (1_024, 40_000)];
    assert_eq!(of(80_000, None, &two), [(1, 40_000, 0), (1, 40_000, 1_024)]);
    assert_eq!(of(50_000, None, &two), [(1, 40_000, 0), (1, 10_000, 1_024)]);
    assert_eq!(of(30_000, None, &two), [(1, 30_000, 0)]);
    // Three that write take a row each first.
    let writing = Some((3, 9_000));
    assert_eq!(of(40_003, writing, &two), [(3, 1, 9_000), (1, 40_000, 0)]);
    // A prompt with nothing left has no group.
    assert_eq!(of(100, None, &[(500, 0), (0, 200)]), [(1, 100, 0)]);
}
