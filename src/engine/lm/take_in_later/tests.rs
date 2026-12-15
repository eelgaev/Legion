use super::*;

#[test]
fn on_by_default_on_integrated_gpus_only() {
    assert!(take_in_later_default(true));
    assert!(!take_in_later_default(false));
}

#[test]
fn a_prompt_keeps_its_rows_to_its_end_within_the_budget() {
    // Qwen4-35B-A3B's head reads 4 streams of 2,048 floats a position: 32 KiB a row.
    let w = 4 * 2048;
    let budget = stash_budget(96 << 30);
    assert_eq!(budget, 12 << 30);
    // A 123K-token prompt keeps every chunk from its first.
    assert!(fits(122_966, 0, w, budget));
    // A 1M-token one only those of its last 393,216 positions.
    assert!(!fits(1 << 20, 0, w, budget));
    assert!(fits(1 << 20, (1 << 20) - 393_216, w, budget));
    assert!(!fits(1 << 20, (1 << 20) - 393_217, w, budget));
    // Nothing free: nothing kept.
    assert!(!fits(8_253, 0, w, stash_budget(0)));
    // The floor: never below 4 GiB free after the stash.
    assert_eq!(stash_budget(4 << 30), 0);
    assert_eq!(stash_budget(5 << 30), 1 << 30);
    assert_eq!(stash_budget(40 << 30), 5 << 30);
}
