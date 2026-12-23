use super::*;

#[test]
fn the_micro_chunk_grows_with_the_prompt() {
    // sqrt(7886 * 700) = 2349: four parts of 1972 tokens, in whole blocks.
    assert_eq!(micro(7886, 2, MAX), 1984);
    // sqrt(31825 * 700) = 4719, capped at 4096: eight parts of 3979.
    assert_eq!(micro(31825, 2, MAX), 4032);
    // Short prompts keep the default's size, and no size is below it.
    assert_eq!(micro(300, 2, MAX), 512);
    assert_eq!(micro(1, 4, MAX), 512);
}

#[test]
fn more_stages_take_smaller_micro_chunks() {
    assert!(micro(31825, 4, MAX) < micro(31825, 2, MAX));
}

#[test]
fn micro_chunks_are_whole_blocks_within_the_cap() {
    for cap in [512, 1024, 2048, 4096] {
        for stages in 1..=8 {
            for n in (1..=STEP).step_by(997) {
                let m = micro(n, stages, cap);
                assert!((512..=cap).contains(&m), "{n} {stages} {cap}: {m}");
                assert_eq!(m % crate::model::core::KV_BLOCK, 0);
            }
        }
    }
}

#[test]
fn the_cap_is_what_fits_on_every_gpu() {
    let gib = 1usize << 30;
    // 1 GiB per 4096 tokens.
    let bytes = |t: usize| Some(vec![t * (gib / 4096); 2]);
    assert_eq!(cap(&[7 * gib, 6 * gib], 3, bytes), 4096);
    // Three graphs and the margin: 4 GiB for 4096 tokens, 2.5 for 2048.
    assert_eq!(cap(&[7 * gib, 3 * gib], 3, bytes), 2048);
    assert_eq!(cap(&[gib, gib], 3, bytes), 0);
    assert_eq!(cap(&[7 * gib, 7 * gib], 3, |_| None), 0);
}
