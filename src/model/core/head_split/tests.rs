use super::*;
use crate::model::cluster_select::{argmax_parts, argmax_row, best_row, join_best};
use crate::model::core::SeqInput;

fn seq(tokens: &[u32], logits: Logits) -> SeqInput<'_> {
    SeqInput {
        tokens,
        n_past: 0,
        blocks: &[],
        ring: 0,
        logits,
        media: None,
        tree: None,
    }
}

fn group(seqs: Vec<SeqInput<'_>>) -> Group<'_> {
    Group {
        slot: 0,
        seqs,
        verify: false,
    }
}

#[test]
fn shares_cover_the_vocabulary_at_a_tie_boundary() {
    // Qwen3.8-Flash-Next's vocabulary.
    let n = 248_320;
    assert!(vocab_fits(n));
    let (a, b) = (range(n, 1), range(n, 2));
    assert_eq!(a, (0, 124_928));
    assert_eq!(b, (124_928, 123_392));
    assert_eq!(a.1 + b.1, n);
    assert_eq!(b.0 % ALIGN, 0);
    assert_eq!((a.1 % 128, b.1 % 128), (0, 0));
    assert!(!vocab_fits(248_321));
    assert!(!vocab_fits(2048));
}

#[test]
fn gemma4_head_splits_in_halves() {
    // Gemma 4's vocabulary (31B: the head tied to the embeddings), a DFlash 2 verify step of
    // 8 rows a sequence.
    let n = 262_144;
    assert!(vocab_fits(n));
    assert_eq!(range(n, 1), (0, 131_072));
    assert_eq!(range(n, 2), (131_072, 131_072));
    let t = [1u32; 8];
    let verify = group(vec![seq(&t, Logits::FirstGreedy(8))]);
    assert!(fits(std::slice::from_ref(&verify), 16, false));
}

#[test]
fn muse_head_splits_in_half_tiles() {
    // Muse Glimmer's vocabulary: rank 1's share ends in half a tile.
    let n = 202_048;
    assert!(!vocab_fits(n));
    assert!(vocab_fits_half_tile(n));
    assert_eq!(range(n, 1), (0, 101_376));
    assert_eq!(range(n, 2), (101_376, 100_672));
    assert!(!vocab_fits_half_tile(202_049));
}

#[test]
fn decode_and_verify_steps_split_unless_a_row_needs_it_all() {
    let t = [1u32, 2, 3];
    let greedy = group(vec![
        seq(&t[..1], Logits::Greedy),
        seq(&t[..1], Logits::None),
    ]);
    assert!(fits(std::slice::from_ref(&greedy), 16, false));
    let verify = group(vec![seq(&t, Logits::FirstGreedy(3))]);
    assert!(fits(&[greedy.clone(), verify.clone()], 16, true));
    // Rows drawn with filters alone split too, beside greedy ones (#1540).
    let keep = crate::model::core::kept_rows::Keep::new(1.0, 0.0, 0, 0.95);
    for drawn in [Logits::Kept(keep, true), Logits::FirstKept(3, 1, keep)] {
        let step = [greedy.clone(), group(vec![seq(&t, drawn)])];
        assert!(fits(&step, 16, false) && !fits(&step, 2, true));
    }
    // A prompt chunk, whole rows, or no rows at all; picks below min_tokens where the model
    // takes them.
    assert!(!fits(std::slice::from_ref(&verify), 2, true));
    for (other, masked) in [
        (Logits::Last, false),
        (Logits::All, false),
        (Logits::First(2), false),
        (Logits::Pick, true),
        (Logits::FirstPick(2, 1), true),
    ] {
        let step = [greedy.clone(), group(vec![seq(&t, other)])];
        assert!(!fits(&step, 16, false));
        assert_eq!(fits(&step, 16, true), masked);
    }
    assert!(!fits(&[group(vec![seq(&t, Logits::None)])], 16, true));
}

/// Picks below `min_tokens` (#1418): the rows that may not take a stop token, and the two
/// shares' picks joining to the whole row's with the stop tokens masked, whichever share holds
/// them.
#[test]
fn a_stop_token_below_min_tokens_is_picked_again_on_its_share() {
    let t = [1u32, 2, 3];
    let g = group(vec![
        seq(&t[..1], Logits::Greedy),
        seq(&t, Logits::FirstPick(3, 2)),
        seq(&t, Logits::None),
        seq(&t[..1], Logits::Pick),
    ]);
    assert_eq!(
        masked_rows(std::slice::from_ref(&g)),
        [false, true, true, false, true]
    );

    let n = 8 * 1024;
    let (first, _) = range(n, 2);
    for stop in [
        vec![first as u32 + 9, n as u32 - 2],
        vec![5, first as u32 + 9],
    ] {
        let mut row: Vec<f32> = (0..n).map(|c| (c * 7 % 1000) as f32 * 1e-3).collect();
        for &s in &stop {
            row[s as usize] = 4.0;
        }
        row[first + 40] = 2.0;
        let share = |half: u8| {
            let (off, len) = range(n, half);
            let part = row[off..off + len].to_vec();
            let c = argmax_row(&part) as usize;
            let (col, v) = ((off + c) as u32, part[c]);
            if stop.contains(&col) {
                repick(part, off as u32, &stop)
            } else {
                (col, v)
            }
        };
        let mut whole = row.clone();
        stop.iter()
            .for_each(|&s| whole[s as usize] = f32::NEG_INFINITY);
        let want = argmax_row(&whole) as u32;
        assert_eq!(want, first as u32 + 40);
        assert_eq!(pick(share(1), share(2)), want);
    }
    assert_eq!(repick(vec![1.0; 2], 7, &[7, 8]), (u32::MAX, -f32::MAX));
}

#[test]
fn the_better_share_wins_by_value_then_tie_order() {
    assert_eq!(pick((5, 1.0), (2000, 2.0)), 2000);
    assert_eq!(pick((5, 2.0), (2000, 1.0)), 5);
    // Equal values: the device argmax's order, not the lower column. Thread 0's columns
    // (1024, 3072) come before lane 16's (2064) and lane 1's (1).
    assert_eq!(pick((1024, 1.0), (2064, 1.0)), 1024);
    assert_eq!(pick((1, 1.0), (3072, 1.0)), 3072);
    assert_eq!(pick((u32::MAX, -f32::MAX), (7, -3.0)), 7);
    assert_eq!(pick((7, -3.0), (u32::MAX, -f32::MAX)), 7);
    assert_eq!(pick((u32::MAX, 0.0), (u32::MAX, 0.0)), u32::MAX);
    assert_eq!(
        join((&[1u32][..], &[1.0f32][..]), (&[2u32][..], &[][..]), false),
        None
    );
}

/// Rows with ties across the split and rows without a candidate: the two shares' picks join
/// to the whole row's device argmax.
#[test]
fn joined_shares_are_the_whole_rows_argmax() {
    let n = 16 * 1024 + 512;
    assert!(vocab_fits(n));
    let rows = 6;
    let mut x = vec![0f32; n * rows];
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    for (r, row) in x.chunks_mut(n).enumerate() {
        for v in row.iter_mut() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            // A few levels: many equal maxima on both sides of the split.
            *v = (s % [3, 50, 1000][r % 3]) as f32;
        }
    }
    x[4 * n..5 * n].fill(f32::NEG_INFINITY);
    let (first, _) = range(n, 2);
    x[5 * n..5 * n + first].fill(-f32::MAX);
    let share = |half: u8| {
        let (off, len) = range(n, half);
        let parts = argmax_parts(len as i64) as usize;
        let best: Vec<u32> = x
            .chunks(n)
            .flat_map(|row| best_row(&row[off..off + len], parts))
            .flat_map(|(v, r)| [v, r])
            .collect();
        let (cols, vals) = join_best(&best, rows);
        let cols: Vec<u32> = cols
            .into_iter()
            .map(|c| if c == u32::MAX { c } else { c + off as u32 })
            .collect();
        (cols, vals)
    };
    let (a, b) = (share(1), share(2));
    let got = join((&a.0[..], &a.1[..]), (&b.0[..], &b.1[..]), false).unwrap();
    for (r, row) in x.chunks(n).enumerate() {
        assert_eq!(got[r] as i32, argmax_row(row), "row {r}");
    }
    assert_eq!(got[4], u32::MAX);
    assert!(got[5] as usize >= first);
}

/// First-of-ties models (GLM-5.3-Flash, #1382): the larger value wins, and on equal values the
/// share of lower columns (rank 0's), whatever the device argmax's tie order says.
#[test]
fn first_of_ties_shares_keep_the_lower_column() {
    assert_eq!(pick_first((5, 1.0), (2000, 2.0)), 2000);
    assert_eq!(pick_first((5, 2.0), (2000, 1.0)), 5);
    // pick prefers 3072 here (its tie rank is lower); the first of ties is column 1.
    assert_eq!(pick((1, 1.0), (3072, 1.0)), 3072);
    assert_eq!(pick_first((1, 1.0), (3072, 1.0)), 1);
    assert_eq!(
        pick_first((7, f32::NEG_INFINITY), (9000, f32::NEG_INFINITY)),
        7
    );
    assert_eq!(pick_first((u32::MAX, 0.0), (9, -3.0)), 9);
    assert_eq!(pick_first((9, -3.0), (u32::MAX, 0.0)), 9);
    let mine = ([1u32, 2, 3], [1.0f32, 5.0, 2.0]);
    let theirs = ([3072u32, 4000, 5000], [1.0f32, 4.0, 2.5]);
    assert_eq!(
        join(
            (&mine.0[..], &mine.1[..]),
            (&theirs.0[..], &theirs.1[..]),
            true
        ),
        Some(vec![1, 2, 5000])
    );
    assert_eq!(
        join(
            (&mine.0[..], &mine.1[..]),
            (&theirs.0[..], &theirs.1[..]),
            false
        ),
        Some(vec![3072, 2, 5000])
    );
}

/// A step's output rows: one a greedy decode row, `n` a verify row of `n` picks (at most its
/// tokens), none for a sequence without logits.
#[test]
fn rows_count_the_steps_output_rows() {
    let t = [1u32, 2, 3];
    let g = group(vec![
        seq(&t[..1], Logits::Greedy),
        seq(&t, Logits::FirstGreedy(3)),
        seq(&t[..2], Logits::FirstGreedy(5)),
        seq(&t, Logits::None),
    ]);
    assert_eq!(rows(std::slice::from_ref(&g)), 6);
    assert_eq!(rows(&[]), 0);
}
