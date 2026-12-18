use super::*;

#[test]
fn parse_skips_comments_and_sorts_ids_once() {
    let ids = parse("# a list\n5 3 3\n  1 # one\n\n9\t2\n").unwrap();
    assert_eq!(ids, vec![1, 2, 3, 5, 9]);
}

#[test]
fn parse_rejects_words_that_are_not_ids() {
    let e = parse("1 2\n3 x 4\n").unwrap_err();
    assert!(e.contains("line 2"), "{e}");
    assert!(parse("-1").is_err());
}

#[test]
fn builtin_is_basalts_qwen4_list() {
    let ids = load(BUILTIN, QWEN4_VOCAB).unwrap();
    assert_eq!(ids.len(), 24_000);
    assert!(ids.windows(2).all(|p| p[0] < p[1]));
    assert_eq!(ids[0], 0);
    assert!((*ids.last().unwrap() as usize) < QWEN4_VOCAB);
}

#[test]
fn builtin_needs_a_qwen4_vocabulary() {
    assert!(load(BUILTIN, 262_144).unwrap_err().contains("pass a file"));
}

#[test]
fn check_rejects_ids_past_the_vocabulary_and_whole_or_empty_lists() {
    assert!(check(vec![0, 10], 10).unwrap_err().contains("past"));
    assert!(check((0..10).collect(), 10).unwrap_err().contains("whole"));
    assert!(check(Vec::new(), 10).is_err());
    assert_eq!(check(vec![0, 9], 10).unwrap(), vec![0, 9]);
}

#[test]
fn load_reads_a_file() {
    let dir = std::env::temp_dir().join(format!("legion-draft-vocab-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("list.txt");
    std::fs::write(&path, "# test\n4 0 7\n").unwrap();
    let ids = load(path.to_str().unwrap(), 8).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(ids, vec![0, 4, 7]);
    assert!(
        load("/nonexistent/list.txt", 8)
            .unwrap_err()
            .contains("reading")
    );
}

#[test]
fn rows_adds_the_first_tokens() {
    assert_eq!(rows(vec![2, 5, 9], 0, 12), Some(vec![2, 5, 9]));
    assert_eq!(rows(vec![2, 5, 9], 4, 12), Some(vec![0, 1, 2, 3, 5, 9]));
}

#[test]
fn rows_of_the_whole_vocabulary_are_none() {
    // The first tokens at or past the vocabulary: none, without building them (a count past
    // u32 must not wrap to an empty list).
    assert_eq!(rows(vec![2, 5], 10, 10), None);
    assert_eq!(rows(vec![2, 5], usize::MAX, 10), None);
    assert_eq!(rows(vec![2, 5], 1 << 32, 10), None);
    // The list and the first tokens together cover every token.
    assert_eq!(rows((4..10).collect(), 4, 10), None);
    assert_eq!(
        rows((4..10).collect(), 3, 10),
        Some(vec![0, 1, 2, 4, 5, 6, 7, 8, 9])
    );
}

#[test]
fn parse_conv_takes_off_on_and_counts() {
    assert_eq!(parse_conv("off").unwrap(), 0);
    assert_eq!(parse_conv("on").unwrap(), CONV_ON);
    assert_eq!(parse_conv("256").unwrap(), 256);
    assert!(parse_conv("yes").is_err());
    assert!(parse_conv("70000").is_err());
}

#[test]
fn conv_keeps_the_latest_distinct_tokens_outside_the_list() {
    // Tokens 0..10 listed; 10.. outside.
    let listed: Vec<u32> = (0..10).collect();
    let mut c = ConvVocab::new(3, &listed, 100);
    assert_eq!(c.update(1, &[1, 20, 2, 21, 20]), &[21, 20]);
    // Only the new tokens are taken in; a used one moves to the newest end.
    assert_eq!(c.update(1, &[1, 20, 2, 21, 20, 21, 5]), &[20, 21]);
    assert_eq!(
        c.update(1, &[1, 20, 2, 21, 20, 21, 5, 30, 31]),
        &[21, 30, 31]
    );
    // Another sequence has its own rows.
    assert_eq!(c.update(2, &[40, 3]), &[40]);
    // A shorter conversation starts the sequence again.
    assert_eq!(c.update(1, &[50]), &[50]);
    c.release(1);
    assert_eq!(c.update(1, &[]), &[] as &[u32]);
}

#[test]
fn conv_takes_a_long_prompt_from_its_end() {
    let mut c = ConvVocab::new(2, &[0], 1000);
    let prompt: Vec<u32> = (1..900).collect();
    assert_eq!(c.update(7, &prompt), &[898, 899]);
}

#[test]
fn conv_inputs_pad_and_mask_each_row() {
    let (ids, tok, mask) = conv_inputs(&[vec![5, 6], vec![], vec![9, 8, 7]], 2, 3);
    assert_eq!(ids, vec![5, 6, 0, 0, 9, 8]);
    assert_eq!(tok, vec![5.0, 6.0, 0.0, 0.0, 9.0, 8.0]);
    assert_eq!(&mask[..2], &[0.0, 0.0]);
    assert!(mask[2..4].iter().all(|m| *m == f32::NEG_INFINITY));
    assert_eq!(&mask[4..], &[0.0, 0.0]);
    // Fewer rows than outputs: the rest padded.
    let (_, _, mask) = conv_inputs(&[], 1, 2);
    assert!(mask.iter().all(|m| *m == f32::NEG_INFINITY));
}

#[test]
fn conv_rebuilds_from_a_rewritten_history() {
    let listed: Vec<u32> = (0..10).collect();
    let fresh = |tokens: &[u32]| ConvVocab::new(3, &listed, 100).update(1, tokens).to_vec();
    let mut c = ConvVocab::new(3, &listed, 100);
    let a = [1, 20, 2, 21, 22, 23];
    assert_eq!(c.update_from(1, &a, 0), &[21, 22, 23]);
    // Plain decode: the step re-runs the last token taken in (start = seen - 1).
    let b = [1, 20, 2, 21, 22, 23, 24, 5];
    assert_eq!(c.update_from(1, &b, 5), fresh(&b).as_slice());
    // A suffix replaced from position 3 on, as long and longer: rebuilt, not kept.
    let r = [1, 20, 2, 40, 41, 3, 4, 5, 6];
    assert_eq!(c.update_from(1, &r, 3), &[20, 40, 41]);
    assert_eq!(c.update_from(1, &r, 3), fresh(&r).as_slice());
    // Only the last token taken in replaced (start at it): rebuilt too.
    let mut s = r;
    s[8] = 42;
    assert_eq!(c.update_from(1, &s, 8), fresh(&s).as_slice());
    // Step by step or from scratch: the same rows.
    let mut d = ConvVocab::new(3, &listed, 100);
    let long: Vec<u32> = (0..40)
        .map(|i| [12, 3, 13, 14, 12, 15][i % 6] + i as u32 % 4)
        .collect();
    for end in 1..=long.len() {
        assert_eq!(
            d.update_from(1, &long[..end], end.saturating_sub(2)),
            fresh(&long[..end]).as_slice(),
            "{end}"
        );
    }
}

#[test]
fn a_take_in_only_rollback_rebuilds_the_next_drafts_rows() {
    let listed: Vec<u32> = (0..10).collect();
    let mut c = ConvVocab::new(3, &listed, 100);
    assert_eq!(c.update_from(1, &[20, 21, 22, 1], 0), &[20, 21, 22]);
    // Rows from position 1 on rejected and taken in again, no drafts asked.
    let taken = [20, 30, 22, 1];
    c.rewind(1, &taken, 1);
    assert_eq!(c.update_from(1, &[20, 30, 22, 1, 2], 3), &[20, 30, 22]);
    // Plain decode taken in without drafts keeps the rows.
    let mut d = ConvVocab::new(3, &listed, 100);
    d.update_from(1, &[20, 21, 22, 1], 0);
    d.rewind(1, &[20, 21, 22, 1, 23], 3);
    assert_eq!(d.update_from(1, &[20, 21, 22, 1, 23, 2], 4), &[21, 22, 23]);
}
