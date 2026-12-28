use super::*;

#[test]
fn rows_know_their_ancestors() {
    // 0 - 1 - 3
    //   \ 2 - 4 - 5
    let t = TreeRows::new(&[0, 0, 1, 2, 4]).unwrap();
    assert_eq!(
        (0..6).map(|i| t.depth(i)).collect::<Vec<_>>(),
        [0, 1, 1, 2, 2, 3]
    );
    assert_eq!(t.max_depth(), 3);
    assert_eq!(t.path(5), [0, 2, 4, 5]);
    assert_eq!(t.path(3), [0, 1, 3]);
    assert!(!t.sees(5, 1) && !t.sees(5, 3) && !t.sees(2, 4));
    assert_eq!(
        t.data().collect::<Vec<_>>(),
        [
            0, 1, 1, 2, 2, 3, 0b1, 0b11, 0b101, 0b1011, 0b10101, 0b110101
        ]
    );
}

#[test]
fn a_line_sees_everything_before() {
    let t = TreeRows::line(MAX_ROWS).unwrap();
    assert_eq!(t.len(), MAX_ROWS);
    for i in 0..MAX_ROWS {
        assert_eq!(t.depth(i), i);
        assert_eq!(t.path(i), (0..=i).collect::<Vec<_>>());
    }
}

#[test]
fn bad_trees_are_refused() {
    assert!(TreeRows::new(&[1]).is_none());
    assert!(TreeRows::new(&[0, 5]).is_none());
    assert!(TreeRows::line(MAX_ROWS + 1).is_none());
    assert!(TreeRows::line(0).is_none());
}

#[test]
fn moves_never_read_a_written_row() {
    assert!(path_moves(&[0, 1, 2]).is_empty());
    let moves = path_moves(&[0, 2, 3, 7]);
    assert_eq!(moves, [(2, 1), (3, 2), (7, 3)]);
    for (i, &(from, _)) in moves.iter().enumerate() {
        assert!(moves[..i].iter().all(|&(_, to)| to < from));
    }
}
