use super::*;
use crate::engine::sampling::Rng;

fn tree(nodes: &[(u32, usize, f32)]) -> DraftTree {
    let mut t = DraftTree::default();
    nodes.iter().for_each(|&(tok, p, c)| t.push(tok, p, c));
    t
}

/// Rows with distributions of their own, seeded draws.
struct Fixed {
    rows: Vec<Dist>,
    rng: Rng,
    pushed: Vec<u32>,
}

impl Target for Fixed {
    fn dist(&mut self, i: usize) -> Option<Dist> {
        self.rows.get(i).cloned()
    }
    fn uniform(&mut self) -> f64 {
        self.rng.next_f64()
    }
    fn push(&mut self, token: u32) {
        self.pushed.push(token);
    }
}

fn fixed(rows: Vec<Dist>, seed: u64) -> Fixed {
    Fixed {
        rows,
        rng: Rng::new(seed),
        pushed: Vec::new(),
    }
}

fn probs(p: &[f64]) -> Dist {
    Dist::Probs(p.iter().enumerate().map(|(i, &x)| (i as u32, x)).collect())
}

#[test]
fn the_likeliest_nodes_come_first_and_every_prefix_is_a_tree() {
    // Two candidates behind every token: 1 (0.6) and 2 (0.4) at even positions, else 0.9 and 0.1.
    let next = |at: usize, _: u32| match at % 2 {
        0 => vec![(1, 0.6), (2, 0.4)],
        _ => vec![(1, 0.9), (2, 0.1)],
    };
    let t = grow(7, 6, 8, next);
    // 0.6; 0.54 behind it; 0.4 beside it; 0.36 behind that; 0.324 behind the second; 0.29.
    assert_eq!(t.tokens, [1, 1, 2, 1, 1, 1]);
    assert_eq!(t.parents, [0, 1, 0, 3, 2, 5]);
    let mut reach = vec![1.0f32];
    for i in 0..t.len() {
        assert!(t.parents[i] <= i, "a parent comes first");
        reach.push(reach[t.parents[i]] * t.chance[i]);
    }
    assert!(reach.windows(2).all(|w| w[0] >= w[1] - 1e-6), "{reach:?}");
    // A smaller tree is the start of a bigger one.
    let small = grow(7, 3, 8, next);
    let mut cut = t.clone();
    cut.truncate(3);
    assert_eq!(small, cut);
    // The depth holds.
    let flat = grow(7, 6, 1, next);
    assert_eq!((flat.tokens, flat.parents), (vec![1, 2], vec![0, 0]));
}

/// A row nothing can be picked from ends the walk with what came before it (#1496), and the
/// policy learns from the rows that took a token only.
#[test]
fn a_poisoned_row_ends_the_walk() {
    // root - 5 - 6
    let t = tree(&[(5, 0, 0.5), (6, 1, 0.9)]);
    // No row behind the first node: it is poisoned.
    let (o, path) = verify_tree(&mut fixed(vec![Dist::Greedy(5)], 0), &t, |_| false);
    assert!(o.poisoned);
    assert_eq!((&o.appended, o.accepted, &path), (&vec![5], 1, &vec![0, 1]));
    TreePolicy::new(8).learn_tree(&t, &path, &o);
    // The root's own row.
    let (o, path) = verify_tree(&mut fixed(vec![], 0), &t, |_| false);
    assert!(o.poisoned && o.appended.is_empty());
    assert_eq!((o.accepted, &path), (0, &vec![0]));
    TreePolicy::new(8).learn_tree(&t, &path, &o);
}

#[test]
fn cutting_drops_whole_branches_and_padding_hangs_under_the_root() {
    //      root - 5 - 6 - 7
    //           - 8 - 6
    let mut t = tree(&[
        (5, 0, 0.5),
        (8, 0, 0.3),
        (6, 1, 0.9),
        (6, 2, 0.9),
        (7, 3, 0.9),
    ]);
    let mut shallow = t.clone();
    shallow.retain(2, |_| true);
    assert_eq!(shallow.tokens, [5, 8, 6, 6]);
    t.retain(9, |path| path != [5]);
    assert_eq!(
        (&t.tokens[..], &t.parents[..]),
        (&[8u32, 6][..], &[0usize, 1][..])
    );
    let rows = t.rows(5).unwrap();
    assert_eq!(rows.len(), 5);
    assert_eq!(
        (0..5).map(|i| rows.depth(i)).collect::<Vec<_>>(),
        [0, 1, 2, 1, 1]
    );
    assert!(rows.sees(2, 1) && !rows.sees(3, 1));
    assert!(t.rows(33).is_none());
}

#[test]
fn greedy_walks_down_the_targets_own_tokens() {
    let t = tree(&[
        (5, 0, 0.5),
        (8, 0, 0.3),
        (6, 1, 0.9),
        (6, 2, 0.9),
        (7, 4, 0.9),
    ]);
    let rows: Vec<Dist> = [8, 1, 6, 1, 7, 9].map(Dist::Greedy).to_vec();
    let mut f = fixed(rows.clone(), 0);
    let (o, path) = verify_tree(&mut f, &t, |_| false);
    assert_eq!((o.appended.as_slice(), o.accepted), (&[8, 6, 7, 9][..], 3));
    assert_eq!(path, [0, 2, 4, 5]);
    assert_eq!(f.pushed, o.appended);
    // An accepted stop token ends the step: its own row is not used.
    let (o, path) = verify_tree(&mut fixed(rows.clone(), 0), &t, |t| t == 6);
    assert_eq!((o.appended.as_slice(), o.accepted), (&[8, 6][..], 2));
    assert_eq!(path, [0, 2]);
    // No child holds the pick.
    let mut miss = rows;
    miss[0] = Dist::Greedy(3);
    let (o, path) = verify_tree(&mut fixed(miss, 0), &t, |_| false);
    assert_eq!(
        (o.appended.as_slice(), o.accepted, path),
        (&[3][..], 0, vec![0])
    );
}

/// `counts` of `n` draws follow `p` within 5 standard deviations a token.
fn assert_matches(counts: &[usize], p: &[f64], what: &str) {
    let n: usize = counts.iter().sum();
    for (i, (&c, &pi)) in counts.iter().zip(p).enumerate() {
        let want = pi * n as f64;
        let sd = (want * (1.0 - pi)).sqrt().max(1.0);
        assert!(
            (c as f64 - want).abs() < 5.0 * sd && (pi > 0.0 || c == 0),
            "{what}: token {i}: {c}, expected {want:.0} of {n}"
        );
    }
}

#[test]
fn sampled_text_keeps_the_targets_distribution_whatever_the_tree() {
    // One distribution per context: after the root, and after each first token (two of them in
    // the tree, one of those with children).
    let first = [0.45, 0.25, 0.2, 0.1, 0.0];
    let after = [
        [0.1, 0.1, 0.2, 0.25, 0.35],
        [0.7, 0.05, 0.05, 0.1, 0.1],
        [0.2, 0.2, 0.2, 0.2, 0.2],
    ];
    let end = [0.3, 0.3, 0.2, 0.1, 0.1];
    for (what, t, rows) in [
        (
            "good candidates",
            tree(&[
                (0, 0, 0.6),
                (1, 0, 0.3),
                (4, 1, 0.5),
                (3, 1, 0.2),
                (0, 2, 0.8),
            ]),
            vec![&first, &after[0], &after[1], &end, &end, &end],
        ),
        (
            "bad ones, one impossible",
            tree(&[(4, 0, 0.6), (3, 0, 0.3), (2, 0, 0.1), (1, 3, 0.9)]),
            vec![&first, &after[0], &after[1], &after[2], &end],
        ),
    ] {
        let mut f = fixed(rows.iter().map(|p| probs(&p[..])).collect(), 17);
        let mut one = [0usize; 5];
        let mut two = vec![[0usize; 5]; rows.len()];
        for _ in 0..300_000 {
            let (o, path) = verify_tree(&mut f, &t, |_| false);
            one[o.appended[0] as usize] += 1;
            if let Some(&row) = path.get(1) {
                two[row][o.appended[1] as usize] += 1;
            }
        }
        assert_matches(&one, &first, &format!("{what}, first token"));
        for (row, counts) in two.iter().enumerate() {
            if counts.iter().sum::<usize>() > 0 {
                assert_matches(counts, rows[row], &format!("{what}, after row {row}"));
            }
        }
    }
}

/// Recursive rejection as papers write it: each child in turn is kept with its chance under what
/// is left of `p`, else taken out of it. The walk's one draw does the same.
#[test]
fn one_draw_is_recursive_rejection() {
    let p = [0.45, 0.25, 0.2, 0.1];
    let children = [2u32, 0, 3];
    let t = tree(&[(2, 0, 0.5), (0, 0, 0.3), (3, 0, 0.1)]);
    let n = 300_000;
    let mut rng = Rng::new(3);
    let (mut by_rule, mut by_walk) = ([0usize; 4], [0usize; 4]);
    for _ in 0..n {
        let mut left = p;
        let kept = children.iter().position(|&c| {
            let sum: f64 = left.iter().sum();
            let keep = rng.next_f64() * sum < left[c as usize];
            if !keep {
                left[c as usize] = 0.0;
            }
            keep
        });
        by_rule[kept.unwrap_or(3)] += 1;
    }
    let rows = vec![probs(&p), probs(&p), probs(&p), probs(&p)];
    let mut f = fixed(rows, 4);
    for _ in 0..n {
        let (_, path) = verify_tree(&mut f, &t, |_| false);
        by_walk[path.get(1).map_or(3, |&row| row - 1)] += 1;
    }
    let want = [0.2, 0.45, 0.1, 0.25];
    assert_matches(&by_rule, &want, "rejection, child by child");
    assert_matches(&by_walk, &want, "one draw");
}

/// A tree over a drafter that gives its best token `c`, the next one the rest.
fn unsure(c: f32) -> (DraftTree, Vec<f32>) {
    let t = grow(0, 31, 15, |_, _| vec![(1, c), (2, 0.8 * (1.0 - c))]);
    (t, vec![c; 15])
}

#[test]
fn a_sure_drafter_takes_the_line_an_unsure_one_the_tree() {
    let mut p = TreePolicy::new(32);
    // Free rows up to 16, dear ones past it.
    for (i, &w) in WIDTHS.iter().enumerate() {
        for _ in 0..3 {
            p.record_step(100, 1, w, if i <= 5 { 30.0 } else { 30.0 + 2.0 * w as f64 });
        }
    }
    let plan = |p: &mut TreePolicy, (t, line): &(DraftTree, Vec<f32>)| {
        let o = Offer {
            tree: Some(t),
            line,
        };
        p.plan(&[o], 100, 5.0).unwrap()
    };
    let sure = plan(&mut p, &unsure(0.999));
    assert_eq!((sure.rows, sure.trees), (16, vec![false]));
    let guess = plan(&mut p, &unsure(0.6));
    assert_eq!((guess.rows, guess.trees), (16, vec![true]));
    // Nobody drafted: no verify step. One of two did: it alone counts.
    let none = Offer {
        tree: None,
        line: &[],
    };
    assert_eq!(p.plan(&[none], 100, 5.0), None);
    let (t, line) = unsure(0.6);
    let some = Offer {
        tree: Some(&t),
        line: &line,
    };
    assert_eq!(
        p.plan(&[none, some], 100, 5.0).unwrap().trees,
        [false, true]
    );
}

#[test]
fn rows_that_cost_a_lot_are_not_taken_and_untimed_widths_are_tried() {
    let mut p = TreePolicy::new(24);
    let (t, line) = unsure(0.5);
    let o = Offer {
        tree: Some(&t),
        line: &line,
    };
    // Nothing timed: all of the tree, no more than asked for.
    assert_eq!(p.plan(&[o], 9000, 5.0).unwrap().rows, 24);
    // Every row costs 10 ms: after some rounds only narrow ones are left.
    let mut last = 0;
    for _ in 0..400 {
        last = p.plan(&[o], 9000, 5.0).unwrap().rows;
        p.record_step(9000, 1, last, 10.0 + 10.0 * last as f64);
    }
    assert!(last <= 6, "{last}");
    // A longer context starts from these times.
    assert!(p.plan(&[o], 20_000, 5.0).unwrap().rows <= 6);
}

#[test]
fn a_rounds_rows_are_shared_by_its_sequences() {
    let (t, line) = unsure(0.5);
    let o = Offer {
        tree: Some(&t),
        line: &line,
    };
    let rows = |all: usize, seqs: usize| {
        let mut p = TreePolicy::new(24).within(all);
        p.plan(&vec![o; seqs], 100, 5.0).unwrap().rows
    };
    assert_eq!((rows(0, 1), rows(0, 4)), (24, 24));
    // Untimed, a round takes all it may.
    assert_eq!((rows(2, 1), rows(10, 1), rows(100, 1)), (2, 10, 24));
    assert_eq!((rows(40, 4), rows(8, 4)), (10, 2));
    // One row each: no drafts.
    assert_eq!(rows(6, 4), 1);
}

#[test]
fn a_line_between_two_widths_is_timed() {
    let mut p = TreePolicy::new(32);
    let o = Offer {
        tree: None,
        line: &[0.9; 2],
    };
    // Two drafts are three rows, dear ones here: the policy learns it and stays at two.
    let mut wide = 0;
    for _ in 0..400 {
        let rows = p.plan(&[o], 100, 0.0).unwrap().rows;
        assert!(rows == 2 || rows == 3, "{rows}");
        wide += usize::from(rows == 3);
        p.record_step(100, 1, rows, if rows == 3 { 100.0 } else { 1.0 });
    }
    assert!(wide < 20, "{wide} of 400 rounds");
    // A step without drafts is no width's.
    let two = p.step_ms((context_bucket(100), 1), 0);
    p.record_step(100, 1, 1, 1000.0);
    assert_eq!(p.step_ms((context_bucket(100), 1), 0), two);
}

#[test]
fn chances_follow_what_was_accepted() {
    let mut p = TreePolicy::new(16);
    let t = tree(&[(1, 0, 0.6), (2, 0, 0.6), (3, 1, 0.6)]);
    let before = p.reach(&t);
    // Siblings never promise more than one token between them.
    assert!((before[0] + before[1] - 1.0).abs() < 1e-6 && (before[2] - 0.36).abs() < 1e-6);
    let miss = Outcome {
        appended: vec![9],
        accepted: 0,
        poisoned: false,
    };
    let second = Outcome {
        appended: vec![2, 9],
        accepted: 1,
        poisoned: false,
    };
    for _ in 0..50 {
        p.learn_tree(&t, &[0], &miss);
        p.learn_tree(&t, &[0, 2], &second);
    }
    let after = p.reach(&t);
    assert!(after[0] < 0.2, "{after:?}");
    assert!((0.4..0.6).contains(&after[1]), "{after:?}");
}

#[test]
fn counters_add_up() {
    let (mut a, mut b) = (TreeCounters::default(), TreeCounters::default());
    a.record(16, 4);
    b.record(24, 6);
    a.add(&b);
    assert_eq!((a.rounds, a.rows, a.kept), (2, 40, 10));
}
