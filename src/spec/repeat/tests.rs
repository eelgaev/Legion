use super::*;
use crate::engine::sampling::Rng;
use crate::spec::accept::{Dist, Outcome, Target, verify};
use crate::spec::tree::{grow, verify_tree};

/// A target whose next token depends on the last one only, sampled or greedy.
struct Chain {
    p: [[f64; 5]; 5],
    greedy: bool,
    rng: Rng,
}

impl Chain {
    fn best(&self, t: u32) -> u32 {
        let row = &self.p[t as usize];
        (0..5).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap() as u32
    }
}

/// Its rows of a verify step: each one after the token that was fed there.
struct Rows<'a> {
    of: &'a mut Chain,
    fed: Vec<u32>,
}

impl Target for Rows<'_> {
    fn dist(&mut self, i: usize) -> Option<Dist> {
        let t = self.fed[i];
        Some(if self.of.greedy {
            Dist::Greedy(self.of.best(t))
        } else {
            let row = self.of.p[t as usize].iter().enumerate();
            Dist::Probs(row.map(|(i, &x)| (i as u32, x)).collect())
        })
    }
    fn uniform(&mut self) -> f64 {
        self.of.rng.next_f64()
    }
    fn push(&mut self, _: u32) {}
}

/// 0 1 2 3 and again, mostly.
fn chain(greedy: bool) -> Chain {
    Chain {
        p: [
            [0.02, 0.9, 0.03, 0.03, 0.02],
            [0.05, 0.05, 0.8, 0.05, 0.05],
            [0.02, 0.02, 0.02, 0.92, 0.02],
            [0.85, 0.03, 0.04, 0.03, 0.05],
            [0.3, 0.3, 0.2, 0.1, 0.1],
        ],
        greedy,
        rng: Rng::new(11),
    }
}

const K: usize = 3;

/// The drafter's candidates behind `t`: not quite the target's.
fn next(t: u32) -> Vec<(u32, f32)> {
    match t {
        0 => vec![(1, 0.8), (2, 0.1)],
        1 => vec![(2, 0.9), (4, 0.05)],
        2 => vec![(3, 0.7), (0, 0.2)],
        3 => vec![(0, 0.6), (4, 0.3)],
        _ => vec![(1, 0.5), (0, 0.4)],
    }
}

/// Step times that make every row cheap.
fn time(r: &mut Repeat) {
    for rows in [2, 4, 16, 32, 64] {
        for _ in 0..3 {
            r.record_step(100, rows, 50.0 + 0.1 * rows as f64);
        }
    }
}

/// One round as the engine runs it: `(what it appends, whether it added drafts)`.
fn round(
    target: &mut Chain,
    r: &mut Repeat,
    trees: Option<&TreePolicy>,
    seq: SeqId,
    text: &mut Vec<u32>,
) -> (Outcome, bool) {
    let last = text[text.len() - 1];
    let (mut line, mut chance) = (Vec::new(), Vec::new());
    for _ in 0..K {
        let (t, c) = next(line.last().copied().unwrap_or(last))[0];
        line.push(t);
        chance.push(c);
    }
    let tree = trees.map(|_| grow(last, 6, K, |_, t| next(t)));
    r.start(seq, text);
    let line_next = follow(text, &line, 60);
    let end = tree.as_ref().and_then(|t| t.at_depth(K));
    let behind = end.map(|(leaf, path)| (leaf, follow(text, &path, 60)));
    let block = Block {
        chance: &chance,
        line_next: if trees.is_some() { &[] } else { &line_next },
        tree: (tree.as_ref().zip(behind.as_ref())).map(|(t, (leaf, n))| (t, *leaf, &n[..])),
    };
    let base = tree.as_ref().map_or(Base::Line(K), Base::Tree);
    let rows = 1 + tree.as_ref().map_or(K, DraftTree::len);
    let c = r.choose(block, base, rows, trees, (100, 5.0));
    if c.is_none() {
        r.turned_down(text.len(), &line, &line_next);
    }
    let (o, reached, right, extra) = match (tree, &c) {
        (Some(mut t), c) => {
            let (mut own, mut leaf) = (t.len(), 0);
            if let Some(c) = c {
                own = c.nodes.unwrap();
                t.truncate(own);
                let (l, n) = behind.unwrap();
                t.extend(l, &n[..c.extra]);
                leaf = l;
            }
            let fed = [&[last], &t.tokens[..]].concat();
            let (o, path) = verify_tree(&mut Rows { of: target, fed }, &t, |_| false);
            let right = path.iter().filter(|&&row| row > own).count();
            (o, path.contains(&leaf), right, t.len() - own)
        }
        (None, c) => {
            let extra = c.as_ref().map_or(0, |c| c.extra);
            line.extend(&line_next[..extra]);
            let fed = [&[last], &line[..]].concat();
            let o = verify(&mut Rows { of: target, fed }, &line, &[], |_| false);
            let right = o.accepted.saturating_sub(K);
            r.learn_line(&chance, K, o.accepted.min(K));
            (o.clone(), o.accepted >= K, right, extra)
        }
    };
    if c.is_some() {
        r.learn(reached, right, right < extra);
    }
    text.extend(&o.appended);
    (o, c.is_some())
}

/// A prompt that repeats itself, so nearly every block ends in repeated text.
fn prompt() -> Vec<u32> {
    [0, 1, 2, 3].repeat(6)
}

/// The text's distribution must be plain sampling's at every place, although what is drafted
/// follows the tokens sampled before, and how much of it how earlier rounds went.
#[test]
fn sampled_text_keeps_the_targets_distribution() {
    const N: usize = 24;
    for (what, fixed, tree) in [
        ("line, always", true, false),
        ("line, priced", false, false),
        ("tree, priced", false, true),
    ] {
        let mut target = chain(false);
        let p = target.p;
        let mut r = Repeat::new(if tree { 32 } else { 64 }, fixed);
        time(&mut r);
        let policy = TreePolicy::new(32);
        let mut at = [[0usize; 5]; N];
        let mut pairs = [[0usize; 5]; 5];
        let (mut added, trials) = (0, 40_000);
        for seq in 0..trials {
            let mut text = prompt();
            let start = text.len();
            while text.len() < start + N {
                let trees = tree.then_some(&policy);
                added += usize::from(round(&mut target, &mut r, trees, seq, &mut text).1);
            }
            for (i, &t) in text[start..start + N].iter().enumerate() {
                at[i][t as usize] += 1;
            }
            // A pair at a fixed place: it says whether each token follows the one before it.
            pairs[text[start + 9] as usize][text[start + 10] as usize] += 1;
        }
        assert!(
            added > trials as usize / 2,
            "{what}: {added} rounds added drafts"
        );
        let near = |counts: &[usize; 5], p: &[f64; 5], place: String| {
            let n: usize = counts.iter().sum();
            for (i, (&c, &pi)) in counts.iter().zip(p).enumerate() {
                let want = pi * n as f64;
                let sd = (want * (1.0 - pi)).sqrt().max(1.0);
                assert!(
                    (c as f64 - want).abs() < 5.0 * sd,
                    "{what}, {place}: token {i}: {c}, expected {want:.0} of {n}"
                );
            }
        };
        let mut want = p[3];
        for (i, counts) in at.iter().enumerate() {
            near(counts, &want, format!("place {i}"));
            let mut then = [0.0; 5];
            for (a, row) in want.iter().zip(&p) {
                then.iter_mut().zip(row).for_each(|(t, b)| *t += a * b);
            }
            want = then;
        }
        for (a, counts) in pairs.iter().enumerate() {
            near(counts, &p[a], format!("after token {a}"));
        }
    }
}

#[test]
fn greedy_text_is_the_plain_one() {
    for (fixed, tree) in [(true, false), (false, false), (false, true)] {
        let mut target = chain(true);
        let mut r = Repeat::new(32, fixed);
        time(&mut r);
        let policy = TreePolicy::new(32);
        let mut text = prompt();
        let mut rounds = 0;
        while text.len() < 400 {
            let trees = tree.then_some(&policy);
            let (_, added) = round(&mut target, &mut r, trees, 1, &mut text);
            assert!(added, "every block ends in repeated text here");
            rounds += 1;
        }
        assert!(text.iter().enumerate().all(|(i, &t)| t as usize == i % 4));
        assert!(rounds < 376 / (K + 1), "{rounds} rounds");
    }
}

#[test]
fn only_a_long_enough_match_is_followed() {
    let text: Vec<u32> = (0..30).chain([99]).chain(0..5).collect();
    // 0..5 and the block 5, 6: 7 tokens came before, one too few.
    let mut h = text.clone();
    assert!(follow(&mut h, &[5, 6], 9).is_empty());
    // With 7 they are 8, and what followed is drafted, up to the limit.
    assert_eq!(follow(&mut h, &[5, 6, 7], 9), (8..17).collect::<Vec<u32>>());
    assert!(follow(&mut h, &[5, 6, 7], 0).is_empty());
    // A block that left the text.
    assert!(follow(&mut h, &[5, 6, 50], 9).is_empty());
    assert_eq!(h, text, "the history is left as it was");
    // The occurrence ends where the text does: around again.
    let mut h = [1, 2, 3].repeat(5);
    assert_eq!(follow(&mut h, &[1, 2], 5), [3, 1, 2, 3, 1]);
}

fn block<'a>(chance: &'a [f32], line_next: &'a [u32]) -> Block<'a> {
    Block {
        chance,
        line_next,
        tree: None,
    }
}

#[test]
fn a_round_grows_only_where_its_rows_pay() {
    let (sure, next) = ([0.99; 15], [7; 60]);
    let choose = |r: &Repeat, chance: &[f32], next: &[u32]| {
        r.choose(block(chance, next), Base::Line(15), 16, None, (100, 10.0))
    };
    let mut r = Repeat::new(64, false);
    // Nothing timed yet: the round as it is.
    assert_eq!(choose(&r, &sure, &next), None);
    for _ in 0..3 {
        r.record_step(100, 16, 76.0);
    }
    // The first wide step is a try; no match, no try.
    assert_eq!(choose(&r, &sure, &next).unwrap().rows, 64);
    assert_eq!(choose(&r, &sure, &[]), None);
    for _ in 0..3 {
        r.record_step(100, 32, 86.0);
        r.record_step(100, 64, 113.0);
    }
    // A drafter unsure of its block, or repeats that went wrong: not worth the rows.
    assert_eq!(choose(&r, &[0.5; 15], &next), None);
    for _ in 0..40 {
        r.learn(true, 0, true);
    }
    assert_eq!(choose(&r, &sure, &next), None);
    // Blocks that were wrong before their end say nothing about the repeat.
    let before = r.gain(8);
    r.learn(false, 0, true);
    assert_eq!(r.gain(8), before);
    // Repeats that went right.
    for _ in 0..40 {
        r.learn(true, 48, false);
    }
    let c = choose(&r, &sure, &next).unwrap();
    assert_eq!((c.rows, c.extra, c.nodes), (64, 48, None));
    // A short one takes no wider a step than it fills.
    let c = choose(&r, &sure, &next[..5]).unwrap();
    assert_eq!((c.rows, c.extra), (24, 5));
}

#[test]
fn a_fixed_depth_takes_all_there_is_whatever_the_times() {
    let r = Repeat::new(40, true);
    let next = [7; 60];
    let choose = |n: usize| {
        let b = block(&[0.1; 15], &next[..n]);
        r.choose(b, Base::Line(15), 16, None, (100, 0.0))
    };
    let c = |rows, extra| {
        Some(Choice {
            rows,
            extra,
            nodes: None,
        })
    };
    assert_eq!(choose(0), None);
    assert_eq!(choose(3), c(24, 3));
    assert_eq!(choose(16), c(32, 16));
    assert_eq!(choose(60), c(40, 24));
    // No room behind the block.
    assert_eq!(
        Repeat::new(16, true).choose(
            block(&[0.1; 15], &next),
            Base::Line(15),
            16,
            None,
            (100, 0.0)
        ),
        None
    );
}

/// A repeat that was not drafted still teaches: else one bad stretch would end it for good.
#[test]
fn a_repeat_turned_down_is_compared_with_the_text() {
    let mut r = Repeat::new(64, false);
    let mut h: Vec<u32> = (0..10).collect();
    r.start(1, &h);
    let prior = r.gain(4);
    r.turned_down(h.len(), &[10, 11], &[12, 13, 14]);
    h.extend([10, 11, 12]);
    r.start(1, &h);
    assert_eq!(r.gain(4), prior, "not past it yet");
    h.extend([13, 14]);
    r.start(1, &h);
    let right = r.gain(4);
    assert!(right > prior);
    r.turned_down(h.len(), &[15], &[16, 17]);
    h.extend([15, 16, 90]);
    r.start(1, &h);
    assert!(r.gain(4) < right);
    // The block itself was wrong: nothing learned.
    let now = r.gain(4);
    r.turned_down(h.len(), &[1, 2], &[3]);
    h.extend([1, 7, 3]);
    r.start(1, &h);
    assert_eq!(r.gain(4), now);
    // Another sequence starts afresh.
    r.start(2, &h);
    assert_eq!(r.gain(4), prior);
}

#[test]
fn a_tree_goes_on_from_its_likeliest_path_to_the_blocks_end() {
    // The best first token is a dead end; the path behind the second one is the likeliest.
    let t = grow(0, 9, 3, |at, t| match (at, t) {
        (0, _) => vec![(1, 0.5), (2, 0.45)],
        (_, 1) => vec![(8, 0.1)],
        _ => vec![(t + 1, 0.95)],
    });
    let (leaf, path) = t.at_depth(3).unwrap();
    assert_eq!(path, [2, 3, 4]);
    assert_eq!(t.at_depth(4), None);
    let mut on = t.clone();
    on.extend(leaf, &[5, 6]);
    assert_eq!(on.len(), t.len() + 2);
    assert_eq!(on.at_depth(5).unwrap().1, [2, 3, 4, 5, 6]);
    on.truncate(t.len());
    assert_eq!(on, t);
    // Its rows fit a masked step with the drafts added.
    let policy = TreePolicy::new(32);
    let mut r = Repeat::new(64, false);
    time(&mut r);
    let big = grow(0, 31, 3, |_, t| {
        vec![(t + 1, 0.9), (50, 0.05), (51, 0.02), (52, 0.02)]
    });
    let (leaf, _) = big.at_depth(3).unwrap();
    let next = [7; 40];
    let b = Block {
        chance: &[0.9; 3],
        line_next: &[],
        tree: Some((&big, leaf, &next)),
    };
    let base = Base::Tree(&big);
    let c = r.choose(b, base, 32, Some(&policy), (100, 5.0)).unwrap();
    assert_eq!((c.rows, c.extra), (32, 12));
    assert_eq!(c.nodes, Some(19));
}
