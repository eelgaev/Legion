use super::*;
use crate::engine::sampling::Rng;

/// Rows with fixed distributions (independent of what was appended), seeded draws.
struct Fixed {
    rows: Vec<Dist>,
    rng: Rng,
    pushed: Vec<u32>,
}

impl Target for Fixed {
    fn dist(&mut self, i: usize) -> Option<Dist> {
        Some(self.rows[i].clone())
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

#[test]
fn greedy_takes_the_longest_matching_prefix_and_the_bonus() {
    let rows = vec![
        Dist::Greedy(5),
        Dist::Greedy(6),
        Dist::Greedy(7),
        Dist::Greedy(8),
    ];
    let never = |_| false;
    let mut t = fixed(rows.clone(), 0);
    let o = verify(&mut t, &[5, 6, 7], &[], never);
    assert_eq!(o.appended, vec![5, 6, 7, 8]);
    assert_eq!(o.accepted, 3);
    assert_eq!(t.pushed, o.appended);

    let o = verify(&mut fixed(rows.clone(), 0), &[5, 9, 7], &[], never);
    assert_eq!((o.appended, o.accepted), (vec![5, 6], 1));
    let o = verify(&mut fixed(rows.clone(), 0), &[1, 6, 7], &[], never);
    assert_eq!((o.appended, o.accepted), (vec![5], 0));
    let o = verify(&mut fixed(rows.clone(), 0), &[], &[], never);
    assert_eq!((o.appended, o.accepted), (vec![5], 0));
    // An accepted stop token ends the step.
    let o = verify(&mut fixed(rows, 0), &[5, 6, 7], &[], |t| t == 6);
    assert_eq!((o.appended, o.accepted), (vec![5, 6], 2));
}

/// What was accepted before a poisoned row stands; nothing is picked from it (#1496).
#[test]
fn a_poisoned_row_ends_the_walk() {
    struct Poisoned(Fixed, usize);
    impl Target for Poisoned {
        fn dist(&mut self, i: usize) -> Option<Dist> {
            (i != self.1).then(|| self.0.dist(i))?
        }
        fn uniform(&mut self) -> f64 {
            self.0.uniform()
        }
        fn push(&mut self, token: u32) {
            self.0.push(token);
        }
    }
    for (bad, want) in [(0, vec![]), (1, vec![5]), (2, vec![5, 6])] {
        let rows = vec![Dist::Greedy(5), Dist::Greedy(6), Dist::Greedy(7)];
        let mut t = Poisoned(fixed(rows, 0), bad);
        let o = verify(&mut t, &[5, 6], &[], |_| false);
        assert_eq!((o.appended, o.accepted, o.poisoned), (want, bad, true));
    }
    // A row past the walk's end is never looked at.
    let rows = vec![Dist::Greedy(5), Dist::Greedy(6)];
    let o = verify(&mut Poisoned(fixed(rows, 0), 1), &[9], &[], |_| false);
    assert_eq!((o.appended, o.poisoned), (vec![5], false));
}

fn probs(p: &[f64]) -> Dist {
    Dist::Probs(p.iter().enumerate().map(|(i, &x)| (i as u32, x)).collect())
}

/// Asserts that `counts` (over `n` draws) matches `p` within 5 standard deviations per
/// token, and that the chi-square statistic is plausible.
fn assert_matches(counts: &[usize], p: &[f64], n: usize, what: &str) {
    let mut chi2 = 0.0;
    let mut dof = 0;
    for (i, (&c, &pi)) in counts.iter().zip(p).enumerate() {
        let expect = pi * n as f64;
        let sd = (n as f64 * pi * (1.0 - pi)).sqrt().max(1.0);
        assert!(
            (c as f64 - expect).abs() < 5.0 * sd,
            "{what}: token {i}: {c} draws, expected {expect:.0} (counts {counts:?})"
        );
        if expect > 0.0 {
            chi2 += (c as f64 - expect).powi(2) / expect;
            dof += 1;
        } else {
            assert_eq!(c, 0, "{what}: token {i} has probability 0");
        }
    }
    // chi2 with dof - 1 degrees of freedom: mean dof - 1, far tail below ~ 3 * dof + 20.
    assert!(
        chi2 < (3 * dof + 20) as f64,
        "{what}: chi2 {chi2:.1}, dof {dof}"
    );
}

#[test]
fn rejection_sampling_with_point_drafts_keeps_the_target_distribution() {
    // Two verify rows with different distributions; drafts proposed by a fixed rule (as
    // a model-free drafter would). The first appended token must follow p0; given that
    // the first draft was accepted, the second must follow p1.
    let p0 = [0.5, 0.3, 0.15, 0.05, 0.0];
    let p1 = [0.1, 0.1, 0.2, 0.25, 0.35];
    let p2 = [0.2, 0.2, 0.2, 0.2, 0.2];
    let n = 200_000;
    for drafts in [[1u32, 4], [0, 0], [3, 2], [4, 1]] {
        let mut first = [0usize; 5];
        let mut second = [0usize; 5];
        let mut n_second = 0;
        let mut t = fixed(vec![probs(&p0), probs(&p1), probs(&p2)], 11);
        for _ in 0..n {
            let o = verify(&mut t, &drafts, &[], |_| false);
            first[o.appended[0] as usize] += 1;
            if o.accepted >= 1 {
                second[o.appended[1] as usize] += 1;
                n_second += 1;
            }
        }
        assert_matches(&first, &p0, n, &format!("drafts {drafts:?}, row 0"));
        assert_matches(&second, &p1, n_second, &format!("drafts {drafts:?}, row 1"));
    }
}

#[test]
fn rejection_sampling_with_draft_distributions_keeps_the_target_distribution() {
    // The drafter samples its draft from q; acceptance is min(1, p/q), the residual
    // norm(max(0, p - q)).
    let p = [0.4, 0.05, 0.3, 0.25, 0.0];
    let p_next = [0.2, 0.2, 0.2, 0.2, 0.2];
    for q in [
        [0.1f32, 0.6, 0.1, 0.1, 0.1],
        [0.4, 0.05, 0.3, 0.25, 0.0], // q == p: always accepted
        [0.0, 0.0, 0.0, 0.0, 1.0],   // always rejected
    ] {
        let n = 200_000;
        let mut rng = Rng::new(5);
        let mut t = fixed(vec![probs(&p), probs(&p_next)], 3);
        let mut counts = [0usize; 5];
        let mut accepted = 0;
        for _ in 0..n {
            let d = draw(
                q.iter().enumerate().map(|(i, &x)| (i as u32, f64::from(x))),
                rng.next_f64(),
            );
            let o = verify(&mut t, &[d], &[q.to_vec()], |_| false);
            counts[o.appended[0] as usize] += 1;
            accepted += o.accepted;
        }
        assert_matches(&counts, &p, n, &format!("q {q:?}"));
        // Acceptance probability is sum_x min(p(x), q(x)).
        let expect: f64 = p.iter().zip(&q).map(|(&a, &b)| a.min(f64::from(b))).sum();
        let rate = accepted as f64 / n as f64;
        assert!(
            (rate - expect).abs() < 0.01,
            "q {q:?}: rate {rate}, expected {expect}"
        );
    }
}

#[test]
fn residual_without_mass_falls_back_to_p() {
    // p == q, the draft rejected only by rounding: still a valid token from p.
    let p = [(0u32, 0.5), (1, 0.5)];
    let q = [0.5f32, 0.5];
    assert_eq!(residual(&p, Some(&q), 0, 0.7), 1);
    assert_eq!(residual(&p, None, 0, 0.99), 1);
    assert_eq!(residual(&p, None, 1, 0.01), 0);
}
