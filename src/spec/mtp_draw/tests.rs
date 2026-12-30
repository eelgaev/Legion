use super::*;
use crate::engine::SamplingParams;
use crate::engine::sampling::Sampler;
use crate::spec::accept::{self, Dist, Target};
use crate::spec::depth::ChainStop;

/// `q` is the softmax at the temperature over the kept tokens, sums to 1, and draws follow it.
#[test]
fn a_draft_is_drawn_from_the_distribution_it_reports() {
    let row = [1.0f32, 0.2, -0.5, f32::NEG_INFINITY, 0.9];
    let ids = [3u32, 5, 6, 8, 9];
    for t in [0.5f32, 1.0, 2.0] {
        let total: f32 = row.iter().map(|x| (x / t).exp()).sum();
        let (_, q) = draw(&row, Some(&ids), 12, t, 0.0).unwrap();
        assert_eq!(q.len(), 12);
        for (x, &id) in row.iter().zip(&ids) {
            assert!((q[id as usize] - (x / t).exp() / total).abs() < 1e-6);
        }
        assert!((q.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        const N: usize = 100_000;
        let mut seen = [0usize; 12];
        let mut rng = Rng::new(3);
        for _ in 0..N {
            seen[draw(&row, Some(&ids), 12, t, rng.next_f64()).unwrap().0 as usize] += 1;
        }
        for (n, &p) in seen.iter().zip(&q) {
            let p = f64::from(p);
            let sd = (N as f64 * p * (1.0 - p)).sqrt().max(1.0);
            assert!((*n as f64 - N as f64 * p).abs() < 5.0 * sd, "{seen:?}");
        }
    }
}

/// Wide rows keep their likeliest tokens only; every draw has a `q` above 0, at both ends of the
/// uniform's range too. A row without a finite largest value draws nothing.
#[test]
fn unlikely_tokens_are_left_out() {
    let row: Vec<f32> = (0..5000).map(|i| ((i * 37) % 5000) as f32 * 1e-3).collect();
    for (t, most) in [(2.0, MAX_KEPT), (0.01, 121)] {
        for u in [0.0, 0.5, 1.0 - 1e-16, 1.0] {
            let (token, q) = draw(&row, None, 5000, t, u).unwrap();
            let kept = q.iter().filter(|&&p| p > 0.0).count();
            assert!(kept <= most && kept > 100, "{kept}");
            assert!(q[token as usize] > 0.0);
            let least = (0..5000).filter(|&i| q[i] > 0.0).map(|i| row[i]);
            assert!(least.fold(9.0, f32::min) > 5.0 - 0.001 * (kept + 2) as f32);
        }
    }
    assert!(draw(&[f32::NAN; 4], None, 4, 1.0, 0.5).is_none());
    assert!(draw(&[f32::NEG_INFINITY; 4], None, 4, 1.0, 0.5).is_none());
    assert!(draw(&[0.0, f32::INFINITY], None, 2, 1.0, 0.5).is_none());
}

#[test]
fn only_sequences_added_draw() {
    let mut off = MtpDraws::new(0.0);
    off.add(1, Rng::new(1));
    assert!(!off.on() && !off.draws(1));
    let mut on = MtpDraws::new(1.0);
    on.add(1, Rng::new(1));
    assert!(on.on() && on.draws(1) && !on.draws(2));
    // A row that cannot be drawn from: the head's pick, certain.
    let (t, q) = on.draft(1, &[f32::NAN; 3], None, 3, 2);
    assert_eq!((t, q), (2, vec![0.0, 0.0, 1.0]));
    on.release(1);
    assert!(!on.draws(1));
}

/// The target of [`a_drawn_chain_keeps_the_targets_distribution`]: logits by the last token,
/// through the server's own sampler (as #1495's test).
struct Bigram<'a> {
    logits: &'a [[f32; 4]; 4],
    sampler: Sampler,
    last: u32,
}

impl Target for Bigram<'_> {
    fn dist(&mut self, _: usize) -> Option<Dist> {
        (self.sampler).dist(&mut self.logits[self.last as usize].clone())
    }
    fn uniform(&mut self) -> f64 {
        self.sampler.uniform()
    }
    fn push(&mut self, token: u32) {
        self.last = token;
    }
}

/// Which chance ends the chain.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Stop {
    /// The likeliest token's, as [`MtpDrafter`](crate::engine::lm) does.
    Likeliest,
    /// The drawn token's: wrong, the test must see it.
    Drawn,
}

/// The most standard deviations any of the 64 first three tokens is off, and the rounds whose
/// chain ended early.
fn worst(
    logits: &[[f32; 4]; 4],
    params: &SamplingParams,
    temperature: f32,
    (p_min, chain): (f32, Option<ChainStop>),
    stop: Stop,
) -> (f64, usize) {
    const N: usize = 60_000;
    const DEPTH: usize = 3;
    let head = [
        [1.2f32, 2.1, -0.2, 0.0],
        [0.3, 0.1, 1.0, 0.8],
        [2.6, 0.2, 0.4, -1.0],
        [0.5, 0.5, 0.4, 0.6],
    ];
    let mut t = Bigram {
        logits,
        sampler: Sampler::new(params),
        last: 0,
    };
    let chance: Vec<Vec<f64>> = (0..4)
        .map(|p| {
            let d = t.sampler.dist(&mut logits[p].clone()).unwrap();
            (0..4).map(|c| d.prob(c)).collect()
        })
        .collect();
    let mut rng = t.sampler.draft_rng(0);
    let (mut seen, mut early) = ([0usize; 64], 0);
    for _ in 0..N {
        let mut out: Vec<u32> = Vec::new();
        t.last = 0;
        while out.len() < 3 {
            // The drafter's round: position by position, ended before the draft is kept.
            let (mut tokens, mut probs) = (Vec::new(), Vec::new());
            let (mut last, mut so_far) = (t.last, 1.0);
            while tokens.len() < DEPTH {
                let row = &head[last as usize];
                let (d, q) = draw(row, None, 4, temperature, rng.next_f64()).unwrap();
                let total: f32 = row.iter().map(|x| x.exp()).sum();
                let sure = match stop {
                    Stop::Likeliest => row.iter().copied().fold(f32::MIN, f32::max),
                    Stop::Drawn => row[d as usize],
                }
                .exp()
                    / total;
                let mut pays = sure >= p_min;
                if let Some(c) = &chain {
                    let (next, ok) = c.next(so_far, tokens.is_empty(), sure);
                    so_far = next;
                    pays &= ok;
                }
                if !pays {
                    early += 1;
                    break;
                }
                tokens.push(d);
                probs.push(q);
                last = d;
            }
            out.extend(accept::verify(&mut t, &tokens, &probs, |_| false).appended);
        }
        seen[(out[0] * 16 + out[1] * 4 + out[2]) as usize] += 1;
    }
    let off = (0..64)
        .map(|i| {
            let p = chance[0][i / 16] * chance[i / 16][i / 4 % 4] * chance[i / 4 % 4][i % 4];
            let sd = (N as f64 * p * (1.0 - p)).sqrt();
            (seen[i] as f64 - N as f64 * p).abs() / sd.max(0.5)
        })
        .fold(0.0, f64::max);
    (off, early)
}

/// `--spec-draft-temperature` with an MTP head (#1504): the head's rounds (a draw a position, the
/// chain ended by the confidence floor or `--spec-chain-stop`) and the rejection sampler, round
/// after round until three tokens are there. How often each three come up is compared with the
/// product of the target's own chances. Request and drafts share a seed, as in the server.
#[test]
fn a_drawn_chain_keeps_the_targets_distribution() {
    let logits = [
        [0.3f32, 1.4, 0.1, 0.9],
        [1.0, 0.0, 1.1, -0.5],
        [0.2, 0.3, 0.4, 1.6],
        [1.8, 0.1, -0.2, 0.6],
    ];
    let plain = SamplingParams {
        seed: Some(5),
        temperature: 1.0,
        ..Default::default()
    };
    let settings = [
        ("plain", plain.clone()),
        (
            "top-k",
            SamplingParams {
                top_k: 2,
                ..plain.clone()
            },
        ),
        (
            "top-p",
            SamplingParams {
                top_p: 0.8,
                ..plain.clone()
            },
        ),
        (
            "cool",
            SamplingParams {
                temperature: 0.7,
                ..plain.clone()
            },
        ),
    ];
    let chain = ChainStop::of_rates(|c| c, 0.25);
    let stops = [(0.0, None), (0.5, None), (0.0, Some(chain))];
    let mut wrong = Vec::new();
    for (name, params) in &settings {
        for temperature in [0.6f32, 1.0, 1.5] {
            for (i, &stop) in stops.iter().enumerate() {
                let (off, early) = worst(&logits, params, temperature, stop, Stop::Likeliest);
                assert_eq!(early > 0, i > 0, "stop {i} never ended a chain");
                if off > 5.0 {
                    wrong.push(format!("{name}, {temperature}, stop {i}: {off:.1} sd"));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    // The test sees a chain ended by what was drawn.
    for stop in [(0.4, None), (0.0, Some(chain))] {
        let (off, _) = worst(&logits, &plain, 1.0, stop, Stop::Drawn);
        assert!(off > 10.0, "{off:.1} sd");
    }
}
