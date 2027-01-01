use super::*;

fn params(temperature: f32) -> SamplingParams {
    SamplingParams {
        temperature,
        seed: Some(7),
        ..Default::default()
    }
}

/// Draw counts per token over `n` samples.
fn histogram(p: &SamplingParams, logits: &[f32], n: usize) -> Vec<usize> {
    let mut s = Sampler::new(p);
    let mut h = vec![0; logits.len()];
    for _ in 0..n {
        h[s.sample(&mut logits.to_vec()).unwrap() as usize] += 1;
    }
    h
}

#[test]
fn rng_is_deterministic_and_uniform() {
    let a: Vec<u64> = (0..4)
        .scan(Rng::new(1), |r, _| Some(r.next_u64()))
        .collect();
    let b: Vec<u64> = (0..4)
        .scan(Rng::new(1), |r, _| Some(r.next_u64()))
        .collect();
    assert_eq!(a, b);
    let mut r = Rng::new(3);
    let mean = (0..100_000).map(|_| r.next_f64()).sum::<f64>() / 100_000.0;
    assert!((mean - 0.5).abs() < 0.01, "mean {mean}");
}

#[test]
fn temperature_zero_is_greedy() {
    let logits = [0.5, 3.0, 2.9, -1.0];
    let mut s = Sampler::new(&SamplingParams {
        seed: None,
        ..params(0.0)
    });
    for _ in 0..10 {
        assert_eq!(s.sample(&mut logits.to_vec()), Some(1));
    }
}

#[test]
fn same_seed_same_tokens() {
    let logits: Vec<f32> = (0..50).map(|i| (i % 7) as f32 * 0.3).collect();
    let run = || {
        let mut s = Sampler::new(&params(1.0));
        (0..32)
            .map(|_| s.sample(&mut logits.clone()).unwrap())
            .collect::<Vec<_>>()
    };
    assert_eq!(run(), run());
    let mut other = Sampler::new(&SamplingParams {
        seed: Some(8),
        ..params(1.0)
    });
    let third: Vec<u32> = (0..32)
        .map(|_| other.sample(&mut logits.clone()).unwrap())
        .collect();
    assert_ne!(run(), third);
}

#[test]
fn samples_follow_softmax() {
    // p = softmax([0, ln 3]) = [0.25, 0.75].
    let logits = [0.0, 3f32.ln()];
    let h = histogram(&params(1.0), &logits, 20_000);
    let frac = h[1] as f64 / 20_000.0;
    assert!((frac - 0.75).abs() < 0.02, "{frac}");
    // Temperature 2 flattens to softmax([0, ln 3 / 2]) = [0.366, 0.634].
    let h = histogram(&params(2.0), &logits, 20_000);
    let frac = h[1] as f64 / 20_000.0;
    assert!((frac - 0.634).abs() < 0.02, "{frac}");
}

#[test]
fn top_k_keeps_the_k_best() {
    let logits = [1.0, 4.0, 3.0, 2.0, 0.0];
    let p = SamplingParams {
        top_k: 2,
        ..params(5.0)
    };
    let h = histogram(&p, &logits, 2000);
    assert_eq!(h[0] + h[3] + h[4], 0, "{h:?}");
    assert!(h[1] > 0 && h[2] > 0);
}

#[test]
fn top_p_keeps_the_nucleus() {
    // probs ~ [0.6, 0.3, 0.1]: top_p 0.8 keeps the first two.
    let logits = [0.6f32.ln(), 0.3f32.ln(), 0.1f32.ln()];
    let p = SamplingParams {
        top_p: 0.8,
        ..params(1.0)
    };
    let h = histogram(&p, &logits, 3000);
    assert_eq!(h[2], 0, "{h:?}");
    let frac = h[0] as f64 / 3000.0;
    assert!((frac - 2.0 / 3.0).abs() < 0.03, "{frac}");
    // A tiny top_p still keeps the best token.
    let p = SamplingParams {
        top_p: 1e-6,
        ..params(1.0)
    };
    assert_eq!(histogram(&p, &logits, 100)[0], 100);
}

#[test]
fn top_p_over_a_large_vocabulary() {
    // Flat over 5000 tokens: the first pass (1024) cannot cover 0.5, the full sort must.
    let logits = vec![0.0f32; 5000];
    let p = SamplingParams {
        top_p: 0.5,
        ..params(1.0)
    };
    let s = Sampler::new(&p);
    assert_eq!(s.candidates(&logits).unwrap().len(), 2500);
    let s = Sampler::new(&SamplingParams { top_p: 0.6, ..p });
    // Peaked (p ~ [0.525, 0.475, tiny...]): the first pass covers it, both are needed.
    let mut logits = vec![-20.0f32; 5000];
    logits[10] = 0.0;
    logits[20] = -0.1;
    let n = s.candidates(&logits).unwrap().len();
    assert_eq!(n, 2, "{n}");
}

#[test]
fn min_p_drops_unlikely_tokens() {
    // probs ∝ [1, 0.5, 0.05]: min_p 0.1 drops the last.
    let logits = [0.0, 0.5f32.ln(), 0.05f32.ln()];
    let p = SamplingParams {
        min_p: 0.1,
        ..params(1.0)
    };
    let h = histogram(&p, &logits, 3000);
    assert_eq!(h[2], 0, "{h:?}");
    assert!(h[1] > 0);
}

#[test]
fn penalties_push_seen_tokens_down() {
    let mut s = Sampler::new(&SamplingParams {
        presence_penalty: 0.5,
        frequency_penalty: 0.25,
        ..params(0.0)
    });
    s.accept(0);
    s.accept(0);
    s.accept(1);
    let mut logits = vec![2.0, 2.0, 1.5];
    assert_eq!(s.sample(&mut logits), Some(2));
    assert_eq!(logits, vec![2.0 - 0.5 - 0.5, 2.0 - 0.5 - 0.25, 1.5]);

    let mut s = Sampler::new(&SamplingParams {
        repetition_penalty: 2.0,
        ..params(0.0)
    });
    s.accept(0);
    s.accept(1);
    let mut logits = vec![3.0, -1.0, 1.6];
    assert_eq!(s.sample(&mut logits), Some(2));
    assert_eq!(logits, vec![1.5, -2.0, 1.6]);
}

#[test]
fn repetition_penalty_counts_the_prompt_once_per_token() {
    let p = SamplingParams {
        repetition_penalty: 2.0,
        ..params(0.0)
    };
    // 0 twice in the prompt, 9 is past the row; 0 and 3 generated.
    let mut s = Sampler::for_prompt(&p, &[9, 1, 0, 0]);
    let row = [8.0f32, -1.0, 3.0, 5.0];
    let mut logits = row;
    assert_eq!(s.sample(&mut logits), Some(3));
    assert_eq!(logits, [4.0, -2.0, 3.0, 5.0]);
    for t in [0, 3, 3] {
        s.accept(t);
    }
    let mut logits = row;
    assert_eq!(s.dist(&mut logits), Some(Dist::Greedy(0)));
    assert_eq!(logits, [4.0, -2.0, 3.0, 2.5]);
}

#[test]
fn presence_and_frequency_penalties_do_not_see_the_prompt() {
    let p = SamplingParams {
        presence_penalty: 0.5,
        frequency_penalty: 0.25,
        ..params(0.0)
    };
    let row = [2.0f32, 1.0, -1.0];
    let mut s = Sampler::for_prompt(&p, &[0, 0, 1]);
    let mut logits = row;
    s.sample(&mut logits);
    assert_eq!(logits, row);
    s.accept(0);
    s.sample(&mut logits);
    assert_eq!(logits, [1.25, 1.0, -1.0]);

    // With all three, the repetition penalty first; the prompt's tokens get only that one.
    let mut s = Sampler::for_prompt(
        &SamplingParams {
            repetition_penalty: 2.0,
            ..p
        },
        &[0, 2],
    );
    s.accept(0);
    let mut logits = row;
    s.sample(&mut logits);
    assert_eq!(logits, [0.25, 1.0, -2.0]);
}

#[test]
fn a_repetition_penalty_of_one_builds_and_changes_nothing() {
    let mut s = Sampler::for_prompt(&params(0.0), &[0, 1, 2, 3]);
    s.accept(1);
    assert_eq!(s.seen.capacity(), 0);
    assert!(s.is_greedy());
    let row = [-0.0f32, f32::MIN_POSITIVE / 2.0, f32::NEG_INFINITY, -3.7];
    let mut logits = row;
    s.sample(&mut logits);
    assert_eq!(logits.map(f32::to_bits), row.map(f32::to_bits));
}

#[test]
fn distinct_ids_are_sorted_and_unique() {
    let mut rng = Rng::new(5);
    for n in [0usize, 1, 100, 20_000] {
        let tokens: Vec<u32> = (0..n).map(|_| (rng.next_u64() % 5000) as u32).collect();
        let mut want = tokens.clone();
        want.sort_unstable();
        want.dedup();
        assert_eq!(distinct(&tokens), want);
    }
    assert_eq!(distinct(&[64, 0, 63, 127, 64]), [0, 63, 64, 127]);
}

#[test]
fn dist_is_what_sample_draws_from() {
    let logits = [1.0f32, 4.0, 3.0, 2.0, 0.0];
    let s = Sampler::new(&SamplingParams {
        top_k: 3,
        ..params(2.0)
    });
    let Some(Dist::Probs(p)) = s.dist(&mut logits.to_vec()) else {
        panic!("not a distribution");
    };
    assert_eq!(p.iter().map(|c| c.0).collect::<Vec<_>>(), vec![1, 2, 3]);
    assert!((p.iter().map(|c| c.1).sum::<f64>() - 1.0).abs() < 1e-12);
    // softmax([4, 3, 2] / 2)
    let z = 1.0 + (-0.5f64).exp() + (-1.0f64).exp();
    assert!((p[0].1 - 1.0 / z).abs() < 1e-9);
    let h = histogram(
        &SamplingParams {
            top_k: 3,
            ..params(2.0)
        },
        &logits,
        20_000,
    );
    assert!((h[1] as f64 / 20_000.0 - p[0].1).abs() < 0.02);
    assert_eq!(Dist::Probs(p.clone()).prob(4), 0.0);

    // Temperature 0 with a penalty: the argmax after the penalty.
    let mut s = Sampler::new(&SamplingParams {
        presence_penalty: 2.0,
        ..params(0.0)
    });
    s.accept(1);
    assert_eq!(s.dist(&mut logits.to_vec()), Some(Dist::Greedy(2)));
    assert_eq!(Dist::Greedy(2).prob(2), 1.0);
}

#[test]
fn logprobs_are_normalized() {
    let logits = [1.0f32, 2.0, 3.0];
    let (lp, top) = logprobs(&logits, 1, 2);
    let lse = (1f64.exp() + 2f64.exp() + 3f64.exp()).ln();
    assert!((lp as f64 - (2.0 - lse)).abs() < 1e-6);
    assert_eq!(top.len(), 2);
    assert_eq!(top[0].0, 2);
    assert_eq!(top[1].0, 1);
    assert!(logprobs(&logits, 0, 0).1.is_empty());
}

/// The one-pass top-k path picks the same candidates, in the same order of probability, as
/// the general path (top-k 0 = off, then the k best kept by hand), with min-p and top-p.
#[test]
fn small_top_k_matches_the_general_path() {
    let mut rng = Rng::new(3);
    let logits: Vec<f32> = (0..5000)
        .map(|_| (rng.next_f64() * 20.0 - 10.0) as f32)
        .collect();
    for (k, min_p, top_p) in [
        (20, 0.0, 1.0),
        (20, 0.0, 0.95),
        (64, 0.05, 0.8),
        (1, 0.0, 1.0),
    ] {
        let fast = Sampler::new(&SamplingParams {
            top_k: k,
            min_p,
            top_p,
            ..params(1.0)
        });
        let got = fast.candidates(&logits).unwrap();
        // The general path over the k best only.
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        let mut masked = vec![f32::NEG_INFINITY; logits.len()];
        for &i in &order[..k as usize] {
            masked[i] = logits[i];
        }
        let slow = Sampler::new(&SamplingParams {
            top_k: 0,
            min_p,
            top_p,
            ..params(1.0)
        });
        let want: Vec<(u32, f64)> = slow
            .candidates(&masked)
            .unwrap()
            .into_iter()
            .filter(|&(_, p)| p > 0.0)
            .collect();
        assert_eq!(got.len(), want.len(), "k {k} min_p {min_p} top_p {top_p}");
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(g.0, w.0);
            assert!((g.1 - w.1).abs() < 1e-12);
        }
    }
}

/// The chunked scan of the small top-k path keeps the tokens the plain one-by-one scan keeps,
/// in the same order with the same probabilities: ties, zeros of both signs, -inf, rows that are
/// not whole chunks, and k past most of a row.
#[test]
fn chunked_top_k_scan_matches_the_plain_scan() {
    let plain = |logits: &[f32], k: usize| -> Vec<(f32, u32)> {
        let mut best: Vec<(f32, u32)> = Vec::new();
        for (id, &l) in logits.iter().enumerate() {
            if best.len() == k && l.total_cmp(&best[k - 1].0).is_le() {
                continue;
            }
            let at = best.partition_point(|&(b, _)| b.total_cmp(&l).is_ge());
            best.insert(at, (l, id as u32));
            best.truncate(k);
        }
        best
    };
    let mut rng = Rng::new(11);
    for (n, k, coarse) in [
        (262_144, 64, false),
        (5_000, 64, true),
        (1_000, 256, true),
        (130, 100, false),
        (65, 64, true),
        (300, 1, true),
    ] {
        let mut logits: Vec<f32> = (0..n)
            .map(|_| {
                let x = (rng.next_f64() * 30.0 - 15.0) as f32;
                if coarse { x.round() } else { x }
            })
            .collect();
        for (i, v) in [(n / 4, f32::NEG_INFINITY), (n / 5, 0.0), (n / 6, -0.0)] {
            logits[i] = v;
        }
        let s = Sampler::new(&SamplingParams {
            top_k: k as u32,
            ..params(1.0)
        });
        let want = plain(&logits, k);
        let max = want[0].0 as f64;
        let want: Vec<(u32, u64)> = want
            .iter()
            .map(|&(l, id)| (id, (l as f64 - max).exp().to_bits()))
            .collect();
        let got: Vec<(u32, u64)> = s
            .top_k_candidates(&logits, k)
            .unwrap()
            .iter()
            .map(|&(id, p)| (id, p.to_bits()))
            .collect();
        assert_eq!(got, want, "n {n} k {k}");
    }
}

/// [`all_below`] is strict and false for NaNs.
#[test]
fn all_below_is_strict() {
    assert!(all_below(&[1.0, 2.0], 3.0));
    assert!(!all_below(&[1.0, 3.0], 3.0));
    assert!(!all_below(&[1.0, f32::NAN], 3.0));
    assert!(!all_below(&[1.0], f32::NAN));
    assert!(!all_below(&[0.0], -0.0));
    assert!(all_below(&[], 0.0));
}

/// Ties at the top-k boundary keep the lower token ids.
#[test]
fn small_top_k_breaks_ties_by_token_id() {
    let s = Sampler::new(&SamplingParams {
        top_k: 2,
        ..params(1.0)
    });
    let ids: Vec<u32> = s
        .candidates(&[1.0, 3.0, 3.0, 3.0])
        .unwrap()
        .iter()
        .map(|c| c.0)
        .collect();
    assert_eq!(ids, vec![1, 2]);
}

/// The radix sort orders a whole vocabulary as a comparison sort does (largest first, ties by
/// ascending id), including negative, zero, infinite and repeated logits.
#[test]
fn radix_sort_matches_a_comparison_sort() {
    let mut rng = Rng::new(9);
    let mut logits: Vec<f32> = (0..20_000)
        .map(|_| ((rng.next_f64() * 40.0 - 20.0) as f32 * 8.0).round() / 8.0)
        .collect();
    logits[3] = f32::NEG_INFINITY;
    logits[7] = f32::INFINITY;
    logits[11] = 0.0;
    logits[12] = -0.0;
    let mut got: Vec<u32> = (0..logits.len() as u32).collect();
    sort_by_logit(&mut got, &logits);
    let mut want: Vec<u32> = (0..logits.len() as u32).collect();
    want.sort_by(|a, b| logits[*b as usize].total_cmp(&logits[*a as usize]));
    assert_eq!(got, want);
}

/// Sampling a whole vocabulary (the API's defaults): the same token for the same seed through
/// the radix path as through a comparison sort of the candidates.
#[test]
fn full_vocabulary_sampling_is_unchanged() {
    let mut rng = Rng::new(5);
    let logits: Vec<f32> = (0..50_000)
        .map(|_| (rng.next_f64() * 12.0 - 6.0) as f32)
        .collect();
    let p = SamplingParams {
        seed: Some(3),
        ..params(1.0)
    };
    let s = Sampler::new(&p);
    let got = s.candidates(&logits).unwrap();
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut ids: Vec<u32> = (0..logits.len() as u32).collect();
    ids.sort_by(|a, b| logits[*b as usize].total_cmp(&logits[*a as usize]));
    let want: Vec<(u32, f64)> = ids
        .into_iter()
        .map(|id| (id, (logits[id as usize] as f64 - max).exp()))
        .collect();
    assert_eq!(got, want);
}

/// The vectorized `exp` of the top-p fast path stays within the error its slack assumes.
#[test]
fn approx_exp_is_within_3e_13_of_libm() {
    let mut worst = 0.0f64;
    let mut x = -700.0f64;
    while x <= 0.0 {
        let want = x.exp();
        worst = worst.max(((approx_exp(x) - want) / want).abs());
        x += 0.000_937;
    }
    assert!(worst < 3e-13, "{worst:e}");
    assert_eq!(approx_exp(0.0), 1.0);
    assert!(approx_exp(f64::NEG_INFINITY) < 1e-300);
    assert!(approx_exp(f64::NAN).is_nan());
    // The lanes and the tail add up to the libm sum.
    let logits: Vec<f32> = (0..1_000).map(|i| -(i as f32) / 37.0).collect();
    let want: f64 = logits.iter().map(|&l| (l as f64).exp()).sum();
    let got = approx_exp_sum(&logits, 0.0);
    assert!(((got - want) / want).abs() < 1e-12, "{got} {want}");
}

/// A row of `n` logits: a normal bulk of spread `sd`, plus `peaks` tokens near the top.
fn row(rng: &mut Rng, n: usize, sd: f64, peaks: usize) -> Vec<f32> {
    let mut l: Vec<f32> = (0..n)
        .map(|_| {
            let (u, v) = (rng.next_f64().max(1e-300), rng.next_f64());
            ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos() * sd) as f32
        })
        .collect();
    for _ in 0..peaks {
        let at = (rng.next_u64() % n as u64) as usize;
        l[at] = (8.0 * sd + rng.next_f64() * 4.0) as f32;
    }
    l
}

/// Top-p alone takes the fast path, which keeps the general path's tokens and probabilities
/// bit for bit, over peaked and flat rows, small and GLM-sized vocabularies, and the top-p
/// values in use; and it does decide almost every row itself.
#[test]
fn top_p_fast_path_matches_the_general_path() {
    let mut rng = Rng::new(695);
    let (mut rows, mut fast) = (0, 0);
    for n in [40usize, 3_000, 154_880] {
        for (sd, peaks) in [(3.0, 1), (3.0, 4), (1.0, 0), (0.3, 0), (6.0, 2)] {
            let logits = row(&mut rng, n, sd, peaks);
            for top_p in [1e-6f32, 0.1, 0.5, 0.8, 0.9, 0.95, 0.99, 0.999] {
                let s = Sampler::new(&SamplingParams {
                    top_p,
                    ..params(1.0)
                });
                let want = s.general_candidates(&logits).unwrap();
                let got = s.candidates(&logits).unwrap();
                assert_eq!(got.len(), want.len(), "n {n} sd {sd} top_p {top_p}");
                for (g, w) in got.iter().zip(&want) {
                    assert_eq!(g.0, w.0, "n {n} sd {sd} top_p {top_p}");
                    assert_eq!(g.1.to_bits(), w.1.to_bits(), "n {n} sd {sd} top_p {top_p}");
                }
                rows += 1;
                fast += usize::from(top_p_candidates(&logits, top_p as f64).is_some());
            }
        }
    }
    assert!(
        fast * 10 >= rows * 9,
        "{fast} of {rows} rows on the fast path"
    );
}

/// Masked (-inf) tokens, a NaN, or a run of equal logits at the cut: the same candidates.
#[test]
fn top_p_fast_path_edge_rows() {
    let mut rng = Rng::new(17);
    let s = Sampler::new(&SamplingParams {
        top_p: 0.95,
        ..params(1.0)
    });
    let mut masked = row(&mut rng, 20_000, 3.0, 2);
    for t in [0, 5, 19_999] {
        masked[t] = f32::NEG_INFINITY;
    }
    assert!(top_p_candidates(&masked, 0.95).is_some());
    assert_eq!(s.candidates(&masked), s.general_candidates(&masked));
    let mut nan = masked.clone();
    nan[7] = f32::NAN;
    assert!(top_p_candidates(&nan, 0.95).is_none());
    // Flat: the cut lands exactly on the target, which the general path decides.
    let flat = vec![0.0f32; 5_000];
    let s = Sampler::new(&SamplingParams {
        top_p: 0.5,
        ..params(1.0)
    });
    assert!(top_p_candidates(&flat, 0.5).is_none());
    assert_eq!(s.candidates(&flat).unwrap().len(), 2_500);
    let all_masked = vec![f32::NEG_INFINITY; 100];
    assert!(top_p_candidates(&all_masked, 0.5).is_none());
}

/// Uniform draws to check a row at: random ones plus the ends of `[0, 1)`.
fn draws(rng: &mut Rng, n: usize) -> Vec<f64> {
    let mut u: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
    u.extend([0.0, 1e-300, 0.5, 1.0 - f64::EPSILON / 2.0]);
    u
}

/// The whole-vocabulary draw picks the general path's token for every `u` it decides, over
/// peaked and flat rows, tempered as `sample` tempers them, and decides almost every draw.
#[test]
fn whole_vocab_draw_matches_the_general_path() {
    let mut rng = Rng::new(1214);
    let s = Sampler::new(&params(1.0));
    let (mut n_draws, mut fast) = (0, 0);
    for n in [1usize, 2, 40, 3_000, 30_000] {
        for (sd, peaks) in [(3.0, 1), (3.0, 4), (2.5, 30), (1.0, 0), (0.3, 0), (6.0, 2)] {
            let base = row(&mut rng, n, sd, peaks);
            for temperature in [0.6f32, 1.0, 1.7] {
                let inv = 1.0 / temperature;
                let logits: Vec<f32> = base.iter().map(|&l| l * inv).collect();
                let candidates = s.general_candidates(&logits).unwrap();
                for u in draws(&mut rng, 40) {
                    let want = draw(&candidates, u).unwrap();
                    if let Some(got) = draw_whole_vocab(&logits, u) {
                        assert_eq!(got, want, "n {n} sd {sd} T {temperature} u {u}");
                        fast += 1;
                    }
                    n_draws += 1;
                }
            }
        }
    }
    // The last draw of each row (just below 1) may run past the last band.
    assert!(
        fast * 100 >= n_draws * 95,
        "{fast} of {n_draws} draws on the fast path"
    );
}

/// `sample` with the API's defaults (and a top-k of the whole vocabulary) draws the tokens it
/// drew before the whole-vocabulary path: the general candidates and one draw per token.
#[test]
fn whole_vocab_sampling_keeps_its_tokens() {
    let mut rng = Rng::new(41);
    let base = row(&mut rng, 20_000, 2.5, 3);
    for (seed, temperature, top_k) in [(1, 0.6f32, 0), (2, 1.0, 0), (3, 0.6, 20_000), (4, 1.3, 0)] {
        let p = SamplingParams {
            seed: Some(seed),
            top_k,
            ..params(temperature)
        };
        let mut s = Sampler::new(&p);
        assert!(s.whole_vocab(base.len()));
        let mut old = Rng::new(seed);
        for step in 0..200 {
            // A different row each step: shift some logits.
            let mut logits = base.clone();
            logits[step * 97 % base.len()] += 9.0;
            let mut tempered = logits.clone();
            if temperature != 1.0 {
                let inv = 1.0 / temperature;
                tempered.iter_mut().for_each(|l| *l *= inv);
            }
            let want = draw(&s.general_candidates(&tempered).unwrap(), old.next_f64());
            assert_eq!(s.sample(&mut logits), want, "seed {seed} step {step}");
        }
    }
    // Filters that keep less than the whole vocabulary stay on their own paths.
    for p in [
        SamplingParams {
            top_k: 300,
            ..params(1.0)
        },
        SamplingParams {
            top_p: 0.9,
            ..params(1.0)
        },
        SamplingParams {
            min_p: 0.05,
            ..params(1.0)
        },
    ] {
        assert!(!Sampler::new(&p).whole_vocab(20_000));
    }
}

/// Masked (-inf) tokens, ties at the top, a NaN, an infinite logit and fully masked rows.
#[test]
fn whole_vocab_draw_edge_rows() {
    let mut rng = Rng::new(7);
    let s = Sampler::new(&params(1.0));
    let mut masked = row(&mut rng, 10_000, 3.0, 2);
    for t in [0, 5, 9_999] {
        masked[t] = f32::NEG_INFINITY;
    }
    // Ties: the lower token id first, in every band.
    let mut tied = row(&mut rng, 10_000, 1.0, 0);
    for t in [3, 50, 51, 7_000, 9_998] {
        tied[t] = 6.0;
    }
    for t in [10, 20, 30] {
        tied[t] = -2.5;
    }
    let flat = vec![0.25f32; 5_000];
    for logits in [&masked, &tied, &flat] {
        let candidates = s.general_candidates(logits).unwrap();
        let mut decided = 0;
        for u in draws(&mut rng, 200) {
            if let Some(got) = draw_whole_vocab(logits, u) {
                assert_eq!(Some(got), draw(&candidates, u), "u {u}");
                decided += 1;
            }
        }
        assert!(decided >= 190, "{decided}");
    }
    let mut nan = masked.clone();
    nan[7] = f32::NAN;
    assert_eq!(draw_whole_vocab(&nan, 0.5), None);
    let mut inf = masked.clone();
    inf[7] = f32::INFINITY;
    assert_eq!(draw_whole_vocab(&inf, 0.5), None);
    assert_eq!(draw_whole_vocab(&[f32::NEG_INFINITY; 100], 0.5), None);
    // One finite logit among masked ones: always it.
    let mut one = vec![f32::NEG_INFINITY; 100];
    one[42] = -3.0;
    assert_eq!(draw_whole_vocab(&one, 0.99), Some(42));
}

/// A device argmax that is no token (-1 for an all-NaN row, a split head's `u32::MAX`, anything
/// past the vocabulary) is none, never token 0 (#1496); tokens stay.
#[test]
fn device_argmax_that_is_no_token_is_none() {
    for t in [-1i32 as u32, 1000, 1001] {
        assert_eq!(device_token(t, 1000), NO_TOKEN);
    }
    for t in [0, 1, 517, 999] {
        assert_eq!(device_token(t, 1000), t);
    }
}

/// No token comes from a poisoned row (#1496), whatever the sampling: all NaNs, one NaN anywhere
/// (under a larger value, in the last partial chunk), nothing above -inf. The same row without the
/// NaN gives one.
#[test]
fn a_poisoned_row_gives_no_token() {
    let p = |f: fn(&mut SamplingParams)| {
        let mut p = params(0.8);
        f(&mut p);
        p
    };
    let paths = [
        ("greedy", params(0.0)),
        ("tiny temperature", params(1e-40)),
        ("whole vocabulary", params(0.8)),
        ("temperature 1", params(1.0)),
        ("top-k", p(|p| p.top_k = 20)),
        ("large top-k", p(|p| p.top_k = 600)),
        ("top-p", p(|p| p.top_p = 0.9)),
        ("min-p", p(|p| p.min_p = 0.05)),
        ("all", p(|p| (p.top_k, p.top_p, p.min_p) = (20, 0.9, 0.05))),
        ("penalties", p(|p| p.repetition_penalty = 1.1)),
        (
            "greedy with penalties",
            p(|p| (p.temperature, p.frequency_penalty) = (0.0, 0.5)),
        ),
    ];
    const N: usize = 3_001;
    let good = row(&mut Rng::new(1496), N, 3.0, 2);
    let mut rows = vec![
        ("all NaN", vec![f32::NAN; N]),
        ("all -NaN", vec![-f32::NAN; N]),
        ("all -inf", vec![f32::NEG_INFINITY; N]),
    ];
    for at in [0, 1, 1_500, N - 1] {
        for nan in [f32::NAN, -f32::NAN] {
            let mut r = good.clone();
            r[at] = nan;
            rows.push(("one NaN", r));
        }
    }
    for (path, p) in paths {
        let mut s = Sampler::new(&p);
        s.accept(3);
        for (what, r) in &rows {
            assert_eq!(s.sample(&mut r.clone()), None, "{path}, {what}");
            assert_eq!(s.dist(&mut r.clone()), None, "{path}, {what}");
        }
        assert!(s.sample(&mut good.clone()).is_some(), "{path}");
        assert!(s.dist(&mut good.clone()).is_some(), "{path}");
        // Masked down to one token: that one.
        let mut one = vec![f32::NEG_INFINITY; N];
        one[42] = -3.0;
        assert_eq!(s.sample(&mut one), Some(42), "{path}");
        // Nothing weighs against an infinite logit, unless it is only about the largest.
        let mut inf = good.clone();
        inf[7] = f32::INFINITY;
        let want = (p.temperature <= MIN_TEMPERATURE).then_some(7);
        assert_eq!(s.sample(&mut inf), want, "{path}");
    }
}

#[test]
fn best_token_is_the_argmax_of_a_healthy_row() {
    let mut rng = Rng::new(2);
    for _ in 0..200 {
        let row: Vec<f32> = (0..64).map(|_| (rng.next_u64() % 6) as f32).collect();
        assert_eq!(best_token(&row), Some(argmax(&row) as u32));
    }
    assert_eq!(best_token(&[f32::NEG_INFINITY, -f32::MAX]), Some(1));
    assert_eq!(best_token(&[]), None);
}

/// min-p as it was before #1537: an `exp` for every token of the row.
fn min_p_by_exp(logits: &[f32], min_p: f32) -> Vec<u32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    (0..logits.len() as u32)
        .filter(|&id| (logits[id as usize] as f64 - max).exp() >= min_p as f64)
        .collect()
}

#[test]
fn the_min_p_cut_loses_no_token() {
    let mut rng = Rng::new(1537);
    for case in 0..60 {
        let n = [1, 15, 64, 65, 1000, 131_072][case % 6];
        let mut logits = row(&mut rng, n, [0.5, 3.0, 12.0][case % 3], 1 + case % 5);
        if case % 4 == 1 {
            logits.iter_mut().for_each(|l| *l = *l * 1e4 - 3e5);
        }
        for min_p in [1e-45f32, 1e-6, 0.005, 0.05, 0.5, 1.0, 2.0] {
            // Tokens right at the threshold and a few steps of f32 on either side.
            let max = row_max(&logits).unwrap();
            if n >= 1000 && min_p < 1.0 {
                let mut l = (max as f64 + (min_p as f64).ln()) as f32;
                (0..4).for_each(|_| l = l.next_down());
                for at in 0..8 {
                    if logits[at * 7] != max {
                        logits[at * 7] = l;
                    }
                    l = l.next_up();
                }
            }
            let max = row_max(&logits).unwrap() as f64;
            let mut got = at_least(&logits, min_p_cut(max, min_p as f64));
            got.retain(|&id| (logits[id as usize] as f64 - max).exp() >= min_p as f64);
            assert_eq!(got, min_p_by_exp(&logits, min_p), "n {n} min_p {min_p}");
        }
    }
}

#[test]
fn min_p_keeps_its_candidates() {
    let mut rng = Rng::new(7351);
    for (top_k, top_p) in [(0, 1.0), (0, 0.9), (300, 1.0), (300, 0.8)] {
        for min_p in [0.005f32, 0.05] {
            let logits = row(&mut rng, 131_072, 2.0, 3);
            let max = row_max(&logits).unwrap() as f64;
            let prob = |id: u32| (logits[id as usize] as f64 - max).exp();
            let mut want = min_p_by_exp(&logits, min_p);
            want.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
            if top_k > 0 {
                want.truncate(top_k);
            }
            let total: f64 = want.iter().map(|&id| prob(id)).sum();
            let mut cum = 0.0;
            let mut keep = want.len();
            for (i, &id) in want.iter().enumerate() {
                cum += prob(id);
                if top_p < 1.0 && cum >= top_p as f64 * total {
                    keep = i + 1;
                    break;
                }
            }
            want.truncate(keep);
            let sampler = Sampler::new(&SamplingParams {
                min_p,
                top_p,
                top_k: top_k as u32,
                ..params(1.0)
            });
            let got = sampler.candidates(&logits).unwrap();
            let probs: Vec<f64> = want.iter().map(|&id| prob(id)).collect();
            assert_eq!(got.iter().map(|c| c.1).collect::<Vec<_>>(), probs);
            assert!(
                got.iter()
                    .all(|&(id, p)| prob(id) == p && want.contains(&id))
            );
        }
    }
}

#[test]
fn row_max_sees_every_value() {
    for n in [1, 15, 16, 17, 50] {
        for at in 0..n {
            let mut logits = vec![-5.0f32; n];
            logits[at] = -1.0;
            assert_eq!(row_max(&logits), Some(-1.0));
            logits[at] = f32::NAN;
            assert_eq!(row_max(&logits), None);
            logits[at] = f32::INFINITY;
            assert_eq!(row_max(&logits), None);
        }
        assert_eq!(row_max(&vec![f32::NEG_INFINITY; n]), None);
    }
}

/// What the GPU sends of a row gives the whole row's candidates, probabilities and draws, bit
/// for bit (#1537): peaked and flat rows, big and negative logits, tokens a few steps of F32
/// around min-p's threshold, ties; and the whole row is asked for when it has to be.
#[test]
fn kept_rows_give_the_whole_rows_candidates() {
    use crate::model::core::kept_rows::{CAP, keep_on_cpu};
    let mut rng = Rng::new(15370);
    let (mut kept_rows, mut whole_rows) = (0, 0);
    for case in 0..240 {
        let n = [15, 1000, 131_072, 151_937][case % 4];
        let mut logits = row(&mut rng, n, [0.5, 2.0, 5.0][case % 3], 1 + case % 40);
        match case % 5 {
            1 => logits.iter_mut().for_each(|l| *l = *l * 1e3 - 3e4),
            2 => logits.iter_mut().for_each(|l| *l -= 40.0),
            // As a BF16 or F16 head gives them: many equal logits.
            3 => logits
                .iter_mut()
                .for_each(|l| *l = (*l * 8.0).round() / 8.0),
            // Flat: more tokens in reach than come back.
            4 => logits.iter_mut().for_each(|l| *l *= 0.05),
            _ => {}
        }
        for (t, min_p, top_p) in [
            (1.0, 0.005, 1.0),
            (1.0, 0.05, 0.9),
            (0.2, 0.005, 1.0),
            (0.7, 0.02, 0.95),
            (1.5, 0.1, 1.0),
            (0.7, 1.0, 1.0),
            (1.5, 0.3, 0.5),
        ] {
            let p = SamplingParams {
                min_p,
                top_p,
                ..params(t)
            };
            let mut logits = logits.clone();
            let max = row_max(&logits).unwrap();
            if n >= 1000 && min_p < 1.0 {
                let mut l = (max as f64 + t as f64 * (min_p as f64).ln()) as f32;
                (0..6).for_each(|_| l = l.next_down());
                for at in 0..12 {
                    if logits[at * 71] != max {
                        logits[at * 71] = l;
                    }
                    l = l.next_up();
                }
            }
            let (mut whole, mut part) = (Sampler::new(&p), Sampler::new(&p));
            let Some((ids, kept)) = keep_on_cpu(&logits, part.keep().unwrap(), false, &[]) else {
                let above = max as f64 + t as f64 * (min_p as f64).ln();
                let n = logits.iter().filter(|&&l| l as f64 >= above - 0.2).count();
                assert!(n > CAP, "{n}");
                whole_rows += 1;
                continue;
            };
            kept_rows += 1;
            assert!(ids.len() <= CAP && ids.is_sorted());
            let bits = |d: Option<Dist>| match d.unwrap() {
                Dist::Probs(p) => p.iter().map(|c| (c.0, c.1.to_bits())).collect::<Vec<_>>(),
                Dist::Greedy(_) => unreachable!(),
            };
            assert_eq!(
                bits(part.dist_kept(&ids, &mut kept.clone())),
                bits(whole.dist(&mut logits.clone())),
                "case {case} t {t} min_p {min_p} top_p {top_p}"
            );
            for _ in 0..8 {
                assert_eq!(
                    part.sample_kept(&ids, &mut kept.clone()),
                    whole.sample(&mut logits.clone())
                );
            }
        }
    }
    assert!(
        kept_rows > 500 && whole_rows > 100,
        "{kept_rows} {whole_rows}"
    );
    // Poisoned rows are never kept, so the host sees them whole.
    let keep = Sampler::new(&SamplingParams {
        min_p: 0.005,
        ..params(1.0)
    });
    let keep = keep.keep().unwrap();
    for bad in [f32::NAN, f32::INFINITY] {
        let mut logits = row(&mut rng, 5000, 2.0, 1);
        logits[4321] = bad;
        assert_eq!(keep_on_cpu(&logits, keep, false, &[]), None);
    }
    for all in [f32::NAN, f32::NEG_INFINITY] {
        assert_eq!(keep_on_cpu(&[all; 5000], keep, false, &[]), None);
    }
}

#[test]
fn only_a_min_p_alone_keeps_rows_on_one_gpu() {
    let p = SamplingParams {
        min_p: 0.005,
        ..params(1.0)
    };
    let keep = |p: SamplingParams| Sampler::new(&p).keep().is_some_and(Keep::by_min_p);
    assert!(keep(p.clone()));
    assert!(keep(SamplingParams {
        top_p: 0.9,
        ..p.clone()
    }));
    for p in [
        SamplingParams {
            min_p: 0.0,
            ..p.clone()
        },
        SamplingParams {
            temperature: 0.0,
            ..p.clone()
        },
        SamplingParams {
            temperature: 1e-31,
            ..p.clone()
        },
        SamplingParams {
            top_k: 20,
            ..p.clone()
        },
        SamplingParams {
            presence_penalty: 0.1,
            ..p.clone()
        },
        SamplingParams {
            frequency_penalty: 0.1,
            ..p.clone()
        },
        SamplingParams {
            repetition_penalty: 1.1,
            ..p.clone()
        },
    ] {
        assert!(!keep(p.clone()), "{p:?}");
    }
}
