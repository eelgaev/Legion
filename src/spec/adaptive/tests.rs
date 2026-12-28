use super::*;

#[test]
fn depths() {
    let cfg = SpecConfig::default();
    assert_eq!(adaptive_k(1.0, 10, 8, &cfg), 0);
    assert_eq!(adaptive_k(0.7, 10, 128, &cfg), 0);
    assert_eq!(adaptive_k(1.0, 10, 1, &cfg), 10);
    assert_eq!(adaptive_k(0.999, 10, 1, &cfg), 10);
    assert_eq!(adaptive_k(0.5, 10, 1, &cfg), 1);
    assert_eq!(adaptive_k(0.9, 10, 1, &cfg), 6);
    assert_eq!(adaptive_k(0.9, 4, 1, &cfg), 4);
    assert_eq!(adaptive_k(0.1, 10, 1, &cfg), 0);
    assert_eq!(adaptive_k(0.0, 10, 1, &cfg), 0);
    assert_eq!(adaptive_k(1.0, 0, 1, &cfg), 0);
}

#[test]
fn estimate_and_probe_cadence() {
    let cfg = SpecConfig::default();
    let mut s = AdaptiveState::default();
    s.record(0, 0);
    assert_eq!(s.alpha, 0.7);
    s.record(4, 2);
    assert!((s.alpha - 0.66).abs() < 1e-6);
    s.record(4, 0);
    s.record(4, 0);
    for step in 1..=48 {
        assert_eq!(s.select(4, 1, &cfg), usize::from(step % 16 == 0));
        s.record(0, 0);
    }
    // A batch-gated step breaks the consecutive low-alpha streak, and never probes.
    for _ in 0..15 {
        assert_eq!(s.select(4, 1, &cfg), 0);
    }
    for _ in 0..32 {
        assert_eq!(s.select(4, 8, &cfg), 0);
    }
    for _ in 0..15 {
        assert_eq!(s.select(4, 1, &cfg), 0);
    }
    assert_eq!(s.select(4, 1, &cfg), 1);
    s.record(1, 1);
    assert!(s.select(4, 1, &cfg) > 0, "successful probes recover");
}

/// #1408: a fixed depth below the gate drafts `k_max` whatever the acceptance, and from
/// `--spec-max-batch` sequences on what acceptance gives up to the gated depth, as without it.
#[test]
fn fixed_below_gate_keeps_the_gate() {
    let cfg = SpecConfig {
        fixed_below_gate: true,
        max_batch: 2,
        ..Default::default()
    };
    let mut s = AdaptiveState::default();
    for _ in 0..8 {
        s.record(3, 0);
    }
    assert_eq!(s.select(3, 1, &cfg), 3);
    assert_eq!(s.select(3, 2, &cfg), 0);
    assert_eq!(s.select(3, 4, &cfg), 0);
    let deep = SpecConfig {
        gated_depth: Some(1),
        ..cfg.clone()
    };
    // The gated depth is a cap, not a fixed depth: these drafts all failed, so none.
    assert_eq!(s.select(3, 4, &deep), 0);
    let mut good = AdaptiveState::default();
    for _ in 0..8 {
        good.record(3, 3);
    }
    assert_eq!(good.select(3, 1, &deep), 3);
    assert_eq!(good.select(3, 4, &deep), 1);
    // Without it, the same acceptance drafts nothing at one sequence.
    let plain = SpecConfig {
        fixed_below_gate: false,
        ..cfg
    };
    assert_eq!(s.select(3, 1, &plain), 0);
}

#[test]
fn fixed_from_starts_at_its_sequences() {
    let mut cfg = SpecConfig {
        fixed_from: 8,
        ..Default::default()
    };
    assert!(!fixed_at(7, &cfg) && fixed_at(8, &cfg) && fixed_at(16, &cfg));
    cfg.fixed_from = 0;
    assert!(!fixed_at(1, &cfg) && !fixed_at(64, &cfg));
    cfg.fixed_below_gate = true;
    cfg.max_batch = 2;
    assert!(fixed_at(1, &cfg) && !fixed_at(2, &cfg));
    // Only the flag's choice holds whatever drafting costs.
    assert!(!whole_at(1, &cfg));
    cfg.fixed_from = 1;
    assert!(whole_at(1, &cfg) && whole_at(2, &cfg) && fixed_at(2, &cfg));
}

#[test]
fn fixed_bypasses_acceptance_and_load() {
    let cfg = SpecConfig {
        fixed: true,
        ..Default::default()
    };
    let mut s = AdaptiveState::default();
    for _ in 0..32 {
        s.record(4, 0);
        assert_eq!(s.select(4, 128, &cfg), 4);
    }
}

#[test]
fn cost_model_gate_follows_its_switch() {
    let cfg = SpecConfig::default();
    assert!(!cost_model_gated(7, &cfg));
    assert!(cost_model_gated(8, &cfg));
    assert!(cost_model_gated(64, &cfg));
    let off = SpecConfig {
        gate_cost_model: false,
        ..Default::default()
    };
    for batch in [1, 8, 16, 64] {
        assert!(!cost_model_gated(batch, &off), "{batch}");
    }
    // Off keeps the gate for drafters that pick their depth by acceptance alone.
    assert_eq!(adaptive_k(1.0, 4, 8, &off), 0);
    assert_eq!(adaptive_k(1.0, 4, 7, &off), 4);
    assert!(!cost_model_ungated_large(16, &cfg));
    assert!(cost_model_ungated_large(16, &off));
}

/// #814: with `gate_until`, the cost-model drafters stop only from `max_batch` to it and draft
/// again past it (so a full batch's buffers count); others keep the whole gate.
#[test]
fn cost_model_gate_ends_at_gate_until() {
    let band = SpecConfig {
        gate_until: 8,
        ..Default::default()
    };
    assert!(!cost_model_gated(7, &band));
    assert!(cost_model_gated(8, &band));
    for batch in [9, 12, 16, 64] {
        assert!(!cost_model_gated(batch, &band), "{batch}");
    }
    assert!(cost_model_ungated_large(16, &band));
    assert!(!cost_model_ungated_large(8, &band));
    assert_eq!(adaptive_k(1.0, 4, 16, &band), 0);
}

/// `--spec-max-rows 63` (V100s, below ggml's cuBLAS path at 64 rows): 16 sequences draft 2
/// each (48 rows), 8 or 12 keep `--spec-k 3`, 32 and more draft nothing; 0 caps nothing.
#[test]
fn max_rows_lowers_the_depth_of_large_batches() {
    assert_eq!(rows_depth_cap(16, 3, 0), 3);
    assert_eq!(rows_depth_cap(1, 3, 63), 3);
    assert_eq!(rows_depth_cap(8, 3, 63), 3);
    assert_eq!(rows_depth_cap(12, 3, 63), 3);
    assert_eq!(rows_depth_cap(16, 3, 63), 2);
    assert_eq!(rows_depth_cap(21, 3, 63), 2);
    assert_eq!(rows_depth_cap(22, 3, 63), 1);
    assert_eq!(rows_depth_cap(32, 3, 63), 0);
    assert_eq!(rows_depth_cap(64, 3, 63), 0);
    for batch in 1..=64 {
        let d = rows_depth_cap(batch, 3, 63);
        assert!(d == 0 || batch * (1 + d) <= 63, "{batch}");
    }
}

#[test]
fn chain_rates_are_kept_per_position() {
    let mut s = AdaptiveState::default();
    for j in 1..=MAX_GAIN_DEPTH {
        assert!((s.rate_at(j) - 0.7).abs() < 1e-6, "position {j}");
    }
    // No cap: nothing drafted on purpose, no evidence.
    s.record_chain(0, 0, 0);
    assert!((s.rate_at(1) - 0.7).abs() < 1e-6);
    // A chain that reached its cap: positions 1 to 4 accepted, nothing about the fifth, which
    // keeps the fourth's rate. Each prior (2 steps, decayed once) is the position before.
    s.record_chain(4, 4, 4);
    let mut before = 0.7;
    for j in 1..=4 {
        let want = (1.0 + 1.9 * before) / 2.9;
        assert!((s.rate_at(j) - want).abs() < 1e-6, "position {j}");
        before = want;
    }
    assert_eq!(s.rate_at(5), s.rate_at(4));
    assert_eq!(s.rate_at(MAX_GAIN_DEPTH), s.rate_at(4));
    // Two accepted, the third rejected. The head stopping early counts the same.
    for (drafted, accepted) in [(4, 2), (2, 2)] {
        let mut s = AdaptiveState::default();
        s.record_chain(4, drafted, accepted);
        let r1 = (1.0 + 1.9 * 0.7) / 2.9;
        let r2 = (1.0 + 1.9 * r1) / 2.9;
        let r3 = 1.9 * r2 / 2.9;
        for (j, want) in [(1, r1), (2, r2), (3, r3), (4, r3)] {
            assert!(
                (s.rate_at(j) - want).abs() < 1e-6,
                "{drafted} drafted, position {j}"
            );
        }
    }
    // Every first draft rejected for a while: its rate falls towards 0 (and the positions
    // never reached follow it), and recovers.
    let mut s = AdaptiveState::default();
    for _ in 0..100 {
        s.record_chain(3, 3, 0);
    }
    assert!(s.rate_at(1) < 0.01);
    assert!(s.rate_at(2) < 0.01);
    for _ in 0..100 {
        s.record_chain(3, 3, 3);
    }
    for j in 1..=4 {
        assert!(s.rate_at(j) > 0.95, "position {j}");
    }
}

/// Acceptance that falls along the chain: positions 1 to 4 accepted at 0.9, 0.6, 0.3, 0.1
/// (given the ones before), every step at cap `cap`, deterministically (a step accepts
/// position `j` while its index's share stays under the product of the rates).
fn falling_chains(s: &mut AdaptiveState, cap: usize, steps: usize) {
    let rates = [0.9f32, 0.6, 0.3, 0.1];
    for i in 0..steps {
        let u = (i as f32 * 0.618_034).fract();
        let (mut p, mut accepted) = (1.0, 0);
        while accepted < cap && u < p * rates[accepted] {
            p *= rates[accepted];
            accepted += 1;
        }
        s.record_chain(cap, cap, accepted);
    }
}

#[test]
fn deeper_caps_are_priced_at_the_deeper_positions_rates() {
    // A sequence that has drafted at cap 4 learns how acceptance falls; back at cap 1, the
    // caps above it are extrapolated at positions 2 to 4's rates, not at the whole chain's
    // (which the first position dominates).
    let mut s = AdaptiveState::default();
    falling_chains(&mut s, 4, 400);
    falling_chains(&mut s, 1, 400);
    let (r2, r3, r4) = (s.rate_at(2), s.rate_at(3), s.rate_at(4));
    assert!(
        (r2 - 0.6).abs() < 0.15 && (r3 - 0.3).abs() < 0.15,
        "{r2} {r3}"
    );
    assert!(r4 < r3 && r3 < r2, "{r2} {r3} {r4}");
    // 1 + 0.9 (1 + 0.6 + 0.18 + 0.018): the true gain of cap 4.
    let truth = 1.0 + 0.9 * (1.0 + 0.6 + 0.18 + 0.018);
    assert!(
        (s.gain(4) - truth).abs() < 0.25,
        "{} against {truth}",
        s.gain(4)
    );
    // The climb one step up is worth what the second position gives (0.9 x 0.6), not the
    // whole chain's rate (about 0.8 here).
    assert!(s.gain(2) - s.gain(1) < 0.6, "{}", s.gain(2) - s.gain(1));
}

#[test]
fn geometric_gain_is_the_chain_sum() {
    assert_eq!(geometric_gain(0.5, 0), 1.0);
    assert_eq!(geometric_gain(0.5, 3), 1.875);
    assert_eq!(geometric_gain(1.0, 6), 7.0);
    assert_eq!(geometric_gain(0.0, 4), 1.0);
}

#[test]
fn one_step_tells_every_cap_its_gain() {
    // Cap 4, all drafted, 2 accepted: caps 0, 1 and 2 or more would have gained 1, 2 and 3
    // tokens (the chain ended at the third draft under any larger cap).
    let mut s = AdaptiveState::default();
    let before: Vec<f32> = (0..=6).map(|k| s.gain(k)).collect();
    s.record_chain(4, 4, 2);
    for (k, now) in [1.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0].into_iter().enumerate() {
        let want = 0.95 * before[k] + 0.05 * now;
        assert!((s.gain(k) - want).abs() < 1e-6, "cap {k}");
    }
    // The head stopped after 1 draft of 3, accepted: as a rejection of the second.
    let mut s = AdaptiveState::default();
    s.record_chain(3, 1, 1);
    assert!((s.gain(5) - (0.95 * geometric_gain(0.7, 5) + 0.05 * 2.0)).abs() < 1e-6);
    // A chain that reached its cap: caps above it get the cap's tokens plus a tail at the
    // rates of the positions past it (here the second's: no chain reached them yet).
    let mut s = AdaptiveState::default();
    s.record_chain(2, 2, 2);
    let r = s.rate_at(3);
    assert_eq!(r, s.rate_at(2));
    for k in 0..=5 {
        let now = if k <= 2 {
            (k + 1) as f32
        } else {
            2.0 + geometric_gain(r, k - 2)
        };
        let want = 0.95 * geometric_gain(0.7, k) + 0.05 * now;
        assert!((s.gain(k) - want).abs() < 1e-5, "cap {k}");
    }
    // Deeper than estimated: the deepest estimate.
    assert_eq!(s.gain(MAX_GAIN_DEPTH + 3), s.gain(MAX_GAIN_DEPTH));
}

/// #1377: the gate counts prompts still prefilling and requests waiting, unless
/// `--spec-gate-queued off`; a lone user (nothing queued) is unchanged.
#[test]
fn gate_counts_queued_requests() {
    let cfg = SpecConfig {
        max_batch: 11,
        ..Default::default()
    };
    assert_eq!(gate_batch(4, 8, &cfg), 12);
    assert_eq!(adaptive_k(1.0, 4, gate_batch(4, 8, &cfg), &cfg), 0);
    assert_eq!(adaptive_k(1.0, 4, gate_batch(4, 6, &cfg), &cfg), 4);
    assert_eq!(gate_batch(1, 0, &cfg), 1);
    let off = SpecConfig {
        gate_queued: false,
        ..cfg
    };
    assert_eq!(gate_batch(4, 8, &off), 4);
    assert_eq!(adaptive_k(1.0, 4, gate_batch(4, 8, &off), &off), 4);
}

/// #1377: `--spec-gated-depth` keeps that many drafts at most past the gate, still by
/// acceptance; 0 or not set drafts nothing there.
#[test]
fn gated_depth_caps_past_the_gate() {
    let cfg = SpecConfig {
        max_batch: 11,
        gated_depth: Some(1),
        ..Default::default()
    };
    assert_eq!(adaptive_k(1.0, 15, 10, &cfg), 15);
    assert_eq!(adaptive_k(1.0, 15, 11, &cfg), 1);
    assert_eq!(adaptive_k(0.9, 15, 16, &cfg), 1);
    assert_eq!(adaptive_k(0.3, 15, 16, &cfg), 0);
    assert_eq!(adaptive_k(1.0, 0, 16, &cfg), 0);
    let none = SpecConfig {
        gated_depth: None,
        ..cfg.clone()
    };
    assert_eq!(adaptive_k(1.0, 15, 11, &none), 0);
    let zero = SpecConfig {
        gated_depth: Some(0),
        ..cfg
    };
    assert_eq!(adaptive_k(1.0, 15, 11, &zero), 0);
    assert_eq!(gated_depth(&zero), 0);
}

/// A new sequence whose drafts fail: the early gain is down to what the steps gave after a few of
/// them, where the decayed one still counts on the prior; later both agree.
#[test]
fn an_early_gain_leaves_its_prior_after_a_few_steps() {
    let mut s = AdaptiveState::default();
    assert_eq!(s.early_gain(7), s.gain(7));
    for _ in 0..6 {
        s.record_chain(7, 7, 0);
    }
    assert!(s.early_gain(7) < 1.6, "{}", s.early_gain(7));
    assert!(s.gain(7) > 2.3, "{}", s.gain(7));
    assert_eq!(s.early_gain(0), 1.0);
    for _ in 0..200 {
        s.record_chain(7, 7, 3);
    }
    assert!((s.early_gain(7) - 4.0).abs() < 0.01 && (s.gain(7) - 4.0).abs() < 0.01);
    assert!((s.early_gain(2) - 3.0).abs() < 0.01);
}
