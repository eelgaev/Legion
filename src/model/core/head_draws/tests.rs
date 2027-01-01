use super::*;
use crate::engine::SamplingParams;
use crate::engine::sampling::{Dist, Rng, Sampler};
use crate::model::core::SeqInput;
use crate::model::core::head_split::range;

fn gauss(rng: &mut Rng, sd: f64) -> f32 {
    let (u, v) = (rng.next_f64().max(1e-300), rng.next_f64());
    ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos() * sd) as f32
}

/// A row's largest logit as a split head's candidates give it.
fn top(row: &[f32]) -> f32 {
    usize::try_from(crate::model::cluster_select::argmax_row(row)).map_or(-f32::MAX, |c| row[c])
}

/// Both ranks' work on `row`, cut before column `cut`.
fn halves(row: &[f32], cut: usize, ask: Ask, stops: &[u32]) -> [Half; 2] {
    let (a, b) = row.split_at(cut);
    [
        scan(a, 0, top(a), ask, stops),
        scan(b, cut as u32, top(b), ask, stops),
    ]
}

type Bits = Vec<(u32, u64)>;

fn bits(d: Option<Dist>) -> Option<Bits> {
    match d? {
        Dist::Probs(p) => Some(p.iter().map(|c| (c.0, c.1.to_bits())).collect()),
        Dist::Greedy(_) => unreachable!(),
    }
}

/// The distribution of `row` with `p`, whole and from its halves (`None`: the halves do not
/// tell), which must be the same bits, as the tokens drawn.
fn compare(row: &[f32], cut: usize, p: &SamplingParams, stops: Option<&[u32]>) -> Option<Bits> {
    let (mut whole, mut part) = (Sampler::new(p), Sampler::new(p));
    let keep = part.keep().unwrap();
    let ask = Ask::new(keep, stops.is_some());
    let mut masked = row.to_vec();
    for &s in stops.unwrap_or_default() {
        masked[s as usize] = f32::NEG_INFINITY;
    }
    if ask.depth == 0 {
        return None;
    }
    let h = halves(row, cut, ask, stops.unwrap_or_default());
    assert!(h.iter().all(|h| h.ids.len() <= CAP));
    let (ids, kept) = join(keep, [&h[0], &h[1]])?;
    let got = bits(part.dist_kept(&ids, &mut kept.clone()));
    assert!(got.is_some());
    assert_eq!(got, bits(whole.dist(&mut masked.clone())), "{p:?}");
    for _ in 0..4 {
        assert_eq!(
            part.sample_kept(&ids, &mut kept.clone()),
            whole.sample(&mut masked.clone())
        );
    }
    got
}

fn params(temperature: f32, top_p: f32, top_k: u32, min_p: f32) -> SamplingParams {
    SamplingParams {
        temperature,
        top_p,
        top_k,
        min_p,
        seed: Some(1540),
        ..Default::default()
    }
}

/// The filters in use, alone and together.
fn filters() -> Vec<SamplingParams> {
    let mut all = Vec::new();
    for t in [0.2, 0.7, 1.0, 1.5] {
        for top_p in [0.5, 0.95, 1.0] {
            for top_k in [0, 1, 20, 256] {
                for min_p in [0.0, 0.05] {
                    all.push(params(t, top_p, top_k, min_p));
                }
            }
        }
    }
    all
}

/// Two halves give the whole row's tokens, probabilities and draws bit for bit, for every
/// filter: peaked and flat rows, big and negative logits, many ties, the mass in one half, stop
/// tokens left out. Where they do not tell they say so; on plain rows a top-k and a min-p always do.
#[test]
fn halves_give_the_whole_rows_distribution() {
    let mut rng = Rng::new(1540);
    let mut told = 0;
    for case in 0..48 {
        let n = [8192, 151_936, 154_880][case % 3];
        let cut = range(n, 1).1;
        let sd = [2.0, 3.0, 1.0][case / 3 % 3];
        let mut row: Vec<f32> = (0..n).map(|_| gauss(&mut rng, sd)).collect();
        for _ in 0..1 + case % 30 {
            let at = (rng.next_u64() % n as u64) as usize;
            row[at] = (8.0 * sd + rng.next_f64() * 4.0) as f32;
        }
        let plain = ![1, 4, 6].contains(&(case % 8));
        match case % 8 {
            1 => row.iter_mut().for_each(|l| *l = *l * 1e3 - 3e4),
            2 => row.iter_mut().for_each(|l| *l -= 40.0),
            // As a BF16 head gives them: many equal logits.
            3 => row.iter_mut().for_each(|l| *l = (*l * 8.0).round() / 8.0),
            4 => row.iter_mut().for_each(|l| *l *= 0.05),
            5 => row[cut..].iter_mut().for_each(|l| *l -= 60.0),
            6 => row[..cut].fill(f32::NEG_INFINITY),
            _ => {}
        }
        // The most likely token, one of the others, one on each side of the cut.
        let best = crate::engine::sampling::argmax(&row) as u32;
        let stops = [best, 5, cut as u32 - 1, cut as u32];
        for p in filters() {
            let all = p.top_p >= 1.0 && p.top_k == 0 && p.min_p <= 0.0;
            for stops in [None, Some(&stops[..])] {
                let got = compare(&row, cut, &p, stops);
                assert!(!all || got.is_none());
                told += usize::from(got.is_some());
                if plain && stops.is_none() && (p.top_k > 0 || p.min_p > 0.0) {
                    assert!(got.is_some(), "case {case} {p:?}");
                }
            }
        }
    }
    assert!(told > 4000, "{told}");
}

/// Top-p alone on a row whose chances fall with the square of a token's rank, as a model's do
/// roughly: the lists tell.
#[test]
fn top_p_alone_is_told_on_a_row_like_a_models() {
    let n = 154_880;
    let cut = range(n, 1).1;
    // The ranks scattered over the columns (7919 and `n` share no factor).
    let mut row = vec![0.0; n];
    for rank in 0..n {
        row[rank * 7919 % n] = 20.0 - 2.0 * (rank as f32 + 1.0).ln();
    }
    for t in [0.2, 0.7, 1.0] {
        for top_p in [0.1, 0.5, 0.9, 0.95, 0.99] {
            let got = compare(&row, cut, &params(t, top_p, 0, 0.0), None);
            assert!(got.is_some(), "{t} {top_p}");
        }
    }
}

#[test]
fn the_cuts_edges() {
    let n = 8192;
    let cut = range(n, 1).1;
    let mut row = vec![-30.0f32; n];
    // One token has it all.
    row[cut + 9] = 20.0;
    for p in filters() {
        if let Some(d) = compare(&row, cut, &p, None) {
            assert_eq!((d.len(), d[0].0 as usize), (1, cut + 9), "{p:?}");
        }
    }
    // Ties across the halves, at every cut: the lower token first.
    let tied = [3, 700, cut - 1, cut, cut + 1, cut + 9, n - 1];
    tied.iter().for_each(|&t| row[t] = 20.0);
    let first = |p| -> Vec<usize> {
        let d = compare(&row, cut, &p, None).unwrap();
        d.iter().map(|c| c.0 as usize).collect()
    };
    assert_eq!(first(params(1.0, 1.0, 4, 0.0)), tied[..4]);
    assert_eq!(first(params(1.0, 0.45, 0, 0.0)), tied[..4]);
    assert_eq!(first(params(1.0, 1.0, 0, 0.9)), tied);
    // More equal tokens than a list takes, and a wider top-k than they have: the whole row.
    let even = vec![1.0f32; n];
    for p in filters() {
        assert_eq!(compare(&even, cut, &p, None), None, "{p:?}");
    }
    assert_eq!(compare(&row, cut, &params(1.0, 1.0, 257, 0.0), None), None);
    // A total that does not say on which side of a token the cut is.
    let mut two = vec![f32::NEG_INFINITY; n];
    (two[1], two[n - 1]) = (1.0, 1.0);
    assert_eq!(compare(&two, cut, &params(1.0, 0.5, 0, 0.0), None), None);
}

/// A NaN or an infinite logit in either half, or nothing finite: the host sees the whole row.
#[test]
fn poisoned_rows_are_read_whole() {
    let n = 8192;
    let cut = range(n, 1).1;
    for at in [0, cut - 1, cut, n - 1] {
        for bad in [f32::NAN, f32::INFINITY] {
            let mut row: Vec<f32> = (0..n).map(|i| (i % 97) as f32 * 0.3).collect();
            row[at] = bad;
            for p in filters() {
                assert_eq!(compare(&row, cut, &p, None), None);
            }
        }
    }
    for all in [f32::NAN, f32::NEG_INFINITY] {
        for p in filters() {
            assert_eq!(compare(&vec![all; n], cut, &p, None), None);
        }
    }
}

/// The sums of two ranks may be off in their last bits: the same cut, or none.
#[test]
fn a_sum_a_little_off_never_moves_the_cut() {
    let mut rng = Rng::new(7);
    let keep = Keep::new(1.0, 0.0, 0, 0.95);
    let ask = Ask::new(keep, false);
    let mut told = 0;
    for _ in 0..300 {
        let row: Vec<f32> = (0..8192).map(|_| gauss(&mut rng, 2.5)).collect();
        let [a, mut b] = halves(&row, 4096, ask, &[]);
        let want = join(keep, [&a, &b]);
        b.sum *= 1.0 + (rng.next_f64() - 0.5) * 1e-9;
        let got = join(keep, [&a, &b]);
        assert!(got.is_none() || want.is_none() || got == want);
        told += usize::from(got.is_some());
    }
    assert!(told > 290, "{told}");
}

fn group(seqs: Vec<(&[u32], Logits)>) -> Group<'_> {
    let seqs = (seqs.into_iter())
        .map(|(tokens, logits)| SeqInput {
            tokens,
            n_past: 0,
            blocks: &[],
            ring: 0,
            logits,
            media: None,
            tree: None,
        })
        .collect();
    Group {
        slot: 0,
        seqs,
        verify: true,
    }
}

/// A step of greedy and sampled rows: rank 1's answer as it is packed, and what rank 0 makes of
/// it; an answer to another step is refused.
#[test]
fn a_mixed_step_joins_from_the_answer() {
    let n = 8192;
    let cut = range(n, 1).1;
    let t = [1u32; 3];
    let keep = Keep::new(1.0, 0.0, 0, 0.9);
    let all = Keep::new(1.0, 0.0, 0, 1.0);
    let groups = [group(vec![
        (&t, Logits::FirstGreedy(3)),
        (&t, Logits::FirstKept(3, 1, keep)),
        (&t, Logits::Kept(all, false)),
    ])];
    let asks = asks(&groups);
    let depths: Vec<u32> = asks.iter().map(|a| a.depth).collect();
    assert_eq!(depths, [0, 0, 0, TOP_P_DEPTH, TOP_P_DEPTH, TOP_P_DEPTH, 0]);
    let masked: Vec<bool> = asks.iter().map(|a| a.masked).collect();
    assert_eq!(masked, [false, false, false, true, false, false, false]);
    assert!(asks[6].sampled() && !asks[0].sampled());
    for &a in &asks {
        assert_eq!(Ask::from_wire(a.wire()), a);
    }
    assert!(super::asks(&[group(vec![(&t, Logits::Greedy)])]).is_empty());

    let mut rng = Rng::new(3);
    let rows: Vec<Vec<f32>> = (0..asks.len())
        .map(|_| (0..n).map(|_| gauss(&mut rng, 4.0)).collect())
        .collect();
    let rank = |half: usize| {
        let mut d = Draws {
            asks: asks.clone(),
            ..Default::default()
        };
        let mut tops = Vec::new();
        for (r, (row, &ask)) in rows.iter().zip(&asks).enumerate() {
            let (row, off) = [(&row[..cut], 0), (&row[cut..], cut as u32)][half];
            tops.push(top(row));
            if ask.depth > 0 {
                d.halves.push((r, scan(row, off, top(row), ask, &[7])));
            }
        }
        (d, tops)
    };
    let (_, tops) = rank(1);
    let (words, lists) = rank(1).0.pack(Vec::new(), tops.clone());
    assert_eq!(lists[0], tops);
    let mut mine = rank(0).0;
    let got = mine.join(&groups, &words, &lists[1..], &tops).unwrap();
    assert_eq!(got.iter().map(|g| g.0).collect::<Vec<_>>(), [3, 4, 5, 6]);
    assert!(got[..3].iter().all(|g| g.1.is_some()) && got[3].1.is_none());
    for (r, kept) in &got[..3] {
        let h = halves(&rows[*r], cut, asks[*r], &[7]);
        assert_eq!(*kept, join(keep, [&h[0], &h[1]]));
    }
    for (w, l) in [
        (&words[..words.len() - 1], &lists[1..]),
        (&words[..], &lists[2..]),
        (&[][..], &[][..]),
    ] {
        assert_eq!(rank(0).0.join(&groups, w, l, &tops), None);
    }
}

#[test]
fn a_list_stops_at_the_wanted_tokens_or_when_full() {
    let mut counts = [0; BINS];
    (counts[0], counts[3], counts[9]) = (1, 20, CAP as u32);
    let ask = |depth, want| Ask {
        depth,
        want,
        ..Default::default()
    };
    assert_eq!(stop_bin(&counts, ask(255, 1)), 1);
    assert_eq!(stop_bin(&counts, ask(255, 21)), 4);
    assert_eq!(stop_bin(&counts, ask(255, 22)), 9);
    assert_eq!(stop_bin(&counts, ask(255, 0)), 9);
    assert_eq!(stop_bin(&counts, ask(8, 0)), 8);
    counts[9] = CAP as u32 - 21;
    assert_eq!(stop_bin(&counts, ask(255, 0)), 255);
}

#[test]
fn the_kernels_are_declared() {
    let m = crate::ptx::Module::new(
        "head_draws",
        include_str!("../../../cuda/ptx/head_draws.ptx"),
    );
    assert_eq!(m.entries(), vec!["legion_head_sums", "legion_head_tops"]);
    assert_eq!(m.target(), Some(70));
}

/// The kernels find what the host's scan does: the same tokens and bin, the sum within rounding.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_halves_are_the_hosts() {
    use crate::ggml::{Context, DeviceKind, device_by_kind, types};
    let gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    let mut rng = Rng::new(15401);
    let filters = filters();
    // The last one: more rows than a launch takes.
    for (width, n) in [(77_440, 24), (77_824, 8), (4097, 40), (5000, 256)] {
        let off = 77_824;
        let asks: Vec<Ask> = (0..n)
            .map(|r| match r % 7 {
                6 => Ask::default(),
                _ => Ask::new(
                    Sampler::new(&filters[r * 13 % filters.len()])
                        .keep()
                        .unwrap(),
                    r % 3 == 0,
                ),
            })
            .collect();
        let rows: Vec<Vec<f32>> = (0..n)
            .map(|r| {
                let sd = [2.0, 3.0, 0.2, 5.0][r % 4];
                let mut row: Vec<f32> = (0..width).map(|_| gauss(&mut rng, sd)).collect();
                match r % 11 {
                    1 => row.iter_mut().for_each(|l| *l = (*l * 4.0).round() / 4.0),
                    2 => row[width / 2] = f32::NAN,
                    3 => row.fill(f32::NEG_INFINITY),
                    4 => row.iter_mut().for_each(|l| *l = *l * 100.0 - 3e4),
                    5 => row[0] = f32::INFINITY,
                    _ => {}
                }
                row
            })
            .collect();
        let tops: Vec<f32> = rows.iter().map(|r| top(r)).collect();
        let best = crate::model::cluster_select::argmax_row(&rows[0]) as u32;
        // Stop tokens of this half and of the other one.
        let stops = [
            off + best,
            3,
            off + width as u32 - 1,
            off,
            off + width as u32,
        ];
        let ctx = Context::new(1, 0);
        let t = ctx.new_tensor(types::F32, &[width as i64, n as i64]);
        ctx.alloc_tensors(gpu.device().buffer_type()).unwrap();
        t.set_f32(&rows.concat());
        let host = Context::new(1, 0);
        let via = host.new_tensor(types::F32, &[(via_bytes(n) / 4).max(width) as i64]);
        host.alloc_tensors(gpu.device().host_buffer_type().unwrap())
            .unwrap();
        let listed: Vec<_> = (0..n)
            .filter(|&r| asks[r].depth > 0)
            .map(|r| (r, asks[r], tops[r]))
            .collect();
        assert!(!listed.is_empty() && (n <= ROWS || listed.len() > ROWS));
        // Twice: the buffer is used again.
        for _ in 0..2 {
            let got = cuda::run(&gpu, t, via, &listed, off, &stops).unwrap();
            for (&(r, ask, top), got) in listed.iter().zip(got.expect("the kernels run")) {
                let want = scan(&rows[r], off, top, ask, &stops);
                assert_eq!(got.bins, want.bins, "width {width} row {r}");
                let sorted = |h: &Half| {
                    let mut v: Vec<(u32, u32)> = (h.ids.iter().copied())
                        .zip(h.logits.iter().map(|l| l.to_bits()))
                        .collect();
                    v.sort_unstable();
                    v
                };
                assert_eq!(sorted(&got), sorted(&want), "width {width} row {r}");
                let near = (got.sum - want.sum).abs() <= want.sum * 1e-11;
                assert!(
                    near || (got.sum.is_nan() && want.sum.is_nan()),
                    "width {width} row {r}: {} {}",
                    got.sum,
                    want.sum
                );
            }
        }
        // The same rows through the executor's way in, and a row read back.
        let mut d = Draws {
            asks: asks.clone(),
            ..Default::default()
        };
        d.take(&gpu, t, Some(via), 0, &tops, off, &stops, true);
        assert_eq!(d.halves.len(), listed.len());
        let read = d.read(&[n - 1, 0], Some(via)).unwrap();
        let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(same(&read[0], &rows[n - 1]) && same(&read[1], &rows[0]));
        assert_eq!(d.read(&[n], Some(via)), None);
    }
}
