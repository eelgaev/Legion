use super::*;

#[test]
fn the_kernel_is_declared() {
    let m = crate::ptx::Module::new(
        "min_p_rows",
        include_str!("../../../cuda/ptx/min_p_rows.ptx"),
    );
    assert_eq!(m.entries(), vec!["legion_min_p_rows"]);
    assert_eq!(m.target(), Some(70));
}

#[test]
fn a_read_row_is_sorted_and_without_masked_tokens() {
    let pairs = [
        [7, 1f32.to_bits()],
        [3, 2f32.to_bits()],
        [5, 3f32.to_bits()],
    ];
    let stop = [5];
    assert_eq!(
        read([3, 0], &pairs, false, &stop),
        Some((vec![3, 5, 7], vec![2.0, 3.0, 1.0]))
    );
    assert_eq!(
        read([3, 0], &pairs, true, &stop),
        Some((vec![3, 7], vec![2.0, 1.0]))
    );
    assert_eq!(read([4, 0], &pairs, false, &stop), None, "too many");
    assert_eq!(read([3, 1], &pairs, false, &stop), None, "a NaN");
    assert_eq!(read([0, 0], &pairs, false, &stop), None, "an infinite one");
}

/// The kernel keeps what the host's scan does, over rows of several sequences in one step, each
/// with its own cut, greedy and whole rows between them: rows with ties, more than [`CAP`]
/// tokens, a NaN, nothing finite, an argmax that is a masked stop token.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_keeps_what_the_host_does() {
    use crate::engine::sampling::Rng;
    use crate::ggml::{Context, DeviceKind, device_by_kind, types};
    let gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    let mut rng = Rng::new(1537);
    let mut gauss = |sd: f64| {
        let (u, v) = (rng.next_f64().max(1e-300), rng.next_f64());
        ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos() * sd) as f32
    };
    let keep = |t, p| Keep::new(t, p).unwrap();
    let (mut kept, mut whole) = (0, 0);
    // The last one: more rows than a launch takes.
    for (width, seqs) in [
        (151_936, 5),
        (248_320, 3),
        (4097, 7),
        (131_071, 1),
        (5000, 70),
    ] {
        // Verify rows of three tokens, then single rows.
        let mut kinds = Vec::new();
        for s in 0..seqs {
            let k = keep([1.0, 0.7, 1.5, 0.2][s % 4], [0.005, 0.05, 0.5][s % 3]);
            let kind = match s % 5 {
                3 => Logits::FirstGreedy(3),
                4 => Logits::First(3),
                _ => Logits::FirstKept(3, s % 3, k),
            };
            kinds.extend((0..3).map(|i| (kind, i)));
            kinds.push((Logits::Kept(k, s % 2 == 0), 0));
        }
        let rows: Vec<Vec<f32>> = (0..kinds.len())
            .map(|r| {
                let sd = [2.0, 2.0, 0.3, 2.0, 5.0][r % 5];
                let mut row: Vec<f32> = (0..width).map(|_| gauss(sd)).collect();
                let peak = (r * 977) % width;
                row[peak] = 9.0 * sd as f32;
                match r % 11 {
                    1 => row[width - 1] = row[peak],
                    2 => row.iter_mut().for_each(|l| *l = (*l * 4.0).round() / 4.0),
                    3 => row[width / 2] = f32::NAN,
                    4 => row.fill(f32::NEG_INFINITY),
                    5 => row.iter_mut().for_each(|l| *l = *l * 100.0 - 3e4),
                    6 => row[0] = f32::INFINITY,
                    _ => {}
                }
                row
            })
            .collect();
        let argmax: Vec<u32> = (rows.iter())
            .map(|r| crate::model::cluster_select::argmax_row(r) as u32)
            .collect();
        // A stop token that is a row's largest, and one that is among another's kept ones.
        let stop = [argmax[0], argmax[9 % argmax.len()], (width - 1) as u32];
        let ctx = Context::new(1, 0);
        let t = ctx.new_tensor(types::F32, &[width as i64, rows.len() as i64]);
        ctx.alloc_tensors(gpu.device().buffer_type()).unwrap();
        t.set_f32(&rows.concat());
        let host = Context::new(1, 0);
        let via = host.new_tensor(types::F32, &[300_000]);
        host.alloc_tensors(gpu.device().host_buffer_type().unwrap())
            .unwrap();
        // Twice: the buffer is used again.
        for _ in 0..2 {
            let asked = (kinds.iter().zip(&argmax)).map(|(&(l, i), &t)| (l, i, t));
            let mut got = take(&gpu, t, Some(via), asked, &stop)
                .into_iter()
                .peekable();
            for (r, row) in rows.iter().enumerate() {
                let mine = got.next_if(|g| g.0 == r).map(|g| g.1);
                let want = asked_on_cpu(kinds[r], row, &stop);
                assert_eq!(mine, want, "width {width} row {r}");
                kept += usize::from(want.is_some());
                whole += usize::from(want.is_none() && asked_at(kinds[r]));
            }
            assert!(got.next().is_none());
        }
    }
    assert!(kept > 100 && whole > 50, "{kept} {whole}");
}

#[cfg(feature = "cuda")]
fn asked_at((l, i): (Logits, usize)) -> bool {
    asked(l, i).is_some()
}

#[cfg(feature = "cuda")]
fn asked_on_cpu((l, i): (Logits, usize), row: &[f32], stop: &[u32]) -> Option<Kept> {
    let (keep, masked) = asked(l, i)?;
    keep_on_cpu(row, keep, masked, stop)
}
