use super::*;
use crate::engine::sampling::Rng;
use crate::spec::Draft;

/// The tiny target and drafter in `dir`; a drafter of `slots` sequences on the CPU.
fn tiny(dir: &tempfile::TempDir, slots: usize) -> Ds41Dspark {
    let model = dir.path().join("target.gguf");
    let draft = dir.path().join("dspark.gguf");
    crate::model::deepseek41::tiny::write(&model, 5).unwrap();
    tiny::write(&draft, 7).unwrap();
    let info = TargetInfo {
        n_layer: crate::model::deepseek41::tiny::N_LAYER,
        n_embd: crate::model::deepseek41::tiny::E as usize,
        n_vocab: crate::model::deepseek41::tiny::n_vocab() as usize,
        model,
        draft: Some(draft),
        gpu: false,
        threads: 1,
        ctx_size: 512,
        max_seqs: slots,
        use_ref: false,
        reads: Default::default(),
    };
    assert!(is_ds41(info.draft.as_deref()));
    Ds41Dspark::load(&info, 0.0).unwrap()
}

/// Rows for positions `0..n` of three layers: random, the same for a seed and position.
fn rows(n: usize, seed: u64) -> Vec<Vec<f32>> {
    let e = crate::model::deepseek41::tiny::E as usize;
    (0..3)
        .map(|l| {
            (0..n)
                .flat_map(|p| {
                    let mut rng = Rng::new(seed * 1_000_003 + (p * 3 + l) as u64);
                    (0..e)
                        .map(|_| rng.next_f64() as f32 * 2.0 - 1.0)
                        .collect::<Vec<_>>()
                })
                .collect()
        })
        .collect()
}

/// One call for `seq`: positions `start .. start + ran` of `hidden` (rows of the whole
/// sequence), `tokens` the sequence after the step; returns the drafts.
fn call(
    d: &mut Ds41Dspark,
    seq: SeqId,
    tokens: &[u32],
    start: usize,
    ran: usize,
    hidden: &[Vec<f32>],
    max: usize,
) -> Vec<u32> {
    let e = crate::model::deepseek41::tiny::E as usize;
    let mut out = Draft::default();
    let h: Vec<&[f32]> = hidden
        .iter()
        .map(|l| &l[start * e..(start + ran) * e])
        .collect();
    d.step(&mut [DraftRequest {
        seq,
        tokens,
        start,
        ran,
        hidden: h,
        max,
        out: &mut out,
    }])
    .unwrap();
    out.tokens
}

fn tokens(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| 32 + (i * 7) % 90).collect()
}

#[test]
fn reads_its_config() {
    let dir = tempfile::tempdir().unwrap();
    let d = tiny(&dir, 1);
    let c = d.config();
    assert_eq!(d.hidden_layers(), vec![2, 3, 4]);
    // From the metadata alone too, for the ranks without the drafter (#1541).
    let layers = layers_of(&dir.path().join("dspark.gguf")).unwrap();
    assert_eq!(layers, d.hidden_layers());
    assert_eq!((c.block, c.window, c.n_layer), (4, 8, 2));
    assert_eq!(c.mask_token, tiny::mask_token());
    // The window, a block and the attention's margin: 2 entries of 64 cells, 1 kept.
    assert_eq!((c.entries(), c.keep()), (2, 64));
}

/// A drafter with no output groups is a settings error, not a panic (a division by zero).
#[test]
fn zero_output_groups_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dspark.gguf");
    tiny::write_groups(&path, 7, 0).unwrap();
    let g = GgufFile::open(&path).unwrap();
    let err = Config::from_gguf(&g).unwrap_err();
    assert!(err.contains("inconsistent drafter settings"), "{err}");
}

/// A block's drafts: as many as asked (up to a block), the same for the same history, and
/// none until the window before the last token is there.
#[test]
fn drafts_a_block_from_the_window() {
    let dir = tempfile::tempdir().unwrap();
    let mut d = tiny(&dir, 2);
    let n = 40;
    let toks = tokens(n + 1);
    let h = rows(n, 1);
    let a = call(&mut d, 1, &toks, 0, n, &h, 4);
    assert_eq!(a.len(), 4);
    assert!(
        a.iter()
            .all(|&t| (t as i64) < crate::model::deepseek41::tiny::n_vocab())
    );
    let b = call(&mut d, 2, &toks, 0, n, &h, 4);
    assert_eq!(b, a);
    // Fewer drafts wanted: the same block (the trained length), cut.
    d.release(2);
    assert_eq!(call(&mut d, 2, &toks, 0, n, &h, 3), a[..3]);
    // Another history drafts otherwise (random weights, so some position differs).
    let other = rows(n, 2);
    d.release(1);
    let c = call(&mut d, 3, &toks, 0, n, &other, 4);
    d.release(3);
    let c2 = call(&mut d, 3, &toks, 0, n, &other, 4);
    assert_eq!(c.len(), 4);
    assert_eq!(c, c2);
    assert_ne!(c, a, "drafts independent of the take-in");
    // A sequence resumed past its first positions (no rows for them) waits for its window.
    d.release(2);
    d.release(3);
    let late = call(&mut d, 4, &toks, n - 4, 4, &h, 4);
    assert!(late.is_empty(), "drafts without the window: {late:?}");
}

/// Sequences batched in one call draft what they draft alone.
#[test]
fn batched_sequences_draft_as_alone() {
    let dir = tempfile::tempdir().unwrap();
    let e = crate::model::deepseek41::tiny::E as usize;
    let mut alone = Vec::new();
    let histories: Vec<(usize, Vec<Vec<f32>>)> =
        vec![(30, rows(30, 3)), (45, rows(45, 4)), (12, rows(12, 5))];
    {
        let mut d = tiny(&dir, 1);
        for (s, (n, h)) in histories.iter().enumerate() {
            alone.push(call(&mut d, s as u64, &tokens(n + 1), 0, *n, h, 4));
            d.release(s as u64);
        }
    }
    let mut d = tiny(&dir, 3);
    let toks: Vec<Vec<u32>> = histories.iter().map(|(n, _)| tokens(n + 1)).collect();
    let mut outs = vec![Draft::default(), Draft::default(), Draft::default()];
    let mut reqs: Vec<DraftRequest<'_>> = histories
        .iter()
        .zip(&toks)
        .zip(outs.iter_mut())
        .enumerate()
        .map(|(s, (((n, h), t), out))| DraftRequest {
            seq: s as u64,
            tokens: t,
            start: 0,
            ran: *n,
            hidden: h.iter().map(|l| &l[..n * e]).collect(),
            max: 4,
            out,
        })
        .collect();
    d.step(&mut reqs).unwrap();
    drop(reqs);
    for (s, out) in outs.iter().enumerate() {
        assert_eq!(out.tokens, alone[s], "sequence {s}");
    }
}

/// Rejected positions roll back: after a verify step whose rows past the accepted ones are
/// taken back (a later call starting before them), the drafts are those of a drafter that
/// only ever saw the accepted history.
#[test]
fn rejected_positions_roll_back() {
    let dir = tempfile::tempdir().unwrap();
    let mut d = tiny(&dir, 1);
    let n = 30;
    let real = rows(n + 6, 6);
    let wrong = rows(n + 6, 7);
    let toks = tokens(n + 7);
    // Prompt, then a step of 4 positions (rows of the wrong history), then 3 of them
    // rejected: the next call starts after the first and runs 3 positions again.
    call(&mut d, 9, &toks[..n + 1], 0, n, &real, 4);
    call(&mut d, 9, &toks[..n + 5], n, 4, &wrong, 4);
    let mut mixed = real.clone();
    let e = crate::model::deepseek41::tiny::E as usize;
    for (m, w) in mixed.iter_mut().zip(&wrong) {
        m[n * e..(n + 1) * e].copy_from_slice(&w[n * e..(n + 1) * e]);
    }
    let rolled = call(&mut d, 9, &toks[..n + 5], n + 1, 3, &mixed, 4);

    let mut fresh = tiny(&dir, 1);
    let want = call(&mut fresh, 1, &toks[..n + 5], 0, n + 4, &mixed, 4);
    assert_eq!(rolled.len(), 4);
    assert_eq!(rolled, want);
}

/// A long take-in writes only its last positions (the ring's), and drafts the same as one
/// whose earlier rows were garbage.
#[test]
fn long_take_ins_keep_the_window() {
    let dir = tempfile::tempdir().unwrap();
    let mut d = tiny(&dir, 1);
    let n = 300;
    let toks = tokens(n + 1);
    let h = rows(n, 8);
    assert_eq!(d.rows_read_from(n + 1, 0, n), n - d.config().keep());
    let a = call(&mut d, 1, &toks, 0, n, &h, 4);
    let e = crate::model::deepseek41::tiny::E as usize;
    let mut junk = h.clone();
    let cut = (n - d.config().keep()) * e;
    for l in &mut junk {
        l[..cut].fill(f32::NAN);
    }
    d.release(1);
    let b = call(&mut d, 2, &toks, 0, n, &junk, 4);
    assert_eq!(a, b);
}
