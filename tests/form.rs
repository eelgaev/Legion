//! `--form` ([`legion::hf`], [`legion::model::form`]): the generic architecture on the CPU
//! backend against the original's logits, for the tiny random model the importer exports. The
//! importer's files are never kept here, so the test takes their directory:
//! `python tinyship.py WORK/mini DIR`, then `LEGION_TEST_FORM=DIR/plain`; with `LEGION_TEST_FORM_GPU` on
//! the first GPU instead.

use std::path::PathBuf;

use legion::ggml::{Backend, gpu_device};
use legion::gguf::GgufFile;
use legion::hf::OpenOptions;
use legion::model::core::{Model, Nvfp4Mm, Placement};

/// Several directories, separated by `:`.
fn dirs() -> Vec<PathBuf> {
    let v = std::env::var("LEGION_TEST_FORM").expect("LEGION_TEST_FORM");
    v.split(':').map(PathBuf::from).collect()
}

/// Logits from here on are fixed: those of tokens the model never says. They have to be the same,
/// and are no measure for the others.
const FIXED: f32 = 1e30;

/// From a logit to the original's.
fn distance(got: f32, want: f32) -> f32 {
    let d = (got - want).abs();
    match want.abs() < FIXED {
        true if d.is_nan() => f32::INFINITY,
        true => d,
        false if got == want => 0.0,
        false => f32::INFINITY,
    }
}

#[test]
fn what_is_no_number_is_far() {
    assert_eq!(distance(1.5, 1.0), 0.5);
    assert_eq!(distance(f32::NAN, 1.0), f32::INFINITY);
    assert_eq!(distance(f32::MIN, f32::MIN), 0.0);
    assert_eq!(distance(-1e9, f32::MIN), f32::INFINITY);
    assert_eq!(distance(f32::NAN, f32::MIN), f32::INFINITY);
}

/// Of the largest logit: as far as a position may be from the original's.
const LIMIT: f32 = 2e-3;

/// The prompt in one step, then a token at a time, as the original computed them, the whole text
/// in one step, and in pieces of several lengths: what a model carries from token to token goes
/// wrong at their ends first. The KV cache is F16 here and F32 in the original, which moves these logits
/// (up to 4.4) by 4e-3. `half` is the form's own result with that rounding: most positions are
/// far closer to it, the worst ones not, since a last-bit difference before a rounding is one of
/// 5e-4 after it. It can also turn a router's close choice between two experts, which moves the
/// logits by much: then `half` has made the same turn, so a position is right when it is close to
/// one of the two; how many are only close to `half` is printed. `noise` is how far the logits of
/// `half` move when every part is off in its last bit, which some models make much of: no closer
/// than twice that is asked for.
///
/// With quantized weights `logits` are the original's with exactly the numbers the codes say, and
/// `half` rounds what an NVFP4 matrix reads to 8 bits, as ggml's kernels do. `wide` rounds what
/// every quantized matrix reads to BF16 instead, as Legion's tensor-core kernels do in steps of
/// more than a few tokens: on a GPU a position may be close to that one too. No step rounds just
/// as either does everywhere, and these models turn a rounding into another expert at some
/// position. So where the rounding alone moves the middle position by more than is asked for
/// above, the middle one here has to be within twice of that, and the worst one says nothing.
#[test]
#[ignore = "needs a model (LEGION_TEST_FORM: the importer's tiny version of one)"]
fn form_gives_the_originals_logits() {
    for dir in dirs() {
        let opts = OpenOptions {
            form: Some(dir.clone()),
            ..Default::default()
        };
        let gguf = GgufFile::open_with(&dir, &opts).unwrap();
        let gpu = std::env::var_os("LEGION_TEST_FORM_GPU").is_some();
        let mut backend = match gpu {
            false => Backend::cpu(),
            true => gpu_device().expect("a GPU").init(),
        }
        .unwrap();
        // Plain kernels: every product with F16 rounds its other side the same way.
        backend.set_use_ref(true);
        let host = Backend::cpu().unwrap().buffer_type();
        let mut model = Model::load(&gguf, |t| match Model::placement(&t.name, false) {
            Placement::Device => backend.buffer_type(),
            Placement::Host => host,
        })
        .unwrap();
        // NVFP4 by Legion's kernels in steps of every size: ggml's round what a matrix reads to 8
        // bits, which moves these tiny models' logits by up to all of them.
        model.keep_a8(true);
        model.set_nvfp4_mm(Nvfp4Mm::Legion);
        let v = model.hp.n_vocab as usize;
        let want = std::fs::read_to_string(dir.join("want.json")).unwrap();
        let want: Vec<serde_json::Value> = serde_json::from_str(&want).unwrap();
        let (mut worst, mut halves, mut rows, mut turned) = (0f32, Vec::new(), 0, 0);
        let (mut big, mut noise, mut far) = (0f32, Vec::new(), 0);
        let (mut rounding, mut nearest) = (vec![0f32], Vec::new());
        for w in &want {
            let nums = |k: &str| w[k].as_array().unwrap().iter();
            let ids: Vec<u32> = nums("ids").map(|i| i.as_u64().unwrap() as u32).collect();
            let floats =
                |k: &str| -> Vec<f32> { nums(k).map(|x| x.as_f64().unwrap() as f32).collect() };
            let (logits, half) = (floats("logits"), floats("half"));
            let wide = match w.get("wide") {
                Some(_) if gpu => floats("wide"),
                _ => half.clone(),
            };
            noise.extend(floats("noise"));
            assert_eq!((logits.len(), half.len()), (ids.len() * v, ids.len() * v));
            if w.get("wide").is_some() {
                rounding.extend(logits.chunks(v).zip(wide.chunks(v)).map(|(a, b)| {
                    let off = a.iter().zip(b).filter(|(a, _)| a.abs() < FIXED);
                    off.map(|(a, b)| (a - b).abs()).fold(0f32, f32::max)
                }));
            }
            let free = logits.iter().filter(|x| x.abs() < FIXED);
            big = free.fold(big, |m, x| m.max(x.abs()));
            let prefill = w["prefill"].as_u64().unwrap() as usize;
            let mut check = |got: &[f32], from: usize| {
                for (p, row) in got.chunks(v).enumerate() {
                    let off = |to: &[f32]| {
                        let to = &to[(from + p) * v..];
                        let all = row.iter().zip(to).map(|(&a, &b)| distance(a, b));
                        all.fold(0f32, f32::max)
                    };
                    let (to_original, to_half) = (off(&logits), off(&half).min(off(&wide)));
                    worst = worst.max(to_original.min(to_half));
                    far += usize::from(to_original.min(to_half) > LIMIT * big);
                    turned += usize::from(to_original > LIMIT * big && to_half < to_original);
                    halves.push(to_half);
                    nearest.push(to_original.min(to_half));
                }
                rows += got.len() / v;
            };
            check(&model.prompt_logits_all(&mut backend, &ids).unwrap(), 0);
            let mut state = model.new_state(backend.buffer_type(), 256).unwrap();
            let mut alloc = None;
            // Then the text in pieces of other lengths, in the state the text before left behind.
            for pieces in [&[prefill, 1][..], &[1, 2, 3, 5, 8, 4], &[7, 1, 1, 9]] {
                state.reset();
                let mut at = 0;
                // The last length again until the text ends.
                let more = std::iter::repeat(pieces.last().unwrap());
                for step in pieces.iter().chain(more) {
                    let step = (*step).min(ids.len() - at);
                    if step == 0 {
                        break;
                    }
                    let text = &ids[at..at + step];
                    let got = model
                        .forward(&mut backend, &mut alloc, &mut state, text, true)
                        .unwrap();
                    check(&got, at);
                    at += step;
                }
            }
        }
        halves.sort_by(f32::total_cmp);
        let mid = halves[halves.len() / 2];
        noise.sort_by(f32::total_cmp);
        let (shake, most) = (noise[noise.len() / 2], noise[noise.len() - 1]);
        rounding.sort_by(f32::total_cmp);
        nearest.sort_by(f32::total_cmp);
        let near = nearest[nearest.len() / 2];
        let moved = rounding[rounding.len() / 2];
        println!(
            "{}: {rows} positions, worst {worst:.2e} to the original ({turned} only to the form with \
             F16 keys and values, {far} far from both), middle {mid:.2e} to that form, \
             which the last bit moves by {shake:.2e}, rounding alone {moved:.2e} (middle to the nearest {near:.2e}), largest {big:.2}",
            dir.display()
        );
        // Of the largest logit: 9e-4 and 1.4e-4 for the tiny versions of four models.
        let right = match moved > 4e-4 * big {
            true => near < 2.0 * moved,
            false => worst < (LIMIT * big).max(2.0 * most) && mid < (4e-4 * big).max(2.0 * shake),
        };
        assert!(rows > 0 && right, "{worst:e} {mid:e} of {big}");
    }
}
