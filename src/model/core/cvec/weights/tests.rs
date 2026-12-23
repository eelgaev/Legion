use super::*;
use crate::ggml::{Backend, types};
use crate::gguf::{GgufWriter, Value};
use crate::model::core::cvec::{ARCH, Options};
use crate::model::core::{Model, TracedTensor};
use crate::model::nemochonk::tiny;

const E: usize = tiny::E as usize;

/// Direction `seed` of width `e` with norm `alpha`.
fn direction(e: usize, seed: usize, alpha: f32) -> Vec<f32> {
    let v: Vec<f32> = (0..e)
        .map(|i| (((i + 1) * (seed * 37 + 11)) % 101) as f32 - 50.0)
        .collect();
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.into_iter().map(|x| x * alpha / n).collect()
}

/// A project file with a direction of its own for every layer but layer 1.
pub(crate) fn vector(dir: &tempfile::TempDir, e: usize, n_layer: usize) -> Options {
    let mut w = GgufWriter::new();
    let s = |s: &str| Value::String(s.into());
    w.set("general.architecture", &s(ARCH)).unwrap();
    w.set("controlvector.mode_hint", &s("project")).unwrap();
    for il in (0..n_layer).filter(|&il| il != 1) {
        let v: Vec<u8> = (direction(e, il, 0.8).iter())
            .flat_map(|x| x.to_le_bytes())
            .collect();
        w.add_tensor(&format!("direction.{il}"), types::F32, &[e as i64], &v)
            .unwrap();
    }
    let path = dir.path().join("v.gguf");
    w.write(&path).unwrap();
    Options {
        path,
        scale: 1.5,
        layers: None,
        mode: None,
        default_on: true,
        override_weights: true,
    }
}

/// The tiny NemoChonk, its matrices that write to the stream as `ty` where their rows are whole
/// blocks of it (the shared expert's are not: F32).
fn model(dir: &tempfile::TempDir, ty: ffi::ggml_type) -> GgufFile {
    let path = dir.path().join("m.gguf");
    tiny::write(&path, 5, 4096).unwrap();
    let mut g = GgufFile::open(&path).unwrap();
    if ty != types::F32 {
        let paths: Vec<_> = g.shard_paths().map(|p| p.to_path_buf()).collect();
        let changed = (g.tensors().into_iter())
            .filter(|t| {
                let k = t.shape[0] as usize;
                k.is_multiple_of(block_size(ty))
                    && [
                        "attn_output",
                        "ffn_down.",
                        "ffn_latent_up",
                        "ffn_down_shexp",
                    ]
                    .iter()
                    .any(|s| t.name.contains(s))
            })
            .map(|t| {
                let k = t.shape[0] as usize;
                let whole = crate::tp_net::shard::whole_bytes(&g, &paths, &t);
                let mut info = t.clone();
                info.ggml_type = ty;
                info.size = (row_size(ty, k) as u64) * t.shape[1];
                let n = t.elements() as usize;
                let make = move || Ok(quantize(ty, &values(types::F32, &whole()?, n), k));
                (info, Recipe::Computed(Arc::new(make)))
            })
            .collect();
        g.replace_tensors(changed).unwrap();
    }
    g
}

/// The logits and every sub-layer's write at each prompt token.
fn run(g: &GgufFile, hook: Option<&ControlVector>) -> (Vec<f32>, Vec<TracedTensor>) {
    let mut b = Backend::cpu().unwrap();
    b.set_threads(2);
    let mut m = Model::load(g, |_| b.buffer_type()).unwrap();
    m.set_control_vector(hook).unwrap();
    let toks: Vec<u32> = (0..20).map(|i| (i * 11 + 5) % 60).collect();
    let mut st = m.new_state(b.buffer_type(), 64).unwrap();
    st.set_steer(hook.map_or(0.0, |v| v.scale));
    let writes = m
        .prompt_writes(&mut b, &mut None, &mut st, &toks, toks.len())
        .unwrap();
    st.reset();
    let logits = m.forward(&mut b, &mut None, &mut st, &toks, true).unwrap();
    (logits, writes)
}

/// The largest difference between two runs, over the largest value of the first.
fn far(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    // f32::max skips a NaN, which would then pass unseen.
    assert!(a.iter().chain(b).all(|x| x.is_finite()), "not finite");
    let top = a.iter().fold(0f32, |m, x| m.max(x.abs()));
    (a.iter().zip(b)).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / top
}

/// Every sub-layer of every layer kind writes what the hook leaves of it, each layer by its own
/// direction; layers without a direction and the files stay. In F32 to float noise, which the
/// F16 KV cache and the norms grow from layer to layer: 1e-5 in the first layer, whose inputs
/// are the same, 1e-3 to the logits. In Q8_0 every stored value is within half a step of the exact one and the
/// first layer, whose inputs are the same, writes the same to that rounding; later layers'
/// inputs differ by it, which can route a token to other experts, so the logits only have to be
/// much nearer to the hook's than the plain model's are.
#[test]
fn changed_weights_do_what_the_hook_does() {
    for ty in [types::F32, types::Q8_0] {
        let exact = ty == types::F32;
        // Of the first layer, and of the others and the logits.
        let (first, later) = if exact {
            (1e-5f32, 1e-3)
        } else {
            (0.05, f32::INFINITY)
        };
        let dir = tempfile::tempdir().unwrap();
        let stock = model(&dir, ty);
        let hp = Hparams::from_gguf(&stock).unwrap();
        let o = vector(&dir, E, hp.n_layer);
        let v = ControlVector::open(&o, &hp, "nemochonk").unwrap();
        let bytes = || ["m.gguf", "v.gguf"].map(|f| std::fs::read(dir.path().join(f)).unwrap());
        let before = bytes();

        let mut changed = model(&dir, ty);
        let done = change_weights(&mut changed, &hp, &v, Fp16Load::default()).unwrap();
        // Five layers' mixers, one dense FFN, two matrices in each of three MoE layers.
        assert_eq!(done.matrices, 5 + 1 + 2 * 3);
        assert_eq!(done.bytes_before, done.bytes_after);
        for (a, b) in stock.tensors().iter().zip(changed.tensors()) {
            assert_eq!(
                (&a.name, a.ggml_type, &a.shape),
                (&b.name, b.ggml_type, &b.shape)
            );
        }

        if !exact {
            stored_within_half_a_step(&stock, &changed, &v);
        }

        let (off, off_writes) = run(&stock, None);
        let (hook, hook_writes) = run(&stock, Some(&v));
        let (fixed, fixed_writes) = run(&changed, None);
        let effect = far(&hook, &off);
        let name = type_name(ty);
        let d = far(&hook, &fixed);
        eprintln!("{name}: logits {d} apart, the vector's effect {effect}");
        let mut moved = 0;
        for ((h, f), o) in hook_writes.iter().zip(&fixed_writes).zip(&off_writes) {
            assert_eq!(h.name, f.name);
            let d = far(&h.data, &f.data);
            eprintln!("{name} {}: {d}", h.name);
            let most = if h.name.ends_with("-0") { first } else { later };
            assert!(d < most, "{name} {}: {d}", h.name);
            moved += usize::from(far(&h.data, &o.data) > 0.1);
        }
        assert!(
            d < later.min(0.5 * effect),
            "{name}: logits {d} of {effect}"
        );
        assert!(moved > 0, "the vector did nothing");
        assert!(bytes() == before, "a file was written");
    }
}

/// Every changed Q8_0 matrix of `changed` is the exact projection of `stock`'s, each block of 32
/// rounded once by its own step (its largest value / 127).
fn stored_within_half_a_step(stock: &GgufFile, changed: &GgufFile, v: &ControlVector) {
    let mut n = 0;
    for t in changed.tensors() {
        let il = (t.name.strip_prefix("blk."))
            .and_then(|r| r.split('.').next())
            .and_then(|s| s.parse::<usize>().ok());
        let dirs = il.and_then(|il| v.layers.get(&il));
        let (true, Some(dirs), Some(_)) =
            (t.ggml_type == types::Q8_0, dirs, changed.recipe(&t.name))
        else {
            continue;
        };
        let k = t.shape[0] as usize;
        let read = |g: &GgufFile| {
            let paths: Vec<_> = g.shard_paths().map(|p| p.to_path_buf()).collect();
            let whole = crate::tp_net::shard::whole_bytes(g, &paths, &t);
            values(t.ggml_type, &whole().unwrap(), t.elements() as usize)
        };
        let mut want = read(stock);
        project(&mut want, k, &dirs.values, v.scale);
        for (w, g) in want.chunks(32).zip(read(changed).chunks(32)) {
            let step = w.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0;
            for (w, g) in w.iter().zip(g) {
                // (The step is stored as F16, a hair off at 127 of them.)
                assert!((w - g).abs() <= 0.6 * step, "{}: {w} as {g}", t.name);
            }
        }
        n += 1;
    }
    assert!(n > 0, "no Q8_0 matrix was changed");
}

/// [`project`] against the definition, with two orthogonal directions.
#[test]
fn projects_every_direction_from_the_whole_matrix() {
    let (rows, n_in, c) = (6usize, 4usize, 0.7f32);
    let w: Vec<f32> = (0..rows * n_in)
        .map(|i| ((i * 7) % 11) as f32 - 5.0)
        .collect();
    let dirs = [
        [1.0f32, 0.0, 2.0, 0.0, 0.0, 0.0],
        [0.0, 0.5, 0.0, 0.0, -1.0, 0.0],
    ]
    .concat();
    let mut got = w.clone();
    project(&mut got, n_in, &dirs, c);
    for i in 0..n_in {
        for j in 0..rows {
            let taken: f32 = (dirs.chunks(rows))
                .map(|v| v[j] * (0..rows).map(|k| v[k] * w[k * n_in + i]).sum::<f32>())
                .sum();
            let want = w[j * n_in + i] - c * taken;
            assert!((got[j * n_in + i] - want).abs() < 1e-5);
        }
    }
}

/// Coarser types are kept as Q8_0; formats whose scales are elsewhere are refused.
#[test]
fn picks_a_type_that_rounds_finely() {
    let dir = tempfile::tempdir().unwrap();
    let t = |ggml_type, k: u64| TensorInfo {
        name: "blk.0.attn_output.weight".into(),
        ggml_type,
        shape: vec![k, 64],
        file_index: 0,
        offset: 0,
        size: 0,
    };
    let as_is = Fp16Load::default();
    for ty in [types::F32, types::F16, types::BF16, types::Q8_0] {
        assert_eq!(target_type(&t(ty, 256), as_is), Some(ty));
    }
    assert_eq!(target_type(&t(types::Q4_0, 256), as_is), Some(types::Q8_0));
    for ty in [types::NVFP4, types::I8] {
        assert_eq!(target_type(&t(ty, 256), as_is), None);
    }
    // `--weights-fp16 load` converts BF16 matrices: the changed ones too.
    let load = Fp16Load {
        mode: crate::weights::WeightsFp16::Load,
        ..as_is
    };
    assert_eq!(target_type(&t(types::BF16, 256), load), Some(types::F16));

    let mut g = model(&dir, types::Q4_0);
    let hp = Hparams::from_gguf(&g).unwrap();
    let v = ControlVector::open(&vector(&dir, E, hp.n_layer), &hp, "nemochonk").unwrap();
    let done = change_weights(&mut g, &hp, &v, as_is).unwrap();
    assert!(done.bytes_after > done.bytes_before);
    let out = g.tensor("blk.0.attn_output.weight").unwrap();
    assert_eq!(out.ggml_type, types::Q8_0);
    run(&g, None);
}

/// What it cannot do exactly it refuses, saying why.
#[test]
fn refuses_what_it_cannot_do() {
    let dir = tempfile::tempdir().unwrap();
    let mut g = model(&dir, types::F32);
    let hp = Hparams::from_gguf(&g).unwrap();
    check_arch(&hp).unwrap();
    let mut o = vector(&dir, E, hp.n_layer);
    o.mode = Some(Mode::Add);
    let v = ControlVector::open(&o, &hp, "nemochonk").unwrap();
    let e = change_weights(&mut g, &hp, &v, Fp16Load::default()).unwrap_err();
    assert!(e.contains("project vector"), "{e}");
    (o.mode, o.scale) = (None, 0.0);
    let v = ControlVector::open(&o, &hp, "nemochonk").unwrap();
    let e = change_weights(&mut g, &hp, &v, Fp16Load::default()).unwrap_err();
    assert!(e.contains("changes nothing"), "{e}");
    assert!(!g.is_synthetic(), "nothing changed on an error");

    let path = dir.path().join("other.gguf");
    let refused = |what: &str| {
        let hp = Hparams::from_gguf(&GgufFile::open(&path).unwrap()).unwrap();
        let e = check_arch(&hp).unwrap_err();
        assert!(e.contains(what), "{e}");
        let runs = hp.arch.control_vectors();
        assert_eq!(e.contains("without the override"), runs, "{e}");
    };
    crate::model::muse::tiny::write(&path, 3).unwrap();
    refused("norms each sub-layer's output");
    crate::model::gemma4::tiny::write(&path, 3).unwrap();
    refused("norms each sub-layer's output");
    crate::model::qwen35::tiny::write(&path, &Default::default()).unwrap();
    refused("not listed yet");
}
