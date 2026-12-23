use super::*;
use crate::ggml::Backend;
use crate::gguf::{GgufWriter, Value};
use crate::model::core::{Executor, Group, Logits, SeqInput};
use crate::model::nemochonk::tiny;

const E: usize = tiny::E as usize;
const N_LAYER: usize = tiny::MIXERS.len();

fn unit(seed: usize) -> Vec<f32> {
    let v: Vec<f32> = (0..E)
        .map(|i| (((i + 1) * (seed * 37 + 11)) % 101) as f32 - 50.0)
        .collect();
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.into_iter().map(|x| x / n).collect()
}

/// A file of `dirs` (layer, rank, values) with string metadata `kv`.
fn file(
    dir: &tempfile::TempDir,
    dirs: &[(usize, usize, Vec<f32>)],
    kv: &[(&str, &str)],
) -> std::path::PathBuf {
    let mut w = GgufWriter::new();
    w.set("general.architecture", &Value::String(ARCH.into()))
        .unwrap();
    for (k, v) in kv {
        w.set(k, &Value::String((*v).into())).unwrap();
    }
    for (il, r, v) in dirs {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        let e = (v.len() / r) as i64;
        let shape: &[i64] = if *r == 1 { &[e] } else { &[e, *r as i64] };
        w.add_tensor(&format!("direction.{il}"), types::F32, shape, &bytes)
            .unwrap();
    }
    let path = dir.path().join("v.gguf");
    w.write(&path).unwrap();
    path
}

fn options(path: std::path::PathBuf) -> Options {
    Options {
        path,
        scale: 1.0,
        layers: None,
        mode: None,
        default_on: false,
    }
}

fn tiny_gguf(dir: &tempfile::TempDir) -> GgufFile {
    let path = dir.path().join("m.gguf");
    tiny::write(&path, 5, 4096).unwrap();
    GgufFile::open(&path).unwrap()
}

fn cpu() -> Backend {
    let mut b = Backend::cpu().unwrap();
    b.set_threads(2);
    b
}

#[test]
fn reads_files_and_refuses_what_does_not_fit() {
    let dir = tempfile::tempdir().unwrap();
    let hp = Hparams::from_gguf(&tiny_gguf(&dir)).unwrap();
    let open = |dirs: &[(usize, usize, Vec<f32>)], kv: &[(&str, &str)]| {
        ControlVector::open(&options(file(&dir, dirs, kv)), &hp, "nemochonk")
    };
    // No hint: llama.cpp's meaning.
    let v = open(&[(1, 1, unit(1)), (3, 1, unit(2))], &[]).unwrap();
    assert_eq!((v.mode, v.rank()), (Mode::Add, 1));
    assert_eq!(v.layers().collect::<Vec<_>>(), [1, 3]);
    // The norm is the strength: the op's directions are v / sqrt(|v|).
    let half: Vec<f32> = unit(1).iter().map(|x| x * 0.25).collect();
    let v = open(&[(0, 1, half)], &[("controlvector.mode_hint", "project")]).unwrap();
    assert_eq!(v.mode, Mode::Project);
    let n: f32 = v.layers[&0].values.iter().map(|x| x * x).sum();
    assert!((n - 0.25).abs() < 1e-6, "{n}");

    let err = |r: Result<ControlVector, String>, what: &str| {
        let e = r.unwrap_err();
        assert!(e.contains(what), "{e:?} does not say {what:?}");
    };
    let one = [(1, 1, unit(1))];
    err(
        open(&one, &[("controlvector.model_hint", "llama")]),
        "made for llama",
    );
    err(
        open(&one, &[("controlvector.mode_hint", "rotate")]),
        "rotate",
    );
    err(open(&one, &[("decensor.modes", "a,b")]), "decensor.modes");
    err(open(&[(N_LAYER, 1, unit(1))], &[]), "layers are 0-5");
    err(open(&[(1, 1, vec![1.0; E / 2])], &[]), "shape");
    err(open(&[(1, 1, vec![f32::NAN; E])], &[]), "not finite");
    let two = [unit(1), unit(1)].concat();
    err(open(&[(1, 2, two.clone())], &[]), "rank 2");
    let project = [("controlvector.mode_hint", "project")];
    err(open(&[(1, 2, two)], &project), "not orthogonal");
    err(open(&[(1, 1, vec![0.0; E])], &project), "zero");
    // Layer ranges.
    let path = file(&dir, &[(1, 1, unit(1)), (3, 1, unit(2))], &[]);
    let mut o = options(path);
    o.layers = Some((2, 4));
    let v = ControlVector::open(&o, &hp, "nemochonk").unwrap();
    assert_eq!(v.layers().collect::<Vec<_>>(), [3]);
    o.layers = Some((4, 5));
    err(ControlVector::open(&o, &hp, "nemochonk"), "no direction");
    o.layers = Some((4, 6));
    err(ControlVector::open(&o, &hp, "nemochonk"), "layer range");
}

#[test]
fn refuses_split_files() {
    let dir = tempfile::tempdir().unwrap();
    let hp = Hparams::from_gguf(&tiny_gguf(&dir)).unwrap();
    let path = |no: u16| dir.path().join(format!("v-{:05}-of-00002.gguf", no + 1));
    for no in 0..2u16 {
        let mut w = GgufWriter::new();
        w.set("general.architecture", &Value::String(ARCH.into()))
            .unwrap();
        w.set("split.no", &Value::U16(no)).unwrap();
        w.set("split.count", &Value::U16(2)).unwrap();
        w.set("split.tensors.count", &Value::I32(2)).unwrap();
        let bytes: Vec<u8> = unit(no.into())
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        w.add_tensor(&format!("direction.{no}"), types::F32, &[E as i64], &bytes)
            .unwrap();
        w.write(path(no)).unwrap();
    }
    let e = ControlVector::open(&options(path(0)), &hp, "nemochonk").unwrap_err();
    assert!(e.contains("split over several"), "{e}");
}

#[test]
fn other_architectures_say_so() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("q.gguf");
    crate::model::gemma4::tiny::write(&path, 1).unwrap();
    let hp = Hparams::from_gguf(&GgufFile::open(&path).unwrap()).unwrap();
    let v = file(&dir, &[(0, 1, vec![1.0; hp.n_embd as usize])], &[]);
    let e = ControlVector::open(&options(v), &hp, "gemma4").unwrap_err();
    assert!(e.contains("not supported for gemma4"), "{e}");
}

#[test]
fn identity_covers_mode_layers_and_values() {
    let dir = tempfile::tempdir().unwrap();
    let hp = Hparams::from_gguf(&tiny_gguf(&dir)).unwrap();
    let id = |dirs: &[(usize, usize, Vec<f32>)], mode| {
        let mut o = options(file(&dir, dirs, &[]));
        o.mode = Some(mode);
        let mut out = Vec::new();
        ControlVector::open(&o, &hp, "nemochonk")
            .unwrap()
            .identity(|b| out.extend_from_slice(b));
        out
    };
    let a = id(&[(1, 1, unit(1))], Mode::Add);
    assert_eq!(a, id(&[(1, 1, unit(1))], Mode::Add));
    assert_ne!(a, id(&[(1, 1, unit(1))], Mode::Project));
    assert_ne!(a, id(&[(2, 1, unit(1))], Mode::Add));
    assert_ne!(a, id(&[(1, 1, unit(2))], Mode::Add));
}

#[test]
fn specs() {
    let p = |s: &str| {
        let (p, c) = parse_spec(s);
        (p.to_str().unwrap().to_string(), c)
    };
    assert_eq!(p("a/b.gguf"), ("a/b.gguf".into(), 1.0));
    assert_eq!(p("a/b.gguf:-0.5"), ("a/b.gguf".into(), -0.5));
    assert_eq!(p("a:b.gguf"), ("a:b.gguf".into(), 1.0));
}

/// The op on the CPU: per-column factors, both modes, factor 0 copying bits.
#[test]
fn applies_per_column() {
    let mut b = cpu();
    check_op(&mut b);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn applies_per_column_on_cuda() {
    let mut b = crate::ggml::backend_by_name("CUDA0").unwrap();
    check_op(&mut b);
}

fn check_op(b: &mut Backend) {
    for (e, n, r) in [(64usize, 3usize, 1usize), (3072, 5, 3), (1000, 40, 2)] {
        // Orthogonal directions: disjoint supports.
        let v: Vec<f32> = (0..e * r)
            .map(|i| {
                if (i % e) % r == i / e {
                    ((i % 13) as f32 - 6.0) * 0.1
                } else {
                    0.0
                }
            })
            .collect();
        let x: Vec<f32> = (0..e * n)
            .map(|i| ((i * 7919) % 1009) as f32 / 300.0 - 1.5)
            .collect();
        let coef: Vec<f32> = (0..n).map(|t| [0.0, 1.0, -0.5][t % 3]).collect();
        for mode in [Mode::Add, Mode::Project] {
            if mode == Mode::Add && r > 1 {
                continue;
            }
            let ctx = Context::new(16, 16);
            let tx = ctx.new_tensor(types::F32, &[e as i64, n as i64]).as_input();
            let tv = ctx.new_tensor(types::F32, &[e as i64, r as i64]).as_input();
            let tc = ctx.new_tensor(types::F32, &[n as i64]).as_input();
            let y = apply(&ctx, tx, tv, tc, mode).as_output();
            let mut g = ctx.new_graph(16);
            g.expand(y);
            let a = crate::ggml::ComputeAllocator::new(b.buffer_type());
            ctx.alloc_graph(&g, a).unwrap();
            tx.set_f32(&x);
            tv.set_f32(&v);
            tc.set_f32(&coef);
            b.compute(&g).unwrap();
            let got = y.to_f32();
            for t in 0..n {
                let h = &x[t * e..][..e];
                let row = &got[t * e..][..e];
                if coef[t] == 0.0 {
                    assert_eq!(h, row);
                    continue;
                }
                let mut want: Vec<f64> = h.iter().map(|&x| f64::from(x)).collect();
                for d in v.chunks_exact(e) {
                    let dot: f64 = (h.iter().zip(d))
                        .map(|(a, b)| f64::from(*a) * f64::from(*b))
                        .sum();
                    let f = match mode {
                        Mode::Add => f64::from(coef[t]),
                        Mode::Project => -f64::from(coef[t]) * dot,
                    };
                    want.iter_mut()
                        .zip(d)
                        .for_each(|(w, d)| *w += f * f64::from(*d));
                }
                for (w, g) in want.iter().zip(row) {
                    assert!(
                        (w - f64::from(*g)).abs() < 2e-3,
                        "{mode:?} {e} {n}: {w} {g}"
                    );
                }
            }
        }
    }
}

/// Every layer of the tiny model with a random unit direction, projected out.
fn projecting(dir: &tempfile::TempDir, b: &Backend) -> Model {
    let mut m = Model::load(&tiny_gguf(dir), |_| b.buffer_type()).unwrap();
    let dirs: Vec<_> = (0..N_LAYER).map(|il| (il, 1, unit(il))).collect();
    let path = file(dir, &dirs, &[("controlvector.mode_hint", "project")]);
    let v = ControlVector::open(&options(path), &m.hp, "nemochonk").unwrap();
    m.set_control_vector(Some(&v)).unwrap();
    m
}

#[test]
fn projection_removes_the_direction_and_off_is_stock() {
    let dir = tempfile::tempdir().unwrap();
    let mut b = cpu();
    let stock = Model::load(&tiny_gguf(&dir), |_| b.buffer_type()).unwrap();
    let m = projecting(&dir, &b);
    let toks: Vec<u32> = (0..20).map(|i| (i * 11 + 5) % 60).collect();
    let mut st = m.new_state(b.buffer_type(), 64).unwrap();
    let mut run = |m: &Model, c: f32| {
        st.set_steer(c);
        m.prompt_writes(&mut b, &mut None, &mut st, &toks, 4)
            .unwrap()
    };
    let (plain, off, on) = (run(&stock, 0.0), run(&m, 0.0), run(&m, 1.0));
    // attn and resid everywhere, ffn where there is one.
    let ffns = tiny::FFN.iter().filter(|&&f| f != 0).count();
    assert_eq!(on.len(), 2 * N_LAYER + ffns);
    let along = |t: &super::super::TracedTensor| -> f32 {
        let il: usize = t.name.rsplit('-').next().unwrap().parse().unwrap();
        let u = unit(il);
        t.data
            .as_chunks::<E>()
            .0
            .iter()
            .map(|h| h.iter().zip(&u).map(|(a, b)| a * b).sum::<f32>().abs())
            .fold(0.0, f32::max)
    };
    let mut before = 0f32;
    for ((p, f), n) in plain.iter().zip(&off).zip(&on) {
        assert_eq!((&p.name, &p.ne, &p.data), (&f.name, &f.ne, &f.data));
        assert_eq!(p.name, n.name);
        assert_eq!(p.ne[1], 4);
        if !p.name.starts_with("resid") {
            before = before.max(along(p));
            assert!(along(n) < 1e-5, "{}: {}", n.name, along(n));
        }
    }
    assert!(before > 1e-2, "nothing to remove: {before}");
}

/// The logits of two sequences' prompts and 3 decode steps in one group a step, each steered by
/// its factor.
fn pair(m: Model, b: Backend, steer: [f32; 2]) -> [Vec<Vec<f32>>; 2] {
    let n_layer = m.hp.n_layer;
    pair_on(m, vec![(b, 0..n_layer)], steer)
}

/// [`pair`] with the layers split over `stages`.
fn pair_on(
    m: Model,
    stages: Vec<(Backend, std::ops::Range<usize>)>,
    steer: [f32; 2],
) -> [Vec<Vec<f32>>; 2] {
    let mut exec =
        Executor::new_staged_ring(m, stages, 16, 2, 0, None, Default::default()).unwrap();
    for (s, c) in steer.into_iter().enumerate() {
        exec.set_steer(s, c);
    }
    let blocks: [Vec<u32>; 2] = [(0..8).collect(), (8..16).collect()];
    let mut out = [Vec::new(), Vec::new()];
    let mut n_past = 0;
    for n in [12usize, 1, 1, 1] {
        let toks: [Vec<u32>; 2] = std::array::from_fn(|s| {
            (0..n)
                .map(|i| ((n_past + i) * 7 + s * 3) as u32 % 50)
                .collect()
        });
        let seqs = (0..2)
            .map(|s| SeqInput {
                tokens: &toks[s],
                n_past,
                blocks: &blocks[s],
                ring: 0,
                logits: Logits::Last,
                media: None,
            })
            .collect();
        let r = exec
            .step(&[Group {
                slot: 0,
                verify: false,
                seqs,
            }])
            .unwrap();
        for (s, row) in r.rows.into_iter().enumerate() {
            out[s].push(row);
        }
        n_past += n;
    }
    out
}

#[test]
fn sequences_of_a_batch_keep_their_own_setting() {
    check_batches(cpu);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn sequences_of_a_batch_keep_their_own_setting_on_cuda() {
    // Legion's kernels, as served: ggml's own weighted sum rounds by the step's memory layout.
    crate::model::cluster_select::set_cuda(true);
    check_batches(|| crate::ggml::backend_by_name("CUDA0").unwrap());
    crate::model::cluster_select::set_cuda(false);
}

/// Batches of one shape, so a sequence's bits depend on its own setting alone.
fn check_batches(backend: impl Fn() -> Backend) {
    let dir = tempfile::tempdir().unwrap();
    let run = |steer| {
        let b = backend();
        pair(projecting(&dir, &b), b, steer)
    };
    let b = backend();
    let stock = Model::load(&tiny_gguf(&dir), |_| b.buffer_type()).unwrap();
    let stock = pair(stock, b, [0.0; 2]);
    let (off, on, mixed) = (run([0.0; 2]), run([1.0; 2]), run([1.0, 0.0]));
    assert_eq!(off, stock);
    assert_eq!(mixed[0], on[0]);
    assert_eq!(mixed[1], stock[1]);
    assert_ne!(on[0], stock[0]);
    assert_ne!(on[1], stock[1]);
}

/// Loads the tiny model at `path` on the CPU, with a unit direction for every layer projected
/// out (`steered`) or no vector.
fn load_tiny(dir: &tempfile::TempDir, path: &std::path::Path, steered: bool) -> Model {
    let b = cpu();
    let mut m = Model::load(&GgufFile::open(path).unwrap(), |_| b.buffer_type()).unwrap();
    if steered {
        assert_eq!(m.hp.n_embd as usize, E);
        let dirs: Vec<_> = (0..m.hp.n_layer).map(|il| (il, 1, unit(il))).collect();
        let v = file(dir, &dirs, &[("controlvector.mode_hint", "project")]);
        let v = ControlVector::open(&options(v), &m.hp, m.hp.arch.name()).unwrap();
        m.set_control_vector(Some(&v)).unwrap();
    }
    m
}

/// The stacks with one residual stream (Muse Glimmer, dense Qwen3.5): the steered writes hold
/// nothing of the direction, the recorded stream is their sum, and off is the plain model.
#[test]
fn single_stream_models_steer_every_write() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    let toks: Vec<u32> = (0..20).map(|i| (i * 11 + 5) % 60).collect();
    for muse in [true, false] {
        write_single_stream(&path, muse);
        let (stock, m) = (load_tiny(&dir, &path, false), load_tiny(&dir, &path, true));
        let mut b = cpu();
        // Logits of a step that records nothing: the plain graph, bit for bit.
        let logits = |m: &Model, b: &mut Backend, c: f32| {
            let mut st = m.new_state(b.buffer_type(), 64).unwrap();
            st.set_steer(c);
            m.forward(b, &mut None, &mut st, &toks, true).unwrap()
        };
        let plain = logits(&stock, &mut b, 0.0);
        assert_eq!(plain, logits(&m, &mut b, 0.0));
        assert_ne!(plain, logits(&m, &mut b, 1.0));

        let mut writes = |m: &Model, c: f32| {
            let mut st = m.new_state(b.buffer_type(), 64).unwrap();
            st.set_steer(c);
            m.prompt_writes(&mut b, &mut None, &mut st, &toks, 4)
                .unwrap()
        };
        let (p, off, on) = (writes(&stock, 0.0), writes(&m, 0.0), writes(&m, 1.0));
        assert_eq!(on.len(), 3 * m.hp.n_layer);
        for (p, f) in p.iter().zip(&off) {
            assert_eq!((&p.name, &p.ne, &p.data), (&f.name, &f.ne, &f.data));
        }
        let along = |t: &[f32], il: usize| -> f32 {
            (t.chunks_exact(E))
                .map(|h| {
                    h.iter()
                        .zip(unit(il))
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        .abs()
                })
                .fold(0.0, f32::max)
        };
        let mut before = 0f32;
        for (il, (p, n)) in p.chunks_exact(3).zip(on.chunks_exact(3)).enumerate() {
            for (k, sub) in ["attn", "ffn", "resid"].iter().enumerate() {
                assert_eq!(n[k].name, format!("{sub}_write-{il}"));
                assert_eq!(n[k].ne[1], 4);
            }
            for k in 0..2 {
                before = before.max(along(&p[k].data, il));
                assert!(along(&n[k].data, il) < 1e-5, "{}", n[k].name);
            }
        }
        assert!(before > 1e-2, "nothing to remove: {before}");
    }
}

fn write_single_stream(path: &std::path::Path, muse: bool) {
    if muse {
        crate::model::muse::tiny::write(path, 5).unwrap();
    } else {
        crate::model::qwen35::tiny::write(path, &Default::default()).unwrap();
    }
}

/// Muse and Qwen3.5 in batches, on one device and split over two: each sequence keeps its own
/// setting, and the split changes nothing.
#[test]
fn single_stream_batches_and_layer_splits() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    for muse in [true, false] {
        write_single_stream(&path, muse);
        let run = |steered, stages: usize, steer| {
            let m = load_tiny(&dir, &path, steered);
            let n = m.hp.n_layer;
            let split = match stages {
                1 => vec![(cpu(), 0..n)],
                _ => vec![(cpu(), 0..n / 2), (cpu(), n / 2..n)],
            };
            pair_on(m, split, steer)
        };
        let stock = run(false, 1, [0.0; 2]);
        for stages in [1, 2] {
            let (off, on) = (run(true, stages, [0.0; 2]), run(true, stages, [1.0; 2]));
            let mixed = run(true, stages, [1.0, 0.0]);
            assert_eq!(off, stock, "{stages} stages");
            assert_eq!(on, run(true, 1, [1.0; 2]));
            assert_eq!(mixed[0], on[0]);
            assert_eq!(mixed[1], stock[1]);
            assert_ne!(on[0], stock[0]);
        }
    }
}

/// The MoE Qwen3.5 has no hook yet.
#[test]
fn qwen35_moe_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("q.gguf");
    write_single_stream(&path, false);
    let mut hp = Hparams::from_gguf(&GgufFile::open(&path).unwrap()).unwrap();
    assert!(hp.arch.control_vectors(&hp));
    hp.moe = true;
    let v = file(&dir, &[(0, 1, vec![1.0; hp.n_embd as usize])], &[]);
    let e = ControlVector::open(&options(v), &hp, "qwen35moe").unwrap_err();
    assert!(e.contains("not supported for qwen35moe"), "{e}");
}
