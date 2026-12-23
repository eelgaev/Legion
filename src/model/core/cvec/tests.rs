use super::*;
use crate::ggml::Backend;
use crate::gguf::{GgufWriter, Value};
use crate::model::core::{Executor, Group, Logits, SeqInput};
use crate::model::nemochonk::tiny;

mod ranks;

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
    crate::model::glm5next::tiny::write(&path, 1).unwrap();
    let hp = Hparams::from_gguf(&GgufFile::open(&path).unwrap()).unwrap();
    let v = file(&dir, &[(0, 1, vec![1.0; hp.n_embd as usize])], &[]);
    let e = ControlVector::open(&options(v), &hp, "glm5-next").unwrap_err();
    assert!(e.contains("not supported for glm5-next"), "{e}");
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
    let mut exec =
        Executor::new_staged_ring(m, vec![(b, 0..n_layer)], 16, 2, 0, None, Default::default())
            .unwrap();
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

fn group<'a>(tokens: &'a [u32], past: usize, blocks: &'a [Vec<u32>]) -> Group<'a> {
    Group {
        slot: 0,
        verify: false,
        seqs: blocks
            .iter()
            .map(|blocks| SeqInput {
                tokens,
                n_past: past,
                blocks,
                ring: 0,
                logits: Logits::All,
                media: None,
            })
            .collect(),
    }
}

fn close(want: &[f32], got: &[f32]) {
    assert_eq!(want.len(), got.len());
    let scale = want.iter().map(|v| v.abs()).fold(1.0, f32::max);
    for (a, b) in want.iter().zip(got) {
        assert!((a - b).abs() <= 2e-3 * scale, "{a} vs {b}");
    }
}

fn check_mtp(e: &mut Executor, blocks: &[Vec<u32>]) {
    let one = &blocks[..1];
    e.enable_spec(3).unwrap();
    e.enable_mtp().unwrap();
    e.capture_hidden(vec![e.hp().n_layer - 1]);
    for keep in [1, 2, 3] {
        e.clear_slot(0);
        e.set_steer(0, 1.);
        let out = e.step(&[group(&[3, 4], 0, one)]).unwrap();
        let bonus = out.argmax[1];
        let fed = [4, bonus];
        let mut input = group(&fed, 0, one);
        input.seqs[0].logits = Logits::Last;
        let draft = e
            .mtp_step(std::slice::from_ref(&input), &out.hidden[0])
            .unwrap();
        e.set_steer(0, 0.);
        let plain = e.mtp_step(&[input], &out.hidden[0]).unwrap();
        assert_eq!(draft.hidden, plain.hidden);
        e.set_steer(0, 1.);
        let tokens = [bonus, draft.argmax[0], 7];
        let mut verify = group(&tokens, 2, one);
        verify.verify = true;
        let verified = e.step(&[verify]).unwrap();
        e.commit(&[(0, keep)]).unwrap();
        let after = e.step(&[group(&[9], 2 + keep, one)]).unwrap();

        e.clear_slot(0);
        e.step(&[group(&[3, 4], 0, one)]).unwrap();
        let clean = e.step(&[group(&tokens[..keep], 2, one)]).unwrap();
        close(&clean.rows.concat(), &verified.rows[..keep].concat());
        let next = e.step(&[group(&[9], 2 + keep, one)]).unwrap();
        close(&next.rows[0], &after.rows[0]);
    }
}

fn batch_logits(e: &mut Executor, factors: &[f32], blocks: &[Vec<u32>]) -> Vec<Vec<f32>> {
    for (s, &c) in factors.iter().enumerate() {
        e.clear_slot(s);
        e.set_steer(s, c);
    }
    let blocks = &blocks[..factors.len()];
    let prompt = [3, 5, 7, 11, 13, 17, 19, 23];
    let start = e.step(&[group(&prompt, 0, blocks)]).unwrap();
    let next = e.step(&[group(&[29], prompt.len(), blocks)]).unwrap();
    start
        .rows
        .chunks_exact(prompt.len())
        .zip(next.rows)
        .map(|(rows, last)| {
            let mut logits = rows.concat();
            logits.extend(last);
            logits
        })
        .collect()
}

fn rank_logits(mut m: Model, mut b: Backend, o: &Options) -> Vec<Vec<f32>> {
    let n = m.hp.n_layer;
    let mut st = m.new_state(b.buffer_type(), 64).unwrap();
    let tokens = [3, 5, 7, 11, 13, 17, 19, 23];
    let stock = m
        .forward(&mut b, &mut None, &mut st, &tokens, true)
        .unwrap();
    let v = ControlVector::open(o, &m.hp, m.hp.arch.name()).unwrap();
    m.set_control_vector(Some(&v)).unwrap();
    st.reset();
    let off = m
        .forward(&mut b, &mut None, &mut st, &tokens, true)
        .unwrap();
    assert_eq!(stock.len(), off.len());
    assert!(
        stock
            .iter()
            .zip(&off)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    st.set_steer(1.);
    let writes = m
        .prompt_writes(&mut b, &mut None, &mut st, &tokens, tokens.len())
        .unwrap();
    assert_eq!(writes.len(), 3 * n);
    if v.mode == Mode::Project {
        for w in &writes {
            if !w.name.starts_with("resid") {
                for row in w.data.chunks_exact(m.hp.n_embd as usize) {
                    assert_eq!(row[..2], [0., 0.], "{}", w.name);
                }
            }
        }
    }
    let mtp = m.has_mtp();
    assert_eq!(mtp, m.hp.arch.name() == "qwen35");
    let rank = m.tp_active();
    let mut e = Executor::new(m, b, 12, 3, 0).unwrap();
    assert_eq!(e.conv_tiers_addressable(), !rank);
    let blocks: Vec<Vec<u32>> = (0..3).map(|i| (4 * i..4 * i + 4).collect()).collect();
    let factors = [1., 0., -0.5];
    let mixed = batch_logits(&mut e, &factors, &blocks);
    assert_eq!(mixed.len(), factors.len());
    assert_ne!(mixed[0], mixed[1]);
    for (row, c) in mixed.iter().zip(factors) {
        close(&batch_logits(&mut e, &[c], &blocks)[0], row);
    }
    if mtp && v.mode == Mode::Add {
        check_mtp(&mut e, &blocks);
    }
    mixed
}

#[test]
fn complete_writes_on_local_ranks() {
    use crate::model::core::pair::sum::PairSum;
    use crate::model::{muse, qwen35};
    use std::sync::Arc;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    for arch in ["qwen35", "muse", "gemma4"] {
        if arch == "gemma4" {
            crate::model::gemma4::tiny::write_dense(&path, 11).unwrap();
        } else if arch == "qwen35" {
            let cfg = qwen35::tiny::TinyConfig {
                mtp: true,
                ..Default::default()
            };
            qwen35::tiny::write_groups::<2, 8>(&path, &cfg).unwrap();
        } else {
            muse::tiny::write_heads(&path, 5, 4, 2).unwrap();
        }
        let g = GgufFile::open(&path).unwrap();
        let hp = Hparams::from_gguf(&g).unwrap();
        let e = hp.n_embd as usize;
        for mode in [Mode::Project, Mode::Add] {
            let r = if mode == Mode::Project { 2 } else { 1 };
            let mut dirs = vec![0.; r * e];
            for i in 0..r {
                dirs[i * e + i] = 1.;
            }
            let layers: Vec<_> = (0..hp.n_layer).map(|il| (il, r, dirs.clone())).collect();
            let mut o = options(file(&dir, &layers, &[]));
            o.mode = Some(mode);
            let backend = || {
                let mut b = cpu();
                b.set_threads(1);
                b
            };
            let b = backend();
            let whole = Model::load(&g, |_| b.buffer_type()).unwrap();
            let want = rank_logits(whole, b, &o);
            for (n, hand) in [(2, true), (2, false), (3, false), (4, false)] {
                let p = crate::tp::serve::plan_for(&[&g], &vec![1000; n], true).unwrap();
                let points: Vec<_> = p
                    .global
                    .nodes
                    .iter()
                    .filter(|x| x.site.op == crate::tp::Role::Steer as u16)
                    .collect();
                assert_eq!(points.len(), 2 * hp.n_layer);
                assert!(points.iter().all(|x| x.ports.full && x.site.space == 0));
                let cpu = backend().buffer_type();
                let sum = Arc::new(
                    PairSum::group(&vec![cpu; n], &vec![cpu; 2 * (n - 1)], cpu, 1024).unwrap(),
                );
                let forward = |rank| {
                    let share = if hand {
                        crate::tp_net::shard::view(&g, rank, n)
                    } else {
                        crate::tp::view(&g, 0, &p, rank)
                    }
                    .unwrap();
                    let b = backend();
                    let mut m = Model::load(&share, |_| b.buffer_type()).unwrap();
                    if n > 2 && arch != "gemma4" {
                        m.set_attention(crate::model::core::Attention::Paged);
                    }
                    m.set_tp_pair(Some((sum.clone(), rank)));
                    if !hand {
                        m.set_tp_plan(&p, rank);
                    }
                    rank_logits(m, b, &o)
                };
                std::thread::scope(|s| {
                    let ranks: Vec<_> = (1..n).map(|r| s.spawn(move || forward(r))).collect();
                    let got = forward(0);
                    for rank in ranks {
                        assert_eq!(got, rank.join().unwrap());
                    }
                    for (a, b) in want.iter().zip(got) {
                        close(a, &b);
                    }
                });
            }
        }
    }
}

#[test]
fn graph_key_tracks_slot_factors() {
    use crate::model::core::{StatePool, batch_shape, with_steer};
    let dir = tempfile::tempdir().unwrap();
    let hp = Hparams::from_gguf(&tiny_gguf(&dir)).unwrap();
    let pool = StatePool::new(&hp, cpu().buffer_type(), 3).unwrap();
    let blocks = [vec![0], vec![1]];
    let mut g = group(&[1], 0, &blocks);
    g.slot = 1;
    let plain = batch_shape(&[g], None, None);
    let key = |a, b| {
        pool.set_steer(1, a);
        pool.set_steer(2, b);
        with_steer(plain.clone(), &pool)
    };
    assert_ne!(key(1., 0.), key(0., 1.));
    assert_ne!(key(1., 0.), key(-1., 0.));
    assert_eq!(plain, key(0., 0.));
}

#[test]
fn qwen4_steered_logits_and_drafts() {
    use crate::model::core::pair::sum::PairSum;
    use crate::model::qwen4::tiny;
    use std::sync::Arc;

    let dir = tempfile::tempdir().unwrap();
    let (m, h) = (dir.path().join("m.gguf"), dir.path().join("h.gguf"));
    tiny::write_tp(&m, Some(&h), 11).unwrap();
    let files = [m, h].map(|path| GgufFile::open(path).unwrap());
    let p = crate::tp::serve::plan_for(&[&files[0], &files[1]], &[1000; 2], true).unwrap();
    let mut direction = vec![0.; 64];
    direction[0] = 1.;
    let dirs: Vec<_> = (0..tiny::N_LAYER)
        .map(|i| (i, 1, direction.clone()))
        .collect();
    let mut o = options(file(&dir, &dirs, &[]));
    o.mode = Some(Mode::Project);
    let hp = Hparams::from_gguf(&files[0]).unwrap();
    let v = ControlVector::open(&o, &hp, "qwen4exp").unwrap();
    let buft = cpu().buffer_type();
    let run = |planned| {
        let sum = Arc::new(PairSum::new([buft; 2], buft, 4096).unwrap());
        let rank = |r| {
            let share = |i: usize| {
                if planned {
                    crate::tp::view(&files[i], i as u32, &p, r).unwrap()
                } else {
                    crate::tp_net::shard::view(&files[i], r, 2).unwrap()
                }
            };
            let mut m = Model::load(&share(0), |_| buft).unwrap();
            m.load_mtp(&share(1), |_| buft).unwrap();
            m.set_tp_pair(Some((sum.clone(), r)));
            if planned {
                m.set_tp_plan(&p, r);
            }
            m.set_control_vector(Some(&v)).unwrap();
            let mut b = cpu();
            b.set_threads(1);
            b.set_use_ref(true);
            let mut s = m.new_state(buft, 64).unwrap();
            s.set_steer(1.);
            let writes = m
                .prompt_writes(&mut b, &mut None, &mut s, &[3, 4, 5], 2)
                .unwrap();
            assert_eq!(writes.len(), 3 * tiny::N_LAYER);
            for w in writes.iter().filter(|w| !w.name.starts_with("resid")) {
                assert!(
                    w.data.as_chunks::<64>().0.iter().all(|x| x[0] == 0.),
                    "{}",
                    w.name
                );
            }
            let mut e = Executor::new(m, b, 12, 3, 0).unwrap();
            let blocks: Vec<Vec<_>> = (0..3).map(|i| (4 * i..4 * i + 4).collect()).collect();
            let logits = batch_logits(&mut e, &[1., 0., -0.5], &blocks);
            assert_ne!(logits[0], logits[1]);
            e.capture_hidden(vec![0]);
            assert!(!e.tp_can_skip_logits());
            e.capture_hidden(vec![tiny::N_LAYER - 1]);
            assert!(e.tp_can_skip_logits());
            e.enable_mtp().unwrap();
            assert!(e.tp_can_skip_logits());
            e.clear_slot(0);
            let one = &blocks[..1];
            let start = e.step(&[group(&[3, 4], 0, one)]).unwrap();
            let mut input = group(&[4, 5], 0, one);
            input.seqs[0].logits = Logits::Last;
            let draft = e.mtp_step(&[input], &start.hidden[0]).unwrap();
            let bits: Vec<_> = logits
                .into_iter()
                .flatten()
                .chain(draft.pmax)
                .chain(draft.hidden)
                .map(f32::to_bits)
                .collect();
            (bits, draft.argmax)
        };
        std::thread::scope(|s| {
            let other = s.spawn(|| rank(1));
            let a = rank(0);
            assert_eq!(a, other.join().unwrap());
            a
        })
    };
    assert_eq!(run(false), run(true));
}
