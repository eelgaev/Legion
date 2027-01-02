//! The cache rules every architecture follows, on the tiny model of each.

use std::path::Path;

use crate::ggml::Backend;
use crate::gguf::{GgufError, GgufFile};
use crate::model::core::{KvPool, KvType, KvTypes, Model, unpack};
use crate::model::{
    deepseek41, gemma4, glm_dsa, glm5next, inkling2, muse, nemochonk, nemotron_h, qwen4, qwen35,
};

type Write = fn(&Path) -> Result<(), GgufError>;

/// A tiny model of every architecture that has one (all but Kimi K3).
const MODELS: [(&str, Write); 10] = [
    ("qwen35", |p| qwen35::tiny::write(p, &Default::default())),
    ("qwen4exp", |p| qwen4::tiny::write(p, None, 5)),
    ("nemotron_h_moe", |p| nemotron_h::tiny::write(p, 5)),
    ("gemma4", |p| gemma4::tiny::write(p, 5)),
    ("glm5-next", |p| glm5next::tiny_dense::write(p, 5)),
    ("glm-dsa", |p| {
        glm_dsa::tiny::write_gguf(p, 5, glm_dsa::tiny::Form::Plain)
    }),
    ("deepseek41", |p| deepseek41::tiny::write(p, 5)),
    ("inkling2", |p| {
        inkling2::tiny::write(p, 5, inkling2::tiny::Layout::Mainline)
    }),
    ("muse", |p| muse::tiny::write(p, 5)),
    ("nemochonk", |p| nemochonk::tiny::write(p, 5, 8)),
];

fn backend() -> Backend {
    let mut b = Backend::cpu().unwrap();
    b.set_threads(1);
    b
}

fn load(dir: &Path, name: &str, write: Write) -> Model {
    let path = dir.join(format!("{name}.gguf"));
    write(&path).unwrap();
    let b = backend();
    Model::load(&GgufFile::open(&path).unwrap(), |_| b.buffer_type()).unwrap()
}

/// The logits after one more token on a 41-token prompt over a cache of `types`, layer `spoil`'s
/// cached V overwritten with ones in between. An odd prompt: DeepSeek V4.1's V holds the rows of
/// a pair of positions until its second one comes.
fn next_logits(m: &Model, types: KvTypes, spoil: Option<usize>) -> Vec<f32> {
    logits_after(m, types, spoil, 0, 41)
}

/// [`next_logits`] after the `seed`-th prompt of `n` tokens.
fn logits_after(m: &Model, types: KvTypes, spoil: Option<usize>, seed: u32, n: u32) -> Vec<f32> {
    let mut b = backend();
    let mut st = m.new_state(b.buffer_type(), 128).unwrap();
    let layers: Vec<usize> = (0..m.hp.n_layer).filter(|&il| m.hp.owns_kv(il)).collect();
    st.kv = KvPool::new_ring(&m.hp, b.buffer_type(), 2, &layers, None, types).unwrap();
    let prompt: Vec<u32> = (0..n).map(|i| (i * (37 + seed) + 11) % 47).collect();
    let mut alloc = None;
    m.forward(&mut b, &mut alloc, &mut st, &prompt, false)
        .unwrap();
    if let Some(il) = spoil {
        let v = st.kv.pools(il).1;
        v.set_bytes(&0x3C00u16.to_ne_bytes().repeat(v.nbytes() / 2));
    }
    m.forward(&mut b, &mut alloc, &mut st, &[7], false).unwrap()
}

/// A V cache is there to be read: a layer whose V can be overwritten without a change in the
/// logits stores it for nothing, and its architecture must say so (`Arch::kv_has_v`).
/// GLM-5.3-Flash didn't, 36% of its KV memory (LEG-1545).
#[test]
fn every_v_cache_is_read() {
    let dir = tempfile::tempdir().unwrap();
    let mut unread = Vec::new();
    for (name, write) in MODELS {
        let m = load(dir.path(), name, write);
        let f16 = KvTypes::default();
        let clean = next_logits(&m, f16, None);
        assert!(clean.iter().all(|x| x.is_finite()), "{name}");
        assert_eq!(clean, next_logits(&m, f16, None), "{name}: deterministic");
        let own = |il: &usize| m.hp.is_attention(*il) && m.hp.kv_source(*il) == *il;
        let layers: Vec<usize> = (0..m.hp.n_layer).filter(own).collect();
        assert!(!layers.is_empty(), "{name} has a cache");
        for il in layers.into_iter().filter(|&il| m.hp.kv_has_v(il)) {
            if next_logits(&m, f16, Some(il)) == clean {
                unread.push(format!("{name} layer {il}"));
            }
        }
    }
    assert!(unread.is_empty(), "nothing reads the V of {unread:?}");
}

/// Every logit of `rows` is a number: `f32::max` and `f32::min` pass a NaN distance over.
fn finite(rows: &[Vec<f32>], name: &str, types: KvTypes) {
    let all = rows.iter().flatten().all(|x| x.is_finite());
    assert!(all, "{name} {types:?}: logits that are no numbers");
}

/// How far `b` is from `a`, over `a`'s size.
fn distance(a: &[f32], b: &[f32]) -> f32 {
    let sum = |v: &mut dyn Iterator<Item = f32>| v.map(|x| x * x).sum::<f32>().sqrt();
    sum(&mut a.iter().zip(b).map(|(x, y)| x - y)) / sum(&mut a.iter().copied())
}

/// `--cache-type-k` and `--cache-type-v` are one rule for every architecture (LEG-1544): each
/// type runs wherever a row of it fits, and gives the logits of an F16 cache whose rows were
/// rounded through the type as they were written. That control and not plain F16, because the
/// rounding alone can flip a tiny random model's routing. TurboQuant has no such rounding in
/// ggml: its logits are near F16's for the closest of some prompts.
#[test]
fn every_architecture_runs_every_cache_type() {
    use KvType::{Bf16, F16, Iq4Nl, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Tq3, Tq4};
    let pairs = [
        (Q8_0, Q8_0),
        (Q4_0, Q4_0),
        (Q8_0, F16),
        (F16, Q8_0),
        (Q8_0, Q4_0),
        (Bf16, Bf16),
        (Q4_1, Q4_1),
        (Q5_0, Q5_1),
        (Iq4Nl, Iq4Nl),
        (Tq4, Tq4),
        (Tq3, Tq3),
    ];
    let dir = tempfile::tempdir().unwrap();
    let (mut refused, mut off) = (Vec::new(), Vec::new());
    for (name, write) in MODELS {
        let m = load(dir.path(), name, write);
        let run = |types| -> Vec<Vec<f32>> {
            (0..5)
                .map(|seed| logits_after(&m, types, None, seed, 6))
                .collect()
        };
        let f16 = run(KvTypes::default());
        for (k, v) in pairs {
            let types = KvTypes { k, v };
            if unpack::check(&m.hp, types).is_err() {
                refused.push(name);
                break;
            }
            let own = (0..m.hp.n_layer).filter(|&il| m.hp.owns_kv(il));
            let fits = own.clone().all(|il| {
                let (d, h) = m.hp.kv_dims(il);
                let (d, row) = (d as usize, (d * h) as usize);
                k.fits(d, row) && v.fits(d, row)
            });
            if !fits {
                // The tiny heads are too small for TurboQuant in some models, nothing else.
                assert!(types.has_tq(), "{name}: no row of {types:?}");
                continue;
            }
            let got = run(types);
            finite(&got, name, types);
            let from = |want: &[Vec<f32>]| -> Vec<f32> {
                want.iter().zip(&got).map(|(a, b)| distance(a, b)).collect()
            };
            let (d, far) = if types.has_tq() {
                let d = from(&f16).into_iter().fold(f32::INFINITY, f32::min);
                (d, if k == Tq4 { 0.8 } else { 1.0 })
            } else {
                unpack::TEST_ROUND.set(Some(types));
                let rounded = run(KvTypes::default());
                unpack::TEST_ROUND.set(None);
                finite(&rounded, name, types);
                (from(&rounded).into_iter().fold(0.0, f32::max), 1e-3)
            };
            if !(d < far) {
                off.push(format!("{name} {k:?}/{v:?}: {d}, not under {far}"));
            }
            if k != F16 || own.clone().any(|il| m.hp.kv_has_v(il)) {
                assert_ne!(f16, got, "{name} {types:?}: the type changed nothing");
            }
        }
    }
    assert!(off.is_empty(), "{off:#?}");
    assert_eq!(refused, ["deepseek41"]);
}

/// A sparse step whose unpacked rows would be too many runs its attention in pieces of fewer
/// tokens, and the logits don't change.
#[test]
fn pieces_give_the_logits_of_one_piece() {
    let types = KvTypes {
        k: KvType::Q8_0,
        v: KvType::Q4_0,
    };
    let dir = tempfile::tempdir().unwrap();
    let mut cut = Vec::new();
    for (name, write) in MODELS {
        let m = load(dir.path(), name, write);
        if unpack::check(&m.hp, types).is_err() {
            continue;
        }
        unpack::TEST_CUTS.set(0);
        let whole = next_logits(&m, types, None);
        assert_eq!(unpack::TEST_CUTS.get(), 0, "{name}: one piece fits");
        unpack::TEST_MAX.with(|max| {
            let was = max.replace(4096);
            let pieces = next_logits(&m, types, None);
            max.set(was);
            let d = distance(&whole, &pieces);
            assert!(d < 1e-5, "{name}: {d} from one piece");
        });
        if unpack::TEST_CUTS.get() > 0 {
            cut.push(name);
        }
    }
    assert!(cut.contains(&"glm5-next"), "cut: {cut:?}");
}

/// Attention over F16 copies of the rows is attention over the cache itself: the same logits from
/// an F16 cache read both ways.
#[test]
fn copies_give_the_logits_of_the_cache() {
    let dir = tempfile::tempdir().unwrap();
    for (name, write) in MODELS {
        let m = load(dir.path(), name, write);
        let f16 = KvTypes::default();
        let want = next_logits(&m, f16, None);
        unpack::TEST_COPY.set(true);
        let got = next_logits(&m, f16, None);
        unpack::TEST_COPY.set(false);
        assert_eq!(want, got, "{name}");
    }
}

/// Every cache type, and pairs of two, runs on a GPU from a chat's first tokens on: dense attention
/// within the indexer's budget, whose kernels read fewer types than the sparse ones past it. The
/// logits stay near those of an F16 cache.
#[test]
#[ignore = "needs a GPU"]
fn nemochonk_runs_every_cache_type_within_and_past_its_budget_on_a_gpu() {
    use crate::ggml::{DeviceKind, device_by_kind};
    use crate::model::core::KvType::{Bf16, F16, Iq4Nl, Q4_0, Q8_0, Tq3, Tq4};
    let gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("a GPU");
    let mut gpu = gpu.init().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nemochonk.gguf");
    nemochonk::tiny::write_for_gpu(&path, 3, 2048).unwrap();
    let g = GgufFile::open(&path).unwrap();
    let m = Model::load(&g, |_| gpu.buffer_type()).unwrap();
    let layers: Vec<usize> = (0..m.hp.n_layer)
        .filter(|&il| m.hp.is_attention(il))
        .collect();
    let tokens: Vec<u32> = (0..2400).map(|i| (i * 13 + 2) % 55).collect();
    let mut run = |k, v| -> Vec<Vec<f32>> {
        let mut st = m.new_state(gpu.buffer_type(), 2432).unwrap();
        let types = KvTypes { k, v };
        st.kv = KvPool::new_ring(&m.hp, gpu.buffer_type(), 38, &layers, None, types).unwrap();
        let (mut alloc, mut at) = (None, 0);
        // Prompts of 20, 100 and 1,000 tokens and a written one, then past 2,048 positions.
        [20, 1, 100, 1000, 1, 900, 200, 1]
            .map(|n| {
                let step = &tokens[at..at + n];
                at += n;
                let out = m.forward(&mut gpu, &mut alloc, &mut st, step, false);
                out.unwrap_or_else(|e| panic!("{types:?} at {at}: {e}"))
            })
            .into()
    };
    let f16 = run(F16, F16);
    let same = [Bf16, Q8_0, Q4_0, Iq4Nl, Tq3, Tq4].map(|ty| (ty, ty));
    let pairs = [
        (F16, Q8_0),
        (Q4_0, F16),
        (Bf16, F16),
        (Tq4, Q8_0),
        (Tq4, Bf16),
        (Q4_0, Tq3),
    ];
    for (k, v) in same.into_iter().chain(pairs) {
        let got = run(k, v);
        finite(&got, "nemochonk", KvTypes { k, v });
        let off: Vec<f32> = f16.iter().zip(&got).map(|(a, b)| distance(a, b)).collect();
        // Rounding can flip a tiny random model's routing at one step, not at all of them.
        for part in off.chunks(5) {
            let near = part.iter().copied().fold(f32::INFINITY, f32::min);
            assert!(near < 0.8, "{k:?}/{v:?}: {off:?} from F16's logits");
        }
    }
}
