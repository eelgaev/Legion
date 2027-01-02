//! TurboQuant caches with tensor parallelism (#1538): the executor over a meta device, paged and
//! gathering, against one device: prompts, batched decode steps over rings, the MTP assistant.

use super::*;
use crate::ggml::{Backend, Device, DeviceKind, device_by_kind};
use crate::model::core::{
    Attention, Executor, Group, KvType, KvTypes, Logits, Placement, SeqInput, state::KvRing,
};

/// Logits of two sequences' prompts and eight shared decode steps, and the hidden state of an MTP draft after
/// each prompt. Fixed tokens: a greedy pick between two near equals would end the comparison.
fn run(
    gguf: &crate::gguf::GgufFile,
    assistant: Option<&crate::gguf::GgufFile>,
    mut b: Backend,
    types: KvTypes,
    attention: Attention,
) -> Vec<f32> {
    b.set_threads(1);
    let host = Backend::cpu().unwrap().buffer_type();
    let place = |info: &crate::gguf::TensorInfo| match Model::placement(&info.name, false) {
        Placement::Host => host,
        Placement::Device => b.buffer_type(),
    };
    let mut m = Model::load(gguf, place).unwrap();
    if let Some(a) = assistant {
        m.load_mtp(a, place).unwrap();
    }
    m.set_cell_gather(true);
    let (n_layer, n_embd) = (m.hp.n_layer, m.hp.n_embd as usize);
    let ring = Some(KvRing::for_window(m.hp.arch.swa_window(), 64, 2));
    let mut exec =
        Executor::new_staged_ring(m, vec![(b, 0..n_layer)], 8, 2, 0, ring, types).unwrap();
    exec.set_attention(attention);
    assert_eq!(exec.paged(), attention == Attention::Paged);
    if assistant.is_some() {
        exec.enable_mtp().unwrap();
        exec.capture_hidden(vec![n_layer - 1]);
    }
    let blocks: [Vec<u32>; 2] = [vec![5, 0, 3, 1], vec![2, 7, 4, 6]];
    let mut n_past = [0usize; 2];
    let mut rows = Vec::new();
    let mut step = |exec: &mut Executor, first: usize, toks: &[Vec<u32>]| {
        let group = |toks: &[Vec<u32>], n_past: &[usize]| Group {
            slot: first,
            verify: false,
            seqs: (toks.iter().enumerate())
                .map(|(i, t)| SeqInput {
                    tokens: Box::leak(t.clone().into_boxed_slice()),
                    n_past: n_past[first + i],
                    blocks: Box::leak(blocks[first + i].clone().into_boxed_slice()),
                    logits: Logits::Last,
                    ring: first + i,
                    media: None,
                    tree: None,
                })
                .collect(),
        };
        let r = exec.step(&[group(toks, &n_past)]).unwrap();
        rows.extend(r.rows.concat());
        let hidden = (assistant.is_some() && toks.len() == 1).then(|| {
            let last = (toks[0].len() - 1) * n_embd;
            r.hidden[0][last..].to_vec()
        });
        for (i, t) in toks.iter().enumerate() {
            n_past[first + i] += t.len();
        }
        if let Some(h) = hidden {
            let d = exec.mtp_step(&[group(&[vec![11]], &n_past)], &h).unwrap();
            assert!(!d.hidden.is_empty());
            rows.extend(d.hidden);
        }
    };
    let prompt = |n: u32, k: u32| (0..n).map(|i| (i * k + 3) % 50).collect::<Vec<u32>>();
    step(&mut exec, 0, &[prompt(60, 7)]);
    step(&mut exec, 0, &[vec![17, 4, 9]]);
    step(&mut exec, 1, &[prompt(23, 5)]);
    for i in 0..8 {
        step(&mut exec, 0, &[vec![30 + i], vec![8 * i + 1]]);
    }
    rows
}

/// Codes are of rounded values, so rounding moves some of them, and with them the logits. How far is
/// measured without a split: one device's two attention paths round differently (gathered cells are
/// F16), and so do a GPU and the CPU. The split run must stay within a quarter more than that,
/// and that far below the largest logit. Two ranks on one GPU are left out: there F16 caches differ too.
fn check(devices: &[Device]) {
    let dir = tempfile::tempdir().unwrap();
    let path = |n: &str| dir.path().join(n);
    tiny::write_dense(path("dense"), 3).unwrap();
    tiny::write_assistant(path("assistant"), 5).unwrap();
    tiny::write_31b_heads(path("31b"), 3).unwrap();
    let open = |n: &str| crate::gguf::GgufFile::open(path(n)).unwrap();
    let (dense, assistant, big) = (open("dense"), open("assistant"), open("31b"));
    let kv = |k, v| KvTypes { k, v };
    let (tq4, tq3) = (kv(KvType::Tq4, KvType::Tq4), kv(KvType::Tq3, KvType::Tq3));
    let mixed = kv(KvType::F16, KvType::Tq4);
    for (gguf, mtp, types, attention, tp) in [
        (&dense, Some(&assistant), tq4, Attention::Paged, 2),
        (&dense, Some(&assistant), tq3, Attention::Gather, 2),
        (&big, None, tq4, Attention::Paged, 2),
        (&big, None, mixed, Attention::Paged, 2),
        (&big, None, tq3, Attention::Paged, 4),
    ] {
        let gpu = devices[0].kind() != DeviceKind::Cpu;
        if gpu && devices.len() < tp {
            println!("--tp {tp}: skipped, {} GPUs", devices.len());
            continue;
        }
        let hp = crate::model::core::Hparams::from_gguf(gguf).unwrap();
        let over: Vec<Device> = devices.iter().copied().cycle().take(tp).collect();
        let rule = crate::model::core::tp::megatron_rule(&hp, tp);
        let meta = crate::ggml::meta::meta_device(&over, rule).unwrap();
        let one = |attention| run(gguf, mtp, devices[0].init().unwrap(), types, attention);
        let whole = one(attention);
        let other = one(match attention {
            Attention::Paged => Attention::Gather,
            _ => Attention::Paged,
        });
        let split = run(gguf, mtp, meta.init().unwrap(), types, attention);
        let far = |r: &[f32]| {
            assert_eq!(r.len(), whole.len());
            assert!(r.iter().chain(&whole).all(|v| v.is_finite()), "{types:?}");
            (r.iter().zip(&whole)).fold(0f32, |m, (a, b)| m.max((a - b).abs()))
        };
        let (diff, paths) = (far(&split), far(&other));
        let cpu = gpu.then(|| {
            let cpu = device_by_kind(DeviceKind::Cpu).unwrap();
            far(&run(gguf, mtp, cpu.init().unwrap(), types, attention))
        });
        // A rank that stores the other's heads ends at twice this or more.
        let limit = 1.25 * paths.max(cpu.unwrap_or(0.0));
        let scale = whole.iter().fold(0f32, |m, v| m.max(v.abs()));
        let what = format!("{types:?}, {attention:?}, --tp {tp}");
        println!("{what}: split {diff}, paths {paths}, CPU {cpu:?}, values up to {scale}");
        assert!(
            limit < 0.5 * scale,
            "{what}: the limit {limit} tells nothing"
        );
        assert!(diff <= limit, "{what}: {diff}, at most {limit}");
    }
}

#[test]
fn executor_over_split_caches() {
    check(&[device_by_kind(DeviceKind::Cpu).unwrap()]);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs two GPUs"]
fn cuda_executor_over_split_caches() {
    crate::ggml::meta_ext::set_enabled(true);
    let gpus: Vec<Device> = (crate::ggml::devices().into_iter())
        .filter(|d| d.kind() == DeviceKind::Gpu)
        .take(4)
        .collect();
    check(&gpus);
}
