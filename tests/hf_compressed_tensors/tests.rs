use std::sync::Arc;

use super::*;
use legion::engine::lm::{DeviceChoice, LmConfig, LmEngine};
use legion::model::core::{Hparams, cvec, pair::sum::PairSum};
use legion::{tp, tp_net::shard};

fn preview(dir: &Path) -> Result<String, String> {
    let mut cfg = LmConfig::new(dir, DeviceChoice::Cpu);
    cfg.tp = 2;
    cfg.tp_plan = Some(tp::Mode::Check);
    LmEngine::tp_plan_report(&cfg).map_err(|e| e.to_string())
}

#[test]
fn dense_checkpoint_ranges_and_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let mut tensors = with_heads(dir.path(), 2, 32);
    // The gate has the same source shape as QKV. Exercise its reordered NVFP4 rows too.
    let base = "model.language_model.layers.0.linear_attn.in_proj_qkv";
    tensors.remove(&format!("{base}.weight")).unwrap();
    for suffix in [
        "weight_packed",
        "weight_scale",
        "weight_global_scale",
        "input_global_scale",
    ] {
        let t = &tensors[&format!("model.language_model.layers.0.mlp.gate_proj.{suffix}")];
        let name = format!("{base}.{suffix}");
        let copy = T {
            name: name.clone(),
            dtype: t.dtype,
            shape: t.shape.clone(),
            bytes: t.bytes.clone(),
        };
        tensors.insert(name, copy);
    }
    write_safetensors(
        &dir.path().join("model.safetensors"),
        &tensors.into_values().collect::<Vec<_>>(),
    );
    let said = preview(dir.path()).unwrap();
    for line in [
        "columns 0..64 | 64..128",
        "same ranges for all",
        "on all 2 ranks",
    ] {
        assert!(said.contains(line), "{said}");
    }
    let cpu = Backend::cpu().unwrap().buffer_type();
    for fp8 in [Fp8Mode::Raw, Fp8Mode::Bf16] {
        let opts = OpenOptions {
            fp8,
            ..Default::default()
        };
        let g = GgufFile::open_with(dir.path(), &opts).unwrap();
        let p = tp::plan(&[&g], 2).unwrap();
        assert_eq!(p.joins.len(), 4);
        for rank in 0..2 {
            let mine = tp::view(&g, 0, &p, rank).unwrap();
            let hand = shard::view(&g, rank, 2).unwrap();
            assert_eq!(mine.tensor_count(), hand.tensor_count());
            let a = Weights::load(&mine, |_| cpu).unwrap();
            let b = Weights::load(&hand, |_| cpu).unwrap();
            for t in hand.tensors() {
                let other = mine.tensor(&t.name).unwrap();
                assert_eq!(other.shape, t.shape, "{}", t.name);
                assert_eq!(other.ggml_type, t.ggml_type);
                assert_eq!(
                    a.get(&t.name).unwrap().bytes(),
                    b.get(&t.name).unwrap().bytes(),
                    "rank {rank} {}",
                    t.name
                );
            }
        }
    }
}

#[test]
fn single_kv_reports_why_the_hand_splitter_refuses() {
    let dir = tempfile::tempdir().unwrap();
    checkpoint(dir.path());
    let said = preview(dir.path()).unwrap();
    assert!(said.contains("refused: attention.head_count_kv"), "{said}");
}

#[test]
fn source_tiles_and_destination_blocks_must_both_fit() {
    let dir = tempfile::tempdir().unwrap();
    with_heads(dir.path(), 2, 32);
    let g = GgufFile::open(dir.path()).unwrap();
    let t = g.tensor("blk.0.ffn_down.weight").unwrap();
    for (at, len, reason) in [
        (8, 64, "tiles of 16"),
        (0, 56, "tiles of 16"),
        (16, 64, "blocks of 64"),
    ] {
        let cut = tp::Cut::Along {
            dim: 0,
            runs: vec![tp::Run { at, len }],
        };
        let err = tp::repack(&g, &t, &cut, &mut Default::default()).unwrap_err();
        assert!(err.contains(reason), "{err}");
    }
}

#[test]
fn missing_scale_fails_even_if_the_converter_would_omit_it() {
    for suffix in [
        "mlp.down_proj.weight_scale",
        "mlp.down_proj.weight_global_scale",
        "mlp.down_proj.input_global_scale",
        "linear_attn.in_proj_qkv.weight_scale",
    ] {
        let dir = tempfile::tempdir().unwrap();
        let mut ts = with_heads(dir.path(), 2, 32);
        let missing = format!("model.language_model.layers.0.{suffix}");
        ts.remove(&missing).unwrap();
        write_safetensors(
            &dir.path().join("model.safetensors"),
            &ts.into_values().collect::<Vec<_>>(),
        );
        let e = preview(dir.path()).unwrap_err();
        assert!(e.contains(&missing), "{e}");
    }
}

#[test]
fn guarded_prompt_and_decode_follow_one_rank() {
    let dir = tempfile::tempdir().unwrap();
    with_heads(dir.path(), 2, 32);
    let g = GgufFile::open(dir.path()).unwrap();
    let p = tp::plan(&[&g], 2).unwrap();
    let mut w = legion::gguf::GgufWriter::new();
    w.set("general.architecture", &Value::String(cvec::ARCH.into()))
        .unwrap();
    let path = dir.path().join("vector.gguf");
    w.add_tensor(
        "direction.0",
        types::F32,
        &[64],
        &0.015625f32.to_le_bytes().repeat(64),
    )
    .unwrap();
    w.write(&path).unwrap();
    let options = cvec::Options {
        path,
        scale: 1.,
        layers: None,
        mode: Some(cvec::Mode::Add),
        default_on: false,
    };
    let v =
        cvec::ControlVector::open(&options, &Hparams::from_gguf(&g).unwrap(), "qwen35").unwrap();
    let cpu = Backend::cpu().unwrap().buffer_type();
    let sum = Arc::new(PairSum::new([cpu, cpu], cpu, 4096).unwrap());
    let run = |file: &GgufFile, rank: Option<usize>| {
        let mut b = Backend::cpu().unwrap();
        b.set_threads(1);
        b.set_use_ref(true);
        let mut m = Model::load(file, |_| b.buffer_type()).unwrap();
        if let Some(rank) = rank {
            m.set_tp_pair(Some((sum.clone(), rank)));
            m.set_tp_plan(&p, rank);
        }
        m.set_control_vector(Some(&v)).unwrap();
        let mut out = Vec::new();
        for c in [0., -0.5] {
            let mut st = m.new_state(b.buffer_type(), 64).unwrap();
            st.set_steer(c);
            let mut alloc = None;
            for tokens in [&[0, 1, 2][..], &[1]] {
                out.extend(
                    m.forward(&mut b, &mut alloc, &mut st, tokens, true)
                        .unwrap(),
                );
            }
        }
        assert_eq!(out.len(), 8 * VOCAB);
        assert!(out.iter().all(|x| x.is_finite()));
        assert_ne!(out[..4 * VOCAB], out[4 * VOCAB..]);
        out
    };
    let whole = run(&g, None);
    let local = |r| run(&tp::view(&g, 0, &p, r).unwrap(), Some(r));
    let got = std::thread::scope(|s| {
        let other = s.spawn(|| local(1));
        let got = local(0);
        assert_eq!(got, other.join().unwrap());
        got
    });
    assert_eq!(sum.all_reduces(0) as usize, 4 * p.joins.len());
    for (a, b) in whole
        .as_chunks::<VOCAB>()
        .0
        .iter()
        .zip(got.as_chunks::<VOCAB>().0)
    {
        let scale = a.iter().fold(0f32, |s, x| s.max(x.abs()));
        let diff = a.iter().zip(b).fold(0f32, |d, (x, y)| d.max((x - y).abs()));
        assert!(scale > 0. && diff <= 2e-3 * scale, "{diff} of {scale}");
    }
}

#[test]
fn narrow_fp8_reports_the_replicated_group() {
    let dir = tempfile::tempdir().unwrap();
    with_heads(dir.path(), 2, 16);
    let said = preview(dir.path()).unwrap();
    assert!(
        said.contains("rank 1 blk.1.attn_output.weight: plan All"),
        "{said}"
    );
    assert!(said.contains("no loadable uniform paged split"), "{said}");
}

#[test]
fn both_ranks_preview_the_same_checkpoint() {
    use legion::tp_net::TpNetConfig;
    let dir = tempfile::tempdir().unwrap();
    with_heads(dir.path(), 2, 32);
    let want = preview(dir.path()).unwrap();
    let socket = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = socket.local_addr().unwrap().to_string();
    drop(socket);
    let run = |rank| {
        let mut cfg = LmConfig::new(dir.path(), DeviceChoice::Cpu);
        cfg.tp_plan = Some(tp::Mode::Check);
        cfg.tp_net = Some(TpNetConfig {
            rank,
            peers: vec!["127.0.0.1:0".into(), address.clone()],
            timeout: std::time::Duration::from_secs(20),
            ..Default::default()
        });
        LmEngine::tp_plan_report(&cfg).unwrap()
    };
    std::thread::scope(|s| {
        let other = s.spawn(|| run(1));
        assert_eq!(run(0), want);
        assert_eq!(other.join().unwrap(), want);
    });
}

#[path = "../tp_checkpoint/tests.rs"]
mod network;

#[tokio::test(flavor = "multi_thread")]
async fn dense_rank_conversion_and_mixed_scores() {
    let dir = tempfile::tempdir().unwrap();
    with_heads(dir.path(), 2, 32);
    network::run(dir.path()).await;
}

#[test]
fn malformed_counts_and_fp8_rows_fail_in_preview() {
    let dir = tempfile::tempdir().unwrap();
    let mut tensors = with_heads(dir.path(), 2, 32);
    let path = dir.path().join("config.json");
    let config: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    for key in [
        "num_attention_heads",
        "linear_num_key_heads",
        "full_attention_interval",
    ] {
        let mut bad = config.clone();
        bad["text_config"][key] = json!(0);
        std::fs::write(&path, bad.to_string()).unwrap();
        assert!(preview(dir.path()).unwrap_err().contains(key));
    }
    std::fs::write(path, config.to_string()).unwrap();
    let t = tensors
        .get_mut("model.language_model.layers.0.linear_attn.out_proj.weight")
        .unwrap();
    t.shape = vec![32, 128];
    write_safetensors(
        &dir.path().join("model.safetensors"),
        &tensors.into_values().collect::<Vec<_>>(),
    );
    assert!(preview(dir.path()).unwrap_err().contains("out_proj"));
}
