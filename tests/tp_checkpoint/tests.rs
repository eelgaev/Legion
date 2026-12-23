use futures::StreamExt;
use legion::engine::lm::{DeviceChoice, LmConfig, LmEngine};
use legion::engine::{
    CONTROL_VECTOR_KWARG, Engine, GenerateRequest, Prompt, SamplingParams, TokenEvent,
};
use legion::gguf::{GgufWriter, Value};
use legion::model::core::cvec;
use legion::tp::Mode;
use legion::tp_net::TpNetConfig;
use serde_json::json;

fn pair(mut cfg: LmConfig) -> [LmConfig; 2] {
    let socket = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    cfg.tp = 1;
    cfg.tp_net = Some(TpNetConfig {
        peers: vec![
            "127.0.0.1:0".into(),
            socket.local_addr().unwrap().to_string(),
        ],
        timeout: std::time::Duration::from_secs(30),
        ..Default::default()
    });
    let mut peer = cfg.clone();
    peer.tp_net.as_mut().unwrap().rank = 1;
    [cfg, peer]
}

async fn scores(engine: &LmEngine) -> Vec<Vec<u32>> {
    let requests = [json!(false), json!(true), json!(-0.5)].map(|factor| {
        engine
            .generate(GenerateRequest {
                model: "tiny".into(),
                prompt: Prompt::Text("ababbaab".repeat(4)),
                sampling: SamplingParams {
                    temperature: 0.,
                    logprobs: Some(0),
                    ..Default::default()
                },
                max_tokens: 4,
                stop: vec![],
                ignore_eos: true,
                min_tokens: 0,
                thinking: None,
                template_kwargs: [(CONTROL_VECTOR_KWARG.into(), factor)]
                    .into_iter()
                    .collect(),
                response_format: None,
                cancel: Default::default(),
                scheduling: Default::default(),
            })
            .unwrap()
    });
    let mut all = Vec::new();
    for mut stream in requests {
        let mut row = Vec::new();
        loop {
            match stream.next().await.unwrap() {
                TokenEvent::Logprobs(rows) => {
                    for r in rows {
                        assert!(r.logprob.is_finite());
                        row.push(r.logprob.to_bits());
                    }
                }
                TokenEvent::Finished { .. } => break,
                TokenEvent::Error(e) => panic!("{e}"),
                _ => {}
            }
        }
        assert_eq!(row.len(), 4);
        assert!(!all.contains(&row));
        all.push(row);
    }
    all
}

/// A small direction for each of the first `layers` layers of a model 64 wide.
pub(super) fn vector(dir: &std::path::Path, layers: usize) -> cvec::Options {
    let mut w = GgufWriter::new();
    w.set("general.architecture", &Value::String(cvec::ARCH.into()))
        .unwrap();
    let path = dir.join("vector.gguf");
    let direction: Vec<_> = (0..64)
        .flat_map(|i| ((i % 7) as f32 / 32. - 0.1).to_le_bytes())
        .collect();
    for il in 0..layers {
        let name = format!("direction.{il}");
        w.add_tensor(&name, legion::ggml::types::F32, &[64], &direction)
            .unwrap();
    }
    w.write(&path).unwrap();
    cvec::Options {
        path,
        scale: 1.,
        layers: None,
        mode: Some(cvec::Mode::Add),
        default_on: false,
    }
}

pub(super) async fn run(dir: &std::path::Path) {
    let cfg = LmConfig {
        model_name: Some("tiny".into()),
        tp: 2,
        tp_plan: Some(Mode::Run),
        max_seqs: 3,
        ctx_size: 128,
        threads: 1,
        use_ref: true,
        prefill_chunk: 16,
        max_batch_tokens: 48,
        control_vector: Some(vector(dir, 1)),
        ..LmConfig::new(dir, DeviceChoice::Cpu)
    };
    let [lead, mut peer] = pair(cfg.clone());
    peer.fp16.gates = !peer.fp16.gates;
    let worker = std::thread::spawn(move || LmEngine::load(peer).err().unwrap().to_string());
    for e in [
        LmEngine::load(lead).err().unwrap().to_string(),
        worker.join().unwrap(),
    ] {
        assert!(e.contains("weight conversion"), "{e}");
    }
    let [lead, peer] = pair(cfg.clone());
    let local = LmEngine::load(cfg).unwrap();
    let want = scores(&local).await;
    drop(local);
    let worker = std::thread::spawn(move || LmEngine::load(peer).err().unwrap().to_string());
    let engine = LmEngine::load(lead).unwrap();
    assert_eq!(scores(&engine).await, want);
    drop(engine);
    assert!(worker.join().unwrap().contains("rank 0 disconnected"));
}
