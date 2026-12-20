use super::*;
use crate::hf::nvfp4::{e4m3_to_f32, f32_to_bf16};

const E: usize = 2;
const FF: usize = 64;
const N: usize = 128;

/// BF16 bytes of `n` deterministic values in about [-2, 2] (a few large ones per row).
fn bf16(n: usize, seed: u32) -> Vec<u8> {
    (0..n)
        .flat_map(|i| {
            let x = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed);
            let v = (x >> 8) as f32 / (1u32 << 24) as f32 * 4.0 - 2.0;
            let v = if i % 97 == 0 { v * 8.0 } else { v };
            f32_to_bf16(v).to_le_bytes()
        })
        .collect()
}

/// A head-only checkpoint: one copied BF16 tensor, one F32 tensor, fused BF16 experts.
fn head(dir: &Path) {
    let tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
        (
            "mtp.fc_embedding.weight",
            "BF16",
            vec![N, N],
            bf16(N * N, 1),
        ),
        (
            "mtp.layers.0.mlp.experts.down_proj",
            "BF16",
            vec![E, N, FF],
            bf16(E * N * FF, 2),
        ),
        (
            "mtp.layers.0.mlp.experts.gate_up_proj",
            "BF16",
            vec![E, 2 * FF, N],
            bf16(E * 2 * FF * N, 3),
        ),
        (
            "mtp.pre_fc_norm_hidden.weight",
            "F32",
            vec![4],
            [1f32, 2.0, 3.0, 4.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        ),
    ];
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in &tensors {
        let at = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            name.to_string(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [at, data.len()]}),
        );
    }
    let h = serde_json::to_vec(&Json::Object(header)).unwrap();
    let mut file = (h.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&h);
    file.extend_from_slice(&data);
    std::fs::write(dir.join("model.safetensors"), file).unwrap();
    let config = json!({
        "model_type": "qwen4_moe",
        "text_config": {"num_experts": E, "moe_intermediate_size": FF, "hidden_size": N},
        "quantization_config": {"quant_method": "modelopt", "ignore": ["mtp*"]},
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
}

fn f32_of(b: &[u8]) -> f32 {
    f32::from_le_bytes(b.try_into().unwrap())
}

#[test]
fn quantizes_the_routed_experts_only() {
    let src = tempfile::tempdir().unwrap();
    let dst = tempfile::tempdir().unwrap();
    head(src.path());
    let r = convert(src.path(), dst.path()).unwrap();
    // 2 copied tensors + 2 experts x 3 projections x (weight, scale, scale_2).
    assert_eq!((r.tensors, r.quantized), (2 + E * 3 * 3, 2));
    let a = Checkpoint::open(src.path()).unwrap();
    let b = Checkpoint::open(dst.path()).unwrap();
    for n in ["mtp.fc_embedding.weight", "mtp.pre_fc_norm_hidden.weight"] {
        assert_eq!(a.data(n).unwrap(), b.data(n).unwrap(), "{n}");
        assert_eq!(a.locate(n).unwrap().1.dtype, b.locate(n).unwrap().1.dtype);
    }
    assert!(b.locate("mtp.layers.0.mlp.experts.gate_up_proj").is_none());
    let gu = a.data("mtp.layers.0.mlp.experts.gate_up_proj").unwrap();
    let down = a.data("mtp.layers.0.mlp.experts.down_proj").unwrap();
    let (gu_per, down_per) = (2 * FF * N * 2, N * FF * 2);
    for e in 0..E {
        let p = |h: &str, s: &str| format!("mtp.layers.0.mlp.experts.{e}.{h}.{s}");
        let w = &gu[e * gu_per..(e + 1) * gu_per];
        let s2 = bf16_nvfp4_scale2(w);
        // Gate and up share the scale over both; down has its own.
        for (h, part) in [
            ("gate_proj", &w[..gu_per / 2]),
            ("up_proj", &w[gu_per / 2..]),
        ] {
            let (qw, qs) = quantize_bf16_modelopt(part, FF, N, s2);
            assert_eq!(b.data(&p(h, "weight")).unwrap(), qw);
            assert_eq!(b.data(&p(h, "weight_scale")).unwrap(), qs);
            assert_eq!(f32_of(b.data(&p(h, "weight_scale_2")).unwrap()), s2);
            let (_, t) = b.locate(&p(h, "weight")).unwrap();
            assert_eq!(
                (t.dtype.clone(), t.shape.clone()),
                (Dtype::U8, vec![FF, N / 2])
            );
            let (_, t) = b.locate(&p(h, "weight_scale")).unwrap();
            assert_eq!(
                (t.dtype.clone(), t.shape.clone()),
                (Dtype::F8E4M3, vec![FF, N / 16])
            );
            let (_, t) = b.locate(&p(h, "weight_scale_2")).unwrap();
            assert_eq!((t.dtype.clone(), t.shape.clone()), (Dtype::F32, vec![]));
        }
        let d = &down[e * down_per..(e + 1) * down_per];
        let ds2 = bf16_nvfp4_scale2(d);
        let (qw, qs) = quantize_bf16_modelopt(d, N, FF, ds2);
        assert_eq!(b.data(&p("down_proj", "weight")).unwrap(), qw);
        assert_eq!(b.data(&p("down_proj", "weight_scale")).unwrap(), qs);
        assert_eq!(
            f32_of(b.data(&p("down_proj", "weight_scale_2")).unwrap()),
            ds2
        );
        assert_eq!(
            b.locate(&p("down_proj", "weight")).unwrap().1.shape,
            vec![N, FF / 2]
        );
    }
    let cfg = b.config().unwrap();
    assert_eq!(
        cfg["quantization_config"],
        quantization_config(&["mtp.layers.0.mlp.experts".to_string()])
    );
    assert_eq!(cfg["text_config"]["num_experts"], E);
}

#[test]
fn dequantized_experts_stay_close() {
    let src = tempfile::tempdir().unwrap();
    let dst = tempfile::tempdir().unwrap();
    head(src.path());
    convert(src.path(), dst.path()).unwrap();
    let a = Checkpoint::open(src.path()).unwrap();
    let b = Checkpoint::open(dst.path()).unwrap();
    let gu = a.data("mtp.layers.0.mlp.experts.gate_up_proj").unwrap();
    let p = |s: &str| format!("mtp.layers.0.mlp.experts.1.up_proj.{s}");
    let (w, sc) = (
        b.data(&p("weight")).unwrap(),
        b.data(&p("weight_scale")).unwrap(),
    );
    let s2 = f32_of(b.data(&p("weight_scale_2")).unwrap());
    const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let base = (2 * FF * N + FF * N) * 2;
    for i in 0..FF * N {
        let code = (w[i / 2] >> (4 * (i % 2))) & 0xf;
        let v = E2M1[(code & 7) as usize] * if code & 8 != 0 { -1.0 } else { 1.0 };
        let d = e4m3_to_f32(sc[i / 16]) * s2;
        let x = f32::from_bits(
            (u16::from_le_bytes([gu[base + 2 * i], gu[base + 2 * i + 1]]) as u32) << 16,
        );
        // Within one E2M1 step (2 at the top of the range) of the block's scale.
        assert!((x - v * d).abs() <= 2.0 * d + 1e-6, "{i}: {x} vs {}", v * d);
    }
}

#[test]
fn output_is_deterministic() {
    let src = tempfile::tempdir().unwrap();
    head(src.path());
    let (x, y) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    convert(src.path(), x.path()).unwrap();
    convert(src.path(), y.path()).unwrap();
    for f in ["model.safetensors", "config.json"] {
        assert_eq!(
            std::fs::read(x.path().join(f)).unwrap(),
            std::fs::read(y.path().join(f)).unwrap(),
            "{f}"
        );
    }
    let header_len = u64::from_le_bytes(
        std::fs::read(x.path().join("model.safetensors")).unwrap()[..8]
            .try_into()
            .unwrap(),
    );
    assert_eq!(header_len % 8, 0);
}

#[test]
fn refuses_its_source_and_a_checkpoint_without_a_head() {
    let src = tempfile::tempdir().unwrap();
    head(src.path());
    assert!(convert(src.path(), src.path()).is_err());
    let empty = tempfile::tempdir().unwrap();
    std::fs::write(empty.path().join("config.json"), "{}").unwrap();
    assert!(convert(empty.path(), &empty.path().join("out")).is_err());
}

#[test]
fn refuses_an_output_directory_with_a_sharded_index() {
    let src = tempfile::tempdir().unwrap();
    head(src.path());
    let dst = tempfile::tempdir().unwrap();
    let index = dst.path().join(crate::safetensors::INDEX_FILE);
    std::fs::write(&index, r#"{"weight_map": {}}"#).unwrap();
    let err = convert(src.path(), dst.path()).unwrap_err();
    assert!(err.contains("model.safetensors.index.json"), "{err}");
    assert!(!dst.path().join("model.safetensors").exists());
    assert!(!dst.path().join("config.json").exists());
    assert_eq!(
        std::fs::read_to_string(&index).unwrap(),
        r#"{"weight_map": {}}"#
    );
}

#[test]
fn modelopt_layout_repacks_to_the_load_time_quantizer() {
    let w = bf16(4 * 128, 7);
    let s2 = bf16_nvfp4_scale2(&w);
    let (qw, qs) = quantize_bf16_modelopt(&w, 4, 128, s2);
    assert_eq!(
        crate::hf::nvfp4::repack_nvfp4(&qw, &qs, 4, 128),
        crate::hf::nvfp4::quantize_bf16_nvfp4(&w, 4, 128, s2)
    );
}
