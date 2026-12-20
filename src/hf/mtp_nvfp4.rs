//! An MTP head's BF16 routed experts quantized to NVFP4 in ModelOpt's checkpoint layout
//! (`legion st mtp-nvfp4`, #1394), so a head-only safetensors directory (Qwen4-35B-A3B's
//! `mtp.*` tensors) gets the precision RadixArk's NVFP4 checkpoint gives the trunk's
//! equivalent tensors: that checkpoint quantizes the routed experts only and keeps every other
//! weight (attention, shared expert, router and gates, hyper-connection mixers, the `fc_*`
//! input projections, norms) in BF16, so the output does the same.
//!
//! The fused experts transformers 5 stores (`mlp.experts.gate_up_proj` `[n_expert, 2 ff,
//! n_embd]`, each expert's gate rows then its up rows, and `mlp.experts.down_proj`
//! `[n_expert, n_embd, ff]`) become one tensor set per expert and projection, as ModelOpt
//! exports NVFP4 experts:
//!
//! - `mlp.experts.{e}.{gate,up,down}_proj.weight`: U8 `[rows, k/2]`, two E2M1 codes a byte
//!   (element `2i` in the low nibble);
//! - `.weight_scale`: F8_E4M3 `[rows, k/16]`, one scale per 16 elements;
//! - `.weight_scale_2`: F32 `[]`, the per-tensor scale, `amax / (6 * 448)` over the expert's
//!   gate and up rows together for `gate_proj` and `up_proj` (ModelOpt shares it, so the two can
//!   run as one fused matmul) and over its own rows for `down_proj`.
//!
//! Each 16 elements get the E4M3 scale `amax16 / 6 / scale_2` and the E2M1 codes of
//! `x / (scale * scale_2)`, both rounded to nearest even and saturated
//! ([`super::nvfp4::quantize_bf16_modelopt`], the quantizer Legion uses for BF16 experts it
//! loads as NVFP4). No activation calibration is done, so there is no `input_scale`: the experts
//! are listed as `W4A16_NVFP4` in `config.json`'s `quantization_config` (Legion's expert matmuls
//! never read an expert `input_scale`).
//!
//! The output is deterministic: tensors in name order in one `model.safetensors`, the header
//! padded with spaces to 8 bytes, every non-expert tensor copied byte for byte.

use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::{Value as Json, json};

use super::nvfp4::{bf16_nvfp4_scale2, par_items, quantize_bf16_modelopt};
use crate::safetensors::{Checkpoint, Dtype};

/// Elements per NVFP4 scale.
const SUB: usize = 16;

/// What [`convert`] wrote.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Report {
    /// The `model.safetensors` written.
    pub path: PathBuf,
    /// Tensors in it.
    pub tensors: usize,
    /// Fused BF16 expert tensors quantized (one `gate_up_proj` and one `down_proj` per layer).
    pub quantized: usize,
    /// Its size in bytes.
    pub bytes: u64,
}

/// One output tensor: its dtype name, shape and bytes.
struct Out {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    data: Data,
}

enum Data {
    /// A source tensor, byte for byte.
    Source(String),
    Owned(Vec<u8>),
}

/// One expert's projection in ModelOpt's layout.
struct Proj {
    weight: Vec<u8>,
    scale: Vec<u8>,
    scale2: f32,
}

/// Writes the `mtp.*` tensors of the checkpoint in `src` to `dst/model.safetensors` with their
/// fused BF16 routed experts as ModelOpt NVFP4 (see the module docs), and `src`'s `config.json`
/// with a `quantization_config` that says so to `dst/config.json`. A `dst` that already holds a
/// sharded checkpoint's `model.safetensors.index.json` is refused: [`Checkpoint::open`] prefers
/// the index, so the new `model.safetensors` beside it would never be read.
pub fn convert(src: &Path, dst: &Path) -> Result<Report, String> {
    let index = dst.join(crate::safetensors::INDEX_FILE);
    if index.exists() {
        return Err(format!(
            "{}: already there, and it would shadow the converted model.safetensors; pick an empty output directory",
            index.display()
        ));
    }
    let ckpt = Checkpoint::open(src).map_err(|e| e.to_string())?;
    let config = ckpt
        .config()
        .cloned()
        .ok_or_else(|| format!("{}: no config.json", src.display()))?;
    let tc = super::qwen35::text_config(&config);
    let n_expert = super::num_u(tc, "num_experts")? as usize;
    let ff = super::num_u(tc, "moe_intermediate_size")? as usize;
    let n_embd = super::num_u(tc, "hidden_size")? as usize;
    if n_expert == 0 || ff % SUB != 0 || n_embd % SUB != 0 || ff == 0 || n_embd == 0 {
        return Err(format!(
            "{n_expert} experts of {ff} x {n_embd}: NVFP4 needs whole 16-element blocks"
        ));
    }
    let names: Vec<String> = ckpt
        .tensors()
        .into_iter()
        .map(|t| t.name)
        .filter(|n| n.starts_with("mtp."))
        .collect();
    if names.is_empty() {
        return Err(format!("{}: no `mtp.*` tensors", src.display()));
    }
    let mut out = Vec::new();
    let mut layers = Vec::new();
    for name in &names {
        if let Some(prefix) = name.strip_suffix(".gate_up_proj") {
            if !prefix.ends_with(".mlp.experts") {
                return Err(format!("`{name}`: not a routed-expert tensor"));
            }
            layers.push(prefix.to_string());
            continue;
        }
        if let Some(prefix) = name.strip_suffix(".down_proj")
            && prefix.ends_with(".mlp.experts")
        {
            if !names.contains(&format!("{prefix}.gate_up_proj")) {
                return Err(format!("`{name}` without `{prefix}.gate_up_proj`"));
            }
            continue;
        }
        if name.contains(".mlp.experts.") {
            return Err(format!(
                "`{name}`: only fused BF16 experts (`mlp.experts.gate_up_proj` / `down_proj`) are quantized"
            ));
        }
        let (_, t) = ckpt
            .locate(name)
            .ok_or_else(|| format!("`{name}` disappeared"))?;
        out.push(Out {
            name: name.clone(),
            dtype: dtype_name(&t.dtype)?,
            shape: t.shape.clone(),
            data: Data::Source(name.clone()),
        });
    }
    if layers.is_empty() {
        return Err(format!(
            "{}: no fused routed experts (`mtp.*.mlp.experts.gate_up_proj`) to quantize",
            src.display()
        ));
    }
    for prefix in &layers {
        let (gu, down) = (
            format!("{prefix}.gate_up_proj"),
            format!("{prefix}.down_proj"),
        );
        for (n, want) in [
            (&gu, [n_expert, 2 * ff, n_embd]),
            (&down, [n_expert, n_embd, ff]),
        ] {
            let (_, t) = ckpt.locate(n).ok_or_else(|| format!("missing `{n}`"))?;
            if t.dtype != Dtype::BF16 || t.shape != want {
                return Err(format!(
                    "`{n}`: {} {:?}, expected BF16 {want:?}",
                    t.dtype.name(),
                    t.shape
                ));
            }
        }
        let gu_bytes = ckpt.data(&gu).map_err(|e| e.to_string())?;
        let down_bytes = ckpt.data(&down).map_err(|e| e.to_string())?;
        let (gu_per, down_per) = (2 * ff * n_embd * 2, n_embd * ff * 2);
        // Per expert: gate, up, down.
        let mut projs: Vec<Option<[Proj; 3]>> = (0..n_expert).map(|_| None).collect();
        par_items(&mut projs, 1, &|e, o| {
            let w = &gu_bytes[e * gu_per..(e + 1) * gu_per];
            let s2 = bf16_nvfp4_scale2(w);
            let (gate, up) = w.split_at(gu_per / 2);
            let q = |b: &[u8], rows, k, s2| {
                let (weight, scale) = quantize_bf16_modelopt(b, rows, k, s2);
                Proj {
                    weight,
                    scale,
                    scale2: s2,
                }
            };
            let d = &down_bytes[e * down_per..(e + 1) * down_per];
            o[0] = Some([
                q(gate, ff, n_embd, s2),
                q(up, ff, n_embd, s2),
                q(d, n_embd, ff, bf16_nvfp4_scale2(d)),
            ]);
            Ok(())
        })?;
        for (e, p) in projs.into_iter().enumerate() {
            let p = p.ok_or("an expert was not quantized")?;
            for (proj, (h, rows, k)) in p.into_iter().zip([
                ("gate_proj", ff, n_embd),
                ("up_proj", ff, n_embd),
                ("down_proj", n_embd, ff),
            ]) {
                let base = format!("{prefix}.{e}.{h}");
                out.push(Out {
                    name: format!("{base}.weight"),
                    dtype: "U8",
                    shape: vec![rows, k / 2],
                    data: Data::Owned(proj.weight),
                });
                out.push(Out {
                    name: format!("{base}.weight_scale"),
                    dtype: "F8_E4M3",
                    shape: vec![rows, k / SUB],
                    data: Data::Owned(proj.scale),
                });
                out.push(Out {
                    name: format!("{base}.weight_scale_2"),
                    dtype: "F32",
                    shape: vec![],
                    data: Data::Owned(proj.scale2.to_le_bytes().to_vec()),
                });
            }
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));

    std::fs::create_dir_all(dst).map_err(|e| format!("{}: {e}", dst.display()))?;
    if dst.canonicalize().ok() == src.canonicalize().ok() {
        return Err(format!(
            "{}: the output directory must not be the source",
            dst.display()
        ));
    }
    let path = dst.join("model.safetensors");
    let bytes = write(&ckpt, &out, &path)?;
    let mut config = config;
    let cfg = config
        .as_object_mut()
        .ok_or("config.json is not an object")?;
    cfg.insert("quantization_config".into(), quantization_config(&layers));
    let text = serde_json::to_string_pretty(&config).map_err(|e| e.to_string())? + "\n";
    std::fs::write(dst.join("config.json"), text)
        .map_err(|e| format!("{}: {e}", dst.join("config.json").display()))?;
    Ok(Report {
        path,
        tensors: out.len(),
        quantized: 2 * layers.len(),
        bytes,
    })
}

/// `config.json`'s `quantization_config` for the quantized expert modules `layers`: ModelOpt's
/// mixed-precision form, the experts `W4A16_NVFP4` (no `input_scale`), everything else BF16.
pub fn quantization_config(layers: &[String]) -> Json {
    let quantized: serde_json::Map<String, Json> = layers
        .iter()
        .map(|l| {
            (
                l.clone(),
                json!({"quant_algo": "W4A16_NVFP4", "group_size": SUB}),
            )
        })
        .collect();
    json!({
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "kv_cache_quant_algo": null,
        "quantized_layers": quantized,
    })
}

fn dtype_name(d: &Dtype) -> Result<&'static str, String> {
    Ok(match d {
        Dtype::F32 => "F32",
        Dtype::F16 => "F16",
        Dtype::BF16 => "BF16",
        Dtype::F8E4M3 => "F8_E4M3",
        Dtype::U8 => "U8",
        Dtype::I8 => "I8",
        other => return Err(format!("dtype {} is not copied", other.name())),
    })
}

/// Writes `out` (sorted by name) as one safetensors file at `path` (through a temporary file
/// beside it), returning its size.
fn write(ckpt: &Checkpoint, out: &[Out], path: &Path) -> Result<u64, String> {
    let len = |o: &Out| -> Result<usize, String> {
        Ok(match &o.data {
            Data::Source(n) => ckpt.data(n).map_err(|e| e.to_string())?.len(),
            Data::Owned(v) => v.len(),
        })
    };
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".into(), json!({"format": "pt"}));
    let mut at = 0usize;
    for o in out {
        let n = len(o)?;
        header.insert(
            o.name.clone(),
            json!({"dtype": o.dtype, "shape": o.shape, "data_offsets": [at, at + n]}),
        );
        at += n;
    }
    let mut h = serde_json::to_vec(&Json::Object(header)).map_err(|e| e.to_string())?;
    h.resize(h.len().next_multiple_of(8), b' ');
    let tmp = path.with_extension("safetensors.tmp");
    let io = |e: std::io::Error| format!("{}: {e}", tmp.display());
    let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp).map_err(io)?);
    f.write_all(&(h.len() as u64).to_le_bytes()).map_err(io)?;
    f.write_all(&h).map_err(io)?;
    for o in out {
        match &o.data {
            Data::Source(n) => f.write_all(ckpt.data(n).map_err(|e| e.to_string())?),
            Data::Owned(v) => f.write_all(v),
        }
        .map_err(io)?;
    }
    f.into_inner()
        .map_err(|e| e.to_string())?
        .sync_all()
        .map_err(io)?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok((8 + h.len() + at) as u64)
}

#[cfg(test)]
mod tests;
