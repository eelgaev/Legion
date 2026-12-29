//! How the numbers of one tensor of a checkpoint are stored: as they are, as FP8 (E4M3) with a
//! scale per tensor or per row, or as NVFP4 (two 4-bit floats a byte, an E4M3 scale per 16 of
//! them, one scale per tensor). Found from the tensor's dtype and the tensors beside it, never
//! from a model's name. What is stored in another way is refused by name.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value as Json;

use super::super::nvfp4::{e4m3_to_f32, scalar};
use super::super::to_f32;
use crate::model::nvfp4_a4::{e2m1_value, e4m3_value};
use crate::safetensors::{Checkpoint, Dtype};

/// Numbers per E4M3 scale of an NVFP4 weight.
pub(super) const GROUP: usize = 16;

#[derive(Debug, Clone, PartialEq)]
pub(super) enum Format {
    /// Numbers of the tensor's own dtype.
    Plain(Dtype),
    /// E4M3 bytes times one scale, or one per row (of the first dim).
    Fp8 { scales: Vec<f32> },
    /// 4-bit codes times the E4M3 scale of their group (tensor `groups`) and `by`.
    Nvfp4 { groups: String, by: f32 },
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct Stored {
    /// The tensor with the numbers' bytes.
    pub data: String,
    /// The shape of the numbers, not of the bytes.
    pub shape: Vec<usize>,
    pub format: Format,
}

/// `weight` -> its neighbour, as `X.weight` and `X.weight_scale`, or `X.table` and
/// `X.table_scale`.
fn beside(src: &str, more: &str) -> String {
    format!("{src}{more}")
}

/// `X.weight` -> `X.<leaf>`.
fn sibling(src: &str, leaf: &str) -> Option<String> {
    src.strip_suffix(".weight").map(|m| format!("{m}.{leaf}"))
}

impl Stored {
    pub fn of(ckpt: &Checkpoint, src: &str) -> Result<Self, String> {
        let find = |name: &str| ckpt.locate(name).map(|(_, t)| t);
        let Some(t) = find(src) else {
            // compressed-tensors: 4-bit weights under another name, their scale a divisor.
            let packed = sibling(src, "weight_packed").filter(|p| find(p).is_some());
            let by = sibling(src, "weight_global_scale").filter(|p| find(p).is_some());
            return match (packed, by) {
                (Some(p), Some(by)) => {
                    let by = 1.0 / scalar(ckpt, &by)?;
                    Self::nvfp4(ckpt, src, p, by)
                }
                (Some(p), None) => Err(format!(
                    "`{p}`: packed weights without a `weight_global_scale`, a layout this loader \
                     does not know"
                )),
                _ => Err(format!("missing tensor `{src}`")),
            };
        };
        let own = beside(src, "_scale");
        let plain = |format| {
            Ok(Self {
                data: src.into(),
                shape: t.shape.clone(),
                format,
            })
        };
        match t.dtype {
            Dtype::F8E4M3 => {
                if find(&beside(src, "_scale_inv")).is_some() {
                    return Err(format!(
                        "`{src}`: FP8 with a scale per block (`weight_scale_inv`) is not \
                         supported through a form"
                    ));
                }
                // Its own scale, or one for all the pieces a table was cut into.
                let up = sibling(src, "").and_then(|m| {
                    let (up, _) = m.trim_end_matches('.').rsplit_once('.')?;
                    Some(format!("{up}.weight_scale"))
                });
                let Some(scale) = [Some(own), up]
                    .into_iter()
                    .flatten()
                    .find(|s| find(s).is_some())
                else {
                    return Err(format!("`{src}`: FP8 without a `weight_scale`"));
                };
                let dtype = &find(&scale).expect("just found").dtype;
                let bytes = ckpt.data(&scale).map_err(|e| e.to_string())?;
                let scales =
                    to_f32(dtype, bytes).ok_or_else(|| format!("`{scale}`: not a float tensor"))?;
                let rows = t.shape.first().copied().unwrap_or(1);
                if scales.len() != 1 && (scales.len() != rows || t.shape.len() != 2) {
                    return Err(format!(
                        "`{src}`: FP8 of {:?} with {} scales: one, or one per row, is supported",
                        t.shape,
                        scales.len()
                    ));
                }
                plain(Format::Fp8 { scales })
            }
            Dtype::U8 if find(&own).is_some() => match find(&beside(src, "_scale_2")) {
                Some(_) => {
                    let by = scalar(ckpt, &beside(src, "_scale_2"))?;
                    Self::nvfp4(ckpt, src, src.into(), by)
                }
                None => Err(format!(
                    "`{src}`: packed weights without a `weight_scale_2`, a layout this loader \
                     does not know"
                )),
            },
            Dtype::F32 | Dtype::F16 | Dtype::BF16 | Dtype::I64 | Dtype::I32 => {
                plain(Format::Plain(t.dtype.clone()))
            }
            _ => Err(format!(
                "`{src}`: dtype {} is not supported through a form",
                t.dtype.name()
            )),
        }
    }

    fn nvfp4(ckpt: &Checkpoint, src: &str, data: String, by: f32) -> Result<Self, String> {
        let groups = beside(src, "_scale");
        let missing = || format!("missing tensor `{groups}`");
        let (_, w) = ckpt.locate(&data).ok_or_else(missing)?;
        let (_, s) = ckpt.locate(&groups).ok_or_else(missing)?;
        let shape = match w.shape[..] {
            [rows, bytes] => vec![rows, bytes * 2],
            _ => vec![],
        };
        let fits = w.dtype == Dtype::U8
            && s.dtype == Dtype::F8E4M3
            && matches!(shape[..], [r, c] if c % GROUP == 0 && s.shape == [r, c / GROUP]);
        if !fits {
            return Err(format!(
                "`{data}`: {} {:?} with scales {} {:?} is no NVFP4 (two codes a byte, an F8_E4M3 \
                 scale per {GROUP}): this layout is not supported through a form",
                w.dtype.name(),
                w.shape,
                s.dtype.name(),
                s.shape
            ));
        }
        Ok(Self {
            data,
            shape,
            format: Format::Nvfp4 { groups, by },
        })
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// The name of its format, for messages.
    pub fn kind(&self) -> &str {
        match &self.format {
            Format::Plain(d) => d.name(),
            Format::Fp8 { .. } => "FP8",
            Format::Nvfp4 { .. } => "NVFP4",
        }
    }

    /// The scale of row `row` beside what its bytes say.
    pub fn scale(&self, row: usize) -> f32 {
        match &self.format {
            Format::Plain(_) => 1.0,
            Format::Fp8 { scales } => scales[if scales.len() > 1 { row } else { 0 }],
            Format::Nvfp4 { by, .. } => *by,
        }
    }

    /// Numbers per row of the first dim.
    pub fn row(&self) -> usize {
        self.numel() / self.shape.first().copied().unwrap_or(1).max(1)
    }

    /// Numbers `at..at + n`, exactly, but for one rounding to F32 where a scale is not a power
    /// of two.
    pub fn numbers(&self, ckpt: &Checkpoint, at: usize, n: usize) -> Result<Vec<f32>, String> {
        let bytes = ckpt.data(&self.data).map_err(|e| e.to_string())?;
        let scale = |i: usize| self.scale(i / self.row().max(1));
        Ok(match &self.format {
            Format::Plain(dtype) => {
                let each = dtype.size().unwrap_or(1);
                to_f32(dtype, &bytes[at * each..(at + n) * each])
                    .ok_or_else(|| format!("`{}`: not a float tensor", self.data))?
            }
            Format::Fp8 { .. } => (at..at + n)
                .map(|i| e4m3_to_f32(bytes[i]) * scale(i))
                .collect(),
            Format::Nvfp4 { groups, by } => {
                let groups = ckpt.data(groups).map_err(|e| e.to_string())?;
                let code = |i: usize| bytes[i / 2] >> (4 * (i % 2)) & 0xf;
                (at..at + n)
                    .map(|i| e2m1_value(code(i)) * e4m3_value(groups[i / GROUP]) * by)
                    .collect()
            }
        })
    }
}

/// The quantization methods and algorithms whose tensors [`Stored`] reads.
const METHODS: [&str; 3] = ["modelopt", "modelopt_mixed", "compressed-tensors"];
const ALGOS: [&str; 5] = [
    "NVFP4",
    "W4A16_NVFP4",
    "FP8",
    "FP8_PER_CHANNEL_PER_TOKEN",
    "MIXED_PRECISION",
];
/// Formats of compressed-tensors' groups.
const PACKS: [&str; 4] = [
    "nvfp4-pack-quantized",
    "float-quantized",
    "mixed-precision",
    "dense",
];

/// Refuses by name a quantization `config.json` states that no [`Stored`] is.
pub(super) fn known_scheme(config: &Json) -> Result<(), String> {
    let text = |j: &Json, k: &str| j.get(k).and_then(Json::as_str).map(str::to_string);
    let refuse = |what: String| {
        Err(format!(
            "the checkpoint is quantized by {what}, which is not supported through a form \
             (supported: NVFP4 and FP8 as ModelOpt and compressed-tensors write them)"
        ))
    };
    let Some(q) = config.get("quantization_config").filter(|q| !q.is_null()) else {
        return Ok(());
    };
    // Without a method: `hf_quant_config.json` may say more, the tensors have the last word.
    if let Some(m) = text(q, "quant_method").filter(|m| !METHODS.contains(&m.as_str())) {
        return refuse(format!("`quant_method` {m}"));
    }
    let layers = q.get("quantized_layers").and_then(Json::as_object);
    let algos = layers.into_iter().flat_map(|l| l.values());
    let mut algos = algos.chain([q]).filter_map(|l| text(l, "quant_algo"));
    if let Some(a) = algos.find(|a| !ALGOS.contains(&a.as_str())) {
        return refuse(format!("`quant_algo` {a}"));
    }
    let groups = q.get("config_groups").and_then(Json::as_object);
    let formats = groups.into_iter().flat_map(|g| g.values());
    let mut formats = formats.chain([q]).filter_map(|g| text(g, "format"));
    if let Some(f) = formats.find(|f| !PACKS.contains(&f.as_str())) {
        return refuse(format!("`format` {f}"));
    }
    Ok(())
}

/// What may be beside a weight without changing its numbers, or is part of its [`Format`].
fn known_beside(format: &Format, leaf: &str) -> bool {
    match format {
        Format::Plain(_) => false,
        Format::Fp8 { .. } => leaf == "weight_scale",
        Format::Nvfp4 { .. } => matches!(
            leaf,
            "weight_scale" | "weight_scale_2" | "weight_packed" | "weight_global_scale"
        ),
    }
}

/// Refuses by name a weight with a tensor beside it that says something about its numbers which
/// its format does not have, as an offset. `read`: the tensors the form reads itself.
pub(super) fn nothing_beside(ckpt: &Checkpoint, read: &BTreeSet<&str>) -> Result<(), String> {
    let mut leaves: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    let all: Vec<_> = ckpt.shards().iter().map(|s| s.tensors()).collect();
    for t in all.iter().flatten() {
        if let Some((module, leaf)) = t.name.rsplit_once('.')
            && (leaf.starts_with("weight_") || leaf.ends_with("zero_point"))
            && !read.contains(t.name.as_str())
        {
            leaves.entry(module).or_default().push(leaf);
        }
    }
    for src in read {
        let module = src.strip_suffix(".weight").unwrap_or_default();
        let Some(leaves) = leaves.get(module) else {
            continue;
        };
        let how = Stored::of(ckpt, src)?;
        if let Some(leaf) = leaves.iter().find(|l| !known_beside(&how.format, l)) {
            return Err(format!(
                "`{module}.{leaf}` beside {} weights: this layout is not supported through a form",
                how.kind()
            ));
        }
    }
    Ok(())
}
