//! A pack's MTP layer (`mtp/dense`, `mtp/dense.index`, `mtp/experts`, and the layer's mixer
//! matrices in `hc_fp8` under `mtp.`) as the head GGUF Legion's safetensors path builds from a
//! checkpoint's `mtp.*` tensors ([`crate::hf::open_mtp`]): block `block_count` with the trunk's
//! full-attention layer names, `nextn.eh_proj`, `nextn.enorm` / `nextn.hnorm` and the output
//! mixer `nextn.hc_head_*`, the target's embeddings and head shared.
//!
//! What Basalt stores (`docs/model-file/qwen4-35b-a3b.md`):
//! - `mtp/dense.index`: one `name kind rows cols offset bytes` line per tensor of `mtp/dense`,
//!   checkpoint names without `mtp.layers.0.` / `mtp.`; `q8_0` matrices in ggml's block layout,
//!   `bf16` matrices and `f32` norms (the norms already `+ 1`, as GGUFs store them).
//! - `mtp/experts`: one Q2_0 blob per routed expert: the gate and up rows interleaved (row slot
//!   `2r` is gate row `r`, `2r + 1` up row `r`), `n_embd / 4` code bytes each, then the down
//!   rows (`ff / 4` bytes), then the gate/up rows' F16 scales (one per 64 values) and the down
//!   rows'. The codes are ggml's Q2_0 codes (four per byte, LSB first, value `(c - 1) · d`), so
//!   the stacked expert tensors are ggml `Q2_0` blocks (`d` then 16 code bytes), rebuilt at
//!   load without changing a value.
//!
//! Basalt's restricted draft vocabulary (`mtp/draft_vocab`) is not read: the head drafts over
//! the whole vocabulary, as Legion's MTP does for the checkpoint.

use std::sync::Arc;

use serde_json::Value as Json;

use super::{Model, Pack, Tensors, e4m3_rows_bf16, hc_codes, into_model, kv_value, widen};
use crate::ggml::types;
use crate::gguf::{FileRange, GgufWriter, Value};

/// One line of `mtp/dense.index`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpRow {
    pub name: String,
    pub kind: String,
    /// Checkpoint shape: output rows, input columns.
    pub rows: u64,
    pub cols: u64,
    pub offset: u64,
    pub bytes: u64,
}

/// `mtp/dense.index`.
pub fn parse_mtp_index(text: &str) -> Result<Vec<MtpRow>, String> {
    let mut out = Vec::new();
    for line in text.lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() != 6 {
            return Err(format!("mtp/dense.index: {} fields in `{line}`", f.len()));
        }
        let n = |i: usize| {
            f[i].parse::<u64>()
                .map_err(|_| format!("mtp/dense.index: field {i} of `{}`", f[0]))
        };
        out.push(MtpRow {
            name: f[0].to_string(),
            kind: f[1].to_string(),
            rows: n(2)?,
            cols: n(3)?,
            offset: n(4)?,
            bytes: n(5)?,
        });
    }
    Ok(out)
}

/// The Q2_0 expert blob's parts, for experts of `n_embd` inputs and `ff` intermediate rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q2Blob {
    pub n_embd: u64,
    pub ff: u64,
}

impl Q2Blob {
    /// Bytes of one Q2_0 block (64 values): an F16 scale and 16 code bytes.
    pub const BLOCK: u64 = 18;

    fn gu_row(&self) -> u64 {
        self.n_embd / 4
    }
    fn d_row(&self) -> u64 {
        self.ff / 4
    }
    fn d_codes(&self) -> u64 {
        2 * self.ff * self.gu_row()
    }
    fn gu_scales(&self) -> u64 {
        self.d_codes() + self.n_embd * self.d_row()
    }
    fn d_scales(&self) -> u64 {
        self.gu_scales() + 2 * self.ff * (self.n_embd / 64) * 2
    }
    /// Bytes of one expert.
    pub fn bytes(&self) -> u64 {
        self.d_scales() + self.n_embd * (self.ff / 64) * 2
    }

    /// The ggml Q2_0 rows of one expert's `part` (0 gate, 1 up, 2 down) from its `blob`,
    /// appended to `out`.
    pub fn rows(&self, blob: &[u8], part: usize, out: &mut Vec<u8>) {
        let (n_rows, k, codes_at, scales_at) = match part {
            0 | 1 => (self.ff, self.n_embd, 0, self.gu_scales()),
            _ => (self.n_embd, self.ff, self.d_codes(), self.d_scales()),
        };
        let (row_codes, row_blocks) = (k / 4, k / 64);
        for r in 0..n_rows {
            // Gate and up rows are interleaved: slot 2r and 2r + 1.
            let slot = if part < 2 { 2 * r + part as u64 } else { r };
            let c = (codes_at + slot * row_codes) as usize;
            let s = (scales_at + slot * row_blocks * 2) as usize;
            for b in 0..row_blocks as usize {
                out.extend_from_slice(&blob[s + 2 * b..s + 2 * b + 2]);
                out.extend_from_slice(&blob[c + 16 * b..c + 16 * b + 16]);
            }
        }
    }
}

/// The head GGUF of the pack's MTP layer (see the module docs). `sparse_head`: the head layer
/// attends through its own indexer at the trunk's ratio (`--mtp-sparse-head`), else densely.
pub(in crate::basalt) fn build_mtp(
    pack: &Arc<Pack>,
    meta: &Json,
    sparse_head: bool,
) -> Result<Model, String> {
    let kv = meta
        .get("gguf_kv")
        .and_then(Json::as_object)
        .ok_or("meta: no gguf_kv")?;
    let num = |k: &str| {
        kv.get(&format!("qwen4exp.{k}"))
            .and_then(Json::as_u64)
            .ok_or_else(|| format!("meta.gguf_kv: no qwen4exp.{k}"))
    };
    let n_layer = num("block_count")?;
    let n_embd = num("embedding_length")?;
    let ff = num("expert_feed_forward_length")?;
    let n_expert = num("expert_count")?;
    if !n_embd.is_multiple_of(64) || !ff.is_multiple_of(64) || ff == 0 {
        return Err(format!(
            "MTP experts of {n_embd} x {ff}: not whole Q2_0 blocks"
        ));
    }
    if meta.pointer("/mtp/expert_format").and_then(Json::as_str) != Some("q2_0") {
        return Err("the pack's MTP experts are not Q2_0".into());
    }

    // Metadata: the trunk's architecture keys, with the head's block.
    let mut w = GgufWriter::new();
    for (k, v) in kv {
        if !k.starts_with("qwen4exp.") && k != "general.architecture" {
            continue;
        }
        let value = kv_value(v).ok_or_else(|| format!("meta.gguf_kv.{k}: unsupported value"))?;
        w.set(k, &value).map_err(|e| e.to_string())?;
    }
    let mut set = |k: &str, v: Value| w.set(k, &v).map(|_| ()).map_err(|e| e.to_string());
    set("qwen4exp.block_count", Value::U32(n_layer as u32 + 1))?;
    set("qwen4exp.nextn_predict_layers", Value::U32(1))?;
    set("qwen4exp.nextn_shared_target_tensors", Value::Bool(true))?;
    let ratio = kv
        .get("qwen4exp.attention.compress_ratios")
        .and_then(Json::as_array)
        .and_then(|a| a.iter().filter_map(Json::as_i64).find(|&r| r > 0))
        .unwrap_or(0);
    let mut ratios = vec![Value::I32(0); n_layer as usize + 1];
    if sparse_head {
        ratios[n_layer as usize] = Value::I32(ratio as i32);
    }
    set("qwen4exp.attention.compress_ratios", Value::Array(ratios))?;
    if let Some(Json::Array(rec)) = kv.get("qwen4exp.attention.recurrent_layers") {
        let mut r: Vec<Value> = rec
            .iter()
            .map(|b| Value::Bool(b.as_bool().unwrap_or(false)))
            .collect();
        r.push(Value::Bool(false));
        set("qwen4exp.attention.recurrent_layers", Value::Array(r))?;
    }

    let mut t = Tensors::default();
    let blk = format!("blk.{n_layer}.");
    let d = |s: &str| format!("{blk}{s}");
    let sec = pack.need("mtp/dense")?.clone();
    let rows = parse_mtp_index(&pack.text("mtp/dense.index")?)?;
    let find = |name: &str| {
        rows.iter()
            .find(|r| r.name == name)
            .ok_or_else(|| format!("mtp/dense.index: no `{name}`"))
    };
    let at = |r: &MtpRow| -> Result<u64, String> {
        if r.offset.checked_add(r.bytes).is_none_or(|e| e > sec.bytes) {
            return Err(format!("mtp/dense: `{}` past the section", r.name));
        }
        Ok(sec.offset + r.offset)
    };
    // A matrix as stored (Q8_0 in place; BF16 widened to F32 where `f32`, else in place).
    let matrix = |t: &mut Tensors, name: &str, src: &str, f32: bool| -> Result<(), String> {
        let r = find(src)?;
        let shape = vec![r.cols, r.rows];
        match (r.kind.as_str(), f32) {
            ("q8_0", _) => t.range(name, types::Q8_0, shape, at(r)?, r.bytes),
            ("bf16", false) => t.range(name, types::BF16, shape, at(r)?, r.bytes),
            ("bf16", true) => {
                let (p, off, bytes) = (pack.clone(), at(r)?, r.bytes);
                t.computed(name, types::F32, shape, move || {
                    Ok(widen(&p.read_at(off, bytes)?, true))
                })
            }
            ("f32", _) => t.range(name, types::F32, shape, at(r)?, r.bytes),
            (k, _) => Err(format!("mtp/dense: `{src}` of kind `{k}`")),
        }
    };
    let norm = |t: &mut Tensors, name: &str, src: &str| -> Result<(), String> {
        let r = find(src)?;
        if r.kind != "f32" || r.rows != 1 {
            return Err(format!("mtp/dense: `{src}` is not an F32 vector"));
        }
        t.range(name, types::F32, vec![r.cols], at(r)?, r.bytes)
    };

    // The mixers: norms and inject weights here, matrices from hc_fp8.
    let hc = meta
        .pointer("/hc_fp8/tensors")
        .and_then(Json::as_object)
        .ok_or("the pack has no hc_fp8 matrices for the MTP layer")?;
    let hc_sec = pack.need("hc_fp8")?.clone();
    let fp8 = |t: &mut Tensors, name: &str, src: &str| -> Result<(), String> {
        let e = hc
            .get(src)
            .ok_or_else(|| format!("meta.hc_fp8: no `{src}`"))?;
        let get = |k: &str| {
            e.get(k)
                .and_then(Json::as_u64)
                .ok_or_else(|| format!("meta.hc_fp8.{src}: no `{k}`"))
        };
        let (rows, cols) = (get("rows")?, get("cols")?);
        let (codes, scales) = (get("codes")?, get("scales")?);
        if codes + rows * cols > hc_sec.bytes || scales + 2 * rows > hc_sec.bytes {
            return Err(format!("meta.hc_fp8.{src}: past the hc_fp8 section"));
        }
        let (codes, scales) = (hc_sec.offset + codes, hc_sec.offset + scales);
        let p = pack.clone();
        t.computed(name, types::BF16, vec![cols, rows], move || {
            let c = p.read_at(codes, rows * cols)?;
            let s = p.read_at(scales, 2 * rows)?;
            Ok(e4m3_rows_bf16(&c, &s, cols as usize))
        })?;
        // Also as stored, for the decode and verify steps' mixer ops (#1392).
        hc_codes(pack, t, name, rows, cols, codes, scales).map(|_| ())
    };
    for (g, h, inject) in [
        ("hc_attn", "attn_hyper_connection", true),
        ("hc_ffn", "mlp_hyper_connection", true),
        ("nextn.hc_head", "hyper_connection_mixer", false),
    ] {
        norm(
            &mut t,
            &d(&format!("{g}_norm.weight")),
            &format!("{h}.hc_norm.weight"),
        )?;
        for part in ["down", "up"] {
            fp8(
                &mut t,
                &d(&format!("{g}_{part}.weight")),
                &format!("mtp.{h}.input_mix_weight_{part}.weight"),
            )?;
        }
        if inject {
            matrix(
                &mut t,
                &d(&format!("{g}_inject.weight")),
                &format!("{h}.block_inject_weight.weight"),
                true,
            )?;
        }
    }

    // Attention.
    for (g, h) in [
        ("attn_q", "q_proj"),
        ("attn_k", "k_proj"),
        ("attn_v", "v_proj"),
        ("attn_output", "o_proj"),
    ] {
        matrix(
            &mut t,
            &d(&format!("{g}.weight")),
            &format!("self_attn.{h}.weight"),
            false,
        )?;
    }
    norm(&mut t, &d("attn_q_norm.weight"), "self_attn.q_norm.weight")?;
    norm(&mut t, &d("attn_k_norm.weight"), "self_attn.k_norm.weight")?;
    let idx_heads = num("attention.indexer.head_count")?;
    let idx_dim = num("attention.indexer.key_length")?;
    let qk = find("self_attn.indexer.index_qk_proj.weight")?;
    let n_q = idx_heads * idx_dim;
    if qk.kind != "q8_0" || qk.rows != n_q + idx_dim || qk.cols != n_embd {
        return Err(format!(
            "mtp/dense: index_qk_proj {} [{}, {}], expected q8_0 [{}, {n_embd}]",
            qk.kind,
            qk.rows,
            qk.cols,
            n_q + idx_dim
        ));
    }
    let row = qk.bytes / qk.rows;
    let qk_at = at(qk)?;
    t.range(
        &d("indexer.q_proj.weight"),
        types::Q8_0,
        vec![n_embd, n_q],
        qk_at,
        n_q * row,
    )?;
    t.range(
        &d("indexer.k_proj.weight"),
        types::Q8_0,
        vec![n_embd, idx_dim],
        qk_at + n_q * row,
        idx_dim * row,
    )?;
    norm(
        &mut t,
        &d("indexer.q_norm.weight"),
        "self_attn.indexer.q_layernorm.weight",
    )?;
    norm(
        &mut t,
        &d("indexer.k_norm.weight"),
        "self_attn.indexer.k_layernorm.weight",
    )?;

    // MoE: router, shared expert, routed experts.
    matrix(&mut t, &d("ffn_gate_inp.weight"), "mlp.gate.weight", true)?;
    for (g, h) in [
        ("ffn_gate_shexp", "gate_proj"),
        ("ffn_up_shexp", "up_proj"),
        ("ffn_down_shexp", "down_proj"),
    ] {
        matrix(
            &mut t,
            &d(&format!("{g}.weight")),
            &format!("mlp.shared_expert.{h}.weight"),
            false,
        )?;
    }
    let sg = find("mlp.shared_expert_gate.weight")?;
    if sg.kind != "bf16" {
        return Err("mtp/dense: shared_expert_gate is not BF16".into());
    }
    let (p, off, bytes) = (pack.clone(), at(sg)?, sg.bytes);
    t.computed(
        &d("ffn_gate_inp_shexp.weight"),
        types::F32,
        vec![n_embd],
        move || Ok(widen(&p.read_at(off, bytes)?, true)),
    )?;
    let blob = Q2Blob { n_embd, ff };
    let ex = pack.need("mtp/experts")?.clone();
    if ex.bytes != n_expert * blob.bytes() {
        return Err(format!(
            "mtp/experts: {} bytes, expected {n_expert} Q2_0 blobs of {}",
            ex.bytes,
            blob.bytes()
        ));
    }
    for (part, g) in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"]
        .into_iter()
        .enumerate()
    {
        let shape = if part < 2 {
            vec![n_embd, ff, n_expert]
        } else {
            vec![ff, n_embd, n_expert]
        };
        let (p, base) = (pack.clone(), ex.offset);
        t.computed(&d(&format!("{g}.weight")), types::Q2_0, shape, move || {
            let mut out =
                Vec::with_capacity((n_embd * ff / 64 * Q2Blob::BLOCK * n_expert) as usize);
            for e in 0..n_expert {
                let b = p.read_at(base + e * blob.bytes(), blob.bytes())?;
                blob.rows(&b, part, &mut out);
            }
            Ok(out)
        })?;
    }

    // The head's input: norms and eh_proj (fc_embedding's row r, then fc_hidden's).
    norm(
        &mut t,
        &d("nextn.enorm.weight"),
        "pre_fc_norm_embedding.weight",
    )?;
    norm(
        &mut t,
        &d("nextn.hnorm.weight"),
        "pre_fc_norm_hidden.weight",
    )?;
    let (fe, fh) = (find("fc_embedding.weight")?, find("fc_hidden.weight")?);
    if fe.kind != fh.kind
        || fe.kind != "q8_0"
        || [fe.rows, fe.cols, fh.rows, fh.cols] != [n_embd; 4]
    {
        return Err("mtp/dense: fc_embedding and fc_hidden are not two square Q8_0".into());
    }
    let row = fe.bytes / n_embd;
    let (fe_at, fh_at) = (at(fe)?, at(fh)?);
    let parts = (0..n_embd)
        .flat_map(|r| {
            [
                FileRange {
                    file: 0,
                    offset: fe_at + r * row,
                    len: row,
                },
                FileRange {
                    file: 0,
                    offset: fh_at + r * row,
                    len: row,
                },
            ]
        })
        .collect();
    t.gather(
        &d("nextn.eh_proj.weight"),
        types::Q8_0,
        vec![2 * n_embd, n_embd],
        parts,
    )?;
    tracing::info!(
        "Basalt pack: MTP layer {n_layer}, {} tensors (Q8_0 dense, {n_expert} Q2_0 experts)",
        t.list.len()
    );
    Ok(into_model(w, t))
}
