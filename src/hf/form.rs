//! `--form`: a checkpoint of any architecture, opened with what the importer made of its own
//! files: `form.json` (the parts one token goes through, [`crate::model::form`]) and
//! `where.json` (which tensors of the checkpoint each of the form's weights is).
//!
//! The tensors stay in the format the files have them in, NVFP4 and FP8 with their scales
//! included ([`stored`]); a format or layout that is not covered is refused by name.
//!
//! Nothing here depends on the model. The form carries the `config.json` it was made from and
//! every weight's shape; both must be this checkpoint's.

mod pieces;
mod stored;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use serde_json::Value as Json;

use super::Builder;
use super::OpenOptions;
use super::Recipe;
use super::dense_fp8::{Kind, takes, takes_int8};
use crate::ggml::types;
use crate::gguf::Value;
use crate::model::form::folds::{self, Arg};
use crate::model::form::fuse::Order;
use crate::model::form::parts::{Files, Form, Num, Op, ReadAs};
use crate::model::form::{ARCH, FILES_KEY, FORM_KEY, SHAPES_KEY};
use crate::safetensors::Checkpoint;
use pieces::Pieces;

fn read(dir: &Path, name: &str) -> Result<(String, Json), String> {
    let path = dir.join(name);
    let text = std::fs::read_to_string(&path).map_err(|e| {
        format!(
            "--form {}: {e} (run the importer on this checkpoint first)",
            path.display()
        )
    })?;
    let json = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok((text, json))
}

/// The weights of `where.json`: number -> (its place in the checkpoint, its shape).
fn places(json: &Json) -> Result<BTreeMap<usize, (Json, Vec<usize>)>, String> {
    let all = (json.get("weights").and_then(Json::as_object)).ok_or("where.json: no `weights`")?;
    all.iter()
        .map(|(i, w)| {
            let i = i
                .parse()
                .map_err(|_| format!("where.json: weight `{i}` is no number"))?;
            let shape = (w.get("shape"))
                .and_then(|s| serde_json::from_value(s.clone()).ok())
                .ok_or_else(|| format!("where.json: weight {i} without a shape"))?;
            Ok((i, (w.get("from").cloned().unwrap_or_default(), shape)))
        })
        .collect()
}

/// The numbers of a form that are made when it loads.
struct Numbers {
    form: Form,
    weights: BTreeMap<usize, Pieces>,
    ckpt: Arc<Checkpoint>,
}

impl Numbers {
    fn get(&self, n: Num) -> Result<Vec<f32>, String> {
        match n {
            Num::Weight(w) => self.weights[&w].numbers(&self.ckpt),
            Num::Table(i) => Ok(self.form.tables[i].1.clone()),
            Num::Fold(i) => {
                let f = &self.form.folds[i];
                let args = (f.args.iter())
                    .map(|a| match a {
                        Arg::One(x) => Ok((vec![], vec![*x])),
                        Arg::Num(n, shape) => Ok((shape.clone(), self.get(*n)?)),
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                Ok(folds::compute(&f.op, &args, &f.shape))
            }
        }
    }
}

/// Whether weight `w` may be codes with scales where the form reads it; what it is there if not.
/// Matrices, tables in host memory and the token table have products and lookups for such codes,
/// numbers read one by one become F32 when they load.
fn may_be_scaled(form: &Form, w: usize) -> Result<(), &'static str> {
    if form.in_ram.iter().any(|t| t.w == w) {
        return Ok(());
    }
    let n = Num::Weight(w);
    for (at, op) in form.ops.iter().enumerate() {
        match op {
            _ if !op.numbers().contains(&n) => {}
            Op::Embed { .. } if at != form.embed => return Err("a second token table"),
            Op::Positions { .. } => return Err("a table of positions"),
            Op::Rows { .. } => return Err("a table looked up in the graph"),
            Op::Listed { .. } => return Err("a table of places"),
            _ => {}
        }
    }
    Ok(())
}

/// Builds the model in `dir` from the importer's files in `form_dir`.
pub(super) fn build(
    b: &mut Builder,
    dir: &Path,
    form_dir: &Path,
    config: &Json,
    opts: &OpenOptions,
) -> Result<(), String> {
    let (form_text, form_json) = read(form_dir, "form.json")?;
    let (_, where_json) = read(form_dir, "where.json")?;
    if form_json.get("config") != Some(config) {
        return Err(format!(
            "--form {}: made from another config.json than this checkpoint's: run the importer \
             on this checkpoint",
            form_dir.display()
        ));
    }
    let places = places(&where_json)?;
    let shapes: BTreeMap<usize, Vec<usize>> =
        (places.iter()).map(|(i, (_, s))| (*i, s.clone())).collect();
    let mut form = Form::read(&form_json, &shapes)?;
    stored::known_scheme(config)?;

    b.set("general.architecture", Value::String(ARCH.into()))?;
    if let Some(name) = dir.file_name().and_then(|n| n.to_str()) {
        b.set("general.name", Value::String(name.into()))?;
    }
    b.set(FORM_KEY, Value::String(form_text))?;
    let text = serde_json::to_string(&shapes).map_err(|e| e.to_string())?;
    b.set(SHAPES_KEY, Value::String(text))?;

    let mut weights = BTreeMap::new();
    for (&w, shape) in &form.weights {
        let p = Pieces::of(b, &places[&w].0).map_err(|e| format!("weight {w}: {e}"))?;
        if p.shape != *shape {
            return Err(format!(
                "`{}` is {:?} in the checkpoint and {shape:?} in the form: run the importer on \
                 this checkpoint",
                p.first(),
                p.shape
            ));
        }
        weights.insert(w, p);
    }
    let read = weights.values().flat_map(Pieces::tensors).collect();
    stored::nothing_beside(&b.ckpt, &read)?;
    let mut files = Files::default();
    for (&w, p) in &weights {
        if !p.scaled(&b.ckpt)? {
            continue;
        }
        if b.modelopt.is_none() {
            return Err(format!(
                "`{}` is quantized, but neither config.json nor hf_quant_config.json says how",
                p.first()
            ));
        }
        let table = form.in_ram.iter().any(|t| t.w == w);
        files.scaled.insert(w);
        may_be_scaled(&form, w).map_err(|what| {
            format!(
                "`{}`: {what} in the format of its file is not supported",
                p.first()
            )
        })?;
        if !table && p.shape.len() > 2 && !p.one_scale_each(&b.ckpt)? {
            files.parted.insert(w);
        }
    }
    for t in form.in_ram.clone() {
        let name = form.name(Num::Weight(t.w));
        files
            .tables
            .insert(t.w, weights[&t.w].load_table(b, &name)?);
    }
    if !files.scaled.is_empty() || !files.tables.is_empty() {
        form = Form::read_with(&form_json, &shapes, files.clone())?;
    }
    let text = serde_json::to_string(&files).map_err(|e| e.to_string())?;
    b.set(FILES_KEY, Value::String(text))?;
    let all = Arc::new(Numbers {
        form,
        weights,
        ckpt: b.ckpt.clone(),
    });
    let form = &all.form;
    for n in form.in_order() {
        if form.in_ram.iter().any(|t| Num::Weight(t.w) == n) {
            continue;
        }
        let mut split = form
            .fused
            .split
            .iter()
            .filter(|(_, s)| Num::Weight(s.w) == n);
        if let Some((at, s)) = split.next() {
            // Each part once, whoever reads it.
            let mut parts = vec![&s.rows];
            parts.extend(split.map(|(_, s)| &s.rows));
            parts.sort_by_key(|r| (r.start, r.end));
            parts.dedup();
            let il = form.layer_of(*at).expect("a part of a layer");
            for rows in parts {
                let name = form.part_name(il, s.w, rows);
                all.weights[&s.w].part(rows)?.load(b, &name, false)?;
            }
            continue;
        }
        if let Num::Weight(w) = n
            && let Some(parts) = form.fused.parts.get(&w)
        {
            let il = form
                .layer_of(form.first_reader(n))
                .expect("a part of a layer");
            for rows in parts {
                let name = form.part_name(il, w, rows);
                all.weights[&w].part(rows)?.load(b, &name, false)?;
            }
            continue;
        }
        let name = form.name(n);
        let how = form.read_as(n).expect("checked by Form::read");
        match (n, how) {
            (Num::Weight(w), ReadAs::Matrix) if !form.fused.wide.contains(&n) => {
                match form.fused.orders.get(&n) {
                    None => all.weights[&w].load(b, &name, false)?,
                    Some(Order::Rows(rows)) => all.weights[&w].rows(rows)?.load(b, &name, false)?,
                    Some(Order::Columns(cols)) => all.weights[&w].load_columns(b, &name, cols)?,
                }
            }
            (Num::Weight(w), ReadAs::Places) => {
                let below = form.below.get(&w).copied().unwrap_or(0);
                all.weights[&w].load_places(b, &name, below);
            }
            (Num::Weight(w), ReadAs::Turned) => all.weights[&w].load(b, &name, true)?,
            _ => {
                let shape = match n {
                    Num::Weight(w) => &form.weights[&w],
                    Num::Fold(i) => &form.folds[i].shape,
                    Num::Table(i) => &form.tables[i].0,
                };
                let taps = form.fused.memory.as_ref();
                let taps = taps.filter(|x| n == Num::Weight(x.taps));
                let conv = form.name(n).ends_with(".ssm_conv1d.weight");
                let conv = form.fused.rule.filter(|_| conv);
                let shape: Vec<u64> = match how {
                    _ if let Some(x) = taps => {
                        let each = x.params.conv_kernel as u64;
                        vec![each, form.count(n) as u64 / each]
                    }
                    _ if let Some(r) = conv => {
                        vec![r.n as u64, (form.count(n) / r.n) as u64]
                    }
                    // One number after the other, whatever their shape.
                    ReadAs::Numbers => vec![shape.iter().product::<usize>().max(1) as u64],
                    _ => shape.iter().rev().map(|&d| d as u64).collect(),
                };
                // The taps in the files' type, as the hand-written model has them: what is done by
                // a weight's type (`--weights-fp16`) then holds for them too.
                if let (Num::Weight(w), Some(_)) = (n, taps)
                    && all.weights[&w].load_shaped(b, &name, &shape)?
                {
                    continue;
                }
                for name in form.names(n) {
                    let from = all.clone();
                    let bytes = move || {
                        let mut x = from.get(n)?;
                        if let Some(Order::Rows(rows)) = from.form.fused.orders.get(&n) {
                            x = rows.iter().flat_map(|r| x[r.clone()].to_vec()).collect();
                        }
                        Ok(x.iter().flat_map(|x| x.to_le_bytes()).collect())
                    };
                    b.push(&name, types::F32, shape.clone(), 0, 0);
                    b.recipes.insert(name, Recipe::Computed(Arc::new(bytes)));
                }
            }
        }
    }
    for (il, freq) in form.turns() {
        // ggml divides the position by these.
        let factors = form.freqs[freq].iter().map(|f| 1.0 / f).collect();
        b.constant_f32(&form.freq_name(il, freq), factors)?;
    }
    copies(b, form, opts)?;
    super::vocab::as_stated(b, dir, Some(form_dir), config, form.vocab() as u64)
}

/// The 8-bit copies of the model's matrices that `--dense-fp8`, `--dense-int8`, `--head-fp8` and
/// `--hc-fp8` ask for, by what each matrix does in the form ([`Form::copied`]). A flag that finds
/// nothing to copy is named in the log.
fn copies(b: &mut Builder, form: &Form, opts: &OpenOptions) -> Result<(), String> {
    b.dense_fp8_on = opts.dense_fp8;
    b.dense_int8 = opts.dense_fp8 && opts.dense_int8;
    b.dense_fp8_layers = Some((form.layers.len() as u64, 0));
    let dense = match (opts.dense_fp8, opts.dense_int8) {
        (false, _) => None,
        (_, true) => Some("--dense-int8"),
        _ => Some("--dense-fp8"),
    };
    let flags = [
        (dense, Kind::Dense),
        (opts.hc_fp8.then_some("--hc-fp8"), Kind::Mixer),
        (opts.head_fp8.then_some("--head-fp8"), Kind::Head),
    ];
    for (flag, kind) in flags {
        let Some(flag) = flag else { continue };
        let mut made = 0;
        for name in form.copied(kind) {
            // Few bytes, and read beside the routed experts (`--shexp-side`).
            if b.dense_int8 && name.contains("_shexp.") {
                continue;
            }
            // Small, and only worth it in one launch with the others of their input, which FP8
            // copies have no kernel for.
            if kind == Kind::Dense && !b.dense_int8 && takes_int8(&name) && !takes(&name) {
                continue;
            }
            made += usize::from(b.copy_loaded(&name, kind)?);
        }
        if made == 0 {
            tracing::warn!(
                "{flag} has no effect: the imported model has no {} it can copy",
                match kind {
                    Kind::Dense => "BF16 matrix in its layers",
                    Kind::Mixer => "BF16 mixers of residual streams",
                    Kind::Head => "BF16 output head of its own",
                }
            );
        }
    }
    Ok(())
}
