//! A weight of a form as pieces of the checkpoint's tensors: one tensor, or several put together
//! (`["stack", dim, ..]`, `["cat", dim, ..]`, each part a tensor's name or again such a list), or a
//! part of one (`["take", dim, [[from, to], ..], one]`: these stretches of the dim, one behind the
//! other), as where a file keeps query, key and value in one tensor.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use serde_json::Value as Json;

use super::super::nvfp4::repack_nvfp4;
use super::super::{Builder, ggml_type, merge};
use super::super::{FileRange, Recipe};
use super::stored::{Format, GROUP, Stored};
use crate::ggml::types;
use crate::safetensors::{Checkpoint, Dtype};

/// Numbers `at..at + n` of tensor `src`, row by row.
#[derive(Debug, Clone, PartialEq)]
struct Run {
    src: Arc<str>,
    at: usize,
    n: usize,
}

/// A weight's shape and where its numbers are, in order.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Pieces {
    pub shape: Vec<usize>,
    runs: Vec<Run>,
}

fn whole_numbers(dtype: &Dtype, bytes: &[u8]) -> Option<Vec<i64>> {
    Some(match dtype {
        Dtype::I64 => (bytes.as_chunks::<8>().0.iter())
            .map(|c| i64::from_le_bytes(*c))
            .collect(),
        Dtype::I32 => (bytes.as_chunks::<4>().0.iter())
            .map(|c| i32::from_le_bytes(*c).into())
            .collect(),
        _ => return None,
    })
}

/// More pieces than this for one weight would be numbers one by one.
const MOST_RUNS: usize = 1 << 20;

impl Pieces {
    pub fn of(b: &Builder, from: &Json) -> Result<Self, String> {
        if let Some(src) = from.as_str() {
            let t = Stored::of(&b.ckpt, src)?;
            let run = Run {
                src: src.into(),
                at: 0,
                n: t.numel(),
            };
            return Ok(Self {
                shape: t.shape,
                runs: vec![run],
            });
        }
        let list = from.as_array().map(Vec::as_slice);
        let Some([how, dim, parts @ ..]) = list.filter(|l| l.len() > 2) else {
            return Err(format!("where.json: no place `{from}`"));
        };
        if how.as_str() == Some("rows") {
            let others: Vec<[usize; 2]> = serde_json::from_value(dim.clone())
                .map_err(|_| format!("where.json: no rows `{dim}`"))?;
            return Self::of(b, &parts[0])?.with_rows(&others);
        }
        if how.as_str() == Some("take") {
            let [ranges, one] = parts else {
                return Err(format!("where.json: no part of a tensor `{from}`"));
            };
            let dim = dim.as_u64().ok_or("where.json: a dim that is no number")? as usize;
            let ranges: Vec<[usize; 2]> = serde_json::from_value(ranges.clone())
                .map_err(|_| format!("where.json: no stretches `{ranges}`"))?;
            return Self::of(b, one)?.take(dim, &ranges);
        }
        let parts = (parts.iter())
            .map(|p| Self::of(b, p))
            .collect::<Result<Vec<_>, _>>()?;
        let dim = dim.as_u64().ok_or("where.json: a dim that is no number")? as usize;
        match how.as_str() {
            Some("stack") => Self::stack(dim, parts),
            Some("cat") => Self::cat(dim, parts),
            _ => Err(format!("where.json: tensors put together by `{how}`")),
        }
    }

    /// The same table, only that row `a` has the numbers of row `b` for every `[a, b]`: what a
    /// model reads that takes one token for another.
    fn with_rows(self, others: &[[usize; 2]]) -> Result<Self, String> {
        let [rows, n] = self.shape[..] else {
            return Err(format!("where.json: rows of the shape {:?}", self.shape));
        };
        let mut whose: BTreeMap<usize, usize> = BTreeMap::new();
        for &[a, b] in others {
            if a.max(b) >= rows || whose.insert(a, b).is_some() {
                return Err(format!("where.json: row {a} of {rows} from row {b}"));
            }
        }
        // Each row by itself where one is another's, the stretches between as they are.
        let mut ranges = Vec::new();
        let mut from = 0;
        for (&a, &b) in &whose {
            ranges.extend([from..a, b..b + 1]);
            from = a + 1;
        }
        ranges.push(from..rows);
        let mut runs = Vec::new();
        for r in ranges.into_iter().filter(|r| !r.is_empty()) {
            let mut at = Reader::new(&self.runs);
            at.take(r.start * n, &mut Vec::new());
            at.take(r.len() * n, &mut runs);
        }
        Ok(Self {
            shape: self.shape,
            runs,
        })
    }

    /// The stretches `ranges` (`[from, to]`) of dim `dim`, one behind the other.
    fn take(self, dim: usize, ranges: &[[usize; 2]]) -> Result<Self, String> {
        let size = self.shape.get(dim).copied().unwrap_or(0);
        if let Some([a, z]) = ranges.iter().find(|[a, z]| a >= z || *z > size) {
            return Err(format!(
                "where.json: `{}`: {a} to {z} of dim {dim} of {:?}",
                self.first(),
                self.shape
            ));
        }
        if ranges.is_empty() {
            return Err(format!("where.json: `{}`: nothing taken", self.first()));
        }
        let each: usize = self.shape[dim + 1..].iter().product();
        let times: usize = self.shape[..dim].iter().product();
        // Where each run starts among this weight's numbers.
        let starts: Vec<usize> = (self.runs.iter())
            .scan(0, |at, r| Some(std::mem::replace(at, *at + r.n)))
            .collect();
        let mut runs = Vec::new();
        for t in 0..times {
            for [a, z] in ranges {
                let (mut at, end) = ((t * size + a) * each, (t * size + z) * each);
                let mut i = starts.partition_point(|s| *s <= at).saturating_sub(1);
                while at < end {
                    let r = &self.runs[i];
                    let skip = at - starts[i];
                    let n = (r.n - skip).min(end - at);
                    push(
                        &mut runs,
                        Run {
                            src: r.src.clone(),
                            at: r.at + skip,
                            n,
                        },
                    );
                    (at, i) = (at + n, i + 1);
                }
            }
            if runs.len() > MOST_RUNS {
                return Err("where.json: a weight in too many pieces".into());
            }
        }
        let mut shape = self.shape;
        shape[dim] = ranges.iter().map(|[a, z]| z - a).sum();
        Ok(Self { shape, runs })
    }

    fn stack(dim: usize, mut parts: Vec<Self>) -> Result<Self, String> {
        for p in &mut parts {
            if dim > p.shape.len() {
                return Err(format!("where.json: {:?} stacked at dim {dim}", p.shape));
            }
            p.shape.insert(dim, 1);
        }
        Self::cat(dim, parts)
    }

    fn cat(dim: usize, parts: Vec<Self>) -> Result<Self, String> {
        let mut shape = parts[0].shape.clone();
        let other = |s: &[usize]| {
            let mut s = s.to_vec();
            s.get_mut(dim).map(|d| *d = 0).map(|()| s)
        };
        if other(&shape).is_none() || parts.iter().any(|p| other(&p.shape) != other(&shape)) {
            return Err(format!(
                "where.json: {shape:?} joined at dim {dim} with others"
            ));
        }
        shape[dim] = parts.iter().map(|p| p.shape[dim]).sum();
        // The dims before `dim` step through all parts together.
        let times: usize = shape[..dim].iter().product();
        let mut runs = Vec::new();
        let mut at: Vec<_> = parts.iter().map(|p| Reader::new(&p.runs)).collect();
        for _ in 0..times {
            for (p, r) in parts.iter().zip(&mut at) {
                r.take(p.shape[dim..].iter().product(), &mut runs);
            }
            if runs.len() > MOST_RUNS {
                return Err("where.json: a weight in too many pieces".into());
            }
        }
        Ok(Self { shape, runs })
    }

    /// A tensor of it, for messages.
    pub fn first(&self) -> &str {
        self.runs.first().map_or("", |r| &r.src)
    }

    /// Its numbers as F32.
    pub fn numbers(&self, ckpt: &Checkpoint) -> Result<Vec<f32>, String> {
        let mut out = Vec::with_capacity(self.shape.iter().product());
        for r in &self.runs {
            out.extend(Stored::of(ckpt, &r.src)?.numbers(ckpt, r.at, r.n)?);
        }
        Ok(out)
    }

    /// The tensors it is made of.
    pub fn tensors(&self) -> impl Iterator<Item = &str> {
        self.runs.iter().map(|r| &*r.src)
    }

    /// How its tensors are stored, by their names; all in one way, else refused.
    fn stored(&self, ckpt: &Checkpoint) -> Result<BTreeMap<Arc<str>, Stored>, String> {
        let mut all = BTreeMap::new();
        for r in &self.runs {
            if !all.contains_key(&r.src) {
                all.insert(r.src.clone(), Stored::of(ckpt, &r.src)?);
            }
        }
        let mut kinds = all.iter().map(|(n, s)| (n, s.kind()));
        if let Some((first, kind)) = kinds.next()
            && let Some((other, k)) = kinds.find(|(_, k)| *k != kind)
        {
            return Err(format!(
                "`{first}` is {kind} and `{other}` {k}: one weight of both is not supported"
            ));
        }
        Ok(all)
    }

    /// Whether its numbers are more than those of a dtype: codes with scales.
    pub fn scaled(&self, ckpt: &Checkpoint) -> Result<bool, String> {
        let all = self.stored(ckpt)?;
        Ok((all.values()).any(|s| !matches!(s.format, Format::Plain(_))))
    }

    /// Per row (of the last dim) the scale of its codes; one row has one.
    fn row_scales(&self, all: &BTreeMap<Arc<str>, Stored>) -> Result<Vec<f32>, String> {
        let cols = self.shape.last().copied().unwrap_or(1).max(1);
        let mut out: Vec<f32> = Vec::new();
        let mut at = 0;
        for r in &self.runs {
            let how = &all[&r.src];
            let (mut from, end) = (r.at, r.at + r.n);
            while from < end {
                // As far as both the row here and the one in the tensor go.
                let n = (cols - at % cols)
                    .min(how.row() - from % how.row())
                    .min(end - from);
                let by = how.scale(from / how.row());
                match out.get(at / cols) {
                    None => out.push(by),
                    Some(&other) if other == by => {}
                    Some(_) => {
                        return Err(format!(
                            "`{}` and another tensor share rows of one weight and have scales of \
                             their own: this layout is not supported through a form",
                            r.src
                        ));
                    }
                }
                (at, from) = (at + n, from + n);
            }
        }
        Ok(out)
    }

    /// Whether every matrix of the stack has one scale. Where not, its rows come from tensors
    /// with scales of their own.
    pub fn one_scale_each(&self, ckpt: &Checkpoint) -> Result<bool, String> {
        let [.., rows, _] = self.shape[..] else {
            return Ok(true);
        };
        let all = self.row_scales(&self.stored(ckpt)?)?;
        Ok(all.chunks(rows).all(|m| m.iter().all(|s| *s == m[0])))
    }

    /// The rows `part` of the matrix, or of every one of a stack.
    pub fn part(&self, part: &Range<usize>) -> Result<Self, String> {
        let (n, rows, cols) = match self.shape[..] {
            [rows, cols] => (1, rows, cols),
            [n, rows, cols] => (n, rows, cols),
            _ => return Err(format!("`{}`: no matrices", self.first())),
        };
        let mut all = Reader::new(&self.runs);
        let mut runs = Vec::new();
        for _ in 0..n {
            all.take(part.start * cols, &mut Vec::new());
            all.take(part.len() * cols, &mut runs);
            all.take((rows - part.end) * cols, &mut Vec::new());
        }
        let mut shape = self.shape.clone();
        shape[self.shape.len() - 2] = part.len();
        Ok(Self { shape, runs })
    }

    /// Its codes for a table the host looks rows up in, as `name`: ggml's type of them, and
    /// their scale.
    pub fn load_table(&self, b: &mut Builder, name: &str) -> Result<(i32, Option<f32>), String> {
        if !self.scaled(&b.ckpt)? {
            self.load(b, name, false)?;
            return Ok((b.tensors.last().expect("just added").ggml_type as i32, None));
        }
        let scales = self.codes(b, name, How::AsItIs)?;
        let Some((&by, rest)) = scales.split_first() else {
            return Err(format!("`{name}`: a table without rows"));
        };
        if rest.iter().any(|s| *s != by) {
            return Err(format!(
                "`{}`: a table looked up in host memory with more than one scale is not supported",
                self.first()
            ));
        }
        Ok((
            b.tensors.last().expect("just added").ggml_type as i32,
            Some(by),
        ))
    }

    /// Adds its codes as `name` ([`Format::Fp8`]: the bytes as `I8`; [`Format::Nvfp4`]: in
    /// ggml's blocks) and returns the scale of every row.
    fn codes(&self, b: &mut Builder, name: &str, how: How) -> Result<Vec<f32>, String> {
        let all = self.stored(&b.ckpt)?;
        let scales = self.row_scales(&all)?;
        let (rows, cols) = match self.shape[..] {
            [.., r, c] => (r, c),
            _ => return Err(format!("`{}`: no matrix", self.first())),
        };
        let mut shape: Vec<u64> = self.shape.iter().rev().map(|&d| d as u64).collect();
        let packed = matches!(
            all.values().next().map(|s| &s.format),
            Some(Format::Nvfp4 { .. })
        );
        if !packed {
            if how == How::AsItIs {
                let mut parts = Vec::with_capacity(self.runs.len());
                for r in &self.runs {
                    let (file, t) = b.source(&r.src)?;
                    parts.push(FileRange {
                        file,
                        offset: (t.data_range.start + r.at) as u64,
                        len: r.n as u64,
                    });
                }
                b.gather(name, types::I8, shape, merge(parts.into_iter()))?;
                return Ok(scales);
            }
            if how == How::Turned {
                if scales.chunks(rows).any(|m| m.iter().any(|s| *s != m[0])) {
                    return Err(format!(
                        "`{}`: FP8 with a scale per row, read by columns, is not supported",
                        self.first()
                    ));
                }
                shape.swap(0, 1);
            }
            self.computed(b, name, types::I8, shape, move |x, _| match &how {
                How::Columns(ranges) => columns(x, cols, ranges, 1),
                _ => turn(x, rows, cols, 1),
            });
            return Ok(scales);
        }
        // Groups of 16 share a scale and ggml packs four of them: both stay whole.
        let whole =
            |r: &Range<usize>| r.start.is_multiple_of(GROUP) && r.len().is_multiple_of(GROUP);
        let refused = match &how {
            How::Turned => Some("read by columns".to_string()),
            How::Columns(ranges) if !ranges.iter().all(whole) => {
                Some("with groups of 16 columns taken apart".to_string())
            }
            _ if cols % (4 * GROUP) != 0 => {
                Some(format!("with rows of {cols}, no multiple of 64,"))
            }
            _ if !self.runs.iter().all(|r| whole(&(r.at..r.at + r.n))) => {
                Some("put together from parts of groups of 16 numbers, which share a scale,".into())
            }
            _ => None,
        };
        if let Some(what) = refused {
            return Err(format!("`{}`: NVFP4 {what} is not supported", self.first()));
        }
        let (runs, ckpt) = (self.runs.clone(), b.ckpt.clone());
        let bytes = move || {
            let (mut codes, mut groups) = (Vec::new(), Vec::new());
            for r in &runs {
                let t = &all[&r.src];
                let Format::Nvfp4 { groups: g, .. } = &t.format else {
                    unreachable!("all of one kind");
                };
                let get = |name: &str, each: usize| -> Result<&[u8], String> {
                    let all = ckpt.data(name).map_err(|e| e.to_string())?;
                    Ok(&all[r.at / each..(r.at + r.n) / each])
                };
                codes.extend_from_slice(get(&t.data, 2)?);
                groups.extend_from_slice(get(g, GROUP)?);
            }
            if let How::Columns(ranges) = &how {
                let ranges: Vec<_> = (ranges.iter())
                    .map(|r| r.start / GROUP..r.end / GROUP)
                    .collect();
                codes = columns(&codes, cols / 2, &ranges, GROUP / 2);
                groups = columns(&groups, cols / GROUP, &ranges, 1);
            }
            let rows = groups.len() * GROUP / cols;
            Ok(repack_nvfp4(&codes, &groups, rows, cols))
        };
        b.push(name, types::NVFP4, shape, 0, 0);
        b.recipes
            .insert(name.into(), Recipe::Computed(Arc::new(bytes)));
        Ok(scales)
    }

    /// Adds codes as `name` and their scales as the `.scale` beside it, which the matrix
    /// products look up: one per matrix, or one per row of FP8.
    fn load_scaled(&self, b: &mut Builder, name: &str, how: How) -> Result<(), String> {
        let turned = how == How::Turned;
        let scales = self.codes(b, name, how)?;
        let fp8 = b.tensors.last().expect("just added").ggml_type == types::I8;
        let [.., rows, cols] = self.shape[..] else {
            return Err(format!("`{name}`: no matrix"));
        };
        let each: Vec<f32> = scales.chunks(rows).map(|m| m[0]).collect();
        let one = (scales.chunks(rows).zip(&each)).all(|(m, s)| m.iter().all(|x| x == s));
        let n = each.len() as u64;
        let stack = self.shape.len() > 2;
        // What one product reads at a time ([`crate::model::fp8`], [`crate::model::fp8_block`]).
        let width = if turned { rows } else { cols };
        if fp8 && !width.is_multiple_of(if stack { 16 } else { 32 }) {
            return Err(format!(
                "`{}`: FP8 with rows of {width} is not supported",
                self.first()
            ));
        }
        let (shape, scales) = match (stack, fp8, one) {
            (false, _, true) => (vec![1], each),
            (false, true, false) => (vec![rows as u64], scales),
            (true, true, true) => (vec![1, 1, n], each),
            (true, true, false) => (vec![1, rows as u64, n], scales),
            (true, false, true) => (vec![n], each),
            (_, false, false) => {
                return Err(format!(
                    "`{}`: NVFP4 rows of one matrix with scales of their own are not supported",
                    self.first()
                ));
            }
        };
        let base = name.strip_suffix(".weight").unwrap_or(name);
        let bytes: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
        let scale = format!("{base}.scale");
        // A stack of FP8 is told by the shape of its scales, trailing ones and all.
        b.push(&scale, types::F32, shape, 0, 0);
        b.recipes
            .insert(scale, Recipe::Computed(Arc::new(move || Ok(bytes.clone()))));
        if fp8 && !stack {
            b.raw_fp8(name);
        } else if !fp8 {
            b.keeps_wide_activations(name, self.first());
        }
        Ok(())
    }

    /// Adds it to the model as `name` in the files' own format, dims in ggml's order; `turned`:
    /// the last two exchanged.
    pub fn load(&self, b: &mut Builder, name: &str, turned: bool) -> Result<(), String> {
        let shape: Vec<u64> = self.shape.iter().rev().map(|&d| d as u64).collect();
        // All of one tensor, not its first rows.
        let whole = match &self.runs[..] {
            [r] if r.at == 0 && !turned => Stored::of(&b.ckpt, &r.src)?.numel() == r.n,
            _ => false,
        };
        if self.scaled(&b.ckpt)? && (!whole || self.shape.len() != 2) {
            let how = if turned { How::Turned } else { How::AsItIs };
            return self.load_scaled(b, name, how);
        }
        if whole {
            return b.direct(name, &self.runs[0].src, None);
        }
        let ty = self.dtype(b, name)?;
        let mut parts = Vec::with_capacity(self.runs.len());
        for r in &self.runs {
            let (file, t) = b.source(&r.src)?;
            let each = (t.nbytes() / t.numel()) as u64;
            parts.push(FileRange {
                file,
                offset: t.data_range.start as u64 + r.at as u64 * each,
                len: r.n as u64 * each,
            });
        }
        if !turned {
            return b.gather(name, ty, shape, merge(parts.into_iter()));
        }
        let (rows, cols) = match self.shape[..] {
            [.., r, c] => (r, c),
            _ => return Err(format!("`{name}`: no matrix")),
        };
        let mut turned_shape = shape;
        turned_shape.swap(0, 1);
        self.computed(b, name, ty, turned_shape, move |x, each| {
            turn(x, rows, cols, each)
        });
        Ok(())
    }

    /// Adds it to the model as `name` in the files' own type under another shape of as many
    /// numbers, if it is all of one plain F32 or BF16 tensor; else adds nothing: `false`.
    pub fn load_shaped(&self, b: &mut Builder, name: &str, shape: &[u64]) -> Result<bool, String> {
        let [r] = &self.runs[..] else {
            return Ok(false);
        };
        if self.scaled(&b.ckpt)? || r.at != 0 || Stored::of(&b.ckpt, &r.src)?.numel() != r.n {
            return Ok(false);
        }
        if !matches!(self.dtype(b, name)?, types::F32 | types::BF16) {
            return Ok(false);
        }
        b.direct(name, &r.src, Some(shape.to_vec()))?;
        Ok(true)
    }

    /// Adds it to the model as `name`, whole numbers from 0 to below `below` each, no two of a row
    /// the same: ggml's CUDA kernel for stacks of matrices takes none twice.
    pub fn load_places(&self, b: &mut Builder, name: &str, below: usize) {
        let shape: Vec<u64> = self.shape.iter().rev().map(|&d| d as u64).collect();
        let (own, ckpt) = (self.clone(), b.ckpt.clone());
        let bytes = move || {
            let mut all = Vec::with_capacity(own.shape.iter().product());
            for r in &own.runs {
                let (dtype, bytes) = r.bytes(&ckpt)?;
                let x = whole_numbers(&dtype, bytes)
                    .ok_or_else(|| format!("`{}`: not whole numbers", r.src))?;
                for x in x {
                    if x < 0 || x >= below as i64 {
                        return Err(format!("`{}`: place {x} in a row of {below}", r.src));
                    }
                    all.push(x as i32);
                }
            }
            let row = own.shape.last().copied().unwrap_or(1).max(1);
            if let Some(r) = all
                .chunks(row)
                .position(|r| (1..row).any(|i| r[..i].contains(&r[i])))
            {
                let first = own.first();
                return Err(format!(
                    "`{first}`: row {r} has a place twice, which no kernel takes"
                ));
            }
            Ok(all.iter().flat_map(|x| x.to_le_bytes()).collect())
        };
        b.push(name, types::I32, shape, 0, 0);
        b.recipes
            .insert(name.into(), Recipe::Computed(Arc::new(bytes)));
    }

    /// Adds it to the model as `name`, made at load by `make` of its bytes, `each` a number.
    fn computed(
        &self,
        b: &mut Builder,
        name: &str,
        ty: crate::ggml::ffi::ggml_type,
        shape: Vec<u64>,
        make: impl Fn(&[u8], usize) -> Vec<u8> + Send + Sync + 'static,
    ) {
        let (own, ckpt) = (self.clone(), b.ckpt.clone());
        let bytes = move || {
            let mut all = Vec::new();
            for r in &own.runs {
                all.extend_from_slice(r.bytes(&ckpt)?.1);
            }
            let each = all.len() / own.shape.iter().product::<usize>().max(1);
            Ok(make(&all, each))
        };
        b.push(name, ty, shape, 0, 0);
        b.recipes
            .insert(name.into(), Recipe::Computed(Arc::new(bytes)));
    }

    /// The same matrix with its rows in the order of these ranges.
    pub fn rows(&self, ranges: &[Range<usize>]) -> Result<Self, String> {
        let [rows, cols] = self.shape[..] else {
            return Err(format!("`{}`: no matrix", self.first()));
        };
        debug_assert_eq!(ranges.iter().map(|r| r.len()).sum::<usize>(), rows);
        let mut runs = Vec::new();
        for r in ranges {
            let mut all = Reader::new(&self.runs);
            all.take(r.start * cols, &mut Vec::new());
            all.take(r.len() * cols, &mut runs);
        }
        Ok(Self {
            shape: self.shape.clone(),
            runs,
        })
    }

    /// [`Self::load`] with the columns in the order of these ranges.
    pub fn load_columns(
        &self,
        b: &mut Builder,
        name: &str,
        ranges: &[Range<usize>],
    ) -> Result<(), String> {
        let [rows, cols] = self.shape[..] else {
            return Err(format!("`{name}`: no matrix"));
        };
        if self.scaled(&b.ckpt)? {
            return self.load_scaled(b, name, How::Columns(ranges.to_vec()));
        }
        let ty = self.dtype(b, name)?;
        let ranges = ranges.to_vec();
        let shape = vec![cols as u64, rows as u64];
        self.computed(b, name, ty, shape, move |x, each| {
            columns(x, cols * each, &ranges, each)
        });
        Ok(())
    }

    /// The format all its tensors have.
    fn dtype(&self, b: &Builder, name: &str) -> Result<crate::ggml::ffi::ggml_type, String> {
        let mut ty = None;
        for r in &self.runs {
            let (_, t) = b.source(&r.src)?;
            let own = ggml_type(&t.dtype).ok_or_else(|| {
                format!(
                    "`{}`: dtype {} is not loadable as is",
                    r.src,
                    t.dtype.name()
                )
            })?;
            if ty.is_some_and(|ty| ty != own) {
                return Err(format!("`{name}`: its tensors differ in dtype"));
            }
            ty = Some(own);
        }
        ty.ok_or_else(|| format!("`{name}`: no tensors"))
    }
}

/// What is done with the numbers of codes before they load.
#[derive(Debug, Clone, PartialEq)]
enum How {
    AsItIs,
    Turned,
    Columns(Vec<Range<usize>>),
}

/// Matrices of `rows` × `cols` numbers of `each` bytes, one after the other, each with rows and
/// columns exchanged.
fn turn(x: &[u8], rows: usize, cols: usize, each: usize) -> Vec<u8> {
    let n = rows * cols;
    let mut out = Vec::with_capacity(x.len());
    for m in x.chunks(n * each) {
        for c in 0..cols {
            for r in 0..rows {
                let at = (r * cols + c) * each;
                out.extend_from_slice(&m[at..at + each]);
            }
        }
    }
    out
}

/// Rows of `row` bytes, the numbers (of `each` bytes) of every one in the order of `ranges`.
fn columns(x: &[u8], row: usize, ranges: &[Range<usize>], each: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len());
    for r in x.chunks(row) {
        for c in ranges {
            out.extend_from_slice(&r[c.start * each..c.end * each]);
        }
    }
    out
}

impl Run {
    fn bytes<'c>(
        &self,
        ckpt: &'c Checkpoint,
    ) -> Result<(crate::safetensors::Dtype, &'c [u8]), String> {
        let (_, t) = ckpt.locate(&self.src).ok_or("tensor disappeared")?;
        let bytes = ckpt.data(&self.src).map_err(|e| e.to_string())?;
        let each = t.nbytes() / t.numel();
        Ok((
            t.dtype.clone(),
            &bytes[self.at * each..(self.at + self.n) * each],
        ))
    }
}

/// Takes the numbers of runs in order, some at a time.
struct Reader<'r> {
    runs: std::slice::Iter<'r, Run>,
    rest: Option<Run>,
}

impl<'r> Reader<'r> {
    fn new(runs: &'r [Run]) -> Self {
        Self {
            runs: runs.iter(),
            rest: None,
        }
    }

    fn take(&mut self, mut n: usize, out: &mut Vec<Run>) {
        while n > 0 {
            let Some(mut r) = self.rest.take().or_else(|| self.runs.next().cloned()) else {
                return;
            };
            let now = r.n.min(n);
            if now < r.n {
                self.rest = Some(Run {
                    at: r.at + now,
                    n: r.n - now,
                    ..r.clone()
                });
                r.n = now;
            }
            n -= now;
            push(out, r);
        }
    }
}

/// Adds a run, as more of the last one if it goes on from there.
fn push(out: &mut Vec<Run>, r: Run) {
    match out.last_mut() {
        Some(l) if l.src == r.src && l.at + l.n == r.at => l.n += r.n,
        _ => out.push(r),
    }
}

#[cfg(test)]
mod tests;
