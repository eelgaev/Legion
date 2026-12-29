//! Forms written here part by part, through the loader and the graph on the CPU backend, against
//! a plain computation of the same parts; and what is refused, by name.

use std::path::Path;

use serde_json::{Value as Json, json};

use super::folds::Arg;
use super::parts::*;
use super::*;
use crate::ggml::Backend;
use crate::model::core::Placement;
use std::collections::HashMap;

const V: usize = 12;
const E: usize = 16;

/// Parts by name, with the weights they read.
#[derive(Default)]
pub(crate) struct Made {
    pub parts: Vec<Json>,
    shapes: Vec<Vec<usize>>,
    numbers: serde_json::Map<String, Json>,
    folds: Vec<Json>,
    /// Weights of whole numbers below this.
    whole: BTreeMap<usize, usize>,
    /// Weights the files have as codes, so many rows of a matrix per tensor.
    coded: BTreeMap<usize, (Coded, usize)>,
    /// Tensors that are there besides, and ones that are not.
    more: Vec<Stored>,
    gone: Vec<String>,
    /// Coded weights that are a part of a larger tensor of the file: so many rows and columns of
    /// it stand before the part, and as many behind.
    inside: BTreeMap<usize, (usize, usize)>,
}

/// How the files have a weight, but for F32.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Coded {
    Fp8,
    /// With a scale per row.
    Fp8Rows,
    /// All tensors with one scale, named without their own names.
    Fp8Shards,
    Nvfp4,
}

/// A tensor of the file: its name, dtype, shape and bytes.
type Stored = (String, &'static str, Vec<usize>, Vec<u8>);

fn bytes(x: &[f32]) -> Vec<u8> {
    x.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// `x` (rows of `cols`) as the tensors of module `name`, and the numbers those say.
fn code(how: Coded, name: &str, x: &[f32], cols: usize, all: f32) -> (Vec<Stored>, Vec<f32>) {
    use crate::hf::nvfp4 as n4;
    use crate::model::{fp8, nvfp4_a4};
    let rows = x.len() / cols;
    let largest = |x: &[f32]| x.iter().fold(0f32, |m, x| m.max(x.abs()));
    let named = |leaf: &str| format!("{name}.{leaf}");
    if how == Coded::Nvfp4 {
        let b: Vec<u8> = (x.iter())
            .flat_map(|&x| n4::f32_to_bf16(x).to_le_bytes())
            .collect();
        let by = n4::bf16_nvfp4_scale2(&b);
        let (codes, groups) = n4::quantize_bf16_modelopt(&b, rows, cols, by);
        let one = |i: usize| {
            let c = codes[i / 2] >> (4 * (i % 2)) & 15;
            nvfp4_a4::e2m1_value(c) * nvfp4_a4::e4m3_value(groups[i / 16]) * by
        };
        let said = (0..x.len()).map(one).collect();
        let all = vec![
            (named("weight"), "U8", vec![rows, cols / 2], codes),
            (
                named("weight_scale"),
                "F8_E4M3",
                vec![rows, cols / 16],
                groups,
            ),
            (named("weight_scale_2"), "F32", vec![], bytes(&[by])),
        ];
        return (all, said);
    }
    let scales: Vec<f32> = match how {
        Coded::Fp8Rows => x.chunks(cols).map(|r| largest(r) / 448.0).collect(),
        Coded::Fp8Shards => vec![all / 448.0],
        _ => vec![largest(x) / 448.0],
    };
    let scale = |i: usize| scales[(i / cols).min(scales.len() - 1)];
    let codes: Vec<u8> = (x.iter().enumerate())
        .map(|(i, x)| fp8::f32_to_e4m3(x / scale(i)))
        .collect();
    let said = (codes.iter().enumerate())
        .map(|(i, &c)| fp8::e4m3_to_f32(c) * scale(i))
        .collect();
    let mut out = vec![(named("weight"), "F8_E4M3", vec![rows, cols], codes)];
    match how {
        Coded::Fp8Rows => {
            out.push((named("weight_scale"), "F32", vec![rows, 1], bytes(&scales)));
        }
        Coded::Fp8Shards => {}
        _ => out.push((named("weight_scale"), "F32", vec![], bytes(&scales))),
    }
    (out, said)
}

impl Made {
    fn add(&mut self, op: &str, ins: Vec<Json>, more: Json) -> Json {
        let out = format!("v{}", self.parts.len());
        let mut p = json!({"op": op, "in": ins, "out": out, "flat": true});
        for (k, v) in more.as_object().unwrap() {
            p[k] = v.clone();
        }
        self.parts.push(p);
        json!({"v": out})
    }

    fn weight(&mut self, shape: &[usize]) -> Json {
        self.shapes.push(shape.to_vec());
        json!({"w": self.shapes.len() - 1})
    }

    fn linear(&mut self, x: &Json, from: usize, to: usize) -> Json {
        let w = self.weight(&[to, from]);
        self.add("linear", vec![x.clone(), w], json!({}))
    }

    /// Attention of `heads` over `stored` of 8 numbers, turned as `pairs` say.
    fn attention(
        &mut self,
        x: &Json,
        heads: usize,
        stored: usize,
        pairs: &str,
        sees: &str,
    ) -> Json {
        let name = format!("f{}", self.numbers.len());
        // Below zero: the pair turns the other way round.
        let f = json!({"shape": [4], "values": [1.0, -0.5, 0.1, 0.01]});
        self.numbers.insert(name.clone(), f);
        let turn = json!({"width": 8, "dims": 8, "pairs": pairs, "offset": 0, "every": 1,
                          "freq": [{"freq": name, "from": 0}], "scale": 1.0});
        let q = self.linear(x, E, heads * 8);
        let q = self.add("rotate", vec![q], turn.clone());
        let k = self.linear(x, E, stored * 8);
        let k = self.add("rotate", vec![k], turn);
        let v = self.linear(x, E, stored * 8);
        let how = json!({"n": heads, "stored": stored, "scale": 0.35, "sees": sees});
        let a = self.add("attention", vec![q, k, v], how);
        self.linear(&a, heads * 8, E)
    }

    /// Numbers of the form's own.
    fn table(&mut self, shape: &[usize], values: Vec<f32>) -> Json {
        let name = format!("t{}", self.numbers.len());
        self.numbers
            .insert(name.clone(), json!({"shape": shape, "values": values}));
        json!({"c": name})
    }

    /// Numbers made from others at load.
    fn fold(&mut self, op: &str, ins: Vec<Json>, shape: &[usize]) -> Json {
        self.folds
            .push(json!({"op": op, "in": ins, "shape": shape}));
        json!({"f": self.folds.len() - 1})
    }

    /// Any numbers of `f`, as the loader makes them.
    fn fixed(&self, f: &Form, n: Num) -> Vec<f32> {
        match n {
            Num::Weight(w) => self.values(w),
            Num::Table(i) => f.tables[i].1.clone(),
            Num::Fold(i) => {
                let one = |a: &Arg| match a {
                    Arg::One(x) => (vec![], vec![*x]),
                    Arg::Num(n, shape) => (shape.clone(), self.fixed(f, *n)),
                };
                let args: Vec<_> = f.folds[i].args.iter().map(one).collect();
                folds::compute(&f.folds[i].op, &args, &f.folds[i].shape)
            }
        }
    }

    fn sum(&mut self, a: &Json, b: &Json) -> Json {
        self.add("add", vec![a.clone(), b.clone()], json!({}))
    }

    pub fn form(&self, logits: &Json) -> Json {
        json!({"format": 1, "config": {"model_type": "never seen"}, "context": 64, "limit": null,
               "logits": logits, "parts": self.parts, "states": [], "loops": [],
               "folds": self.folds, "numbers": self.numbers})
    }

    /// Coded weight `w`: its tensors, where they are in it, and the numbers they say.
    fn stored(&self, w: usize) -> Option<(Vec<Stored>, Json, Vec<f32>)> {
        let &(how, each) = self.coded.get(&w)?;
        let shape = &self.shapes[w];
        let (rows, cols) = (shape[shape.len() - 2], shape[shape.len() - 1]);
        let x = self.plain_values(w);
        let all = x.iter().fold(0f32, |m, x| m.max(x.abs()));
        if let Some(&(r, c)) = self.inside.get(&w) {
            let (all_rows, wide) = (rows + 2 * r, cols + 2 * c);
            let is_in = |i: usize| {
                let (row, col) = (i / wide, i % wide);
                ((r..r + rows).contains(&row) && (c..c + cols).contains(&col))
                    .then(|| (row - r) * cols + col - c)
            };
            let big: Vec<f32> = (0..all_rows * wide)
                .map(|i| is_in(i).map_or((i * 31 % 97) as f32 / 97.0 - 0.5, |at| x[at]))
                .collect();
            let (tensors, y) = code(how, &format!("t{w}.p0"), &big, wide, all);
            let said = (0..big.len()).filter(|i| is_in(*i).is_some()).map(|i| y[i]);
            let place = json!([
                "take",
                1,
                [[c, c + cols]],
                ["take", 0, [[r, r + rows]], format!("t{w}.p0.weight")]
            ]);
            return Some((tensors, place, said.collect()));
        }
        let (mut tensors, mut said) = (Vec::new(), Vec::new());
        for (i, x) in x.chunks(each * cols).enumerate() {
            let name = format!("t{w}.p{i}");
            // Every tensor larger than the one before it: each has another scale.
            let by = if how == Coded::Fp8Shards {
                1.0
            } else {
                1.0 + i as f32 / 4.0
            };
            let x: Vec<f32> = x.iter().map(|x| x * by).collect();
            let (t, y) = code(how, &name, &x, cols, all);
            tensors.extend(t);
            said.extend(y);
        }
        if how == Coded::Fp8Shards {
            let scale = bytes(&[all / 448.0]);
            tensors.push((format!("t{w}.weight_scale"), "F32", vec![1], scale));
        }
        let parts = rows / each;
        let name = |i: usize| json!(format!("t{w}.p{i}.weight"));
        let list = |how: &str, dim: usize, of: Vec<Json>| {
            let mut all = vec![json!(how), json!(dim)];
            all.extend(of);
            Json::Array(all)
        };
        let place = match shape[..] {
            [n, _, _] => {
                let stack =
                    |p: usize| list("stack", 0, (0..n).map(|e| name(e * parts + p)).collect());
                match parts {
                    1 => stack(0),
                    _ => list("cat", 1, (0..parts).map(stack).collect()),
                }
            }
            _ if parts == 1 => name(0),
            _ => list("cat", 0, (0..parts).map(name).collect()),
        };
        Some((tensors, place, said))
    }

    fn values(&self, w: usize) -> Vec<f32> {
        match self.stored(w) {
            Some((_, _, said)) => said,
            None => self.plain_values(w),
        }
    }

    fn plain_values(&self, w: usize) -> Vec<f32> {
        let n = self.shapes[w].iter().product::<usize>();
        if let Some(below) = self.whole.get(&w) {
            // In a row of the table every one is another.
            let row = *self.shapes[w].last().unwrap();
            return (0..n)
                .map(|i| ((i / row * 3 + i % row * 2) % below) as f32)
                .collect();
        }
        let at = |i: usize| ((i * 7919 + w * 104_729 + 13) % 1009) as f32 / 1009.0 - 0.5;
        (0..n).map(at).collect()
    }

    /// The checkpoint and the importer's two files.
    fn write(&self, dir: &Path, form: &Json) {
        let (mut head, mut data) = (serde_json::Map::new(), Vec::new());
        let mut places = serde_json::Map::new();
        let mut add = |(name, ty, shape, bytes): Stored, data: &mut Vec<u8>| {
            let from = data.len();
            data.extend(bytes);
            let t = json!({"dtype": ty, "shape": shape, "data_offsets": [from, data.len()]});
            head.insert(name, t);
        };
        for (w, shape) in self.shapes.iter().enumerate() {
            if let Some((tensors, place, _)) = self.stored(w) {
                for t in tensors {
                    if !self.gone.contains(&t.0) {
                        add(t, &mut data);
                    }
                }
                places.insert(w.to_string(), json!({"from": place, "shape": shape}));
                continue;
            }
            let whole = self.whole.contains_key(&w);
            let x = self.values(w);
            let numbers = match whole {
                true => x.iter().flat_map(|&x| (x as i64).to_le_bytes()).collect(),
                false => bytes(&x),
            };
            let ty = if whole { "I64" } else { "F32" };
            let t = (format!("t{w}"), ty, shape.clone(), numbers);
            add(t, &mut data);
            places.insert(
                w.to_string(),
                json!({"from": format!("t{w}"), "shape": shape}),
            );
        }
        for t in &self.more {
            add(t.clone(), &mut data);
        }
        let head = Json::Object(head).to_string();
        let mut file = (head.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(head.as_bytes());
        file.extend(data);
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
        let vocab: serde_json::Map<String, Json> = (0..V)
            .map(|i| (((b'a' + i as u8) as char).to_string(), json!(i)))
            .collect();
        for (name, j) in [
            ("config.json", &form["config"]),
            ("form.json", form),
            ("where.json", &json!({"weights": places})),
            (
                "tokenizer.json",
                &json!({"model": {"type": "BPE", "vocab": vocab, "merges": []},
                        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false}}),
            ),
            (
                "tokens.json",
                &json!({"checks": [{"text": "ba", "ids": [1, 0]}]}),
            ),
        ] {
            std::fs::write(dir.join(name), j.to_string()).unwrap();
        }
    }
}

/// Every kind of part: two norms, both rotations, a window, shared keys, a gate cut out of a
/// wider row, fixed weights and numbers, and one layer whose attention and matrices read the
/// same row.
fn every_part() -> (Made, Json) {
    let mut m = Made::default();
    let t = m.add("tokens", vec![], json!({}));
    let w = m.weight(&[V, E]);
    let mut x = m.add("embedding", vec![w, t], json!({}));
    x = m.add("mul", vec![x, json!(2.0)], json!({}));

    let n = m.add(
        "rms_norm",
        vec![x.clone()],
        json!({"width": E, "eps": 1e-5}),
    );
    let w = m.weight(&[E]);
    let n = m.add("mul", vec![n, w], json!({"width": E}));
    let a = m.attention(&n, 4, 2, "half", "all");
    x = m.sum(&x, &a);
    let both = m.linear(&x, E, 48);
    let up = m.add("cut", vec![both.clone()], json!({"a": 0, "b": 24}));
    let gate = m.add("cut", vec![both], json!({"a": 24, "b": 48}));
    let gate = m.add("silu", vec![gate], json!({}));
    let y = m.add("mul", vec![up, gate], json!({}));
    let y = m.linear(&y, 24, E);
    x = m.sum(&x, &y);

    let n = m.add(
        "layer_norm",
        vec![x.clone()],
        json!({"width": 8, "eps": 1e-3}),
    );
    let w = m.weight(&[8]);
    let n = m.add("add", vec![n, w], json!({"width": 8}));
    let a = m.attention(&n, 2, 2, "next", "last 5");
    let y = m.linear(&n, E, 20);
    let y = m.add("gelu", vec![y], json!({"kw": {"approximate": "tanh"}}));
    let y = m.linear(&y, 20, E);
    let y = m.add("sub", vec![y, json!(0.25)], json!({}));
    let y = m.add("sub", vec![a, y], json!({}));
    x = m.sum(&x, &y);

    let l = m.linear(&x, E, V);
    let l = m.add("mul", vec![l, json!(0.5)], json!({}));
    let form = m.form(&l);
    (m, form)
}

/// Rows turned by frequencies that are made of a weight at load: 0.3 e^w, 0.2 at least. In the
/// second layer a part of each row turns, by the next weight's.
fn trained_turns() -> (Made, Json) {
    let mut m = Made::default();
    let t = m.add("tokens", vec![], json!({}));
    let w = m.weight(&[V, E]);
    let mut x = m.add("embedding", vec![w, t], json!({}));
    for (dims, pairs, offset) in [(8, "half", 0), (4, "next", 3)] {
        let w = m.weight(&[dims / 2]);
        let f = m.fold("exp", vec![w], &[dims / 2]);
        let f = m.fold("mul", vec![f, json!(0.3)], &[dims / 2]);
        let f = m.fold("clamp", vec![f, json!(0.2)], &[dims / 2]);
        let turn = json!({"width": 8, "dims": dims, "pairs": pairs, "offset": offset, "every": 1,
                          "freq": [], "scale": 1.0});
        let q = m.linear(&x, E, 32);
        let q = m.add("rotate", vec![q, f.clone()], turn.clone());
        let k = m.linear(&x, E, 16);
        let k = m.add("rotate", vec![k, f], turn);
        let v = m.linear(&x, E, 16);
        let how = json!({"n": 4, "stored": 2, "scale": 0.35, "sees": "all"});
        let a = m.add("attention", vec![q, k, v], how);
        let y = m.linear(&a, 32, E);
        x = m.sum(&x, &y);
    }
    let l = m.linear(&x, E, V);
    let form = m.form(&l);
    (m, form)
}

/// The parts the others don't have: positions from a table, a second token table, experts, rows
/// in blocks, a choice among them, numbers made at load; attention with a sink, with slopes, with
/// a choice of tokens and with narrower values; values that skip a layer, a cache two layers
/// read, and logits with numbers of their own.
fn more_parts() -> (Made, Json) {
    let mut m = Made::default();
    let t = m.add("tokens", vec![], json!({}));
    let w = m.weight(&[V, E]);
    let start = m.add("embedding", vec![w, t.clone()], json!({}));
    let w = m.weight(&[70, E]);
    let p = m.add("positions", vec![w], json!({"offset": 2}));
    let mut x = m.sum(&start, &p);
    // A sink, and values half as wide as the keys; a part of each head turns, longer than it was.
    let q = m.linear(&x, E, 32);
    let k = m.linear(&x, E, 16);
    let f = m.table(&[2], vec![1.0, 0.1]);
    let turn = json!({"width": 8, "dims": 4, "pairs": "half", "offset": 0, "every": 1,
        "freq": [{"freq": f["c"], "from": 0}, {"freq": f["c"], "from": 50}], "scale": 1.5});
    let q = m.add("rotate", vec![q], turn.clone());
    let k = m.add("rotate", vec![k], turn);
    let v = m.linear(&x, E, 8);
    let sink = m.weight(&[4]);
    let how = json!({"n": 4, "stored": 2, "scale": 0.3, "sees": "last 6", "sink": 3});
    let a = m.add(
        "attention",
        vec![q.clone(), k.clone(), v.clone(), sink],
        how,
    );
    let a = m.linear(&a, 16, E);
    x = m.sum(&x, &a);
    // Experts: the two best of four, their shares, a third number from a table by expert.
    let s = m.linear(&x, E, 4);
    let ids = m.add("top", vec![s.clone()], json!({"n": 2}));
    let s = m.add("only", vec![s, ids.clone()], json!({"width": 1}));
    let s = m.add("softmax", vec![s], json!({"width": 4}));
    let s = m.add("take", vec![s, ids.clone()], json!({}));
    let w = m.weight(&[4]);
    let by = m.add("take", vec![w, ids.clone()], json!({"width": 1}));
    let s = m.add("mul", vec![s, by], json!({}));
    let w = m.weight(&[4, 20, E]);
    let y = m.add(
        "expert_linear",
        vec![x.clone(), w, ids.clone()],
        json!({"n": 2}),
    );
    let up = m.add(
        "cut",
        vec![y.clone()],
        json!({"a": 0, "b": 10, "width": 20}),
    );
    let gate = m.add("cut", vec![y], json!({"a": 10, "b": 20, "width": 20}));
    let gate = m.add("softplus", vec![gate], json!({}));
    let y = m.add("mul", vec![up, gate], json!({}));
    let w = m.weight(&[4, 10, E]);
    let turned = json!({"n": 2, "turned": true});
    let y = m.add("expert_linear", vec![y, w, ids], turned);
    let y = m.add("mul", vec![y, s], json!({"stand": E}));
    let y = m.add("fold", vec![y], json!({"n": 2}));
    let y = m.add("clamp", vec![y], json!({"args": [-0.4, null]}));
    x = m.sum(&x, &y);
    // The first layer's keys and values again, and both layers' sums across.
    let how = json!({"n": 4, "stored": 2, "scale": 0.3, "sees": "last 6"});
    let b = m.add("attention", vec![q, k, v], how);
    let b = m.linear(&b, 16, E);
    let y = m.sum(&x, &b);
    // Slopes; blocks turned, joined and repeated; numbers made of weights.
    let q = m.linear(&y, E, 16);
    let k = m.linear(&a, E, 4);
    let k = m.add("repeat", vec![k], json!({"n": 2}));
    let v = m.linear(&y, E, 8);
    let v = m.add("turn", vec![v], json!({"a": 2, "b": 2, "d": 2}));
    let how =
        json!({"n": 4, "stored": 2, "scale": 0.5, "sees": "all", "slope": [0.5, 0.25, 0.1, 0.0]});
    let c = m.add("attention", vec![q, k, v], how);
    let (one, two) = (m.weight(&[4]), m.weight(&[4]));
    let r = m.fold("mul", vec![one, two], &[4]);
    let r = m.fold("sum", vec![r, json!([-1])], &[]);
    let r = m.fold("exp", vec![r], &[]);
    let r = m.fold("neg", vec![r], &[]);
    let r = m.fold("abs", vec![r], &[]);
    let r = m.fold("add", vec![r, json!(-0.2)], &[]);
    let c = m.add("mul", vec![c, r], json!({"width": 16, "stand": 16}));
    let half = m.add("cut", vec![c.clone()], json!({"a": 0, "b": 8}));
    let other = m.add("cut", vec![c], json!({"a": 8, "b": 16}));
    let c = m.add("join", vec![other, half], json!({"widths": [2, 2]}));
    let again = m.weight(&[V, E]);
    let again = m.add("embedding", vec![again, t], json!({}));
    let y = m.sum(&y, &c);
    let y = m.sum(&y, &again);
    // A choice of three tokens by keys of ten numbers, a sink per token, the scores' mass.
    let q = m.linear(&y, E, 16);
    let k = m.linear(&y, E, 8);
    let v = m.linear(&y, E, 8);
    let sink = m.linear(&y, E, 2);
    let (cq, ck, cw) = (m.linear(&y, E, 30), m.linear(&y, E, 10), m.linear(&y, E, 3));
    let how = json!({"n": 2, "stored": 1, "scale": 0.4, "sees": "all", "sink": 3,
        "choose": {"q": 4, "k": 5, "weight": 6, "heads": 3, "scale": 0.7, "largest": 3}});
    let d = m.add("attention", vec![q, k, v, sink, cq, ck, cw], how);
    let mass = m.add("score_mass", vec![d.clone()], json!({}));
    let low = m.add("sum", vec![mass], json!({"width": 2}));
    let low = m.add("sigmoid", vec![low], json!({}));
    let d = m.add("mul", vec![d, low], json!({"stand": 16}));
    let size = m.add("abs", vec![d.clone()], json!({}));
    let size = m.add("add", vec![size, json!(1.0)], json!({}));
    let size = m.add("sqrt", vec![size], json!({}));
    let d = m.add("div", vec![d, size], json!({}));
    let far = m.linear(&y, E, 16);
    let far = m.add("softmax", vec![far], json!({"width": 16}));
    let kept = m.add("drop", vec![d.clone(), far], json!({"above": 0.08}));
    let kept = m.add("exp", vec![kept], json!({}));
    let y = m.sum(&y, &d);
    let y = m.sum(&y, &kept);
    let y = m.sum(&y, &x);
    let l = m.linear(&y, E, V);
    let w = m.weight(&[V]);
    let l = m.add("add", vec![l, w], json!({"width": V}));
    let form = m.form(&l);
    (m, form)
}

/// One row after another in plain loops, no graph, cache or batch: `out[p]` from the rows before.
struct Plain<'f> {
    f: &'f Form,
    m: &'f Made,
    made: Vec<Vec<Vec<f32>>>,
    /// Per attention part and token, each head's scores.
    scores: HashMap<usize, Vec<Vec<Vec<f32>>>>,
    /// What a part has carried to the next token.
    carried: HashMap<usize, Vec<f32>>,
}

/// What parts carry from token to token: every shape with a kernel of its own, and those without.
fn carrying_parts() -> (Made, Json) {
    let mut m = Made::default();
    let ids = m.add("tokens", vec![], json!({}));
    let table = m.weight(&[V, E]);
    let mut x = m.add("embedding", vec![table, ids], json!({}));
    let norm = json!({"width": E, "eps": 1e-6});
    for n in [3, 2, 7] {
        let w = m.weight(&[E, 1, n]);
        let y = m.add("short_conv", vec![x.clone(), w], json!({"n": n}));
        let y = m.add("rms_norm", vec![y], norm.clone());
        x = m.sum(&x, &y);
    }
    let y = m.add("recent", vec![x.clone()], json!({"n": 4}));
    let y = m.linear(&y, 4 * E, E);
    for (w, turned) in [([4, 6, 4], false), ([4, 6, 4], true)] {
        let w = m.weight(&w);
        let from = if turned {
            m.linear(&y, E, 24)
        } else {
            y.clone()
        };
        let z = m.add(
            "block_linear",
            vec![from, w],
            json!({"n": 4, "turned": turned}),
        );
        let z = if turned { z } else { m.linear(&z, 24, E) };
        x = m.sum(&x, &z);
    }
    // Heads, width, depth, groups; whether a softplus makes the time; rates per depth as well.
    for (heads, width, depth, groups, plus, deep) in [
        (128, 1, 16, 1, true, true),
        (4, 16, 96, 2, true, false),
        (4, 3, 5, 2, false, true),
        (2, 8, 3, 1, false, false),
    ] {
        let h = m.add("rms_norm", vec![x.clone()], norm.clone());
        let u = m.linear(&h, E, heads * width);
        let t = m.linear(&h, E, heads);
        let t = m.add(if plus { "softplus" } else { "exp" }, vec![t], json!({}));
        let (b, c) = (
            m.linear(&h, E, groups * depth),
            m.linear(&h, E, groups * depth),
        );
        let rates = if deep {
            vec![heads, depth]
        } else {
            vec![heads]
        };
        let w = m.weight(&rates);
        let r = m.fold("exp", vec![w], &rates);
        let r = m.fold("neg", vec![r], &rates);
        let how = json!({"heads": heads, "width": width, "depth": depth, "groups": groups,
                         "timed": true, "rate": 4});
        let y = m.add("scan", vec![u, t, b, c, r], how);
        let y = m.linear(&y, heads * width, E);
        x = m.sum(&x, &y);
    }
    // The decay itself: a value, then the form's own numbers.
    let a = m.linear(&x, E, E);
    let a = m.add("sigmoid", vec![a], json!({}));
    let one = json!({"heads": E, "width": 1, "depth": 1, "groups": 1});
    let y = m.add("scan", vec![x.clone(), a], one);
    let y = m.add("rms_norm", vec![y], norm.clone());
    let a = m.table(&[2, 1], vec![0.9, 0.5]);
    let (b, c) = (m.linear(&x, E, 6), m.linear(&x, E, 6));
    let how = json!({"heads": 2, "width": 8, "depth": 3, "groups": 2});
    let y = m.add("scan", vec![y, a, b, c], how);
    x = m.sum(&x, &y);
    // Keys and values as wide as a kernel, and values wider than any over narrow keys.
    for (heads, keys, width, wide) in [(2, 16, 16, false), (2, 12, 40, true), (1, 20, 7, false)] {
        let h = m.add("rms_norm", vec![x.clone()], norm.clone());
        let mut rows = Vec::new();
        for n in [keys, keys] {
            let r = m.linear(&h, E, heads * n);
            rows.push(m.add("softmax", vec![r], json!({"width": n})));
        }
        rows.push(m.linear(&h, E, heads * width));
        let b = m.linear(&h, E, heads);
        rows.push(m.add("sigmoid", vec![b], json!({})));
        let g = m.linear(&h, E, if wide { heads * keys } else { heads });
        let g = m.add("softplus", vec![g], json!({}));
        rows.push(m.add("mul", vec![g, json!(-1.0)], json!({})));
        let how = json!({"heads": heads, "keys": keys, "width": width, "scale": 2.0, "wide": wide});
        let y = m.add("delta", rows, how);
        let y = m.linear(&y, heads * width, E);
        x = m.sum(&x, &y);
    }
    let h = m.add("rms_norm", vec![x.clone()], norm.clone());
    let a = m.attention(&h, 2, 1, "half", "all");
    x = m.sum(&x, &a);
    let x = m.add("rms_norm", vec![x], norm);
    let l = m.linear(&x, E, V);
    let form = m.form(&l);
    (m, form)
}

/// Attention over groups of tokens: that chooses among them, with the unfinished one and without,
/// with a second list of them behind a window, whole and chosen from; beside a layer of the same
/// window alone. Rows by a hash of the last tokens and by a table of places, tables times each
/// other, a convolution over tokens apart.
fn grouped_parts() -> (Made, Json) {
    let mut m = Made::default();
    let ids = m.add("tokens", vec![], json!({}));
    let table = m.weight(&[V, E]);
    let mut x = m.add("embedding", vec![table, ids.clone()], json!({}));
    let norm = json!({"width": E, "eps": 1e-6});
    let big = 4_295_158_889_763_781_i64;
    let h = m.add(
        "hash",
        vec![ids.clone()],
        json!({"n": 3, "times": [[big, big * 3 + 1, 0], [big + 2, 77, big * 5]], "mod": [11, 13],
               "plus": [0, 11], "end": 4}),
    );
    let rows = m.weight(&[24, 8]);
    let y = m.add("take", vec![rows, h], json!({"width": 8}));
    let y = m.add("sign", vec![y], json!({}));
    let up = m.add("step", vec![y.clone()], json!({}));
    let up = m.add("expm1", vec![up], json!({}));
    let y = m.sum(&y, &up);
    let w = m.weight(&[E, 1, 4]);
    let y = m.add("short_conv", vec![y, w], json!({"n": 4, "step": 3}));
    x = m.sum(&x, &y);
    let y = m.add(
        "tables",
        vec![x.clone(), x.clone()],
        json!({"a": 4, "m": 4, "b": 4}),
    );
    x = m.sum(&x, &y);
    // Two of five matrices, by the token.
    let w = m.weight(&[V, 2]);
    m.whole.insert(m.shapes.len() - 1, 5);
    let at = m.add("places", vec![w, ids], json!({}));
    let all = m.linear(&x, E, 5);
    let share = m.add("take", vec![all, at.clone()], json!({}));
    let w = m.weight(&[5, E, E]);
    let y = m.add("expert_linear", vec![x.clone(), w, at], json!({"n": 2}));
    let y = m.add("mul", vec![y, share], json!({"stand": E}));
    let y = m.add("fold", vec![y], json!({"n": 2}));
    x = m.sum(&x, &y);
    m.numbers.insert(
        "apart".into(),
        json!({"shape": [4], "values": [1.0, 0.5, 0.1, 0.01]}),
    );
    for (window, sink, also, choose) in [
        (0, false, None, Some((4, 1, true))),
        (4, true, Some(4), Some((4, 2, false))),
        (4, false, None, None),
        (4, true, Some(8), None),
        // Longer than the text, and than a block of the cache.
        (4, true, Some(100), None),
        (0, true, None, Some((100, 2, false))),
        (0, false, None, Some((3, 2, true))),
        (0, false, None, Some((4, 2, false))),
    ] {
        let h = m.add("rms_norm", vec![x.clone()], norm.clone());
        let q = m.linear(&h, E, 32);
        let k = m.linear(&h, E, 16);
        let v = m.linear(&h, E, 16);
        // Of the last tokens' rows the mean, turned at the group's first one.
        let mean = |m: &mut Made, n: usize, to: usize| {
            let r = m.linear(&h, E, to);
            let r = m.add("recent", vec![r], json!({"n": n}));
            let r = m.add("sum", vec![r], json!({"width": n}));
            let turn = json!({"width": 8, "dims": 8, "pairs": "half", "every": 1, "scale": 1.0,
                              "offset": 1 - n as i64, "freq": [{"freq": "apart", "from": 0}]});
            m.add("rotate", vec![r], turn)
        };
        let sees = match window {
            0 => "all".to_string(),
            n => format!("last {n}"),
        };
        let mut how = json!({"n": 4, "stored": 2, "scale": 0.35, "sees": sees});
        let mut ins = vec![q, k, v];
        if sink {
            how["sink"] = json!(3);
            ins.push(m.table(&[4], vec![0.3, -0.2, 0.0, 1.0]));
        }
        if let Some((every, largest, rest)) = choose {
            how["choose"] = json!({"q": ins.len(), "k": ins.len() + 1, "heads": 6, "scale": 0.5,
                                   "largest": largest, "every": every, "rest": rest});
            ins.push(m.linear(&h, E, 48));
            ins.push(mean(&mut m, every, 8));
            if also.is_some() {
                how["choose"]["list"] = json!(1);
                how["choose"]["weight"] = json!(ins.len());
                let w = m.linear(&h, E, 6);
                ins.push(m.add("exp", vec![w], json!({})));
            }
        }
        if let Some(every) = also {
            let at = ins.len();
            how["also"] = json!([{"k": at, "v": at + 1, "every": every, "sees": "all"}]);
            let row = mean(&mut m, every, 16);
            ins.extend([row.clone(), row]);
        }
        let y = m.add("attention", ins, how);
        let y = m.linear(&y, 32, E);
        x = m.sum(&x, &y);
    }
    let x = m.add("rms_norm", vec![x], norm);
    let l = m.linear(&x, E, V);
    let form = m.form(&l);
    (m, form)
}

/// No attention and no sums, a short convolution alone; the first token another row than the rest.
fn no_attention() -> (Made, Json) {
    let mut m = Made::default();
    let ids = m.add("tokens", vec![], json!({}));
    let table = m.weight(&[V, E]);
    let mut x = m.add("embedding", vec![table, ids], json!({}));
    for _ in 0..2 {
        let w = m.weight(&[E, 1, 4]);
        let y = m.add("short_conv", vec![x.clone(), w], json!({"n": 4}));
        let t = m.table(&[2, 1], vec![0.25, 1.5]);
        let t = m.add("positions", vec![t], json!({"offset": 0, "held": true}));
        let y = m.add("mul", vec![y, t], json!({"stand": E}));
        let z = m.add("sigmoid", vec![y], json!({}));
        let z = m.add("reciprocal", vec![z], json!({}));
        let z = m.add("log", vec![z], json!({}));
        x = m.sum(&x, &z);
    }
    let l = m.linear(&x, E, V);
    let form = m.form(&l);
    (m, form)
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Where the `n` largest numbers are, the largest first.
fn largest(x: &[f32], n: usize) -> Vec<usize> {
    let mut at: Vec<usize> = (0..x.len()).collect();
    at.sort_by(|&a, &b| x[b].total_cmp(&x[a]));
    at.truncate(n);
    at
}

fn shares(x: &[f32]) -> Vec<f32> {
    let e: Vec<f32> = x.iter().map(|x| x.exp()).collect();
    e.iter().map(|x| x / e.iter().sum::<f32>()).collect()
}

fn one(f: Act, x: f32) -> f32 {
    match f {
        Act::Silu => x / (1.0 + (-x).exp()),
        Act::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        Act::GeluTanh => {
            let c = (2.0 / std::f32::consts::PI).sqrt();
            0.5 * x * (1.0 + (c * (x + 0.044715 * x.powi(3))).tanh())
        }
        Act::Softplus => x.exp().ln_1p(),
        Act::Exp => x.exp(),
        Act::Sqrt => x.sqrt(),
        Act::Abs => x.abs(),
        Act::Sign => x.signum(),
        Act::Step => f32::from(x > 0.0),
        Act::Expm1 => x.exp_m1(),
        Act::Log => x.ln(),
        Act::Over => 1.0 / x,
        _ => panic!("{f:?} is not in this test"),
    }
}

fn both(how: Two, a: f32, b: f32) -> f32 {
    match how {
        Two::Mul => a * b,
        Two::Add => a + b,
        Two::Sub => a - b,
        Two::Div => a / b,
    }
}

/// As the KV cache keeps numbers; a product with such on the CPU rounds its other side as well.
fn half(x: &[f32]) -> Vec<f32> {
    let mut x = x.to_vec();
    crate::test_threads::round_pool_f16(&mut x);
    x
}

impl Plain<'_> {
    fn attention(&mut self, at: usize, a: &Attention, p: usize) -> Vec<f32> {
        let f = self.f;
        let of = |x: Val, p: usize| &self.made[x][p];
        let head = |x: Val, p: usize, n: usize, h: usize| {
            let d = f.size[x] / n;
            half(&of(x, p)[h * d..(h + 1) * d])
        };
        let sees = |j: usize| j <= p && (a.window == 0 || j + a.window > p);
        // The last tokens of the groups that are full.
        let full = |every: usize| (0..=p).filter(move |j| j % every == every - 1);
        let chosen = a.choose.as_ref().map(|c| {
            let score = |j: usize| -> f32 {
                let one = |h: usize| {
                    let w = c.weight.map_or(1.0, |w| of(w, p)[h]);
                    w * (c.scale * dot(&head(c.q, p, c.heads, h), &half(of(c.k, j)))).max(0.0)
                };
                (0..c.heads).map(one).sum()
            };
            let there: Vec<usize> = full(c.every).collect();
            let best: Vec<f32> = there.iter().map(|&j| score(j)).collect();
            // No group left out by a tie.
            let mut sorted = best.clone();
            sorted.sort_by(|a, b| b.total_cmp(a));
            assert!(sorted.len() <= c.largest || sorted[c.largest - 1] > sorted[c.largest]);
            let best = largest(&best, c.largest).into_iter().map(|i| there[i]);
            best.collect::<Vec<usize>>()
        });
        let among = |j: usize| {
            let Some(c) = a.choose.as_ref().filter(|c| !c.listed) else {
                return true;
            };
            let end = j / c.every * c.every + c.every - 1;
            chosen.as_ref().unwrap().contains(&end) || c.rest && end > p
        };
        let entries: Vec<usize> = a.also.as_ref().map_or(vec![], |l| {
            let listed = a.choose.as_ref().is_some_and(|c| c.listed);
            let picked = |j: &usize| !listed || chosen.as_ref().unwrap().contains(j);
            full(l.every).filter(picked).collect()
        });
        let slope = a.slope.map(|n| self.m.fixed(f, n));
        let (mut out, mut scores) = (Vec::new(), Vec::new());
        for h in 0..a.heads {
            let s = h / (a.heads / a.stored);
            // Keys, values and the token they are at.
            let first = (0..=p).filter(|&j| sees(j) && among(j));
            let mut seen: Vec<(Val, Val, usize)> = first.map(|j| (a.k, a.v, j)).collect();
            seen.extend(
                a.also
                    .iter()
                    .flat_map(|l| entries.iter().map(|&j| (l.k, l.v, j))),
            );
            let mut x: Vec<f32> = (seen.iter())
                .map(|&(k, _, j)| {
                    let near = a.scale * dot(&head(a.q, p, a.heads, h), &head(k, j, a.stored, s));
                    near - slope.as_ref().map_or(0.0, |s| s[h] * (p - j) as f32)
                })
                .collect();
            scores.push(x.clone());
            match a.sink {
                Some(Sink::Fixed(n)) => x.push(self.m.fixed(f, n)[h]),
                Some(Sink::Row(r)) => x.push(of(r, p)[h]),
                None => {}
            }
            let share = half(&shares(&x));
            out.extend((0..f.size[a.v] / a.stored).map(|i| {
                let one =
                    |(&(_, v, j), n): (&(Val, Val, usize), &f32)| n * head(v, j, a.stored, s)[i];
                seen.iter().zip(&share).map(one).sum::<f32>()
            }));
        }
        self.scores.entry(at).or_default().push(scores);
        out
    }

    /// Part `at` for the token `id` at position `p`.
    fn part(&mut self, at: usize, p: usize, id: usize) -> Vec<f32> {
        let (f, m) = (self.f, self.m);
        let op = &f.ops[at];
        if let Op::Attention(a) = op {
            return self.attention(at, a, p);
        }
        let of = |v: Val| &self.made[v][p][..];
        let before = |x: Val, i: usize, back: usize| match p.checked_sub(back) {
            Some(p) => self.made[x][p][i],
            None => 0.0,
        };
        let carried = self.carried.get(&at);
        let each = |x: Val, g: &dyn Fn(usize, f32) -> f32| -> Vec<f32> {
            of(x).iter().enumerate().map(|(i, &x)| g(i, x)).collect()
        };
        let blocks = |x: Val, w: usize, g: &dyn Fn(&[f32]) -> Vec<f32>| -> Vec<f32> {
            of(x).chunks(w).flat_map(g).collect()
        };
        let second = |i: usize, n: usize, fit: Fit| match fit {
            Fit::Tile => i % n,
            Fit::Stand(s) => i / s,
        };
        // A matrix of `t` by a row; `turned`: its rows are the row's numbers.
        let times = |t: &[f32], x: &[f32], turned: bool| -> Vec<f32> {
            let out = t.len() / x.len();
            let at = |o: usize, i: usize| {
                if turned {
                    t[i * out + o]
                } else {
                    t[o * x.len() + i]
                }
            };
            (0..out)
                .map(|o| x.iter().enumerate().map(|(i, x)| x * at(o, i)).sum())
                .collect()
        };
        match *op {
            Op::Tokens => vec![id as f32],
            Op::Embed { w } => m.values(w)[id * f.size[at]..][..f.size[at]].to_vec(),
            Op::Positions { table, last } => {
                let row = last.map_or(p, |l| p.min(l));
                m.fixed(f, table)[row * f.size[at]..][..f.size[at]].to_vec()
            }
            Op::Linear { x, w, turned } => times(&m.values(w), of(x), turned),
            Op::Experts {
                x,
                w,
                ids,
                n,
                turned,
            } => {
                let (t, shape) = (m.values(w), &f.weights[&w]);
                let one = shape[1] * shape[2];
                let din = if turned { shape[1] } else { shape[2] };
                (0..n)
                    .flat_map(|j| {
                        let e = of(ids)[j] as usize;
                        let from = if f.size[x] == din { 0 } else { j * din };
                        times(&t[e * one..(e + 1) * one], &of(x)[from..from + din], turned)
                    })
                    .collect()
            }
            Op::Norm {
                x,
                width,
                eps,
                center,
            } => blocks(x, width, &|b| {
                let n = b.len() as f32;
                let mean = if center {
                    b.iter().sum::<f32>() / n
                } else {
                    0.0
                };
                let var = b.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n;
                b.iter().map(|x| (x - mean) / (var + eps).sqrt()).collect()
            }),
            Op::Rotate {
                x,
                width,
                dims,
                pairs,
                offset,
                freq,
                scale,
            } => blocks(x, width, &|r| {
                let mut out = r.to_vec();
                let freqs = match freq {
                    Turn::Known(i) => f.freqs[i].clone(),
                    Turn::Made(n) => m.fixed(f, n).iter().map(|x| 1.0 / x).collect(),
                };
                for (i, f) in freqs.iter().enumerate() {
                    let (a, c) = match pairs {
                        Pairs::Half => (i, i + dims / 2),
                        Pairs::Next => (2 * i, 2 * i + 1),
                    };
                    let (sin, cos) = ((p as i64 + offset) as f32 * f).sin_cos();
                    out[a] = scale * (r[a] * cos - r[c] * sin);
                    out[c] = scale * (r[c] * cos + r[a] * sin);
                }
                out
            }),
            Op::Fixed { how, x, y, fit } => {
                let t = m.fixed(f, y);
                each(x, &|i, x| both(how, x, t[second(i, t.len(), fit)]))
            }
            Op::Pair { how, a, b, fit } => {
                let y = of(b);
                each(a, &|i, x| both(how, x, y[second(i, y.len(), fit)]))
            }
            Op::Scale { x, by } => each(x, &|_, x| x * by),
            Op::Shift { x, by } => each(x, &|_, x| x + by),
            Op::Clamp { x, min, max } => each(x, &|_, x| x.max(min).min(max)),
            Op::Act(g, x) => each(x, &|_, x| one(g, x)),
            Op::Cut { x, at, to, width } => blocks(x, width, &|b| b[at..to].to_vec()),
            Op::Join(ref xs) => (0..f.size[xs[0].0] / xs[0].1)
                .flat_map(|b| (xs.iter()).flat_map(move |&(x, w)| &of(x)[b * w..(b + 1) * w]))
                .copied()
                .collect(),
            Op::Repeat { x, n } => of(x).repeat(n),
            Op::Turn { x, a, b, d } => (0..b)
                .flat_map(|j| (0..a).flat_map(move |i| (0..d).map(move |k| (i * b + j) * d + k)))
                .map(|i| of(x)[i])
                .collect(),
            Op::Softmax { x, width } => blocks(x, width, &shares),
            Op::Sum { x, width } => blocks(x, width, &|b| vec![b.iter().sum()]),
            Op::Fold { x, n } => {
                let d = f.size[x] / n;
                (0..d)
                    .map(|i| (0..n).map(|b| of(x)[b * d + i]).sum())
                    .collect()
            }
            Op::Top { x, n, width } => blocks(x, width, &|b| {
                largest(b, n).iter().map(|&i| i as f32).collect()
            }),
            Op::Take { x, ids, width } => {
                let n = of(ids).len() / (f.size[x] / width);
                let place = |(i, &at): (usize, &f32)| of(x)[i / n * width + at as usize];
                of(ids).iter().enumerate().map(place).collect()
            }
            Op::Rows { table, ids } => {
                let (t, d) = (m.fixed(f, table), f.size[at] / f.size[ids]);
                (of(ids).iter())
                    .flat_map(|&i| t[i as usize * d..(i as usize + 1) * d].to_vec())
                    .collect()
            }
            Op::Only {
                x,
                ids,
                width,
                others,
                fill,
            } => each(x, &|i, x| {
                let named = of(ids).contains(&((i / width) as f32));
                if named == others { fill } else { x }
            }),
            Op::Drop { x, by, above } => each(x, &|i, x| {
                if of(by)[i] > above {
                    f32::NEG_INFINITY
                } else {
                    x
                }
            }),
            Op::Mass { of } => (self.scores[&of][p].iter())
                .map(|s| s.iter().map(|x| x.exp()).sum::<f32>().ln())
                .collect(),
            Op::Blocks { x, w, n, turned } => {
                let (t, x) = (m.values(w), of(x));
                let (each, from) = (t.len() / n, x.len() / n);
                (0..n)
                    .flat_map(|i| times(&t[i * each..][..each], &x[i * from..][..from], turned))
                    .collect()
            }
            Op::Recent { x, n } => (0..f.size[x])
                .flat_map(|i| (0..n).map(move |b| (i, n - 1 - b)))
                .map(|(i, back)| before(x, i, back))
                .collect(),
            Op::ShortConv { x, w, n, step } => {
                let t = m.values(w);
                let back = |b: usize| (n - 1 - b) * step;
                let one = |i: usize| (0..n).map(|b| t[i * n + b] * before(x, i, back(b))).sum();
                (0..f.size[x]).map(one).collect()
            }
            Op::Tables { a, b, inner } => {
                let (a, b) = (of(a), of(b));
                let cols = b.len() / inner;
                (a.chunks(inner))
                    .flat_map(|r| {
                        let one = move |c| (0..inner).map(|i| r[i] * b[i * cols + c]).sum();
                        (0..cols).map(one)
                    })
                    .collect()
            }
            Op::Listed { w } => {
                let n = f.size[at];
                m.values(w)[id * n..][..n].to_vec()
            }
            Op::Hash(ref h) => {
                let tokens = f.ops.iter().position(|o| *o == Op::Tokens).unwrap();
                let id = |back: usize| p.checked_sub(back).map(|p| self.made[tokens][p][0] as i64);
                let one = |c: usize| {
                    let (mut all, mut over) = (0i64, false);
                    for back in 0..h.n {
                        let t = id(back).unwrap_or(h.end);
                        over |= back > 0 && t == h.end;
                        let t = if over { h.end } else { t };
                        all ^= t.wrapping_mul(h.times[c][back]);
                    }
                    (all.rem_euclid(h.modulo[c]) + h.plus[c]) as f32
                };
                (0..h.times.len()).map(one).collect()
            }
            Op::Scan(ref s) => {
                let time = match s.time {
                    Ok(t) => of(t).to_vec(),
                    Err(n) => m.fixed(f, n),
                };
                let rate = s.rate.map(|r| m.fixed(f, r));
                let mut out = Vec::new();
                let mut next = Vec::new();
                for (lane, &u) in of(s.x).iter().enumerate() {
                    let h = lane / s.width;
                    let g = h / (s.heads / s.groups);
                    let mut y = 0.0;
                    for d in 0..s.depth {
                        let decay = rate.as_ref().map_or(time[h], |r| {
                            (time[h]
                                * r[if r.len() == s.heads {
                                    h
                                } else {
                                    h * s.depth + d
                                }])
                            .exp()
                        });
                        let (b, c) = s.io.map_or((1.0, 1.0), |(b, c)| {
                            (of(b)[g * s.depth + d], of(c)[g * s.depth + d])
                        });
                        let u = if s.timed { u * time[h] } else { u };
                        let was = carried.map_or(0.0, |c| c[next.len()]);
                        next.push(was * decay + u * b);
                        y += next[next.len() - 1] * c;
                    }
                    out.push(y);
                }
                self.carried.insert(at, next);
                out
            }
            Op::Delta(ref d) => {
                let (n, w) = (d.keys, d.width);
                let mut t = carried.map_or(vec![0.0; d.heads * n * w], |c| c.clone());
                let mut out = Vec::new();
                for h in 0..d.heads {
                    let (q, k) = (&of(d.q)[h * n..][..n], &of(d.k)[h * n..][..n]);
                    let t = &mut t[h * n * w..][..n * w];
                    for (i, x) in t.iter_mut().enumerate() {
                        let key = if d.wide { h * n + i / w } else { h };
                        *x *= of(d.decay)[key].exp();
                    }
                    for j in 0..w {
                        let read = |t: &[f32], by: &[f32]| -> f32 {
                            by.iter().enumerate().map(|(i, x)| x * t[i * w + j]).sum()
                        };
                        let miss = of(d.beta)[h] * (of(d.v)[h * w + j] - read(t, k));
                        for i in 0..n {
                            t[i * w + j] += k[i] * miss;
                        }
                        out.push(d.scale * read(t, q));
                    }
                }
                self.carried.insert(at, t);
                out
            }
            Op::Attention(_) => unreachable!("above"),
        }
    }
}

fn plain(f: &Form, m: &Made, ids: &[usize]) -> Vec<Vec<f32>> {
    let mut all = Plain {
        f,
        m,
        made: Vec::new(),
        scores: HashMap::new(),
        carried: HashMap::new(),
    };
    for at in 0..f.ops.len() {
        let rows = ids.iter().enumerate();
        let rows = rows.map(|(p, &id)| all.part(at, p, id)).collect();
        all.made.push(rows);
    }
    all.made.pop().unwrap()
}

/// Where the engine puts weight `name`.
fn at_home(backend: &Backend, name: &str) -> crate::ggml::BufferType {
    match Model::placement(name, false) {
        Placement::Device => backend.buffer_type(),
        Placement::Host => Backend::cpu().unwrap().buffer_type(),
    }
}

/// The model of `form` with `m`'s weights.
fn load(m: &Made, form: &Json, mut backend: Backend) -> (Model, Backend) {
    let dir = tempfile::tempdir().unwrap();
    m.write(dir.path(), form);
    let opts = crate::hf::OpenOptions {
        form: Some(dir.path().into()),
        ..Default::default()
    };
    let gguf = GgufFile::open_with(dir.path(), &opts).unwrap();
    let model = Model::load(&gguf, |t| at_home(&backend, &t.name)).unwrap();
    backend.set_use_ref(true);
    (model, backend)
}

/// The graph's logits for a text at once, and through the cache (9 tokens, then one at a time,
/// past the windows), against the plain computation.
fn check(m: &Made, form: &Json) -> Model {
    check_on(m, form, Backend::cpu().unwrap())
}

fn check_on(m: &Made, form: &Json, backend: Backend) -> Model {
    check_as(m, form, backend, [5e-4, 1e-2, 5e-3])
}

/// Of the largest logit, `limits`: on the CPU, on a GPU, and there for a token at a time.
fn check_as(m: &Made, form: &Json, backend: Backend, limits: [f32; 3]) -> Model {
    let (model, mut backend) = load(m, form, backend);
    let f = read(m, form).unwrap();
    let ids: Vec<u32> = (0..17).map(|i| (i * i + 3) % V as u32).collect();
    let text: Vec<usize> = ids.iter().map(|&i| i as usize).collect();
    let want: Vec<f32> = plain(&f, m, &text).concat();
    // ggml-cuda lets cuBLAS multiply matrices with 10 bits of the 23 (TF32) from a few tokens on.
    let gpu = !backend.buffer_type().is_host();
    let within = |limit: f32, got: &[f32], want: &[f32]| {
        assert_eq!(got.len(), want.len());
        let d = got.iter().zip(want).map(|(a, b)| (a - b).abs());
        let (d, big) = (
            d.fold(0f32, f32::max),
            want.iter().fold(0f32, |m, x| m.max(x.abs())),
        );
        assert!(big > 0.0 && d < limit * big, "{d} of {big}");
    };
    let close = |got: &[f32], want: &[f32]| within(limits[usize::from(gpu)], got, want);
    close(&model.prompt_logits_all(&mut backend, &ids).unwrap(), &want);
    let mut state = model.new_state(backend.buffer_type(), 64).unwrap();
    let (mut alloc, mut got) = (None, Vec::new());
    for step in [&ids[..9]].into_iter().chain(ids[9..].chunks(1)) {
        let l = model.forward(&mut backend, &mut alloc, &mut state, step, true);
        got.extend(l.unwrap());
    }
    close(&got, &want);
    // In other pieces, in the state that text left behind.
    for pieces in [&[1, 2, 5, 3, 6][..], &[4, 13]] {
        state.reset();
        got.clear();
        let mut from = 0;
        for n in pieces {
            let step = &ids[from..from + n];
            let l = model.forward(&mut backend, &mut alloc, &mut state, step, true);
            got.extend(l.unwrap());
            from += n;
        }
        close(&got, &want);
    }
    state.reset();
    got.clear();
    for id in ids.chunks(1) {
        let l = model.forward(&mut backend, &mut alloc, &mut state, id, true);
        got.extend(l.unwrap());
    }
    // Matrices by one row at a time are exact there; the queries it does not round.
    within(if gpu { limits[2] } else { limits[0] }, &got, &want);
    // The last token's row alone, as a server asks for it.
    state.reset();
    let last = model.forward(&mut backend, &mut alloc, &mut state, &ids, false);
    let mut got = want[..want.len() - V].to_vec();
    got.extend(last.unwrap());
    close(&got, &want);
    model
}

#[test]
fn every_part_gives_what_it_says() {
    let (m, form) = every_part();
    let model = check(&m, &form);
    assert_eq!((model.hp.n_layer, model.hp.n_vocab), (2, V as i64));
    assert_eq!((model.hp.kv_dims(0), model.hp.kv_dims(1)), ((8, 2), (8, 2)));
    assert_eq!(model.hp.arch.longest_text(), Some(64));
}

#[test]
fn rows_turn_by_frequencies_made_of_weights() {
    let (m, form) = trained_turns();
    check(&m, &form);
    let f = read(&m, &form).unwrap();
    assert!(f.freqs.is_empty() && f.turns().is_empty());
    // Queries and keys turn by the same numbers, made once.
    assert_eq!(f.folds.len(), 8);
    // Three frequencies do not turn eight numbers.
    let mut few = form.clone();
    few["folds"][2]["in"][0] = json!({"w": 1});
    let at = m.parts.iter().position(|p| p["op"] == "rotate").unwrap();
    few["parts"][at]["dims"] = json!(6);
    let e = read(&m, &few).unwrap_err();
    assert!(e.contains("a rotation of 6 of 8"), "{e}");
    // Limits that are no numbers.
    let mut open = form.clone();
    open["folds"][2]["in"][1] = json!(null);
    let e = read(&m, &open).unwrap_err();
    assert!(e.contains("`clamp` without fixed limits"), "{e}");
}

#[test]
fn the_other_parts_give_what_they_say() {
    let (m, form) = more_parts();
    let model = check(&m, &form);
    let hp = &model.hp;
    assert_eq!(hp.n_layer, 4);
    // Keys of 8 numbers with values of 4; the second layer reads the first one's; the last has
    // a key of 10 numbers in two heads behind its own.
    assert_eq!((hp.kv_dims(0), hp.kv_source(1)), ((8, 2), 0));
    assert_eq!((hp.kv_dims(2), hp.kv_dims(3)), ((4, 2), (8, 3)));
    // Other frequencies from 50 tokens on; the table of positions would reach 68.
    assert_eq!(hp.arch.longest_text(), Some(50));
}

#[test]
fn what_is_carried_gives_what_it_says() {
    let (m, form) = carrying_parts();
    let hp = check(&m, &form).hp;
    // One layer per sum, table and attention, but for the two sums that read the same row; the
    // convolutions are in the first.
    assert_eq!(hp.n_layer, 9);
    assert_eq!(hp.arch.own_states(4), [[1, 1, 16], [3, 8, 2]]);
    let kept = [[2, 16, 1], [1, 16, 1], [6, 16, 1], [3, 16, 1], [16, 1, 128]];
    assert_eq!(hp.arch.own_states(0), kept);
    // 40 values in three pieces of the 16 its 12 keys take.
    assert_eq!(hp.arch.own_states(6), [[16, 16, 6]]);
    let attends: Vec<bool> = (0..9).map(|il| hp.is_attention(il)).collect();
    assert_eq!(attends, [&[false; 8][..], &[true]].concat());
    assert!(hp.has_slot_state() && !hp.has_recurrent());
}

#[test]
fn attention_over_groups_gives_what_it_says() {
    let (m, form) = grouped_parts();
    let hp = check(&m, &form).hp;
    assert_eq!(hp.n_layer, 8);
    // The second list and the choice's key are heads behind the own ones.
    let heads: Vec<i64> = (0..8).map(|il| hp.kv_dims(il).1).collect();
    assert_eq!(heads, [3, 5, 2, 4, 4, 3, 3, 3]);
    // A window alone needs its last tokens only; with a list behind it all of them stay.
    let slides: Vec<bool> = (0..8).map(|il| hp.sliding_layer(il)).collect();
    let only = |il| (0..8).map(|i| i == il).collect::<Vec<_>>();
    assert_eq!(slides, only(2));
    let c = hp.arch.token_conv(&hp).unwrap();
    assert_eq!((c.layer, c.n_hist), (0, 2));
}

#[test]
fn what_groups_do_not_do_is_refused_by_name() {
    let (m, form) = grouped_parts();
    let find = |op: &str, nth: usize| {
        let mut all = m.parts.iter().enumerate().filter(|(_, p)| p["op"] == op);
        all.nth(nth).unwrap().0
    };
    let with = |op: &str, nth: usize, k: &str, v: Json| {
        let mut f = form.clone();
        f["parts"][find(op, nth)][k] = v;
        read(&m, &f).unwrap_err()
    };
    let says = |e: String, what: &str| assert!(e.contains(what), "{e:?} does not say {what:?}");
    let a = "attention";
    let of = |nth: usize, k: &str, inner: &str, v: Json| {
        let mut c = m.parts[find(a, nth)][k].clone();
        match c.as_array_mut() {
            Some(l) => l[0][inner] = v,
            None => c[inner] = v,
        }
        with(a, nth, k, c)
    };
    says(of(0, "choose", "every", json!(1)), "groups of 1 tokens");
    says(of(0, "choose", "list", json!(1)), "a choice on a list that");
    says(
        of(1, "choose", "every", json!(2)),
        "a choice of other groups",
    );
    says(
        of(1, "also", "sees", json!("last 9")),
        "sees a part of the text",
    );
    says(
        of(1, "also", "of", json!(1)),
        "second list of attention with `of`",
    );
    let two = m.parts[find(a, 1)]["also"][0].clone();
    says(with(a, 1, "also", json!([two, two])), "more than two lists");
    says(with("hash", 0, "mod", json!([11, 14])), "no `top` over it");
    says(with("hash", 0, "mod", json!([11, 0])), "places no row has");
    says(
        with("hash", 0, "mod", json!([11])),
        "rows of different lengths",
    );
    says(with("short_conv", 0, "step", json!(0)), "again and again");
    says(with("tables", 0, "a", json!(2)), "a table 2 × 4 of 16");
    // Whole numbers are only places, and the loader sees whether each of them is one.
    assert_eq!(
        read(&m, &form)
            .unwrap()
            .below
            .values()
            .copied()
            .collect::<Vec<_>>(),
        [5]
    );
    let mut m = m;
    m.whole.values_mut().for_each(|n| *n = 6);
    let dir = tempfile::tempdir().unwrap();
    m.write(dir.path(), &form);
    let opts = crate::hf::OpenOptions {
        form: Some(dir.path().into()),
        ..Default::default()
    };
    let gguf = GgufFile::open_with(dir.path(), &opts).unwrap();
    let backend = Backend::cpu().unwrap();
    let e = Model::load(&gguf, |_| backend.buffer_type()).err().unwrap();
    says(e.to_string(), "place 5 in a row of 5");
    m.whole.values_mut().for_each(|n| *n = 2);
    m.write(dir.path(), &form);
    let gguf = GgufFile::open_with(dir.path(), &opts).unwrap();
    let e = Model::load(&gguf, |_| backend.buffer_type()).err().unwrap();
    says(e.to_string(), "row 0 has a place twice");
}

#[test]
fn a_hash_ends_where_a_text_does() {
    let h = Hash {
        n: 3,
        times: vec![vec![1, 100, 10_000], vec![-1, i64::MAX, 3]],
        modulo: vec![1_000_000, 7],
        plus: vec![0, 1_000_000],
        end: 9,
    };
    let of = |t: u32, before: &[Option<u32>]| {
        let mut out = Vec::new();
        h.places(t, before, &mut out);
        out[0]
    };
    assert_eq!(of(1, &[Some(3), Some(2)]), 1 ^ 200 ^ 30_000);
    // Behind an end nothing counts, and before the text all is one; the token itself may be one.
    assert_eq!(of(1, &[Some(3), Some(9)]), 1 ^ 900 ^ 90_000);
    assert_eq!(of(1, &[None, None]), 1 ^ 900 ^ 90_000);
    assert_eq!(of(9, &[Some(3), Some(2)]), 9 ^ 200 ^ 30_000);
    assert_eq!(of(1, &[]), of(1, &[None, None]));
    // As the remainder of a division that rounds down.
    let mut out = Vec::new();
    h.places(5, &[Some(1), Some(1)], &mut out);
    let all = (-5i64) ^ i64::MAX ^ 3;
    assert_eq!(i64::from(out[1]), all.rem_euclid(7) + 1_000_000);
}

#[test]
fn a_model_without_attention_still_has_blocks_to_count_its_tokens_in() {
    let (m, form) = no_attention();
    let hp = check(&m, &form).hp;
    assert_eq!((hp.n_layer, hp.kv_dims(0)), (2, (1, 1)));
    assert!(hp.is_attention(0) && !hp.is_attention(1));
    assert!(crate::model::core::KvPool::block_bytes(&hp) > 0);
}

#[test]
fn a_slot_is_copied_and_cleared_with_all_its_parts_carry() {
    use crate::model::core::StatePool;
    let (m, form) = carrying_parts();
    let (model, mut backend) = load(&m, &form, Backend::cpu().unwrap());
    let hp = &model.hp;
    let pool = StatePool::new(hp, backend.buffer_type(), 3).unwrap();
    assert_eq!(pool.bytes(), 3 * StatePool::slot_bytes(hp));
    // Its history of tokens is behind the tensors.
    let of = |slot: usize| -> Vec<_> {
        let mut d = pool.slot_digests(slot);
        d.pop();
        d
    };
    let empty = of(0);
    let numbers: usize = (0..hp.n_layer).map(|il| hp.arch.own_states(il).len()).sum();
    assert_eq!(empty.len(), numbers);
    let ctx = Context::new(numbers, 0);
    for il in 0..hp.n_layer {
        for (i, s) in hp.arch.own_states(il).iter().enumerate() {
            let t = pool.own_slots(&ctx, il, i, 1, 1);
            assert_eq!(t.ne(), [s[0], s[1], s[2], 1]);
            t.memset(0, t.nbytes(), 0x3f);
        }
    }
    let full = of(1);
    assert!(full.iter().zip(&empty).all(|(a, b)| a != b));
    assert_eq!((of(0), of(2)), (empty.clone(), empty.clone()));
    StatePool::copy_slots(&mut backend, &[(&pool, 1, &pool, 2)]).unwrap();
    pool.clear_slot(1);
    assert_eq!((of(1), of(2)), (empty, full));
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn every_part_gives_the_same_on_a_gpu() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let gpu = || {
        (device_by_kind(DeviceKind::Gpu))
            .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
            .expect("no GPU device")
            .init()
            .unwrap()
    };
    for (m, form) in [
        every_part(),
        trained_turns(),
        more_parts(),
        carrying_parts(),
        no_attention(),
        grouped_parts(),
        paired_parts(false),
        paired_parts(true),
        tabled_parts(),
    ] {
        check_on(&m, &form, gpu());
    }
}

fn read(m: &Made, form: &Json) -> Result<Form, String> {
    Form::read(form, &m.shapes.iter().cloned().enumerate().collect())
}

/// Every refusal names what it is about.
#[test]
fn what_has_no_graph_is_refused_by_name() {
    let (m, form) = every_part();
    assert!(read(&m, &form).is_ok());
    let find = |op: &str| m.parts.iter().position(|p| p["op"] == op).unwrap();
    let with = |op: &str, k: &str, v: Json| {
        let mut f = form.clone();
        f["parts"][find(op)][k] = v;
        read(&m, &f).unwrap_err()
    };
    let says = |e: String, what: &str| assert!(e.contains(what), "{e:?} does not say {what:?}");
    says(
        with("silu", "op", json!("topk")),
        "parts of the kinds `topk`",
    );
    says(
        with("silu", "flat", json!(false)),
        "a part `silu` in a place of its own",
    );
    says(
        with("silu", "kw", json!({"slope": 2})),
        "`silu` with settings of its own",
    );
    says(
        with("gelu", "kw", json!({"approximate": "x"})),
        "`gelu` of kind x",
    );
    says(
        with("rotate", "every", json!(4)),
        "something else than the token's position",
    );
    says(with("rotate", "pairs", json!("far")), "rotation with pairs");
    says(
        with("attention", "sees", json!("block 8")),
        "sees `block 8`",
    );
    says(with("cut", "every", json!(2)), "a `cut` with `every`");
    says(with("silu", "op", json!("softmin")), "`softmin`");
    let mut f = form.clone();
    f["states"] = json!([{"id": 0}]);
    says(
        read(&m, &f).unwrap_err(),
        "state carried from token to token",
    );
    f = form.clone();
    f["format"] = json!(2);
    says(read(&m, &f).unwrap_err(), "not of format 1");
}

/// What the other parts do not do, or not with these numbers.
#[test]
fn what_the_other_parts_do_not_do_is_refused_by_name() {
    let (m, form) = more_parts();
    let find = |op: &str, nth: usize| {
        let mut all = m.parts.iter().enumerate().filter(|(_, p)| p["op"] == op);
        all.nth(nth).unwrap().0
    };
    let with = |op: &str, nth: usize, k: &str, v: Json| {
        let mut f = form.clone();
        f["parts"][find(op, nth)][k] = v;
        read(&m, &f).unwrap_err()
    };
    let says = |e: String, what: &str| assert!(e.contains(what), "{e:?} does not say {what:?}");
    let a = "attention";
    says(with("only", 0, "fill", json!(3.0)), "blocks replaced by 3");
    says(
        with("clamp", 0, "kw", json!({"min": 0})),
        "`clamp` with settings",
    );
    says(
        with("mul", 0, "stand", json!(3)),
        "a `mul` of 2 numbers with 2",
    );
    says(
        with(a, 0, "sink", json!(1)),
        "sink that is not one per head",
    );
    says(with(a, 2, "sees", json!("last 6")), "slopes over a window");
    says(with(a, 2, "slope", json!([1.0])), "not one per head");
    let mut c = m.parts[find(a, 3)]["choose"].clone();
    c["until"] = json!(4);
    says(with(a, 3, "choose", c), "a choice of tokens with `until`");
    says(
        with(a, 3, "choose", json!(null)),
        "an input of no known use",
    );
    let mut f = form.clone();
    f["folds"][2]["op"] = json!("sin");
    says(read(&m, &f).unwrap_err(), "numbers made by a `sin`");
    f = form.clone();
    f["folds"][0]["shape"] = json!([5]);
    says(read(&m, &f).unwrap_err(), "is not [5]");
    // Places in a row are no numbers, and only good for the row they were found in.
    f = form.clone();
    f["parts"][find("softmax", 0)]["in"] = json!([{"v": m.parts[find("top", 0)]["out"]}]);
    says(read(&m, &f).unwrap_err(), "places in a row used as numbers");
}

/// A layer that hands on more than one value cannot be the last on a device.
#[test]
fn layers_split_only_where_one_value_goes_across() {
    let (m, form) = every_part();
    let f = read(&m, &form).unwrap();
    assert!(f.starts_alone(0) && f.starts_alone(1));
    let (m, form) = more_parts();
    let f = read(&m, &form).unwrap();
    let alone: Vec<bool> = (0..4).map(|il| f.starts_alone(il)).collect();
    assert_eq!(alone, [true, false, false, false]);
    assert_eq!((f.leaves(0), f.leaves(3).is_some()), (None, true));
}

/// Two layers whose attention reads the row times the same numbers: of the form, or a weight.
fn shared_numbers(weight: bool) -> (Made, Json) {
    let mut m = Made::default();
    let ids = m.add("tokens", vec![], json!({}));
    let table = m.weight(&[V, E]);
    let mut x = m.add("embedding", vec![table, ids], json!({}));
    let own = match weight {
        true => m.weight(&[E]),
        false => m.table(&[E], (0..E).map(|i| 0.5 + i as f32 / 16.0).collect()),
    };
    let twice = m.fold("add", vec![own.clone(), own.clone()], &[E]);
    for _ in 0..2 {
        let h = m.add(
            "rms_norm",
            vec![x.clone()],
            json!({"width": E, "eps": 1e-6}),
        );
        let h = m.add("mul", vec![h, own.clone()], json!({}));
        let h = m.add("add", vec![h, twice.clone()], json!({}));
        let a = m.attention(&h, 2, 1, "half", "all");
        x = m.sum(&x, &a);
    }
    let l = m.linear(&x, E, V);
    let form = m.form(&l);
    (m, form)
}

/// With a layer split the layers' numbers are where their names say: no layer may read a name of
/// another one, which is another GPU's memory (an MMU fault there, Xid 31). Numbers of the form's
/// own are loaded for each layer; a weight that both sides read refuses the split at load.
#[test]
fn a_layer_reads_no_numbers_of_another_ones() {
    use crate::model::core::Executor;
    let cpu = || Backend::cpu().unwrap();
    let staged = |m: &Made, form: &Json| {
        let (model, b) = load(m, form, cpu());
        Executor::new_staged(model, vec![(b, 0..1), (cpu(), 1..2)], 4, 1, 0).map(|_| ())
    };
    let (m, form) = shared_numbers(false);
    let f = read(&m, &form).unwrap();
    for (il, layer) in f.layers.iter().enumerate() {
        let ops = f.ops[layer.clone()]
            .iter()
            .filter(|o| !matches!(o, Op::Embed { .. }));
        for n in ops.flat_map(|o| o.numbers()) {
            let name = f.name_in(n, il);
            assert!(
                name.starts_with(&format!("blk.{il}.")),
                "layer {il} reads {name}"
            );
            assert!(f.names(n).contains(&name), "{name} is not loaded");
        }
    }
    assert!(f.starts_alone(1));
    check(&m, &form);
    staged(&m, &form).unwrap();
    let (m, form) = shared_numbers(true);
    check(&m, &form);
    let refused = staged(&m, &form).unwrap_err().to_string();
    assert!(refused.contains("layer split at layer 1"), "{refused}");
}

/// Attention and a sum over the same row are one layer, and what follows starts alone.
#[test]
fn parts_side_by_side_are_one_layer() {
    let mut m = Made::default();
    let ids = m.add("tokens", vec![], json!({}));
    let table = m.weight(&[V, E]);
    let mut x = m.add("embedding", vec![table, ids], json!({}));
    for _ in 0..2 {
        let h = m.add(
            "rms_norm",
            vec![x.clone()],
            json!({"width": E, "eps": 1e-6}),
        );
        let one = json!({"heads": E, "width": 1, "depth": 1, "groups": 1});
        let decay = m.add("sigmoid", vec![h.clone()], json!({}));
        let s = m.add("scan", vec![h.clone(), decay], one);
        let a = m.attention(&h, 2, 1, "half", "all");
        let y = m.sum(&s, &a);
        x = m.sum(&x, &y);
    }
    let l = m.linear(&x, E, V);
    let form = m.form(&l);
    let hp = check(&m, &form).hp;
    assert_eq!(hp.n_layer, 2);
    assert!((0..2).all(|il| hp.is_attention(il) && hp.arch.own_states(il).len() == 1));
    let f = read(&m, &form).unwrap();
    assert!(f.starts_alone(1));
}

#[test]
fn numbers_made_at_load() {
    use folds::{Op as F, compute, shape};
    let t = |s: &[usize], v: &[f32]| (s.to_vec(), v.to_vec());
    let a = t(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let row = t(&[3], &[10.0, 20.0, 30.0]);
    let col = t(&[2, 1], &[1.0, -1.0]);
    let of = |op: F, args: &[folds::Table]| {
        let shapes: Vec<Vec<usize>> = args.iter().map(|a| a.0.clone()).collect();
        let to = shape(&op, &shapes).unwrap();
        (to.clone(), compute(&op, args, &to))
    };
    let sum = of(F::Add, &[a.clone(), row.clone()]);
    assert_eq!(sum, t(&[2, 3], &[11.0, 22.0, 33.0, 14.0, 25.0, 36.0]));
    let r = of(F::Mul, &[col.clone(), row.clone()]);
    assert_eq!(r, t(&[2, 3], &[10.0, 20.0, 30.0, -10.0, -20.0, -30.0]));
    let r = of(F::Where, &[col, a.clone(), t(&[], &[7.0])]);
    assert_eq!(r.1, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let r = of(F::Above, &[a.clone(), t(&[], &[3.5])]);
    assert_eq!(r.1, [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    assert_eq!(
        of(F::Sum(vec![0]), std::slice::from_ref(&a)),
        t(&[3], &[5.0, 7.0, 9.0])
    );
    assert_eq!(
        of(F::Sum(vec![1]), std::slice::from_ref(&a)),
        t(&[2], &[6.0, 15.0])
    );
    assert_eq!(
        compute(&F::From(2), std::slice::from_ref(&a), &[3]),
        [3.0, 4.0, 5.0]
    );
    let r = of(F::Clamp(2.5, 5.0), std::slice::from_ref(&a));
    assert_eq!(r, t(&[2, 3], &[2.5, 2.5, 3.0, 4.0, 5.0, 5.0]));
    // The last row stands for those behind the table.
    let held = compute(&F::Held(3), std::slice::from_ref(&a), &[3, 3]);
    assert_eq!(held, [4.0, 5.0, 6.0, 4.0, 5.0, 6.0, 4.0, 5.0, 6.0]);
    assert_eq!(shape(&F::Add, &[a.0, vec![2]]), None);
}

/// The loader takes only the checkpoint the form was made from.
const QUANTIZED: &str = r#"{"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"}"#;

/// Matrices, a stack of experts whose matrices are two tensors each, and a hashed table, all as
/// codes in the files; `four`: the ones that can be are NVFP4.
fn coded_parts(four: bool) -> (Made, Json) {
    const W: usize = 64;
    let mut m = Made::default();
    let nvfp4 = |other: Coded| if four { Coded::Nvfp4 } else { other };
    let ids = m.add("tokens", vec![], json!({}));
    let table = m.weight(&[V, W]);
    let mut x = m.add("embedding", vec![table, ids.clone()], json!({}));
    let norm = json!({"width": W, "eps": 1e-6});
    let h = m.add(
        "hash",
        vec![ids],
        json!({"n": 3, "times": [[7, 31, 1009], [5, 77, 3]], "mod": [11, 13], "plus": [0, 11],
               "end": 4}),
    );
    let rows = m.weight(&[24, 8]);
    m.coded.insert(m.shapes.len() - 1, (Coded::Fp8Shards, 6));
    let y = m.add("take", vec![rows, h], json!({"width": 8}));
    let y = m.linear(&y, 16, W);
    x = m.sum(&x, &y);
    let h = m.add("rms_norm", vec![x.clone()], norm.clone());
    let h = m.linear(&h, W, E);
    m.coded.insert(m.shapes.len() - 1, (Coded::Fp8Rows, E));
    let a = m.attention(&h, 4, 2, "half", "all");
    let a = m.linear(&a, E, W);
    x = m.sum(&x, &a);
    for (how, each) in [
        (nvfp4(Coded::Fp8), W),
        (Coded::Fp8Rows, W),
        // From several tensors, one below the other.
        (Coded::Fp8, 16),
    ] {
        let h = m.add("rms_norm", vec![x.clone()], norm.clone());
        let y = m.linear(&h, W, W);
        m.coded.insert(m.shapes.len() - 1, (how, each));
        x = m.sum(&x, &y);
    }
    let h = m.add("rms_norm", vec![x.clone()], norm.clone());
    let all = m.linear(&h, W, 5);
    let at = m.add("top", vec![all.clone()], json!({"n": 2}));
    let share = m.add("take", vec![all, at.clone()], json!({}));
    let w = m.weight(&[5, 2 * W, W]);
    m.coded.insert(m.shapes.len() - 1, (nvfp4(Coded::Fp8), W));
    let y = m.add("expert_linear", vec![h, w, at.clone()], json!({"n": 2}));
    let part = |m: &mut Made, a: usize| {
        let cut = json!({"a": a, "b": a + W, "width": 2 * W});
        m.add("cut", vec![y.clone()], cut)
    };
    let (gate, up) = (part(&mut m, 0), part(&mut m, W));
    let gate = m.add("silu", vec![gate], json!({}));
    let y = m.add("mul", vec![gate, up], json!({}));
    let w = m.weight(&[5, W, W]);
    m.coded
        .insert(m.shapes.len() - 1, (nvfp4(Coded::Fp8Rows), W));
    let y = m.add("expert_linear", vec![y, w, at], json!({"n": 2}));
    let y = m.add("mul", vec![y, share], json!({"stand": W}));
    let y = m.add("fold", vec![y], json!({"n": 2}));
    x = m.sum(&x, &y);
    let x = m.add("rms_norm", vec![x], norm);
    let l = m.linear(&x, W, V);
    let mut form = m.form(&l);
    form["config"]["quantization_config"] = serde_json::from_str(QUANTIZED).unwrap();
    (m, form)
}

/// Every coded matrix of `model` says the numbers of the files' codes, to the last bit.
fn codes_are_the_files(m: &Made, form: &Json, model: &Model) {
    let f = &model.hp.arch;
    let f = f.as_any().downcast_ref::<Form>().unwrap();
    let mut seen = 0;
    for &w in m.coded.keys() {
        let (n, shape) = (Num::Weight(w), &m.shapes[w]);
        if f.in_ram.iter().any(|t| t.w == w) {
            continue;
        }
        let (rows, cols) = (shape[shape.len() - 2], shape[shape.len() - 1]);
        let split = f.fused.split.iter().filter(|(_, s)| s.w == w);
        let mut parts: Vec<_> = split
            .map(|(&at, s)| {
                let il = f.layer_of(at).unwrap();
                (f.part_name(il, w, &s.rows), s.rows.clone())
            })
            .collect();
        if parts.is_empty() {
            parts.push((f.name(n), 0..rows));
        }
        for (name, part) in parts {
            let t = model.weights.get(&name).unwrap();
            let bytes = t.host_bytes().unwrap();
            let by = model.weights.get(&name.replace(".weight", ".scale"));
            let by: Vec<f32> = by.map_or(vec![1.0], |s| {
                let b = s.host_bytes().unwrap();
                let one = |b: &[u8; 4]| f32::from_le_bytes(*b);
                b.as_chunks().0.iter().map(one).collect()
            });
            let own: Vec<f32> = match t.ty() {
                types::NVFP4 => crate::ggml::dequantize(t.ty(), bytes, t.elements()),
                types::I8 => (bytes.iter())
                    .map(|&b| crate::model::fp8::e4m3_to_f32(b))
                    .collect(),
                ty => panic!("{name} loaded as {ty}"),
            };
            let each = own.len() / by.len();
            let got: Vec<f32> = (own.iter().enumerate())
                .map(|(i, x)| x * by[i / each])
                .collect();
            let want: Vec<f32> = (m.values(w).chunks(rows * cols))
                .flat_map(|x| x[part.start * cols..part.end * cols].to_vec())
                .collect();
            assert_eq!(got.len(), want.len());
            let off = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            assert_eq!(off, 0, "{name} of {form}");
            seen += 1;
        }
    }
    assert_eq!(seen, m.coded.len());
}

#[test]
fn codes_of_the_files_stay_codes_and_give_the_same() {
    let (m, form) = coded_parts(false);
    let model = check(&m, &form);
    codes_are_the_files(&m, &form, &model);
    let (m, form) = coded_parts(true);
    // ggml's CPU kernel rounds what an NVFP4 matrix reads to 8 bits.
    let cpu = Backend::cpu().unwrap();
    let model = check_as(&m, &form, cpu, [4e-2; 3]);
    codes_are_the_files(&m, &form, &model);
}

/// The whole matrices of [`coded_parts`], each a part of a larger tensor of the file.
fn coded_inside(four: bool, before: (usize, usize)) -> (Made, Json) {
    let (mut m, form) = coded_parts(four);
    for (&w, &(how, each)) in &m.coded {
        if m.shapes[w].len() == 2 && m.shapes[w][0] == each && how != Coded::Fp8Shards {
            m.inside.insert(w, before);
        }
    }
    assert_eq!(m.inside.len(), 3);
    (m, form)
}

#[test]
fn a_part_of_a_coded_tensor_stays_codes() {
    // Rows alone, and rows and columns.
    for before in [(5, 0), (3, 48)] {
        let (m, form) = coded_inside(false, before);
        let model = check(&m, &form);
        codes_are_the_files(&m, &form, &model);
        let (m, form) = coded_inside(true, before);
        let model = check_as(&m, &form, Backend::cpu().unwrap(), [4e-2; 3]);
        codes_are_the_files(&m, &form, &model);
    }
    // 16 numbers of a row share a scale: no cut goes through them.
    let (m, form) = coded_inside(true, (0, 8));
    let e = refusal(&m, &form);
    assert!(e.contains("put together from parts of groups"), "{e}");
}

#[test]
#[ignore = "needs a GPU"]
fn codes_of_the_files_give_the_same_on_a_gpu() {
    for four in [false, true] {
        let (m, form) = coded_parts(four);
        let gpu = crate::ggml::gpu_device().unwrap().init().unwrap();
        check_as(&m, &form, gpu, [0.0, 4e-2, 4e-2]);
    }
}

#[test]
fn a_stack_of_two_scales_is_two_products() {
    let (m, form) = coded_parts(true);
    // Without what the files say it is one.
    let f = read(&m, &form).unwrap();
    assert!(f.fused.split.is_empty());
    let (model, _) = load(&m, &form, Backend::cpu().unwrap());
    let f = model.hp.arch.as_any().downcast_ref::<Form>().unwrap();
    let rows: Vec<_> = f.fused.split.values().map(|s| s.rows.clone()).collect();
    assert_eq!(rows, [0..64, 64..128]);
    assert_eq!(f.files.parted.len(), 1);
    // Read as a whole by something else, it has no product.
    let (mut m, _) = coded_parts(true);
    let at = (m.parts.iter()).position(|p| p["op"] == "expert_linear");
    let whole = m.parts[at.unwrap()]["out"].clone();
    let last = m.parts.pop().unwrap();
    let x = json!({"v": last["in"][0]["v"]});
    let y = m.add("sum", vec![json!({"v": whole})], json!({"width": 4}));
    let y = m.sum(&x, &y);
    let logits = m.add("linear", vec![y, last["in"][1].clone()], json!({}));
    let mut form = m.form(&logits);
    form["config"]["quantization_config"] = serde_json::from_str(QUANTIZED).unwrap();
    let e = refusal(&m, &form);
    assert!(e.contains("with scales of their own"), "{e}");
}

/// Why a checkpoint is refused.
fn refusal(m: &Made, form: &Json) -> String {
    let dir = tempfile::tempdir().unwrap();
    m.write(dir.path(), form);
    let opts = crate::hf::OpenOptions {
        form: Some(dir.path().into()),
        ..Default::default()
    };
    let e = GgufFile::open_with(dir.path(), &opts).err();
    e.expect("refused").to_string()
}

#[test]
fn other_ways_to_quantize_are_refused_by_name() {
    let coded = |m: &Made, how: Coded| *m.coded.iter().find(|(_, c)| c.0 == how).unwrap().0;
    let with = |change: &dyn Fn(&mut Made, &mut Json)| {
        let (mut m, mut form) = coded_parts(true);
        change(&mut m, &mut form);
        refusal(&m, &form)
    };
    let says = |k: &'static str, v: Json| {
        with(&move |_, f| f["config"]["quantization_config"][k] = v.clone())
    };
    let e = says("quant_method", json!("awq"));
    assert!(e.contains("`quant_method` awq"), "{e}");
    let e = says("quant_algo", json!("INT4_AWQ"));
    assert!(e.contains("`quant_algo` INT4_AWQ"), "{e}");
    let e = says("quantized_layers", json!({"a": {"quant_algo": "MXFP4"}}));
    assert!(e.contains("`quant_algo` MXFP4"), "{e}");
    let e = says("config_groups", json!({"a": {"format": "pack-quantized"}}));
    assert!(e.contains("`format` pack-quantized"), "{e}");
    let e = with(&|_, f| f["config"] = json!({"model_type": "never seen"}));
    assert!(e.contains("neither config.json nor"), "{e}");
    // Tensors beside a weight that say more of it.
    let beside = |how: Coded, leaf: &'static str| {
        with(&move |m, _| {
            let name = format!("t{}.p0.{leaf}", coded(m, how));
            m.more.push((name, "F32", vec![1], bytes(&[1.0])));
        })
    };
    let e = beside(Coded::Nvfp4, "weight_zero_point");
    assert!(e.contains("weight_zero_point` beside NVFP4"), "{e}");
    let e = beside(Coded::Fp8Rows, "weight_offset");
    assert!(e.contains("weight_offset` beside FP8"), "{e}");
    let e = beside(Coded::Fp8Rows, "weight_scale_inv");
    assert!(e.contains("a scale per block"), "{e}");
    let without = |how: Coded, leaf: &'static str| {
        with(&move |m, _| m.gone = vec![format!("t{}.p0.{leaf}", coded(m, how))])
    };
    let e = without(Coded::Nvfp4, "weight_scale_2");
    assert!(e.contains("without a `weight_scale_2`"), "{e}");
    let e = without(Coded::Nvfp4, "weight_scale");
    assert!(e.contains("dtype U8 is not supported"), "{e}");
    let e = without(Coded::Fp8Rows, "weight_scale");
    assert!(e.contains("FP8 without a `weight_scale`"), "{e}");
    // Group scales in another dtype: whole numbers of 4 bits, two a byte, look like this.
    let e = with(&|m, _| {
        let name = format!("t{}.p0.weight_scale", coded(m, Coded::Nvfp4));
        m.gone = vec![name.clone()];
        m.more.push((name, "F32", vec![64, 4], bytes(&[1.0; 256])));
    });
    assert!(e.contains("is no NVFP4"), "{e}");
    // A stack whose tensors are of two formats.
    let e = with(&|m, _| {
        let (&w, _) = (m.coded.iter())
            .rfind(|(_, c)| c.0 == Coded::Nvfp4)
            .unwrap();
        let name = format!("t{w}.p1.weight");
        let of = |leaf: &str| format!("t{w}.p1.{leaf}");
        m.gone = ["weight", "weight_scale", "weight_scale_2"].map(of).into();
        m.more
            .push((name, "F32", vec![64, 64], bytes(&[1.0; 4096])));
    });
    assert!(e.contains("one weight of both is not supported"), "{e}");
}

#[test]
fn a_form_of_another_checkpoint_is_refused() {
    let (m, form) = every_part();
    let open = |change: &dyn Fn(&Path)| {
        let dir = tempfile::tempdir().unwrap();
        m.write(dir.path(), &form);
        change(dir.path());
        let opts = crate::hf::OpenOptions {
            form: Some(dir.path().into()),
            ..Default::default()
        };
        GgufFile::open_with(dir.path(), &opts)
            .err()
            .map(|e| e.to_string())
    };
    assert_eq!(open(&|_| ()), None);
    let other = |d: &Path| std::fs::write(d.join("config.json"), r#"{"layers": 3}"#).unwrap();
    assert!(open(&other).unwrap().contains("another config.json"));
    let edit = |k: &'static str, v: Json| {
        move |d: &Path| {
            let text = std::fs::read_to_string(d.join("where.json")).unwrap();
            let mut j: Json = serde_json::from_str(&text).unwrap();
            j["weights"]["1"][k] = v.clone();
            std::fs::write(d.join("where.json"), j.to_string()).unwrap();
        }
    };
    let e = open(&edit("from", json!(["sum", 0, "t0", "t1"]))).unwrap();
    assert!(e.contains("tensors put together by `\"sum\"`"), "{e}");
    let e = open(&edit("from", json!(["stack", 0, "t0", "t1"]))).unwrap();
    assert!(e.contains("joined at dim 0 with others"), "{e}");
    let e = open(&edit("from", json!(["take", 0, [[0, 999]], "t0"]))).unwrap();
    assert!(e.contains("0 to 999 of dim 0"), "{e}");
    let e = open(&edit("from", json!(["take", 0, "t0"]))).unwrap();
    assert!(e.contains("no part of a tensor"), "{e}");
    let e = open(&edit("from", json!("nowhere"))).unwrap();
    assert!(e.contains("missing tensor `nowhere`"), "{e}");
    let e = open(&edit("from", json!("t0"))).unwrap();
    assert!(e.contains("in the checkpoint and"), "{e}");
    let gone = |d: &Path| std::fs::remove_file(d.join("form.json")).unwrap();
    assert!(open(&gone).unwrap().contains("run the importer"));
}

/// How the parts around a delta rule are written.
#[derive(Clone, Copy)]
struct Rule {
    keys: usize,
    width: usize,
    /// Key heads, and value heads for each.
    keyed: usize,
    each: usize,
    /// Divided by the length, else times one over it.
    div: bool,
    /// The convolution reads one matrix's row, else two joined.
    one: bool,
    /// A decay per head and key, no softplus.
    wide: bool,
    silu: bool,
}

const RULES: [Rule; 6] = {
    let r = Rule {
        keys: 128,
        width: 128,
        keyed: 2,
        each: 2,
        div: false,
        one: true,
        wide: false,
        silu: true,
    };
    [
        r,
        Rule {
            each: 1,
            div: true,
            silu: false,
            ..r
        },
        Rule {
            keys: 16,
            width: 16,
            each: 3,
            ..r
        },
        Rule {
            keys: 12,
            width: 40,
            keyed: 3,
            each: 1,
            ..r
        },
        Rule { one: false, ..r },
        Rule {
            each: 1,
            wide: true,
            div: true,
            ..r
        },
    ]
};

/// Two layers of a delta rule as models write them: convolution, SiLU, queries and keys over their
/// lengths, repeated for each value head, a norm and a gate. `leak`: something else reads the
/// convolution's row as well.
fn learning_parts(r: Rule, leak: bool) -> (Made, Json) {
    let mut m = Made::default();
    let ids = m.add("tokens", vec![], json!({}));
    let table = m.weight(&[V, E]);
    let mut x = m.add("embedding", vec![table, ids], json!({}));
    let norm = json!({"width": E, "eps": 1e-6});
    let heads = r.keyed * r.each;
    let (keys, values) = (r.keyed * r.keys, heads * r.width);
    let all = 2 * keys + values;
    for _ in 0..2 {
        let h = m.add("rms_norm", vec![x.clone()], norm.clone());
        let row = if r.one {
            m.linear(&h, E, all)
        } else {
            let parts = vec![m.linear(&h, E, 2 * keys), m.linear(&h, E, values)];
            m.add("join", parts, json!({"widths": [2 * keys, values]}))
        };
        let z = m.linear(&h, E, values);
        let w = m.weight(&[all, 1, 4]);
        let row = m.add("short_conv", vec![row, w], json!({"n": 4}));
        let row = m.add("silu", vec![row], json!({}));
        let mut ins = Vec::new();
        for from in [0, keys] {
            let q = m.add(
                "cut",
                vec![row.clone()],
                json!({"a": from, "b": from + keys}),
            );
            let s = m.add("mul", vec![q.clone(), q.clone()], json!({}));
            let s = m.add("sum", vec![s], json!({"width": r.keys}));
            let s = m.add("add", vec![s, json!(1e-6)], json!({}));
            let s = m.add("sqrt", vec![s], json!({}));
            let stand = json!({"stand": r.keys});
            let mut q = if r.div {
                m.add("div", vec![q, s], stand)
            } else {
                let s = m.add("reciprocal", vec![s], json!({}));
                m.add("mul", vec![q, s], stand)
            };
            if r.each > 1 {
                q = m.add("repeat", vec![q], json!({"n": r.each}));
                q = m.add(
                    "turn",
                    vec![q],
                    json!({"a": r.each, "b": r.keyed, "d": r.keys}),
                );
            }
            ins.push(q);
        }
        ins.push(m.add("cut", vec![row.clone()], json!({"a": 2 * keys, "b": all})));
        let b = m.linear(&h, E, heads);
        ins.push(m.add("sigmoid", vec![b], json!({})));
        let decays = if r.wide { heads * r.keys } else { heads };
        let g = m.linear(&h, E, decays);
        ins.push(if r.wide {
            let g = m.add("sigmoid", vec![g], json!({}));
            m.add("mul", vec![g, json!(-1.0)], json!({}))
        } else {
            let bias = m.weight(&[heads]);
            let g = m.add("add", vec![g, bias], json!({"width": heads, "stand": 1}));
            let g = m.add("softplus", vec![g], json!({}));
            let rate = m.weight(&[heads]);
            let rate = m.fold("exp", vec![rate], &[heads]);
            let rate = m.fold("neg", vec![rate], &[heads]);
            m.add("mul", vec![g, rate], json!({"width": heads, "stand": 1}))
        });
        let how = json!({"heads": heads, "keys": r.keys, "width": r.width, "wide": r.wide,
                         "scale": 1.0 / (r.keys as f64).sqrt()});
        let y = m.add("delta", ins, how);
        let y = m.add("rms_norm", vec![y], json!({"width": r.width, "eps": 1e-6}));
        let w = m.weight(&[r.width]);
        let y = m.add("mul", vec![y, w], json!({"width": r.width}));
        let z = m.add(if r.silu { "silu" } else { "sigmoid" }, vec![z], json!({}));
        let y = m.add("mul", vec![y, z], json!({}));
        let y = m.linear(&y, values, E);
        x = m.sum(&x, &y);
        if leak {
            let y = m.linear(&row, all, E);
            x = m.sum(&x, &y);
        }
    }
    let x = m.add("rms_norm", vec![x], norm);
    let l = m.linear(&x, E, V);
    let mut form = m.form(&l);
    form["context"] = json!(128);
    (m, form)
}

/// [`check_on`] with a text long enough for the kernels of prompts.
fn check_long(m: &Made, form: &Json, backend: Backend) {
    let (model, mut backend) = load(m, form, backend);
    let gpu = !backend.buffer_type().is_host();
    let ids: Vec<u32> = (0..100).map(|i| (i * i + 3) % V as u32).collect();
    let text: Vec<usize> = ids.iter().map(|&i| i as usize).collect();
    let want = plain(&read(m, form).unwrap(), m, &text).concat();
    let big = want.iter().fold(0f32, |m, x| m.max(x.abs()));
    let limit = big * if gpu { 1e-2 } else { 2e-3 };
    let mut state = model.new_state(backend.buffer_type(), 128).unwrap();
    let mut alloc = None;
    for pieces in [&[100][..], &[70, 1, 1, 28], &[3, 97]] {
        state.reset();
        let mut at = 0;
        for n in pieces {
            let step = &ids[at..at + n];
            let got = model.forward(&mut backend, &mut alloc, &mut state, step, true);
            let got = got.unwrap();
            let off = got.iter().zip(&want[at * V..]).map(|(a, b)| (a - b).abs());
            let off = off.fold(0f32, f32::max);
            let far = got
                .chunks(V)
                .zip(want[at * V..].chunks(V))
                .enumerate()
                .filter(|(_, (a, b))| a.iter().zip(*b).any(|(a, b)| (a - b).abs() >= limit));
            let far: Vec<usize> = far.map(|(i, _)| at + i).collect();
            assert!(
                far.is_empty(),
                "{n} tokens from {at} on: {off} of {big} at {far:?}"
            );
            at += n;
        }
    }
}

/// Two layers of what is made together: norms times weights, over a row and over blocks cut out of
/// one, gated products (all three functions, of whole rows and of cuts), matrices that share their
/// row, and a second token table whose parts are all scaled by one number. `leak`: something else
/// reads the functions, the cuts and the table.
fn paired_parts(leak: bool) -> (Made, Json) {
    let mut m = Made::default();
    let ids = m.add("tokens", vec![], json!({}));
    let table = m.weight(&[V, E]);
    let mut x = m.add("embedding", vec![table, ids.clone()], json!({}));
    let norm = json!({"width": E, "eps": 1e-6});
    let weighted = |m: &mut Made, x: &Json, width: usize| {
        let how = json!({"width": width, "eps": 1e-6});
        let y = m.add("rms_norm", vec![x.clone()], how);
        let w = m.weight(&[width]);
        m.add("mul", vec![y, w], json!({"width": width}))
    };
    let more = m.weight(&[V, 32]);
    let more = m.add("embedding", vec![more.clone(), ids], json!({}));
    let mut leaked = Vec::new();
    for il in 0..2 {
        let h = weighted(&mut m, &x, E);
        // Queries and keys as cuts of one row, each head's over its length.
        let both = m.linear(&h, E, 48);
        let q = m.add("cut", vec![both.clone()], json!({"a": 0, "b": 32}));
        let k = m.add("cut", vec![both], json!({"a": 32, "b": 48}));
        let (q, k) = (weighted(&mut m, &q, 8), weighted(&mut m, &k, 8));
        let v = m.linear(&h, E, 16);
        let how = json!({"n": 4, "stored": 2, "scale": 0.35, "sees": "all"});
        let a = m.add("attention", vec![q, k, v], how);
        let g = m.linear(&h, E, 32);
        let g = m.add("sigmoid", vec![g], json!({}));
        let a = m.add("mul", vec![a, g.clone()], json!({}));
        let a = m.linear(&a, 32, E);
        x = m.sum(&x, &a);
        let h = weighted(&mut m, &x, E);
        let (up, gate) = (m.linear(&h, E, 24), m.linear(&h, E, 24));
        let gate = m.add("silu", vec![gate], json!({}));
        let y = m.add("mul", vec![gate.clone(), up], json!({}));
        let y = m.linear(&y, 24, E);
        x = m.sum(&x, &y);
        let gelu = json!({"kw": {"approximate": "tanh"}});
        let part = json!({"a": il * 16, "b": il * 16 + 16});
        let row = m.add("cut", vec![more.clone()], part);
        let scaled = m.add("mul", vec![row.clone(), json!(0.7)], json!({}));
        let gate = m.linear(&x, E, 16);
        let gate = m.add("gelu", vec![gate], gelu);
        let y = m.add("mul", vec![gate, scaled], json!({}));
        let y = m.linear(&y, 16, E);
        x = m.sum(&x, &y);
        // Both factors out of one row.
        let two = m.linear(&x, E, 40);
        let up = m.add("cut", vec![two.clone()], json!({"a": 0, "b": 20}));
        let gate = m.add("cut", vec![two], json!({"a": 20, "b": 40}));
        let gate = m.add("sigmoid", vec![gate], json!({}));
        let y = m.add("mul", vec![up, gate], json!({}));
        let y = m.linear(&y, 20, E);
        x = m.sum(&x, &y);
        leaked.extend([(g, 32), (row, 16)]);
        if leak {
            for (v, n) in leaked.drain(..) {
                let y = m.linear(&v, n, E);
                x = m.sum(&x, &y);
            }
        }
    }
    let x = m.add("rms_norm", vec![x], norm);
    let l = m.linear(&x, E, V);
    let form = m.form(&l);
    (m, form)
}

#[test]
fn what_is_made_together_is_found_and_gives_the_same() {
    let (m, form) = paired_parts(false);
    let f = read(&m, &form).unwrap();
    let of = |f: &Form, a: Act| f.fused.units.values().filter(|u| u.f == a).count();
    let each = |f: &Form| [Act::Sigmoid, Act::Silu, Act::GeluTanh].map(|a| of(f, a));
    assert_eq!(each(&f), [4, 2, 2]);
    // The second table, once for both layers.
    assert_eq!(f.fused.scaled.values().copied().collect::<Vec<_>>(), [0.7]);
    assert_eq!(f.fused.same.len(), 2);
    // Of the row before attention three matrices, of the next one two; largest first.
    let shared: Vec<Vec<usize>> = (f.fused.shared.values())
        .map(|all| all.iter().map(|s| f.size[s.0]).collect())
        .collect();
    assert!(shared.contains(&vec![32, 48, 16]) && shared.contains(&vec![24, 24]));
    check(&m, &form);
    let (m, form) = paired_parts(true);
    let f = read(&m, &form).unwrap();
    assert_eq!(each(&f), [2, 2, 2]);
    assert!(f.fused.scaled.is_empty() && f.fused.same.is_empty());
    check(&m, &form);
}

#[test]
fn tables_by_token_stay_in_host_memory() {
    let names = |f: &Form| -> Vec<String> {
        let all = f.in_ram.iter();
        all.map(|t| f.name(Num::Weight(t.w))).collect()
    };
    let (m, form) = paired_parts(false);
    let f = read(&m, &form).unwrap();
    assert_eq!((f.in_ram.len(), f.in_ram[0].row), (1, 32));
    let name = &names(&f)[0];
    assert!(matches!(Model::placement(name, false), Placement::Host));
    let (model, _) = load(&m, &form, Backend::cpu().unwrap());
    assert!(model.weights.get(name).is_some());
    // The model's own table and matrices do not.
    for n in ["token_embd.weight", "output.weight", "w3.weight"] {
        assert!(matches!(Model::placement(n, false), Placement::Device));
    }
    // By places made of ids; those are then no input of the graph.
    let (m, form) = grouped_parts();
    let f = read(&m, &form).unwrap();
    assert_eq!((f.in_ram.len(), f.in_ram[0].row), (1, 8));
    assert!(f.in_ram[0].hash.is_some() && f.group_inputs_len() == 0);
    // A table too short for some token stays, and so does one that another part reads as well.
    let (mut m, _) = paired_parts(false);
    let logits = json!({"v": m.parts.last().unwrap()["out"]});
    let second = |m: &Made| {
        let mut all = (m.parts.iter().enumerate()).filter(|(_, p)| p["op"] == "embedding");
        all.nth(1).unwrap().0
    };
    let w = m.parts[second(&m)]["in"][0]["w"].as_u64().unwrap();
    m.shapes[w as usize][0] = V - 1;
    assert!(read(&m, &m.form(&logits)).unwrap().in_ram.is_empty());
    let (mut m, _) = more_parts();
    let logits = json!({"v": m.parts.last().unwrap()["out"]});
    assert_eq!(read(&m, &m.form(&logits)).unwrap().in_ram.len(), 1);
    let at = second(&m);
    m.parts[at]["in"][0] = json!({"w": 0});
    assert!(read(&m, &m.form(&logits)).unwrap().in_ram.is_empty());
}

/// Two layers, each with a table by token and one by places made of the last three tokens.
fn tabled_parts() -> (Made, Json) {
    let mut m = Made::default();
    let ids = m.add("tokens", vec![], json!({}));
    let table = m.weight(&[V, E]);
    let mut x = m.add("embedding", vec![table, ids.clone()], json!({}));
    let norm = json!({"width": E, "eps": 1e-6});
    for il in 0..2 {
        let own = m.weight(&[V, 12]);
        let own = m.add("embedding", vec![own, ids.clone()], json!({}));
        let y = m.linear(&own, 12, E);
        x = m.sum(&x, &y);
        let h = m.add(
            "hash",
            vec![ids.clone()],
            json!({"n": 3, "times": [[7, 31, 1009], [5 + il, 77, 3]], "mod": [11, 13],
                   "plus": [0, 11], "end": 4}),
        );
        let rows = m.weight(&[24, 6]);
        let y = m.add("take", vec![rows, h], json!({"width": 6}));
        let y = m.linear(&y, 12, E);
        x = m.sum(&x, &y);
        let h = m.add("rms_norm", vec![x.clone()], norm.clone());
        let a = m.attention(&h, 4, 2, "half", "all");
        x = m.sum(&x, &a);
    }
    let x = m.add("rms_norm", vec![x], norm);
    let l = m.linear(&x, E, V);
    let form = m.form(&l);
    (m, form)
}

/// Two texts at once in pieces of `steps` tokens, over a stage per entry of `layers`: how many it
/// runs.
fn two_texts(
    (m, form): &(Made, Json),
    layers: &[usize],
    steps: &[usize],
    verify: bool,
) -> Result<Vec<Vec<f32>>, ModelError> {
    use crate::model::core::{Executor, Logits, SeqInput};
    let (model, _) = load(m, form, Backend::cpu().unwrap());
    let cpu = || Backend::cpu().unwrap();
    let mut from = 0;
    let mut next = |n: usize| {
        from += n;
        (cpu(), from - n..from)
    };
    let stages = layers.iter().map(|&n| next(n)).collect();
    let mut e = Executor::new_staged(model, stages, 8, 2, 0)?;
    if verify {
        e.enable_spec(4)?;
    }
    let blocks = [[0u32, 1], [2, 3]];
    let mut got = vec![Vec::new(); 2];
    let mut at = 0;
    for &n in steps {
        let one = |s: usize| SeqInput {
            tokens: &TEXTS[s][at..at + n],
            n_past: at,
            blocks: &blocks[s],
            ring: 0,
            logits: Logits::All,
            media: None,
        };
        let g = Group {
            slot: 0,
            seqs: vec![one(0), one(1)],
            verify,
        };
        let rows = e.step(&[g])?.rows;
        for (i, row) in rows.into_iter().enumerate() {
            got[i / n].extend(row);
        }
        at += n;
    }
    Ok(got)
}

const TEXTS: [[u32; 12]; 2] = [
    [3, 4, 7, 2, 9, 6, 5, 4, 1, 1, 8, 2],
    [5, 1, 0, 6, 3, 3, 2, 8, 9, 4, 7, 7],
];

#[test]
fn tables_in_host_memory_serve_layers_on_two_devices() {
    let made = tabled_parts();
    let f = read(&made.0, &made.1).unwrap();
    assert_eq!((f.in_ram.len(), f.layers.len()), (4, 2));
    check(&made.0, &made.1);
    let want = TEXTS.map(|t| plain(&f, &made.0, &t.map(|i| i as usize)).concat());
    for layers in [&[2][..], &[1, 1]] {
        for steps in [&[12][..], &[5, 1, 1, 3, 2]] {
            let got = two_texts(&made, layers, steps, false).unwrap();
            for (g, w) in got.iter().zip(&want) {
                let big = w.iter().fold(0f32, |m, x| m.max(x.abs()));
                assert_eq!(g.len(), w.len());
                let off = g.iter().zip(w).map(|(a, b)| (a - b).abs());
                assert!(
                    off.fold(0f32, f32::max) < 2e-3 * big,
                    "{layers:?} {steps:?}"
                );
            }
        }
    }
}

/// A step that checks drafts would need every draft's own tokens before it.
#[test]
fn a_table_by_places_takes_no_drafts() {
    let e = two_texts(&tabled_parts(), &[2], &[4], true).unwrap_err();
    assert!(e.to_string().contains("looks at the tokens before"), "{e}");
}

#[test]
fn a_delta_rule_is_found_with_what_is_around_it() {
    for (i, r) in RULES.into_iter().enumerate() {
        let (m, form) = learning_parts(r, false);
        let f = read(&m, &form).unwrap();
        assert_eq!((f.fused.learns.len(), f.fused.gated.len()), (2, 2), "{i}");
        // In order where a matrix each makes the rows and key heads are shared.
        let ordered = r.one && r.each > 1;
        assert!(f.fused.learns.values().all(|l| l.ordered == ordered), "{i}");
        assert_eq!(f.fused.orders.len(), if ordered { 16 } else { 0 }, "{i}");
        assert!(f.fused.learns.values().all(|l| l.gates.is_none() == r.wide));
        // The whole layer where one matrix makes the row and the tables are square.
        let whole = r.one && r.keys == r.width && !r.wide;
        assert_eq!(f.fused.rules.len(), if whole { 2 } else { 0 }, "{i}");
        let hp = check(&m, &form).hp;
        assert_eq!((hp.is_recurrent(1), hp.has_slot_state()), (whole, true));
        assert_eq!(hp.arch.own_states(1).is_empty(), whole);
        if whole {
            assert_eq!(hp.arch.sigmoid_gate(), !r.silu);
            assert_eq!(
                hp.ssm_state_ne(),
                [r.width, r.width, r.keyed * r.each].map(|n| n as i64)
            );
            // A joined run is one matrix only where its parts load side by side.
            let order: Vec<String> = f.in_order().into_iter().map(|n| f.name(n)).collect();
            let at = order
                .iter()
                .position(|n| n == "blk.1.attn_gate.weight")
                .unwrap();
            let run = [
                "blk.1.attn_gate.weight",
                "blk.1.ssm_alpha.weight",
                "blk.1.ssm_beta.weight",
            ];
            assert_eq!(order[at..at + 3], run);
            assert_eq!(order.len(), f.tensors().len());
        }
        check_long(&m, &form, Backend::cpu().unwrap());
    }
}

/// `--dense-fp8`, `--hc-fp8` and `--head-fp8` with a form: which matrices get a copy says the form,
/// not their names, and a copy has the numbers its weight loads with.
#[test]
fn matrices_get_copies_by_what_they_do() {
    use crate::hf::dense_fp8::{Kind, copy_names, listed};
    let floats = |b: &[u8]| -> Vec<f32> {
        let all = b.as_chunks().0.iter();
        all.map(|b| f32::from_le_bytes(*b)).collect()
    };
    // Those with rows of whole blocks of 64: the outputs', whose columns load in another order,
    // and a whole layer's or not.
    for (r, own) in [(RULES[0], true), (RULES[4], false)] {
        let (m, form) = learning_parts(r, false);
        let dir = tempfile::tempdir().unwrap();
        m.write(dir.path(), &form);
        let opts = crate::hf::OpenOptions {
            form: Some(dir.path().into()),
            dense_fp8: true,
            head_fp8: true,
            hc_fp8: true,
            ..Default::default()
        };
        let gguf = GgufFile::open_with(dir.path(), &opts).unwrap();
        let names = listed(&gguf);
        assert_eq!(names.len(), 2);
        assert_eq!(names.contains(&"blk.1.ssm_out.weight".to_string()), own);
        // The rates' small matrices only in int8, as by hand.
        let small = |n: &String| n.contains("ssm_alpha") || n.contains("ssm_beta");
        assert!(!names.iter().any(small), "{names:?}");
        let cpu = Backend::cpu().unwrap();
        let model = Model::load(&gguf, |_| cpu.buffer_type()).unwrap();
        let of = |n: &str| model.weights.get(n).unwrap().host_bytes().unwrap();
        for name in names {
            let (codes, scales) = copy_names(&name);
            let (want, by) = (floats(of(&name)), floats(of(&scales)));
            let row = want.len() / by.len();
            for (i, (&c, w)) in of(&codes).iter().zip(&want).enumerate() {
                let got = crate::model::fp8::e4m3_to_f32(c) * by[i / row];
                let near = (w.abs() / 16.0).max(by[i / row] / 512.0);
                assert!((got - w).abs() <= near * 1.001, "{name} {i}: {got} {w}");
            }
        }
    }
    // The mixers' matrices are of `--hc-fp8`, the head's of `--head-fp8`; no router, no score of
    // chosen groups and no matrix behind a hashed table is of any.
    let (m, form) = streamed_parts(false);
    let f = read(&m, &form).unwrap();
    let [dense, mixers, head] = [Kind::Dense, Kind::Mixer, Kind::Head].map(|k| f.copied(k));
    assert_eq!(head, ["output.weight"]);
    assert_eq!(mixers.len(), 2 * f.fused.mixes.len());
    let parts = |n: &String| n.contains("hc_") && (n.contains("_down.") || n.contains("_up."));
    assert!(mixers.iter().all(parts));
    let has = |x: &str| dense.iter().any(|n| n.ends_with(x));
    assert!(
        has(".attn_q.weight") && has(".attn_output.weight"),
        "{dense:?}"
    );
    let none = ["indexer", "ple_", "gate_inp", "hc_", "_exps"];
    let bad = |n: &&String| *n == "output.weight" || none.iter().any(|x| n.contains(x));
    assert_eq!(dense.iter().find(bad), None);
}

#[test]
fn a_delta_rule_whose_parts_others_read_stays_as_it_is_written() {
    let (m, form) = learning_parts(RULES[0], true);
    let f = read(&m, &form).unwrap();
    assert_eq!((f.fused.learns.len(), f.fused.gated.len()), (0, 2));
    assert!(f.fused.orders.is_empty());
    check(&m, &form);
    // A weight both layers read has one order for both: none.
    let (mut m, _) = learning_parts(RULES[0], false);
    let logits = m.parts.last().unwrap()["out"].clone();
    let out = |m: &Made| -> Vec<usize> {
        let all = m.parts.iter().enumerate();
        let is = |p: &Json| p["op"] == "linear" && p["in"][1]["w"].is_u64();
        all.filter(|(_, p)| is(p)).map(|(i, _)| i).collect()
    };
    let lines = out(&m);
    let (first, second) = (lines[1], lines[lines.len() / 2 + 1]);
    assert_eq!(m.parts[first]["op"], m.parts[second]["op"]);
    m.parts[second]["in"][1] = m.parts[first]["in"][1].clone();
    let mut form = m.form(&json!({"v": logits}));
    form["context"] = json!(128);
    let f = read(&m, &form).unwrap();
    assert_eq!(f.fused.learns.len(), 2);
    assert!(f.fused.orders.is_empty() && f.fused.learns.values().all(|l| !l.ordered));
    check(&m, &form);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn a_delta_rule_gives_the_same_on_a_gpu() {
    use crate::ggml::{DeviceKind, device_by_kind};
    for r in RULES {
        let (m, form) = learning_parts(r, false);
        for long in [false, true] {
            let gpu = (device_by_kind(DeviceKind::Gpu)).expect("no GPU device");
            match long {
                false => drop(check_on(&m, &form, gpu.init().unwrap())),
                true => check_long(&m, &form, gpu.init().unwrap()),
            }
        }
    }
}

/// Four residual streams in two layers: a mixer before every block, gated attention to groups of
/// four tokens a score of its own chooses, and experts, the first layer's beside a feed-forward
/// every token goes through and with gate and up in one stack, the second one's alone and apart.
/// `leak`: something else reads a gate of the last mixer, a router's sum and the mean of a group.
fn streamed_parts(leak: bool) -> (Made, Json) {
    const N: usize = 4;
    let mut m = Made::default();
    let ids = m.add("tokens", vec![], json!({}));
    let table = m.weight(&[V, E]);
    let start = m.add("embedding", vec![table, ids.clone()], json!({}));
    let none = || json!({});
    let act = |m: &mut Made, f: &str, x: &Json| m.add(f, vec![x.clone()], none());
    let times = |m: &mut Made, x: &Json, by: f32| m.add("mul", vec![x.clone(), json!(by)], none());
    let normed = |m: &mut Made, x: &Json, width: usize| {
        let how = json!({"width": width, "eps": 1e-6});
        let y = m.add("rms_norm", vec![x.clone()], how.clone());
        let w = m.weight(&[width]);
        m.add("mul", vec![y, w], json!({"width": width}))
    };
    // The row a block reads of the streams, and its factor per stream.
    let mixer = |m: &mut Made, res: &Json, one: bool, ends: bool| {
        let how = json!({"width": E, "eps": 1e-6});
        let mut y = m.add("rms_norm", vec![res.clone()], how);
        if one {
            y = m.add("repeat", vec![y], json!({"n": N}));
        }
        let w = m.weight(&[N * E]);
        let xn = m.add("mul", vec![y, w], json!({"width": N * E}));
        let lo = m.linear(&xn, N * E, 8);
        let lo = times(m, &lo, 0.25);
        let lo = act(m, "silu", &lo);
        let gate = m.linear(&lo, 8, N * E);
        let gate = act(m, "sigmoid", &gate);
        let y = m.add("mul", vec![gate.clone(), xn.clone()], none());
        let y = m.add("fold", vec![y], json!({"n": N}));
        let factors = (!ends).then(|| {
            let f = m.linear(&xn, N * E, N);
            let f = times(m, &f, 0.25);
            act(m, "sigmoid", &f)
        });
        (times(m, &y, 0.25), factors, gate)
    };
    let combine = |m: &mut Made, res: &Json, out: &Json, factors: Json, one: bool| {
        let y = m.add("repeat", vec![out.clone()], json!({"n": N}));
        let y = m.add("mul", vec![y, factors], json!({"stand": E}));
        let y = times(m, &y, 2.0);
        match one {
            true => m.add("add", vec![y, res.clone()], json!({"tile": N})),
            false => m.sum(res, &y),
        }
    };
    let turned = |m: &mut Made, x: &Json, offset: i64| {
        let y = normed(m, x, 8);
        let turn = json!({"width": 8, "dims": 8, "pairs": "half", "every": 1, "scale": 1.0,
                          "offset": offset, "freq": [{"freq": "apart", "from": 0}]});
        m.add("rotate", vec![y], turn)
    };
    m.numbers.insert(
        "apart".into(),
        json!({"shape": [4], "values": [1.0, 0.1, 0.01, 0.001]}),
    );
    // Rows of a hashed table into the streams, and what they get of it at once.
    let memory = |m: &mut Made, ids: &Json, res: &Json| {
        let each = |m: &mut Made, x: &Json| {
            let y = m.add(
                "rms_norm",
                vec![x.clone()],
                json!({"width": E, "eps": 1e-6}),
            );
            let w = m.weight(&[N * E]);
            m.add("mul", vec![y, w], json!({"width": N * E, "stand": 1}))
        };
        let (a, b, c) = (4_295_158_889_763_781_i64, 77, 1_270_917_961_434_445_i64);
        let h = m.add(
            "hash",
            vec![ids.clone()],
            json!({"n": 3, "times": [[a, b, 0], [a, b, 0], [a, b, c], [a, b, c]],
                   "mod": [11, 13, 7, 9], "plus": [0, 11, 24, 31], "end": 4}),
        );
        let rows = m.weight(&[40, 8]);
        let rows = m.add("take", vec![rows, h], json!({"width": 8}));
        let key = m.linear(&rows, 32, N * E);
        let key = each(m, &key);
        let value = m.linear(&rows, 32, E);
        let query = each(m, res);
        let s = m.add("mul", vec![key, query], none());
        let s = m.add("sum", vec![s], json!({"width": E}));
        let s = times(m, &s, 0.25);
        let root = act(m, "abs", &s);
        let root = m.add("clamp", vec![root], json!({"args": [1e-6]}));
        let root = act(m, "sqrt", &root);
        let sign = act(m, "sign", &s);
        let g = m.add("mul", vec![root, sign], none());
        let g = act(m, "sigmoid", &g);
        let into = m.add("repeat", vec![value], json!({"n": N}));
        let into = m.add("mul", vec![into, g], json!({"stand": E}));
        let y = each(m, &into);
        let w = m.weight(&[N * E, 1, 4]);
        let y = m.add("short_conv", vec![y, w], json!({"n": 4, "step": 3}));
        let y = act(m, "silu", &y);
        let y = m.sum(&into, &y);
        (m.sum(res, &y), into)
    };
    let mut res = start;
    let mut leaked = Vec::new();
    for il in 0..2 {
        let (h, factors, _) = mixer(&mut m, &res, il == 0, false);
        let cut = |m: &mut Made, x: &Json, a: usize, b: usize, width: usize| {
            m.add(
                "cut",
                vec![x.clone()],
                json!({"a": a, "b": b, "width": width}),
            )
        };
        let both = m.linear(&h, E, 64);
        let q = cut(&mut m, &both, 0, 8, 16);
        let q = turned(&mut m, &q, 0);
        let k = m.linear(&h, E, 16);
        let k = turned(&mut m, &k, 0);
        let v = m.linear(&h, E, 16);
        let score = m.linear(&h, E, 40);
        let iq = cut(&mut m, &score, 0, 32, 40);
        let iq = turned(&mut m, &iq, 0);
        let ik = cut(&mut m, &score, 32, 40, 40);
        let ik = m.add("recent", vec![ik], json!({"n": 4}));
        let ik = m.add("sum", vec![ik], json!({"width": 4}));
        let ik = times(&mut m, &ik, 0.25);
        leaked.push((ik.clone(), 8));
        let ik = turned(&mut m, &ik, -3);
        let how = json!({"n": 4, "stored": 2, "scale": (0.125f32).sqrt(), "sees": "all",
                         "choose": {"q": 3, "k": 4, "heads": 4, "scale": (0.125f32).sqrt(),
                                    "largest": 2, "every": 4, "rest": true}});
        let a = m.add("attention", vec![q, k, v, iq, ik], how);
        let g = cut(&mut m, &both, 8, 16, 16);
        let g = act(&mut m, "sigmoid", &g);
        let a = m.add("mul", vec![a, g], none());
        let a = m.linear(&a, 32, E);
        res = combine(&mut m, &res, &a, factors.unwrap(), il == 0);
        let (h, factors, _) = mixer(&mut m, &res, false, false);
        let l = m.linear(&h, E, 5);
        let l = m.add("softmax", vec![l], json!({"width": 5}));
        let top = m.add("top", vec![l.clone()], json!({"n": 2}));
        let share = m.add("take", vec![l, top.clone()], none());
        let sum = m.add("sum", vec![share.clone()], json!({"width": 2}));
        leaked.push((sum.clone(), 1));
        let share = m.add("div", vec![share, sum], json!({"stand": 2}));
        let stack = |m: &mut Made, x: &Json, from: usize, to: usize| {
            let w = m.weight(&[5, to, from]);
            m.add(
                "expert_linear",
                vec![x.clone(), w, top.clone()],
                json!({"n": 2}),
            )
        };
        let (gate, up) = if il == 0 {
            let two = stack(&mut m, &h, E, 48);
            (cut(&mut m, &two, 0, 24, 48), cut(&mut m, &two, 24, 48, 48))
        } else {
            (stack(&mut m, &h, E, 24), stack(&mut m, &h, E, 24))
        };
        let gate = act(&mut m, "silu", &gate);
        let y = m.add("mul", vec![gate, up], none());
        let y = stack(&mut m, &y, 24, E);
        let y = m.add("mul", vec![y, share], json!({"stand": E}));
        let mut y = m.add("fold", vec![y], json!({"n": 2}));
        if il == 0 {
            let (gate, up) = (m.linear(&h, E, 24), m.linear(&h, E, 24));
            let gate = act(&mut m, "silu", &gate);
            let z = m.add("mul", vec![gate, up], none());
            let z = m.linear(&z, 24, E);
            let g = m.linear(&h, E, 1);
            let g = act(&mut m, "sigmoid", &g);
            let z = m.add("mul", vec![z, g], json!({"stand": E}));
            y = m.sum(&y, &z);
        }
        res = combine(&mut m, &res, &y, factors.unwrap(), false);
        if il == 0 {
            let (all, into) = memory(&mut m, &ids, &res);
            res = all;
            leaked.push((into, N * E));
        }
    }
    let (mut x, _, gate) = mixer(&mut m, &res, false, true);
    leaked.push((gate, N * E));
    if leak {
        for (v, n) in leaked {
            let y = m.linear(&v, n, E);
            x = m.sum(&x, &y);
        }
    }
    let l = m.linear(&x, E, V);
    let form = m.form(&l);
    (m, form)
}

/// Mixers, sums into the streams, mixtures and attentions found, and the parts left.
fn found(f: &Form) -> ([usize; 4], usize) {
    let g = &f.fused;
    let n = [
        g.mixes.len(),
        g.combines.len(),
        g.experts.len(),
        g.attends.len(),
    ];
    (n, f.ops.len() - g.inner.len())
}

#[test]
fn streams_experts_and_chosen_groups_are_found_and_give_the_same() {
    let (m, form) = streamed_parts(false);
    let f = read(&m, &form).unwrap();
    assert_eq!(found(&f).0, [5, 4, 2, 2]);
    assert!(f.fused.memory.is_some() && f.fused.flat.is_empty());
    let hp = check(&m, &form).hp;
    assert_eq!((hp.n_layer, hp.n_expert, hp.n_expert_used), (2, 5, 2));
    assert_eq!(hp.arch.residual_streams(), 4);
    // The groups' keys are in the index, not in heads of the cache or carried from token to token.
    assert_eq!(hp.kv_dims(1), (8, 2));
    assert_eq!((hp.arch.index_dim(), hp.arch.pool_key_rows()), (8, 4));
    assert!(hp.arch.indexed(1));
    // And of the last tokens the engine keeps what the table's convolution reads.
    assert!((0..2).all(|il| hp.arch.own_states(il).is_empty()));
    let conv = hp.arch.token_conv(&hp).unwrap();
    assert_eq!((conv.layer, conv.history, conv.n_hist), (0, 9, 2));
    assert!(
        (hp.rope_freq_base - 1e4).abs() < 1.0,
        "{}",
        hp.rope_freq_base
    );
    // One value goes across, all streams of it.
    assert!(f.starts_alone(1) && f.apart(1));
    // Numbers under another layer's name would lie on the other card.
    let mut wrong = f.clone();
    let named = |m: &&mut String| m.starts_with("blk.1.hc_attn_norm");
    let name = wrong.fused.names.values_mut().find(named).unwrap();
    *name = name.replace("blk.1.", "blk.0.");
    assert!(!wrong.apart(1));
    check_long(&m, &form, Backend::cpu().unwrap());
}

#[test]
fn groups_whose_parts_others_read_stay_as_they_are_written() {
    let (m, form) = streamed_parts(true);
    let f = read(&m, &form).unwrap();
    // The last mixer, both mixtures and both attentions; the other mixers and all sums are left.
    assert_eq!(found(&f).0, [4, 4, 0, 0]);
    assert!(f.fused.memory.is_none());
    check(&m, &form);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn streams_experts_and_chosen_groups_give_the_same_on_a_gpu() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let gpu = || {
        (device_by_kind(DeviceKind::Gpu))
            .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
            .expect("no GPU device")
            .init()
            .unwrap()
    };
    for leak in [false, true] {
        let (m, form) = streamed_parts(leak);
        check_on(&m, &form, gpu());
        check_long(&m, &form, gpu());
    }
}

/// How [`mixed`] makes the shares of the two experts it picks.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Order {
    /// The softmax of all values, the picked ones of it, over their sum.
    ShareFirst,
    /// The softmax of the picked values.
    PickFirst,
    /// As `ShareFirst`, not divided by their sum.
    NotDivided,
    /// As `PickFirst`, the picked values times a factor.
    Factor,
    /// As `PickFirst`, plus a number of each place.
    PerPlace,
    /// As `PickFirst`, plus a number of each expert that the pick does not see.
    PerExpert,
    /// As `PickFirst`, picked by values something was added to, as noise is.
    PickedByOthers,
}

/// Two layers of attention and a mixture of six experts, two of them picked.
fn mixed(order: Order) -> (Made, Json) {
    let mut m = Made::default();
    let t = m.add("tokens", vec![], json!({}));
    let w = m.weight(&[V, E]);
    let mut x = m.add("embedding", vec![w, t], json!({}));
    for _ in 0..2 {
        let a = m.attention(&x, 4, 2, "half", "all");
        x = m.sum(&x, &a);
        let l = m.linear(&x, E, 6);
        let softmax = |m: &mut Made, x: &Json, n: usize| {
            m.add("softmax", vec![x.clone()], json!({"width": n}))
        };
        let top = |m: &mut Made, x: &Json| m.add("top", vec![x.clone()], json!({"n": 2}));
        let take = |m: &mut Made, x: &Json, ids: &Json| {
            m.add("take", vec![x.clone(), ids.clone()], json!({}))
        };
        let (ids, share) = match order {
            Order::ShareFirst | Order::NotDivided => {
                let s = softmax(&mut m, &l, 6);
                let ids = top(&mut m, &s);
                let s = take(&mut m, &s, &ids);
                if order == Order::NotDivided {
                    (ids, s)
                } else {
                    let sum = m.add("sum", vec![s.clone()], json!({"width": 2}));
                    (ids, m.add("div", vec![s, sum], json!({"stand": 2})))
                }
            }
            _ => {
                let more = |m: &mut Made, x: &Json, n: usize| {
                    let w = m.weight(&[n]);
                    m.add("add", vec![x.clone(), w], json!({"width": n}))
                };
                let ids = match order {
                    Order::PickedByOthers => {
                        let y = more(&mut m, &l, 6);
                        top(&mut m, &y)
                    }
                    _ => top(&mut m, &l),
                };
                let from = match order {
                    Order::PerExpert => more(&mut m, &l, 6),
                    _ => l,
                };
                let s = take(&mut m, &from, &ids);
                let s = match order {
                    Order::Factor => m.add("mul", vec![s, json!(0.5)], json!({})),
                    Order::PerPlace => more(&mut m, &s, 2),
                    _ => s,
                };
                (ids, softmax(&mut m, &s, 2))
            }
        };
        let stack = |m: &mut Made, x: &Json, from: usize, to: usize| {
            let w = m.weight(&[6, to, from]);
            let ins = vec![x.clone(), w, ids.clone()];
            m.add("expert_linear", ins, json!({"n": 2}))
        };
        let gate = stack(&mut m, &x, E, 24);
        let gate = m.add("silu", vec![gate], json!({}));
        let up = stack(&mut m, &x, E, 24);
        let y = m.add("mul", vec![gate, up], json!({}));
        let y = stack(&mut m, &y, 24, E);
        let y = m.add("mul", vec![y, share], json!({"stand": E}));
        let y = m.add("fold", vec![y], json!({"n": 2}));
        x = m.sum(&x, &y);
    }
    let l = m.linear(&x, E, V);
    let form = m.form(&l);
    (m, form)
}

/// Of the picked values `l`, softmax, pick and divide give `(e^l / S) / Σ(e^l / S)` with `S` the
/// sum of all `e^l`; it cancels, and what is left, `e^l / Σ e^l`, is the softmax of the picked
/// values. Both pick the same, since `e^l` grows with `l`. That ends where the two softmaxes see
/// other values than the pick, or where nothing divides by the picked shares' sum: those forms
/// stay as they are written. All seven are compared with the plain computation.
#[test]
fn a_mixture_is_the_same_whether_it_picks_or_takes_shares_first() {
    use Order::*;
    let numbers = |order| {
        let (m, form) = mixed(order);
        let (model, mut backend) = load(&m, &form, Backend::cpu().unwrap());
        let mut state = model.new_state(backend.buffer_type(), 64).unwrap();
        let ids: Vec<u32> = (0..9).map(|i| (i * i + 3) % V as u32).collect();
        model
            .forward(&mut backend, &mut None, &mut state, &ids, true)
            .unwrap()
    };
    for order in [ShareFirst, PickFirst] {
        let (m, form) = mixed(order);
        assert_eq!(read(&m, &form).unwrap().fused.experts.len(), 2, "{order:?}");
        let hp = check(&m, &form).hp;
        assert_eq!((hp.n_expert, hp.n_expert_used), (6, 2));
    }
    // Found, both are one computation.
    let same = numbers(ShareFirst);
    assert!(same == numbers(PickFirst));
    for order in [NotDivided, Factor, PerPlace, PerExpert, PickedByOthers] {
        let (m, form) = mixed(order);
        let f = read(&m, &form).unwrap();
        assert!(
            f.fused.experts.is_empty() && f.fused.kind.is_none(),
            "{order:?}"
        );
        check(&m, &form);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn a_mixture_that_picks_first_gives_the_same_on_a_gpu() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let gpu = || {
        (device_by_kind(DeviceKind::Gpu))
            .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
            .expect("no GPU device")
            .init()
            .unwrap()
    };
    for order in [Order::ShareFirst, Order::PickFirst, Order::Factor] {
        let (m, form) = mixed(order);
        check_on(&m, &form, gpu());
    }
}

/// `m`'s model steered by a vector of its own per layer: the plain computation with the vector
/// (`project`: less the part of the row along it) in every row of `writes`, the sum itself or, with
/// streams, the row that is added.
fn check_steered(m: &Made, form: &Json, writes: &[Val], backend: Backend) {
    use crate::model::core::cvec::{ControlVector, Mode, Options};
    let (mut model, mut backend) = load(m, form, backend);
    let gpu = !backend.buffer_type().is_host();
    let f = read(m, form).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let make = crate::model::nemochonk::tiny::control_vector_for;
    let ids: Vec<u32> = (0..17).map(|i| (i * i + 3) % V as u32).collect();
    let stock = plain(&f, m, &ids.iter().map(|&i| i as usize).collect::<Vec<_>>()).concat();
    for mode in [Mode::Add, Mode::Project] {
        let o = Options {
            path: make(dir.path(), 1, E as i64, f.layers.len()),
            scale: 1.0,
            layers: None,
            mode: Some(mode),
            default_on: true,
            override_weights: false,
        };
        let v = ControlVector::open(&o, &model.hp, "form").unwrap();
        model.set_control_vector(Some(&v)).unwrap();
        let c = 2.0;
        let dirs: Vec<Vec<f32>> = (0..f.layers.len())
            .map(|il| {
                let v = (0..E).map(|i| (((i + il + 1) * 48) % 101) as f32 / 50.0 - 1.0);
                v.collect()
            })
            .collect();
        let mut all = Plain {
            f: &f,
            m,
            made: Vec::new(),
            scores: HashMap::new(),
            carried: HashMap::new(),
        };
        for at in 0..f.ops.len() {
            let mut rows: Vec<Vec<f32>> = (ids.iter().enumerate())
                .map(|(p, &id)| all.part(at, p, id as usize))
                .collect();
            if writes.contains(&at) {
                let v = &dirs[f.layer_of(at).unwrap()];
                for (p, row) in rows.iter_mut().enumerate() {
                    let out: Vec<f32> = match f.known.writes.get(&at) {
                        Some(&x) => row
                            .iter()
                            .zip(&all.made[x][p])
                            .map(|(r, x)| r - x)
                            .collect(),
                        None => row.clone(),
                    };
                    let by = match mode {
                        Mode::Add => c,
                        Mode::Project => -c * dot(&out, v) / dot(v, v).sqrt(),
                    };
                    row.iter_mut().zip(v).for_each(|(r, v)| *r += by * v);
                }
            }
            all.made.push(rows);
        }
        let want = all.made.pop().unwrap().concat();
        let far = |a: &[f32], b: &[f32]| {
            let d = a.iter().zip(b).map(|(a, b)| (a - b).abs());
            d.fold(0f32, f32::max)
        };
        let big = want.iter().fold(0f32, |m, x| m.max(x.abs()));
        // More than ten times what rounding may.
        let moved = far(&want, &stock);
        let limit = if gpu { 1e-2 } else { 1e-3 };
        assert!(
            moved > 10.0 * limit * big,
            "{mode:?}: only {moved} of {big}"
        );
        let mut state = model.new_state(backend.buffer_type(), 64).unwrap();
        state.set_steer(c);
        let mut alloc = None;
        // All rows; in pieces; and the last row alone, where the last layer is cropped to it.
        for (pieces, every) in [(&[17][..], true), (&[9, 1, 7], true), (&[17], false)] {
            state.reset();
            let (mut at, mut got) = (0, Vec::new());
            for n in pieces {
                let step = &ids[at..at + n];
                let l = model.forward(&mut backend, &mut alloc, &mut state, step, every);
                got.extend(l.unwrap());
                at += n;
            }
            let want = &want[want.len() - got.len()..];
            let d = far(&got, want);
            assert!(d < limit * big, "{mode:?} {pieces:?} {every}: {d} of {big}");
        }
    }
}

fn steered_on(gpu: impl Fn() -> Backend) {
    for (leak, n) in [(false, 2), (true, 4)] {
        let (m, form) = learning_parts(RULES[0], leak);
        let f = read(&m, &form).unwrap();
        let writes: Vec<Val> = f.known.writes.keys().copied().collect();
        // Every sum of the rows, and nothing before the first or behind the last one.
        let sums = (f.ops.iter().enumerate()).filter(|(_, o)| match **o {
            Op::Pair {
                how: Two::Add,
                a,
                b,
                ..
            } => f.size[a] == E && f.size[b] == E,
            _ => false,
        });
        assert_eq!(writes, sums.map(|(at, _)| at).collect::<Vec<_>>());
        assert_eq!(writes.len(), n);
        check_steered(&m, &form, &writes, gpu());
    }
    let (m, form) = streamed_parts(false);
    let f = read(&m, &form).unwrap();
    assert!(f.known.writes.is_empty() && f.known.no_writes.is_none());
    let outs: Vec<Val> = f.fused.combines.values().map(|c| c.out).collect();
    assert_eq!(outs.len(), 4);
    check_steered(&m, &form, &outs, gpu());
}

#[test]
fn a_control_vector_acts_on_every_row_that_is_added() {
    steered_on(|| Backend::cpu().unwrap());
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn a_control_vector_acts_the_same_on_a_gpu() {
    use crate::ggml::{DeviceKind, device_by_kind};
    steered_on(|| {
        (device_by_kind(DeviceKind::Gpu))
            .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
            .expect("no GPU device")
            .init()
            .unwrap()
    });
}

/// Layers that do more to their row than add to it take no vector, and say why.
#[test]
fn a_control_vector_needs_rows_that_are_only_added_to() {
    use crate::model::core::arch::Arch;
    let layer = |ends: &dyn Fn(&mut Made, &Json, &Json) -> Json| {
        let mut m = Made::default();
        let ids = m.add("tokens", vec![], json!({}));
        let table = m.weight(&[V, E]);
        let mut x = m.add("embedding", vec![table, ids], json!({}));
        x = m.add("mul", vec![x, json!(2.0)], json!({}));
        for _ in 0..2 {
            let w = m.weight(&[E, 1, 4]);
            let y = m.add("short_conv", vec![x.clone(), w], json!({"n": 4}));
            x = ends(&mut m, &x, &y);
        }
        let l = m.linear(&x, E, V);
        let form = m.form(&l);
        read(&m, &form).unwrap()
    };
    let f = layer(&|m, x, y| m.sum(x, y));
    assert!(f.control_vectors() && f.known.writes.len() == 2);
    // The norm of the sum is what goes on.
    let f = layer(&|m, x, y| {
        let y = m.sum(x, y);
        m.add("rms_norm", vec![y], json!({"width": E, "eps": 1e-6}))
    });
    assert!(!f.control_vectors());
    let why = f.no_control_vectors();
    assert!(why.contains("layer 0 does more to its input"), "{why}");
    // No sum with the row itself.
    let f = layer(&|m, _, y| m.add("silu", vec![y.clone()], json!({})));
    assert!(f.no_control_vectors().contains("was not found"));
}
