//! `form.json` read into a [`Form`], part by part. What has no graph is refused by name.

use std::collections::{BTreeMap, HashMap};

use serde_json::Value as Json;

use super::carried::delta_table;
use super::folds::{self, Arg, Fold};
use super::parts::*;

/// Why a form does not run here: the part and what about it.
pub(super) fn refuse<T>(what: impl std::fmt::Display) -> Result<T, String> {
    Err(format!(
        "the model has {what}, which Legion has no graph for"
    ))
}

fn uint(p: &Json, k: &str) -> Result<usize, String> {
    p.get(k)
        .and_then(Json::as_u64)
        .map(|v| v as usize)
        .ok_or_else(|| format!("form.json: a part without a whole number `{k}`"))
}

/// A number, or an infinity by its name.
fn float(v: &Json) -> Option<f64> {
    v.as_f64().or(match v.as_str() {
        Some("inf") => Some(f64::INFINITY),
        Some("-inf") => Some(f64::NEG_INFINITY),
        _ => None,
    })
}

fn num(p: &Json, k: &str) -> Result<f32, String> {
    p.get(k)
        .and_then(float)
        .map(|v| v as f32)
        .ok_or_else(|| format!("form.json: a part without a number `{k}`"))
}

/// The settings of its own a function has, none if they are empty.
fn settings<'j>(p: &'j Json, k: &str) -> Option<&'j Json> {
    p.get(k).filter(|v| match v {
        Json::Array(a) => !a.is_empty(),
        Json::Object(o) => !o.is_empty(),
        _ => true,
    })
}

/// Rows behind a table of positions, for the tokens a step computes past the end of the longest
/// text and drops (drafts, padding).
const SPARE_ROWS: usize = 1024;

/// Every kind of part with a graph here, and what may be said about it. Anything else about a
/// part is refused: it would change what the part does.
const KNOWN: [(&str, &[&str]); 49] = [
    ("tokens", &[]),
    ("embedding", &[]),
    ("positions", &["offset", "held"]),
    ("linear", &["turned"]),
    ("expert_linear", &["n", "turned"]),
    ("rms_norm", &["width", "eps"]),
    ("layer_norm", &["width", "eps"]),
    (
        "rotate",
        &["width", "dims", "pairs", "freq", "scale", "offset", "every"],
    ),
    ("cut", &["a", "b", "width"]),
    ("join", &["widths"]),
    ("repeat", &["n"]),
    ("turn", &["a", "b", "d"]),
    ("softmax", &["width"]),
    ("sum", &["width"]),
    ("fold", &["n"]),
    ("top", &["n", "width"]),
    ("take", &["of", "width"]),
    ("only", &["width", "others", "fill"]),
    ("drop", &["above"]),
    ("mul", &["width", "stand", "tile"]),
    ("add", &["width", "stand", "tile"]),
    ("sub", &["width", "stand", "tile"]),
    ("div", &["width", "stand", "tile"]),
    (
        "attention",
        &[
            "n", "stored", "scale", "sees", "slope", "sink", "choose", "also",
        ],
    ),
    ("tables", &["a", "m", "b"]),
    ("places", &[]),
    ("hash", &["n", "times", "mod", "plus", "end"]),
    ("sign", &["args", "kw"]),
    ("step", &["args", "kw"]),
    ("expm1", &["args", "kw"]),
    ("score_mass", &[]),
    ("clamp", &["args", "kw"]),
    ("silu", &["args", "kw"]),
    ("sigmoid", &["args", "kw"]),
    ("relu", &["args", "kw"]),
    ("tanh", &["args", "kw"]),
    ("gelu", &["args", "kw"]),
    ("softplus", &["args", "kw"]),
    ("exp", &["args", "kw"]),
    ("sqrt", &["args", "kw"]),
    ("abs", &["args", "kw"]),
    ("log", &["args", "kw"]),
    ("reciprocal", &["args", "kw"]),
    ("block_linear", &["n", "turned"]),
    ("recent", &["n"]),
    ("short_conv", &["n", "step"]),
    (
        "scan",
        &["heads", "width", "depth", "groups", "timed", "rate"],
    ),
    ("delta", &["heads", "keys", "width", "scale", "wide"]),
    // Carried from token to token; `states` says so better.
    ("state", &[]),
];

/// Refuses parts of other kinds, in one message. The rarest come first: they say what is special
/// about the model, where the common ones (products, views) are only what it is made of.
fn no_strangers(parts: &[Json]) -> Result<(), String> {
    let known = |n: &str| KNOWN.iter().any(|k| k.0 == n);
    let mut names: Vec<(usize, &str)> = Vec::new();
    for p in parts {
        let name = p.get("op").and_then(Json::as_str).unwrap_or_default();
        match names.iter_mut().find(|(_, n)| *n == name) {
            _ if known(name) => {}
            Some((count, _)) => *count += 1,
            None => names.push((1, name)),
        }
    }
    if names.is_empty() {
        return Ok(());
    }
    names.sort_by_key(|(count, _)| *count);
    let more = match names.len().saturating_sub(8) {
        0 => String::new(),
        n => format!(" and {n} more"),
    };
    let names: Vec<&str> = names.iter().take(8).map(|(_, n)| *n).collect();
    refuse(format!("parts of the kinds `{}`{more}", names.join("`, `")))
}

/// Refuses what else is said about a part.
fn nothing_else(name: &str, p: &Json) -> Result<(), String> {
    let Some((_, may)) = KNOWN.iter().find(|k| k.0 == name) else {
        return Ok(());
    };
    // `rows_at`: which dim of the importer's own table has the tokens; a row has none.
    let always = ["op", "in", "out", "flat", "rows_at"];
    let keys = p.as_object().into_iter().flat_map(|o| o.keys());
    for k in keys.map(String::as_str) {
        if !may.contains(&k) && !always.contains(&k) {
            return refuse(format!("a `{name}` with `{k}`"));
        }
    }
    Ok(())
}

fn act(name: &str, p: &Json) -> Result<Act, String> {
    if name == "gelu" && settings(p, "args").is_none() {
        return match p.pointer("/kw/approximate").and_then(Json::as_str) {
            None if settings(p, "kw").is_none() => Ok(Act::Gelu),
            Some("none") => Ok(Act::Gelu),
            Some("tanh") => Ok(Act::GeluTanh),
            o => refuse(format!("a `gelu` of kind {}", o.unwrap_or("unknown"))),
        };
    }
    if settings(p, "args").is_some() || settings(p, "kw").is_some() {
        return refuse(format!("a `{name}` with settings of its own"));
    }
    Ok(match name {
        "silu" => Act::Silu,
        "sigmoid" => Act::Sigmoid,
        "relu" => Act::Relu,
        "tanh" => Act::Tanh,
        "softplus" => Act::Softplus,
        "exp" => Act::Exp,
        "sqrt" => Act::Sqrt,
        "abs" => Act::Abs,
        "sign" => Act::Sign,
        "step" => Act::Step,
        "expm1" => Act::Expm1,
        "log" => Act::Log,
        "reciprocal" => Act::Over,
        _ => return refuse(format!("a part `{name}`")),
    })
}

/// Reads one part after the other.
struct Reader<'j> {
    json: &'j Json,
    shapes: &'j BTreeMap<usize, Vec<usize>>,
    at: HashMap<&'j str, Val>,
    form: Form,
    /// The values that are places in a row, each below this.
    places: HashMap<Val, usize>,
    /// The tables already in the form, by their names there.
    tables: HashMap<String, usize>,
}

impl<'j> Reader<'j> {
    fn value(&self, a: &Json) -> Result<Val, String> {
        a.get("v")
            .and_then(Json::as_str)
            .and_then(|v| self.at.get(v))
            .copied()
            .ok_or_else(|| format!("form.json: {a} is no value made before it is read"))
    }

    /// A value of numbers, with how many there are per token.
    fn row(&self, a: &Json) -> Result<(Val, usize), String> {
        let v = self.value(a)?;
        match self.form.ops[v] {
            Op::Tokens | Op::Top { .. } | Op::Listed { .. } | Op::Hash(_) => {
                refuse("places in a row used as numbers")
            }
            _ if self.places.contains_key(&v) => refuse("places in a row used as numbers"),
            _ => Ok((v, self.form.size[v])),
        }
    }

    /// Places in a row that [`Op::Top`] found or that come from the tokens, below `most`.
    fn places(&mut self, a: &Json, most: usize) -> Result<Val, String> {
        let v = self.value(a)?;
        if let (Op::Listed { w }, Some(below)) = (&self.form.ops[v], self.places.get_mut(&v)) {
            // The loader sees whether they are.
            *below = most.min(*below);
            self.form.below.insert(*w, *below);
        }
        match self.places.get(&v) {
            Some(&below) if below <= most => Ok(v),
            _ => refuse("places in a row that no `top` over it found"),
        }
    }

    fn is_place(&self, a: &Json) -> bool {
        (self.value(a)).is_ok_and(|v| self.places.contains_key(&v))
    }

    /// Weight `w`'s shape.
    fn weight(&mut self, w: usize) -> Result<Vec<usize>, String> {
        let shape = (self.shapes.get(&w))
            .ok_or_else(|| format!("where.json: no weight {w}, which form.json reads"))?;
        self.form.weights.insert(w, shape.clone());
        Ok(shape.clone())
    }

    /// The numbers `a` names, with their shape; `None` if it names a value.
    fn fixed(&mut self, a: &Json) -> Result<Option<(Num, Vec<usize>)>, String> {
        let index = |k: &str| a.get(k).and_then(Json::as_u64).map(|i| i as usize);
        if let Some(w) = index("w") {
            return Ok(Some((Num::Weight(w), self.weight(w)?)));
        }
        if let Some(i) = index("f") {
            let f = self.form.folds.get(i);
            let f = f.ok_or_else(|| format!("form.json: no computed numbers {i}"))?;
            return Ok(Some((Num::Fold(i), f.shape.clone())));
        }
        let Some(name) = a.get("c").and_then(Json::as_str) else {
            return Ok(None);
        };
        let shape: Vec<usize> = self
            .json
            .pointer(&format!("/numbers/{name}/shape"))
            .and_then(|s| serde_json::from_value(s.clone()).ok())
            .ok_or_else(|| format!("form.json: numbers `{name}` without a shape"))?;
        if let Some(&i) = self.tables.get(name) {
            return Ok(Some((Num::Table(i), shape)));
        }
        let values = self.numbers(name)?;
        if values.len() != shape.iter().product::<usize>() {
            return Err(format!("form.json: numbers `{name}` of another shape"));
        }
        let i = self.table(shape.clone(), values);
        self.tables.insert(name.into(), i);
        Ok(Some((Num::Table(i), shape)))
    }

    fn table(&mut self, shape: Vec<usize>, values: Vec<f32>) -> usize {
        self.form.tables.push((shape, values));
        self.form.tables.len() - 1
    }

    /// The matrix, or the stack of them, that is a part's second input.
    fn matrix(&mut self, a: Option<&Json>, dims: usize) -> Result<(usize, Vec<usize>), String> {
        match self.fixed(a.unwrap_or(&Json::Null))? {
            Some((Num::Weight(w), s)) if s.len() == dims => Ok((w, s)),
            Some((_, s)) => refuse(format!("a matrix of the shape {s:?} that is no weight")),
            None => refuse("a product of two values"),
        }
    }

    fn numbers(&self, name: &str) -> Result<Vec<f32>, String> {
        self.json
            .pointer(&format!("/numbers/{name}/values"))
            .and_then(Json::as_array)
            .and_then(|a| a.iter().map(|v| float(v).map(|v| v as f32)).collect())
            .ok_or_else(|| format!("form.json: no numbers `{name}`"))
    }

    /// Texts up to `n` tokens only.
    fn at_most(&mut self, n: usize) {
        self.form.context = Some(self.form.context.map_or(n, |c| c.min(n)));
    }

    /// Numbers made from weights (`folds`), in order.
    fn fold(&mut self, f: &Json) -> Result<(), String> {
        let name = f.get("op").and_then(Json::as_str).unwrap_or_default();
        let ins = f.get("in").and_then(Json::as_array).map_or(&[][..], |a| a);
        let stated: Vec<usize> = (f.get("shape"))
            .and_then(|s| serde_json::from_value(s.clone()).ok())
            .ok_or("form.json: computed numbers without a shape")?;
        if settings(f, "kw").is_some() {
            return refuse(format!(
                "numbers made by a `{name}` with settings of its own"
            ));
        }
        let first = ins.first().unwrap_or(&Json::Null);
        let (op, n) = match name {
            "clamp" => match (
                float(ins.get(1).unwrap_or(&Json::Null)),
                ins.get(2).map(float),
            ) {
                (Some(low), None) => (folds::Op::Clamp(low as f32, f32::INFINITY), 1),
                (Some(low), Some(Some(high))) if ins.len() == 3 && low <= high => {
                    (folds::Op::Clamp(low as f32, high as f32), 1)
                }
                _ => return refuse("numbers made by a `clamp` without fixed limits"),
            },
            "sum" => {
                let dims = match self.fixed(first)? {
                    Some((_, s)) => s.len() as i64,
                    None => return Err("form.json: a `sum` of no numbers".into()),
                };
                let over = ins.get(1).and_then(Json::as_array);
                let over = over.and_then(|a| {
                    let at = |d: i64| if d < 0 { d + dims } else { d };
                    let one = |d: &Json| d.as_i64().map(at).filter(|d| (0..dims).contains(d));
                    a.iter().map(|d| one(d).map(|d| d as usize)).collect()
                });
                match over {
                    Some(over) if ins.len() == 2 => (folds::Op::Sum(over), 1),
                    _ => return refuse("numbers made by a `sum` with settings of its own"),
                }
            }
            "range" => {
                let (a, b) = (
                    ins.get(1).and_then(Json::as_u64),
                    ins.get(2).and_then(Json::as_u64),
                );
                match (a, b) {
                    (Some(a), Some(b)) if a < b => (folds::Op::From(a as usize), 1),
                    _ => return Err("form.json: a range of numbers without its ends".into()),
                }
            }
            _ => match folds::Op::named(name) {
                Some(op) if op.takes() == ins.len() => {
                    let n = op.takes();
                    (op, n)
                }
                _ => return refuse(format!("numbers made by a `{name}`")),
            },
        };
        let mut args = Vec::new();
        for a in &ins[..n] {
            args.push(match (float(a), self.fixed(a)?) {
                (Some(x), _) => Arg::One(x as f32),
                (None, Some((num, s))) => {
                    let seen: Option<Vec<usize>> = a
                        .get("as")
                        .and_then(|s| serde_json::from_value(s.clone()).ok());
                    let seen = seen.unwrap_or_else(|| s.clone());
                    if seen.iter().product::<usize>() != s.iter().product::<usize>() {
                        return Err(format!("form.json: numbers {s:?} seen as {seen:?}"));
                    }
                    Arg::Num(num, seen)
                }
                _ => return Err(format!("form.json: {a} in numbers made at load")),
            });
        }
        let shapes: Vec<Vec<usize>> = (args.iter())
            .map(|a| match a {
                Arg::Num(_, s) => s.clone(),
                Arg::One(_) => vec![],
            })
            .collect();
        let fits = match op {
            folds::Op::From(at) => {
                at + stated.iter().product::<usize>() <= shapes[0].iter().product::<usize>()
            }
            _ => folds::shape(&op, &shapes)
                .is_some_and(|s| s.iter().product::<usize>() == stated.iter().product::<usize>()),
        };
        if !fits {
            return Err(format!(
                "form.json: `{name}` of {shapes:?} is not {stated:?}"
            ));
        }
        self.form.folds.push(Fold {
            op,
            args,
            shape: stated,
        });
        Ok(())
    }

    fn rotation(&mut self, p: &Json, ins: &[Json], x: Val, size: usize) -> Result<Op, String> {
        let (width, dims) = (uint(p, "width")?, uint(p, "dims")?);
        let pairs = match p.get("pairs").and_then(Json::as_str) {
            Some("half") => Pairs::Half,
            Some("next") => Pairs::Next,
            o => return refuse(format!("a rotation with pairs {o:?}")),
        };
        let offset = p.get("offset").and_then(Json::as_i64);
        let Some(offset) = offset.filter(|_| uint(p, "every") == Ok(1)) else {
            return refuse("a rotation by something else than the token's position");
        };
        let scale = num(p, "scale")?;
        let turns = |n: usize| {
            dims % 2 == 0
                && dims <= width
                && n == dims / 2
                && width > 0
                && size.is_multiple_of(width)
        };
        let name = |f: &Json| {
            f.get("freq")
                .and_then(Json::as_str)
                .unwrap_or_default()
                .to_string()
        };
        if let Some(made) = ins.get(1) {
            let Some((num, shape)) = self.fixed(made)? else {
                return Err("form.json: a rotation by no numbers".into());
            };
            if !turns(shape.iter().product()) {
                return Err(format!(
                    "form.json: a rotation of {dims} of {width} of {size} numbers with {shape:?} frequencies"
                ));
            }
            // The position is divided by these.
            let over = Fold {
                op: folds::Op::Div,
                args: vec![Arg::One(1.0), Arg::Num(num, shape.clone())],
                shape,
            };
            let folds = &mut self.form.folds;
            let at = folds.iter().position(|f| *f == over).unwrap_or_else(|| {
                folds.push(over);
                folds.len() - 1
            });
            return Ok(Op::Rotate {
                x,
                width,
                dims,
                pairs,
                offset,
                freq: Turn::Made(Num::Fold(at)),
                scale,
            });
        }
        let freq = match p.get("freq").and_then(Json::as_array).map(Vec::as_slice) {
            Some([f]) => name(f),
            // Other frequencies for texts longer than `from`, all their tokens' keys anew. Up to
            // there the first ones are right for every text.
            Some([f, next, ..]) => {
                self.at_most(uint(next, "from")?);
                name(f)
            }
            _ => return Err("form.json: a rotation without frequencies".into()),
        };
        let freq = self.numbers(&freq)?;
        if !turns(freq.len()) {
            return Err(format!(
                "form.json: a rotation of {dims} of {width} of {size} numbers with {} frequencies",
                freq.len()
            ));
        }
        let freqs = &mut self.form.freqs;
        let freq = freqs.iter().position(|f| *f == freq).unwrap_or_else(|| {
            freqs.push(freq);
            freqs.len() - 1
        });
        Ok(Op::Rotate {
            x,
            width,
            dims,
            pairs,
            offset,
            freq: Turn::Known(freq),
            scale,
        })
    }

    fn attention(&mut self, p: &Json, ins: &[Json]) -> Result<(Op, usize), String> {
        let sees = p.get("sees").and_then(Json::as_str).unwrap_or_default();
        let window = match sees.split_once(' ') {
            None if sees == "all" => 0,
            Some(("last", w)) => w.parse().map_err(|_| format!("form.json: sees {sees:?}"))?,
            _ => return refuse(format!("attention that sees `{sees}` of the tokens")),
        };
        let input = |i: usize| ins.get(i).unwrap_or(&Json::Null);
        let ((q, nq), (k, nk), (v, nv)) = (
            self.row(input(0))?,
            self.row(input(1))?,
            self.row(input(2))?,
        );
        let (heads, stored) = (uint(p, "n")?, uint(p, "stored")?);
        if heads == 0
            || stored == 0
            || !heads.is_multiple_of(stored)
            || !nq.is_multiple_of(heads)
            || nk * heads != nq * stored
            || !nv.is_multiple_of(stored)
        {
            return Err(format!(
                "form.json: attention of {heads} heads over {stored}: {nq}, {nk} and {nv} numbers"
            ));
        }
        let mut used = 3;
        let slope = match p.get("slope").filter(|s| !s.is_null()) {
            None => None,
            Some(s) => {
                let s = s.as_array().and_then(|a| a.iter().map(float).collect());
                let s: Vec<f64> =
                    s.ok_or("form.json: attention with slopes that are no numbers")?;
                if s.len() != heads || window > 0 {
                    return refuse("attention with slopes over a window or not one per head");
                }
                let s = s.into_iter().map(|x| x as f32).collect();
                Some(Num::Table(self.table(vec![heads], s)))
            }
        };
        let sink = match p.get("sink").filter(|s| !s.is_null()) {
            None => None,
            Some(_) => {
                let at = input(uint(p, "sink")?);
                used += 1;
                Some(match self.fixed(at)? {
                    Some((n, s)) if s.iter().product::<usize>() == heads => Sink::Fixed(n),
                    Some(_) => return refuse("attention with a sink that is not one per head"),
                    None => match self.row(at)? {
                        (x, n) if n == heads => Sink::Row(x),
                        _ => return refuse("attention with a sink that is not one per head"),
                    },
                })
            }
        };
        let groups = |of: &Json| match uint(of, "every")? {
            n if n > 1 => Ok(n),
            n => refuse(format!("attention over groups of {n} tokens")),
        };
        let also = match p.get("also").and_then(Json::as_array).map(Vec::as_slice) {
            None | Some([]) => None,
            Some([l]) => {
                if let Some(o) = l.as_object().and_then(|o| {
                    let known = |k: &str| ["k", "v", "every", "sees"].contains(&k);
                    o.keys().find(|k| !known(k)).cloned()
                }) {
                    return refuse(format!("a second list of attention with `{o}`"));
                }
                if l.get("sees").and_then(Json::as_str) != Some("all") {
                    return refuse("a second list of attention that sees a part of the text");
                }
                let ((k, n), (v, m)) = (
                    self.row(input(uint(l, "k")?))?,
                    self.row(input(uint(l, "v")?))?,
                );
                if (n, m) != (nk, nv) || slope.is_some() {
                    return refuse("a second list of attention of another shape than the first");
                }
                used += 2;
                Some(Also {
                    k,
                    v,
                    every: groups(l)?,
                })
            }
            Some(_) => return refuse("attention over more than two lists"),
        };
        let choose = match p.get("choose").filter(|c| !c.is_null()) {
            None => None,
            Some(c) => {
                let heads = uint(c, "heads")?;
                let (cq, nq) = self.row(input(uint(c, "q")?))?;
                let (ck, nk) = self.row(input(uint(c, "k")?))?;
                let weight = match c.get("weight") {
                    None => None,
                    Some(_) => match self.row(input(uint(c, "weight")?))? {
                        (w, n) if n == heads => Some(w),
                        _ => return refuse("a choice of tokens with weights not one per head"),
                    },
                };
                used += 2 + usize::from(weight.is_some());
                if heads == 0 || nq != nk * heads {
                    return Err(format!(
                        "form.json: a choice of tokens by {nq} numbers over {nk}"
                    ));
                }
                let keys = [
                    "q", "k", "weight", "heads", "scale", "largest", "every", "rest", "list",
                ];
                if let Some(o) = c.as_object().and_then(|o| {
                    let k = o.keys().find(|k| !keys.contains(&k.as_str()));
                    k.cloned()
                }) {
                    return refuse(format!("a choice of tokens with `{o}`"));
                }
                let listed = match c.get("list").map(Json::as_u64) {
                    None | Some(Some(0)) => false,
                    Some(Some(1)) if also.is_some() => true,
                    _ => return refuse("a choice on a list that attention does not have"),
                };
                let every = match c.get("every") {
                    None => 1,
                    Some(_) => groups(c)?,
                };
                if also.as_ref().is_some_and(|l| listed && l.every != every) {
                    return refuse("a choice of other groups than the second list has");
                }
                if also.is_some() && !listed && every == 1 {
                    return refuse("a choice of single tokens beside a second list");
                }
                Some(Choose {
                    every,
                    rest: c.get("rest").and_then(Json::as_bool) == Some(true),
                    listed,
                    q: cq,
                    k: ck,
                    weight,
                    heads,
                    scale: num(c, "scale")?,
                    largest: uint(c, "largest")?.max(1),
                })
            }
        };
        if ins.len() != used {
            return refuse("attention with an input of no known use");
        }
        let op = Op::Attention(Attention {
            q,
            k,
            v,
            heads,
            stored,
            scale: num(p, "scale")?,
            window,
            slope,
            sink,
            choose,
            also,
        });
        Ok((op, nv / stored * heads))
    }

    /// Places in a row from the last tokens' ids.
    fn hash(&mut self, p: &Json, tokens: &Json) -> Result<(Op, usize), String> {
        if self.form.ops[self.value(tokens)?] != Op::Tokens {
            return refuse("a `hash` of something else than the tokens");
        }
        let whole = |k: &str| -> Result<Vec<i64>, String> {
            (p.get(k)
                .and_then(|x| serde_json::from_value(x.clone()).ok()))
            .ok_or_else(|| format!("form.json: a `hash` without whole numbers `{k}`"))
        };
        let times: Option<Vec<Vec<i64>>> =
            (p.get("times")).and_then(|x| serde_json::from_value(x.clone()).ok());
        let h = Hash {
            n: uint(p, "n")?,
            times: times.ok_or("form.json: a `hash` without whole numbers `times`")?,
            modulo: whole("mod")?,
            plus: whole("plus")?,
            end: p.get("end").and_then(Json::as_i64).unwrap_or(-1),
        };
        let many = h.times.len();
        if h.n == 0
            || many == 0
            || h.times.iter().any(|t| t.len() != h.n)
            || (h.modulo.len(), h.plus.len()) != (many, many)
        {
            return Err("form.json: a `hash` with rows of different lengths".into());
        }
        let ends = h.modulo.iter().zip(&h.plus);
        let ends = ends.map(|(&m, &p)| (m > 0 && p >= 0).then(|| m.checked_add(p)).flatten());
        let most = ends.reduce(|a, b| Some(a?.max(b?))).flatten();
        match most {
            Some(most) if most <= i64::from(i32::MAX) => {
                self.places.insert(self.form.ops.len(), most as usize);
                Ok((Op::Hash(h), many))
            }
            _ => refuse("a `hash` that makes places no row has"),
        }
    }

    fn scan(&mut self, p: &Json, ins: &[Json]) -> Result<(Op, usize), String> {
        let input = |i: usize| ins.get(i).unwrap_or(&Json::Null);
        let (heads, width) = (uint(p, "heads")?, uint(p, "width")?);
        let (depth, groups) = (uint(p, "depth")?, uint(p, "groups")?);
        let timed = p.get("timed").and_then(Json::as_bool) == Some(true);
        let (x, nx) = self.row(input(0))?;
        let (time, nt) = match self.fixed(input(1))? {
            Some((n, s)) => (Err(n), s.iter().product()),
            None => {
                let (t, n) = self.row(input(1))?;
                (Ok(t), n)
            }
        };
        let mut used = 2;
        let rate = match p.get("rate").filter(|r| !r.is_null()) {
            None => None,
            Some(_) => {
                used += 1;
                let at = uint(p, "rate")?;
                match self.fixed(input(at))? {
                    Some((n, s)) if [heads, heads * depth].contains(&s.iter().product()) => {
                        Some((at, n))
                    }
                    _ => return refuse("decaying sums with rates that are not one per head"),
                }
            }
        };
        let io = if ins.len() == used + 2 && rate.is_none_or(|r| r.0 == 4) {
            let ((b, nb), (c, nc)) = (self.row(input(2))?, self.row(input(3))?);
            if nb != groups * depth || nc != nb {
                return refuse(format!("decaying sums of depth {depth} with {nb} numbers"));
            }
            Some((b, c))
        } else if ins.len() == used && depth == 1 {
            None
        } else {
            return refuse("decaying sums with an input of no known use");
        };
        let shaped = [heads, width, depth, groups].iter().all(|&n| n > 0)
            && heads.is_multiple_of(groups)
            && nx == heads * width
            && nt == heads;
        if !shaped {
            return Err(format!(
                "form.json: decaying sums {heads} × {width} × {depth} of {nx} numbers with {nt}"
            ));
        }
        if timed && rate.is_none() {
            return refuse("decaying sums of what is times their decay");
        }
        let s = Scan {
            x,
            time,
            io,
            rate: rate.map(|r| r.1),
            timed,
            heads,
            width,
            depth,
            groups,
        };
        Ok((Op::Scan(s), nx))
    }

    fn delta(&mut self, p: &Json, ins: &[Json]) -> Result<(Op, usize), String> {
        let (heads, keys) = (uint(p, "heads")?, uint(p, "keys")?);
        let width = uint(p, "width")?;
        let wide = p.get("wide").and_then(Json::as_bool) == Some(true);
        let mut rows = [(0, 0); 5];
        if ins.len() != rows.len() {
            return refuse("a delta rule with an input of no known use");
        }
        for (r, a) in rows.iter_mut().zip(ins) {
            *r = self.row(a)?;
        }
        let [q, k, v, beta, decay] = rows;
        let want = [keys, keys, width, 1, if wide { keys } else { 1 }];
        if heads == 0 || keys == 0 || width == 0 || rows.map(|r| r.1) != want.map(|n| n * heads) {
            return Err(format!(
                "form.json: a delta rule of {heads} heads, {keys} keys and {width} values"
            ));
        }
        if delta_table(keys, width).is_none() {
            return refuse(format!("a delta rule over keys of {keys} numbers"));
        }
        let d = Delta {
            q: q.0,
            k: k.0,
            v: v.0,
            beta: beta.0,
            decay: decay.0,
            wide,
            heads,
            keys,
            width,
            scale: num(p, "scale")?,
        };
        Ok((Op::Delta(d), v.1))
    }

    /// `mul`, `add`, `sub` and `div`.
    fn two(&mut self, name: &str, p: &Json, ins: &[Json]) -> Result<(Op, usize), String> {
        let how = match name {
            "mul" => Two::Mul,
            "add" => Two::Add,
            "sub" => Two::Sub,
            _ => Two::Div,
        };
        let [a, b] = ins else {
            return Err(format!("form.json: `{name}` of {} inputs", ins.len()));
        };
        let (x, size) = self.row(a)?;
        if let Some(by) = float(b) {
            let by = by as f32;
            let op = match how {
                Two::Mul => Op::Scale { x, by },
                Two::Div => Op::Scale { x, by: 1.0 / by },
                Two::Add => Op::Shift { x, by },
                Two::Sub => Op::Shift { x, by: -by },
            };
            return Ok((op, size));
        }
        let stand = match p.get("stand") {
            None => 1,
            Some(_) => uint(p, "stand")?,
        };
        let fixed = self.fixed(b)?;
        let n = match &fixed {
            Some((_, s)) => s.iter().product(),
            None => self.row(b)?.1,
        };
        // Exactly the whole row of `x`, but for fixed numbers over every block of `width`.
        let covers = match (&fixed, p.get("width"), p.get("tile")) {
            (Some(_), Some(_), None) if stand == 1 => {
                uint(p, "width")? == n && size.is_multiple_of(n.max(1))
            }
            (Some(_), _, None) => n * stand == size,
            (None, None, Some(_)) if stand == 1 => n * uint(p, "tile")? == size,
            (None, None, None) => n * stand == size,
            _ => false,
        };
        if n == 0 || !covers {
            return refuse(format!("a `{name}` of {size} numbers with {n}"));
        }
        let fit = if stand > 1 {
            Fit::Stand(stand)
        } else {
            Fit::Tile
        };
        let op = match fixed {
            Some((y, _)) => Op::Fixed { how, x, y, fit },
            None => Op::Pair {
                how,
                a: x,
                b: self.value(b)?,
                fit,
            },
        };
        Ok((op, size))
    }

    /// Part `p` and the numbers per token it makes.
    fn part(&mut self, p: &Json) -> Result<(Op, usize), String> {
        let name = p.get("op").and_then(Json::as_str).unwrap_or_default();
        let ins = p.get("in").and_then(Json::as_array).map_or(&[][..], |a| a);
        if name == "tokens" {
            return Ok((Op::Tokens, 1));
        }
        if p.get("flat").and_then(Json::as_bool) != Some(true) {
            return refuse(format!("a part `{name}` in a place of its own"));
        }
        nothing_else(name, p)?;
        let first = ins.first().unwrap_or(&Json::Null);
        let second = ins.get(1).unwrap_or(&Json::Null);
        match name {
            "embedding" => {
                return match self.fixed(first)? {
                    Some((Num::Weight(w), s)) if s.len() == 2 => {
                        match self.form.ops[self.value(second)?] {
                            Op::Tokens => Ok((Op::Embed { w }, s[1])),
                            _ => refuse("a table read by something else than the token"),
                        }
                    }
                    _ => refuse("an `embedding` that is no table of rows"),
                };
            }
            "positions" => {
                let offset = uint(p, "offset")?;
                let Some((n, s)) = self.fixed(first)?.filter(|(_, s)| s.len() == 2) else {
                    return refuse("positions looked up in what is no table of rows");
                };
                if offset >= s[0] {
                    return Err(format!("form.json: positions from {offset} of {}", s[0]));
                }
                if p.get("held").and_then(Json::as_bool) == Some(true) {
                    let op = Op::Positions {
                        table: n,
                        last: Some(s[0] - 1),
                    };
                    return match offset {
                        0 => Ok((op, s[1])),
                        _ => refuse("positions held from another one than the first"),
                    };
                }
                self.at_most(s[0] - offset);
                self.form.folds.push(Fold {
                    op: folds::Op::Held(offset * s[1]),
                    args: vec![Arg::Num(n, s.clone())],
                    shape: vec![s[0] - offset + SPARE_ROWS, s[1]],
                });
                let table = Num::Fold(self.form.folds.len() - 1);
                return Ok((Op::Positions { table, last: None }, s[1]));
            }
            "join" if (ins.iter()).any(|a| self.is_place(a)) => {
                // Several lists of places, one behind the other.
                let mut xs = Vec::new();
                for a in ins {
                    let x = self.places(a, usize::MAX)?;
                    xs.push((x, self.form.size[x]));
                }
                let widths: Vec<usize> = xs.iter().map(|x| x.1).collect();
                if p.get("widths") != Some(&serde_json::json!(widths)) {
                    return refuse("places in a row joined in blocks");
                }
                let below = xs.iter().map(|x| self.places[&x.0]).max().unwrap_or(0);
                self.places.insert(self.form.ops.len(), below);
                return Ok((Op::Join(xs), widths.iter().sum()));
            }
            "places" => {
                let (w, s) = self.matrix(ins.first(), 2)?;
                if self.form.ops[self.value(second)?] != Op::Tokens {
                    return refuse("a table of places read by something else than the token");
                }
                self.places.insert(self.form.ops.len(), usize::MAX);
                return Ok((Op::Listed { w }, s[1]));
            }
            "hash" => return self.hash(p, first),
            "attention" => return self.attention(p, ins),
            "scan" => return self.scan(p, ins),
            "delta" => return self.delta(p, ins),
            "score_mass" => {
                let of = self.value(first)?;
                let Op::Attention(a) = &self.form.ops[of] else {
                    return refuse("a `score_mass` of what is no attention");
                };
                if a.slope.is_some() {
                    return refuse("a `score_mass` of attention with slopes");
                }
                return Ok((Op::Mass { of }, a.heads));
            }
            "mul" | "add" | "sub" | "div" => return self.two(name, p, ins),
            "take" if p.get("width").is_some() => {
                let Some((table, s)) = self.fixed(first)?.filter(|(_, s)| !s.is_empty()) else {
                    return refuse("rows taken from what is no table");
                };
                let ids = self.places(second, s[0])?;
                let row = s[1..].iter().product::<usize>();
                return Ok((Op::Rows { table, ids }, row * self.form.size[ids]));
            }
            _ => {}
        }
        let (x, size) = self.row(first)?;
        let blocks = |width: usize| -> Result<usize, String> {
            if width == 0 || !size.is_multiple_of(width) {
                return Err(format!(
                    "form.json: `{name}` in blocks of {width} of {size} numbers"
                ));
            }
            Ok(width)
        };
        let width_or_all = || match p.get("width") {
            None => Ok(size),
            Some(_) => blocks(uint(p, "width")?),
        };
        let turned = p.get("turned").and_then(Json::as_bool) == Some(true);
        Ok(match name {
            "linear" => {
                let (w, s) = self.matrix(ins.get(1), 2)?;
                let (out, from) = if turned { (s[1], s[0]) } else { (s[0], s[1]) };
                if from != size {
                    return Err(format!("form.json: a matrix {s:?} for {size} numbers"));
                }
                (Op::Linear { x, w, turned }, out)
            }
            "block_linear" => {
                let n = blocks(uint(p, "n")?)?;
                let Some((Num::Weight(w), s)) = self.fixed(second)? else {
                    return refuse("blocks times what is no weight");
                };
                let all: usize = s.iter().product();
                if !all.is_multiple_of(size) {
                    return Err(format!(
                        "form.json: {n} matrices of {s:?} for {size} numbers"
                    ));
                }
                (Op::Blocks { x, w, n, turned }, all / size * n)
            }
            "recent" | "short_conv" => {
                let n = uint(p, "n")?;
                let step = match p.get("step") {
                    None => 1,
                    Some(_) => uint(p, "step")?,
                };
                if step == 0 {
                    return refuse("a `short_conv` over one token again and again");
                }
                if n < 2 {
                    return refuse(format!("a `{name}` over {n} tokens"));
                }
                if name == "recent" {
                    return Ok((Op::Recent { x, n }, n * size));
                }
                match self.fixed(second)? {
                    Some((Num::Weight(w), s)) if s.iter().product::<usize>() == n * size => {
                        (Op::ShortConv { x, w, n, step }, size)
                    }
                    _ => return refuse("a `short_conv` with what is no weight of its shape"),
                }
            }
            "tables" => {
                let (a, m, b) = (uint(p, "a")?, uint(p, "m")?, uint(p, "b")?);
                let (y, n) = self.row(second)?;
                if a * m != size || m * b != n || size * n == 0 {
                    return Err(format!(
                        "form.json: a table {a} × {m} of {size} numbers times {m} × {b} of {n}"
                    ));
                }
                let op = Op::Tables {
                    a: x,
                    b: y,
                    inner: m,
                };
                (op, a * b)
            }
            "expert_linear" => {
                let (w, s) = self.matrix(ins.get(1), 3)?;
                let ids = self.places(ins.get(2).unwrap_or(&Json::Null), s[0])?;
                let (out, from) = if turned { (s[2], s[1]) } else { (s[1], s[2]) };
                let n = uint(p, "n")?;
                if self.form.size[ids] != n || (size != from && size != n * from) {
                    return Err(format!(
                        "form.json: {n} matrices of {s:?} for {size} numbers"
                    ));
                }
                let op = Op::Experts {
                    x,
                    w,
                    ids,
                    n,
                    turned,
                };
                (op, n * out)
            }
            "rms_norm" | "layer_norm" => {
                let op = Op::Norm {
                    x,
                    width: blocks(uint(p, "width")?)?,
                    eps: num(p, "eps")?,
                    center: name == "layer_norm",
                };
                (op, size)
            }
            "rotate" => (self.rotation(p, ins, x, size)?, size),
            "cut" => {
                let width = width_or_all()?;
                let (at, to) = (uint(p, "a")?, uint(p, "b")?);
                if at >= to || to > width {
                    return Err(format!("form.json: a cut {at}..{to} of {width} numbers"));
                }
                (Op::Cut { x, at, to, width }, size / width * (to - at))
            }
            "join" => {
                let widths: Vec<usize> = (p.get("widths"))
                    .and_then(|w| serde_json::from_value(w.clone()).ok())
                    .unwrap_or_default();
                let mut xs = Vec::new();
                for (a, &w) in ins.iter().zip(&widths) {
                    let (x, n) = self.row(a)?;
                    if w == 0 || n % w != 0 || n / w != size / widths[0].max(1) {
                        return Err(format!("form.json: blocks of {w} of {n} numbers joined"));
                    }
                    xs.push((x, w));
                }
                if widths.len() != ins.len() {
                    return Err("form.json: a `join` without its widths".into());
                }
                let all = xs.iter().map(|&(x, _)| self.form.size[x]).sum();
                (Op::Join(xs), all)
            }
            "repeat" => {
                let n = uint(p, "n")?.max(1);
                (Op::Repeat { x, n }, size * n)
            }
            "turn" => {
                let (a, b, d) = (uint(p, "a")?, uint(p, "b")?, uint(p, "d")?);
                if a * b * d != size {
                    return Err(format!("form.json: {size} numbers as {a} × {b} × {d}"));
                }
                (Op::Turn { x, a, b, d }, size)
            }
            "softmax" => {
                let width = blocks(uint(p, "width")?)?;
                (Op::Softmax { x, width }, size)
            }
            "sum" => {
                let width = blocks(uint(p, "width")?)?;
                (Op::Sum { x, width }, size / width)
            }
            "fold" => {
                let n = blocks(uint(p, "n")?)?;
                (Op::Fold { x, n }, size / n)
            }
            "top" => {
                let (n, width) = (uint(p, "n")?, width_or_all()?);
                if n == 0 || n > width {
                    return Err(format!("form.json: the {n} largest of {width}"));
                }
                if width == size {
                    self.places.insert(self.form.ops.len(), width);
                }
                (Op::Top { x, n, width }, size / width * n)
            }
            "take" => {
                let width = match p.get("of") {
                    None => size,
                    Some(_) => blocks(uint(p, "of")?)?,
                };
                let ids = self.value(second)?;
                match self.form.ops[ids] {
                    Op::Top {
                        x: from, width: w, ..
                    } if w == width && self.form.size[from] == size => {}
                    _ if width == size && !matches!(self.form.ops[ids], Op::Top { .. }) => {
                        self.places(second, size)?;
                    }
                    _ => return refuse("numbers taken at places that no `top` over them found"),
                }
                (Op::Take { x, ids, width }, self.form.size[ids])
            }
            "only" => {
                let width = blocks(uint(p, "width")?)?;
                let ids = self.value(second)?;
                match self.form.ops[ids] {
                    Op::Top {
                        x: from, width: w, ..
                    } if w == self.form.size[from] && w == size / width => {}
                    _ => return refuse("blocks kept at places that no `top` over them found"),
                }
                let fill = match p.get("fill") {
                    None => f32::NEG_INFINITY,
                    Some(_) => num(p, "fill")?,
                };
                if fill != 0.0 && fill != f32::NEG_INFINITY {
                    return refuse(format!("blocks replaced by {fill}"));
                }
                let op = Op::Only {
                    x,
                    ids,
                    width,
                    others: p.get("others").and_then(Json::as_bool) == Some(true),
                    fill,
                };
                (op, size)
            }
            "drop" => {
                let (by, n) = self.row(second)?;
                if n != size {
                    return refuse(format!("a `drop` in {size} numbers by {n}"));
                }
                let above = num(p, "above")?;
                (Op::Drop { x, by, above }, size)
            }
            "clamp" => {
                let ends = p.get("args").and_then(Json::as_array);
                let end = |i: usize, none: f32| match ends.and_then(|a| a.get(i)) {
                    None | Some(Json::Null) => Some(none),
                    Some(v) => float(v).map(|v| v as f32),
                };
                match (end(0, f32::NEG_INFINITY), end(1, f32::INFINITY)) {
                    (Some(min), Some(max)) if settings(p, "kw").is_none() => {
                        (Op::Clamp { x, min, max }, size)
                    }
                    _ => return refuse("a `clamp` with settings of its own"),
                }
            }
            _ => (Op::Act(act(name, p)?, x), size),
        })
    }
}

impl Form {
    /// Reads `form.json`; `shapes`: every weight's shape in the files, from `where.json`.
    pub fn read(json: &Json, shapes: &BTreeMap<usize, Vec<usize>>) -> Result<Self, String> {
        Self::read_with(json, shapes, Files::default())
    }

    /// [`Self::read`] for weights that `files` says more of.
    pub fn read_with(
        json: &Json,
        shapes: &BTreeMap<usize, Vec<usize>>,
        files: Files,
    ) -> Result<Self, String> {
        if json.get("format").and_then(Json::as_u64) != Some(FORMAT) {
            return Err(format!(
                "form.json is not of format {FORMAT}: make it again with this version's importer"
            ));
        }
        let list = |k: &str| json.get(k).and_then(Json::as_array);
        let parts = list("parts").ok_or("form.json: no `parts`")?;
        for k in ["states", "loops"] {
            if list(k).is_none_or(|a| !a.is_empty()) {
                return refuse("state carried from token to token beside attention's");
            }
        }
        no_strangers(parts)?;
        let limit = |k: &str| json.get(k).and_then(Json::as_u64).map(|v| v as usize);
        let limits = [limit("context"), limit("limit")];
        let mut r = Reader {
            json,
            shapes,
            at: HashMap::new(),
            places: HashMap::new(),
            tables: HashMap::new(),
            form: Form {
                ops: Vec::with_capacity(parts.len()),
                size: Vec::with_capacity(parts.len()),
                weights: BTreeMap::new(),
                folds: Vec::new(),
                tables: Vec::new(),
                freqs: Vec::new(),
                embed: 0,
                layers: Vec::new(),
                streams: 1,
                mixers: Vec::new(),
                states: Vec::new(),
                head: 0,
                context: limits.into_iter().flatten().min(),
                below: BTreeMap::new(),
                fused: Default::default(),
                in_ram: Vec::new(),
                known: super::parts::Known::default(),
                files,
            },
        };
        // Before the parts, which add numbers of their own behind them.
        for f in list("folds").into_iter().flatten() {
            r.fold(f)?;
        }
        for p in parts {
            let (op, size) = r.part(p)?;
            let out = p
                .get("out")
                .and_then(Json::as_str)
                .ok_or("form.json: a part without a name for what it makes")?;
            r.at.insert(out, r.form.ops.len());
            r.form.ops.push(op);
            r.form.size.push(size);
        }
        let logits = r.value(json.get("logits").unwrap_or(&Json::Null))?;
        let mut form = r.form;
        form.find_head(logits)?;
        form.find_layers()?;
        form.one_window()?;
        form.one_way()?;
        form.find_in_ram();
        form.fuse();
        form.find_known();
        Ok(form)
    }

    /// The last matrix, with only functions of its result behind it.
    fn find_head(&mut self, logits: Val) -> Result<(), String> {
        if logits + 1 != self.ops.len() {
            return refuse("parts behind the logits");
        }
        let mut at = logits;
        loop {
            match self.ops[at] {
                Op::Linear { turned: false, .. } => break,
                Op::Scale { x, .. }
                | Op::Shift { x, .. }
                | Op::Clamp { x, .. }
                | Op::Fixed { x, .. }
                | Op::Act(_, x)
                    if x + 1 == at =>
                {
                    at = x
                }
                _ => return refuse("logits that are no matrix times the last layer's output"),
            }
        }
        self.head = at;
        Ok(())
    }

    /// Cuts the parts into layers of one mixer where one value as wide as the embedding goes
    /// across. Where there is no such place between two, they are one layer; two attentions are
    /// cut where the fewest values go across.
    fn find_layers(&mut self) -> Result<(), String> {
        let Some(embed) = (self.ops.iter()).position(|o| matches!(o, Op::Embed { .. })) else {
            return refuse("no token table");
        };
        self.embed = embed;
        let all = |is: fn(&Op) -> bool| -> Vec<usize> {
            let ops = self.ops.iter().enumerate();
            ops.filter(|(_, o)| is(o)).map(|(i, _)| i).collect()
        };
        self.mixers = all(|o| matches!(o, Op::Attention(_) | Op::Scan(_) | Op::Delta(_)));
        if self.mixers.is_empty() {
            self.mixers = all(|o| matches!(o, Op::Recent { .. } | Op::ShortConv { .. }));
        }
        if self.mixers.is_empty() {
            return refuse("no attention");
        }
        // Between the layers one value goes on: the embedding's width, or in all places the same
        // multiple of it.
        let width = self.size[embed];
        let alone = self.mixers.windows(2).filter_map(|pair| {
            let mut all = (pair[0] + 1..=pair[1]).map(|p| self.across(p));
            let one = |l: &Vec<Val>| matches!(l[..], [v] if self.size[v].is_multiple_of(width));
            all.rfind(one).map(|l| self.size[l[0]] / width)
        });
        let mut alone: Vec<usize> = alone.collect();
        alone.dedup();
        if let [n] = alone[..] {
            self.streams = n;
        }
        let attends = |at: usize| matches!(self.ops[at], Op::Attention(_));
        // `(where it starts, its attention or else its first mixer)`.
        let mut layers = vec![(0, self.mixers[0])];
        for pair in self.mixers.windows(2) {
            let (live, at) = (pair[0] + 1..=pair[1])
                .map(|p| {
                    let live = self.across(p);
                    let narrow = |v: &Val| self.size[*v] != self.wide();
                    ((live.len(), live.iter().any(narrow)), std::cmp::Reverse(p))
                })
                .min()
                .expect("a part between two mixers");
            let last = layers.last_mut().expect("the first one");
            // One attention per layer, as a layer has one cache. Beside it, what the block
            // computes from the same row.
            if live == (1, false) || attends(last.1) && attends(pair[1]) {
                layers.push((at.0, pair[1]));
            } else if attends(pair[1]) {
                last.1 = pair[1];
            }
        }
        self.mixers = layers.iter().map(|l| l.1).collect();
        let ends = layers.iter().skip(1).map(|l| l.0).chain([self.head]);
        self.layers = layers.iter().zip(ends).map(|(l, to)| l.0..to).collect();
        self.states = (self.layers.iter())
            .map(|l| l.clone().filter_map(|o| self.carries(o)).collect())
            .collect();
        if self.across(self.head).len() != 1 {
            return refuse("logits that read more than the last layer's output");
        }
        let head = self.ops[self.head].numbers();
        let used = |o: &&Op| o.numbers() == head && !matches!(o, Op::Embed { .. });
        let at = self.ops.iter().position(|o| o.numbers().contains(&head[0]));
        if self.ops.iter().filter(used).count() > 1 || at < Some(self.embed) {
            return refuse("an output matrix that a layer uses as well");
        }
        Ok(())
    }

    /// The window of the layers that have one; one for all of them.
    fn one_window(&self) -> Result<(), String> {
        let mut all: Vec<usize> = (0..self.layers.len())
            .filter_map(|il| Some(self.attends(il)?.slides()))
            .filter(|&w| w > 0)
            .collect();
        all.sort_unstable();
        all.dedup();
        match all[..] {
            [] | [_] => Ok(()),
            _ => refuse("attention windows of different lengths"),
        }
    }

    /// Every weight is read in one way, so it loads once.
    fn one_way(&self) -> Result<(), String> {
        let two = (self.ops.iter().flat_map(Op::numbers)).find(|&n| self.read_as(n).is_none());
        match two {
            None => Ok(()),
            Some(n) => refuse(format!("numbers {n:?} read as a matrix and in another way")),
        }
    }
}
