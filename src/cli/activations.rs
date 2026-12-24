//! `legion activations`: what each sub-layer writes to the residual stream, recorded at the end
//! of a list of prompts, as the control vector hook sees it ([`legion::model::core::cvec`]).
//!
//! One prompt a line, JSON: `{"messages": [{"role": "user", "content": ".."}]}` through the
//! model's chat template with the generation prompt (`"chat_template_kwargs"` as in a chat
//! request), or `{"text": ".."}` as it is, or `{"tokens": [..]}`; `"suffix"` is text appended
//! after either of the first two (a reply's start).
//!
//! The output is a safetensors file: `attn`, `ffn` and `resid` (F32 `[rows, layers, n_embd]`:
//! the mixer's and the FFN's output, and the mean of the residual streams after the layer; zeros
//! where a layer has no FFN), and `prompt`, `position` and `token` (I64 `[rows]`: the line, the
//! position in its prompt and the token id of each row).

use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;

use anyhow::{Context, bail, ensure};
use clap::Args;
use legion::chat_template::ChatTemplate;
use legion::ggml::{DeviceKind, device_by_kind};
use legion::gguf::GgufFile;
use legion::model::core::Model;
use legion::model::core::cvec::ControlVector;
use legion::tokenizer::Tokenizer;
use serde_json::{Value, json};

use super::control_vector::ControlVectorArgs;

/// Longest prompt (one step holds it whole).
const MAX_PROMPT: usize = 4096;

/// The recorded points, as the output names them.
const POINTS: [&str; 3] = ["attn", "ffn", "resid"];

#[derive(Args)]
pub struct ActivationsArgs {
    /// Model file (GGUF).
    #[arg(long)]
    model: PathBuf,
    /// Prompts, one JSON object a line: {"messages": [..]}, {"text": ".."} or {"tokens": [..]}.
    #[arg(long)]
    prompts: PathBuf,
    /// Safetensors file to write.
    #[arg(long)]
    out: PathBuf,
    /// Record each prompt's last N tokens (all of a shorter prompt's).
    #[arg(long, default_value_t = 1)]
    last: usize,
    /// Run on the CPU.
    #[arg(long)]
    cpu: bool,
    #[command(flatten)]
    vector: ControlVectorArgs,
}

pub fn run(args: ActivationsArgs) -> anyhow::Result<()> {
    ensure!(args.last > 0, "--last must be at least 1");
    let gguf = GgufFile::open(&args.model)?;
    let prompts = read_prompts(&args, &gguf)?;
    let mut gpu = match device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .filter(|_| !args.cpu)
    {
        Some(d) => {
            legion::model::cluster_select::set_cuda(true);
            d.init()?
        }
        None => {
            let mut cpu = legion::ggml::Backend::cpu()?;
            // (ggml's own default is 4 threads.)
            cpu.set_threads(std::thread::available_parallelism().map_or(4, |n| n.get()));
            cpu
        }
    };
    let mut model = Model::load(&gguf, |_| gpu.buffer_type())?;
    ensure!(
        model.hp.arch.control_vectors(),
        "{} models do not name their sub-layers' outputs yet",
        model.hp.arch.name()
    );
    let mut steer = 0.0;
    if let Some(o) = args.vector.options(true) {
        let arch = gguf.architecture().unwrap_or_default();
        let v = ControlVector::open(&o, &model.hp, &arch).map_err(anyhow::Error::msg)?;
        model.set_control_vector(Some(&v))?;
        steer = v.scale;
    }
    let (n_layer, n_embd) = (model.hp.n_layer, model.hp.n_embd as usize);
    let kept = |p: &[u32]| p.len().min(args.last);
    let rows: usize = prompts.iter().map(|p| kept(p)).sum();
    // Written beside, in place once it is whole.
    let mut partial = args.out.clone().into_os_string();
    partial.push(".partial");
    let partial = PathBuf::from(partial);
    let out = Output::create(&partial, rows, n_layer, n_embd)?;
    let longest = prompts.iter().map(Vec::len).max().unwrap_or(1);
    let mut state = model.new_state(gpu.buffer_type(), longest)?;
    state.set_steer(steer);
    let mut alloc = None;
    let started = std::time::Instant::now();
    let mut row = 0;
    for (i, p) in prompts.iter().enumerate() {
        let n = kept(p);
        for t in model.prompt_writes(&mut gpu, &mut alloc, &mut state, p, n)? {
            let (point, il) = (t.name.split_once("_write-"))
                .and_then(|(p, il)| Some((POINTS.iter().position(|x| *x == p)?, il.parse().ok()?)))
                .with_context(|| format!("unexpected tensor {}", t.name))?;
            for (k, values) in t.data.chunks_exact(n_embd).enumerate() {
                out.values(point, row + k, il, values)?;
            }
        }
        for (k, at) in (p.len() - n..p.len()).enumerate() {
            out.index(row + k, [i as i64, at as i64, i64::from(p[at])])?;
        }
        row += n;
        if (i + 1) % 50 == 0 || i + 1 == prompts.len() {
            println!(
                "{} of {} prompts, {:.0} s",
                i + 1,
                prompts.len(),
                started.elapsed().as_secs_f64()
            );
        }
    }
    drop(out);
    std::fs::rename(&partial, &args.out).with_context(|| args.out.display().to_string())?;
    println!(
        "{}: {rows} rows x {n_layer} layers x {n_embd}",
        args.out.display()
    );
    Ok(())
}

/// The prompts' tokens, each as a chat request (or a completion) of it would be tokenized.
fn read_prompts(args: &ActivationsArgs, gguf: &GgufFile) -> anyhow::Result<Vec<Vec<u32>>> {
    let tok = Tokenizer::from_gguf(gguf)?;
    let text_of = |id: Option<u32>| id.and_then(|i| tok.token_text(i)).unwrap_or("").to_string();
    let bos = text_of(tok.bos_id());
    let source = legion::engine::lm::template_report(&args.model, None)?.source;
    let template = source
        .map(|s| ChatTemplate::new(&s, &bos, &text_of(tok.eos_id())))
        .transpose()?;
    let file = std::fs::read_to_string(&args.prompts)
        .with_context(|| args.prompts.display().to_string())?;
    let mut out = Vec::new();
    for (i, line) in file
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
    {
        let at = || format!("{} line {}", args.prompts.display(), i + 1);
        let v: Value = serde_json::from_str(line).with_context(at)?;
        let ids = if let Some(t) = v.get("tokens") {
            serde_json::from_value(t.clone()).with_context(at)?
        } else {
            let mut text = if let Some(m) = v.get("messages") {
                let kwargs = match v.get("chat_template_kwargs") {
                    Some(k) => serde_json::from_value(k.clone()).with_context(at)?,
                    None => Default::default(),
                };
                template
                    .as_ref()
                    .context("the model has no chat template")?
                    .render_json(m, &Value::Null, &kwargs)
                    .with_context(at)?
            } else if let Some(Value::String(t)) = v.get("text") {
                t.clone()
            } else {
                bail!("{}: no messages, text or tokens", at());
            };
            if let Some(Value::String(s)) = v.get("suffix") {
                text.push_str(s);
            }
            // As the server: a template that writes the BOS token itself gets no second one, plain
            // text always gets it.
            let has_bos = v.get("messages").is_some()
                && tok.add_bos()
                && !bos.is_empty()
                && text.starts_with(&bos);
            tok.encode_with(&text, !has_bos, true)
        };
        let ids: Vec<u32> = ids;
        ensure!(!ids.is_empty(), "{}: an empty prompt", at());
        ensure!(
            ids.len() <= MAX_PROMPT,
            "{}: {} tokens, at most {MAX_PROMPT}",
            at(),
            ids.len()
        );
        out.push(ids);
    }
    ensure!(!out.is_empty(), "no prompts in {}", args.prompts.display());
    Ok(out)
}

/// The safetensors file, its size known from the start, written row by row.
struct Output {
    file: std::fs::File,
    data: u64,
    shape: [usize; 3],
}

impl Output {
    fn create(
        path: &std::path::Path,
        rows: usize,
        layers: usize,
        n: usize,
    ) -> anyhow::Result<Self> {
        let block = rows * layers * n * 4;
        let mut header = serde_json::Map::new();
        for (i, name) in POINTS.iter().enumerate() {
            header.insert(
                (*name).into(),
                json!({"dtype": "F32", "shape": [rows, layers, n], "data_offsets": [i * block, (i + 1) * block]}),
            );
        }
        for (i, name) in ["prompt", "position", "token"].iter().enumerate() {
            let at = POINTS.len() * block + i * rows * 8;
            header.insert(
                (*name).into(),
                json!({"dtype": "I64", "shape": [rows], "data_offsets": [at, at + rows * 8]}),
            );
        }
        let mut text = serde_json::to_vec(&header)?;
        text.resize(text.len().next_multiple_of(8), b' ');
        let mut file = std::fs::File::create(path).with_context(|| path.display().to_string())?;
        file.write_all(&(text.len() as u64).to_le_bytes())?;
        file.write_all(&text)?;
        let data = 8 + text.len() as u64;
        file.set_len(data + (POINTS.len() * block + 3 * rows * 8) as u64)?;
        Ok(Self {
            file,
            data,
            shape: [rows, layers, n],
        })
    }

    fn values(&self, point: usize, row: usize, il: usize, v: &[f32]) -> std::io::Result<()> {
        let [rows, layers, n] = self.shape;
        let at = ((point * rows + row) * layers + il) * n * 4;
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.file.write_all_at(&bytes, self.data + at as u64)
    }

    fn index(&self, row: usize, v: [i64; 3]) -> std::io::Result<()> {
        let [rows, layers, n] = self.shape;
        let base = POINTS.len() * rows * layers * n * 4;
        for (i, x) in v.iter().enumerate() {
            let at = base + (i * rows + row) * 8;
            self.file
                .write_all_at(&x.to_le_bytes(), self.data + at as u64)?;
        }
        Ok(())
    }
}
