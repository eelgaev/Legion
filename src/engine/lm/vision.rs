//! Images in prompts (#146, `--mmproj`; #1195; #1217; #1219; #1489): the vision tower of a
//! Qwen3.5 / Qwen3.6 / Qwen3.8-Flash-Next, Gemma 4, GLM-5.3-Flash or Pixtral (NemoChonk Nano)
//! mmproj, or the one an HF checkpoint ships (`model.visual.*`, `model.vision_tower.*`), and how a request's images become its
//! tokens and their input rows.
//!
//! Qwen's chat template renders one `<|vision_start|><|image_pad|><|vision_end|>` per image, in
//! the order the messages carry them. Each `<|image_pad|>` becomes `nx × ny` of itself, one per
//! merged patch. Gemma 4's renders one `<|image|>`, which becomes `<|image>`, `nx × ny` of
//! itself and `<image|>` (as llama.cpp's mtmd places Gemma 4's images). GLM-5.3-Flash's
//! (#1219) renders `<|begin_of_image|><|image|><|end_of_image|>`; its `<|image|>` becomes
//! `nx × ny` of itself, one position each. Pixtral's (#1489) is one `[IMG]`: `ny` lines of `nx`
//! of itself with `[IMG_BREAK]` between them (a row of the tower too), then `[IMG_END]`, one
//! position each. [`Vision::expand`] needs
//! only the preprocessed size, so token counting does not run the tower. [`Vision::encode`]
//! then runs it, giving the sequence's [`Media`] (the rows and positions the model reads) and
//! its prefix-cache key: the prompt with every image token replaced by an id from the image's
//! hash, above any vocabulary, so the prefix cache matches an image only against the same
//! image.
//!
//! The tower runs one image at a time on the language model's first GPU (Legion's kernels on a
//! stream of its own, so other sequences keep decoding; #1195), its weights where
//! `--mmproj-mode` keeps them (#1488), or on the CPU without one or with `--mmproj-mode cpu`
//! (`LEGION_DEBUG_VISION_CPU=1` keeps it there too, for A/B runs). An image sent again (the same
//! bytes, as a chat resends its images every turn) takes its rows from a small cache instead.

use std::hash::{Hash, Hasher};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::ggml::Backend;
use crate::gguf::GgufFile;
use crate::model::core::{ImageLayout, ImageSpan, Media};
use crate::tokenizer::Tokenizer;
use crate::vision::hold::{MmprojMode, Need};
use crate::vision::{
    Encoder, EncoderConfig, ImageEmbedding, Preprocessed, Projector, VisionError, VisionHparams,
};

use super::super::{EngineError, ImageInput};
use super::LoadError;
use super::image_room::Desk;

/// The placeholder token each image's tokens repeat (Qwen-VL).
const IMAGE_PAD: &str = "<|image_pad|>";

/// Gemma 4's image placeholder (one per image in its template, repeated per image token), and
/// the tokens around an image's tokens (llama.cpp's mtmd, `PROJECTOR_TYPE_GEMMA4V`).
const GEMMA_IMAGE: &str = "<|image|>";
const GEMMA_IMAGE_OPEN: &str = "<|image>";
const GEMMA_IMAGE_CLOSE: &str = "<image|>";

/// Most CPU threads the tower takes, so other work on the host keeps some cores.
const MAX_THREADS: usize = 8;

/// Host memory the encoded images' rows may keep (a 1024 × 768 image's are 7.5 MiB at the
/// width of Qwen3.8-Flash-Next).
const ROW_CACHE_BYTES: usize = 256 << 20;

/// The language models whose positions are Qwen-VL's M-RoPE: Qwen3.5 / Qwen3.6 and
/// Qwen3.8-Flash-Next (`qwen4exp`, whose image tokens' n-gram rows hash `<|image_pad|>` as the
/// reference does: the placeholders stay in the token stream).
const ARCHS: [&str; 3] = ["qwen35", "qwen35moe", "qwen4exp"];

/// Gemma 4 (#1217): one position per image token, `<|image>` and `<image|>` around them.
const GEMMA_ARCH: &str = "gemma4";

/// GLM-5.3-Flash (#1219): its template renders `<|begin_of_image|><|image|><|end_of_image|>`
/// per image; `<|image|>` repeats once per image token (as its HF processor and llama.cpp's
/// mtmd place them). Its text layers take no positions (NoPE), its images one per token.
const GLM_ARCH: &str = "glm5-next";
const GLM_IMAGE: &str = "<|image|>";

/// Pixtral (#1489): the placeholder, the token after each line of image tokens but the last, and
/// the one after the image (llama.cpp's mtmd, `PROJECTOR_TYPE_PIXTRAL`).
const PIXTRAL_IMAGE: &str = "[IMG]";
const PIXTRAL_BREAK: &str = "[IMG_BREAK]";
const PIXTRAL_CLOSE: &str = "[IMG_END]";

/// The tower each language model architecture takes. One not named here takes a `pixtral` tower
/// if its tokenizer has that one's tokens ([`check_pair`]): the tower asks nothing else of it.
fn projector_of(arch: &str) -> Option<Projector> {
    match arch {
        GEMMA_ARCH => Some(Projector::Gemma4v),
        GLM_ARCH => Some(Projector::Glm5v),
        a if ARCHS.contains(&a) => Some(Projector::Qwen3vl),
        _ => None,
    }
}

/// Whether a language model of architecture `arch` reads images through a `projector` tower.
fn check_pair(arch: &str, projector: Projector) -> Result<(), String> {
    let name = match projector {
        Projector::Qwen3vl => "Qwen-VL",
        Projector::Gemma4v => "Gemma 4",
        Projector::Glm5v => "GLM-5.3-Flash",
        Projector::Pixtral => "Pixtral",
    };
    match projector_of(arch) {
        Some(p) if p == projector => Ok(()),
        None if projector == Projector::Pixtral => Ok(()),
        Some(_) => Err(format!("a {name} vision tower for a {arch} language model")),
        None => Err(format!(
            "a {name} vision tower needs a Qwen3.5 / Qwen3.6 / Qwen3.8-Flash-Next, Gemma 4 or \
             GLM-5.3-Flash language model ({}, {GEMMA_ARCH}, {GLM_ARCH}), not {arch}",
            ARCHS.join(", ")
        )),
    }
}

pub(super) struct Vision {
    tower: Mutex<Tower>,
    hp: VisionHparams,
    marks: Marks,
    rows: Mutex<RowCache>,
    /// Requests with images being encoded ([`Reading`]).
    readers: AtomicUsize,
    desk: OnceLock<Arc<Desk>>,
}

/// How a model's prompts mark images.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Marks {
    /// The placeholder the template renders once per image, repeated once per image token.
    pad: u32,
    /// Tokens put before and after an image's tokens (the template's placeholder has none).
    open: Option<u32>,
    close: Option<u32>,
    /// The token between an image's lines of tokens, a row of the tower's too (Pixtral).
    line_break: Option<u32>,
    layout: ImageLayout,
}

impl Marks {
    /// The marks of language models that take a `projector` tower, from `tokenizer`.
    fn of(projector: Projector, tokenizer: &Tokenizer) -> Result<Self, String> {
        let id =
            |t: &str| (tokenizer.token_id(t)).ok_or_else(|| format!("the tokenizer has no {t}"));
        Ok(match projector {
            Projector::Gemma4v => Marks {
                pad: id(GEMMA_IMAGE)?,
                open: Some(id(GEMMA_IMAGE_OPEN)?),
                close: Some(id(GEMMA_IMAGE_CLOSE)?),
                line_break: None,
                layout: ImageLayout::Sequential,
            },
            Projector::Glm5v => Marks {
                pad: id(GLM_IMAGE)?,
                open: None,
                close: None,
                line_break: None,
                layout: ImageLayout::Sequential,
            },
            Projector::Pixtral => Marks {
                pad: id(PIXTRAL_IMAGE)?,
                open: None,
                close: Some(id(PIXTRAL_CLOSE)?),
                line_break: Some(id(PIXTRAL_BREAK)?),
                layout: ImageLayout::Sequential,
            },
            Projector::Qwen3vl => Marks {
                pad: id(IMAGE_PAD)?,
                open: None,
                close: None,
                line_break: None,
                layout: ImageLayout::MRope,
            },
        })
    }
}

/// `tokens` with each placeholder of `marks` (one per image, in order) expanded to its image's
/// tokens, for images of `grids` (`nx × ny` tokens each), and where each image's tokens start.
fn expand_tokens(
    tokens: &[u32],
    marks: &Marks,
    grids: &[(usize, usize)],
) -> (Vec<u32>, Vec<usize>) {
    let n: usize = grids.iter().map(|&(x, y)| (x + 1) * y + 2).sum();
    let mut out = Vec::with_capacity(tokens.len() + n);
    let mut starts = Vec::with_capacity(grids.len());
    let mut grids = grids.iter();
    for &t in tokens {
        if t != marks.pad {
            out.push(t);
            continue;
        }
        let &(nx, ny) = grids.next().expect("a grid per placeholder");
        out.extend(marks.open);
        starts.push(out.len());
        for line in 0..ny {
            if line > 0 {
                out.extend(marks.line_break);
            }
            out.extend(std::iter::repeat_n(marks.pad, nx));
        }
        out.extend(marks.close);
    }
    (out, starts)
}

/// Where the tower runs.
enum Tower {
    Cpu(Encoder),
    #[cfg(feature = "cuda")]
    Gpu(crate::vision::GpuEncoder),
}

/// Set when a load puts a vision tower on a GPU; [`super::LmEngine::load`] clears it before a
/// load and retries with the CPU tower only if the failed load had a GPU tower (a text-only
/// checkpoint or a tower the GPU kernels don't take gains nothing from a second load).
static ON_GPU: AtomicBool = AtomicBool::new(false);

/// Clears the GPU-tower note before a load.
pub(super) fn clear_placed_on_gpu() {
    ON_GPU.store(false, Ordering::Relaxed);
}

/// Whether a vision tower went on a GPU since [`clear_placed_on_gpu`].
pub(super) fn placed_on_gpu() -> bool {
    ON_GPU.load(Ordering::Relaxed)
}

/// The GPU tower `load` makes in `mode`; in the default mode, where that fails (no pinned host
/// memory for the weights), the one it makes with the weights in VRAM: the same rows, where the
/// CPU would take tens of seconds an image. `Ok(None)`: the kernels do not take it in any mode.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn first_that_loads<T, E: std::fmt::Display>(
    mode: MmprojMode,
    mut load: impl FnMut(MmprojMode) -> Result<Option<T>, E>,
) -> Result<T, String> {
    let not_taken = || "the GPU kernels do not take this device or tower".to_string();
    let why = match load(mode) {
        Ok(t) => return t.ok_or_else(not_taken),
        Err(e) => e.to_string(),
    };
    if mode != MmprojMode::Swap {
        return Err(why);
    }
    match load(MmprojMode::Vram) {
        Ok(Some(t)) => {
            tracing::warn!(
                error = %why,
                "vision: no host copy of the tower's weights; they stay in GPU memory \
                 (--mmproj-mode vram)"
            );
            Ok(t)
        }
        Ok(None) => Err(not_taken()),
        Err(e) => Err(format!("{why}; with its weights in GPU memory: {e}")),
    }
}

/// An image's rows, or an error where one is not a number or infinite: the request ends there,
/// before the rows reach the row cache or the KV.
fn finite(e: ImageEmbedding) -> Result<ImageEmbedding, VisionError> {
    match e.data.iter().position(|v| !v.is_finite()) {
        None => Ok(e),
        Some(i) => Err(VisionError::Compute(format!(
            "the image's row {} of {} is not finite",
            i / e.n_embd.max(1),
            e.n_tokens()
        ))),
    }
}

impl Tower {
    /// The mode it runs in, which may not be the one asked for ([`Self::place`]).
    fn mode(&self) -> MmprojMode {
        match self {
            Tower::Cpu(_) => MmprojMode::Cpu,
            #[cfg(feature = "cuda")]
            Tower::Gpu(e) => e.mode(),
        }
    }

    fn config(&self) -> &EncoderConfig {
        match self {
            Tower::Cpu(e) => e.config(),
            #[cfg(feature = "cuda")]
            Tower::Gpu(e) => e.config(),
        }
    }

    /// `p`'s rows; `alone`: the engine runs nothing else meanwhile, so a GPU encode may take
    /// the whole GPU ([`crate::vision::share`]).
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    fn encode(&mut self, p: &Preprocessed, alone: bool) -> Result<ImageEmbedding, VisionError> {
        match self {
            Tower::Cpu(e) => e.encode(p),
            #[cfg(feature = "cuda")]
            Tower::Gpu(e) => e.encode_with(p, alone),
        }
    }

    /// The CPU tower `enc`, or its GPU twin on CUDA device `gpu`, the weights where `mode`
    /// keeps them (#1488). In the default mode a tower whose host copy cannot be made keeps its
    /// weights in VRAM ([`first_that_loads`]), and the CPU runs one the GPU does not take; a
    /// mode asked for is an error then. Notes a GPU tower for [`placed_on_gpu`].
    fn place(enc: Encoder, gpu: Option<usize>, mode: MmprojMode) -> Result<Self, String> {
        #[cfg(feature = "cuda")]
        {
            let cpu_only = std::env::var_os("LEGION_DEBUG_VISION_CPU").is_some_and(|v| v == "1");
            if let Some(dev) = gpu.filter(|_| mode.on_gpu() && !cpu_only) {
                let load = |m| crate::vision::GpuEncoder::new_in(&enc, dev, m);
                let why = match first_that_loads(mode, load) {
                    Ok(g) => {
                        ON_GPU.store(true, Ordering::Relaxed);
                        return Ok(Tower::Gpu(g));
                    }
                    Err(why) => why,
                };
                if mode.insists() {
                    return Err(format!(
                        "--mmproj-mode {}: the vision tower did not load on GPU {dev}: {why}",
                        mode.name()
                    ));
                }
                tracing::warn!(
                    device = dev,
                    error = %why,
                    "vision: the tower did not load on the GPU; it runs on the CPU"
                );
                return Ok(Tower::Cpu(enc));
            }
        }
        if gpu.is_none() && mode.insists() {
            return Err(format!(
                "--mmproj-mode {}: the model runs on no CUDA GPU (swap and cpu run the vision \
                 tower on the CPU then)",
                mode.name()
            ));
        }
        Ok(Tower::Cpu(enc))
    }

    /// The free VRAM `p` needs to be read at full speed
    /// ([`crate::vision::GpuEncoder::need_of`]).
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    fn need_of(&self, p: &Preprocessed, several: bool) -> Option<Need> {
        match self {
            Tower::Cpu(_) => None,
            #[cfg(feature = "cuda")]
            Tower::Gpu(e) => e.need_of(p, several),
        }
    }

    /// After the last image for now ([`crate::vision::GpuEncoder::settle`]).
    fn settle(&mut self) {
        match self {
            Tower::Cpu(_) => {}
            #[cfg(feature = "cuda")]
            Tower::Gpu(e) => {
                if let Err(e) = e.settle() {
                    tracing::warn!(error = %e, "vision: the tower's GPU memory was not given back");
                }
            }
        }
    }

    /// The last image's copies ahead of its first kernel, and how its weights were reached.
    fn last_reach(&self) -> (Duration, &'static str) {
        match self {
            Tower::Cpu(_) => (Duration::ZERO, "read by the CPU"),
            #[cfg(feature = "cuda")]
            Tower::Gpu(e) => {
                let (copy, reach) = e.last_reach();
                (copy, reach.map_or("in GPU memory", |r| r.name()))
            }
        }
    }

    /// Where the weights are between images, and their bytes (0: not counted, on the CPU).
    fn weights_at(&self) -> (&'static str, usize) {
        match self {
            Tower::Cpu(_) => ("host memory", 0),
            #[cfg(feature = "cuda")]
            Tower::Gpu(e) => e.weights_at(),
        }
    }

    /// Device memory the largest image's scratch takes on the GPU (0 on the CPU).
    fn scratch_bytes(&self) -> usize {
        match self {
            Tower::Cpu(_) => 0,
            #[cfg(feature = "cuda")]
            Tower::Gpu(e) => e.scratch_bytes(),
        }
    }

    /// The room an image's scratch leaves the language model's step buffers on the GPU
    /// ([`crate::vision::GpuEncoder::steps_room`]); `None` on the CPU.
    fn steps_room(&self) -> Option<Arc<AtomicUsize>> {
        match self {
            Tower::Cpu(_) => None,
            #[cfg(feature = "cuda")]
            Tower::Gpu(e) => Some(e.steps_room()),
        }
    }

    /// The room a copy of the whole tower leaves beside that
    /// ([`crate::vision::GpuEncoder::whole_leaves`]); `None` on the CPU.
    fn whole_leaves(&self) -> Option<Arc<AtomicUsize>> {
        match self {
            Tower::Cpu(_) => None,
            #[cfg(feature = "cuda")]
            Tower::Gpu(e) => Some(e.whole_leaves()),
        }
    }

    fn place_name(&self) -> String {
        match self {
            Tower::Cpu(_) => "the CPU".into(),
            #[cfg(feature = "cuda")]
            Tower::Gpu(e) => format!("GPU {}", e.device()),
        }
    }
}

/// Encoded images' rows by the image's hash and grid, least recently used first.
#[derive(Default)]
struct RowCache {
    entries: Vec<(u64, usize, usize, Arc<[f32]>)>,
    bytes: usize,
}

impl RowCache {
    fn get(&mut self, hash: u64, nx: usize, ny: usize) -> Option<Arc<[f32]>> {
        let i = self
            .entries
            .iter()
            .position(|e| (e.0, e.1, e.2) == (hash, nx, ny))?;
        let e = self.entries.remove(i);
        let rows = e.3.clone();
        self.entries.push(e);
        Some(rows)
    }

    fn put(&mut self, hash: u64, nx: usize, ny: usize, rows: Arc<[f32]>, limit: usize) {
        let size = rows.len() * 4;
        if size > limit || self.get(hash, nx, ny).is_some() {
            return;
        }
        while self.bytes + size > limit {
            let e = self.entries.remove(0);
            self.bytes -= e.3.len() * 4;
        }
        self.bytes += size;
        self.entries.push((hash, nx, ny, rows));
    }
}

/// An image of a prompt, placed and preprocessed, not yet encoded.
pub(super) struct Pending {
    start: usize,
    /// Its rows, `nx × ny` as the tower gives them ([`VisionHparams::rows_of`]).
    nx: usize,
    ny: usize,
    pixels: Preprocessed,
    hash: u64,
}

impl Vision {
    /// Loads the mmproj `path` (`--mmproj`) for a language model of architecture `arch` and
    /// width `n_embd`, onto CUDA device `gpu` when there is one. A directory is an HF
    /// checkpoint whose own tower is taken (#1220: a GGUF language model with the safetensors
    /// snapshot's tower, no converted mmproj needed). `mode`: [`Tower::place`]'s.
    pub(super) fn load(
        path: &Path,
        arch: &str,
        n_embd: usize,
        tokenizer: &Tokenizer,
        threads: usize,
        gpu: Option<usize>,
        mode: MmprojMode,
    ) -> Result<Self, LoadError> {
        let err = |e: String| LoadError::Device(format!("--mmproj {}: {e}", path.display()));
        let g = open_mmproj(path).map_err(err)?;
        Self::from_gguf(&g, arch, n_embd, tokenizer, threads, gpu, mode).map_err(err)
    }

    /// The vision tower the HF checkpoint `dir` ships (`model.visual.*`), if it has one, for a
    /// language model of architecture `arch` and width `n_embd`, onto CUDA device `gpu` when
    /// there is one.
    pub(super) fn from_checkpoint(
        dir: &Path,
        arch: &str,
        n_embd: usize,
        tokenizer: &Tokenizer,
        threads: usize,
        gpu: Option<usize>,
        mode: MmprojMode,
    ) -> Result<Option<Self>, String> {
        if projector_of(arch).is_none() {
            return Ok(None);
        }
        let Some(g) = crate::hf::open_vision(dir).map_err(|e| e.to_string())? else {
            return Ok(None);
        };
        Self::from_gguf(&g, arch, n_embd, tokenizer, threads, gpu, mode).map(Some)
    }

    /// The tower `g` (an mmproj, or a checkpoint's tower opened as one) for a language model
    /// of architecture `arch`.
    fn from_gguf(
        g: &GgufFile,
        arch: &str,
        n_embd: usize,
        tokenizer: &Tokenizer,
        threads: usize,
        gpu: Option<usize>,
        mode: MmprojMode,
    ) -> Result<Self, String> {
        let mut backend = Backend::cpu().map_err(|e| e.to_string())?;
        backend.set_threads(threads.clamp(1, MAX_THREADS));
        let encoder = Encoder::from_gguf(g, backend).map_err(|e| e.to_string())?;
        let projector = encoder.hparams().projector;
        check_pair(arch, projector)?;
        let marks = Marks::of(projector, tokenizer)?;
        let out = encoder.config().n_out;
        if out != n_embd {
            return Err(format!(
                "its rows are {out} wide, the language model's embeddings {n_embd}"
            ));
        }
        let hp = encoder.hparams().clone();
        // The GPU tower keeps its own copy of the weights: the CPU tower's are dropped then.
        let tower = Tower::place(encoder, gpu, mode)?;
        let (weights, bytes) = tower.weights_at();
        let mode = tower.mode();
        tracing::info!(
            tower = %g.path().display(),
            layers = tower.config().n_layer,
            mmproj_mode = mode.name(),
            weights,
            weights_mib = bytes >> 20,
            largest_image_scratch_mib = tower.scratch_bytes() >> 20,
            "vision: images accepted (the vision tower runs on {})",
            tower.place_name()
        );
        Ok(Self {
            tower: Mutex::new(tower),
            hp,
            marks,
            rows: Mutex::new(RowCache::default()),
            readers: AtomicUsize::new(0),
            desk: OnceLock::new(),
        })
    }

    /// The mode its tower runs in.
    pub(super) fn mode(&self) -> MmprojMode {
        self.tower.lock().unwrap_or_else(|e| e.into_inner()).mode()
    }

    /// The kind of its tower.
    pub(super) fn projector(&self) -> Projector {
        self.hp.projector
    }

    /// Images ask for VRAM of the chats' history from now on, at the desk returned: the
    /// engine's worker serves it ([`Desk`]).
    /// `cached`: the expert cache gives it.
    pub(super) fn open_desk(&self, cached: bool) -> Arc<Desk> {
        (self.desk.get_or_init(|| Arc::new(Desk::new(cached)))).clone()
    }

    fn tower(&self) -> std::sync::MutexGuard<'_, Tower> {
        self.tower.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Encodes `p` when the tower is free, with `left` images of its request to go after it.
    /// The rows, whether it ran `alone`, and its time but for the wait for the tower, the copies
    /// ahead of the kernels and the way to the weights.
    fn read(
        &self,
        p: &Preprocessed,
        left: usize,
        alone: impl Fn() -> bool,
    ) -> Result<(ImageEmbedding, bool, Duration, Duration, &'static str), VisionError> {
        let mut tower = self.tower();
        let mut clear = false;
        if let Some(desk) = self.desk.get() {
            let several = left > 0 || self.readers.load(Ordering::SeqCst) > 1;
            // Also one that finds its VRAM free asks while a prompt waits: the prompt has a step
            // then before this image is read.
            let need = tower.need_of(p, several);
            if let Some(need) = need.filter(|n| n.short || desk.prompt_waits()) {
                let want = need.bytes;
                let answered = desk.ask(want, need.steps);
                clear = answered && desk.is_clear();
                if !answered {
                    tracing::info!(
                        want_mib = want >> 20,
                        "vision: a long step runs, the image is read with the GPU memory free now"
                    );
                }
            }
        }
        // Asked once the tower is ours: an encode queued behind another one sees the engine
        // as it is when its own encode starts.
        let was_alone = clear || alone();
        let t = Instant::now();
        let e = finite(tower.encode(p, was_alone)?)?;
        let (copy, reach) = tower.last_reach();
        Ok((e, was_alone, t.elapsed(), copy, reach))
    }

    /// Device memory the GPU tower's largest image's scratch takes (0 on the CPU), for the
    /// language model's budgets on that GPU.
    pub(super) fn gpu_scratch_bytes(&self) -> usize {
        self.tower.lock().unwrap().scratch_bytes()
    }

    /// [`Tower::steps_room`].
    pub(super) fn steps_room(&self) -> Option<Arc<AtomicUsize>> {
        self.tower.lock().unwrap().steps_room()
    }

    /// Whether an image is being encoded, not one that still asks for VRAM ([`Desk::ask`]).
    pub(super) fn reads(&self) -> bool {
        matches!(
            self.tower.try_lock(),
            Err(std::sync::TryLockError::WouldBlock)
        ) && !self.desk.get().is_some_and(|d| d.asks())
    }

    /// Waits for the image being encoded, if any ([`Self::reads`]).
    pub(super) fn wait(&self) {
        while self.reads() {
            std::thread::sleep(Duration::from_micros(200));
        }
    }

    /// [`Tower::whole_leaves`].
    pub(super) fn whole_leaves(&self) -> Option<Arc<AtomicUsize>> {
        self.tower().whole_leaves()
    }

    /// The token each image is one of in the rendered prompt.
    pub(super) fn pad(&self) -> u32 {
        self.marks.pad
    }

    /// Expands each image placeholder of `tokens` (one per image, in order) to its image's
    /// tokens (with Gemma 4's `<|image>` and `<image|>` around them, or Pixtral's row breaks).
    /// `hashes`: each image's [`image_hash`].
    pub(super) fn expand(
        &self,
        tokens: Vec<u32>,
        images: &[&ImageInput],
        hashes: &[u64],
    ) -> Result<(Vec<u32>, Vec<Pending>), EngineError> {
        let pads = tokens.iter().filter(|&&t| t == self.marks.pad).count();
        if pads != images.len() {
            return Err(EngineError::InvalidRequest(format!(
                "{} images, but the prompt has {pads} image placeholders",
                images.len()
            )));
        }
        let hp = &self.hp;
        let merge = hp.spatial_merge_size as usize;
        let mut pending = Vec::with_capacity(images.len());
        let mut grids = Vec::with_capacity(images.len());
        for (img, &hash) in images.iter().zip(hashes) {
            let pixels = crate::vision::preprocess(hp, &img.bytes)
                .map_err(|e| EngineError::InvalidRequest(format!("image: {e}")))?;
            let (nx, ny) = (
                pixels.grid_w as usize / merge,
                pixels.grid_h as usize / merge,
            );
            // Gemma 4's steps and rings hold an image of up to this many tokens whole (#1217):
            // a bigger one is refused, never cut (the resize keeps every image within it).
            // Qwen-VL's images read causally, so a step may cut them.
            if hp.projector == crate::vision::Projector::Gemma4v && nx * ny > hp.max_image_tokens()
            {
                return Err(EngineError::InvalidRequest(format!(
                    "image: {nx} x {ny} tokens, more than the {} one image may take",
                    hp.max_image_tokens()
                )));
            }
            grids.push((nx, ny));
            let (nx, ny) = hp.rows_of(nx, ny);
            pending.push(Pending {
                start: 0,
                nx,
                ny,
                pixels,
                hash,
            });
        }
        let (out, starts) = expand_tokens(&tokens, &self.marks, &grids);
        for (p, s) in pending.iter_mut().zip(starts) {
            p.start = s;
        }
        Ok((out, pending))
    }

    /// Runs the tower over `pending` (of `tokens`): the sequence's [`Media`] and prefix-cache key.
    /// `alone()`: whether the engine runs nothing else, asked as each image's encode starts
    /// (holding the tower).
    pub(super) fn encode(
        &self,
        tokens: &[u32],
        pending: Vec<Pending>,
        alone: impl Fn() -> bool,
    ) -> Result<(Arc<Media>, Vec<u32>), EngineError> {
        let mut key = tokens.to_vec();
        let mut spans = Vec::with_capacity(pending.len());
        let mut n_embd = 0;
        let reencode = reencode();
        let mut left = pending.len();
        // From this request's first image to encode to its last.
        let mut reading = None;
        for p in pending {
            left -= 1;
            let cached = if reencode {
                None
            } else {
                self.rows
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(p.hash, p.nx, p.ny)
            };
            let rows = match cached {
                Some(rows) => {
                    tracing::info!(tokens = p.nx * p.ny, "vision: image rows from the cache");
                    rows
                }
                None => {
                    let t = Instant::now();
                    reading.get_or_insert_with(|| Reading::start(self));
                    let read = blocking(|| self.read(&p.pixels, left, &alone));
                    let (e, was_alone, took, copy, weights) = read.map_err(|e| {
                        tracing::error!(tokens = p.nx * p.ny, error = %e, "vision: image not encoded");
                        EngineError::Internal(format!("vision encoder: {e}"))
                    })?;
                    assert_eq!((e.nx, e.ny), (p.nx, p.ny), "the tower's grid");
                    let ms = t.elapsed().as_millis() as u64;
                    let copy_ms = copy.as_millis() as u64;
                    let compute_ms = took.saturating_sub(copy).as_millis() as u64;
                    if reencode {
                        tracing::info!(
                            tokens = e.n_tokens(),
                            ms,
                            copy_ms,
                            compute_ms,
                            weights,
                            alone = was_alone,
                            rows = %format!("{:016x}", rows_hash(&e.data)),
                            "vision: image encoded"
                        );
                    } else {
                        tracing::info!(
                            tokens = e.n_tokens(),
                            ms,
                            copy_ms,
                            compute_ms,
                            weights,
                            alone = was_alone,
                            "vision: image encoded"
                        );
                    }
                    let rows: Arc<[f32]> = e.data.into();
                    self.rows.lock().unwrap_or_else(|e| e.into_inner()).put(
                        p.hash,
                        p.nx,
                        p.ny,
                        rows.clone(),
                        ROW_CACHE_BYTES,
                    );
                    rows
                }
            };
            n_embd = rows.len() / (p.nx * p.ny);
            for (i, k) in key[p.start..p.start + p.nx * p.ny].iter_mut().enumerate() {
                *k = image_key(p.hash, i);
            }
            spans.push(ImageSpan {
                start: p.start,
                nx: p.nx,
                ny: p.ny,
                rows,
            });
        }
        let media = Media::with_layout(spans, n_embd, self.marks.layout);
        Ok((Arc::new(media), key))
    }
}

/// A request whose images are being encoded. When the last one is done the tower gives back the
/// VRAM its weights were copied to, and the chats' history gets back what it lent.
struct Reading<'a>(&'a Vision);

impl<'a> Reading<'a> {
    fn start(v: &'a Vision) -> Self {
        v.readers.fetch_add(1, Ordering::SeqCst);
        Self(v)
    }
}

impl Drop for Reading<'_> {
    fn drop(&mut self) {
        let v = self.0;
        if v.readers.fetch_sub(1, Ordering::SeqCst) > 1 {
            return;
        }
        blocking(|| {
            let mut tower = v.tower();
            // Another request came for the tower meanwhile: it goes on with what is there.
            if v.readers.load(Ordering::SeqCst) == 0 {
                tower.settle();
                if let Some(desk) = v.desk.get() {
                    desk.give_back();
                }
            }
        });
    }
}

/// `--mmproj path`: an mmproj GGUF, or an HF checkpoint directory's own tower (#1220).
pub(super) fn open_mmproj(path: &Path) -> Result<GgufFile, String> {
    if path.is_dir() {
        return crate::hf::open_vision(path)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| "the checkpoint ships no vision tower Legion runs".to_string());
    }
    GgufFile::open(path).map_err(|e| e.to_string())
}

/// `LEGION_DEBUG_VISION_REENCODE=1` (A/B runs): every image is encoded, the row cache unused,
/// and the log names a hash of its rows' bits.
fn reencode() -> bool {
    std::env::var_os("LEGION_DEBUG_VISION_REENCODE").is_some_and(|v| v == "1")
}

/// FNV-1a over the bits of `rows`.
fn rows_hash(rows: &[f32]) -> u64 {
    rows.iter().fold(0xcbf2_9ce4_8422_2325, |h, v| {
        (h ^ u64::from(v.to_bits())).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// What tells `img` from another one in the caches.
pub(super) fn image_hash(img: &ImageInput) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    img.bytes.hash(&mut h);
    h.finish()
}

/// The prefix-cache key of token `i` of an image hashed `hash`: above `u32::MAX / 2`, which no
/// vocabulary reaches.
pub(super) fn image_key(hash: u64, i: usize) -> u32 {
    let x =
        (hash ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    0x8000_0000 | ((x >> 33) as u32)
}

/// Runs `f`, which takes seconds on the CPU, so that a multi-threaded Tokio runtime calling
/// it (`generate` is called from the server's handlers) moves its other tasks off this thread.
fn blocking<T>(f: impl FnOnce() -> T) -> T {
    match tokio::runtime::Handle::try_current() {
        Ok(h) if h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(f)
        }
        _ => f(),
    }
}

#[cfg(test)]
mod tests;
