//! What a checkpoint says about itself, for `/v1/models`' `meta` and `/props` (#1395): the
//! fields llama.cpp's server publishes (`n_ctx_train`, `n_vocab`, `vocab_type`, `n_embd`,
//! `n_params`, `size`, `ftype`), the checkpoint's name and its chat template. Every field is
//! `None` when the checkpoint does not say: the API leaves it out rather than guess.

use std::path::Path;

use crate::gguf::GgufFile;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelMeta {
    /// The model's native context (GGUF `<arch>.context_length`; a safetensors checkpoint's
    /// `max_position_embeddings`, which the conversion writes there).
    pub n_ctx_train: Option<u64>,
    /// Tokens in the vocabulary.
    pub n_vocab: Option<u64>,
    /// llama.cpp's `llama_vocab_type` ([`vocab_type`]).
    pub vocab_type: Option<u32>,
    /// The input embedding width (GGUF `<arch>.embedding_length`).
    pub n_embd: Option<u64>,
    /// Elements of every weight tensor, as llama.cpp counts them.
    pub n_params: Option<u64>,
    /// Bytes of every weight tensor.
    pub size: Option<u64>,
    /// GGUF `general.file_type` (GGUF files only).
    pub ftype: Option<u64>,
    /// The checkpoint's file or directory NAME, never a path ([`file_name`]).
    pub file_name: Option<String>,
    /// The chat template the server renders with (`--chat-template-file` or the model's).
    pub chat_template: Option<String>,
    /// What that template can do, probed at load (`/props`' `chat_template_caps`, #1421).
    pub template_caps: Option<crate::chat_template::caps::Caps>,
    /// The model's reasoning and its efforts (`/v1/models`' `capabilities`, #1421).
    pub reasoning: Reasoning,
    /// The control vector the server steers replies with (`--control-vector`), if any.
    pub control_vector: Option<ControlVector>,
}

/// A loaded control vector, as `/props` and `/v1/models` show it.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ControlVector {
    /// The file's name, never a path.
    pub file: String,
    /// `add` or `project`.
    pub mode: String,
    pub scale: f64,
    /// Whether requests without a `control_vector` field are steered: `on` or `off`.
    pub default: String,
    /// The first and last layer it applies to.
    pub layers: [usize; 2],
    /// It is part of the weights (`--control-vector-override`): no request can turn it off.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub fixed: bool,
}

/// What a model's reasoning takes (#1421), from its chat format and its template's probe.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Reasoning {
    /// The model writes reasoning the server separates, and a thinking budget can end.
    pub thinking: bool,
    /// Efforts give the model different reasoning.
    pub effort: bool,
    /// `low` ... `max`, then the template's own `none` / `minimal` when it has them, then
    /// `off`. Empty: none is supported.
    pub levels: Vec<EffortLevel>,
    /// The level a request without an effort runs at, when it is one of them.
    pub default: Option<String>,
}

/// One effort a request may send.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffortLevel {
    pub name: String,
    /// A request with it is taken and does what the level says.
    pub supported: bool,
    /// It renders like this other level.
    pub maps_to: Option<String>,
    /// `off` on a template without one: the engine closes the reasoning as soon as it opens.
    pub by_engine: bool,
}

impl ModelMeta {
    /// The metadata of the whole checkpoint `g` (before a tensor-parallel rank takes its share),
    /// opened from `path`. `n_vocab` comes from the loaded tokenizer.
    pub fn from_gguf(g: &GgufFile, path: &Path, n_vocab: Option<usize>) -> Self {
        let arch = g.architecture();
        let arch_u64 = |key: &str| {
            arch.as_deref()
                .and_then(|a| g.get_u64(&format!("{a}.{key}")))
                .filter(|&v| v > 0)
        };
        let tensors = g.tensors();
        let is_gguf = matches!(
            crate::model_file::detect(path),
            crate::model_file::Format::Gguf
        );
        Self {
            n_ctx_train: arch_u64("context_length"),
            n_vocab: n_vocab.filter(|&n| n > 0).map(|n| n as u64),
            vocab_type: g
                .get_str("tokenizer.ggml.model")
                .and_then(|m| vocab_type(&m)),
            n_embd: arch_u64("embedding_length"),
            n_params: (!tensors.is_empty()).then(|| tensors.iter().map(|t| t.elements()).sum()),
            size: (!tensors.is_empty()).then(|| tensors.iter().map(|t| t.size).sum()),
            ftype: is_gguf.then(|| g.get_u64("general.file_type")).flatten(),
            file_name: file_name(path),
            chat_template: None,
            template_caps: None,
            reasoning: Reasoning::default(),
            control_vector: None,
        }
    }
}

/// llama.cpp's `llama_vocab_type` for a GGUF `tokenizer.ggml.model` (as `llama-vocab.cpp` maps
/// it): 1 SPM, 2 BPE, 3 WPM, 4 UGM, 5 RWKV, 6 PLaMo-2, 8 PLaMo-3, 0 for none; `None` for a
/// name llama.cpp does not know.
pub fn vocab_type(tokenizer_model: &str) -> Option<u32> {
    Some(match tokenizer_model {
        "no_vocab" | "none" => 0,
        "llama" => 1,
        "gpt2" | "hybriddna" | "whitespace" | "gemma4" => 2,
        "bert" => 3,
        "t5" => 4,
        "rwkv" => 5,
        "plamo2" => 6,
        "plamo3" => 8,
        _ => return None,
    })
}

/// The last component of `path` (a GGUF file, a split model's first shard, or a safetensors
/// checkpoint directory): the name clients may see, never the directories above it.
pub fn file_name(path: &Path) -> Option<String> {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|n| !n.is_empty())
}

#[cfg(test)]
mod tests;
