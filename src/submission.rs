//! The benchmark file people send in with a pull request (`legion bench --submit`, #1470):
//! `benchmarks/<machine>/<date>-<model>-<hash>.toml`. These types are the whole format:
//! the server fills [`Machine`] and [`Software`] (`GET /v1/setup`), `legion bench` adds the
//! results, `scripts/check_benchmarks.py` checks the file in CI and the website reads it.
//!
//! Who sent a file in is not in it: that comes from the pull request's GitHub account.
//!
//! The fields are fixed. None of them may hold a serial number, a UUID, a host or user name, an
//! address, a port, a folder or a key: [`clean`] keeps such text out of what the machine reports,
//! and [`check`] looks at the finished file once more before it is written.

use std::sync::LazyLock;

use serde::{Deserialize, Serialize, Serializer};

/// The version of the format; goes up only when a field changes its meaning.
pub const FORMAT: u32 = 1;

/// The longest text the machine may report about itself.
const MAX_TEXT: usize = 80;
/// The longest title, description, link and command, in characters.
pub const MAX_TITLE: usize = 80;
pub const MAX_DESCRIPTION: usize = 1000;
const MAX_LINK: usize = 300;
const MAX_COMMAND: usize = 4000;

/// Where a link to the weights may point (`LINK_HOSTS` in `scripts/check_benchmarks.py` too).
const LINK_HOSTS: [&str; 1] = ["huggingface.co"];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Submission {
    pub format: u32,
    /// One line; `legion bench` proposes one.
    pub title: String,
    /// Free text, several lines if need be.
    pub description: String,
    pub date: toml::value::Datetime,
    /// Hugging Face name, `org/name`.
    pub model: String,
    /// GGUF: the file name, else empty.
    pub model_file: String,
    /// The exact weights, best at a fixed commit; empty when nobody filled it in.
    pub weights_link: String,
    /// A separate drafter (`--spec-draft`): its Hugging Face name, file and link as above, empty
    /// where unknown. Not there without one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drafter: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drafter_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drafter_link: Option<String>,
    /// A Markdown file of this repo that compares Legion with other engines ([`is_comparison`]),
    /// added by hand in the pull request. The files themselves hold Legion's results only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comparison: Option<String>,
    pub command: String,
    /// MoE only: the share of the experts in GPU memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experts_on_gpu: Option<f64>,
    /// Options in the command that may change replies slightly.
    pub changes_output: Vec<String>,
    pub machine: Machine,
    pub software: Software,
    #[serde(rename = "result")]
    pub results: Vec<ResultRow>,
}

/// The machine (the first one when several work together). `None` is left out of the file.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Machine {
    /// What people call it: `2x GB10`, `AC922, 4x V100 16GB`, `RTX 4090`.
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vendor: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub product: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    /// How many machines run the model together.
    pub machines: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu: Option<String>,
    /// GPUs in one machine, and how many of them the server uses.
    pub gpus: u32,
    pub gpus_used: u32,
    /// Memory of one GPU.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_gb: Option<u32>,
    /// `shared` with the CPU, or `separate`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory: Option<String>,
    /// Power limit of one GPU.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub power_w: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sockets: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cores: Option<u32>,
    /// Threads per core switched on now, and the most the CPU can.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub smt: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub smt_max: Option<u32>,
    /// `--numa`, on machines with more than one memory node.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub numa: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ram_gb: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ram_type: Option<String>,
    /// Configured speed, not the most the modules could do.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ram_mts: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ram_channels: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cooling: Option<String>,
    /// Free text.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extra: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_link: Option<GpuLink>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub network: Option<Network>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub disk: Vec<Disk>,
    /// The other machines, when they differ from this one.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub other: Vec<OtherMachine>,
}

/// How the GPUs reach each other and the CPU. Speeds are per direction, on paper.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct GpuLink {
    /// `nvlink`, `pcie`, or `none` where the cards cannot reach each other's memory and everything
    /// goes through the host's; only with more than one GPU.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_to_gpu: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_to_gpu_links: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_to_gpu_gb_s: Option<u32>,
    /// `nvlink`, `nvlink-c2c` or `pcie`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_to_cpu: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_to_cpu_links: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_to_cpu_gb_s: Option<u32>,
    /// With `pcie`: what the slowest card uses under load.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pcie_gen: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pcie_lanes: Option<u32>,
    /// ... and the most this card and its slot can do together.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pcie_gen_max: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pcie_lanes_max: Option<u32>,
    /// GPUs joined by NVLink, two by two.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub gpu_pairs: Vec<[u32; 2]>,
    /// `ats`, `hmm` or `none`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub addressing: Option<String>,
}

/// The network between the machines, as the server really used it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Network {
    /// `rdma` or `tcp`.
    pub used: String,
    /// `roce`, `infiniband` or `ethernet`.
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub card: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gbit: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub links: Option<u32>,
}

/// A disk something is streamed from or stored on.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Disk {
    /// `experts`, `chats` or `ngram-table`.
    pub used_for: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size_gb: Option<u32>,
    /// For example `PCIe 4.0 x4` or `SATA`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub link: Option<String>,
}

/// Another machine of the group: its number, counted from 1, and only what differs from the first.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct OtherMachine {
    pub machine: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vendor: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub product: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpus: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_gb: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ram_gb: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ram_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ram_mts: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub driver: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub legion: Option<String>,
}

/// What runs on it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Software {
    /// The commit Legion was built from.
    pub legion: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub distro: Option<String>,
    /// The version number only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kernel: Option<String>,
    pub arch: String,
    pub container: bool,
    /// Only in the file when it is true.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub virtual_machine: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub driver: Option<String>,
    /// The newest CUDA the driver supports.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cuda_driver: Option<String>,
    /// The CUDA Legion was built with.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cuda_build: Option<String>,
}

/// One row: `users` prompts of `prompt` tokens sent at the same moment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResultRow {
    /// The built-in prompt set and its version, `v1-prose`.
    pub prompts: String,
    pub users: u32,
    pub prompt: u32,
    /// The replies' length; longer than asked for where all users would not have written together.
    pub reply: u32,
    /// Prompt tokens per second, all users together, until the last one has its first token.
    #[serde(serialize_with = "short")]
    pub read_tok_s: f64,
    /// Reply tokens per second, all users together, while all of them write.
    #[serde(serialize_with = "short")]
    pub write_tok_s: f64,
    /// How long the user who waited longest waited for the first token.
    #[serde(serialize_with = "short")]
    pub first_token_s: f64,
    pub cached_tokens: u64,
    pub failed: u32,
    /// The speeds are the middle of this many runs.
    pub runs: u32,
}

/// Three digits or whole numbers: 4817, 63.2, 1.71.
pub fn rounded(v: f64) -> f64 {
    let scale = match v.abs() {
        a if a >= 100.0 => 1.0,
        a if a >= 10.0 => 10.0,
        a if a >= 1.0 => 100.0,
        _ => 1000.0,
    };
    (v * scale).round() / scale
}

fn short<S: Serializer>(v: &f64, s: S) -> Result<S::Ok, S::Error> {
    let v = rounded(*v);
    if v.fract() == 0.0 && v.abs() < 1e15 {
        s.serialize_i64(v as i64)
    } else {
        s.serialize_f64(v)
    }
}

impl Submission {
    pub fn to_toml(&self) -> Result<String, toml::ser::Error> {
        toml::to_string(self)
    }

    /// `benchmarks/<this>`: the machine's folder and the file's name. The hash of `text`, the
    /// file's content, keeps two people's files apart; it says nothing about who made them.
    pub fn path(&self, text: &str) -> String {
        let model = if self.model_file.is_empty() {
            self.model.rsplit('/').next().unwrap_or_default()
        } else {
            self.model_file.trim_end_matches(".gguf")
        };
        format!(
            "{}/{}-{}-{:08x}.toml",
            slug(&self.machine.name),
            self.date,
            slug(model),
            hash(text)
        )
    }
}

/// FNV-1a.
fn hash(text: &str) -> u32 {
    text.bytes().fold(0x811c_9dc5, |h, b| {
        (h ^ u32::from(b)).wrapping_mul(0x0100_0193)
    })
}

/// Lower case letters, digits and single dashes.
pub fn slug(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
        } else if !out.ends_with('-') && !out.is_empty() {
            out.push('-');
        }
    }
    out.trim_end_matches('-').to_string()
}

/// Whether `s` is a Hugging Face name, `org/name`.
pub fn is_hf_name(s: &str) -> bool {
    let part = |p: &str| {
        !p.is_empty()
            && p.len() <= 96
            && p.starts_with(|c: char| c.is_ascii_alphanumeric())
            && (p.chars()).all(|c| c.is_ascii_alphanumeric() || "._-".contains(c))
    };
    s.split_once('/').is_some_and(|(o, n)| part(o) && part(n))
}

/// Whether `s` may stand in `weights_link` or `drafter_link`: empty, or an https link to one of
/// [`LINK_HOSTS`] with at least `org/repo` in its path, only letters, digits and `-._` in each part
/// (so no login, port or query), and no part that is empty, `.` or `..`.
pub fn is_weights_link(s: &str) -> bool {
    s.is_empty()
        || (s.len() <= MAX_LINK
            && LINK_HOSTS.iter().any(|h| {
                s.strip_prefix("https://")
                    .and_then(|s| s.strip_prefix(h))
                    .and_then(|s| s.strip_prefix('/'))
                    .is_some_and(|path| {
                        let part = |p: &str| {
                            !["", ".", ".."].contains(&p)
                                && (p.chars())
                                    .all(|c| c.is_ascii_alphanumeric() || "-._".contains(c))
                        };
                        path.contains('/') && path.split('/').all(part)
                    })
            }))
}

/// Whether `s` is a link to a Markdown file of Legion's repo on GitHub.
pub fn is_comparison(s: &str) -> bool {
    let part = |p: &str| {
        !["", ".", ".."].contains(&p)
            && (p.chars()).all(|c| c.is_ascii_alphanumeric() || "-._".contains(c))
    };
    s.len() <= MAX_LINK
        && s.strip_prefix("https://github.com/eelgaev/Legion/blob/")
            .and_then(|s| s.strip_suffix(".md"))
            .is_some_and(|s| s.contains('/') && s.split('/').all(part))
}

/// Whether `s` is a commit of Legion, as its build names it.
fn is_commit(s: &str) -> bool {
    (7..=40).contains(&s.len()) && s.chars().all(|c| matches!(c, '0'..='9' | 'a'..='f'))
}

/// Weights as a path in the Hugging Face cache names them:
/// `.../models--<org>--<name>/snapshots/<commit>/<file>`. Nothing of the path outside this is kept.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HfSource {
    /// `org/name`
    pub repo: String,
    pub commit: String,
    /// The file inside the repo; `None` for a folder of safetensors.
    pub file: Option<String>,
}

impl HfSource {
    /// `path` is the model's file, or its folder (`is_dir`).
    pub fn of(path: &std::path::Path, is_dir: bool) -> Option<Self> {
        let parts: Vec<&str> = path.iter().map(|p| p.to_str().unwrap_or("")).collect();
        let at = parts
            .windows(2)
            .position(|w| w[0].starts_with("models--") && w[1] == "snapshots")?;
        let (org, name) = parts[at].strip_prefix("models--")?.split_once("--")?;
        let commit = *parts.get(at + 2)?;
        let repo = format!("{org}/{name}");
        let is_commit = commit.len() == 40 && commit.chars().all(|c| c.is_ascii_hexdigit());
        let source = Self {
            repo,
            commit: commit.into(),
            file: (!is_dir).then(|| parts[at + 3..].join("/")),
        };
        (is_hf_name(&source.repo) && is_commit && is_weights_link(&source.link())).then_some(source)
    }

    pub fn link(&self) -> String {
        let (repo, commit) = (&self.repo, &self.commit);
        match &self.file {
            Some(f) => format!("https://huggingface.co/{repo}/blob/{commit}/{f}"),
            None => format!("https://huggingface.co/{repo}/tree/{commit}"),
        }
    }
}

/// A text the machine reports about itself, fit for the file: plain characters, single spaces,
/// not a placeholder a vendor left in, and nothing [`private`]. `None` otherwise.
pub fn clean(s: &str) -> Option<String> {
    let s = s.replace("(R)", "").replace("(TM)", "").replace("(tm)", "");
    let s = s.trim_matches(|c: char| c == '\0' || c.is_whitespace());
    let s = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let lower = s.to_ascii_lowercase();
    let placeholder = [
        "to be filled",
        "o.e.m.",
        "default string",
        "system product name",
        "system manufacturer",
        "not specified",
        "not applicable",
    ]
    .iter()
    .any(|p| lower.contains(p))
        || ["none", "unknown", "n/a", "invalid", "0"].contains(&lower.as_str());
    let plain = s
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || " ._+-/(),@&".contains(c));
    (!s.is_empty() && s.len() <= MAX_TEXT && plain && !placeholder && private(&s).is_none())
        .then_some(s)
}

/// Characters nobody sees: controls, formatting (zero width, right to left), private use, line and
/// paragraph separators.
static INVISIBLE: LazyLock<fancy_regex::Regex> = LazyLock::new(|| {
    fancy_regex::Regex::new(r"[\p{Cc}\p{Cf}\p{Co}\p{Zl}\p{Zp}]").expect("a valid pattern")
});

/// What is private about `text`, if anything: a path, an address or a key. Meant to stop too much
/// rather than too little; `scripts/check_benchmarks.py` has the same rules.
pub fn private(text: &str) -> Option<&'static str> {
    if text.chars().any(|c| c.is_control()) {
        return Some("a line break or control character");
    }
    if INVISIBLE.is_match(text).unwrap_or(true) {
        return Some("an invisible character");
    }
    text.split(|c: char| c.is_whitespace() || "\"'`=,;()[]{}<>|".contains(c))
        .find_map(private_word)
}

fn is_number(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_digit() || c == '.')
}

fn private_word(word: &str) -> Option<&'static str> {
    let word = word.trim_end_matches(['.', ':', '!', '?']);
    if word.contains("://") || word.contains('\\') {
        return Some("a link or path");
    }
    let path = (word.starts_with('/') && word.len() > 1)
        || word.starts_with("~/")
        || word.starts_with("./")
        || word.starts_with("../")
        || (word.matches('/').count() > 1 && !word.split('/').all(is_number));
    if path {
        return Some("a path");
    }
    if word.contains('@') && word.rsplit('@').next().is_some_and(|d| d.contains('.')) {
        return Some("a mail address or login");
    }
    // IPv4, with or without a port; IPv6 and MAC addresses.
    let host = word.split(':').next().unwrap_or_default();
    let v4: Vec<&str> = host.split('.').collect();
    if v4.len() == 4 && v4.iter().all(|p| p.parse::<u8>().is_ok()) {
        return Some("an address");
    }
    let hex = |s: &str| s.chars().all(|c| c.is_ascii_hexdigit());
    if word.contains("::") || (word.matches(':').count() >= 4 && word.split(':').all(hex)) {
        return Some("an address");
    }
    let groups: Vec<usize> = word
        .trim_start_matches("GPU-")
        .split('-')
        .map(|p| if hex(p) { p.len() } else { 0 })
        .collect();
    if groups == [8, 4, 4, 4, 12] {
        return Some("a UUID");
    }
    let lower = word.to_ascii_lowercase();
    let known_key = [
        "hf_",
        "sk-",
        "ghp_",
        "gho_",
        "ghs_",
        "github_pat_",
        "glpat-",
        "xoxb-",
        "akia",
    ]
    .iter()
    .any(|p| lower.starts_with(p) && word.len() > p.len() + 8);
    let random = word.len() >= 32
        && word.chars().all(|c| c.is_ascii_alphanumeric())
        && word.chars().any(|c| c.is_ascii_digit())
        && word.chars().any(|c| c.is_ascii_alphabetic());
    (known_key || random).then_some("a key")
}

/// The last look at a file before it is written: every text in it, whatever field it is in.
/// Returns the field and what is wrong with it.
pub fn check(file: &Submission) -> Result<(), String> {
    let names = [
        ("model", Some(&file.model)),
        ("drafter", file.drafter.as_ref()),
    ];
    for (field, name) in names {
        // Nobody may know where a drafter is from; the model has to have a name.
        let Some(name) = name.filter(|n| field == "model" || !n.is_empty()) else {
            continue;
        };
        if !is_hf_name(name) {
            return Err(format!(
                "{field}: {name:?} is no Hugging Face name (org/name)"
            ));
        }
    }
    check_title(&file.title)?;
    check_description(&file.description)?;
    check_command(&file.command).map_err(|e| format!("command: {e}"))?;
    let m = &file.machine;
    let others = m.other.iter().filter_map(|o| o.legion.as_ref());
    if let Some(l) = std::iter::once(&file.software.legion)
        .chain(others)
        .find(|l| !is_commit(l))
    {
        return Err(format!(
            "software.legion: {l:?} is no commit; build Legion from a git checkout"
        ));
    }
    if m.gpu.is_none() || m.gpus == 0 || m.gpus_used == 0 {
        return Err("machine: no GPU in use".into());
    }
    for (i, o) in m.other.iter().enumerate() {
        let twice = m.other[..i].iter().any(|p| p.machine == o.machine);
        if twice || !(2..=m.machines).contains(&o.machine) {
            return Err(format!(
                "machine.other: machine {} is there twice or not one of 2 to {}",
                o.machine, m.machines
            ));
        }
    }
    let value = toml::Value::try_from(file).map_err(|e| e.to_string())?;
    check_value("", &value)
}

/// Whether `s` is one plain `legion serve` that can be copied into a shell: closed quotes, and
/// nothing a shell acts on but placeholders like `"<file>"`, which have to be in quotes.
fn check_command(s: &str) -> Result<(), String> {
    if s != "legion serve" && !s.starts_with("legion serve ") {
        return Err("must start with legion serve".into());
    }
    if !s.chars().all(|c| c == ' ' || c.is_ascii_graphic()) {
        return Err("only plain characters on one line".into());
    }
    let mut quote = None;
    let mut rest = s;
    while let Some(c) = rest.chars().next() {
        if quote == Some('"') && c == '<' {
            let name = rest[1..].split('>').next().unwrap_or_default();
            let rank = name
                .strip_prefix("rank")
                .is_some_and(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()));
            let known = ["file", "folder", "address", "model"].contains(&name) || rank;
            if known && rest[1 + name.len()..].starts_with('>') {
                rest = &rest[name.len() + 2..];
                continue;
            }
        }
        if ";|&$`<>()\\!{}#".contains(c) {
            return Err(format!("must not have {c}"));
        }
        match quote {
            Some(q) if q == c => quote = None,
            None if c == '"' || c == '\'' => quote = Some(c),
            _ => {}
        }
        rest = &rest[1..];
    }
    match quote {
        Some(_) => Err("a quote is not closed".into()),
        None => Ok(()),
    }
}

/// Whether `s` can be the title: one line of at most [`MAX_TITLE`] characters.
pub fn check_title(s: &str) -> Result<(), String> {
    if s.trim().is_empty() || s.chars().count() > MAX_TITLE {
        return Err(format!("title: 1 to {MAX_TITLE} characters"));
    }
    check_text("title", s)
}

/// Whether `s` can be the description: at most [`MAX_DESCRIPTION`] characters, on several lines if
/// need be.
pub fn check_description(s: &str) -> Result<(), String> {
    if s.chars().count() > MAX_DESCRIPTION {
        return Err(format!("description: at most {MAX_DESCRIPTION} characters"));
    }
    s.split('\n').try_for_each(|l| check_text("description", l))
}

fn check_text(at: &str, s: &str) -> Result<(), String> {
    match private(s) {
        Some(what) => Err(format!("{at}: looks like it holds {what}")),
        None => Ok(()),
    }
}

fn check_value(at: &str, v: &toml::Value) -> Result<(), String> {
    match v {
        toml::Value::String(s) => match at {
            "title" => check_title(s),
            "description" => check_description(s),
            "comparison" => is_comparison(s).then_some(()).ok_or_else(|| {
                "comparison: must be a link to a .md file in github.com/eelgaev/Legion".into()
            }),
            "weights_link" | "drafter_link" => is_weights_link(s).then_some(()).ok_or_else(|| {
                format!(
                    "{at}: leave it empty or give an https://{}/ link",
                    LINK_HOSTS[0]
                )
            }),
            _ => {
                let max = if at == "command" {
                    MAX_COMMAND
                } else {
                    2 * MAX_TEXT
                };
                if s.chars().count() > max {
                    return Err(format!("{at}: more than {max} characters"));
                }
                check_text(at, s)
            }
        },
        toml::Value::Array(a) => a.iter().try_for_each(|v| check_value(at, v)),
        toml::Value::Table(t) => t.iter().try_for_each(|(k, v)| {
            let at = if at.is_empty() {
                k.clone()
            } else {
                format!("{at}.{k}")
            };
            check_value(&at, v)
        }),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests;
