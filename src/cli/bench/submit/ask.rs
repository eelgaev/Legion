//! The questions of `legion bench --submit`: only on a terminal, only what neither the server nor a
//! flag said. What is asked about the machine is kept in `~/.config/legion/machine.toml` and asked
//! once, an empty answer too.

use std::collections::BTreeMap;
use std::io::{BufRead, IsTerminal, Write};
use std::path::PathBuf;

use anyhow::{Context, bail};
use legion::server::setup::Setup;
use legion::submission::{self, Machine, Submission};
use serde::{Deserialize, Serialize};

/// `machine.toml`: the answers for each server by [`profile`] (one bench can measure several).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct Known {
    #[serde(default)]
    pub(super) machine: BTreeMap<String, Answers>,
}

/// `None`: not asked yet. Empty or 0: the person does not know.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct Answers {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) ram_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) ram_mts: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) cooling: Option<String>,
}

impl Answers {
    /// The answers that say something, for the person to see that they are used again.
    pub(super) fn shown(&self) -> Option<String> {
        let some = |s: &Option<String>| s.clone().filter(|s| !s.is_empty());
        let mts = self.ram_mts.filter(|&v| v > 0);
        let all: Vec<String> = [
            some(&self.ram_type).map(|t| format!("memory {t}")),
            mts.map(|v| format!("{v} MT/s")),
            some(&self.cooling).map(|c| format!("cooling {c}")),
        ]
        .into_iter()
        .flatten()
        .collect();
        (!all.is_empty()).then(|| all.join(", "))
    }
}

fn known_file() -> Option<PathBuf> {
    let dir = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
        .or_else(|| Some(PathBuf::from(std::env::var_os("HOME")?).join(".config")))?;
    Some(dir.join("legion/machine.toml"))
}

/// What tells the servers this bench measures apart: where it reaches them and what they are, since
/// two of them can have the same GPU. Only for the file in the person's own folder.
pub(super) fn profile(url: &str, m: &Machine) -> String {
    let at = (reqwest::Url::parse(url).ok())
        .and_then(|u| {
            let host = u.host_str()?.to_string();
            Some(u.port().map_or(host.clone(), |p| format!("{host}:{p}")))
        })
        .unwrap_or_default();
    let parts = [
        Some(m.name.clone()),
        m.product.clone(),
        m.cpu.clone(),
        m.ram_gb.map(|gb| format!("{gb} GB")),
        Some(format!("at {at}")),
    ];
    parts.into_iter().flatten().collect::<Vec<_>>().join(", ")
}

/// Fills in `file` what is still missing. `url`: the server's.
pub fn missing(file: &mut Submission, setup: &Setup, url: &str) -> anyhow::Result<()> {
    let path = known_file();
    let mut known: Known = match path.as_ref().map(std::fs::read_to_string) {
        Some(Ok(text)) => toml::from_str(&text).context("reading ~/.config/legion/machine.toml")?,
        _ => Known::default(),
    };
    let before = known.clone();
    let terminal = std::io::stdin().is_terminal() && std::io::stderr().is_terminal();
    let (stdin, stderr) = (std::io::stdin(), std::io::stderr());
    let mut asker = terminal.then(|| Asker {
        input: stdin.lock(),
        output: stderr.lock(),
    });
    let answers = known
        .machine
        .entry(profile(url, &file.machine))
        .or_default();
    if let Some(kept) = answers.shown() {
        eprintln!("from your earlier answers (~/.config/legion/machine.toml): {kept}");
    }
    fill(file, setup, answers, asker.as_mut())?;
    if known != before && terminal {
        let path = path.context("no home folder for machine.toml")?;
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(&path, toml::to_string(&known)?)
            .context("writing ~/.config/legion/machine.toml")?;
    }
    Ok(())
}

pub(super) struct Asker<R, W> {
    pub(super) input: R,
    pub(super) output: W,
}

impl<R: BufRead, W: Write> Asker<R, W> {
    /// Asks until `check` takes the answer; Enter gives an empty one.
    fn ask<T>(
        &mut self,
        question: &str,
        check: impl Fn(&str) -> Result<T, String>,
    ) -> anyhow::Result<T> {
        loop {
            write!(self.output, "{question}: ")?;
            self.output.flush()?;
            let mut line = String::new();
            if self.input.read_line(&mut line)? == 0 {
                bail!("no answer");
            }
            match check(line.trim()) {
                Ok(v) => return Ok(v),
                Err(why) => writeln!(self.output, "  {why}")?,
            }
        }
    }
}

/// `asker`: `None` without a terminal; then a missing model name is an error and the rest stays
/// empty.
pub(super) fn fill<R: BufRead, W: Write>(
    file: &mut Submission,
    setup: &Setup,
    known: &mut Answers,
    asker: Option<&mut Asker<R, W>>,
) -> anyhow::Result<()> {
    let Some(a) = asker else {
        if file.model.is_empty() {
            bail!("the server can't tell where the model is from: add --hf-name ORG/NAME");
        }
        if file.title.is_empty() {
            file.title = super::default_title(file);
        }
        apply(file, known);
        return Ok(());
    };
    let hf_name = |s: &str| {
        if submission::is_hf_name(s) {
            Ok(s.to_string())
        } else {
            Err("two parts with a slash, like unsloth/Qwen3.8-27B-GGUF".into())
        }
    };
    if file.model.is_empty() {
        let what = [&setup.model.file, "the model"]
            .into_iter()
            .find(|s| !s.is_empty())
            .unwrap_or("the model");
        file.model = a.ask(&format!("Hugging Face name of {what} (org/name)"), hf_name)?;
    }
    if file.drafter.as_ref().is_some_and(String::is_empty) {
        let or_empty = |s: &str| {
            if s.is_empty() {
                Ok(String::new())
            } else {
                hf_name(s)
            }
        };
        file.drafter = Some(a.ask(
            "Hugging Face name of the drafter (Enter: don't know)",
            or_empty,
        )?);
    }
    let text = |s: &str| {
        if s.is_empty() {
            return Ok(String::new());
        }
        submission::clean(s).ok_or_else(|| "a few plain words, please".to_string())
    };
    if file.machine.ram_type.is_none() && known.ram_type.is_none() {
        let q = "Type of the server's memory, like DDR4 (Enter: don't know)";
        known.ram_type = Some(a.ask(q, text)?);
    }
    if file.machine.ram_mts.is_none() && known.ram_mts.is_none() {
        let q = "Its speed in MT/s, like 3200 (Enter: don't know)";
        known.ram_mts = Some(a.ask(q, |s| {
            match s {
                "" => Ok(0),
                s => (s.parse().ok())
                    .filter(|v| (100..=100_000).contains(v))
                    .ok_or_else(|| "a number like 3200".into()),
            }
        })?);
    }
    if known.cooling.is_none() {
        let q = "Cooling, like \"air, open case\" (Enter: skip)";
        known.cooling = Some(a.ask(q, text)?);
    }
    apply(file, known);
    if file.title.is_empty() {
        let proposed = super::default_title(file);
        file.title = a.ask(&format!("Title (Enter: {proposed})"), |s| {
            let s = if s.is_empty() { &proposed } else { s };
            submission::check_title(s).map(|()| s.to_string())
        })?;
    }
    if file.description.is_empty() {
        file.description = a.ask("Anything worth knowing about it (Enter: nothing)", |s| {
            submission::check_description(s).map(|()| s.to_string())
        })?;
    }
    Ok(())
}

/// Puts the kept answers where the server had none.
fn apply(file: &mut Submission, known: &Answers) {
    let m = &mut file.machine;
    let some = |s: &Option<String>| s.clone().filter(|s| !s.is_empty());
    m.ram_type = m.ram_type.take().or_else(|| some(&known.ram_type));
    m.ram_mts = m.ram_mts.or(known.ram_mts.filter(|&v| v > 0));
    m.cooling = m.cooling.take().or_else(|| some(&known.cooling));
}

#[cfg(test)]
mod tests;
