//! The command in a benchmark file (#1470): built again from the options that may be shown
//! ([`options`]), so anything else a command line can hold (keys, addresses, folders, names) has no
//! way in. Values from environment variables count as given; defaults are not written out.

use std::path::Path;

use clap::parser::ValueSource;
use clap::{ArgAction, CommandFactory};
use legion::submission::{HfSource, is_hf_name};

pub mod options;

use options::Show;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PublicCommand {
    pub line: String,
    /// Options that were given and cannot be shown: their names, never a value.
    pub left_out: Vec<String>,
    /// Of the shown ones, those that may change replies slightly.
    pub changes_output: Vec<String>,
}

/// The options (`--name`) of command `name` that `argv` or the environment gives and that are not
/// switches left off.
pub fn given(argv: Vec<std::ffi::OsString>, name: &'static str) -> Vec<String> {
    let of = move || {
        let mut cli = super::super::Cli::command();
        let matches = cli.try_get_matches_from_mut(argv).ok()?;
        let given = matches.subcommand_matches(name)?;
        let on = |arg: &&clap::Arg| {
            let id = arg.get_id().as_str();
            let said = matches!(
                given.try_contains_id(id).map(|_| given.value_source(id)),
                Ok(Some(ValueSource::CommandLine | ValueSource::EnvVariable))
            );
            said && (!matches!(arg.get_action(), ArgAction::SetTrue) || given.get_flag(id))
        };
        let all = cli.find_subcommand(name)?.get_arguments().filter(on);
        Some(
            all.filter_map(|a| Some(format!("--{}", a.get_long()?)))
                .collect(),
        )
    };
    let made = std::thread::Builder::new().stack_size(64 << 20).spawn(of);
    let all = made.ok().and_then(|t| t.join().ok()).flatten();
    all.unwrap_or_default()
}

/// The public form of a `legion serve` command line that parsed (`argv` with the program's name).
/// On a thread of its own: the parser of all options needs a big stack in a debug build.
pub fn of(argv: Vec<std::ffi::OsString>) -> PublicCommand {
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(|| rebuild(argv))
        .ok()
        .and_then(|t| t.join().ok())
        .unwrap_or_default()
}

fn rebuild(argv: Vec<std::ffi::OsString>) -> PublicCommand {
    let mut cli = super::super::Cli::command();
    let Ok(matches) = cli.try_get_matches_from_mut(argv) else {
        return PublicCommand::default();
    };
    let (Some(given), Some(serve)) = (
        matches.subcommand_matches("serve"),
        cli.find_subcommand("serve"),
    ) else {
        return PublicCommand::default();
    };
    // In the order they were typed; what came from the environment last.
    let mut parts: Vec<(usize, String)> = Vec::new();
    let mut left_out = Vec::new();
    let mut changes_output: Vec<(usize, String)> = Vec::new();
    for arg in serve.get_arguments() {
        let (id, Some(name)) = (arg.get_id().as_str(), arg.get_long()) else {
            continue;
        };
        // Clap's own --help and --version, and flattened groups, hold no value.
        let Ok(Some(_)) = given.try_contains_id(id).map(|c| c.then_some(())) else {
            continue;
        };
        let at = match given.value_source(id) {
            Some(ValueSource::CommandLine) => given.index_of(id).unwrap_or(usize::MAX),
            Some(ValueSource::EnvVariable) => usize::MAX,
            _ => continue,
        };
        if options::SILENT.contains(&name) {
            continue;
        }
        if matches!(arg.get_action(), ArgAction::SetTrue) {
            // `LEGION_X=false` gives the switch and leaves it off.
            if !given.get_flag(id) {
                continue;
            }
            if !options::PLAIN.contains(&name) {
                left_out.push(format!("--{name}"));
                continue;
            }
            parts.push((at, format!("--{name}")));
            if changes(name, None) {
                changes_output.push((at, format!("--{name}")));
            }
            continue;
        }
        let values: Vec<String> = (given.get_raw(id).into_iter().flatten())
            .map(|v| v.to_string_lossy().into_owned())
            .collect();
        let special = options::SPECIAL.iter().find(|(n, _)| *n == name);
        let shown = if let Some((_, how)) = special {
            Some(show(*how, &values))
        } else if options::PLAIN.contains(&name) {
            let choices = arg.get_possible_values();
            let ok = |v: &String| choices.iter().any(|c| c.matches(v, true)) || is_plain(v);
            (values.iter().all(ok)).then(|| values.join(","))
        } else {
            None
        };
        let Some(value) = shown else {
            left_out.push(format!("--{name}"));
            continue;
        };
        // `--x 5` is not `--x=5` for an option whose value may be left out.
        let joint = if arg.is_require_equals_set() {
            "="
        } else {
            " "
        };
        if changes(name, Some(&value)) {
            let shown = match special {
                Some(_) => format!("--{name}"),
                None => format!("--{name}{joint}{value}"),
            };
            changes_output.push((at, shown));
        }
        parts.push((at, format!("--{name}{joint}{value}")));
    }
    parts.sort_by_key(|p| p.0);
    changes_output.sort_by_key(|c| c.0);
    let mut line = "legion serve".to_string();
    for (_, p) in parts {
        line.push(' ');
        line.push_str(&p);
    }
    PublicCommand {
        line,
        left_out,
        changes_output: changes_output.into_iter().map(|c| c.1).collect(),
    }
}

fn changes(name: &str, value: Option<&str>) -> bool {
    options::CHANGES_OUTPUT
        .iter()
        .any(|(n, same)| *n == name && value.is_none_or(|v| !same.contains(&v)))
}

/// Whether `v` is only numbers and a few fixed words: `8`, `1.5GiB`, `12,24,36`, `30s`, `1:4:2`,
/// `30%`. An address does not pass (`10.0.0.1` is no number).
fn is_plain(v: &str) -> bool {
    let one = |p: &str| {
        if [
            "auto", "all", "on", "off", "yes", "no", "true", "false", "none",
        ]
        .contains(&p)
        {
            return true;
        }
        let digits = p.trim_start_matches('-');
        let end = digits
            .find(|c: char| !c.is_ascii_digit() && c != '.')
            .unwrap_or(digits.len());
        let (number, unit) = digits.split_at(end);
        let units = [
            "", "%", "b", "k", "m", "g", "t", "kb", "mb", "gb", "tb", "kib", "mib", "gib", "tib",
            "ms", "s", "min", "h",
        ];
        number.parse::<f64>().is_ok() && units.contains(&unit.to_ascii_lowercase().as_str())
    };
    // `a:b` with more than three parts could be an IPv6 address.
    v.len() <= 120 && v.matches(':').count() <= 2 && v.split([',', ':', '/']).all(one)
}

fn show(how: Show, values: &[String]) -> String {
    let first = values.first().map_or("", String::as_str);
    match how {
        Show::Weights => {
            let path = Path::new(first);
            weights_name(path, path.is_dir()).unwrap_or_else(|| "\"<model>\"".into())
        }
        Show::HfName => {
            let repo = first.split('@').next().unwrap_or_default();
            if is_hf_name(repo) {
                repo.into()
            } else {
                "\"<model>\"".into()
            }
        }
        Show::File if first == "builtin" => first.into(),
        Show::File => "\"<file>\"".into(),
        Show::FileAndScale => match first.rsplit_once(':') {
            Some((_, scale)) if scale.parse::<f64>().is_ok() => format!("\"<file>:{scale}\""),
            _ => "\"<file>\"".into(),
        },
        Show::Folder => "\"<folder>\"".into(),
        Show::Address => "\"<address>\"".into(),
        Show::Ranks => {
            let ranks: Vec<String> = (0..values.len()).map(|r| format!("<rank{r}>")).collect();
            format!("\"{}\"", ranks.join(","))
        }
    }
}

/// The last part of a path to weights, or the repo's name for a folder in the Hugging Face cache
/// (whose last part is a commit). `None` when it has characters a file on Hugging Face would not.
pub fn weights_name(path: &Path, is_dir: bool) -> Option<String> {
    if is_dir && let Some(s) = HfSource::of(path, true) {
        return s.repo.split_once('/').map(|(_, name)| name.to_string());
    }
    let name = path.file_name()?.to_str()?;
    let plain = |c: char| c.is_ascii_alphanumeric() || "._+-".contains(c);
    (name.len() <= 150 && name.chars().all(plain) && legion::submission::private(name).is_none())
        .then(|| name.to_string())
}

#[cfg(test)]
mod tests;
