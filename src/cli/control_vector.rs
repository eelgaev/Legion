//! The control vector flags ([`legion::model::core::cvec`]), shared by `serve` and
//! `activations`.

use legion::model::core::cvec::{Mode, Options, parse_spec};

#[cfg(test)]
mod tests;

/// On each flag: a `next_help_heading` on the struct would also take in the flags flattened after it.
const HEADING: &str = "Control vector";

#[derive(clap::Args, Debug, Clone, Default)]
pub struct ControlVectorArgs {
    /// Control vector GGUF (llama.cpp's format, rank 1 or more a layer) applied to what each
    /// sub-layer writes, times SCALE (1 if not given). Requests opt in with `"control_vector": true`
    /// or a factor (see --control-vector-default). Every architecture but Gemma 4,
    /// GLM-DSA and Kimi K3.
    #[arg(long, help_heading = HEADING, value_name = "FILE[:SCALE]")]
    pub control_vector: Option<String>,
    /// Only these layers of the vector, first and last (0-based, e.g. 8-31); all it has when not
    /// given.
    #[arg(long, help_heading = HEADING, value_name = "FIRST-LAST", value_parser = parse_range, requires = "control_vector")]
    pub control_vector_layers: Option<(usize, usize)>,
    /// How it is applied, in place of the file's mode_hint: add (h += s v) or project (removes
    /// a (h . v) v). A file without a hint adds.
    #[arg(long, help_heading = HEADING, value_name = "MODE", value_enum, requires = "control_vector")]
    pub control_vector_mode: Option<ModeArg>,
}

/// [`ControlVectorArgs`] of `serve`, with the setting of requests that do not say.
#[derive(clap::Args, Debug, Clone, Default)]
pub struct ControlVectorServe {
    #[command(flatten)]
    vector: ControlVectorArgs,
    /// Whether requests without a `control_vector` field are steered.
    #[arg(
        long,
        help_heading = HEADING,
        value_name = "ON|OFF",
        value_enum,
        default_value_t,
        requires = "control_vector"
    )]
    control_vector_default: Unsaid,
    /// Apply the vector to the weights as they load, in memory only (no file is written): no cost
    /// per step, and always on, so requests cannot turn it off or scale it. Project vectors, on
    /// models that add a sub-layer's output to the residual stream as it is (NemoChonk so far).
    #[arg(
        long,
        help_heading = HEADING,
        requires = "control_vector",
        conflicts_with = "control_vector_default"
    )]
    control_vector_override: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
enum Unsaid {
    #[default]
    Off,
    On,
}

impl ControlVectorServe {
    pub fn options(&self) -> Option<Options> {
        let fixed = self.control_vector_override;
        let on = fixed || self.control_vector_default == Unsaid::On;
        Some(Options {
            override_weights: fixed,
            ..self.vector.options(on)?
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum ModeArg {
    Add,
    Project,
}

impl ControlVectorArgs {
    /// The vector to load; `default_on`: requests that do not say are steered.
    pub fn options(&self, default_on: bool) -> Option<Options> {
        let (path, scale) = parse_spec(self.control_vector.as_deref()?);
        Some(Options {
            path,
            scale,
            layers: self.control_vector_layers,
            mode: self.control_vector_mode.map(|m| match m {
                ModeArg::Add => Mode::Add,
                ModeArg::Project => Mode::Project,
            }),
            default_on,
            override_weights: false,
        })
    }
}

fn parse_range(s: &str) -> Result<(usize, usize), String> {
    let n = |s: &str| {
        s.trim()
            .parse::<usize>()
            .map_err(|_| "FIRST-LAST, two layer numbers".to_string())
    };
    let (a, b) = match s.split_once('-') {
        Some((a, b)) => (n(a)?, n(b)?),
        None => (n(s)?, n(s)?),
    };
    if a > b {
        return Err(format!("layer {a} is past {b}"));
    }
    Ok((a, b))
}
