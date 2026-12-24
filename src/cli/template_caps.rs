//! `legion template-caps`: what a model's chat template can do, as `legion serve` publishes it
//! (#1421): `/props`' `chat_template_caps` and `/v1/models`' `capabilities`. Opens the
//! checkpoint the way `serve` does but reads only its headers: a GGUF's metadata, or a
//! safetensors checkpoint's config, tokenizer files and shard headers (the shards must be
//! there, their tensor data is never read). No GPU.

use std::path::PathBuf;

use clap::Args;
use legion::api::openai::capabilities;
use serde_json::json;

#[derive(Args)]
pub struct TemplateCapsArgs {
    /// GGUF file (a split model's first shard) or safetensors checkpoint directory.
    #[arg(long)]
    model: PathBuf,
    /// A template to probe instead of the model's own, as `serve --chat-template-file`.
    #[arg(long)]
    chat_template_file: Option<PathBuf>,
    /// One line of JSON instead of an indented one.
    #[arg(long)]
    compact: bool,
    /// Also write the template it probed to this file (to compare with other engines).
    #[arg(long)]
    template_out: Option<PathBuf>,
}

pub fn run(args: TemplateCapsArgs) -> anyhow::Result<()> {
    let report =
        legion::engine::lm::template_report(&args.model, args.chat_template_file.as_deref())?;
    if let (Some(path), Some(src)) = (&args.template_out, &report.source) {
        std::fs::write(path, src)?;
    }
    let (caps, reasoning) = (report.caps, report.reasoning);
    let out = json!({
        "model": legion::engine::model_meta::file_name(&args.model),
        "template": report.source.is_some(),
        "props": {
            "chat_template_caps": caps.as_ref().map_or(json!({}), |c| json!(c)),
        },
        // Images need an --mmproj (or the checkpoint's vision tower) at serve time.
        "v1_models": { "capabilities": capabilities(false, &reasoning, None) },
    });
    if args.compact {
        println!("{}", serde_json::to_string(&out)?);
    } else {
        println!("{}", serde_json::to_string_pretty(&out)?);
    }
    Ok(())
}
