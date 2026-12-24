use std::path::PathBuf;
use std::time::SystemTime;

use anyhow::bail;
use clap::ValueEnum;
use legion::bench::{self, Api, BenchConfig};

mod bandwidth;
pub mod help;
mod mixed;
mod save;
mod submit;
mod workload;

pub use workload::Workload;

#[derive(Clone, Copy, ValueEnum)]
enum ApiKind {
    Openai,
    Anthropic,
}

impl ApiKind {
    fn name(self) -> String {
        self.to_possible_value().unwrap().get_name().to_string()
    }
}

const SEND: &str = "What to send";
const SERVER: &str = "Server";
const OUTPUT: &str = "Output";

#[derive(clap::Args)]
pub struct BenchArgs {
    /// What to measure.
    #[arg(long, value_enum, default_value_t = Workload::Bench, help_heading = SEND)]
    workload: Workload,
    /// Users at once, one row each [default: 1,4,16].
    ///
    /// Workload `bandwidth` takes one value (default 1). `chats` and `prefill` send one request
    /// at a time.
    #[arg(long, value_delimiter = ',', value_name = "N,N,...", help_heading = SEND)]
    concurrency: Option<Vec<usize>>,
    /// Prompt length in tokens, approximately [default: 512; with --submit 512,8192].
    ///
    /// Workload `prefill` and --submit take a list, e.g. 8000,32000. `bench` and `bandwidth` take
    /// one value.
    #[arg(
        long,
        value_delimiter = ',',
        value_name = "N,N,...",
        help_heading = SEND
    )]
    prompt_tokens: Option<Vec<usize>>,
    /// Reply length in tokens, for `bench`, `bandwidth` and --submit [default: 256].
    #[arg(long, value_name = "N", help_heading = SEND)]
    gen_tokens: Option<usize>,
    /// Requests per row, for `bench` [default: 4 per user].
    #[arg(long, value_name = "N", help_heading = SEND)]
    requests: Option<usize>,
    /// Tokens at the start that all prompts share, to test prefix caching, for `bench`
    /// [default: 0].
    #[arg(long, value_name = "N", help_heading = SEND)]
    shared_prefix_tokens: Option<usize>,
    /// Other prompts with another number, for `bench` and `mixed` [default: 0].
    ///
    /// The same seed sends the same prompts again. In `mixed` it also sets when the long
    /// prompts of --long-rate arrive.
    #[arg(long, value_name = "N", help_heading = SEND)]
    seed: Option<u64>,
    /// Also send `min_tokens`, for servers that ignore `ignore_eos`.
    ///
    /// Rarely needed: `ignore_eos` already fixes the reply length. `min_tokens` makes the server
    /// mask stop tokens per request, which costs speed that normal chats don't pay (on Legion
    /// about 1 ms per user and token on a V100). Workload `bench` with the OpenAI API only.
    #[arg(long, help_heading = SEND)]
    min_tokens: bool,

    /// Address of the server.
    #[arg(long, default_value = "http://127.0.0.1:8090", help_heading = SERVER)]
    url: String,
    /// Model name to send, as the server lists it under /v1/models.
    #[arg(long, value_name = "NAME", default_value = "mock", help_heading = SERVER)]
    model: String,
    /// API to use: /v1/chat/completions (openai) or /v1/messages (anthropic).
    #[arg(long, value_enum, default_value_t = ApiKind::Openai, help_heading = SERVER)]
    api: ApiKind,
    /// API key, if the server wants one.
    #[arg(
        long,
        value_name = "KEY",
        env = "LEGION_BENCH_API_KEY",
        hide_env_values = true,
        help_heading = SERVER
    )]
    api_key: Option<String>,

    /// Print JSON instead of a table.
    #[arg(long, help_heading = OUTPUT)]
    json: bool,
    /// Save the results, the command line and a table in this folder.
    ///
    /// Writes the JSON, meta.json (command line without the key, date, versions) and README.md.
    /// The folder is created if missing.
    #[arg(long, value_name = "DIR", help_heading = OUTPUT)]
    save: Option<PathBuf>,
    /// With --save: overwrite a folder that already holds a run.
    #[arg(long, requires = "save", help_heading = OUTPUT)]
    force: bool,

    #[command(flatten)]
    submit: submit::SubmitArgs,
    #[command(flatten)]
    mixed: mixed::MixedArgs,
}

/// Prompt length without --prompt-tokens.
const PROMPT_TOKENS: usize = 512;

pub async fn run(args: BenchArgs) -> anyhow::Result<()> {
    if args.submit.submit {
        let run = submit::Run {
            url: args.url,
            model: args.model,
            api_key: args.api_key,
            users: args.concurrency,
            prompt_tokens: args.prompt_tokens,
            gen_tokens: args.gen_tokens.unwrap_or(256),
            seed: args.seed,
        };
        return submit::run(run, args.submit).await;
    }
    let api = match args.api {
        ApiKind::Openai => Api::OpenAi,
        ApiKind::Anthropic => Api::Anthropic,
    };
    if !matches!(args.workload, Workload::Bench | Workload::Bandwidth) {
        let mut ignored = bench_only_flags(&args);
        if args.workload == Workload::Mixed {
            ignored.retain(|f| *f != "--seed");
        }
        if !ignored.is_empty() {
            eprintln!(
                "warning: --workload {} ignores the bench-only flags {}",
                args.workload.to_possible_value().unwrap().get_name(),
                ignored.join(", ")
            );
        }
    }
    match args.workload {
        Workload::Bench => run_bench(args, api).await,
        Workload::Chats => {
            workload::run_chats(workload::WorkloadArgs {
                url: args.url,
                model: args.model,
                api,
                api_key: args.api_key,
                json: args.json,
                save: args.save,
                force: args.force,
            })
            .await
        }
        Workload::Bandwidth => run_bandwidth(args, api).await,
        Workload::Mixed => {
            let plan = args.mixed.plan(args.seed.unwrap_or(0))?;
            mixed::run(
                workload::WorkloadArgs {
                    url: args.url,
                    model: args.model,
                    api,
                    api_key: args.api_key,
                    json: args.json,
                    save: args.save,
                    force: args.force,
                },
                plan,
            )
            .await
        }
        Workload::Prefill => {
            workload::run_prefill(
                workload::WorkloadArgs {
                    url: args.url,
                    model: args.model,
                    api,
                    api_key: args.api_key,
                    json: args.json,
                    save: args.save,
                    force: args.force,
                },
                &args.prompt_tokens.unwrap_or_else(|| vec![PROMPT_TOKENS]),
            )
            .await
        }
    }
}

async fn run_bandwidth(args: BenchArgs, api: Api) -> anyhow::Result<()> {
    let ignored: Vec<&str> = bench_only_flags(&args)
        .into_iter()
        .filter(|f| !["--concurrency", "--gen-tokens"].contains(f))
        .collect();
    if !ignored.is_empty() {
        eprintln!(
            "warning: --workload bandwidth ignores {}",
            ignored.join(", ")
        );
    }
    let concurrency = match args.concurrency.as_deref() {
        None => 1,
        Some([c]) => *c,
        Some(_) => bail!("--workload bandwidth takes one --concurrency value"),
    };
    let [prompt_tokens] = args.prompt_tokens.as_deref().unwrap_or(&[PROMPT_TOKENS])[..] else {
        bail!("--workload bandwidth takes one --prompt-tokens value");
    };
    bandwidth::run(
        workload::WorkloadArgs {
            url: args.url,
            model: args.model,
            api,
            api_key: args.api_key,
            json: args.json,
            save: args.save,
            force: args.force,
        },
        prompt_tokens,
        args.gen_tokens.unwrap_or(256),
        concurrency,
    )
    .await
}

/// The bench-only flags given on the command line (the others have no effect on chats/prefill).
fn bench_only_flags(args: &BenchArgs) -> Vec<&'static str> {
    [
        ("--concurrency", args.concurrency.is_some()),
        ("--requests", args.requests.is_some()),
        ("--gen-tokens", args.gen_tokens.is_some()),
        ("--seed", args.seed.is_some()),
        (
            "--shared-prefix-tokens",
            args.shared_prefix_tokens.is_some(),
        ),
    ]
    .into_iter()
    .filter_map(|(name, given)| given.then_some(name))
    .collect()
}

async fn run_bench(args: BenchArgs, api: Api) -> anyhow::Result<()> {
    let concurrency = args.concurrency.unwrap_or_else(|| vec![1, 4, 16]);
    let gen_tokens = args.gen_tokens.unwrap_or(256);
    let shared_prefix_tokens = args.shared_prefix_tokens.unwrap_or(0);
    if concurrency.is_empty() || concurrency.contains(&0) {
        bail!("--concurrency needs positive integers");
    }
    let lengths = args.prompt_tokens.unwrap_or_else(|| vec![PROMPT_TOKENS]);
    if lengths.is_empty() || lengths.contains(&0) {
        bail!("--prompt-tokens needs positive integers");
    }
    if lengths.len() > 1 {
        bail!(
            "--prompt-tokens takes one value for --workload bench (got {}); \
             a list N[,N...] is for --workload prefill",
            lengths.len()
        );
    }
    let prompt_tokens = lengths[0];
    if let Some(dir) = &args.save {
        save::check_free(dir, args.force)?;
    }
    let date = save::rfc3339_utc(SystemTime::now());
    let cfg = BenchConfig {
        url: args.url.clone(),
        model: args.model.clone(),
        api,
        prompt_tokens,
        gen_tokens,
        shared_prefix_tokens,
        seed: args.seed.unwrap_or(0),
        api_key: args.api_key,
        min_tokens: args.min_tokens,
        priority: None,
        declared_max_tokens: None,
    };
    let client = bench::client()?;
    let mut reports = Vec::new();
    for &c in &concurrency {
        let n = args.requests.unwrap_or(4 * c);
        eprintln!("concurrency {c}: {n} requests");
        reports.push(bench::run_level(&client, &cfg, c, n).await);
    }
    let json = serde_json::to_string_pretty(&reports)?;
    if args.json {
        println!("{json}");
    } else {
        print!("{}", bench::format_table(&reports));
    }
    if let Some(dir) = &args.save {
        let meta = save::Meta {
            date,
            argv: save::redacted_argv(std::env::args()),
            url: &args.url,
            model: &args.model,
            api: &args.api.name(),
            workload: "bench",
            prompt_tokens: prompt_tokens.into(),
            gen_tokens,
            min_tokens: Some(cfg.min_tokens),
            shared_prefix_tokens: Some(shared_prefix_tokens),
            concurrency: Some(&concurrency),
            server_health: save::server_health(&client, &args.url).await,
            legion_version: super::version::full(),
        };
        save::write(dir, &json, &meta, &reports)?;
        eprintln!("saved to {}", dir.display());
    }
    Ok(())
}
