//! `legion bench --submit` (#1470): measures a running Legion with the built-in prompts and writes
//! one benchmark file ([`legion::submission`]) that people can add with a pull request. It sends
//! nothing anywhere but to the server it measures.
//!
//! What the server is and how it was started comes from the server (`GET /v1/setup`), because
//! this program may run on another machine. What nobody can look up is asked once, on a terminal
//! only ([`ask`]).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use anyhow::{Context, bail};
use clap::ValueEnum;
use futures::future::join_all;
use legion::bench::{self, Api, BenchConfig, RequestOutcome};
use legion::hw::machine::gpus::{Pcie, set_pcie, slowest};
use legion::server::setup::{Setup, Weights};
use legion::submission::{self, Machine, ResultRow, Submission};
use serde_json::{Value, json};
use tokio::sync::oneshot;

use super::save;

mod ask;
mod prompts;

use prompts::Set;

/// Users and prompt lengths without --concurrency and --prompt-tokens.
const USERS: &[usize] = &[1, 4, 16];
const PROMPTS: &[usize] = &[512, 8192];
/// Each row is measured this often; the file has the middle values.
const RUNS: usize = 3;
/// Tokens each user has to write, on average, while all of them write.
const ALL_WRITE: f64 = 64.0;
/// The longest replies a row gets for that, and the longest run that is tried again.
const MOST_REPLY: usize = 4096;
const PATIENCE: Duration = Duration::from_secs(240);
/// How often the cards' PCIe links are read while a run goes on.
const LOOK_EVERY: Duration = Duration::from_secs(2);

const NEW_FILE: &str = "https://github.com/eelgaev/Legion/new/main?filename=benchmarks/";

#[derive(clap::Args, Debug, Clone)]
#[command(next_help_heading = "Only with --submit")]
pub struct SubmitArgs {
    /// Measure with built-in prompts and write a result file you can send in. Sends nothing.
    ///
    /// Without other flags: 1, 4 and 16 users with prompts of 512 and 8192 tokens, three runs
    /// each. The file describes the server's machine, versions and command, without paths,
    /// addresses, names or keys. Read it, then open a pull request with it: benchmarks/README.md
    /// says how. Needs a Legion server that runs on a GPU, on this machine or with its admin key as
    /// --api-key.
    #[arg(
        long,
        conflicts_with_all = [
            "workload", "requests", "shared_prefix_tokens", "min_tokens", "api", "json", "save"
        ]
    )]
    pub submit: bool,
    /// Built-in texts to send [default: both with speculative decoding, else prose].
    #[arg(long, value_enum, value_name = "SET", requires = "submit")]
    prompts: Option<PromptsArg>,
    /// The model's name on Hugging Face, if the server can't tell.
    #[arg(long, value_name = "ORG/NAME", requires = "submit")]
    hf_name: Option<String>,
    /// The drafter's name on Hugging Face, if the server can't tell.
    #[arg(long, value_name = "ORG/NAME", requires = "submit")]
    drafter_hf_name: Option<String>,
    /// Title of the result, one line [default: the model and the machine].
    #[arg(long, value_name = "TEXT", requires = "submit")]
    title: Option<String>,
    /// Anything worth knowing about the result, up to 1,000 characters.
    #[arg(long, value_name = "TEXT", requires = "submit")]
    description: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum PromptsArg {
    Prose,
    Code,
    Both,
}

/// What `legion bench`'s shared flags say.
pub struct Run {
    pub url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub users: Option<Vec<usize>>,
    /// `None` when --prompt-tokens was not given.
    pub prompt_tokens: Option<Vec<usize>>,
    pub gen_tokens: usize,
    /// `None`: other prompts every time.
    pub seed: Option<u64>,
}

pub async fn run(run: Run, args: SubmitArgs) -> anyhow::Result<()> {
    let client = bench::client()?;
    let setup = get_setup(&client, &run).await?;
    needs_gpu(&setup.machine)?;
    let sets: &[Set] = match (args.prompts, setup.drafting) {
        (Some(PromptsArg::Prose), _) | (None, false) => &[Set::Prose],
        (Some(PromptsArg::Code), _) => &[Set::Code],
        (Some(PromptsArg::Both), _) | (None, true) => &[Set::Prose, Set::Code],
    };
    let users = run.users.clone().unwrap_or_else(|| USERS.to_vec());
    let lengths = run
        .prompt_tokens
        .clone()
        .unwrap_or_else(|| PROMPTS.to_vec());
    if users.contains(&0) || lengths.contains(&0) || run.gen_tokens < 2 {
        bail!("--concurrency and --prompt-tokens need positive integers, --gen-tokens 2 or more");
    }
    let (rows, skipped) = plan(&users, &lengths, run.gen_tokens, &setup);
    for s in &skipped {
        eprintln!("left out: {s}");
    }
    if rows.is_empty() {
        bail!("nothing left to measure");
    }
    warnings(&setup).iter().for_each(|w| eprintln!("note: {w}"));

    // Everything is asked before the long part, so nobody has to wait for a question.
    let mut file = draft(
        &setup,
        args.hf_name,
        args.drafter_hf_name,
        args.title,
        args.description,
    )?;
    ask::missing(&mut file, &setup, &run.url)?;
    submission::check(&file).map_err(anyhow::Error::msg)?;

    let seed = run.seed.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64)
    });
    let m = Measure {
        client,
        run,
        seed,
        ctx_size: setup.ctx_size as usize,
        latest: Arc::new(Mutex::new((setup.clone(), setup.pcie_now.clone()))),
    };
    // The first request after a start is slower; it does not count. If it fails, the rows say why.
    let (prompt, reply) = warm_up(&rows, m.run.gen_tokens);
    let first = m.once(Set::Prose, 1, prompt, reply, u64::MAX, true);
    if let Err(e) = first.await {
        eprintln!("note: the warm-up failed: {e:#}");
    }
    for set in sets {
        for &(users, prompt) in &rows {
            match m.row(*set, users, prompt).await {
                Ok(row) => {
                    eprintln!(
                        "{}, {users} users, {prompt} tokens: reads {} tok/s, writes {} tok/s, \
                         first token after {} s",
                        set.name(),
                        submission::rounded(row.read_tok_s),
                        submission::rounded(row.write_tok_s),
                        submission::rounded(row.first_token_s),
                    );
                    file.results.push(row);
                }
                Err(e) => {
                    let name = set.name();
                    eprintln!("left out: {name}, {users} users, {prompt} tokens: {e:#}");
                }
            }
        }
    }
    if file.results.is_empty() {
        bail!("no row worked, so there is no file");
    }
    {
        let latest = m.latest.lock().unwrap_or_else(|e| e.into_inner());
        under_load(&mut file.machine, &latest.0, &latest.1);
        file.experts_on_gpu = latest.0.experts_on_gpu;
    }
    submission::check(&file).map_err(anyhow::Error::msg)?;
    let text = file.to_toml()?;
    let name = file.path(&text);
    let path = place(Path::new("."), &name);
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    std::fs::write(&path, &text).with_context(|| format!("writing {}", path.display()))?;
    println!("{text}");
    eprint!("{}", goodbye(&file, &path, &name));
    Ok(())
}

/// Asks the server what it is. Another engine does not have the route.
async fn get_setup(client: &reqwest::Client, run: &Run) -> anyhow::Result<Setup> {
    let base = run.url.trim_end_matches('/');
    let base = base.strip_suffix("/v1").unwrap_or(base);
    let mut req = client
        .get(format!("{base}/v1/setup"))
        .timeout(Duration::from_secs(30));
    if let Some(key) = &run.api_key {
        req = req.bearer_auth(key);
    }
    let resp = req
        .send()
        .await
        .with_context(|| format!("no server at {base}"))?;
    let status = resp.status();
    let body = resp.text().await.unwrap_or_default();
    if matches!(status.as_u16(), 401 | 403) {
        let reason = serde_json::from_str::<Value>(&body)
            .ok()
            .and_then(|v| Some(v.pointer("/error/message")?.as_str()?.to_string()))
            .unwrap_or_else(|| status.to_string());
        bail!(
            "the server does not describe itself to this caller: {reason}. Run this on the \
             server's own machine, or give its admin key as --api-key"
        );
    }
    let setup = status
        .is_success()
        .then(|| serde_json::from_str::<Setup>(&body).ok())
        .flatten();
    let Some(setup) = setup else {
        bail!(
            "this server cannot describe itself (no /v1/setup, {status}): --submit needs a \
             Legion server of about this version. Other engines work without --submit"
        );
    };
    if setup.format != submission::FORMAT {
        bail!(
            "the server writes format {} and this legion format {}: use the same version of both",
            setup.format,
            submission::FORMAT
        );
    }
    Ok(setup)
}

/// The page compares GPUs, and CI refuses a file without one.
fn needs_gpu(m: &Machine) -> anyhow::Result<()> {
    if m.gpu.is_none() || m.gpus == 0 {
        bail!(
            "--submit needs a server with an NVIDIA GPU, and this one's driver names none. \
             `legion bench` without --submit measures it anyway"
        );
    }
    if m.gpus_used == 0 {
        bail!(
            "--submit needs a server that runs on its GPU, and this one runs on the CPU: start it \
             with --device cuda"
        );
    }
    Ok(())
}

/// The rows the server can take, users first, and what was left out and why.
fn plan(
    users: &[usize],
    lengths: &[usize],
    reply: usize,
    setup: &Setup,
) -> (Vec<(usize, usize)>, Vec<String>) {
    let (seqs, ctx) = (setup.max_seqs as usize, setup.ctx_size as usize);
    let (mut rows, mut out) = (Vec::new(), Vec::new());
    for &u in users {
        for &p in lengths {
            if seqs > 0 && u > seqs {
                out.push(format!(
                    "{u} users, {p} tokens: the server takes {seqs} at once (--max-seqs)"
                ));
            } else if ctx > 0 && p + reply > ctx {
                out.push(format!(
                    "{u} users, {p} tokens: with {reply} tokens of reply that is more than the \
                     server's context of {ctx} (--ctx-size)"
                ));
            } else {
                rows.push((u, p));
            }
        }
    }
    (rows, out)
}

/// The warm-up's prompt and reply: short, and no longer than the shortest row, which fits.
fn warm_up(rows: &[(usize, usize)], reply: usize) -> (usize, usize) {
    let prompt = rows.iter().map(|r| r.1).min().unwrap_or(256);
    (prompt.min(256), reply.min(256))
}

/// What the person should know before sending the result in.
fn warnings(setup: &Setup) -> Vec<String> {
    let mut out = Vec::new();
    if !setup.left_out.is_empty() {
        out.push(format!(
            "the command in the file will not have {}: this version does not know whether it may \
             be shown. Mention it in the description",
            setup.left_out.join(", ")
        ));
    }
    let two = "docs/bench.md, \"Two machines\"";
    for n in &setup.silent_machines {
        out.push(format!(
            "machine {n} did not describe itself, so the file says nothing if it differs from \
             the first. See {two}"
        ));
    }
    for o in &setup.machine.other {
        out.push(format!(
            "machine {} differs from the first one; the file lists how ([[machine.other]]). See \
             {two}",
            o.machine
        ));
    }
    if (setup.machine.network.as_ref()).is_some_and(|n| n.used == "tcp") {
        out.push(format!(
            "the machines talk over TCP, not RDMA, which is slower. See {two}"
        ));
    }
    out
}

/// The file before the results: what the server said and what the flags gave.
fn draft(
    setup: &Setup,
    hf_name: Option<String>,
    drafter_hf_name: Option<String>,
    title: Option<String>,
    description: Option<String>,
) -> anyhow::Result<Submission> {
    for (flag, name) in [
        ("--hf-name", &hf_name),
        ("--drafter-hf-name", &drafter_hf_name),
    ] {
        if let Some(n) = name.as_ref().filter(|n| !submission::is_hf_name(n)) {
            bail!("{flag} {n:?} is no Hugging Face name (org/name)");
        }
    }
    if drafter_hf_name.is_some() && setup.drafter.is_none() {
        bail!("--drafter-hf-name: this server has no drafter of its own");
    }
    let model = hf_name.unwrap_or_else(|| setup.model.name.clone());
    let date = save::rfc3339_utc(SystemTime::now());
    // As the model's below: a name given by hand drops a link to another repo.
    let drafter = setup.drafter.clone().map(|mut d| {
        if let Some(n) = drafter_hf_name.filter(|n| *n != d.name) {
            d.name = n;
            d.link.clear();
        }
        d
    });
    let drafter = |f: fn(&Weights) -> &String| drafter.as_ref().map(|d| f(d).clone());
    let mut file = Submission {
        format: submission::FORMAT,
        title: String::new(),
        description: description.unwrap_or_default(),
        date: date[..10].parse().context("today's date")?,
        // The link names the repo too: a name given by hand must not contradict it.
        weights_link: if model == setup.model.name {
            setup.model.link.clone()
        } else {
            String::new()
        },
        model,
        model_file: setup.model.file.clone(),
        drafter: drafter(|d| &d.name),
        drafter_file: drafter(|d| &d.file),
        drafter_link: drafter(|d| &d.link),
        comparison: None,
        command: setup.command.clone(),
        experts_on_gpu: setup.experts_on_gpu,
        changes_output: setup.changes_output.clone(),
        machine: setup.machine.clone(),
        software: setup.software.clone(),
        results: Vec::new(),
    };
    file.title = title.unwrap_or_default();
    Ok(file)
}

/// `Qwen3.8-Flash-Next NVFP4 on 2x GB10`
fn default_title(file: &Submission) -> String {
    let name = if file.model_file.is_empty() {
        file.model.rsplit('/').next().unwrap_or_default()
    } else {
        file.model_file.trim_end_matches(".gguf")
    };
    // One of several shards: `-00001-of-00004`.
    let name = match name.rfind("-of-") {
        Some(i) if name[..i].ends_with(|c: char| c.is_ascii_digit()) => {
            name[..i].trim_end_matches(|c: char| c.is_ascii_digit() || c == '-')
        }
        _ => name,
    };
    // The precision as a word of its own.
    let quant = ["-UD-", "-NVFP4", "-FP8", "-FP4", "-BF16", "-IQ", "-Q"]
        .iter()
        .filter_map(|q| name.find(q))
        .min();
    let name = match quant {
        Some(i) => format!("{} {}", &name[..i], &name[i + 1..]),
        None => name.to_string(),
    };
    let title = format!("{name} on {}", file.machine.name);
    title.chars().take(submission::MAX_TITLE).collect()
}

/// Everything the runs share.
struct Measure {
    client: reqwest::Client,
    run: Run,
    seed: u64,
    /// The server's `--ctx-size`; 0: it does not say.
    ctx_size: usize,
    /// The server's last answer under load, and each card's fastest PCIe link so far.
    latest: Arc<Mutex<(Setup, Vec<Pcie>)>>,
}

/// One request as the row needs it: seconds since the row's common start.
#[derive(Debug, Clone, PartialEq)]
struct Reply {
    /// All the counted tokens lie between these two, also those without text: before the first
    /// text (marks around thinking) and after the last (past an ignored end of sequence).
    from: f64,
    to: f64,
    /// When each piece of text came. The first is the first token the user sees.
    pieces: Vec<f64>,
    prompt_tokens: u64,
    cached_tokens: u64,
    output_tokens: u64,
}

impl Reply {
    fn first(&self) -> f64 {
        self.pieces[0]
    }

    /// Tokens a second, over all of the reply.
    fn rate(&self) -> f64 {
        self.output_tokens.saturating_sub(1) as f64 / (self.to - self.from).max(1e-9)
    }

    /// The tokens written after `a` and until `b`. The server says how many the whole reply has,
    /// and with drafting one piece can hold several: the stretches without text get their share by
    /// time, the rest is spread evenly over the pieces.
    fn written(&self, a: f64, b: f64) -> f64 {
        let overlap = |from: f64, to: f64| (to.min(b) - from.max(a)).max(0.0);
        let last = self.pieces[self.pieces.len() - 1];
        let quiet = [(self.from, self.first()), (last, self.to)];
        let without_text: f64 = quiet.iter().map(|(f, t)| t - f).sum();
        let later = &self.pieces[1..];
        if later.is_empty() {
            return self.rate() * overlap(self.from, self.to);
        }
        let all = self.output_tokens.saturating_sub(1) as f64;
        let a_piece = (all - self.rate() * without_text).max(0.0) / later.len() as f64;
        let inside = later.iter().filter(|&&t| t > a && t <= b).count() as f64;
        let quiet_inside: f64 = quiet.iter().map(|&(f, t)| overlap(f, t)).sum();
        inside * a_piece + quiet_inside * self.rate()
    }
}

/// The three speeds of one run.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Speeds {
    read: f64,
    write: f64,
    first_token: f64,
}

/// What a run came to.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Outcome {
    Fine(Speeds),
    /// All users wrote at the same time too briefly to call it a speed. `needed`: about how long
    /// the replies have to be. `longest`: the longest prompt, with a little room.
    TooShort {
        needed: usize,
        longest: usize,
    },
}

impl Measure {
    fn config(&self, reply: usize) -> BenchConfig {
        BenchConfig {
            url: self.run.url.clone(),
            model: self.run.model.clone(),
            api: Api::OpenAi,
            prompt_tokens: 0,
            gen_tokens: reply,
            shared_prefix_tokens: 0,
            seed: 0,
            api_key: self.run.api_key.clone(),
            min_tokens: false,
            priority: None,
            declared_max_tokens: None,
        }
    }

    /// One row. The replies get longer than asked for when the first users would be done before all
    /// of them write.
    async fn row(&self, set: Set, users: usize, prompt: usize) -> anyhow::Result<ResultRow> {
        let mut reply = self.run.gen_tokens;
        let mut runs = Vec::new();
        for i in 0.. {
            let began = Instant::now();
            // One look a row: the middle of three runs does not notice it.
            let look = i == 0;
            match self.once(set, users, prompt, reply, i, look).await? {
                Outcome::Fine(speeds) => runs.push(speeds),
                Outcome::TooShort { needed, longest } => {
                    let most = match self.ctx_size {
                        0 => MOST_REPLY,
                        ctx => MOST_REPLY.min(ctx.saturating_sub(longest)),
                    };
                    let longer = longer_reply(reply, needed, most)
                        .filter(|_| began.elapsed() < PATIENCE)
                        .context(
                            "the users hardly ever wrote at the same time, so there is no \
                             writing speed for all of them",
                        )?;
                    eprintln!(
                        "{users} users, {prompt} tokens: replies of {longer} tokens instead of \
                         {reply}, so that all users write at the same time"
                    );
                    reply = longer;
                    // All runs of a row have the same length.
                    runs.clear();
                }
            }
            if runs.len() == RUNS {
                break;
            }
        }
        let middle = |f: fn(&Speeds) -> f64| middle(runs.iter().map(f).collect());
        Ok(ResultRow {
            prompts: set.name().into(),
            users: users as u32,
            prompt: prompt as u32,
            reply: reply as u32,
            read_tok_s: middle(|s| s.read),
            write_tok_s: middle(|s| s.write),
            first_token_s: middle(|s| s.first_token),
            // A run with either is an error above, not a row.
            cached_tokens: 0,
            failed: 0,
            runs: RUNS as u32,
        })
    }

    /// One run: `users` different prompts at the same moment, `run` a number no other run of the row
    /// has. `look`: ask the server for its setup meanwhile.
    async fn once(
        &self,
        set: Set,
        users: usize,
        tokens: usize,
        reply: usize,
        run: u64,
        look: bool,
    ) -> anyhow::Result<Outcome> {
        let mut prompts = Vec::new();
        for user in 0..users as u64 {
            let mut seed = self.seed;
            for part in [set as u64, users as u64, tokens as u64, run, user] {
                seed = super::workload::SplitMix64(seed ^ part).next();
            }
            prompts.push(self.fitted(set, seed, tokens).await?);
        }
        let cfg = self.config(reply);
        let looking = look.then(|| self.look());
        let start = Instant::now();
        let outcomes = join_all(prompts.iter().map(|p| async {
            let sent = start.elapsed().as_secs_f64();
            (sent, bench::run_request(&self.client, &cfg, p).await)
        }))
        .await;
        // A short run can be over before the first look: a card keeps its link up a while longer.
        if let Some((looking, looked)) = looking {
            let _ = looked.await;
            looking.abort();
        }
        speeds(&outcomes)
    }

    /// A prompt of `tokens` tokens by the server's own count, to about 1%.
    async fn fitted(&self, set: Set, seed: u64, tokens: usize) -> anyhow::Result<String> {
        let mut chars = tokens * 4;
        let mut text = set.prompt(seed, chars);
        for _ in 0..4 {
            let have = self.count(&text).await?;
            if have.abs_diff(tokens) * 100 <= tokens {
                break;
            }
            chars = (chars as f64 * tokens as f64 / have.max(1) as f64) as usize;
            text = set.prompt(seed, chars.max(32));
        }
        Ok(text)
    }

    async fn count(&self, text: &str) -> anyhow::Result<usize> {
        let base = self.run.url.trim_end_matches('/');
        let base = base.strip_suffix("/v1").unwrap_or(base);
        let body = json!({
            "model": self.run.model,
            "messages": [{"role": "user", "content": text}],
        });
        let mut req = self
            .client
            .post(format!("{base}/v1/messages/count_tokens"))
            .header("content-type", "application/json")
            .body(body.to_string());
        if let Some(key) = &self.run.api_key {
            req = req.bearer_auth(key);
        }
        let text = req
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .context("counting a prompt's tokens")?
            .text()
            .await?;
        serde_json::from_str::<Value>(&text)?["input_tokens"]
            .as_u64()
            .map(|n| n as usize)
            .context("the server did not count the prompt's tokens")
    }

    /// Asks the server for its setup again while a run goes on: threads per core and links show
    /// their working state then. Only cards on PCIe need more than one look. The receiver ends when
    /// the first one is done.
    fn look(&self) -> (tokio::task::JoinHandle<()>, oneshot::Receiver<()>) {
        let (done, looked) = oneshot::channel();
        let (client, latest) = (self.client.clone(), self.latest.clone());
        let run = Run {
            url: self.run.url.clone(),
            model: String::new(),
            api_key: self.run.api_key.clone(),
            users: None,
            prompt_tokens: None,
            gen_tokens: 0,
            seed: None,
        };
        let task = tokio::spawn(async move {
            let mut done = Some(done);
            // The prompts are being read by then.
            tokio::time::sleep(LOOK_EVERY / 20).await;
            while let Ok(setup) = get_setup(&client, &run).await {
                let more = !setup.pcie_now.is_empty();
                {
                    let mut l = latest.lock().unwrap_or_else(|e| e.into_inner());
                    l.1 = fastest(&l.1, &setup.pcie_now);
                    l.0 = setup;
                }
                if let Some(done) = done.take() {
                    let _ = done.send(());
                }
                if !more {
                    break;
                }
                tokio::time::sleep(LOOK_EVERY).await;
            }
        });
        (task, looked)
    }
}

/// Each card's faster reading of two.
fn fastest(a: &[Pcie], b: &[Pcie]) -> Vec<Pcie> {
    if a.len() != b.len() {
        return b.to_vec();
    }
    a.iter().zip(b).map(|(a, b)| a.best(*b)).collect()
}

/// Puts what the server said under load into the file: the threads per core, the disks' links and
/// the slowest card's PCIe link.
fn under_load(m: &mut Machine, seen: &Setup, pcie: &[Pcie]) {
    m.smt = seen.machine.smt.or(m.smt);
    if seen.machine.disk.len() == m.disk.len() {
        m.disk = seen.machine.disk.clone();
    }
    if let Some(l) = &mut m.gpu_link
        && !pcie.is_empty()
    {
        set_pcie(l, slowest(pcie.iter().copied()));
    }
}

/// The next reply length to try: the asked one doubled until it is at least `needed`, at most
/// `most`. `None` when that is no longer than before.
fn longer_reply(reply: usize, needed: usize, most: usize) -> Option<usize> {
    let mut longer = reply * 2;
    while longer < needed {
        longer *= 2;
    }
    let longer = longer.min(most);
    (longer > reply).then_some(longer)
}

/// The run's speeds. Reading goes until the last user's first token. Writing is measured only while
/// all users write, from the last user's first token to the first user's end: before that the first
/// ones share the GPU with prompts still being read, and after it fewer write.
fn speeds(outcomes: &[(f64, RequestOutcome)]) -> anyhow::Result<Outcome> {
    let failed = outcomes.iter().filter(|(_, o)| !o.ok).count();
    if failed > 0 {
        let why = outcomes.iter().find_map(|(_, o)| o.error.as_deref());
        bail!(
            "{failed} of {} requests failed: {}",
            outcomes.len(),
            why.unwrap_or("no reason given")
        );
    }
    let replies = outcomes
        .iter()
        .map(|(sent, o)| {
            let mut at = sent + o.ttft.context("a reply without text")?.as_secs_f64();
            let mut pieces = vec![at];
            for gap in &o.itl {
                at += gap.as_secs_f64();
                pieces.push(at);
            }
            let done = o.done.map_or(at, |d| sent + d.as_secs_f64()).max(at);
            let writing = (o.writing)
                .context("the server did not say how long it wrote")?
                .as_secs_f64();
            Ok(Reply {
                from: pieces[0].min((done - writing).max(*sent)),
                to: done,
                pieces,
                prompt_tokens: o
                    .prompt_tokens
                    .context("the server did not say how long the prompts were")?,
                cached_tokens: o.cached_tokens,
                output_tokens: o.output_tokens,
            })
        })
        .collect::<anyhow::Result<Vec<Reply>>>()?;
    let cached: u64 = replies.iter().map(|r| r.cached_tokens).sum();
    if cached > 0 {
        bail!("{cached} prompt tokens came from the server's cache");
    }
    // All users write from `all` to `end`.
    let all = replies.iter().map(Reply::first).fold(0.0, f64::max);
    let end = replies.iter().map(|r| r.to).fold(f64::MAX, f64::min);
    let written: f64 = replies.iter().map(|r| r.written(all, end)).sum();
    if all <= 0.0 {
        bail!("the replies came in one piece, so their speed cannot be measured");
    }
    if end <= all || written < ALL_WRITE * replies.len() as f64 {
        // What the first ones write until all do, and half as much again as is needed after that.
        let before = (replies.iter())
            .map(|r| (all - r.from) * r.rate())
            .fold(0.0, f64::max);
        return Ok(Outcome::TooShort {
            needed: (before + 1.5 * ALL_WRITE).ceil() as usize,
            // The next prompts are fitted to the same length, to about 1%.
            longest: (replies.iter().map(|r| r.prompt_tokens as usize * 102 / 100))
                .max()
                .unwrap_or(0),
        });
    }
    let read: u64 = replies.iter().map(|r| r.prompt_tokens).sum();
    Ok(Outcome::Fine(Speeds {
        read: read as f64 / all,
        write: written / (end - all),
        first_token: all,
    }))
}

/// The middle value of an odd number of them.
fn middle(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Where the file goes: into `benchmarks/` when `here` is a Legion checkout, else beside the
/// person.
fn place(here: &Path, name: &str) -> PathBuf {
    let benchmarks = here.join("benchmarks");
    if benchmarks.join("README.md").is_file() {
        benchmarks.join(name)
    } else {
        here.join(name.rsplit('/').next().unwrap_or(name))
    }
}

/// What to do with the file now.
fn goodbye(file: &Submission, path: &Path, name: &str) -> String {
    let mut out = format!(
        "\nWrote {}. Nothing was sent anywhere.\n\n\
         To send it in:\n\
         \x20 1. Read the file above. Change the title or the description if you like.\n",
        path.display()
    );
    let mut links = Vec::new();
    if file.weights_link.is_empty() {
        links.push("weights_link");
    }
    if file.drafter_link.as_ref().is_some_and(String::is_empty) {
        links.push("drafter_link");
    }
    if !links.is_empty() {
        out.push_str(&format!(
            "     {} is empty: paste the link to the exact file on huggingface.co there, if you \
             can.\n",
            links.join(" and ")
        ));
    }
    out.push_str(&format!(
        "\x20 2. Open {NEW_FILE}{name}\n\
         \x20    and paste it in. You need a GitHub account, no git: GitHub makes your copy (fork).\n\
         \x20 3. Commit, then \"Create pull request\". Your GitHub name goes with the result.\n\
         More: benchmarks/README.md\n"
    ));
    out
}

#[cfg(test)]
mod tests;
