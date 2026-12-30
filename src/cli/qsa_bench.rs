//! `legion qsa-bench`: qwen4exp's sparse-attention prompt kernels (#828) at the model's shape on
//! one GPU, timed against each other and checked for the same output bits (a development tool,
//! so a build tree's release binary can measure the box it runs on; pick the GPU with
//! `CUDA_VISIBLE_DEVICES`).

use clap::Args;

#[derive(Args)]
pub struct QsaBenchArgs {
    /// Context lengths: each step is the last --tokens tokens of one, comma separated.
    #[arg(long, value_delimiter = ',', default_values_t = [32768, 65536, 123_000])]
    ctx: Vec<usize>,
    /// Tokens per step (a prompt chunk).
    #[arg(long, default_value_t = 4096)]
    tokens: usize,
    /// Timed calls per kernel and round.
    #[arg(long, default_value_t = 5)]
    reps: usize,
    /// Rounds (the best counts; the kernels take turns within a round).
    #[arg(long, default_value_t = 3)]
    rounds: usize,
    /// Query heads (24 on one GPU, 12 on a rank of two under tensor parallelism).
    #[arg(long, default_value_t = 24)]
    heads: i64,
    /// KV heads (2 on one GPU, 1 on a rank of two).
    #[arg(long, default_value_t = 2)]
    kv_heads: i64,
    /// Kernels, comma separated, the first the reference for time and bits: mma, gb, gw, auto,
    /// and gw's variants (same bits): gw-cg (K / V copies with cp.async.cg, L2 only, as
    /// LEGION_DEBUG_QSA_GW_L1=0), gw-l1k / gw-l1v (only K / only V through L1), gw-one /
    /// gw-one-l1 (one CTA per SM), gw-far / gw-far-l1 (consecutive CTAs take tokens far apart),
    /// gw-pass (gw in position passes at any context). `auto` and `gw-pass` take the positions
    /// of a pass after a colon (auto:0 runs one pass; without one, the default 32768). A `+p`,
    /// `+qp` or `+u` suffix on the name (before the colon: auto+qp:0) runs it with
    /// --qsa-attn-half p / qp / union (#1375: gw at head size 256 with F16 p, or q and p, or
    /// auto's union kernel; their bits differ by design, so the error columns compare them with
    /// the first kernel's output instead, and the bit check with the first exact kernel's). +p /
    /// +qp take auto, gw and gw-pass, +u only auto; auto+u at a depth the passes split runs as
    /// +qp, as `legion serve` does (auto+u:0 always runs the union kernel).
    /// Default: mma,gw,auto; without mma over an nvfp4 cache, which it does not read.
    #[arg(long, value_delimiter = ',')]
    kernels: Vec<String>,
    /// Pool layouts, comma separated: local (neighbouring tokens share most pools, as in a
    /// prompt), spread (pools all over the context), same (every token the first token's
    /// local pools: all reads hit the same rows).
    #[arg(long, value_delimiter = ',', default_values_t = ["local".to_string(), "spread".to_string()])]
    pools: Vec<String>,
    /// The cache type K and V are read from: f16, q8_0, q4_0 or nvfp4 (#1506, #1516). Over a quantized cache
    /// `mma` runs the m8n8k4 kernel (the one every device but a compute capability 12.x GPU
    /// takes), whose bits differ from gw's: only the gw kernels' bits are compared then.
    #[arg(long, value_enum, default_value_t = legion::model::core::KvType::F16)]
    cache_type: legion::model::core::KvType,
    /// Selection rows recorded by `LEGION_DEBUG_QSA_SEL` (comma separated files): each file is
    /// one more step, its tokens and positions as recorded (block table in order), after the
    /// --ctx steps.
    #[arg(long, value_delimiter = ',')]
    sel: Vec<String>,
    /// The GPU's mma.sync F16 (F32 accumulate) rate in TFLOP/s, for the floor column: a
    /// GB10 issues about 71.
    #[arg(long, default_value_t = 71.0)]
    peak_tflops: f64,
    /// Instead of the attention kernels: the indexer's top-k over score rows of these many pools
    /// (comma separated; a pool is 4 positions, so 262144 is a 1M context), --tokens rows and
    /// 512 picks, timed and checked against the CPU rule: without ties, with ties, the top of
    /// each row in one window, and a third of each row tied.
    #[arg(long, value_delimiter = ',')]
    topk: Vec<usize>,
    /// Instead of the attention kernels: a decode step's indexer scores over these many pools
    /// (comma separated), the one-pass op against ggml's chain (get_rows, mask, lightning
    /// indexer, bias add) for --scores-dec-tokens tokens, timed and checked bit for bit against
    /// the chain and the CPU rule. The op runs with one token a CTA (#1245's layout), with the
    /// launcher's pick and with every token in a CTA (each listed key read once a step, #1251).
    #[arg(long, value_delimiter = ',')]
    scores_dec: Vec<usize>,
    /// Instead of the attention kernels: a step's listed-pool tables for sequences of these many
    /// positions (comma separated), 1 and 4 sequences, built on the host and copied (the
    /// --no-qsa-pool-gen way) against built on the device from the block tables (#1247): host
    /// time of each, and the device's tables checked bit for bit against the host's.
    #[arg(long, value_delimiter = ',')]
    pool_tables: Vec<usize>,
    /// Tokens a step for --scores-dec (1 to 7: a decode or MTP verify step), comma separated.
    #[arg(long, value_delimiter = ',', default_values_t = [1, 2, 3, 4, 5, 6, 7])]
    scores_dec_tokens: Vec<usize>,
    /// Instead of the attention kernels: a prompt chunk's indexer scores (--tokens tokens) over
    /// these many pools (comma separated): ggml's chain, the exact op on an F32 copy of the keys,
    /// in place (#1248) and on the tensor cores (#1238, sm_80+), timed; the exact ones checked
    /// bit for bit, the tensor-core one's score error and top-512 picks against them.
    #[arg(long, value_delimiter = ',')]
    scores_prompt: Vec<usize>,
    /// Instead of the attention kernels: a prompt chunk's indexer scores (--tokens tokens) over
    /// these many pools (comma separated) and their top 512, the scores op then the top-k
    /// against the top-k from the scores kernel's candidates (#1392), timed and checked bit for
    /// bit (picks, the scores the select reads and selections against each other, the picks
    /// against the CPU rule) on noise, tied and clustered scores, and noise every token of
    /// which sees the pools before it.
    #[arg(long, value_delimiter = ',')]
    score_topk: Vec<usize>,
    /// Caches of their own --scores-dec reads, one op each in a graph (as the model's layers:
    /// the keys come from DRAM, not L2).
    #[arg(long, default_value_t = 8)]
    scores_dec_layers: usize,
    /// Where --scores-dec keeps the keys: scrambled (a used indexer cache), seq (a fresh one)
    /// or compact (probe: the pool keys contiguous).
    #[arg(long, default_value = "scrambled")]
    scores_dec_layout: String,
}

#[cfg(feature = "cuda")]
pub fn run(mut args: QsaBenchArgs) -> anyhow::Result<()> {
    let nvfp4 = args.cache_type == legion::model::core::KvType::Nvfp4;
    if args.kernels.is_empty() {
        let all: &[&str] = if nvfp4 {
            &["gw", "auto"]
        } else {
            &["mma", "gw", "auto"]
        };
        args.kernels = all.iter().map(|k| k.to_string()).collect();
    }
    use legion::model::core::KvTypes;
    use legion::model::qwen4::{PromptKernel, QsaAttnHalf, qsa_bench};
    let mut gpu = legion::ggml::backend_by_name("CUDA0")?;
    if !args.pool_tables.is_empty() {
        let mut differ = 0;
        for &n in &args.pool_tables {
            for ns in [1, 4] {
                let (host, dev, bad) = qsa_bench::pool_tables_ms(&mut gpu, n, ns, args.reps);
                println!(
                    "pool tables: {ns} x {n} positions: host-built {host:.3} ms, device-built \
                     {dev:.3} ms of host time, {bad} entries differ"
                );
                differ += bad;
            }
        }
        anyhow::ensure!(differ == 0, "{differ} pool table entries differ");
        return Ok(());
    }
    if !args.scores_dec.is_empty() {
        let mut differ = 0;
        let layout = match args.scores_dec_layout.as_str() {
            "scrambled" => qsa_bench::DecLayout::Scrambled,
            "seq" => qsa_bench::DecLayout::Seq,
            "compact" => qsa_bench::DecLayout::Compact,
            l => anyhow::bail!("--scores-dec-layout {l}: scrambled, seq or compact"),
        };
        for &n in &args.scores_dec {
            anyhow::ensure!(n >= 64, "--scores-dec {n}: at least 64 pools");
            for &ng in &args.scores_dec_tokens {
                anyhow::ensure!((1..8).contains(&ng), "--scores-dec-tokens {ng}: 1 to 7");
                let (chain, runs) = qsa_bench::scores_dec_ms(
                    &mut gpu,
                    n,
                    ng,
                    args.reps,
                    args.scores_dec_layers,
                    layout,
                    &[1, 0, ng as i32],
                );
                // Effective bandwidth over the unique bytes: each listed key once (256), its cell
                // and bias, and the writes. Layouts that take fewer tokens a CTA load a key once per
                // CTA that sees it, so their real traffic is higher than this counts.
                let gbs = |ms: f64| (n * (256 + 8 + 4 * ng)) as f64 / ms * 1e-6;
                let mut line = format!(
                    "decode scores ({layout:?}): {n} pools x {ng} tokens: ggml chain {chain:.4} ms"
                );
                for r in &runs {
                    let name = match r.tpc {
                        0 => "auto".to_string(),
                        t => format!("{t} tok/CTA"),
                    };
                    line += &format!(
                        ", {name} {:.4} ms {:.0} GB/s unique ({}/{}/{} differ: chain/CPU/1 tok)",
                        r.ms,
                        gbs(r.ms),
                        r.differ_chain,
                        r.differ_cpu,
                        r.differ_first
                    );
                    differ += r.differ_chain + r.differ_cpu + r.differ_first;
                }
                println!("{line}");
            }
        }
        anyhow::ensure!(differ == 0, "{differ} decode score entries differ");
        return Ok(());
    }
    if !args.score_topk.is_empty() {
        anyhow::ensure!(
            args.tokens >= 64,
            "--score-topk needs --tokens of at least 64"
        );
        use qsa_bench::ScoreTopkData;
        let mut differ = 0;
        for &n in &args.score_topk {
            anyhow::ensure!(
                (2048..=131_072).contains(&n),
                "--score-topk {n}: 2048 to 131072 pools"
            );
            for data in [
                ScoreTopkData::Plain,
                ScoreTopkData::Ties,
                ScoreTopkData::Cluster,
                ScoreTopkData::Long,
            ] {
                let r = qsa_bench::score_topk_ms(&mut gpu, n, args.tokens, 512, data, args.reps);
                println!(
                    "score top-k ({data:?}): {n} pools x {} tokens, 512 picks: scores {:.3} ms, \
                     scores + top-k {:.3} ms (top-k {:.3}), fused {:.3} ms (top-k {:.3}); \
                     with the select {:.3} / fused {:.3} ms; \
                     {} rows from the whole row, {:.0} candidates a row, {} rows with dead picks; \
                     differ: picks {} rows, \
                     picks vs CPU {} rows, scores {} entries, selections {} rows",
                    args.tokens,
                    r.scores_ms,
                    r.unfused_ms,
                    r.unfused_ms - r.scores_ms,
                    r.fused_ms,
                    r.fused_ms - r.scores_ms,
                    r.unfused_sel_ms,
                    r.fused_sel_ms,
                    r.fallback_rows,
                    r.cand_mean,
                    r.dead_rows,
                    r.top_differ,
                    r.cpu_differ,
                    r.score_differ,
                    r.select_differ
                );
                differ += r.top_differ + r.cpu_differ + r.score_differ + r.select_differ;
            }
        }
        anyhow::ensure!(differ == 0, "{differ} score top-k rows or entries differ");
        return Ok(());
    }
    if !args.scores_prompt.is_empty() {
        anyhow::ensure!(
            args.tokens > 0,
            "--scores-prompt needs --tokens of at least 1"
        );
        let mut differ = 0;
        for &n in &args.scores_prompt {
            anyhow::ensure!(n >= 512, "--scores-prompt {n}: at least 512 pools");
            let r = qsa_bench::scores_prompt_ms(
                &mut gpu,
                n,
                args.tokens,
                512,
                args.reps,
                n * args.tokens <= 1 << 22,
            );
            println!(
                "prompt scores: {n} pools x {} tokens: ggml chain {:.3} ms, exact on F32 copy \
                 {:.3} ms, exact in place {:.3} ms, mma {:.3} ms{}; bits: copy vs chain {} \
                 differ, in place vs copy {} differ, CPU vs CUDA {}; mma: {} entries differ, \
                 error max {:.2e} mean {:.2e} of the row's largest |score|, top-512 overlap \
                 mean {:.5} min {:.4}, {} of {} rows the same picks",
                args.tokens,
                r.chain_ms,
                r.copy_ms,
                r.in_place_ms,
                r.mma_ms,
                if r.mma_ran {
                    ""
                } else {
                    " (MMA unavailable; exact kernel used)"
                },
                r.copy_differ,
                r.in_place_differ,
                r.cpu_differ
                    .map_or("not checked".to_string(), |d| format!("{d} differ")),
                r.mma_differ,
                r.mma_max_rel,
                r.mma_mean_rel,
                r.overlap_mean,
                r.overlap_min,
                r.rows_same,
                args.tokens
            );
            differ += r.copy_differ + r.in_place_differ + r.cpu_differ.unwrap_or(0);
        }
        anyhow::ensure!(differ == 0, "{differ} exact prompt score entries differ");
        return Ok(());
    }
    if !args.topk.is_empty() {
        let mut differ = 0;
        for &n in &args.topk {
            anyhow::ensure!(n >= 1024, "--topk {n}: at least 1024 pools");
            // Ties(3): a third of each row ties at the threshold (the sampled kernel's fallback).
            use qsa_bench::TopkData;
            // Scrambled: the pools listed out of position order (the select's sort, #1392).
            for (data, name, scramble) in [
                (TopkData::Plain, "no ties", false),
                (TopkData::Ties(300), "ties", false),
                (TopkData::Cluster, "top in one window", false),
                (TopkData::Ties(3), "a third tied", false),
                (TopkData::Plain, "no ties, scrambled pools", true),
                (TopkData::Ties(3), "a third tied, scrambled pools", true),
            ] {
                let r =
                    qsa_bench::topk_ms(&mut gpu, n, args.tokens, 512, data, args.reps, scramble);
                println!(
                    "top-k: {n} pools x {} rows, 512 picks, {name}: {:.3} ms/call, {:.0} GB/s of \
                     scores, {} rows differ from the CPU rule; select {:.3} ms/call, {} rows differ",
                    args.tokens,
                    r.topk,
                    (n * args.tokens * 4) as f64 / r.topk * 1e-6,
                    r.topk_differ,
                    r.select,
                    r.select_differ
                );
                differ += r.topk_differ + r.select_differ;
            }
        }
        anyhow::ensure!(
            differ == 0,
            "{differ} top-k or select rows differ from the CPU rules"
        );
        return Ok(());
    }
    let kernels = args
        .kernels
        .iter()
        .map(|k| {
            let (k, pass) = match k.split_once(':') {
                Some((k, n)) => (
                    k,
                    n.parse::<i32>().ok().filter(|&n| n >= 0).ok_or_else(|| {
                        anyhow::anyhow!("--kernels: bad pass positions in {k}:{n}")
                    })?,
                ),
                None => (k.as_str(), legion::model::qwen4::QSA_PASS_POSITIONS),
            };
            let (k, half) = match k.split_once('+') {
                Some((k, "p")) => (k, QsaAttnHalf::P),
                Some((k, "qp")) => (k, QsaAttnHalf::Qp),
                Some((k, "u")) => (k, QsaAttnHalf::Union),
                Some((_, h)) => anyhow::bail!("--kernels: unknown precision +{h} (p, qp, u)"),
                None => (k, QsaAttnHalf::Off),
            };
            anyhow::ensure!(
                pass > 0 || k != "gw-pass",
                "--kernels: gw-pass needs positions above 0"
            );
            // Only the launches that take --qsa-attn-half: +p / +qp the launcher's gw (auto, gw,
            // gw-pass), +u its own pick (auto); a forced kernel would run another precision than
            // its label says.
            anyhow::ensure!(
                match half {
                    QsaAttnHalf::Off => true,
                    QsaAttnHalf::P | QsaAttnHalf::Qp => matches!(k, "auto" | "gw" | "gw-pass"),
                    QsaAttnHalf::Union => k == "auto",
                },
                "--kernels: {k} does not take that precision (+p / +qp: auto, gw, gw-pass; +u: auto)"
            );
            Ok((
                match k {
                    "mma" => PromptKernel::Mma,
                    "gb" => PromptKernel::Gb,
                    "gw" => PromptKernel::Gw,
                    "gw-cg" => PromptKernel::GwCg,
                    "gw-one" => PromptKernel::GwOne,
                    "gw-far" => PromptKernel::GwFar,
                    "gw-far-l1" => PromptKernel::GwFarL1,
                    "gw-l1k" => PromptKernel::GwL1K,
                    "gw-l1v" => PromptKernel::GwL1V,
                    "gw-one-l1" => PromptKernel::GwOneL1,
                    "gw-pass" => PromptKernel::GwPass,
                    "auto" => PromptKernel::Auto,
                    _ => anyhow::bail!("--kernels: unknown kernel {k} (see --help)"),
                },
                pass,
                half,
            ))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    anyhow::ensure!(!kernels.is_empty(), "--kernels: none given");
    anyhow::ensure!(
        args.kv_heads > 0 && args.heads % args.kv_heads == 0 && args.heads / args.kv_heads <= 16,
        "--heads {} over --kv-heads {}: at most 16 query heads a kv head",
        args.heads,
        args.kv_heads
    );
    // Useful FLOPs: q.k and p.v of every query head over its token's keys. Issued: the
    // kernels' mma.m16n8k16 products, 16 rows a kv head (G heads + padding), hi and lo
    // halves of q and p, whole chunks of 32 keys. Gathered: K and V rows of each kv head.
    let hd = 256.0;
    println!(
        "heads {} / kv heads {}; TFLOP/s useful, mma TFLOP/s issued, floor = issued at {} \
         TFLOP/s; GB/s of K + V rows loaded",
        args.heads, args.kv_heads, args.peak_tflops
    );
    println!(
        "{:<7} {:>7} {:>6} {:>11} {:>9} {:>7} {:>7} {:>7} {:>6} {:>8} {:>7} {:>8} {:>18} {:>9} {:>9}",
        "pools",
        "ctx",
        "tokens",
        "kern",
        "ms/call",
        "vs ref",
        "TFLOP/s",
        "mma",
        "%peak",
        "floor ms",
        "GB/s",
        "pair/key",
        "output bits",
        "max err",
        "rel err"
    );
    let mut differ = 0;
    let mut cases = Vec::new();
    for &n_ctx in &args.ctx {
        anyhow::ensure!(
            n_ctx >= args.tokens + 4 * 512 * 2,
            "--ctx {n_ctx} is too short for --tokens {}",
            args.tokens
        );
        for pools in &args.pools {
            anyhow::ensure!(
                pools == "local" || pools == "spread" || pools == "same",
                "--pools: unknown layout {pools} (local, spread, same)"
            );
            cases.push((pools.clone(), n_ctx, None));
        }
    }
    for f in &args.sel {
        let (_, row, rows) = legion::model::qwen4::qsa_sel::read(f)
            .map_err(|e| anyhow::anyhow!("--sel {f}: {e}"))?;
        // The kernels take each token's positions ascending and distinct, as the select writes
        // them (the union kernel merges them as such).
        for (i, r) in rows.chunks(row.max(1)).enumerate() {
            let n = (r[0].max(0) as usize).min(r.len() - 1);
            anyhow::ensure!(
                r[1..1 + n].windows(2).all(|w| w[0] < w[1]),
                "--sel {f}: row {i}: positions not strictly ascending"
            );
        }
        let name = std::path::Path::new(f)
            .file_stem()
            .map_or("sel".into(), |s| s.to_string_lossy().into_owned());
        cases.push((name, 0, Some((row, rows))));
    }
    let types = KvTypes {
        k: args.cache_type,
        v: args.cache_type,
    };
    anyhow::ensure!(
        legion::model::qwen4::qsa_reads_types(types),
        "--cache-type: f16, q8_0, q4_0 or nvfp4"
    );
    // Over a quantized cache only auto and gw reach attn_gw_kernel (gw-pass does not), always at
    // full precision; the other names would time the m8n8k4 kernel under the wrong label.
    if !types.is_f16() {
        for ((kernel, _, half), name) in kernels.iter().zip(&args.kernels) {
            anyhow::ensure!(
                *half == QsaAttnHalf::Off,
                "--kernels: {name}: +p, +qp and +u need --cache-type f16"
            );
            anyhow::ensure!(
                matches!(
                    kernel,
                    PromptKernel::Auto | PromptKernel::Mma | PromptKernel::Gw
                ),
                "--kernels: {name} needs --cache-type f16 (a quantized cache: auto, mma, gw)"
            );
            anyhow::ensure!(
                !(nvfp4 && matches!(kernel, PromptKernel::Mma)),
                "--kernels: mma does not read --cache-type nvfp4 (auto, gw)"
            );
        }
    }
    // Whether the launcher's own pick is attn_gw_kernel (compute capability 12.x).
    let auto_gw = legion::hw::per_device::cc(0).is_some_and(|c| c.0 == 12);
    println!(
        "pair/key: K / V rows per selected key a pair of neighbouring tokens sharing a 64-slot \
         window would load (every kernel here loads every key)"
    );
    for (name, n_ctx, real) in &cases {
        let layout = match (name.as_str(), real) {
            (_, Some((row, rows))) => qsa_bench::Layout::Real { rows, row: *row },
            ("local", None) => qsa_bench::Layout::Local,
            ("same", None) => qsa_bench::Layout::Same,
            _ => qsa_bench::Layout::Spread,
        };
        let t = qsa_bench::prompt_ms(
            &mut gpu,
            types,
            (args.heads, args.kv_heads),
            *n_ctx,
            args.tokens,
            args.reps,
            args.rounds,
            layout,
            &kernels,
        );
        for ((r, kname), (kernel, ..)) in t.iter().zip(&args.kernels).zip(&kernels) {
            let useful = r.keys as f64 * args.heads as f64 * hd * 4.0;
            // 2 FLOPs a product, q.k and p.v, two halves of each (one with +p for p.v, +qp both).
            // +u: as +qp per token's chunk (the union's chunks, 64 rows each, are not counted).
            let halves = match r.half {
                QsaAttnHalf::Off => 8.0,
                QsaAttnHalf::P => 6.0,
                QsaAttnHalf::Qp | QsaAttnHalf::Union => 4.0,
            };
            // Over a quantized cache all but attn_gw_kernel run the m8n8k4 kernel, 16 keys a chunk.
            let gw = matches!(kernel, PromptKernel::Gw)
                || (auto_gw && matches!(kernel, PromptKernel::Auto));
            let padded = if types.is_f16() || gw {
                r.chunks * 32
            } else {
                r.chunks_16 * 16
            };
            let issued = padded as f64 * args.kv_heads as f64 * 16.0 * hd * halves;
            let bytes =
                r.keys as f64 * (types.k.bytes(256, 256 * args.kv_heads as usize) * 2) as f64;
            let s = r.ms * 1e-3;
            let floor_ms = issued / (args.peak_tflops * 1e12) * 1e3;
            println!(
                "{:<7} {:>7} {:>6} {:>11} {:>9.3} {:>7.3} {:>7.1} {:>7.1} {:>5.0}% {:>8.3} {:>7.0} {:>8.3} {:>18} {:>9.2e} {:>9.2e}",
                name,
                r.ctx,
                r.tokens,
                kname,
                r.ms,
                r.ms / t[0].ms,
                useful / s * 1e-12,
                issued / s * 1e-12,
                floor_ms / r.ms * 100.0,
                floor_ms,
                bytes / s * 1e-9,
                r.pair_rows as f64 / r.keys.max(1) as f64,
                format!("{:016x}", r.bits),
                r.err_max,
                r.err_rel
            );
            // Exact kernels against the first exact one (the first kernel stays the time and
            // error reference).
            let exact = |r: &qsa_bench::Timing| {
                // Over a quantized cache m8n8k4 adds in another order than attn_gw_kernel.
                let same_order = match r.kernel {
                    _ if types.is_f16() => true,
                    PromptKernel::Gw => true,
                    PromptKernel::Auto => auto_gw,
                    _ => false,
                };
                r.half == QsaAttnHalf::Off && same_order
            };
            if let Some(e) = t.iter().find(|r| exact(r)) {
                differ += (exact(r) && r.bits != e.bits) as usize;
            }
        }
    }
    if differ > 0 {
        anyhow::bail!("{differ} outputs differ from the first exact kernel's bits");
    }
    Ok(())
}

#[cfg(not(feature = "cuda"))]
pub fn run(_args: QsaBenchArgs) -> anyhow::Result<()> {
    anyhow::bail!("qsa-bench needs a CUDA build")
}
