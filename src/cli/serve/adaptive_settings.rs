//! CLI controls for load-adaptive speculative decoding.

#[derive(clap::Args)]
pub(super) struct AdaptiveSettings {
    /// Use fixed speculative depth, disabling acceptance adaptation and the batch gate.
    #[arg(long)]
    pub spec_fixed: bool,
    /// Disable speculative drafts at this many decoding sequences or more. Not given: 8, 2 for
    /// NemoChonk's MTP head (at every batch size from 2: on 2 V100s its drafts lost at 4 and 16
    /// users), and 11 for a Muse Glimmer target's DFlash drafter with --spec-draft-one-pass on (its default)
    /// on one integrated GPU: one GB10 decoded 8 users 94.7 -> 108.6 tok/s, 9 users 91.7 ->
    /// 106.7 and 10 users 100.2 -> 111.3 against no drafting (gated at 8, 8 and 9 users had
    /// 92.6 and 89.9). At this many or more, drafters following acceptance still draft up to
    /// --spec-gated-depth (Muse's default 2).
    #[arg(long, value_name = "N")]
    pub spec_max_batch: Option<usize>,
    /// Whether --spec-max-batch counts the prompts still prefilling and the requests waiting
    /// for a slot with the decoding sequences, for model drafters whose depth follows
    /// acceptance (DFlash, --spec draft, eagle3; not MTP heads or DFlash 2, whose depth follows
    /// measured costs, nor n-gram drafters). `on` (default): a burst of more users
    /// than the gate drafts nothing while it is admitted, as it will once it all decodes; the
    /// first prompts' drafts otherwise delay the later prompts. One GB10, Muse Glimmer 30B
    /// with its DFlash drafter, total tok/s at 12 and 16 users: see docs/serving.md. `off`:
    /// only the decoding sequences count (the gate before #1377).
    #[arg(long, value_name = "on|off", default_value = "on", action = clap::ArgAction::Set,
        value_parser = clap::builder::BoolishValueParser::new())]
    pub spec_gate_queued: bool,
    /// The most drafts a sequence still makes at --spec-max-batch decoding sequences or more,
    /// for model drafters whose depth follows acceptance (DFlash, --spec draft, eagle3), instead
    /// of none. Not given: 2 for a Muse Glimmer target's DFlash drafter with
    /// --spec-draft-one-pass on (its default) on one integrated GPU, where one GB10 decoded 12
    /// users 118 -> 136-138 tok/s and 16 users 152 -> 174-175 against no drafting (gated: 115
    /// and 148; depth 1: 134-141 and 165-168); 0 elsewhere. Verify steps there pad each sequence to this many drafts.
    /// Greedy text where drafting changes moves, as with any depth change; --spec-fixed and
    /// --deterministic ignore it.
    #[arg(long, value_name = "N")]
    pub spec_gated_depth: Option<usize>,
    /// Drafters whose depth follows measured step costs (`--spec mtp`, DFlash 2): draft the
    /// whole depth (--spec-k, or the drafter's block) once this many sequences decode, as
    /// --spec-fixed does at any number; fewer keep the cost model. Not given: never. With many
    /// users the model can settle at a shallow depth that later steps do not leave: one L40S,
    /// Qwen4-35B-A3B NVFP4 with DFlash 2 at 16 users, 1,010-1,420 tok/s by start without it,
    /// 1,270-1,430 with 8. Needs --spec-gate-cost-model off where the gate stops drafts at that
    /// many. Greedy text moves as with any depth change; --deterministic ignores it.
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u16).range(1..))]
    pub spec_fixed_from: Option<u16>,
    /// Whether --spec-max-batch also stops the drafters whose depth follows measured step costs
    /// (`--spec mtp` and block drafters such as DFlash 2; src/spec/depth.rs). `off`: they keep
    /// drafting at any load and their cost model picks the depth (0 when drafts do not pay);
    /// n-gram drafters (also --spec-mtp-ngram) and other model drafters keep the gate. `on`
    /// gates everyone. Not given: `on`, except for `--spec mtp` (without --spec-fixed) on a
    /// V100 layer split of 2 GPUs with the expert cache and --spec-max-batch at most 8, where
    /// the gate stops MTP drafts only up to 8 sequences (steps of up to 8 rows run as
    /// matrix-vector products, which drafts would leave) and the cost model drafts past that:
    /// Qwen3.8-Flash-Next decoded 12 users 71 -> 83 tok/s, 16 users 80 -> 89, 8 users as gated
    /// (ungated: 98 -> 93), and `off` for qwen4exp's MTP head (without --spec-fixed) on one
    /// integrated GPU: one GB10 decoded Qwen3.8-Flash-Next +27% at 8 and +37% at 16 users
    /// (4x V100: no gain), and Qwen4-35B-A3B Q5_K_M 166 -> 188 tok/s at 8 and 222 -> 268 at
    /// 16 users, 1 and 4 users and prefill unchanged (try `off` with other MTP heads on an
    /// integrated GPU too), and `off` for a qwen4exp target's block drafter such as DFlash 2
    /// (without --spec-fixed) on one integrated GPU: one GB10 decoded Qwen4-35B-A3B NVFP4 with
    /// its DFlash 2 drafter (and #1373's other defaults) 167.1 -> 198.6 tok/s at 8 users and
    /// 242.8 -> 287.6 at 16, and `off` for Muse Glimmer's DFlash 2 drafter with --tp 2 on two
    /// GPUs without peer access, or with a Q4_K Muse Glimmer on one integrated GPU unless --spec-max-batch
    /// is given (there with short draft passes, --spec-draft-short-block, from 11 drafting
    /// sequences on).
    /// Other targets' block drafters stay gated unless `off` is given:
    /// one GB10 decoded 16 users of Qwen3.8-27B NVFP4 with DFlash 2 at 229 tok/s instead of
    /// 125. Greedy text where drafting changes moves, as with any depth change.
    #[arg(long, value_name = "on|off", action = clap::ArgAction::Set,
        value_parser = clap::builder::BoolishValueParser::new())]
    pub spec_gate_cost_model: Option<bool>,
    /// `--spec mtp` without --spec-fixed: charge each further draft of the MTP head, next to
    /// its draft pass, what its row in the verify step costs more than a padding row, measured
    /// by fitting each verify shape's step time to the rows that carried drafts. On a MoE a
    /// drafted row reads experts a padding row does not, so late, rarely accepted drafts stop.
    /// With --spec-pad-longest and one sequence: the whole row the draft adds to the step.
    /// Default `on`; `off` charges the pass alone (the policy before #836 part 27). Greedy text
    /// changes with it, as with any depth change; --deterministic and --spec-fixed ignore it.
    #[arg(long, value_name = "on|off", default_value = "on", action = clap::ArgAction::Set,
        value_parser = clap::builder::BoolishValueParser::new())]
    pub spec_row_cost: bool,
    /// Speculative decoding: pad a verify step's sequences only to the step's longest draft
    /// instead of 1 + --spec-k (with --spec-fixed or --deterministic) or 1 + the depth policy's
    /// depth. When every draft stopped early (--spec-p-min), the step runs fewer rows of
    /// attention, DeltaNet, dense matmuls and the output head; each row count is a verify graph
    /// of its own (kept, see --verify-kept-graphs). Default `off`. Try `on` with MTP on an
    /// integrated GPU such as the GB10, and with Qwen4-35B-A3B on one RTX 4090. With `--spec
    /// mtp` and the depth policy, a lone sequence then drafts up to --spec-k and each further
    /// draft is priced as the verify row it adds (RTX 4090, Q5_K_M: code and list chats +3-4%).
    #[arg(long, value_name = "on|off", default_value = "off", action = clap::ArgAction::Set,
        value_parser = clap::builder::BoolishValueParser::new())]
    pub spec_pad_longest: bool,
    /// `--spec mtp` without --spec-fixed: stop a sequence's drafts where the chance of its
    /// chain being accepted through the next draft (the product of each draft's measured
    /// acceptance at the head's confidence for it) falls below what that draft costs (its share
    /// of the draft pass and its verify row, in tokens), as Basalt's MTP drafter stops a wide
    /// window on the head's confidence. Default `off`. Try it with --spec-pad-longest on and
    /// --spec-draft-vocab-list builtin: one GB10 with Qwen4-35B-A3B on a Basalt pack, one user,
    /// count 182-213 -> 228, ipv4 138-144 -> 139-153, chats 98-101 -> 103-106 tok/s, json and
    /// story the same, lru -2%, cache prose -5%; 4 users the same (without the list: mixed).
    /// Drafts only: greedy text moves as with any depth change; --deterministic and
    /// --spec-fixed ignore it.
    #[arg(long, value_name = "on|off", default_value = "off", action = clap::ArgAction::Set,
        value_parser = clap::builder::BoolishValueParser::new())]
    pub spec_chain_stop: bool,
    /// `--spec mtp` without --spec-fixed: one request's depth climbs after two steps whose
    /// drafts were all accepted, instead of after four or five steps at each depth (the climb
    /// is still priced from measured step times). Default `off`. One GB10 with Qwen4-35B-A3B on
    /// a Basalt pack and --spec-draft-vocab-list builtin: the count prompt 212-214 tok/s in every
    /// server instead of 182 or 213, the other prompts unchanged. With --spec-pad-longest on one
    /// request drafts up to --spec-k anyway. Greedy text moves as with any depth change;
    /// --deterministic and --spec-fixed ignore it.
    #[arg(long, value_name = "on|off", default_value = "off", action = clap::ArgAction::Set,
        value_parser = clap::builder::BoolishValueParser::new())]
    pub spec_fast_climb: bool,
    /// Block drafters that state a chance for each draft (DFlash 2: its selector's share of
    /// each pick) without --spec-fixed: while one sequence decodes, it drafts the whole block
    /// and its verify step takes the window (padded only to it) with the most expected tokens
    /// per millisecond, the expected tokens from how often drafts stated about as sure were
    /// accepted, the cost from the measured steps of each row count: a sure block (a count, a
    /// copy) is verified whole at once, an unsure one (prose) only as far as it pays. Basalt's
    /// DFlash 2 window policy (github.com/jesdga95/basalt, MIT). Several sequences keep the depth
    /// policy. Default `off`. Greedy text moves as with any depth change; --deterministic and
    /// --spec-fixed ignore it.
    #[arg(long, value_name = "on|off", default_value = "off", action = clap::ArgAction::Set,
        value_parser = clap::builder::BoolishValueParser::new())]
    pub spec_block_window: bool,
    /// Block drafters that state a chance for each draft (DFlash 2) without --spec-fixed: while
    /// several sequences decode, each drafts the whole block and the verify step takes, for all
    /// of them, the window with the most expected tokens per millisecond, from how often drafts
    /// stated about as sure were accepted and the measured steps of that many sequences by width
    /// (a change of width priced too). Without it their depth follows past steps only. One
    /// sequence: --spec-block-window. Batches whose draft passes run short
    /// (--spec-draft-short-block) keep their depth. Default `off`. Greedy text moves as with any
    /// depth change; --deterministic and --spec-fixed ignore it.
    #[arg(long, value_name = "on|off", default_value = "off", action = clap::ArgAction::Set,
        value_parser = clap::builder::BoolishValueParser::new())]
    pub spec_batch_window: bool,
    /// `--spec mtp` and block drafters without --spec-fixed: the most rows a verify step takes
    /// (each drafting sequence's token and its drafts). The depth policy drafts less at large
    /// batches to stay within it, and nothing once a row per sequence fills it. 0, the default:
    /// no cap. Try 63 on V100s with --spec-gate-cost-model off: from 64 rows ggml runs quantized
    /// matmuls as cuBLAS F16 GEMMs over F16 copies of the weights. Greedy text moves as with any
    /// depth change; --deterministic and --spec-fixed ignore it.
    #[arg(long, value_name = "ROWS")]
    pub spec_max_rows: Option<usize>,
    /// Minimum expected acceptance probability of the last draft, in (0, 1) (drafters other
    /// than `--spec mtp`, whose depth follows measured costs).
    #[arg(long, default_value_t = 0.5, value_parser = probability)]
    pub spec_p_floor: f32,
}

fn probability(value: &str) -> Result<f32, String> {
    let value = value.parse::<f32>().map_err(|e| e.to_string())?;
    if value > 0.0 && value < 1.0 {
        Ok(value)
    } else {
        Err("speculative probability floor must be in (0, 1)".into())
    }
}

#[cfg(test)]
mod tests;
