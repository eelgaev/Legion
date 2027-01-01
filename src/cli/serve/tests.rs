//! Command-line parsing of `legion serve`'s engine settings.

use super::super::{Cli, Command};
use super::*;

fn spec(argv: &[&str]) -> anyhow::Result<SpecConfig> {
    let argv = ["legion", "serve"].into_iter().chain(argv.iter().copied());
    match crate::cli::try_parse(argv).unwrap().command {
        Command::Serve(args) => args.engine.spec(),
        _ => unreachable!("the parser returned a command other than serve"),
    }
}

fn residency(argv: &[&str]) -> ResidencyConfig {
    let argv = ["legion", "serve"].into_iter().chain(argv.iter().copied());
    match crate::cli::try_parse(argv).unwrap().command {
        Command::Serve(args) => args.engine.model.residency(),
        _ => unreachable!("the parser returned a command other than serve"),
    }
}

#[test]
fn cpu_expert_share_flag() {
    // Not given: the load picks it from the run's GPUs (`CpuShareConfig::resolved`).
    let c = residency(&[]).cpu_share;
    assert!(c.unset);
    assert_eq!((c.share, c.auto), (0.0, false));
    assert!(!ResidencyConfig::default().cpu_share.unset);
    // An explicit off stays off.
    let c = residency(&["--cpu-expert-share", "0"]).cpu_share;
    assert!(!c.unset);
    assert_eq!((c.share, c.auto), (0.0, false));
    assert_eq!(c.resolved(1), c);
    let c = residency(&["--cpu-expert-share", "auto"]).cpu_share;
    assert!(!c.unset);
    assert_eq!((c.share, c.auto), (1.0, true));
    let c = residency(&["--cpu-expert-share", "0.5"]).cpu_share;
    assert_eq!((c.share, c.auto, c.unset), (0.5, false, false));
    for bad in ["-0.1", "1.5", "on"] {
        let argv = ["legion", "serve", "--cpu-expert-share", bad];
        assert!(crate::cli::try_parse(argv).is_err(), "{bad}");
    }
}

#[test]
fn expert_warm_refill_flag() {
    assert_eq!(residency(&[]).warm_refill, 2048);
    assert_eq!(ResidencyConfig::default().warm_refill, 0);
    assert_eq!(residency(&["--expert-warm-refill", "0"]).warm_refill, 0);
    assert_eq!(
        residency(&["--expert-warm-refill", "8192"]).warm_refill,
        8192
    );
    let argv = ["legion", "serve", "--expert-warm-refill", "-1"];
    assert!(crate::cli::try_parse(argv).is_err());
}

#[test]
fn expert_heat_pass_cap_flag() {
    assert_eq!(residency(&[]).heat_pass_cap, 0.0);
    assert_eq!(ResidencyConfig::default().heat_pass_cap, 0.0);
    let c = residency(&["--expert-heat-pass-cap", "1"]);
    assert_eq!(c.heat_pass_cap, 1.0);
    for bad in ["-1", "nan", "inf"] {
        let argv = ["legion", "serve", "--expert-heat-pass-cap", bad];
        assert!(crate::cli::try_parse(argv).is_err(), "{bad}");
    }
}

#[test]
fn expert_profile_split_only_flag() {
    assert!(!residency(&[]).profile_split_only);
    assert!(!ResidencyConfig::default().profile_split_only);
    let c = residency(&["--expert-profile", "p.bin", "--expert-profile-split-only"]);
    assert!(c.profile_split_only);
    assert_eq!(c.profile.as_deref(), Some(std::path::Path::new("p.bin")));
    // It needs a profile.
    let argv = ["legion", "serve", "--expert-profile-split-only"];
    assert!(crate::cli::try_parse(argv).is_err());
}

#[test]
fn expert_split_misses_flag() {
    assert_eq!(residency(&[]).split_misses, None);
    assert_eq!(ResidencyConfig::default().split_misses, None);
    let c = residency(&["--expert-split-misses", "m.json"]);
    assert_eq!(
        c.split_misses.as_deref(),
        Some(std::path::Path::new("m.json"))
    );
    // A profile sizes the layers itself.
    let argv = [
        "legion",
        "serve",
        "--expert-split-misses",
        "m.json",
        "--expert-profile",
        "p.bin",
    ];
    assert!(crate::cli::try_parse(argv).is_err());
}

#[test]
fn expert_swap_rule_flags() {
    let d = residency(&[]);
    assert_eq!(d.swaps, SwapRule::default());
    assert!(!d.swaps_given);
    assert_eq!(d.decay, ResidencyConfig::default().decay);
    // The default's own value given is still given (the load keeps it).
    assert!(residency(&["--expert-swaps", "24"]).swaps_given);
    // Values other than the defaults, so an unwired flag shows.
    let c = residency(&[
        "--expert-swaps",
        "5",
        "--expert-swap-margin",
        "3",
        "--expert-swap-ratio",
        "0.5",
        "--expert-heat-decay",
        "0.9",
    ]);
    assert_eq!(
        c.swaps,
        SwapRule {
            budget: 5,
            margin: 3.0,
            ratio: 0.5
        }
    );
    assert_eq!(c.decay, 0.9);
    assert!(c.margin_given && !d.margin_given);
    // Out-of-range values are refused, not clamped.
    for bad in [
        &["--expert-heat-decay", "nan"][..],
        &["--expert-heat-decay", "0"],
        &["--expert-heat-decay", "1.5"],
        &["--expert-swap-margin", "-1"],
        &["--expert-swap-ratio", "inf"],
    ] {
        let argv = ["legion", "serve"].into_iter().chain(bad.iter().copied());
        assert!(crate::cli::try_parse(argv).is_err(), "{bad:?}");
    }
    // The environment sets them too. Every parse in this process reads the variable, so no other
    // test may compare the ratio.
    // SAFETY: only this test writes LEGION_EXPERT_SWAP_RATIO.
    unsafe { std::env::set_var("LEGION_EXPERT_SWAP_RATIO", "0.75") };
    let e = residency(&[]);
    unsafe { std::env::remove_var("LEGION_EXPERT_SWAP_RATIO") };
    assert_eq!(e.swaps.ratio, 0.75);
}

#[test]
fn expert_swaps_device_flag() {
    // Default: no per-device budgets, --expert-swaps everywhere.
    assert!(residency(&[]).device_swaps.is_empty());
    assert_eq!(
        residency(&[]).device_swaps,
        ResidencyConfig::default().device_swaps
    );
    // The ratio given: another test sets its environment variable meanwhile.
    let c = residency(&[
        "--expert-swaps-device",
        "48,24",
        "--expert-swap-ratio",
        "0.5",
    ]);
    assert_eq!(c.device_swaps, vec![48, 24]);
    let rule = SwapRule {
        ratio: 0.5,
        ..SwapRule::default()
    };
    assert_eq!(c.swaps, rule);
    for bad in ["-1", "x", "1.5"] {
        let argv = ["legion", "serve", "--expert-swaps-device", bad];
        assert!(crate::cli::try_parse(argv).is_err(), "{bad}");
    }
}

#[test]
fn prefill_ring_flag() {
    // Default: the two buffers staging had before the flag.
    assert_eq!(residency(&[]).ring, 2);
    assert_eq!(residency(&[]).ring, ResidencyConfig::default().ring);
    assert_eq!(residency(&["--prefill-ring", "3"]).ring, 3);
    assert_eq!(residency(&["--prefill-ring", "8"]).ring, 8);
    // Out of range is refused, not clamped.
    for bad in ["0", "1", "9", "x"] {
        let argv = ["legion", "serve", "--prefill-ring", bad];
        assert!(crate::cli::try_parse(argv).is_err(), "{bad}");
    }
}

#[test]
fn prefill_staging_reuse_flag() {
    // Default: kept, as the library default.
    assert!(residency(&[]).stage_reuse);
    assert!(ResidencyConfig::default().stage_reuse);
    assert!(residency(&["--prefill-staging-reuse", "true"]).stage_reuse);
    assert!(!residency(&["--prefill-staging-reuse", "false"]).stage_reuse);
}

#[test]
fn prefill_keep_repack_flag() {
    // Default: prompts of 40K tokens and more (64K and 123K, not 32K), as the library default.
    assert_eq!(residency(&[]).lend_repack, 40960);
    assert_eq!(ResidencyConfig::default().lend_repack, 40960);
    assert_eq!(
        residency(&["--prefill-keep-repack", "100000"]).lend_repack,
        100000
    );
    assert_eq!(residency(&["--prefill-keep-repack", "0"]).lend_repack, 0);
}

#[test]
fn expert_cache_fill_prompt_room_flag() {
    // Default: on for V100s (an AC922), off elsewhere.
    let auto = residency(&[]);
    assert_eq!(auto.fill_prompt_room, None);
    assert!(auto.fills_prompt_room(true));
    assert!(!auto.fills_prompt_room(false));
    assert!(!ResidencyConfig::default().fills_prompt_room(false));
    let on = residency(&["--expert-cache-fill-prompt-room"]);
    assert_eq!(on.fill_prompt_room, Some(true));
    assert!(on.fills_prompt_room(false));
    let off = residency(&["--no-expert-cache-fill-prompt-room"]);
    assert_eq!(off.fill_prompt_room, Some(false));
    assert!(!off.fills_prompt_room(true));
    assert!(
        crate::cli::try_parse([
            "legion",
            "serve",
            "--expert-cache-fill-prompt-room",
            "--no-expert-cache-fill-prompt-room",
        ])
        .is_err()
    );
}

#[test]
fn prefill_stage_min_tokens_flag() {
    assert_eq!(
        residency(&[]).stage_min_tokens,
        ResidencyConfig::default().stage_min_tokens
    );
    assert_eq!(
        residency(&["--prefill-stage-min-tokens", "16"]).stage_min_tokens,
        16
    );
}

#[test]
fn prefill_peer_stage_flag() {
    assert!(!residency(&[]).stage_peer);
    assert!(residency(&["--prefill-peer-stage"]).stage_peer);
}

#[test]
fn expert_cache_reserve_flag() {
    // Default: the library's 1 GiB.
    assert_eq!(
        residency(&[]).cache_reserve,
        ResidencyConfig::default().cache_reserve
    );
    assert_eq!(residency(&[]).cache_reserve, 1 << 30);
    assert_eq!(
        residency(&["--expert-cache-reserve-mib", "512"]).cache_reserve,
        512 << 20
    );
}

#[test]
fn expert_cache_refit_follows_the_servers_warmup() {
    // No flag: `legion serve` refits (unless LEGION_DEBUG_REFIT=0, which tests do not set),
    // the model flags alone (`legion run`, no startup warmup) and the default do not.
    let argv = ["legion", "serve"];
    match crate::cli::try_parse(argv).unwrap().command {
        Command::Serve(args) => assert!(args.engine.residency().refit),
        _ => unreachable!("the parser returned a command other than serve"),
    }
    assert!(!residency(&[]).refit);
    assert!(!ResidencyConfig::default().refit);
    assert!(crate::cli::try_parse(["legion", "serve", "--expert-cache-refit"]).is_err());
}

#[test]
fn spec_flags() {
    assert!(!spec(&[]).unwrap().enabled());
    let c = spec(&["--spec", "ngram", "--spec-k", "6"]).unwrap();
    assert_eq!((c.kind, c.k), (SpecKind::Ngram, 6));
    assert!(c.enabled());
    // No --spec-k: 0, the model's default (the engine picks 2 for qwen4exp, 4 otherwise).
    assert_eq!(spec(&["--spec", "suffix"]).unwrap().k, 0);
    let c = spec(&["--spec", "eagle3", "--spec-draft", "e.gguf"]).unwrap();
    assert_eq!(c.draft, Some(PathBuf::from("e.gguf")));
    // MTP: the head in the model's GGUF, or in its own.
    assert!(spec(&["--spec", "mtp"]).is_ok());
    assert!(spec(&["--spec", "mtp", "--spec-draft", "mtp.gguf"]).is_ok());
    for bad in [
        &["--spec", "eagle3"][..],
        &["--spec", "ngram", "--spec-draft", "x.gguf"],
        &["--spec-draft", "x.gguf"],
        &["--spec", "ngram", "--spec-k", "0"],
    ] {
        assert!(spec(bad).is_err(), "{bad:?}");
    }
    assert!(
        crate::cli::try_parse(["legion", "serve", "--spec", "medusa"]).is_err(),
        "unknown drafter"
    );
}

#[test]
fn spec_mtp_ngram_flag() {
    assert_eq!(spec(&["--spec", "mtp"]).unwrap().mtp_ngram, 0);
    let c = spec(&["--spec", "mtp", "--spec-mtp-ngram", "8"]).unwrap();
    assert_eq!((c.kind, c.mtp_ngram, c.mtp_ngram_k), (SpecKind::Mtp, 8, 0));
    // The n-gram's own ceiling: up to 16, only with the n-gram.
    let c = spec(&[
        "--spec",
        "mtp",
        "--spec-k",
        "8",
        "--spec-mtp-ngram",
        "4",
        "--spec-mtp-ngram-k",
        "16",
    ])
    .unwrap();
    assert_eq!((c.k, c.ngram_k(), c.verify_k()), (8, 16, 16));
    let c = spec(&[
        "--spec",
        "mtp",
        "--spec-k",
        "8",
        "--spec-mtp-ngram",
        "4",
        "--spec-mtp-ngram-k",
        "2",
    ])
    .unwrap();
    assert_eq!((c.ngram_k(), c.verify_k()), (2, 8));
    assert!(spec(&["--spec", "mtp", "--spec-mtp-ngram-k", "16"]).is_err());
    let deep = ["legion", "serve", "--spec", "mtp", "--spec-mtp-ngram", "4"]
        .into_iter()
        .chain(["--spec-mtp-ngram-k", "17"]);
    assert!(crate::cli::try_parse(deep).is_err(), "at most 16");
    // MTP only: the other drafters, and no drafter, refuse it.
    for bad in [
        &["--spec-mtp-ngram", "8"][..],
        &["--spec", "ngram", "--spec-mtp-ngram", "8"],
    ] {
        assert!(spec(bad).is_err(), "{bad:?}");
    }
}

#[test]
fn mtp_window_flag() {
    let parse = |argv: &[&str]| {
        let argv = ["legion", "serve"].into_iter().chain(argv.iter().copied());
        match crate::cli::try_parse(argv).unwrap().command {
            Command::Serve(args) => args.engine.mtp_window,
            _ => unreachable!("the parser returned a command other than serve"),
        }
    };
    assert_eq!(parse(&[]), None);
    assert_eq!(parse(&["--mtp-window", "32768"]), Some(32768));
    assert_eq!(parse(&["--mtp-window", "0"]), Some(0));
    // Past i32 (the kernels' window parameter): refused, not truncated.
    for bad in ["4294967297", "3000000000", "-1"] {
        let argv = ["legion", "serve", "--mtp-window", bad];
        assert!(crate::cli::try_parse(argv).is_err(), "{bad}");
    }
}

#[test]
fn spec_draft_vocab_list_flag() {
    let parse = |argv: &[&str]| {
        let argv = ["legion", "serve"].into_iter().chain(argv.iter().copied());
        match crate::cli::try_parse(argv).unwrap().command {
            Command::Serve(args) => args.engine.spec_draft_vocab_list,
            _ => unreachable!("the parser returned a command other than serve"),
        }
    };
    assert_eq!(parse(&[]), None);
    assert_eq!(
        parse(&["--spec-draft-vocab-list", "builtin"]).as_deref(),
        Some("builtin")
    );
    assert_eq!(
        parse(&["--spec-draft-vocab-list", "list.txt"]).as_deref(),
        Some("list.txt")
    );
}

#[test]
fn spec_draft_vocab_conv_flag() {
    let parse = |argv: &[&str]| {
        let argv = ["legion", "serve"].into_iter().chain(argv.iter().copied());
        match crate::cli::try_parse(argv).map(|c| c.command) {
            Ok(Command::Serve(args)) => Some(args.engine.spec_draft_vocab_conv),
            Ok(_) => unreachable!("the parser returned a command other than serve"),
            Err(_) => None,
        }
    };
    assert_eq!(parse(&[]), Some(0));
    assert_eq!(parse(&["--spec-draft-vocab-conv", "off"]), Some(0));
    assert_eq!(parse(&["--spec-draft-vocab-conv", "on"]), Some(256));
    assert_eq!(parse(&["--spec-draft-vocab-conv", "256"]), Some(256));
    assert_eq!(parse(&["--spec-draft-vocab-conv", "maybe"]), None);
}

#[test]
fn spec_draft_head_type_flag() {
    let parse = |argv: &[&str]| {
        let argv = ["legion", "serve"].into_iter().chain(argv.iter().copied());
        match crate::cli::try_parse(argv).unwrap().command {
            Command::Serve(args) => args.engine.spec_draft_head_type,
            _ => unreachable!("the parser returned a command other than serve"),
        }
    };
    assert_eq!(parse(&[]), DraftHeadType::Auto);
    assert_eq!(
        parse(&["--spec-draft-head-type", "q8_0"]),
        DraftHeadType::Q8_0
    );
    assert_eq!(
        parse(&["--spec-draft-head-type", "model"]),
        DraftHeadType::Model
    );
    assert_eq!(
        parse(&["--spec-draft-head-type", "f16"]),
        DraftHeadType::F16
    );
    assert!(crate::cli::try_parse(["legion", "serve", "--spec-draft-head-type", "q4"]).is_err());
}

#[test]
fn spec_draft_weights_flag() {
    use legion::spec::DraftWeights;
    for kind in ["dflash", "dspark"] {
        let base = ["--spec", kind, "--spec-draft", "d"];
        assert_eq!(spec(&base).unwrap().draft_weights, DraftWeights::Model);
        let q8 = [&base[..], &["--spec-draft-weights", "q8_0"]].concat();
        assert_eq!(spec(&q8).unwrap().draft_weights, DraftWeights::Q8_0);
        let q4 = [&base[..], &["--spec-draft-weights", "q4"]].concat();
        assert_eq!(spec(&q4).unwrap().draft_weights, DraftWeights::Q4);
    }
    for other in [
        &[][..],
        &["--spec", "mtp"],
        &["--spec", "draft", "--spec-draft", "d"],
    ] {
        let argv = [other, &["--spec-draft-weights", "q8_0"]].concat();
        let e = spec(&argv).unwrap_err().to_string();
        assert!(e.contains("--spec-draft-weights needs"), "{e}");
    }
    assert!(crate::cli::try_parse(["legion", "serve", "--spec-draft-weights", "q4_k"]).is_err());
}

#[test]
fn spec_draft_taps_flag() {
    use legion::spec::DraftTaps;
    let base = ["--spec", "dflash", "--spec-draft", "d"];
    assert_eq!(spec(&base).unwrap().draft_taps, DraftTaps::Auto);
    for (v, want) in [
        ("next-block", DraftTaps::NextBlock),
        ("stream-mean", DraftTaps::StreamMean),
    ] {
        let argv = [&base[..], &["--spec-draft-taps", v]].concat();
        assert_eq!(spec(&argv).unwrap().draft_taps, want);
    }
    let e = spec(&["--spec", "mtp", "--spec-draft-taps", "stream-mean"]).unwrap_err();
    assert!(e.to_string().contains("--spec-draft-taps"), "{e}");
}

#[test]
fn spec_draft_lm_head_flag() {
    use legion::spec::DraftLmHead;
    let base = ["--spec", "dflash", "--spec-draft", "d"];
    assert_eq!(spec(&base).unwrap().draft_lm_head, DraftLmHead::Auto);
    let model = [&base[..], &["--spec-draft-lm-head", "model"]].concat();
    assert_eq!(spec(&model).unwrap().draft_lm_head, DraftLmHead::Model);
    // `model` and the default `auto` need no drafter.
    for v in ["model", "auto"] {
        assert!(spec(&["--spec-draft-lm-head", v]).is_ok(), "{v}");
    }
    let q4 = [&base[..], &["--spec-draft-lm-head", "q4"]].concat();
    assert_eq!(spec(&q4).unwrap().draft_lm_head, DraftLmHead::Q4);
    let mtp = ["--spec", "mtp", "--spec-draft-lm-head", "q4"];
    assert_eq!(spec(&mtp).unwrap().draft_lm_head, DraftLmHead::Q4);
    for other in [&[][..], &["--spec", "dspark", "--spec-draft", "d"]] {
        let argv = [other, &["--spec-draft-lm-head", "q4"]].concat();
        let e = spec(&argv).unwrap_err().to_string();
        assert!(e.contains("--spec-draft-lm-head needs"), "{e}");
    }
    assert!(crate::cli::try_parse(["legion", "serve", "--spec-draft-lm-head", "q8_0"]).is_err());
}

#[test]
fn spec_draft_batched_attn_flag() {
    let base = ["--spec", "dflash", "--spec-draft", "d"];
    assert!(!spec(&base).unwrap().draft_batched_attn);
    let on = [&base[..], &["--spec-draft-batched-attn"]].concat();
    assert!(spec(&on).unwrap().draft_batched_attn);
    for other in [&[][..], &["--spec", "dspark", "--spec-draft", "d"]] {
        let argv = [other, &["--spec-draft-batched-attn"]].concat();
        let e = spec(&argv).unwrap_err().to_string();
        assert!(e.contains("--spec-draft-batched-attn needs"), "{e}");
    }
}

fn serve_args(argv: &[&str]) -> Box<ServeArgs> {
    let argv = ["legion", "serve"].into_iter().chain(argv.iter().copied());
    match crate::cli::try_parse(argv).unwrap().command {
        Command::Serve(args) => args,
        _ => unreachable!("the parser returned a command other than serve"),
    }
}

#[test]
fn stop_on_reasoning_close_is_the_default() {
    assert!(serve_args(&[]).engine.stop_on_reasoning_close());
    assert!(
        serve_args(&["--stop-on-reasoning-close"])
            .engine
            .stop_on_reasoning_close()
    );
    assert!(
        !serve_args(&["--no-stop-on-reasoning-close"])
            .engine
            .stop_on_reasoning_close()
    );
    let argv = [
        "legion",
        "serve",
        "--stop-on-reasoning-close",
        "--no-stop-on-reasoning-close",
    ];
    assert!(crate::cli::try_parse(argv).is_err());
    // Only `legion serve` turns it on: the engine's defaults (`legion run`) keep it off.
    assert!(
        !legion::engine::lm::LmConfig::new("m", legion::engine::lm::DeviceChoice::Cpu)
            .stop_on_reasoning_close
    );
}

#[test]
fn keep_load_cache_flag() {
    assert!(!serve_args(&[]).engine.model.keep_load_cache);
    assert!(
        serve_args(&["--keep-load-cache"])
            .engine
            .model
            .keep_load_cache
    );
}

#[test]
fn numa_flag() {
    assert_eq!(serve_args(&[]).engine.numa, NumaMode::Auto);
    assert_eq!(serve_args(&["--numa", "off"]).engine.numa, NumaMode::Off);
    assert_eq!(
        serve_args(&["--numa", "8,0"]).engine.numa,
        NumaMode::Nodes(vec![0, 8])
    );
    let argv = ["legion", "serve", "--numa", "eight"];
    assert!(crate::cli::try_parse(argv).is_err());
    // The mock engine and the CPU bind nothing (no GPUs to follow).
    assert!(bind_numa(&mut serve_args(&[])).unwrap().is_none());
    let mut cpu = serve_args(&["--model", "m.gguf", "--device", "cpu", "--numa", "0"]);
    assert!(bind_numa(&mut cpu).unwrap().is_none());
}

#[test]
fn glm_parallel_decode_runs_without_cuda_graphs() {
    let mut args = serve_args(&[
        "--model",
        "m.gguf",
        "--device",
        "cpu",
        "--glm-parallel-decode",
    ]);
    assert!(bind_numa(&mut args).unwrap().is_none());
    assert!(std::env::var_os("GGML_CUDA_DISABLE_GRAPHS").is_some());
    assert!(std::env::var_os("CUDA_MODULE_LOADING").is_some());
}

#[test]
fn glm_mtp_overlap_flags() {
    assert_eq!(
        serve_args(&[]).engine.model.glm_mtp_overlap_seqs(),
        1,
        "on for one sequence by default (#725)"
    );
    assert_eq!(
        legion::engine::lm::LmConfig::new("m", legion::engine::lm::DeviceChoice::Cpu)
            .glm_mtp_overlap_seqs,
        1,
        "the engine's default is the flag's"
    );
    let off = serve_args(&["--glm-mtp-overlap-seqs", "0"]);
    assert_eq!(off.engine.model.glm_mtp_overlap_seqs(), 0);
    let args = serve_args(&["--glm-parallel-mtp", "--glm-mtp-overlap"]);
    assert!(args.engine.model.glm_parallel_mtp);
    assert_eq!(args.engine.model.glm_mtp_overlap_seqs(), usize::MAX);
}

#[test]
fn glm_pair_balance_flag() {
    assert!(
        !serve_args(&[]).engine.model.glm_pair_balance,
        "off by default"
    );
    assert!(
        !legion::engine::lm::LmConfig::new("m", legion::engine::lm::DeviceChoice::Cpu)
            .glm_pair_balance,
        "the engine's default is the flag's"
    );
    let on = serve_args(&["--glm-parallel-decode", "--glm-pair-balance"]);
    assert!(on.engine.model.glm_pair_balance);
}

#[test]
fn glm_prefetch_stats_flag() {
    assert!(
        !serve_args(&[]).engine.model.glm_prefetch_stats,
        "off by default"
    );
    assert!(
        !legion::engine::lm::LmConfig::new("m", legion::engine::lm::DeviceChoice::Cpu)
            .glm_prefetch_stats,
        "the engine's default is the flag's"
    );
    let on = serve_args(&["--glm-parallel-decode", "--glm-prefetch-stats"]);
    assert!(on.engine.model.glm_prefetch_stats);
}

#[test]
fn glm_cross_balance_flag() {
    assert!(
        !serve_args(&[]).engine.model.glm_cross_balance,
        "off by default"
    );
    assert!(
        !legion::engine::lm::LmConfig::new("m", legion::engine::lm::DeviceChoice::Cpu)
            .glm_cross_balance,
        "the engine's default is the flag's"
    );
    let on = serve_args(&["--glm-parallel-decode", "--glm-cross-balance"]);
    assert!(on.engine.model.glm_cross_balance);
    assert!(!on.engine.model.glm_pair_balance);
}

#[test]
fn glm_prefetch_flag() {
    assert_eq!(
        serve_args(&[]).engine.model.glm_prefetch,
        0,
        "off by default"
    );
    assert_eq!(
        legion::engine::lm::LmConfig::new("m", legion::engine::lm::DeviceChoice::Cpu).glm_prefetch,
        0,
        "the engine's default is the flag's"
    );
    let on = serve_args(&["--glm-parallel-decode", "--glm-prefetch", "4"]);
    assert_eq!(on.engine.model.glm_prefetch, 4);
}

#[test]
fn glm_pair_split_flag() {
    assert!(
        !serve_args(&[]).engine.model.glm_pair_split,
        "off by default"
    );
    assert!(
        !legion::engine::lm::LmConfig::new("m", legion::engine::lm::DeviceChoice::Cpu)
            .glm_pair_split,
        "the engine's default is the flag's"
    );
    let on = serve_args(&["--glm-parallel-decode", "--glm-pair-split"]);
    assert!(on.engine.model.glm_pair_split);
}

#[test]
fn tp_replicas_flag() {
    use legion::engine::replicas::ReplicaCount;
    let one = serve_args(&[]);
    assert_eq!(one.engine.model.tp_replicas, ReplicaCount::Fixed(1));
    assert_eq!(
        one.engine.model.replicas().unwrap(),
        1,
        "one copy by default"
    );
    let args = serve_args(&["--tp", "2", "--tp-replicas", "auto"]);
    assert_eq!(args.engine.model.tp_replicas, ReplicaCount::Auto);
    // Without --tp, `auto` is one copy; a count needs --tp.
    assert_eq!(
        serve_args(&["--tp-replicas", "auto"])
            .engine
            .model
            .replicas()
            .unwrap(),
        1
    );
    let err = serve_args(&["--tp-replicas", "2"]).engine.model.replicas();
    assert!(err.unwrap_err().to_string().contains("--tp 2"));
    assert!(crate::cli::try_parse(["legion", "serve", "--tp-replicas", "0"]).is_err());
    assert!(crate::cli::try_parse(["legion", "serve", "--tp-replicas", "many"]).is_err());
}

/// `--tp-replicas` refuses Qwen3.8-Flash-Next, not the smaller models of its architecture.
#[test]
fn flash_next_is_told_from_the_smaller_qwen4exp_models() {
    use legion::model::{core::Hparams, qwen4};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    qwen4::tiny::write_tp(&path, None, 3).unwrap();
    let args = serve_args(&["--model", path.to_str().unwrap()]);
    assert!(args.engine.model.is_arch(&["qwen4exp"]));
    assert!(!args.engine.model.is_flash_next());
    let gguf = legion::gguf::GgufFile::open(&path).unwrap();
    let mut hp = Hparams::from_gguf(&gguf).unwrap();
    (hp.n_expert, hp.n_embd) = (512, 2560);
    assert!(qwen4::is_flash_next(&hp));
}

#[test]
fn replica_node_needs_one_node() {
    assert_eq!(replica_node(&[Some(8), Some(8)]), Some(8));
    assert_eq!(replica_node(&[Some(0)]), Some(0));
    assert_eq!(replica_node(&[Some(0), Some(8)]), None);
    assert_eq!(replica_node(&[Some(0), None]), None);
    assert_eq!(replica_node(&[None, None]), None);
    assert_eq!(replica_node(&[]), None);
}

#[test]
fn pair_tp_flag() {
    assert!(!serve_args(&[]).engine.model.pair_tp, "off by default");
    let mut args = serve_args(&["--model", "m.gguf", "--device", "cpu", "--pair-tp"]);
    assert!(args.engine.model.pair_tp);
    assert!(bind_numa(&mut args).unwrap().is_none());
    assert!(std::env::var_os("GGML_CUDA_DISABLE_GRAPHS").is_some());
}

#[test]
fn deterministic_flag() {
    // Off: prefix caching and the adaptive depth as configured.
    let d = serve_args(&["--spec", "mtp"]);
    assert_eq!(d.engine.prefix_cache_states(), 8);
    assert!(!d.engine.spec().unwrap().fixed);
    // On: no prefix caching, the depth fixed.
    let on = serve_args(&["--spec", "mtp", "--deterministic"]);
    assert_eq!(on.engine.prefix_cache_states(), 0);
    assert!(on.engine.spec().unwrap().fixed);
    // Without drafts it still turns prefix caching off.
    assert_eq!(
        serve_args(&["--deterministic"])
            .engine
            .prefix_cache_states(),
        0
    );
    let check = |argv: &[&str]| {
        let a = serve_args(argv);
        let switches = a.engine.model.switches.switches();
        a.engine.check_deterministic(&switches)
    };
    // It would override a nonzero --prefix-cache-states: refused; 0 agrees with it.
    assert!(check(&["--deterministic", "--prefix-cache-states", "8"]).is_err());
    assert!(check(&["--deterministic", "--prefix-cache-states", "0"]).is_ok());
    assert!(check(&["--prefix-cache-states", "8"]).is_ok());
    // Expert matvec modes that make the output follow the expert cache are refused.
    for mode in ["1", "2"] {
        assert!(check(&["--deterministic", "--expert-mv-vram", mode]).is_err());
        assert!(check(&["--expert-mv-vram", mode]).is_ok());
    }
    // The settings it agrees with are fine.
    assert!(check(&["--deterministic", "--expert-mv-vram", "0"]).is_ok());
    let ok = serve_args(&["--deterministic", "--spec", "mtp", "--spec-fixed"]);
    assert!(ok.engine.spec().unwrap().fixed);
}

#[test]
fn deterministic_takes_the_conv_tier_without_prefill_even() {
    let check = |argv: &[&str]| {
        let a = serve_args(argv);
        let switches = a.engine.model.switches.switches();
        a.engine.check_deterministic(&switches)
    };
    // The pair runs: revives stay exact (docs/conv-tier.md).
    assert!(check(&["--deterministic", "--conv-disk", "d"]).is_ok());
    // --prefill-even's equal steps leave no exact revive point: refused, naming the flag...
    let e = check(&["--deterministic", "--conv-disk", "d", "--prefill-even"]).unwrap_err();
    assert!(e.to_string().contains("--prefill-even"), "{e}");
    // ...but not for a dump-only tier, nor without --deterministic.
    let dump_only = [
        "--deterministic",
        "--conv-disk",
        "d",
        "--conv-disk-no-restore",
    ];
    assert!(check(&[&dump_only[..], &["--prefill-even"]].concat()).is_ok());
    assert!(check(&["--conv-disk", "d", "--prefill-even"]).is_ok());
}

#[test]
fn deterministic_drafts_the_whole_fixed_depth() {
    // #1261: the MTP head's confidence floor is 0 under --deterministic, so the verify steps'
    // drafts do not follow the draft head; 0.5 without it; a given --spec-p-min wins.
    let p_min = |argv: &[&str]| serve_args(argv).engine.spec().unwrap().p_min;
    assert_eq!(p_min(&["--spec", "mtp"]), 0.5);
    assert_eq!(p_min(&["--spec", "mtp", "--spec-fixed"]), 0.5);
    assert_eq!(p_min(&["--spec", "mtp", "--deterministic"]), 0.0);
    let given = ["--spec", "mtp", "--deterministic", "--spec-p-min", "0.3"];
    assert_eq!(p_min(&given), 0.3);
    assert_eq!(p_min(&["--spec", "mtp", "--spec-p-min", "0.6"]), 0.6);
}

#[test]
fn deterministic_rejects_shared_draft_rng_qsa_and_slo_settings_only() {
    use clap::{CommandFactory, FromArgMatches};

    let check = |argv: &[&str]| {
        crate::cli::on_big_stack(|| {
            let command = Cli::command().mut_subcommand("serve", |c| {
                c.mut_arg("spec_draft_temperature", |a| a.env(None::<&str>))
            });
            let matches = command
                .try_get_matches_from(["legion", "serve"].into_iter().chain(argv.iter().copied()))
                .unwrap();
            let Command::Serve(a) = Cli::from_arg_matches(&matches).unwrap().command else {
                unreachable!()
            };
            a.engine
                .check_deterministic(&a.engine.model.served_switches())
        })
    };
    for args in [
        vec!["--spec-draft-temperature", "0.75"],
        vec!["--spec-draft-temperature", "inf"],
        vec!["--qsa-topk-ggml"],
        vec!["--itl-target", "50"],
        vec!["--ttft-target", "500"],
        vec!["--decode-floor", "10"],
        vec!["--itl-target", "50", "--ttft-target", "500"],
    ] {
        assert!(check(&args).is_ok(), "ordinary serving: {args:?}");
        let on = [vec!["--deterministic"], args.clone()].concat();
        let error = check(&on).unwrap_err().to_string();
        assert!(error.contains("--deterministic"), "{error}");
        assert!(error.contains(args[0]), "{error}");
        // Turning off gathering does not bypass any contract guard.
        assert!(check(&[on, vec!["--deterministic-gather-ms", "0"]].concat()).is_err());
    }
    assert!(check(&["--deterministic"]).is_ok());
    assert!(check(&["--deterministic", "--spec-draft-temperature", "0"]).is_ok());
}

#[test]
fn deterministic_reaches_the_expert_cache() {
    // #1165: the residency settings carry --deterministic; off without it.
    assert!(!serve_args(&[]).engine.residency().deterministic);
    let on = serve_args(&["--deterministic"]).engine.residency();
    assert!(on.deterministic);
    // The model's own residency flags are kept beside it.
    let c = serve_args(&["--deterministic", "--expert-heat-pass-cap", "1"])
        .engine
        .residency();
    assert!(c.deterministic);
    assert_eq!(c.heat_pass_cap, 1.0);
}

/// A cache of a given size holds an NVFP4 model's experts; without a size the flag decides.
#[test]
fn a_given_cache_size_takes_nvfp4_experts() {
    let cached = |argv: &[&str]| residency(argv).nvfp4_cache;
    assert!(cached(&["--experts", "cache", "--expert-cache-gib", "8"]));
    assert!(cached(&["--nvfp4-cache"]));
    assert!(!cached(&["--experts", "cache"]));
    assert!(!cached(&["--expert-cache-gib", "0"]));
    // Long prompts stage on such a cache; next to --nvfp4-cache only when asked for.
    let staged = |argv: &[&str]| residency(argv).nvfp4_stage;
    assert!(staged(&["--expert-cache-gib", "8"]));
    assert!(!staged(&["--nvfp4-cache", "--expert-cache-gib", "8"]));
    assert!(staged(&["--nvfp4-cache", "--nvfp4-stage"]));
    assert!(!staged(&["--expert-cache-gib", "0"]));
    assert!(!staged(&["--experts", "cache"]));
}

#[test]
fn deterministic_gather_flag() {
    // Off without --deterministic: requests are admitted as they arrive.
    assert_eq!(serve_args(&[]).engine.deterministic_gather(), None);
    // On with it: waves gathered over 200 ms by default.
    assert_eq!(
        serve_args(&["--deterministic"])
            .engine
            .deterministic_gather(),
        Some(Duration::from_millis(200))
    );
    assert_eq!(
        serve_args(&["--deterministic", "--deterministic-gather-ms", "20"])
            .engine
            .deterministic_gather(),
        Some(Duration::from_millis(20))
    );
    // 0 turns the waves off.
    assert_eq!(
        serve_args(&["--deterministic", "--deterministic-gather-ms", "0"])
            .engine
            .deterministic_gather(),
        None
    );
    // It needs --deterministic.
    assert!(crate::cli::try_parse(["legion", "serve", "--deterministic-gather-ms", "20"]).is_err());
}

#[test]
fn admit_gather_flag() {
    // Off by default: requests are admitted as they arrive.
    assert_eq!(serve_args(&[]).engine.admit_gather(), None);
    assert_eq!(
        serve_args(&["--admit-gather-ms", "5"])
            .engine
            .admit_gather(),
        Some(Duration::from_millis(5))
    );
    assert_eq!(
        serve_args(&["--admit-gather-ms", "0"])
            .engine
            .admit_gather(),
        None
    );
    // --deterministic gathers its waves itself.
    assert!(
        crate::cli::try_parse([
            "legion",
            "serve",
            "--deterministic",
            "--admit-gather-ms",
            "5"
        ])
        .is_err()
    );
}

#[test]
fn registry_flags() {
    // Off by default.
    let r = serve_args(&[]).server.config().unwrap().registry;
    assert!(r.proxies.is_empty());
    assert_eq!(r.host, None);
    assert_eq!(r.interval, Duration::from_secs(300));
    let a = serve_args(&[
        "--registry-api",
        "http://192.0.2.1:8080",
        "--registry-api",
        "https://proxy.example/register",
        "--registry-host",
        "192.0.2.9",
        "--registry-interval",
        "60",
        "--api-key",
        "k",
    ]);
    let c = a.server.config().unwrap();
    let urls: Vec<&str> = c.registry.proxies.iter().map(|u| u.as_str()).collect();
    assert_eq!(
        urls,
        [
            "http://192.0.2.1:8080/register",
            "https://proxy.example/register"
        ]
    );
    assert_eq!(c.registry.host, Some("192.0.2.9".parse().unwrap()));
    assert_eq!(c.registry.interval, Duration::from_secs(60));
    for bad in [
        &["--registry-api", "192.0.2.1:8080"][..],
        &["--registry-host", "192.0.2.9"],
        &[
            "--registry-api",
            "http://192.0.2.1",
            "--registry-host",
            "proxy.example",
        ],
        &[
            "--registry-api",
            "http://192.0.2.1",
            "--registry-interval",
            "0",
        ],
    ] {
        let argv = ["legion", "serve"].into_iter().chain(bad.iter().copied());
        assert!(crate::cli::try_parse(argv).is_err(), "{bad:?}");
    }
}

#[test]
fn stage_graphs_flag() {
    // On by default (#849), and `--stage-graphs` only states it.
    for flags in [&[][..], &["--stage-graphs"]] {
        let argv: Vec<&str> = ["--model", "m.gguf", "--device", "cpu"]
            .into_iter()
            .chain(flags.iter().copied())
            .collect();
        let mut args = serve_args(&argv);
        assert!(args.engine.model.stage_graphs(), "{flags:?}");
        assert_eq!(
            args.engine.model.served_switches().stage_graphs,
            Some(true),
            "{flags:?}"
        );
        // ggml's own CUDA graphs go off for them.
        assert!(bind_numa(&mut args).unwrap().is_none());
        assert!(std::env::var_os("GGML_CUDA_DISABLE_GRAPHS").is_some());
    }
    assert!(serve_args(&[]).engine.model.stage_graphs());
    // `--no-stage-graphs` turns them off: the switch keeps the built-in default (off), and the
    // other switches are untouched.
    let off = serve_args(&["--model", "m.gguf", "--no-stage-graphs", "--hc-fuse"]);
    assert!(!off.engine.model.stage_graphs());
    let s = off.engine.model.served_switches();
    assert_eq!(s.stage_graphs, None);
    assert_eq!(s.hc_fuse, Some(true));
    let argv = ["legion", "serve", "--stage-graphs", "--no-stage-graphs"];
    assert!(crate::cli::try_parse(argv).is_err(), "the two conflict");
    // Not with tensor parallelism or the spinning exchanges, given or not.
    for extra in [
        &["--pair-tp"][..],
        &["--glm-parallel-decode"],
        &["--tp", "2"],
    ] {
        for given in [&[][..], &["--stage-graphs"]] {
            let argv: Vec<&str> = ["--model", "m.gguf"]
                .into_iter()
                .chain(extra.iter().copied())
                .chain(given.iter().copied())
                .collect();
            let a = serve_args(&argv);
            assert!(!a.engine.model.stage_graphs(), "{argv:?}");
            assert_eq!(a.engine.model.served_switches().stage_graphs, None);
        }
    }
}

#[test]
fn prefix_cache_drop_flag() {
    use legion::engine::saved_states::DropRule;
    assert_eq!(serve_args(&[]).engine.prefix_cache_drop, DropRule::Cost);
    let a = serve_args(&["--prefix-cache-drop", "age"]);
    assert_eq!(a.engine.prefix_cache_drop, DropRule::Age);
}

#[test]
fn prefix_cache_interval_flag() {
    assert_eq!(serve_args(&[]).engine.prefix_cache_interval, 0);
    let a = serve_args(&["--prefix-cache-interval", "2048"]);
    assert_eq!(a.engine.prefix_cache_interval, 2048);
}

#[test]
fn tokenizer_cache_flag() {
    assert_eq!(serve_args(&[]).engine.tokenizer_cache_mib, 64);
    let a = serve_args(&["--tokenizer-cache-mib", "0"]);
    assert_eq!(a.engine.tokenizer_cache_mib, 0);
}

#[test]
fn prefix_debug_flags_default_off() {
    let a = serve_args(&[]);
    assert!(!a.engine.prefix_capture_cut && !a.engine.prefix_state_digests);
    let a = serve_args(&["--prefix-capture-cut", "--prefix-state-digests"]);
    assert!(a.engine.prefix_capture_cut && a.engine.prefix_state_digests);
}

#[test]
fn byte_size_parses_units() {
    let mib = 1usize << 20;
    let gib = 1usize << 30;
    for (s, want) in [
        ("128M", 128 * mib),
        ("512M", 512 * mib),
        ("1G", gib),
        ("3G", 3 * gib),
        ("2147483648", 2 * gib),
        ("0", 0),
        ("512MiB", 512 * mib),
        ("1GiB", gib),
        ("1gib", gib),
        ("256mb", 256 * mib),
        ("64k", 64 << 10),
        ("1T", 1 << 40),
        ("1.5G", 3 * gib / 2),
        ("0.5GiB", 512 * mib),
        ("100B", 100),
        (" 1G ", gib),
        ("1 G", gib),
    ] {
        assert_eq!(byte_size(s), Ok(want), "{s}");
    }
    for bad in [
        "", "G", "-1G", "1X", "1GG", "1.2.3G", "abc", ".", "1e9", "nan", "inf",
    ] {
        assert!(byte_size(bad).is_err(), "{bad:?}");
    }
    assert!(byte_size("99999999999999999999").is_err());
    assert!(byte_size("20000000000T").is_err());
}

#[test]
fn compute_headroom_flag() {
    let parse = |argv: &[&str]| {
        let argv = ["legion", "serve"].into_iter().chain(argv.iter().copied());
        crate::cli::try_parse(argv).map(|c| match c.command {
            Command::Serve(args) => (args.engine.compute_headroom, args.engine.keep_vram_free),
            _ => unreachable!("the parser returned a command other than serve"),
        })
    };
    // Not given: the engine's 2 GiB and no reserve.
    assert_eq!(parse(&[]).unwrap(), (None, None));
    for (s, want) in [
        ("auto", HeadroomArg::Auto),
        ("AUTO", HeadroomArg::Auto),
        ("128M", HeadroomArg::Bytes(128 << 20)),
        ("1G", HeadroomArg::Bytes(1 << 30)),
        ("1GiB", HeadroomArg::Bytes(1 << 30)),
        ("536870912", HeadroomArg::Bytes(512 << 20)),
    ] {
        assert_eq!(
            parse(&["--compute-headroom", s]).unwrap().0,
            Some(want),
            "{s}"
        );
    }
    assert!(parse(&["--compute-headroom", "lots"]).is_err());
    assert!(parse(&["--compute-headroom", "autox"]).is_err());
    assert_eq!(
        parse(&["--compute-headroom", "auto", "--keep-vram-free", "1G"]).unwrap(),
        (Some(HeadroomArg::Auto), Some(1 << 30))
    );
    assert_eq!(
        parse(&["--keep-vram-free", "512MiB"]).unwrap().1,
        Some(512 << 20)
    );
    assert!(parse(&["--keep-vram-free", "auto"]).is_err());
    // Absurd sizes are refused, naming the flag.
    for flag in ["--keep-vram-free", "--compute-headroom"] {
        assert!(parse(&[flag, "1T"]).is_ok(), "{flag}");
        let e = parse(&[flag, "18446744073709551615"])
            .unwrap_err()
            .to_string();
        assert!(e.contains(flag), "{e}");
        assert!(parse(&[flag, "2T"]).is_err(), "{flag}");
    }
    assert_eq!(vram_size("1T"), Ok(1 << 40));
    assert!(vram_size("1025G").is_err());
}

#[test]
fn uma_free_gib_flag() {
    let parse = |argv: &[&str]| {
        let argv = ["legion", "serve"].into_iter().chain(argv.iter().copied());
        crate::cli::try_parse(argv).map(|c| match c.command {
            Command::Serve(args) => args.engine.uma_free_gib,
            _ => unreachable!("the parser returned a command other than serve"),
        })
    };
    // The default is the engine's 16 GiB.
    let d = parse(&[]).unwrap();
    assert_eq!(uma_free_bytes(d), legion::engine::lm::UMA_HEADROOM);
    assert_eq!(
        uma_free_bytes(parse(&["--uma-free-gib", "8"]).unwrap()),
        8 << 30
    );
    assert_eq!(
        uma_free_bytes(parse(&["--uma-free-gib", "0.5"]).unwrap()),
        512 << 20
    );
    for bad in ["-1", "nan", "inf"] {
        assert!(parse(&["--uma-free-gib", bad]).is_err(), "{bad}");
    }
}

fn ngram(argv: &[&str]) -> anyhow::Result<lookup_table::TableOptions> {
    let argv = ["legion", "serve"].into_iter().chain(argv.iter().copied());
    match crate::cli::try_parse(argv).unwrap().command {
        Command::Serve(args) => args.engine.model.ngram_options(),
        _ => unreachable!("the parser returned a command other than serve"),
    }
}

/// `--ngram-ram` (#1209): auto by default, sizes in binary units, `--ngram-ram-gib N` as
/// `--ngram-ram NG`, and the pairs with `--ngram-io` that contradict themselves refused.
#[test]
fn ngram_ram_flag() {
    let gib = 1u64 << 30;
    let o = ngram(&[]).unwrap();
    assert_eq!(
        (o.io, o.ram, o.ram_cache_bytes),
        (TableIo::Auto, RamBudget::Auto, None)
    );
    assert_eq!(
        ngram(&["--ngram-ram", "8G"]).unwrap().ram,
        RamBudget::Bytes(8 * gib)
    );
    assert_eq!(
        ngram(&["--ngram-ram", "512M"]).unwrap().ram,
        RamBudget::Bytes(512 << 20)
    );
    assert_eq!(
        ngram(&["--ngram-ram", "1.5"]).unwrap().ram,
        RamBudget::Bytes(3 * gib / 2)
    );
    assert_eq!(
        ngram(&["--ngram-ram", "30%"]).unwrap().ram,
        RamBudget::Percent(30.0)
    );
    assert_eq!(ngram(&["--ngram-ram", "all"]).unwrap().ram, RamBudget::All);
    // The old spelling, in GiB.
    let old = ngram(&["--ngram-ram-gib", "2"]).unwrap();
    assert_eq!(
        (old.ram, old.ram_cache_bytes),
        (RamBudget::Bytes(2 * gib), None)
    );
    assert_eq!(
        ngram(&["--ngram-ram-gib", "0.5"]).unwrap().ram,
        RamBudget::Bytes(gib / 2)
    );
    // A size with direct, all with ram.
    let d = ngram(&["--ngram-io", "direct", "--ngram-ram", "2G"]).unwrap();
    assert_eq!((d.io, d.ram), (TableIo::Direct, RamBudget::Bytes(2 * gib)));
    let r = ngram(&["--ngram-io", "ram", "--ngram-ram", "all"]).unwrap();
    assert_eq!((r.io, r.ram), (TableIo::Ram, RamBudget::All));
    // Contradictions.
    for bad in [
        &["--ngram-io", "mmap", "--ngram-ram", "2G"][..],
        &["--ngram-io", "mmap", "--ngram-ram", "all"],
        &["--ngram-io", "direct", "--ngram-ram", "all"],
        &["--ngram-ram", "2G", "--ngram-ram-gib", "2"],
        &["--ngram-ram-gib", "0"],
    ] {
        assert!(ngram(bad).is_err(), "{bad:?}");
    }
    // Not sizes.
    for bad in ["0", "0G", "-1G", "0%", "101%", "8X", "lots"] {
        let argv = ["legion", "serve", "--ngram-ram", bad];
        assert!(crate::cli::try_parse(argv).is_err(), "{bad}");
    }
}

#[test]
fn tu_attn_ffma_flag() {
    let model = |argv: &[&str]| {
        let argv = ["legion", "serve"].into_iter().chain(argv.iter().copied());
        match crate::cli::try_parse(argv).unwrap().command {
            Command::Serve(args) => args.engine.model.tu_attn_ffma,
            _ => unreachable!("the parser returned a command other than serve"),
        }
    };
    assert!(!model(&[]));
    assert!(model(&["--tu-attn-ffma"]));
    assert!(
        !legion::engine::lm::LmConfig::new("m", legion::engine::lm::DeviceChoice::Cpu).tu_attn_ffma
    );
}

#[test]
fn paged_quant_decode_flag() {
    let model = |argv: &[&str]| {
        let argv = ["legion", "serve"].into_iter().chain(argv.iter().copied());
        match crate::cli::try_parse(argv).unwrap().command {
            Command::Serve(args) => args.engine.model.paged_quant_decode,
            _ => unreachable!("the parser returned a command other than serve"),
        }
    };
    assert!(!model(&[]));
    assert!(model(&["--paged-quant-decode"]));
    assert!(
        !legion::engine::lm::LmConfig::new("m", legion::engine::lm::DeviceChoice::Cpu)
            .paged_quant_decode
    );
}

#[test]
fn paged_quant_prefill_flag() {
    let model = |argv: &[&str]| {
        let argv = ["legion", "serve"].into_iter().chain(argv.iter().copied());
        match crate::cli::try_parse(argv).unwrap().command {
            Command::Serve(args) => args.engine.model.paged_quant_prefill,
            _ => unreachable!("the parser returned a command other than serve"),
        }
    };
    assert!(!model(&[]));
    assert!(model(&["--paged-quant-prefill"]));
    assert!(
        !legion::engine::lm::LmConfig::new("m", legion::engine::lm::DeviceChoice::Cpu)
            .paged_quant_prefill
    );
}

#[test]
fn auto_recover_memory_flag() {
    use std::time::Duration;
    let parse = |argv: &[&str]| {
        let argv = ["legion", "serve"].into_iter().chain(argv.iter().copied());
        crate::cli::try_parse(argv).map(|c| match c.command {
            Command::Serve(args) => args.engine.auto_recover_memory,
            _ => unreachable!("the parser returned a command other than serve"),
        })
    };
    // Off by default.
    assert_eq!(parse(&[]).unwrap(), None);
    for (s, want) in [
        ("30s", Duration::from_secs(30)),
        ("2m", Duration::from_secs(120)),
        ("500ms", Duration::from_millis(500)),
        ("1.5m", Duration::from_secs(90)),
        ("45", Duration::from_secs(45)),
        ("1h", Duration::from_secs(3600)),
        (" 10 S ", Duration::from_secs(10)),
    ] {
        assert_eq!(
            parse(&["--auto-recover-memory", s]).unwrap(),
            Some(want),
            "{s}"
        );
    }
    // With `=`: clap takes a separate `-1s` for a flag of its own.
    for bad in [
        "", "0", "0s", "-1s", "abc", "1x", "1.2.3s", "nan", "2d", "25h",
    ] {
        let e = parse(&[&format!("--auto-recover-memory={bad}")]);
        assert!(e.is_err(), "{bad:?}");
        assert!(
            e.unwrap_err().to_string().contains("--auto-recover-memory"),
            "{bad:?}"
        );
    }
}

#[test]
fn admin_keys_are_repeatable_and_empty_ones_dropped() {
    // #1406: --admin-key is its own list, apart from --api-key.
    let c = serve_args(&["--admin-key", "a1", "--admin-key", "a2", "--api-key", "k"])
        .server
        .config()
        .unwrap();
    assert_eq!(c.admin_keys, ["a1", "a2"]);
    assert_eq!(c.api_keys, ["k"]);
    // An empty key (an empty LEGION_ADMIN_KEY) sets none.
    let c = serve_args(&["--admin-key", ""]).server.config().unwrap();
    assert!(c.admin_keys.is_empty());
}

/// `--fp8-all` is the six FP8 flags in one (#1467), and not to be mixed with the ones it rules out.
#[test]
fn fp8_all_is_the_whole_set() {
    let all = serve_args(&["--fp8-all"]);
    let m = &all.engine.model;
    assert_eq!(m.fp8_copies(), [true; 4]);
    let s = m.flag_switches();
    assert_eq!((s.fp8_sliced_k, s.hc_fp8_mma), (Some(true), Some(3)));
    let one = serve_args(&["--dense-fp8", "--hc-fp8"]);
    let m = &one.engine.model;
    assert_eq!(m.fp8_copies(), [true, false, false, true]);
    let s = m.flag_switches();
    assert_eq!((s.fp8_sliced_k, s.hc_fp8_mma), (None, None));
    let own = serve_args(&["--fp8-all", "--hc-fp8-mma=5"]);
    assert_eq!(own.engine.model.flag_switches().hc_fp8_mma, Some(5));
}

/// `--head-fp8` and `--hc-fp8` each work without `--dense-fp8` (#1467).
#[test]
fn head_and_mixer_copies_do_not_need_the_dense_ones() {
    for (flags, copies) in [
        (&["--head-fp8"][..], [false, false, true, false]),
        (&["--hc-fp8"][..], [false, false, false, true]),
        (&["--head-fp8", "--hc-fp8"][..], [false, false, true, true]),
    ] {
        assert_eq!(serve_args(flags).engine.model.fp8_copies(), copies);
    }
}

/// What a flag's text says when it moves the output, in lower case.
const MOVES_OUTPUT: [&str; 35] = [
    "tied exactly at the threshold",
    "moves the generated text",
    "moves the decoded text",
    "moves the greedy",
    "moves the output",
    "moves the logits",
    "moves output",
    "moves greedy",
    "move the output",
    "move the greedy",
    "move the text",
    "move output",
    "move greedy",
    "output moves",
    "outputs move",
    "text moves",
    "output can move",
    "outputs can move",
    "output may move",
    "text can move",
    "text may move",
    "text can differ",
    "text differs",
    "output can differ",
    "outputs can differ",
    "changes the output",
    "changes output",
    "changes greedy",
    "change the output",
    "change greedy",
    "changes the rounding",
    "changes the attention output",
    "not byte-identical",
    "can shift",
    "may shift",
];

/// #1488: images take their GPU memory only while they are read unless asked otherwise.
#[test]
fn mmproj_mode_parses_and_defaults_to_swap() {
    use legion::vision::hold::MmprojMode;

    let mode = |args: &[&str]| serve_args(args).engine.model.mmproj_mode;
    assert_eq!(mode(&[]), MmprojMode::Swap);
    for (name, want) in [
        ("swap", MmprojMode::Swap),
        ("ram", MmprojMode::Ram),
        ("cpu", MmprojMode::Cpu),
        ("vram", MmprojMode::Vram),
    ] {
        assert_eq!(mode(&["--mmproj-mode", name]), want);
        assert_eq!(want.name(), name);
    }
}

/// Every flag that `docs/serving.md` or `--help` says moves the output is compared between the
/// ranks of a model over machines, or listed with the reason it need not be (#1484).
#[test]
fn output_moving_flags_are_compared_between_ranks_or_say_why_not() {
    use legion::engine::lm::rank_settings::{COMPARED, FREE};

    let moves = |text: &str| {
        let text = text.replace("**", "").to_lowercase();
        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        MOVES_OUTPUT.iter().any(|p| text.contains(p))
    };
    let mut flags = Vec::new();
    let mut moving = std::collections::BTreeSet::new();
    crate::cli::on_big_stack(|| {
        let cli = crate::cli::command();
        for arg in cli.find_subcommand("serve").unwrap().get_arguments() {
            let Some(long) = arg.get_long() else { continue };
            let help = arg.get_long_help().or(arg.get_help());
            if help.is_some_and(|h| moves(&h.to_string())) {
                moving.insert(format!("--{long}"));
            }
            flags.push(format!("--{long}"));
        }
    });
    let docs = include_str!("../../../docs/serving.md");
    let rows = docs.lines().filter_map(|l| l.strip_prefix("| `--"));
    for row in rows.filter(|r| moves(r)) {
        let end = row.find(|c: char| !(c.is_ascii_alphanumeric() || c == '-'));
        moving.insert(format!("--{}", &row[..end.unwrap()]));
    }
    // The texts are found at all, in both places.
    for flag in ["--hc-fp8-mma", "--legion-router", "--qsa-attn-chain"] {
        assert!(moving.contains(flag), "{flag}");
    }

    let compared: Vec<&str> = COMPARED
        .iter()
        .flat_map(|l| l.iter())
        .map(|c| c.0)
        .collect();
    let free: Vec<&str> = FREE.iter().map(|f| f.0).collect();
    let missing: Vec<_> = (moving.iter())
        .filter(|f| !compared.contains(&f.as_str()) && !free.contains(&f.as_str()))
        .collect();
    assert!(
        missing.is_empty(),
        "{missing:?} move the output: add each to COMPARED in src/engine/lm/rank_settings.rs, or \
         to FREE with the reason why two ranks may differ in it"
    );
    let listed = || compared.iter().chain(&free);
    for flag in listed() {
        assert!(
            flags.iter().any(|f| f == flag),
            "{flag} is no flag of serve"
        );
        assert_eq!(listed().filter(|f| *f == flag).count(), 1, "{flag} twice");
    }
    assert!(FREE.iter().all(|f| !f.1.is_empty()));
}

fn redacted(argv: &[&str]) -> Vec<String> {
    redact_args(argv.iter().map(|s| s.to_string()))
}

#[test]
fn the_launch_line_redacts_secret_values_in_both_forms() {
    let got = redacted(&[
        "--model",
        "qwen.gguf",
        "--api-key",
        "sk-secret-value",
        "--admin-key=adm1n",
        "--hf-token",
        "hf_abc",
        "--tp",
        "2",
        "--api-keys-off",
    ]);
    assert_eq!(
        got,
        [
            "--model",
            "qwen.gguf",
            "--api-key",
            "***",
            "--admin-key=***",
            "--hf-token",
            "***",
            "--tp",
            "2",
            "--api-keys-off",
        ]
    );
}

#[test]
fn a_sensitive_flag_at_the_end_redacts_nothing() {
    assert_eq!(redacted(&["--admin-key"]), ["--admin-key"]);
}

/// A production command line has `--max-batch-tokens 4096` and friends. A flag whose name
/// only *contains* `token` keeps its value: those sizes are the reason the line is read.
#[test]
fn token_count_flags_keep_their_values() {
    let got = redacted(&[
        "--max-batch-tokens",
        "4096",
        "--kv-host-tokens",
        "1310720",
        "--default-max-tokens=32768",
        "--hf_token",
        "hf_abc",
    ]);
    assert_eq!(
        got,
        [
            "--max-batch-tokens",
            "4096",
            "--kv-host-tokens",
            "1310720",
            "--default-max-tokens=32768",
            "--hf_token",
            "***",
        ]
    );
}

/// `--registry-api` takes a URL, and a URL can carry its credential in the authority, where a
/// flag-name rule cannot reach it. The host and path stay: they are what the line is read for.
#[test]
fn a_url_value_loses_its_credentials_and_keeps_its_route() {
    let got = redacted(&[
        "--registry-api",
        "https://ops:sup3rtok@proxy.internal:8443/register?keep=1",
        "--registry-api=https://user:pw@other/register",
        "--registry-api=https://user:pw@other/register?keep=1",
        "--model",
        "https://cdn.example/qwen.gguf",
    ]);
    assert_eq!(
        got,
        [
            "--registry-api",
            "https://***@proxy.internal:8443/register?keep=1",
            "--registry-api=https://***@other/register",
            "--registry-api=https://***@other/register?keep=1",
            "--model",
            "https://cdn.example/qwen.gguf",
        ]
    );
}

/// The credential is stripped where the URL says the authority is, not where a `://` scan finds
/// it: a value whose slashes are collapsed or missing still carries `user:tok@`, and both spellings
/// of a flag have to be swept, because `--flag=URL` as a whole is not a URL.
#[test]
fn a_url_credential_survives_odd_slashes_and_the_equals_form() {
    for value in [
        "http://ops:SECRET@proxy.internal/register",
        "http:////ops:SECRET@proxy.internal/register",
        "http:ops:SECRET@proxy.internal/register",
    ] {
        let joined = format!("--registry-api={value}");
        let spaced = redacted(&["--registry-api", value]);
        let joined = redacted(&[joined.as_str()]);
        assert_eq!(
            spaced,
            ["--registry-api", "http://***@proxy.internal/register"],
            "{value} as a separate argument"
        );
        assert_eq!(
            joined,
            ["--registry-api=http://***@proxy.internal/register"],
            "{value} after an equals sign"
        );
    }
}

/// The same secret can ride in the query instead of the authority, and the launch line is displayed
/// either way. A parameter whose name says key, token, secret or password is emptied; the parameters
/// that name a page or a timeout keep their values, in the order the operator typed them.
#[test]
fn a_url_query_loses_its_secret_and_keeps_its_parameters() {
    for (value, want) in [
        (
            "https://proxy.internal/register?api_key=S3cr3t&keep=1",
            "https://proxy.internal/register?api_key=***&keep=1",
        ),
        (
            "https://proxy.internal/register?token=S3cr3t",
            "https://proxy.internal/register?token=***",
        ),
        (
            "https://proxy.internal/register?access_token=S3cr3t&timeout=30",
            "https://proxy.internal/register?access_token=***&timeout=30",
        ),
        (
            "https://proxy.internal/register?client-secret=S3cr3t&page=2",
            "https://proxy.internal/register?client-secret=***&page=2",
        ),
        (
            "https://ops:pw@proxy.internal/register?api_key=S3cr3t&keep=1",
            "https://***@proxy.internal/register?api_key=***&keep=1",
        ),
    ] {
        let joined = format!("--registry-api={value}");
        assert_eq!(
            redacted(&["--registry-api", value])[1],
            want,
            "{value} as a separate argument"
        );
        assert_eq!(
            redacted(&[joined.as_str()])[0],
            format!("--registry-api={want}"),
            "{value} after an equals sign"
        );
    }
    // A query that carries nothing secret is the operator's own bytes, not a canonicalisation: the
    // sweep re-emits a URL only when it actually took something out.
    for value in [
        "https://proxy.internal/register?keep=1",
        "https://proxy.internal/register?timeout=30&keep=1",
    ] {
        assert_eq!(
            redacted(&["--registry-api", value])[1],
            value,
            "a query with no secret is returned untouched"
        );
    }
}

/// A parameter name spelled in camel case is the same secret spelled without a separator: a query
/// says `apiKey` where the flag says `--api-key`, and it stays the word `key` either way. The
/// word-boundary rule still holds the sizes back - a batch or a max spelled the same way is not a
/// secret, and its value is the reason the line is read.
#[test]
fn a_camel_name_is_as_secret_as_a_separated_one() {
    assert_eq!(
        redacted(&[
            "--apiKey",
            "S3cr3t",
            "--accessToken=TOK",
            "--APIKey",
            "S3cr3t",
            "--access_key",
            "S3cr3t",
            "--maxBatchTokens",
            "4096",
            "--apiKeysOff",
        ]),
        [
            "--apiKey",
            "***",
            "--accessToken=***",
            "--APIKey",
            "***",
            "--access_key",
            "***",
            "--maxBatchTokens",
            "4096",
            "--apiKeysOff",
        ]
    );
    for (value, want) in [
        (
            "https://proxy.internal/register?apiKey=S3cr3t&timeout=30",
            "https://proxy.internal/register?apiKey=***&timeout=30",
        ),
        (
            "https://proxy.internal/register?accessToken=S3cr3t",
            "https://proxy.internal/register?accessToken=***",
        ),
        (
            "https://proxy.internal/register?APIKey=S3cr3t",
            "https://proxy.internal/register?APIKey=***",
        ),
    ] {
        let joined = format!("--registry-api={value}");
        assert_eq!(
            redacted(&["--registry-api", value])[1],
            want,
            "{value} as a separate argument"
        );
        assert_eq!(
            redacted(&[joined.as_str()])[0],
            format!("--registry-api={want}"),
            "{value} after an equals sign"
        );
    }
}

/// Emptying a secret must not rewrite anything else: rebuilding the query from its pairs
/// re-encodes the values that are merely unusual (`%FF`, `%20`) and hangs an `=` on a parameter
/// that never had one, so the launch line shows a command nobody typed. Only the value of a
/// sensitive name changes; the name keeps the bytes that spelled it, escaped included, because
/// `api%5Fkey` is the server's `api_key` and the escape is the operator's byte.
#[test]
fn a_query_loses_the_secret_and_no_other_byte() {
    for (value, want) in [
        (
            "https://proxy.internal/register?api_key=S&keep=%FF&label=a%20b&flag",
            "https://proxy.internal/register?api_key=***&keep=%FF&label=a%20b&flag",
        ),
        (
            "https://proxy.internal/register?api%5Fkey=S&keep=1",
            "https://proxy.internal/register?api%5Fkey=***&keep=1",
        ),
        (
            "https://proxy.internal/register?flag&apiKey=S&&x=%FF",
            "https://proxy.internal/register?flag&apiKey=***&&x=%FF",
        ),
        (
            "https://proxy.internal/register?a=x%3Dy&flag&key=S",
            "https://proxy.internal/register?a=x%3Dy&flag&key=***",
        ),
        // Nothing secret: the bytes stand, empty segments, escapes and all.
        (
            "https://proxy.internal/register?keep=%FF&label=a%20b&flag",
            "https://proxy.internal/register?keep=%FF&label=a%20b&flag",
        ),
    ] {
        let joined = format!("--registry-api={value}");
        assert_eq!(
            redacted(&["--registry-api", value])[1],
            want,
            "{value} as a separate argument"
        );
        assert_eq!(
            redacted(&[joined.as_str()])[0],
            format!("--registry-api={want}"),
            "{value} after an equals sign"
        );
    }
}

/// Everything that is not a URL comes back byte for byte: the sweep must not normalise a model
/// path, a listen address or a value that happens to contain an equals sign.
#[test]
fn a_value_that_is_not_a_url_is_returned_unchanged() {
    for value in [
        "/data/models/qwen.gguf",
        "file:///data/models/qwen.gguf",
        "127.0.0.1:8090",
        "http://127.0.0.1:8090",
        "qwen=speed",
        "--",
        "",
    ] {
        assert_eq!(
            redacted(&["--model", value])[1],
            value,
            "{value} as a value"
        );
        let line = format!("--model={value}");
        assert_eq!(
            redacted(&[line.as_str()])[0],
            line,
            "{line} as one argument"
        );
    }
}

/// An argument that is not valid UTF-8 must not take the server down with it: `args()` panics,
/// so the launch line is built from `args_os()` and converted lossily.
#[cfg(unix)]
#[test]
fn a_non_utf8_path_in_the_arguments_survives() {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;
    let argv = [
        OsString::from("--model"),
        OsString::from_vec(b"qwen-\xff.gguf".to_vec()),
        OsString::from("--api-key"),
        OsString::from_vec(b"sk-\xffsecret".to_vec()),
    ];
    let got = redact_args(
        argv.into_iter()
            .map(|arg| arg.to_string_lossy().into_owned()),
    );
    assert_eq!(got[1], "qwen-\u{FFFD}.gguf");
    assert_eq!(got[3], "***", "the secret is gone, invalid bytes and all");
}
