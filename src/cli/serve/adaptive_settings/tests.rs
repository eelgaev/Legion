use crate::cli::Command;

#[test]
fn flags_reach_config() {
    for extra in [
        vec![],
        vec![
            "--spec-fixed",
            "--spec-max-batch",
            "1",
            "--spec-p-floor",
            "0.2",
            "--spec-gate-cost-model",
            "off",
        ],
    ] {
        let Command::Serve(args) = crate::cli::try_parse(
            ["legion", "serve", "--spec", "ngram"]
                .into_iter()
                .chain(extra.iter().copied()),
        )
        .unwrap()
        .command
        else {
            unreachable!()
        };
        let cfg = args.engine.spec().unwrap();
        assert_eq!(cfg.fixed, !extra.is_empty());
        assert_eq!(cfg.max_batch, if extra.is_empty() { 8 } else { 1 });
        // Not given: the engine may pick the model's default (#1377).
        assert_eq!(cfg.max_batch_given, !extra.is_empty());
        assert_eq!(cfg.p_floor, if extra.is_empty() { 0.5 } else { 0.2 });
        assert_eq!(cfg.gate_cost_model, extra.is_empty());
        // Not given: the engine may pick the layout's default (#814).
        assert_eq!(cfg.gate_cost_model_given, !extra.is_empty());
    }
}

#[test]
fn gate_cost_model_takes_on_and_off() {
    let parse = |value: &str| {
        let flag = format!("--spec-gate-cost-model={value}");
        let Command::Serve(args) =
            crate::cli::try_parse(["legion", "serve", "--spec", "mtp", &flag])
                .ok()?
                .command
        else {
            unreachable!()
        };
        Some(args.engine.spec().unwrap().gate_cost_model)
    };
    assert_eq!(parse("on"), Some(true));
    assert_eq!(parse("off"), Some(false));
    assert_eq!(parse("maybe"), None);
}

/// `--spec-draft-short-block`: every batch, none, or the engine's default (#1460).
#[test]
fn short_block_flag_wins_over_the_default() {
    let parse = |extra: &[&str]| {
        let Command::Serve(args) = crate::cli::try_parse(
            ["legion", "serve", "--spec", "dflash", "--spec-draft", "d"]
                .into_iter()
                .chain(extra.iter().copied()),
        )
        .unwrap()
        .command
        else {
            unreachable!()
        };
        args.engine.spec().unwrap().draft_short_block_from
    };
    assert_eq!(parse(&[]), None);
    assert_eq!(parse(&["--spec-draft-short-block", "on"]), Some(1));
    assert_eq!(
        parse(&["--spec-draft-short-block", "off"]),
        Some(usize::MAX)
    );
}

#[test]
fn row_cost_defaults_on_and_turns_off() {
    let parse = |extra: &[&str]| {
        let Command::Serve(args) = crate::cli::try_parse(
            ["legion", "serve", "--spec", "mtp"]
                .into_iter()
                .chain(extra.iter().copied()),
        )
        .ok()?
        .command
        else {
            unreachable!()
        };
        Some(args.engine.spec().unwrap().row_cost)
    };
    assert_eq!(parse(&[]), Some(true));
    assert_eq!(parse(&["--spec-row-cost", "off"]), Some(false));
    assert_eq!(parse(&["--spec-row-cost=on"]), Some(true));
    assert_eq!(parse(&["--spec-row-cost=maybe"]), None);
}

#[test]
fn pad_longest_defaults_off_and_turns_on() {
    let parse = |extra: &[&str]| {
        let Command::Serve(args) = crate::cli::try_parse(
            ["legion", "serve", "--spec", "mtp"]
                .into_iter()
                .chain(extra.iter().copied()),
        )
        .ok()?
        .command
        else {
            unreachable!()
        };
        Some(args.engine.spec().unwrap().pad_longest)
    };
    assert_eq!(parse(&[]), Some(false));
    assert_eq!(parse(&["--spec-pad-longest", "on"]), Some(true));
    assert_eq!(parse(&["--spec-pad-longest=off"]), Some(false));
    assert_eq!(parse(&["--spec-pad-longest=maybe"]), None);
}

#[test]
fn invalid_probability_is_rejected() {
    for value in ["0", "1", "-0.1", "1.1", "NaN", "inf", "abc"] {
        let flag = format!("--spec-p-floor={value}");
        assert!(crate::cli::try_parse(["legion", "serve", &flag]).is_err());
    }
}

#[test]
fn max_rows_defaults_to_no_cap() {
    let parse = |extra: &[&str]| {
        let Command::Serve(args) = crate::cli::try_parse(
            ["legion", "serve", "--spec", "mtp"]
                .into_iter()
                .chain(extra.iter().copied()),
        )
        .unwrap()
        .command
        else {
            unreachable!()
        };
        args.engine.spec().unwrap().max_rows
    };
    assert_eq!(parse(&[]), 0);
    assert_eq!(parse(&["--spec-max-rows", "63"]), 63);
}

#[test]
fn chain_stop_and_fast_climb_default_off_and_turn_on() {
    let parse = |extra: &[&str]| {
        let Command::Serve(args) = crate::cli::try_parse(
            ["legion", "serve", "--spec", "mtp"]
                .into_iter()
                .chain(extra.iter().copied()),
        )
        .ok()?
        .command
        else {
            unreachable!()
        };
        let cfg = args.engine.spec().unwrap();
        Some((cfg.chain_stop, cfg.fast_climb))
    };
    assert_eq!(parse(&[]), Some((false, false)));
    assert_eq!(parse(&["--spec-chain-stop", "on"]), Some((true, false)));
    assert_eq!(parse(&["--spec-fast-climb=on"]), Some((false, true)));
    assert_eq!(parse(&["--spec-chain-stop=maybe"]), None);
}

#[test]
fn block_and_batch_window_default_off_and_turn_on() {
    let parse = |extra: &[&str]| {
        let Command::Serve(args) = crate::cli::try_parse(
            [
                "legion",
                "serve",
                "--spec",
                "dflash",
                "--spec-draft",
                "d.gguf",
            ]
            .into_iter()
            .chain(extra.iter().copied()),
        )
        .ok()?
        .command
        else {
            unreachable!()
        };
        let spec = args.engine.spec().unwrap();
        Some((spec.block_window, spec.batch_window))
    };
    assert_eq!(parse(&[]), Some((false, false)));
    assert_eq!(parse(&["--spec-block-window", "on"]), Some((true, false)));
    assert_eq!(parse(&["--spec-block-window=off"]), Some((false, false)));
    assert_eq!(parse(&["--spec-batch-window", "on"]), Some((false, true)));
    assert_eq!(parse(&["--spec-batch-window=maybe"]), None);
    assert_eq!(parse(&["--spec-block-window=maybe"]), None);
}
