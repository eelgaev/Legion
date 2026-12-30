use clap::{CommandFactory, FromArgMatches};
use legion::spec::SpecConfig;

use crate::cli::{Cli, Command};

fn parse(args: &[&str]) -> Result<SpecConfig, clap::Error> {
    crate::cli::on_big_stack(|| {
        // Isolate these tests from the caller's environment without changing process state.
        let command = Cli::command().mut_subcommand("serve", |c| {
            c.mut_arg("spec_draft_temperature", |a| a.env(None::<&str>))
                .mut_arg("spec_min_confidence", |a| a.env(None::<&str>))
        });
        let matches = command
            .try_get_matches_from(["legion", "serve"].into_iter().chain(args.iter().copied()))?;
        match Cli::from_arg_matches(&matches)?.command {
            Command::Serve(args) => Ok(args.engine.spec().unwrap()),
            _ => unreachable!(),
        }
    })
}

#[test]
fn draft_flags_reach_spec_config() {
    for kind in ["dflash", "dspark"] {
        let base = ["--spec", kind, "--spec-draft", "draft.gguf"];
        let defaults = parse(&base).unwrap();
        assert_eq!(defaults.draft_temperature, 0.0);
        assert_eq!(defaults.min_confidence, None);
        for (temperature, confidence) in [("0", "0"), ("0.75", "0.3"), ("2", "1")] {
            let args = [
                base.as_slice(),
                &[
                    "--spec-draft-temperature",
                    temperature,
                    "--spec-min-confidence",
                    confidence,
                ],
            ]
            .concat();
            let config = parse(&args).unwrap();
            assert_eq!(
                config.draft_temperature,
                temperature.parse::<f32>().unwrap()
            );
            assert_eq!(config.min_confidence, Some(confidence.parse().unwrap()));
        }
    }
}

#[test]
fn invalid_draft_flags_are_clap_errors() {
    for (flag, values) in [
        ("--spec-draft-temperature", &["-0.1", "NaN", "abc"][..]),
        (
            "--spec-min-confidence",
            &["-0.1", "1.1", "NaN", "inf", "abc"],
        ),
    ] {
        for value in values {
            let arg = format!("{flag}={value}");
            let error = parse(&[&arg]).unwrap_err();
            assert_eq!(error.kind(), clap::error::ErrorKind::ValueValidation);
            assert!(error.to_string().contains(flag));
        }
    }
}

#[test]
fn serve_help_documents_draft_flags() {
    let help = crate::cli::on_big_stack(|| {
        Cli::command()
            .try_get_matches_from(["legion", "serve", "--help"])
            .unwrap_err()
    });
    assert_eq!(help.kind(), clap::error::ErrorKind::DisplayHelp);
    let help = help.to_string();
    for text in [
        "--spec-draft-temperature",
        "--spec-min-confidence",
        "LEGION_SPEC_DRAFT_TEMPERATURE",
        "LEGION_SPEC_DRAFT_MIN_CONFIDENCE",
        "greedy point-mass drafts",
        "unset: no cut",
    ] {
        assert!(help.contains(text), "missing {text} in {help}");
    }
}

#[test]
fn draft_trees_are_off_until_asked_for_and_refuse_what_they_cannot_do() {
    fn args<'a>(extra: &[&'a str]) -> Vec<&'a str> {
        [&["--spec", "dflash", "--spec-draft", "draft.gguf"], extra].concat()
    }
    assert_eq!(parse(&args(&[])).unwrap().draft_tree, 0);
    let on = parse(&args(&["--spec-draft-tree", "24"])).unwrap();
    assert_eq!(on.draft_tree, 24);
    for rows in ["0", "1", "33", "x"] {
        assert!(
            parse(&args(&["--spec-draft-tree", rows])).is_err(),
            "{rows}"
        );
    }
    let refused = |extra: &[&str]| {
        let args = ["legion", "serve"].into_iter().chain(extra.iter().copied());
        let Command::Serve(args) = crate::cli::try_parse(args).unwrap().command else {
            unreachable!()
        };
        args.engine.spec().unwrap_err().to_string()
    };
    for extra in [
        &["--spec-fixed"][..],
        &["--deterministic"],
        &["--spec-draft-temperature=0.8"],
        &["--spec-block-window=on"],
    ] {
        let why = refused(&[&args(&["--spec-draft-tree", "24"]), extra].concat());
        assert!(why.contains("--spec-draft-tree"), "{extra:?}: {why}");
    }
    let mtp = refused(&["--spec", "mtp", "--spec-draft-tree", "24"]);
    assert!(mtp.contains("--spec dflash"), "{mtp}");
    for spec in [&[][..], &["--spec", "none"]] {
        let why = refused(&[spec, &["--spec-draft-tree", "24"]].concat());
        assert!(
            why.contains("--spec-draft-tree needs --spec dflash"),
            "{why}"
        );
    }
}

#[test]
fn drafting_on_from_repeats_is_off_until_asked_for() {
    fn args<'a>(extra: &[&'a str]) -> Vec<&'a str> {
        [&["--spec", "dflash", "--spec-draft", "draft.gguf"], extra].concat()
    }
    assert_eq!(parse(&args(&[])).unwrap().draft_repeat, 0);
    let on = parse(&args(&["--spec-draft-repeat", "48"])).unwrap();
    assert_eq!((on.draft_repeat, on.draft_tree), (48, 0));
    // Its rows make room in the caches and buffers, like a tree's.
    let k = |extra: &[&str]| parse(&args(&[&["--spec-k", "15"], extra].concat())).unwrap();
    assert_eq!(k(&[]).verify_k(), 15);
    assert_eq!(k(&["--spec-draft-repeat", "48"]).verify_k(), 47);
    // With trees, and with a fixed depth.
    let both = &["--spec-draft-repeat", "48", "--spec-draft-tree", "32"];
    assert_eq!(k(both).verify_k(), 47);
    assert!(parse(&args(&["--spec-draft-repeat", "48", "--deterministic"])).is_ok());
    for rows in ["65", "1"] {
        assert!(parse(&args(&["--spec-draft-repeat", rows])).is_err());
    }
    let refused = |extra: &[&str]| {
        let args = ["legion", "serve"].into_iter().chain(extra.iter().copied());
        let args = [
            &args.collect::<Vec<_>>()[..],
            &["--spec-draft-repeat", "48"],
        ]
        .concat();
        let Command::Serve(args) = crate::cli::try_parse(args).unwrap().command else {
            unreachable!()
        };
        args.engine.spec().unwrap_err().to_string()
    };
    for why in [
        refused(&args(&["--spec-draft-temperature=0.8"])),
        refused(&args(&["--spec-block-window=on"])),
        refused(&["--spec", "none"]),
        refused(&["--spec", "mtp"]),
    ] {
        assert!(why.contains("--spec-draft-repeat"), "{why}");
    }
}
