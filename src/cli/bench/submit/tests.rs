use super::*;

/// A reply whose first text comes at `ttft_ms`, then `pieces` more, one every `gap_ms`, of `each`
/// tokens.
fn reply(ttft_ms: u64, pieces: u32, gap_ms: u64, each: u64) -> RequestOutcome {
    let gap = Duration::from_millis(gap_ms);
    RequestOutcome {
        ok: true,
        ttft: Some(Duration::from_millis(ttft_ms)),
        itl: vec![gap; pieces as usize],
        done: Some(Duration::from_millis(ttft_ms) + gap * pieces),
        writing: Some(gap * pieces),
        output_tokens: 1 + u64::from(pieces) * each,
        prompt_tokens: Some(1000),
        ..Default::default()
    }
}

fn fine(outcomes: &[(f64, RequestOutcome)]) -> Speeds {
    match speeds(outcomes).unwrap() {
        Outcome::Fine(s) => s,
        short => panic!("{short:?}"),
    }
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-6 * b
}

#[test]
fn one_user_reads_then_writes() {
    // 1000 tokens in 0.5 s, then 8 a second.
    let s = fine(&[(0.0, reply(500, 200, 125, 1))]);
    assert_eq!((s.read, s.first_token), (2000.0, 0.5));
    assert!(near(s.write, 8.0), "{s:?}");
}

/// The writing speed counts only while all users write.
#[test]
fn prompts_still_being_read_do_not_slow_the_writing_down() {
    // One user writes 8 tokens a second from 1 s to 31 s, the other 4 a second from 5 s to 30 s.
    let users = |each| {
        [
            (0.0, reply(1000, 240, 125, each)),
            (0.5, reply(4500, 100, 250, each)),
        ]
    };
    let s = fine(&users(1));
    assert!(near(s.write, 12.0), "{s:?}");
    // Reading goes until the second user's first token, 0.5 + 4.5 s after the start.
    assert_eq!((s.first_token, s.read), (5.0, 400.0));
    // With drafting one piece holds several tokens.
    assert!(near(fine(&users(3)).write, 36.0));
}

#[test]
fn replies_that_are_too_short_get_longer() {
    // The first user is done at 5 s, the second starts at 10 s: 8 tokens a second for 9 s before
    // both write, and half as much again as the 64 they then need.
    let apart = [
        (0.0, reply(1000, 32, 125, 1)),
        (0.0, reply(10_000, 32, 125, 1)),
    ];
    let short = Outcome::TooShort {
        needed: 72 + 96,
        longest: 1020,
    };
    assert_eq!(speeds(&apart).unwrap(), short);
    // Both write at the same time, but too little.
    let brief = [
        (0.0, reply(1000, 60, 125, 1)),
        (0.0, reply(1000, 60, 125, 1)),
    ];
    assert!(matches!(
        speeds(&brief).unwrap(),
        Outcome::TooShort { needed: 96, .. }
    ));
    assert_eq!(longer_reply(256, 168, 4096), Some(512));
    assert_eq!(longer_reply(256, 1500, 4096), Some(2048));
    assert_eq!(longer_reply(256, 9000, 4096), Some(4096));
    assert_eq!(longer_reply(256, 9000, 700), Some(700));
    assert_eq!(longer_reply(4096, 9000, 4096), None);
}

/// Tokens without text count in `usage`, so their time has to count too.
#[test]
fn hidden_tokens_do_not_make_it_faster() {
    // 8 tokens a second for 20 s, the second half past an ignored end, without text.
    let mut after = reply(500, 80, 125, 1);
    after.output_tokens = 161;
    after.done = Some(Duration::from_millis(20_500));
    after.writing = Some(Duration::from_millis(20_000));
    let s = fine(&[(0.0, after.clone())]);
    assert!(near(s.write, 8.0) && s.first_token == 0.5, "{s:?}");
    // The same with the first half hidden: the user waits longer, the speed is the same.
    let mut before = reply(10_500, 80, 125, 1);
    before.output_tokens = 161;
    before.writing = Some(Duration::from_millis(20_000));
    let s = fine(&[(0.0, before.clone())]);
    assert!(near(s.write, 8.0) && s.first_token == 10.5, "{s:?}");
    // Together: all write from 10.5 s to 20.5 s, one with text and one without.
    let s = fine(&[(0.0, after), (0.0, before)]);
    assert!(near(s.write, 16.0), "{s:?}");
    // Without the server's own time nobody can tell, so there is no number.
    let mut silent = reply(500, 200, 125, 1);
    silent.writing = None;
    assert!(speeds(&[(0.0, silent)]).is_err());
}

#[test]
fn a_run_that_does_not_count_is_an_error() {
    let failed = RequestOutcome {
        error: Some("boom".into()),
        ..Default::default()
    };
    let fine = || (0.0, reply(500, 200, 125, 1));
    let e = speeds(&[fine(), (0.0, failed)]).unwrap_err().to_string();
    assert_eq!(e, "1 of 2 requests failed: boom");
    let mut cached = fine();
    cached.1.cached_tokens = 64;
    let e = speeds(&[cached]).unwrap_err().to_string();
    assert!(e.contains("cache"), "{e}");
}

#[test]
fn the_middle_of_three() {
    assert_eq!(middle(vec![3.0, 1.0, 2.0]), 2.0);
}

#[test]
fn a_gpu_is_needed_and_said_so() {
    let m = |gpu: Option<&str>, gpus, gpus_used| Machine {
        gpu: gpu.map(String::from),
        gpus,
        gpus_used,
        ..Default::default()
    };
    assert!(needs_gpu(&m(Some("NVIDIA GB10"), 1, 1)).is_ok());
    let why = |m| needs_gpu(&m).unwrap_err().to_string();
    assert!(why(m(None, 0, 0)).contains("NVIDIA GPU"));
    assert!(why(m(None, 1, 1)).contains("NVIDIA GPU"));
    assert!(why(m(Some("NVIDIA GB10"), 1, 0)).contains("--device cuda"));
}

#[test]
fn rows_the_server_cannot_take_are_left_out() {
    let setup = Setup {
        max_seqs: 4,
        ctx_size: 8192,
        ..Default::default()
    };
    let (rows, out) = plan(USERS, PROMPTS, 256, &setup);
    assert_eq!(rows, [(1, 512), (4, 512)]);
    assert_eq!(out.len(), 4);
    assert!(
        out[0].contains("--ctx-size") && out[3].contains("--max-seqs"),
        "{out:?}"
    );
    // A server that does not say takes everything.
    let (rows, out) = plan(USERS, PROMPTS, 256, &Setup::default());
    assert_eq!((rows.len(), out.len()), (6, 0));
}

/// A server with a small context takes the warm-up if it takes a row.
#[test]
fn the_warm_up_fits_where_a_row_fits() {
    let small = Setup {
        ctx_size: 192,
        ..Default::default()
    };
    let (rows, _) = plan(&[1], &[64, 512], 128, &small);
    assert_eq!(rows, [(1, 64)]);
    assert_eq!(warm_up(&rows, 128), (64, 128));
    assert_eq!(warm_up(&[(1, 8192), (4, 512)], 1000), (256, 256));
}

fn setup() -> Setup {
    Setup {
        model: Weights {
            file: "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf".into(),
            ..Default::default()
        },
        command: "legion serve --max-seqs 4".into(),
        machine: Machine {
            name: "RTX 4090".into(),
            machines: 1,
            ..Default::default()
        },
        ..Default::default()
    }
}

#[test]
fn titles_say_model_and_machine() {
    let name = || Some("unsloth/Qwen3.8-Flash-Next-GGUF".to_string());
    let mut f = draft(&setup(), name(), None, None, None).unwrap();
    assert_eq!(
        default_title(&f),
        "Qwen3.8-Flash-Next UD-Q4_K_XL on RTX 4090"
    );
    f.model_file = String::new();
    f.model = "nvidia/Qwen3.8-Flash-Next-NVFP4".into();
    f.machine.name = "2x GB10".into();
    assert_eq!(default_title(&f), "Qwen3.8-Flash-Next NVFP4 on 2x GB10");
    f.model = "google/gemma-4-31b".into();
    assert_eq!(default_title(&f), "gemma-4-31b on 2x GB10");
    f.model = format!("a/{}", "x".repeat(90));
    assert_eq!(default_title(&f).len(), 80);
}

#[test]
fn a_link_belongs_to_the_repo_the_server_named() {
    let mut s = setup();
    s.model.name = "unsloth/A-GGUF".into();
    s.model.link = "https://huggingface.co/unsloth/A-GGUF/blob/0/a.gguf".into();
    let link = |name: Option<&str>| {
        let f = draft(&s, name.map(String::from), None, None, None).unwrap();
        (f.model, f.weights_link)
    };
    assert_eq!(link(None), (s.model.name.clone(), s.model.link.clone()));
    assert_eq!(link(Some("other/A")), ("other/A".into(), String::new()));
    assert!(draft(&s, Some("no-name".into()), None, None, None).is_err());
}

#[test]
fn the_drafters_name_can_be_given() {
    let mut s = setup();
    let named = |s: &Setup, name: &str| draft(s, None, Some(name.into()), None, None);
    s.drafter = None;
    let e = named(&s, "org/D").unwrap_err();
    assert!(e.to_string().contains("no drafter"), "{e}");
    let link = "https://huggingface.co/org/D/blob/0/d.safetensors";
    s.drafter = Some(Weights {
        name: "org/D".into(),
        link: link.into(),
        ..Default::default()
    });
    let both = |f: Submission| (f.drafter.unwrap(), f.drafter_link.unwrap());
    let same = both(named(&s, "org/D").unwrap());
    assert_eq!(same, ("org/D".into(), link.into()));
    let other = both(named(&s, "org/E").unwrap());
    assert_eq!(other, ("org/E".into(), String::new()));
    let e = named(&s, "no-name").unwrap_err();
    assert!(e.to_string().contains("--drafter-hf-name"), "{e}");
}

#[test]
fn the_fastest_link_seen_counts() {
    let p = |generation| Pcie {
        generation,
        lanes: 16,
        gen_max: 4,
        lanes_max: 16,
    };
    // Two cards that take turns: neither is at rest for good.
    let seen = fastest(&[p(4), p(1)], &[p(1), p(3)]);
    assert_eq!(seen, [p(4), p(3)]);
    let mut m = Machine {
        gpu_link: Some(Default::default()),
        ..Default::default()
    };
    let mut now = setup();
    now.machine.smt = Some(2);
    under_load(&mut m, &now, &seen);
    let l = m.gpu_link.unwrap();
    assert_eq!(
        (l.pcie_gen, l.pcie_gen_max, m.smt),
        (Some(3), Some(4), Some(2))
    );
}

#[test]
fn two_machines_are_warned_about() {
    let mut s = setup();
    assert!(warnings(&s).is_empty());
    s.machine.network = Some(submission::Network {
        used: "tcp".into(),
        ..Default::default()
    });
    s.machine.other = vec![submission::OtherMachine {
        machine: 2,
        ..Default::default()
    }];
    s.silent_machines = vec![3];
    s.left_out = vec!["--new-option".into()];
    let all = warnings(&s).join("\n");
    for part in [
        "TCP",
        "machine 2 differs",
        "machine 3 did not",
        "--new-option",
    ] {
        assert!(all.contains(part), "{part}: {all}");
    }
}

#[test]
fn the_file_goes_to_benchmarks_in_a_checkout() {
    let dir = tempfile::tempdir().unwrap();
    let name = "rtx-4090/2026-12-24-x-00000000.toml";
    let beside = dir.path().join("2026-12-24-x-00000000.toml");
    assert_eq!(place(dir.path(), name), beside);
    std::fs::create_dir(dir.path().join("benchmarks")).unwrap();
    std::fs::write(dir.path().join("benchmarks/README.md"), "").unwrap();
    assert_eq!(
        place(dir.path(), name),
        dir.path().join("benchmarks").join(name)
    );
}

#[test]
fn the_last_words_say_that_nothing_was_sent() {
    let f = draft(&setup(), Some("a/b".into()), None, None, None).unwrap();
    let text = goodbye(&f, Path::new("x.toml"), "rtx-4090/x.toml");
    assert!(text.contains("Nothing was sent anywhere"));
    assert!(
        text.contains("filename=benchmarks/rtx-4090/x.toml"),
        "{text}"
    );
    assert!(text.contains("weights_link is empty"), "{text}");
}
