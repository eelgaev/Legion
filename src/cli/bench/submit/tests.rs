use super::*;

fn reply(ttft_ms: u64, gaps_ms: &[u64], tokens: u64) -> RequestOutcome {
    RequestOutcome {
        ok: true,
        ttft: Some(Duration::from_millis(ttft_ms)),
        itl: gaps_ms.iter().map(|&g| Duration::from_millis(g)).collect(),
        done: Some(Duration::from_millis(ttft_ms + gaps_ms.iter().sum::<u64>())),
        writing: Some(Duration::from_millis(gaps_ms.iter().sum())),
        output_tokens: tokens,
        prompt_tokens: Some(1000),
        ..Default::default()
    }
}

#[test]
fn one_user_reads_then_writes() {
    let s = speeds(&[(0.0, reply(500, &[1000, 1000], 101))]).unwrap();
    // 1000 tokens in 0.5 s, then 100 in 2 s.
    let want = Speeds {
        read: 2000.0,
        write: 50.0,
        first_token: 0.5,
    };
    assert_eq!(s, want);
}

#[test]
fn several_users_count_together() {
    let s = speeds(&[
        (0.0, reply(1000, &[1000], 51)),
        (0.5, reply(1500, &[2000], 50)),
    ])
    .unwrap();
    // Both prompts are read once the second user has a first token, 0.5 + 1.5 s after the start.
    assert_eq!((s.first_token, s.read), (2.0, 1000.0));
    // 101 tokens from 1 s to 4 s, the first one not counted.
    assert!((s.write - 100.0 / 3.0).abs() < 1e-9);
}

/// Tokens without text count in `usage`, so their time has to count too.
#[test]
fn hidden_tokens_do_not_make_it_faster() {
    // 100 tokens with text in 1 s, then 100 past the ignored end in another second.
    let mut after = reply(500, &[1000], 201);
    after.done = Some(Duration::from_millis(2500));
    after.writing = Some(Duration::from_millis(2000));
    let s = speeds(&[(0.0, after)]).unwrap();
    assert_eq!((s.write, s.first_token), (100.0, 0.5));
    // 100 tokens without text in the second before the first text.
    let mut before = reply(1500, &[1000], 201);
    before.writing = Some(Duration::from_millis(2000));
    let s = speeds(&[(0.0, before)]).unwrap();
    assert_eq!((s.write, s.first_token), (100.0, 1.5));
    // Without the server's own time nobody can tell, so there is no number.
    let mut silent = reply(500, &[1000], 101);
    silent.writing = None;
    assert!(speeds(&[(0.0, silent)]).is_err());
}

#[test]
fn a_run_that_does_not_count_is_an_error() {
    let failed = RequestOutcome {
        error: Some("boom".into()),
        ..Default::default()
    };
    let fine = || (0.0, reply(500, &[100], 2));
    let e = speeds(&[fine(), (0.0, failed)]).unwrap_err().to_string();
    assert_eq!(e, "1 of 2 requests failed: boom");
    let mut cached = fine();
    cached.1.cached_tokens = 64;
    let e = speeds(&[cached]).unwrap_err().to_string();
    assert!(e.contains("cache"), "{e}");
    assert!(speeds(&[(0.0, reply(500, &[], 1))]).is_err());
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
    let mut f = draft(&setup(), name(), None, None).unwrap();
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
        let f = draft(&s, name.map(String::from), None, None).unwrap();
        (f.model, f.weights_link)
    };
    assert_eq!(link(None), (s.model.name.clone(), s.model.link.clone()));
    assert_eq!(link(Some("other/A")), ("other/A".into(), String::new()));
    assert!(draft(&s, Some("no-name".into()), None, None).is_err());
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
    let f = draft(&setup(), Some("a/b".into()), None, None).unwrap();
    let text = goodbye(&f, Path::new("x.toml"), "rtx-4090/x.toml");
    assert!(text.contains("Nothing was sent anywhere"));
    assert!(
        text.contains("filename=benchmarks/rtx-4090/x.toml"),
        "{text}"
    );
    assert!(text.contains("weights_link is empty"), "{text}");
}
