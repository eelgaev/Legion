use std::path::{Path, PathBuf};

use super::*;

/// The made-up files of `tests/data/benchmarks`, which `scripts/check_benchmarks.py` checks too.
fn examples() -> Vec<(PathBuf, String)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/benchmarks");
    let mut out = Vec::new();
    for dir in std::fs::read_dir(root).unwrap().flatten() {
        let Ok(files) = std::fs::read_dir(dir.path()) else {
            continue;
        };
        for f in files.flatten() {
            let text = std::fs::read_to_string(f.path()).unwrap();
            out.push((f.path(), text));
        }
    }
    out
}

fn example(folder: &str) -> Submission {
    let (_, text) = (examples().into_iter())
        .find(|(p, _)| p.parent().unwrap().ends_with(folder))
        .unwrap();
    toml::from_str(&text).unwrap()
}

#[test]
fn the_examples_are_the_format() {
    let all = examples();
    assert_eq!(all.len(), 3);
    for (path, text) in all {
        let file: Submission = toml::from_str(&text).unwrap_or_else(|e| panic!("{path:?}: {e}"));
        check(&file).unwrap_or_else(|e| panic!("{path:?}: {e}"));
        let again = file.to_toml().unwrap();
        println!("{again}");
        // Writing keeps every field, and adds none.
        let (a, b): (toml::Value, toml::Value) = (
            toml::from_str(&text).unwrap(),
            toml::from_str(&again).unwrap(),
        );
        assert_eq!(a, b, "{path:?}");
        // The name but for the hash.
        let (dir, name) = (path.parent().unwrap(), path.file_name().unwrap());
        let want = format!(
            "{}/{}",
            dir.file_name().unwrap().to_str().unwrap(),
            name.to_str().unwrap()
        );
        let have = file.path(&text);
        let cut = want.len() - "00000001.toml".len();
        assert_eq!((&have[..cut], have.len()), (&want[..cut], want.len()));
        assert_ne!(have, file.path(&again));
        // Plain text has to say so: these numbers are not real.
        assert!(text.starts_with("# MADE UP") && file.title.starts_with("Made up"));
    }
}

#[test]
fn unknown_fields_are_refused() {
    let (_, text) = examples().remove(0);
    let more = text.replacen(
        "format = 1\n",
        "format = 1\nsubmitted_by = \"someone\"\n",
        1,
    );
    let e = toml::from_str::<Submission>(&more).unwrap_err().to_string();
    assert!(e.contains("submitted_by"), "{e}");
}

#[test]
fn numbers_are_short() {
    let r = |v| rounded(v);
    assert_eq!((r(4817.4), r(63.24), r(1.7149)), (4817.0, 63.2, 1.71));
    assert_eq!((r(0.04567), r(0.0)), (0.046, 0.0));
    let mut file = example("gtx-1660-ti");
    file.results[0].read_tok_s = 4817.4;
    file.results[0].first_token_s = 2.0;
    let text = file.to_toml().unwrap();
    assert!(text.contains("read_tok_s = 4817\n"), "{text}");
    assert!(text.contains("first_token_s = 2\n"), "{text}");
    assert!(text.contains("date = 2026-12-24\n"), "{text}");
}

#[test]
fn private_text_is_found() {
    for (text, what) in [
        ("see /home/john/models", "a path"),
        ("~/models", "a path"),
        ("../x", "a path"),
        ("a/b/c.gguf", "a path"),
        ("C:\\models", "a link or path"),
        ("http://box:8090", "a link or path"),
        ("--host=10.0.0.1", "an address"),
        ("(192.0.2.7:8090)", "an address"),
        ("fe80::1", "an address"),
        ("02:00:5e:10:00:01", "an address"),
        ("john@example.org", "a mail address or login"),
        ("GPU-550e8400-e29b-41d4-a716-446655440000", "a UUID"),
        ("hf_abcdefghijklmnop", "a key"),
        ("key=sk-abcdefghijkl", "a key"),
        ("0123456789abcdef0123456789abcdef", "a key"),
        ("two\nlines", "a line break or control character"),
        ("\u{1b}[31m", "a line break or control character"),
        ("zero\u{200b}width", "an invisible character"),
        ("\u{202e}backwards", "an invisible character"),
        ("line\u{2028}separator", "an invisible character"),
        ("paragraph\u{2029}separator", "an invisible character"),
        ("private \u{e000} use", "an invisible character"),
        ("soft\u{ad}hyphen", "an invisible character"),
    ] {
        assert_eq!(private(text), Some(what), "{text:?}");
    }
    for text in [
        "Cortex-X925 / Cortex-A725",
        "1/4/16 users, ~5% faster, 25.4 GT/s",
        "schön schnell, 2× so viel",
        "unsloth/Qwen3.8-27B-GGUF",
        "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
        "driver 580.178.04 on 6.17.0, at 12:30",
        "legion serve --tp-peers \"<rank0>,<rank1>\" --control-vector \"<file>:0.5\"",
    ] {
        assert_eq!(private(text), None, "{text:?}");
    }
}

#[test]
fn what_a_machine_says_is_cleaned() {
    let some = |s: &str| Some(s.to_string());
    assert_eq!(clean("  AI   TOP ATOM\0"), some("AI TOP ATOM"));
    assert_eq!(clean("Intel(R) Xeon(R)"), some("Intel Xeon"));
    for s in [
        "",
        "To Be Filled By O.E.M.",
        "Default string",
        "None",
        "0",
        "/home/x",
        "10.1.2.3",
        "a\nb\u{7}",
        "$(reboot)",
    ] {
        assert_eq!(clean(s), None, "{s:?}");
    }
    assert_eq!(clean(&"x".repeat(81)), None);
}

#[test]
fn every_text_is_checked() {
    let bad = |change: fn(&mut Submission)| {
        let mut file = example("2x-gb10");
        change(&mut file);
        check(&file).unwrap_err()
    };
    let e = bad(|f| {
        f.machine.disk = vec![Disk {
            model: Some("/dev/sda".into()),
            ..Default::default()
        }]
    });
    assert_eq!(e, "machine.disk.model: looks like it holds a path");
    let e = bad(|f| f.machine.network.as_mut().unwrap().card = Some("10.0.0.1".into()));
    assert_eq!(e, "machine.network.card: looks like it holds an address");
    assert!(bad(|f| f.command.push_str(" --x /home/john")).starts_with("command:"));
    assert!(bad(|f| f.changes_output.push("hf_abcdefghijklm".into())).contains("a key"));
    assert!(bad(|f| f.model = "just-a-name".into()).starts_with("model:"));
    assert!(bad(|f| f.drafter = Some("a b".into())).starts_with("drafter:"));
    assert!(bad(|f| f.title = "x".repeat(81)).starts_with("title:"));
    assert!(bad(|f| f.title = "two\nlines".into()).starts_with("title:"));
    assert!(bad(|f| f.description = "x".repeat(1001)).starts_with("description:"));
    assert!(bad(|f| f.description = "fine\nsee /mnt/x/y".into()).contains("a path"));
    let mut fine = example("2x-gb10");
    fine.description = format!("two\nlines {}", "é".repeat(980));
    fine.drafter = Some(String::new());
    assert_eq!(check(&fine), Ok(()));
}

/// People copy the command from the page into a shell.
#[test]
fn a_command_is_one_plain_legion_serve() {
    for good in [
        "legion serve",
        "legion serve --model a.gguf --max-seqs 4",
        "legion serve --tp-peers \"<rank0>,<rank1>\" --control-vector \"<file>:0.5\"",
    ] {
        assert_eq!(check_command(good), Ok(()), "{good}");
    }
    for bad in [
        "legion",
        "legion  serve",
        "legion server",
        "legion serve-x",
        "sudo legion serve",
        " legion serve",
        "legion serve\n--x",
        "legion serve \u{a0}--x",
        "legion serve \"--x",
        "legion serve '--x",
        "legion serve <file>",
        "legion serve \"<other>\"",
        "legion serve \"<rank>\"",
        "legion serve \"<file\"",
        "legion serve '<file>'",
    ] {
        assert!(check_command(bad).is_err(), "{bad:?}");
    }
    for c in ";|&$`<>()\\!{}#".chars() {
        for quote in ["", "\"", "'"] {
            let bad = format!("legion serve --x {quote}a{c}b{quote}");
            assert!(check_command(&bad).is_err(), "{bad}");
        }
    }
}

#[test]
fn a_gpu_and_sensible_machine_numbers() {
    let error = |change: fn(&mut Machine)| {
        let mut file = example("2x-gb10");
        change(&mut file.machine);
        check(&file).unwrap_err()
    };
    assert!(error(|m| m.gpu = None).contains("no GPU"));
    assert!(error(|m| m.gpus = 0).contains("no GPU"));
    assert!(error(|m| m.gpus_used = 0).contains("no GPU"));
    for number in [0, 1, 3] {
        let mut file = example("2x-gb10");
        file.machine.other[0].machine = number;
        assert!(check(&file).unwrap_err().contains("machine.other"));
    }
    assert!(error(|m| m.other.push(m.other[0].clone())).contains("twice"));
}

#[test]
fn links_go_to_hugging_face_only() {
    let hf = "https://huggingface.co";
    assert!(is_weights_link(""));
    assert!(is_weights_link(&format!("{hf}/a/B-1.5_x/blob/main/c.gguf")));
    for bad in [
        "http://huggingface.co/a/b".to_string(),
        "https://huggingface.co.example.org/a/b".into(),
        "https://user@huggingface.co/a/b".into(),
        "https://huggingface.co:444/a/b".into(),
        "https://example.org/a/b".into(),
        format!("{hf}/a/b?token=1"),
        format!("{hf}/a/b#x"),
        format!("{hf}/a b"),
        format!("{hf}/"),
        format!("{hf}/a"),
        format!("{hf}/a/b/"),
        format!("{hf}/a//b"),
        format!("{hf}/a/../b"),
        format!("{hf}/a/./b"),
        format!("{hf}/{}", "a".repeat(300)),
    ] {
        assert!(!is_weights_link(&bad), "{bad}");
    }
}

#[test]
fn a_comparison_is_a_file_of_this_repo() {
    let blob = "https://github.com/eelgaev/Legion/blob";
    assert!(is_comparison(&format!("{blob}/main/docs/run/a-1.md")));
    for bad in [
        String::new(),
        "docs/run/a.md".into(),
        format!("{blob}/main.md"),
        format!("{blob}/main/a.html"),
        format!("{blob}/main/a.md?plain=1"),
        format!("{blob}/main/a.md#x"),
        format!("{blob}/main/../a.md"),
        format!("{blob}/main//a.md"),
        "https://github.com/other/Legion/blob/main/a.md".into(),
        "https://github.com/eelgaev/Legion/raw/main/a.md".into(),
        "https://github.com.example.org/eelgaev/Legion/blob/main/a.md".into(),
    ] {
        assert!(!is_comparison(&bad), "{bad}");
    }
    let mut file = example("2x-gb10");
    file.comparison = Some("https://example.org/a.md".into());
    assert!(check(&file).unwrap_err().starts_with("comparison:"));
}

/// Only Legion's results: the version is a commit, not the name of something else.
#[test]
fn the_version_is_a_commit() {
    for (bad, other) in [
        ("vLLM 0.33", None),
        ("unknown", None),
        ("a49f607b", Some("b12062")),
    ] {
        let mut file = example("2x-gb10");
        file.software.legion = bad.into();
        file.machine.other[0].legion = other.map(String::from);
        assert!(check(&file).unwrap_err().contains("no commit"), "{bad}");
    }
}

#[test]
fn a_cache_path_names_repo_and_commit() {
    let commit = "0123456789abcdef0123456789abcdef01234567";
    let hub = "/home/john/.cache/huggingface/hub/models--unsloth--Qwen3.8-27B-GGUF/snapshots";
    let s = HfSource::of(Path::new(&format!("{hub}/{commit}/Q4/x.gguf")), false).unwrap();
    assert_eq!(s.repo, "unsloth/Qwen3.8-27B-GGUF");
    let base = "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF";
    assert_eq!(s.link(), format!("{base}/blob/{commit}/Q4/x.gguf"));
    let dir = HfSource::of(Path::new(&format!("{hub}/{commit}")), true).unwrap();
    assert_eq!(dir.link(), format!("{base}/tree/{commit}"));
    for other in [
        "/home/john/models/unsloth/x.gguf".to_string(),
        format!("{hub}/main/x.gguf"),
        format!("{hub}/{commit}/my file.gguf"),
    ] {
        assert_eq!(HfSource::of(Path::new(&other), false), None, "{other}");
    }
}
