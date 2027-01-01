use std::collections::BTreeSet;

use clap::CommandFactory;

use super::options::{CHANGES_OUTPUT, PLAIN, SILENT, SPECIAL};
use super::*;

fn of_line(args: &[&str]) -> PublicCommand {
    let argv = ["legion", "serve"].iter().chain(args);
    of(argv.map(Into::into).collect())
}

/// A command line with something private in every place that can hold it.
#[test]
fn nothing_private_gets_through() {
    let p = of_line(&[
        "--host",
        "10.20.30.40",
        "--port",
        "48123",
        "--model",
        "/home/johndoe/secret-project/Qwen3.8-27B-Q4_K_M.gguf",
        "--mmproj",
        "/home/johndoe/mmproj-F16.gguf",
        "--chat-template-file=/etc/johndoe/chat.jinja",
        "--control-vector",
        "/home/johndoe/vectors/mine.gguf:0.75",
        "--api-key",
        "sk-verysecretkey1",
        "--admin-key=adminsecretkey2",
        "--cors",
        "https://johndoe.example",
        "--served-model-name",
        "johndoe-model",
        "--model-name",
        "johndoes-own",
        "--tls-cert",
        "/etc/johndoe/cert.pem",
        "--tls-key",
        "/etc/johndoe/key.pem",
        "--tp-rank",
        "0",
        "--tp-peers",
        "spark-of-johndoe:7000,10.20.30.41:7000",
        "--conv-disk",
        "/mnt/johndoe/chats",
        "--spec",
        "mtp",
        "--spec-draft",
        "/mnt/johndoe/mtp-Q8_0.gguf",
        "--expert-profile",
        "/mnt/johndoe/profile.bin",
        "--registry-api",
        "http://proxy.johndoe.example:9000",
        "--max-seqs",
        "4",
    ]);
    assert_eq!(
        p.line,
        "legion serve --model Qwen3.8-27B-Q4_K_M.gguf --mmproj \"<file>\" \
         --chat-template-file \"<file>\" --control-vector \"<file>:0.75\" --tp-rank 0 \
         --tp-peers \"<rank0>,<rank1>\" --conv-disk \"<folder>\" --spec mtp \
         --spec-draft mtp-Q8_0.gguf --expert-profile \"<file>\" --max-seqs 4"
    );
    let all = format!("{p:?}").to_lowercase();
    for secret in [
        "john", "secret", "10.20", "48123", "7000", "9000", "/home", "/mnt", "/etc", "example",
        "spark-of",
    ] {
        assert!(!all.contains(secret), "{secret} in {all}");
    }
    assert!(p.left_out.is_empty(), "{:?}", p.left_out);
    assert_eq!(p.changes_output, ["--control-vector"]);
    assert_eq!(legion::submission::private(&p.line), None);
}

#[test]
fn plain_options_keep_their_values_and_order() {
    let p = of_line(&[
        "--max-seqs=16",
        "--device",
        "cuda",
        "--layer-split",
        "12,24,36",
        "--numa",
        "0,8",
        "--dense-fp8",
        "--nvfp4-a4",
        "prefill",
        "--fp8-act",
        "a8",
        "--compute-headroom",
        "1.5GiB",
        "--hfmodel",
        "nvidia/Qwen3.8-Flash-Next-NVFP4@main",
    ]);
    assert_eq!(
        p.line,
        "legion serve --max-seqs 16 --device cuda --layer-split 12,24,36 --numa 0,8 --dense-fp8 \
         --nvfp4-a4 prefill --fp8-act a8 --compute-headroom 1.5GiB \
         --hfmodel nvidia/Qwen3.8-Flash-Next-NVFP4"
    );
    // `--fp8-act a8` is the default, so it changes nothing.
    let want = [
        "--dense-fp8",
        "--nvfp4-a4 prefill",
        "--compute-headroom 1.5GiB",
    ];
    assert_eq!(p.changes_output, want);
}

/// Where the image encoder's weights are changes nothing; the encoder on the CPU rounds apart.
#[test]
fn only_an_image_encoder_on_the_cpu_is_marked() {
    for mode in ["swap", "ram", "vram"] {
        assert!(of_line(&["--mmproj-mode", mode]).changes_output.is_empty());
    }
    let cpu = of_line(&["--mmproj-mode", "cpu"]).changes_output;
    assert_eq!(cpu, ["--mmproj-mode cpu"]);
}

#[test]
fn what_the_help_says_moves_replies_is_marked() {
    let p = of_line(&[
        "--long-micro-even",
        "--long-micro-taper",
        "512",
        "--max-batch-tokens",
        "4608",
        "--tp-overlap",
        "off",
        "--no-stop-on-reasoning-close",
        "--spec",
        "mtp",
    ]);
    let want = [
        "--long-micro-even",
        "--long-micro-taper 512",
        "--max-batch-tokens 4608",
        "--no-stop-on-reasoning-close",
    ];
    assert_eq!(p.changes_output, want);
    let p = of_line(&["--long-micro-taper", "0"]);
    assert!(p.changes_output.is_empty(), "{:?}", p.changes_output);
}

/// The command can be pasted again: an option whose value may be left out takes it only with `=`.
#[test]
fn a_value_after_an_equals_sign_stays_there() {
    let line = "legion serve --dense-fp8 --hc-fp8 --hc-fp8-mma=5 --verify-warmup on --tp 2";
    let args: Vec<&str> = line.split(' ').skip(2).collect();
    let p = of_line(&args);
    assert_eq!(p.line, line);
    assert_eq!(
        p.changes_output,
        ["--dense-fp8", "--hc-fp8", "--hc-fp8-mma=5"]
    );
    let again: Vec<&str> = p.line.split(' ').skip(2).collect();
    assert_eq!(of_line(&again), p);
    // Without a value it has one of its own.
    let p = of_line(&["--dense-fp8", "--hc-fp8", "--hc-fp8-mma"]);
    assert!(p.line.ends_with("--hc-fp8-mma=5"), "{}", p.line);
    assert_eq!(of_line(&["--fp8-all"]).changes_output, ["--fp8-all"]);
    // The FP8 mixers' limit is 16 anyway; the BF16 streams are off without their option.
    let p = of_line(&["--hc-fp8-mma-max", "16", "--hc-bf16-steps", "9"]);
    assert_eq!(p.changes_output, ["--hc-bf16-steps 9"]);
}

#[test]
fn weights_are_named_without_their_folder() {
    let commit = "0123456789abcdef0123456789abcdef01234567";
    let snapshot = format!("/home/j/hub/models--nvidia--Model-NVFP4/snapshots/{commit}");
    let name = |p: &str, dir| weights_name(Path::new(p), dir);
    assert_eq!(name(&snapshot, true).as_deref(), Some("Model-NVFP4"));
    assert_eq!(
        name("/data/Model-NVFP4/", true).as_deref(),
        Some("Model-NVFP4")
    );
    for odd in [
        "/data/my model.gguf",
        "/data/10.0.0.1",
        "/",
        "/x/a@b.example",
    ] {
        assert_eq!(name(odd, false), None, "{odd}");
    }
}

#[test]
fn only_numbers_and_known_words_are_plain() {
    for v in [
        "8", "0.05", "-1", "1.5GiB", "30s", "30%", "12,24,36", "1:40:2", "1/8", "auto",
    ] {
        assert!(is_plain(v), "{v}");
    }
    for v in [
        "10.0.0.1",
        "10.0.0.1:80",
        "fe80::1",
        "host",
        "host:80",
        "/x",
        "a",
        "",
        "8 9",
        "1:2:3:4",
        "john",
    ] {
        assert!(!is_plain(v), "{v}");
    }
}

fn serve_options() -> BTreeSet<String> {
    let names = std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(|| {
            let cli = crate::cli::Cli::command();
            (cli.find_subcommand("serve").unwrap().get_arguments())
                .filter_map(|a| a.get_long().map(String::from))
                .collect()
        })
        .unwrap();
    names.join().unwrap()
}

/// A new option of `legion serve` has to be on one of the lists in `options.rs`: whoever adds it
/// knows whether its value can hold something private.
#[test]
fn every_option_is_on_a_list() {
    let special: Vec<&str> = SPECIAL.iter().map(|s| s.0).collect();
    let listed: Vec<&str> = [PLAIN, SILENT, &special].concat();
    let unique: BTreeSet<String> = listed.iter().map(|s| s.to_string()).collect();
    assert_eq!(unique.len(), listed.len(), "an option is listed twice");
    let have = serve_options();
    let missing: Vec<_> = have
        .difference(&unique)
        .filter(|n| !["help", "version"].contains(&n.as_str()))
        .collect();
    assert!(
        missing.is_empty(),
        "add to src/cli/serve/public_command/options.rs: {missing:?}"
    );
    let gone: Vec<_> = unique.difference(&have).collect();
    assert!(gone.is_empty(), "no longer options, remove them: {gone:?}");
    let marked: BTreeSet<&str> = CHANGES_OUTPUT.iter().map(|c| c.0).collect();
    assert_eq!(marked.len(), CHANGES_OUTPUT.len(), "marked twice");
    for (name, _) in CHANGES_OUTPUT {
        assert!(unique.contains(*name) && !SILENT.contains(name), "{name}");
    }
}

/// A plain option must not be able to hold free text: its value is a switch, or is checked.
#[test]
fn a_value_that_is_not_plain_is_left_out() {
    // `--glm-expert-shares` and the like are parsed as numbers by clap already; the scale of a
    // control vector is not a number here.
    let p = of_line(&["--control-vector", "/home/john/a.gguf:john"]);
    assert_eq!(p.line, "legion serve --control-vector \"<file>\"");
}
