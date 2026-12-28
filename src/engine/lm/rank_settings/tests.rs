use super::*;

fn setting(name: &str, value: &str, given: bool) -> Setting {
    Setting {
        name: name.into(),
        value: value.into(),
        given,
    }
}

#[test]
fn equal_values_pass_however_they_were_given() {
    let theirs = [
        setting("--hc-fp8-mma", "5", true),
        setting(GPU, "12.1", false),
    ];
    let mine = [
        setting("--hc-fp8-mma", "5", false),
        setting(GPU, "12.1", false),
    ];
    assert_eq!(check(&theirs, &mine), Ok(None));
}

#[test]
fn a_mismatch_names_every_flag_and_both_values() {
    let theirs = [
        setting("--hc-fp8-mma", "5", true),
        setting("--gdn-mma", "off", false),
        setting("--hc-fuse", "on", true),
    ];
    let mine = [
        setting("--hc-fp8-mma", "3", true),
        setting("--gdn-mma", "on", true),
        setting("--hc-fuse", "on", true),
    ];
    let e = check(&theirs, &mine).unwrap_err();
    assert!(e.contains("--hc-fp8-mma (rank 0: 5, this rank: 3)"), "{e}");
    assert!(e.contains("--gdn-mma (rank 0: off, this rank: on)"), "{e}");
    assert!(!e.contains("--hc-fuse"), "{e}");
}

/// Two kinds of GPU at the defaults still start.
#[test]
fn a_difference_nobody_asked_for_is_a_warning() {
    let theirs = [
        setting("--moe-kernel", "graph", false),
        setting(GPU, "12.1", false),
    ];
    let mine = [
        setting("--moe-kernel", "auto", false),
        setting(GPU, "8.9", false),
    ];
    let w = check(&theirs, &mine).unwrap().unwrap();
    assert!(
        w.contains("--moe-kernel (rank 0: graph, this rank: auto)"),
        "{w}"
    );
    assert!(w.contains("(rank 0: 12.1, this rank: 8.9)"), "{w}");
    // Asked for on one rank, it is not the GPU's doing.
    let mine = [
        setting("--moe-kernel", "fused", true),
        setting(GPU, "8.9", false),
    ];
    assert!(check(&theirs, &mine).is_err());
}

#[test]
fn a_list_from_another_build_is_refused() {
    let mine = [setting("--gdn-mma", "off", false)];
    for theirs in [&[][..], &[setting("--other", "off", false)]] {
        let e = check(theirs, &mine).unwrap_err();
        assert!(e.contains("the same legion on every rank"), "{e}");
    }
}
