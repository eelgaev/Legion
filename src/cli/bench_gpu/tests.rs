use super::Needs;

#[test]
fn only_the_gpus_with_a_kernel_body_pass() {
    for (needs, ok, not) in [
        (Needs::V100, &[70][..], &[75, 80, 89, 90, 121][..]),
        (Needs::Cc7, &[70, 75], &[80, 89, 121]),
        (Needs::AtLeast(80), &[80, 89, 121], &[70, 75]),
        (Needs::AtLeast(90), &[90, 100, 121], &[70, 89]),
        (Needs::Cc12, &[120, 121], &[70, 89, 90, 100]),
    ] {
        for &cc in ok {
            assert!(needs.check("x", Some(cc)).is_ok(), "{needs:?} {cc}");
        }
        for &cc in not {
            assert!(needs.check("x", Some(cc)).is_err(), "{needs:?} {cc}");
        }
        assert!(needs.check("x", None).is_ok());
    }
}

#[test]
fn the_message_names_both_gpus() {
    let e = Needs::V100.check("q-small-m-bench", Some(121)).unwrap_err();
    assert_eq!(
        e.to_string(),
        "q-small-m-bench needs a V100 (compute capability 7.0); this one is 12.1"
    );
}
