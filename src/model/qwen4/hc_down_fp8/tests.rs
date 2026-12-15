//! The names the loader maps the FP8 down codes under, and which matrices get them.

use super::*;

#[test]
fn names_and_matrices() {
    assert_eq!(
        names("blk.3.hc_attn_down.weight"),
        (
            "blk.3.hc_attn_down.hcf8.weight".to_string(),
            "blk.3.hc_attn_down.hcf8.scale".to_string()
        )
    );
    for yes in [
        "blk.0.hc_attn_down.weight",
        "blk.39.hc_ffn_down.weight",
        "output_hc_down.weight",
    ] {
        assert!(takes_name(yes), "{yes}");
    }
    for no in [
        "blk.0.hc_attn_up.weight",
        "blk.x.hc_ffn_down.weight",
        "blk..hc_ffn_down.weight",
        "output_hc_up.weight",
        "mtp.hc_attn_down.weight",
        "blk.0.ffn_down.weight",
    ] {
        assert!(!takes_name(no), "{no}");
    }
}
