use super::*;
use crate::ggml::co_init::{apply_default, on, set_meta_co_init};
use std::sync::Mutex;

/// The co-init tests share the process-wide switch: one at a time.
static CO_INIT: Mutex<()> = Mutex::new(());

/// `meta_co_init` through [`Switches::apply`] (#1361): an explicit value is set there, `None`
/// leaves the state to the load's default. This calls the piece `apply` runs for it rather than
/// the whole of `apply`, which also resets switches other tests flip (F16 QSA scores).
#[test]
fn meta_co_init_explicit_values_apply_and_none_leaves_the_default_to_load() {
    let _one = CO_INIT.lock().unwrap_or_else(|e| e.into_inner());
    let with = |v| Switches {
        meta_co_init: v,
        ..Switches::default()
    };
    // `--no-meta-co-init` turns it off, `--meta-co-init` on.
    set_meta_co_init(true);
    with(Some(false)).apply_meta_co_init();
    assert!(!on());
    with(Some(true)).apply_meta_co_init();
    assert!(on());
    // Neither flag: apply changes nothing, whatever the state.
    with(None).apply_meta_co_init();
    assert!(on());
    set_meta_co_init(false);
    with(None).apply_meta_co_init();
    assert!(!on());
    // Then the load picks it: on for a meta device, an explicit value wins.
    apply_default(None, true);
    assert!(on());
    apply_default(Some(false), true);
    assert!(!on());
    set_meta_co_init(false);
}

/// A meta load then a load without a meta device (#1361): the second load's default leaves
/// co-init on for the live meta engine; only an explicit `--no-meta-co-init` turns it off.
#[test]
fn meta_load_then_non_meta_load_keeps_co_init_on() {
    let _one = CO_INIT.lock().unwrap_or_else(|e| e.into_inner());
    set_meta_co_init(false);
    // The first load (`--tp` on one machine, no flag) turns it on.
    apply_default(None, true);
    assert!(on());
    // A second load on one GPU, no flag: unchanged.
    apply_default(None, false);
    assert!(on());
    // With no meta load first it stays off.
    set_meta_co_init(false);
    apply_default(None, false);
    assert!(!on());
    // An explicit opt-out still turns it off, meta device or not.
    set_meta_co_init(true);
    apply_default(Some(false), false);
    assert!(!on());
}
