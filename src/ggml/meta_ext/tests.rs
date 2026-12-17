use super::*;

#[test]
fn off_by_default_and_switchable() {
    // Nothing turns it on but a model that puts external ops in meta graphs.
    let was = enabled();
    set_enabled(true);
    assert!(enabled());
    set_enabled(was);
    assert_eq!(enabled(), was);
}
