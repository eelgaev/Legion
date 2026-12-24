use super::*;

#[test]
fn marks_name_the_parts_since_the_start() {
    assert!(take().is_none());
    mark("nobody listens");
    assert!(take().is_none());
    start();
    std::thread::sleep(std::time::Duration::from_millis(5));
    mark("asleep");
    mark("next");
    let marks = take().unwrap();
    assert_eq!(
        marks.iter().map(|m| m.name).collect::<Vec<_>>(),
        ["asleep", "next"]
    );
    // A sleep takes time but no CPU, and blocks.
    assert!(
        marks[0].us >= 5_000 && marks[0].cpu_us < marks[0].us,
        "{:?}",
        marks[0]
    );
    assert!(marks[0].blocked >= 1, "{:?}", marks[0]);
    assert!(take().is_none());
}

#[test]
fn each_thread_marks_its_own() {
    start();
    std::thread::spawn(|| {
        mark("other");
        assert!(take().is_none());
    })
    .join()
    .unwrap();
    assert!(take().unwrap().is_empty());
}
