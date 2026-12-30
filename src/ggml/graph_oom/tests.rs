use super::*;

#[test]
fn topo_order_keeps_every_dependency_lowest_index_first() {
    // A fork after node 0 (two streams: 1-3 and 2), joined at 4.
    let edges = [(0, 1), (0, 2), (1, 3), (3, 4), (2, 4)];
    assert_eq!(topo_order(5, &edges), Some(vec![0, 1, 2, 3, 4]));
    // Capture order differs from the dependencies: 2 must wait for 3.
    assert_eq!(topo_order(4, &[(0, 1), (3, 2)]), Some(vec![0, 1, 3, 2]));
    assert_eq!(topo_order(3, &[]), Some(vec![0, 1, 2]));
    assert_eq!(topo_order(0, &[]), Some(vec![]));
}

#[test]
fn topo_order_refuses_cycles_and_unknown_nodes() {
    assert_eq!(topo_order(2, &[(0, 1), (1, 0)]), None);
    assert_eq!(topo_order(2, &[(0, 2)]), None);
}

#[test]
fn retries_the_instantiation_every_few_hundred_launches() {
    assert!(!retry_now(0));
    assert!(!retry_now(1));
    assert!(!retry_now(RETRY_EVERY - 1));
    assert!(retry_now(RETRY_EVERY));
    assert!(retry_now(3 * RETRY_EVERY));
}

#[test]
fn a_nearly_full_gpu_is_not_asked_for_a_graph() {
    assert!(!has_room(0));
    assert!(!has_room(ROOM - 1));
    assert!(has_room(ROOM));
}
