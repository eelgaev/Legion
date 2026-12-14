use super::*;

const M: usize = 1 << 20;

fn ring(bytes: usize, rings: usize) -> PlanTensor {
    PlanTensor {
        bytes,
        rings,
        hot: false,
    }
}

#[test]
fn ranges_go_ring_by_ring_after_the_hot_tensors() {
    // Two GPUs: each holds half of every tensor. Tensor 0 is hot, 1 and 2 hold 4 rings each, 3
    // has no rings.
    let plan = RingPlan {
        tensors: vec![
            PlanTensor {
                bytes: 16 * M,
                rings: 4,
                hot: true,
            },
            ring(16 * M, 4),
            ring(16 * M, 4),
            ring(2 * M, 0),
        ],
    };
    let r = ranges(&plan, 2, 256, 26 * M).unwrap();
    assert_eq!(
        r,
        vec![
            (0, 8 * M),
            (8 * M, 2 * M),
            (16 * M, 2 * M),
            (10 * M, 2 * M),
            (18 * M, 2 * M),
            (12 * M, 2 * M),
            (20 * M, 2 * M),
            (14 * M, 2 * M),
            (22 * M, 2 * M),
            (24 * M, M),
        ]
    );
}

#[test]
fn ranges_reject_a_plan_that_does_not_fit_the_buffer() {
    let plan = RingPlan {
        tensors: vec![ring(16 * M, 4), ring(16 * M, 4)],
    };
    // Each GPU's buffer is 16 MiB: on one GPU the tensors take 32.
    assert!(ranges(&plan, 1, 256, 16 * M).is_none());
    assert!(ranges(&plan, 2, 256, 16 * M).is_some());
    // A ring tensor that does not split evenly over the GPUs or its rings.
    let odd = RingPlan {
        tensors: vec![ring(15, 4)],
    };
    assert!(ranges(&odd, 1, 1, 64).is_none());
}

#[test]
fn ranges_pack_tensors_at_the_alignment() {
    let plan = RingPlan {
        tensors: vec![ring(100, 0), ring(8 * 256, 2)],
    };
    // The ring tensor starts at 256 (100 rounded up): its rings first, then the other.
    let r = ranges(&plan, 1, 256, 4096).unwrap();
    assert_eq!(r, vec![(256, 1024), (1280, 1024), (0, 100)]);
}

#[test]
fn granules_follow_the_ranges_while_the_budget_lasts() {
    let g = 2 * M;
    // Ring 0 of two tensors (3 MiB each, so ring 0 touches 2 granules each), a budget of 3.
    let r = vec![(0, 3 * M), (12 * M, 3 * M), (3 * M, 3 * M)];
    let v = granules(&r, 24 * M, g, 3 * g);
    assert_eq!(
        v,
        vec![
            true, true, false, false, false, false, true, false, false, false, false, false
        ]
    );
    // Shared granules count once: the third range's first granule is the first range's last.
    let v = granules(&r, 24 * M, g, 5 * g);
    assert_eq!(v.iter().filter(|&&x| x).count(), 5);
    assert!(v[0] && v[1] && v[2] && v[6] && v[7]);
    // No budget: all host; budget past the ranges: only the ranges.
    assert!(granules(&r, 24 * M, g, 0).iter().all(|&x| !x));
    assert_eq!(
        granules(&r, 24 * M, g, 100 * g)
            .iter()
            .filter(|&&x| x)
            .count(),
        5
    );
}

#[test]
fn runs_group_equal_granules() {
    assert_eq!(
        runs(&[true, true, false, true, false, false]),
        vec![(0, 2, true), (2, 1, false), (3, 1, true), (4, 2, false)]
    );
    assert!(runs(&[]).is_empty());
}

#[test]
fn the_plan_is_set_and_cleared() {
    let plan = RingPlan {
        tensors: vec![ring(4096, 2)],
    };
    set(plan.clone());
    assert_eq!(current(), Some(plan));
    clear();
    assert_eq!(current(), None);
}
