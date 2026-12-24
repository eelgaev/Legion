use super::Inside::{Between, Cut, Graph};
use super::{IntervalNote, chunk_end};
use crate::engine::saved_states::Kind::{Anchor, Spaced};
use crate::engine::saved_states::save_points;
use crate::model::core::KV_BLOCK;

#[test]
fn without_captures_every_point_ends_the_chunk() {
    let saves = [(1024, Spaced), (2048, Spaced), (2368, Anchor)];
    assert_eq!(chunk_end(&saves, 0, 4096, Cut), 1024);
    assert_eq!(chunk_end(&saves[1..], 1024, 4096, Cut), 2048);
    assert_eq!(chunk_end(&saves[2..], 2048, 4096, Cut), 2368);
    // A point at or past the planned end leaves it.
    assert_eq!(chunk_end(&saves, 0, 1024, Cut), 1024);
    assert_eq!(chunk_end(&[], 0, 4096, Cut), 4096);
}

#[test]
fn spaced_points_inside_the_chunk_are_captured_anchors_still_cut() {
    let saves = [(1024, Spaced), (2048, Spaced), (2368, Anchor)];
    assert_eq!(chunk_end(&saves, 0, 4096, Graph), 2368);
    assert_eq!(chunk_end(&saves[..2], 0, 4096, Graph), 4096);
}

#[test]
fn points_the_step_cannot_split_at_cut() {
    // 924 tokens into a chunk from 100: not a multiple of 64.
    assert_eq!(chunk_end(&[(1024, Spaced)], 100, 4096, Graph), 1024);
    // 32 tokens before the planned end: the last piece would be too short. Cut there; the
    // earlier point is then inside the shorter chunk.
    let saves = [(1024, Spaced), (4064, Spaced)];
    assert_eq!(chunk_end(&saves, 0, 4096, Graph), 4064);
    // Cutting at a point can leave an earlier one too close to the new end: cut again.
    let saves = [(4032, Spaced), (4064, Spaced)];
    assert_eq!(chunk_end(&saves, 0, 4096, Graph), 4032);
}

/// #649's report: 119,040 tokens, a point every 4,096, micro-chunks of 3,072. The points used to
/// cut the step into 30.
#[test]
fn spaced_points_between_micro_chunks_do_not_cut() {
    let saves = save_points(119_044, 0, 0, KV_BLOCK, 4096);
    assert_eq!(saves.len(), 30);
    assert_eq!(chunk_end(&saves, 0, 119_044, Cut), 4096);
    // Only the prompt's last full block ends the step, as without the interval.
    let plain = save_points(119_044, 0, 0, KV_BLOCK, 0);
    assert_eq!(chunk_end(&plain, 0, 119_044, Cut), 119_040);
    assert_eq!(chunk_end(&saves, 0, 119_044, Between(3072)), 119_040);
}

/// A chunk of one graph has no micro-chunk start to save at: it still ends at the point.
#[test]
fn a_chunk_of_one_micro_chunk_ends_at_its_points() {
    let saves = [(1024, Spaced), (4096, Anchor)];
    assert_eq!(chunk_end(&saves, 0, 3072, Between(3072)), 1024);
    assert_eq!(chunk_end(&saves, 0, 8192, Between(3072)), 4096);
    // An anchor that leaves a chunk of one graph.
    let saves = [(1024, Spaced), (2048, Anchor)];
    assert_eq!(chunk_end(&saves, 0, 8192, Between(3072)), 1024);
}

fn note() -> IntervalNote {
    IntervalNote {
        interval: 4096,
        step: 262_144,
        capture_cut: false,
        graph: false,
        between: false,
        host_only: true,
        parallel: false,
    }
}

#[test]
fn the_startup_line_warns_only_where_points_cut_steps() {
    let line = |n: IntervalNote| n.line();
    let (warn, text) = line(note()).unwrap();
    assert!(warn && text.contains("at most 4096 tokens instead of up to 262144"));
    assert!(text.contains("--prefix-states-vram"));
    let tp = IntervalNote {
        parallel: true,
        ..note()
    };
    assert!(line(tp).unwrap().1.contains("several ranks"));
    let between = IntervalNote {
        between: true,
        ..note()
    };
    assert!(!line(between).unwrap().0);
    let cut = IntervalNote {
        between: true,
        capture_cut: true,
        ..note()
    };
    assert!(line(cut).unwrap().0);
    // Saved in the graph, no interval, or steps no longer than the interval: nothing to say.
    for quiet in [
        IntervalNote {
            graph: true,
            ..note()
        },
        IntervalNote {
            interval: 0,
            ..note()
        },
        IntervalNote {
            step: 4096,
            ..note()
        },
    ] {
        assert!(line(quiet).is_none());
    }
}
