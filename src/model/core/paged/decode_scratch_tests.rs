//! The one-token scratch ([`decode_scratch`]).

use super::*;

#[test]
fn scratch_keeps_its_splits_and_gains_room_on_a_v100() {
    // Everywhere else as it always was.
    assert_eq!(decode_scratch(128, 16, 2, 1, false), [130, 32, 16, 1]);
    assert_eq!(decode_scratch(256, 24, 4, 8, false), [258, 16, 24, 8]);
    // One user of 2 kv heads: room for 512 splits.
    assert_eq!(decode_scratch(128, 16, 2, 1, true), [130, 32, 16, 16]);
    assert_eq!(decode_scratch(256, 32, 4, 1, true), [258, 32, 32, 8]);
    for (kv, seqs) in [(1, 1), (2, 3), (4, 8), (16, 1), (16, 64)] {
        let (old, new) = (
            decode_scratch(128, 64, kv, seqs, false),
            decode_scratch(128, 64, kv, seqs, true),
        );
        // A launch that reads its split count from the shape sees the same one.
        assert_eq!(old[..3], new[..3]);
        let room = (new[1] * new[3]) as usize / seqs;
        assert!(room >= 8 && room * kv * seqs >= 512, "{kv} {seqs}: {room}");
    }
}

/// The V100 kernel's split counts: whole rounds of the GPU, at most a tenth of it idle, and no
/// more splits than the longest one needs.
#[cfg(feature = "cuda")]
#[test]
fn v100_splits_fill_the_gpu() {
    // SAFETY: arithmetic on its arguments.
    let fill = |slots, units, room, blocks| unsafe {
        legion_paged_attn_fill_splits(slots, units, room, blocks)
    };
    // One round where it divides well: 2 kv heads on 400 slots, 4 on 240, 32 on 240 (93% used).
    assert_eq!(fill(400, 2, 512, 1000), 200);
    assert_eq!(fill(240, 4, 512, 600), 60);
    assert_eq!(fill(240, 32, 512, 700), 7);
    // One round of 64 would leave a fifth idle, of 128 half of it: more rounds.
    assert_eq!(fill(240, 64, 512, 700), 7);
    assert_eq!(fill(240, 128, 512, 700), 7);
    // More CTAs a split than the GPU holds.
    assert_eq!(fill(800, 1024, 512, 300), 3);
    // 50 splits of 64 blocks would take two blocks' time as well.
    assert_eq!(fill(800, 16, 512, 64), 32);
    // Never past the scratch or the blocks, never less than one.
    assert_eq!(fill(400, 2, 32, 1024), 32);
    assert_eq!(fill(400, 2, 512, 5), 5);
    assert_eq!(fill(400, 2, 512, 1), 1);
    assert_eq!(fill(160, 100_000, 8, 64), 1);
}
