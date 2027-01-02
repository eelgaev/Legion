use super::*;
use crate::ggml::{Context, ffi, types};

const MIB: usize = 1 << 20;
/// A row of 1,024 values, Gemma 4 31B's half of a layer's keys: F16, q8_0, q4_0.
const ROWS: [(ffi::ggml_type, usize); 3] =
    [(types::F16, 2048), (types::Q8_0, 1088), (types::Q4_0, 576)];

/// LEG-1551: a slot's chunks follow each other without a gap or an overlap from its VRAM rows'
/// last whole granule to its end, and the first `i` of them cover their rows.
#[test]
fn chunks_cover_their_rows_in_whole_granules() {
    let (gran, slot_rows) = (2 * MIB, 294_912);
    for (_, row) in ROWS {
        let (slot, chunk) = (slot_rows * row, LAZY_CHUNK_ROWS * row);
        assert_eq!(slot % gran, 0);
        for vram in [0, chunk, 3 * chunk] {
            let n = (slot - vram) / chunk;
            let mut end = vram / gran * gran;
            for i in 0..n {
                let (at, bytes) = chunk_span(vram, chunk, gran, i);
                assert_eq!(at, end);
                assert!(bytes >= gran && bytes % gran == 0);
                end = at + bytes;
                assert!(end >= vram + (i + 1) * chunk);
                assert!(end < vram + (i + 1) * chunk + gran);
            }
            assert_eq!(end, slot);
        }
    }
    // F16 as it was: every chunk 8 MiB, on its own rows.
    let f16 = LAZY_CHUNK_ROWS * 2048;
    assert_eq!(chunk_span(f16, f16, gran, 2), (3 * f16, f16));
}

/// LEG-1551: slots of every cache type backed as they fill keep their rows when they grow and
/// when a neighbour comes and goes, and read as zeros where nothing is backed.
#[test]
#[ignore = "needs a GPU"]
fn lazy_slots_of_every_type_keep_their_rows() {
    if tp_tier_devices(&[0], 0, 0, false, false, 0).is_err() {
        println!("skipped: no mapped host memory here");
        return;
    }
    const SLOT: usize = 32_768;
    let pattern = |seed: usize, n: usize| -> Vec<u8> {
        (0..n)
            .map(|i| (i * 31 + i / 4093 + seed) as u8 | 1)
            .collect()
    };
    for (ty, row) in ROWS {
        for hbm in [0, LAZY_CHUNK_ROWS] {
            let dev = tp_tier_devices(&[0], hbm, SLOT, false, true, 0).unwrap()[0];
            let ctx = Context::new(1, 0);
            let t = ctx.new_tensor(ty, &[1024, 3 * SLOT as i64]);
            ctx.alloc_tensors(dev.buffer_type()).unwrap();
            let slot = SLOT * row;
            let part = |s: usize, from: usize, to: usize| {
                t.bytes()[s * slot + from * row..s * slot + to * row].to_vec()
            };
            let zero = |b: Vec<u8>| b.iter().all(|&x| x == 0);
            tp_tier_back(0, 5000, 0).unwrap();
            tp_tier_back(1, SLOT, 0).unwrap();
            let (a, b) = (pattern(1, 8192 * row), pattern(2, slot));
            t.set_bytes_at(0, &a);
            t.set_bytes_at(slot, &b);
            assert!(part(0, 0, 8192) == a && part(1, 0, SLOT) == b, "{ty:?}");
            assert!(zero(part(2, hbm, SLOT)), "{ty:?}");
            // Longer: its rows stay, the new ones are zeros until written.
            tp_tier_back(0, 20_000, 0).unwrap();
            assert!(part(0, 0, 8192) == a, "{ty:?}");
            assert!(zero(part(0, 8192, 20_480)), "{ty:?}");
            let c = pattern(3, 20_480 * row);
            t.set_bytes_at(0, &c);
            assert!(part(1, 0, SLOT) == b, "{ty:?}");
            // Given back: zeros past its VRAM rows, the neighbours as they were.
            tp_tier_trim(1).unwrap();
            assert!(zero(part(1, hbm, SLOT)), "{ty:?}");
            assert!(part(0, 0, 20_480) == c, "{ty:?}");
            assert!(zero(part(2, hbm, SLOT)) && !tp_tier_torn(), "{ty:?}");
        }
    }
}
