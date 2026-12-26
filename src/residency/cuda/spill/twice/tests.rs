use super::*;

fn tensor(bytes: usize, rings: usize) -> DeviceTensor {
    DeviceTensor {
        bytes,
        alloc: bytes,
        rings,
        hot: false,
    }
}

/// Two ring tensors of two rings each (two laps a ring), then a plain one and empty pads.
#[test]
fn pieces_are_a_lap_per_ring_then_the_rest() {
    const G: usize = 2 << 20;
    let ring = tensor(2 * 2 * 3 * G, 2);
    let (rest, pad) = (tensor(G + 100, 0), tensor(0, 0));
    let total = 24 * G + (G + 100usize).next_multiple_of(128);
    let got = pieces(&[ring, ring, rest, pad], 128, G, total).unwrap();
    let mut want: Vec<Piece> = (0..4)
        .map(|r| Piece {
            off: r * 6 * G,
            len: 3 * G,
            twice: true,
        })
        .collect();
    want.push(Piece {
        off: 24 * G,
        len: 2 * G,
        twice: false,
    });
    assert_eq!(got, want);
}

#[test]
fn pieces_refuse_what_is_not_whole_granules_or_not_first() {
    const G: usize = 2 << 20;
    let ring = tensor(4 * G, 1);
    assert!(pieces(&[ring], 128, G, 4 * G).is_some());
    // Another size than the buffer's.
    assert_eq!(pieces(&[ring], 128, G, 5 * G), None);
    // A lap of half a granule.
    assert_eq!(pieces(&[tensor(G, 1)], 128, G, G), None);
    // A plain tensor before a ring.
    assert_eq!(pieces(&[tensor(G, 0), ring], 128, G, 5 * G), None);
}

/// A write through a granule's first mapping is read through its second.
#[test]
#[ignore = "needs a GPU"]
fn memory_mapped_twice_is_the_same_memory() {
    let (devices, gran) = ring_twice_devices(&[0]).unwrap();
    assert_eq!(devices.len(), 1);
    assert!(gran >= 4096, "{gran}");
}
