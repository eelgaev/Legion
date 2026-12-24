use super::*;

const MIB: usize = 1 << 20;

/// #648's buffer: GPU 2's, 1908 MiB of VRAM and 32 MiB of host memory, mapped for GPUs 1 and 3.
const SPILLED: Mapped = Mapped {
    base: 1 << 40,
    size: 1940 * MIB,
    vram: 1908 * MIB,
    device: 2,
    peers: 0b1010,
};

fn mapped(m: Mapped, off: usize) -> End {
    End {
        at: m.base + off,
        gpu: Some(m.device),
        map: Some(m),
    }
}

fn plain(gpu: Option<usize>) -> End {
    End {
        at: 1 << 30,
        gpu,
        map: None,
    }
}

fn piece(off: usize, bytes: usize, bounce: bool) -> Piece {
    Piece { off, bytes, bounce }
}

/// The residual of 3072 tokens over the end of the VRAM part, to a GPU with access: the VRAM
/// part goes directly, the host part through pinned memory. The same the other way round.
#[test]
fn a_straddling_copy_to_a_peer_is_cut_at_the_vram_end() {
    let at = mapped(SPILLED, 1800 * MIB);
    let want = vec![piece(0, 108 * MIB, false), piece(108 * MIB, 12 * MIB, true)];
    let to = pieces(plain(Some(3)), at, 120 * MIB);
    assert_eq!(to.as_ref(), Some(&want));
    assert_eq!(pieces(at, plain(Some(3)), 120 * MIB), Some(want));
}

/// A GPU the range is not mapped for gets nothing directly.
#[test]
fn without_access_every_piece_goes_through_the_host() {
    let at = mapped(SPILLED, 1800 * MIB);
    let p = pieces(plain(Some(4)), at, 120 * MIB).unwrap();
    assert_eq!(p.len(), 2);
    assert!(p.iter().all(|p| p.bounce));
}

/// All in VRAM a peer reaches: one direct copy, as before.
#[test]
fn vram_alone_stays_one_direct_copy() {
    let p = pieces(plain(Some(1)), mapped(SPILLED, 0), 120 * MIB);
    assert_eq!(p, Some(vec![piece(0, 120 * MIB, false)]));
    // Up to the VRAM's last byte.
    let p = pieces(plain(Some(1)), mapped(SPILLED, 1788 * MIB), 120 * MIB);
    assert_eq!(p, Some(vec![piece(0, 120 * MIB, false)]));
}

/// On one GPU, or to host memory, nothing needs the way round.
#[test]
fn copies_on_one_gpu_and_to_the_host_never_bounce() {
    for other in [Some(2), None] {
        let p = pieces(plain(other), mapped(SPILLED, 1900 * MIB), 40 * MIB);
        let want = vec![piece(0, 8 * MIB, false), piece(8 * MIB, 32 * MIB, false)];
        assert_eq!(p, Some(want));
    }
}

/// Both ends mapped: cut at both borders, and each end's access counts.
#[test]
fn two_mapped_ends_are_cut_at_both_borders() {
    let to = Mapped {
        base: 1 << 41,
        size: 100 * MIB,
        vram: 30 * MIB,
        device: 3,
        peers: 1 << 2,
    };
    let from = mapped(SPILLED, 1858 * MIB);
    let want = vec![
        piece(0, 30 * MIB, false),
        piece(30 * MIB, 20 * MIB, true),
        piece(50 * MIB, 20 * MIB, true),
    ];
    assert_eq!(pieces(mapped(to, 0), from, 70 * MIB), Some(want));
    // The destination not mapped for the source's GPU.
    let closed = Mapped { peers: 0, ..to };
    let p = pieces(mapped(closed, 0), from, 20 * MIB);
    assert_eq!(p, Some(vec![piece(0, 20 * MIB, true)]));
}

/// A copy past the end of a mapped buffer is refused, not rerouted.
#[test]
fn a_copy_past_the_end_has_no_pieces() {
    let at = mapped(SPILLED, 1900 * MIB);
    assert!(pieces(plain(Some(3)), at, 40 * MIB).is_some());
    assert_eq!(pieces(plain(Some(3)), at, 40 * MIB + 1), None);
    assert_eq!(pieces(at, plain(Some(2)), 41 * MIB), None);
}

#[test]
fn a_range_holds_its_first_byte_and_not_the_one_after_its_last() {
    assert!(SPILLED.holds(SPILLED.base));
    assert!(SPILLED.holds(SPILLED.base + SPILLED.size - 1));
    assert!(!SPILLED.holds(SPILLED.base + SPILLED.size));
    assert!(!SPILLED.holds(SPILLED.base - 1));
}

#[test]
fn the_forced_spill_reads_a_gpu_and_mebibytes() {
    assert_eq!(parse_forced("1:32"), Some((1, 32 * MIB)));
    for bad in ["", "1", "1:", "1:0", "x:32", "1:-3"] {
        assert_eq!(parse_forced(bad), None, "{bad}");
    }
}
