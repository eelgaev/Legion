use super::*;

#[test]
fn every_expert_belongs_to_one_rank() {
    for n in [2usize, 7, 8, 512] {
        let (a, b) = (own_range(0, n), own_range(1, n));
        assert_eq!((a.start, a.end, b.end), (0, b.start, n as u32));
        assert!(!a.is_empty() && !b.is_empty());
    }
}

/// Every half a rank reads has an id of its own: a slot for a cached one, else a staged place, the
/// rank's own halves first, then the other rank's of all of its experts.
#[test]
fn each_half_has_its_own_place() {
    let (n, n_slots, first) = (8usize, 3usize, 2usize);
    // Experts 1, 5 and 6 in the slots 0, 1 and 2, of which a lend keeps the first two.
    let mut table: Vec<i32> = (0..n as i32).map(|e| n_slots as i32 + e).collect();
    table[1] = 0;
    table[5] = 1;
    for rank in 0..2 {
        let own = own_range(rank, n);
        let p = plan(&table, n_slots, first, &own, rank);
        let cached = if rank == 0 { 1 } else { 5 };
        assert!(!p.miss.contains(&cached) && p.miss.len() == 3);
        let mut seen = Vec::new();
        for e in 0..n as u32 {
            let [a, b] = [p.map[2 * e as usize], p.map[2 * e as usize + 1]];
            if !own.contains(&e) {
                assert_eq!([a, b], [-1, -1], "expert {e} is the other rank's");
                continue;
            }
            let (mine, theirs) = if rank == 0 { (a, b) } else { (b, a) };
            if e == cached {
                assert_eq!(mine, table[e as usize]);
            } else {
                let i = p.miss.iter().position(|&m| m == e).unwrap();
                assert_eq!(mine, (first + i) as i32);
            }
            let i = (e - own.start) as usize;
            assert_eq!(theirs, (first + p.miss.len() + i) as i32);
            seen.extend([a, b]);
        }
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), 2 * own.len(), "two halves in one place");
        // Never more staged halves than a step by rows stages without a slot.
        assert!(p.miss.len() + own.len() <= n);
    }
}

#[test]
fn in_place_reads_both_stacks_by_expert() {
    let own = own_range(1, 4);
    assert_eq!(plan_in_place(4, &own), [-1, -1, -1, -1, 2, 2, 3, 3]);
}
