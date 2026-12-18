use super::*;

const MIB: usize = 1 << 20;

#[test]
fn fill_takes_round_robin_until_nothing_fits() {
    // Two tensors of 80 MiB chunks (one GPU's share of a 4,096-token chunk each).
    assert_eq!(
        plan_fill(500 * MIB, &[80 * MIB, 80 * MIB], &[100, 100]),
        [3, 3]
    );
    assert_eq!(
        plan_fill(160 * MIB, &[80 * MIB, 80 * MIB], &[100, 100]),
        [1, 1]
    );
    assert_eq!(
        plan_fill(79 * MIB, &[80 * MIB, 80 * MIB], &[100, 100]),
        [0, 0]
    );
    assert_eq!(plan_fill(0, &[80 * MIB], &[100]), [0]);
}

#[test]
fn fill_stops_at_most_and_lets_the_others_go_on() {
    assert_eq!(
        plan_fill(800 * MIB, &[80 * MIB, 80 * MIB], &[1, 100]),
        [1, 9]
    );
    // Smaller chunks take what a bigger one leaves.
    assert_eq!(
        plan_fill(100 * MIB, &[80 * MIB, 16 * MIB], &[10, 10]),
        [1, 1]
    );
    assert_eq!(
        plan_fill(100 * MIB, &[80 * MIB, 8 * MIB], &[10, 10]),
        [1, 2]
    );
    // A zero-byte chunk takes nothing (and never loops).
    assert_eq!(plan_fill(100 * MIB, &[0, 8 * MIB], &[10, 10]), [0, 10]);
}

#[test]
fn reclaim_frees_at_least_the_need_last_tensors_first() {
    let c = [80 * MIB, 80 * MIB];
    assert_eq!(plan_reclaim(1, &c, &[5, 5]), [0, 1]);
    assert_eq!(plan_reclaim(80 * MIB, &c, &[5, 5]), [0, 1]);
    assert_eq!(plan_reclaim(81 * MIB, &c, &[5, 5]), [1, 1]);
    assert_eq!(plan_reclaim(300 * MIB, &c, &[5, 5]), [2, 2]);
    assert_eq!(plan_reclaim(0, &c, &[5, 5]), [0, 0]);
    // Short of chunks: all of them, no more.
    assert_eq!(plan_reclaim(10_000 * MIB, &c, &[1, 2]), [1, 2]);
    assert_eq!(plan_reclaim(10 * MIB, &c, &[0, 0]), [0, 0]);
}

#[test]
fn reclaim_mirrors_fill() {
    // What a fill of a room took, a reclaim of the same room gives back.
    let c = [80 * MIB, 80 * MIB, 40 * MIB];
    let took = plan_fill(1000 * MIB, &c, &[100, 100, 100]);
    let bytes: usize = took.iter().zip(&c).map(|(n, c)| n * c).sum();
    assert_eq!(plan_reclaim(bytes, &c, &took), took);
}

#[test]
fn keep_is_the_reserve_the_unrun_buffers_and_the_fragmentation_reserve() {
    assert_eq!(keep(0, 0), FRAG_RESERVE);
    assert_eq!(keep(512 * MIB, 100 * MIB), 612 * MIB + FRAG_RESERVE);
    assert_eq!(keep(usize::MAX, 1), usize::MAX);
    assert_eq!(room(1000 * MIB, keep(0, 0)), 1000 * MIB - FRAG_RESERVE);
    assert_eq!(room(10 * MIB, keep(0, 0)), 0);
}

#[test]
fn lent_blocks_counts_the_most_chunks_a_tensor_took() {
    assert_eq!(lent_blocks(&[3, 2, 3], 256), 768);
    assert_eq!(lent_blocks(&[], 256), 0);
}

#[test]
fn cuda_indices_of_buffer_and_device_names() {
    assert_eq!(cuda_indices("CUDA1"), [1]);
    assert_eq!(cuda_indices("Meta(CUDA2,CUDA3)"), [2, 3]);
    assert_eq!(cuda_indices("CUDA10 CUDA2 CUDA10"), [2, 10]);
    assert!(cuda_indices("CUDA_Host").is_empty());
    assert!(cuda_indices("CPU").is_empty());
}

#[test]
fn reclaim_takes_every_free_chunk_before_moving_a_slot_s() {
    let c = [80 * MIB, 80 * MIB];
    // Tensor 1's pool is empty, tensor 0's holds enough: no slot chunk moves.
    assert_eq!(
        plan_reclaim_pooled_first(160 * MIB, &c, &[3, 0], &[2, 5]),
        (vec![2, 0], vec![0, 0])
    );
    // The pools hold one chunk: the slots give the rest.
    assert_eq!(
        plan_reclaim_pooled_first(240 * MIB, &c, &[1, 0], &[2, 5]),
        (vec![1, 0], vec![1, 1])
    );
    assert_eq!(
        plan_reclaim_pooled_first(80 * MIB, &c, &[0, 0], &[0, 0]),
        (vec![0, 0], vec![0, 0])
    );
}

#[test]
fn refill_keeps_the_measured_room_the_steps_do_not_hold() {
    let keep = 148 * MIB;
    // The load's idle state: 1,091 MiB free, 943 MiB of it the steps' measured room.
    let (room, idle) = (943 * MIB, 1091 * MIB);
    // Steps hold nothing past it, 512 MiB given back: all of the room stays free.
    assert_eq!(
        refill_keep(keep, room, idle, idle + 512 * MIB, 512 * MIB),
        keep + room
    );
    // They hold 300 MiB of it: the other 643 MiB stays free.
    assert_eq!(
        refill_keep(keep, room, idle, idle + 212 * MIB, 512 * MIB),
        keep + 643 * MIB
    );
}

#[test]
fn refill_keeps_a_give_back_s_room_once_the_steps_hold_more() {
    let keep = 148 * MIB;
    // After four 61K prompts on two V100s: 252 MiB free, 512 MiB given back, the steps
    // holding 1,351 MiB, more than the 943 MiB measured. The old refill took 104 MiB.
    let k = refill_keep(keep, 943 * MIB, 1091 * MIB, 252 * MIB, 512 * MIB);
    assert_eq!(k, keep + RECLAIM_MIN);
    assert_eq!(room(252 * MIB, k), 0);
    // Without a measured room (the load kept fixed margins): one give-back's worth.
    assert_eq!(refill_keep(keep, 0, 0, 900 * MIB, 0), keep + RECLAIM_MIN);
}

fn total(lend: usize, vram: usize, slots: &[(usize, usize)]) -> usize {
    unlent_chunks(lend, vram, slots).total()
}

#[test]
fn unlent_counts_a_short_tensor_s_chunks() {
    // 10 chunks lent; a tensor the fill left one short serves one from the host, held or not.
    assert_eq!(total(10, 10, &[(4, 4), (3, 3)]), 0);
    assert_eq!(total(10, 9, &[(0, 0), (0, 0)]), 1);
    assert_eq!(total(10, 9, &[(6, 6), (4, 3)]), 1);
}

#[test]
fn unlent_counts_held_chunks_a_give_back_moved_until_backed_again() {
    // A give-back moved one of slot 0's 6 lent chunks to the host and released it.
    assert_eq!(total(10, 9, &[(6, 5), (4, 4)]), 1);
    // A refill made the pool whole again: the slot's chunk is still on the host.
    assert_eq!(total(10, 10, &[(6, 5), (4, 4)]), 1);
    // Backed again (moved into VRAM) or trimmed: nothing owed.
    assert_eq!(total(10, 10, &[(6, 6), (4, 4)]), 0);
    assert_eq!(total(10, 10, &[(0, 0), (4, 4)]), 0);
    // 8 of 10 lent: the pool's 2 given back and one chunk moved from slot 0 to the host: that
    // one now, and the 2 lent chunks no slot holds yet when they are backed.
    assert_eq!(total(10, 7, &[(5, 4), (3, 3)]), 3);
}

#[test]
fn unlent_keeps_the_held_chunks_per_slot_and_the_most_of_any_tensor() {
    let a = unlent_chunks(10, 7, &[(5, 4), (3, 3)]);
    assert_eq!(
        a,
        Unlent {
            held: vec![1, 0],
            short: 3
        }
    );
    let mut m = unlent_chunks(10, 10, &[(5, 5), (3, 1)]);
    m.merge(&a);
    assert_eq!(
        m,
        Unlent {
            held: vec![1, 2],
            short: 3
        }
    );
    assert_eq!(m.total(), 3);
    assert_eq!(m.clone().scaled(4).total(), 12);
    let mut e = Unlent::default();
    e.merge(&m);
    assert_eq!(e, m);
}
