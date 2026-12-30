//! A CUDA graph ggml cannot instantiate for lack of VRAM runs anyway (#1401).
//!
//! ggml-cuda instantiates a CUDA graph for every new step shape (and again after ~10 s unused)
//! and aborts when `cudaGraphInstantiate` fails. The memory an instantiation takes is not a
//! buffer Legion allocates, so nothing can plan for it: Gemma 4 31B on two V100s, `--tp 2`,
//! goes down to 7 MiB free under mixed load.
//!
//! Legion wraps ggml's calls (GNU ld `--wrap`, `build/cuda_wrap.rs`; the pinned ggml stays
//! untouched). Where an instantiation runs out of memory, the step runs without a CUDA graph:
//! ggml gets a stand-in handle, and its launches replay the captured graph's nodes on the
//! stream one by one, in an order that keeps every dependency (the same kernels with the same
//! arguments: outputs do not change, only the launch cost does). Now and then a launch tries
//! the instantiation again.
//!
//! The driver is not asked at all while the GPU is nearly full ([`has_room`], #1523).
//!
//! Without such a failure the wrappers only pass the calls on (one relaxed atomic load per
//! graph launch). Stage graphs (`stage_graph`) instantiate with
//! `cudaGraphInstantiateWithFlags`, which is not wrapped: they handle a refusal themselves.

#[cfg(feature = "cuda")]
mod cuda;
#[cfg(test)]
mod tests;

/// Nodes `0..n` in an order where each edge's `from` runs before its `to`, among the nodes
/// ready the lowest index first (a captured graph's nodes are numbered in capture order).
/// `None` on a cycle or an edge naming no node.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn topo_order(n: usize, edges: &[(usize, usize)]) -> Option<Vec<usize>> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    let mut deps = vec![0usize; n];
    let mut next: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &(from, to) in edges {
        if from >= n || to >= n {
            return None;
        }
        deps[to] += 1;
        next[from].push(to);
    }
    let mut ready: BinaryHeap<Reverse<usize>> =
        (0..n).filter(|&i| deps[i] == 0).map(Reverse).collect();
    let mut out = Vec::with_capacity(n);
    while let Some(Reverse(i)) = ready.pop() {
        out.push(i);
        for &j in &next[i] {
            deps[j] -= 1;
            if deps[j] == 0 {
                ready.push(Reverse(j));
            }
        }
    }
    (out.len() == n).then_some(out)
}

/// Free VRAM below which a graph is not instantiated: as much as a step's compute buffer leaves
/// free ([`super::pool_room::GROWTH_ROOM_MIN`]).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const ROOM: usize = super::pool_room::GROWTH_ROOM_MIN;

/// Whether the driver is asked for an executable graph on a GPU with `free` bytes free.
///
/// A refusal is not harmless: a full GPU refuses thousands of them, one per step shape and
/// retry, and of 34 fresh Gemma 4 31B servers (`--tp 2`, two V100s, driver 550.54.15) kept full,
/// one hung in a graph launch, one computed NaN and one crashed inside libcuda right after a
/// refusal. The largest instantiation seen took 4 MiB.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn has_room(free: usize) -> bool {
    free >= ROOM
}

/// How often a step running without its CUDA graph tries the instantiation again: every this
/// many launches (an instantiation of a few thousand nodes takes milliseconds).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) const RETRY_EVERY: u64 = 256;

/// Whether launch number `launches` (from 1) of a graph running without its CUDA graph tries
/// the instantiation again.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn retry_now(launches: u64) -> bool {
    launches > 0 && launches.is_multiple_of(RETRY_EVERY)
}
