//! A CUDA graph ggml cannot instantiate for lack of VRAM runs anyway (#1401).
//!
//! ggml-cuda instantiates a CUDA graph for every new step shape (and again after ~10 s unused)
//! and aborts when `cudaGraphInstantiate` fails. The memory an instantiation takes is not a
//! buffer Legion allocates, so the slots' shared VRAM cannot be given back before it the way it
//! is for compute buffers: on a GPU filled to the reserve, a chat after four 61K prompts on two
//! V100s aborted there with 9-16 MiB free.
//!
//! Legion wraps ggml's calls instead (GNU ld `--wrap`, `build/cuda_wrap.rs`; the pinned ggml
//! stays untouched): an instantiation that runs out of memory gives the slots' shared VRAM
//! back on that GPU (taken again at idle) and is tried once more. Where that fails too, the
//! step runs without a CUDA graph: ggml gets a stand-in handle, and its launches replay the
//! captured graph's nodes on the stream one by one, in an order that keeps every dependency
//! (the same kernels with the same arguments: outputs do not change, only the launch cost
//! does). Now and then a launch tries the instantiation again.
//!
//! Without such a failure the wrappers only pass the calls on (one relaxed atomic load per
//! graph launch).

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
