//! Moving a kept tree path's keys together after its verify step ([`crate::model::core::tree`], #1494).

use super::Executor;
use crate::ggml::Backend;
#[cfg(feature = "cuda")]
use crate::ggml::Tensor;
use crate::model::core::state::KvPool;
use crate::model::core::tree::path_moves;
use crate::model::core::{KV_BLOCK, ModelError};

/// The kept rows of one sequence's tree.
#[derive(Debug, Clone)]
pub struct TreeKeep<'b> {
    /// The sequence's KV blocks and ring, as its step had them ([`crate::model::core::SeqInput`]).
    pub blocks: &'b [u32],
    pub ring: usize,
    /// The root's position.
    pub n_past: usize,
    /// The kept rows from the root down ([`crate::model::core::tree::TreeRows::path`]).
    pub path: &'b [usize],
}

/// A move of one key: from and to cells of the caches, then of the ring caches (0 without).
pub(in crate::model::core) type Move = [u32; 4];

/// The most tensors and moves of a launch (the kernel's parameter arrays).
#[cfg(feature = "cuda")]
const TENSORS: usize = 128;
#[cfg(feature = "cuda")]
const MOVES: usize = 32;

#[cfg(feature = "cuda")]
static MODULE: crate::ptx::Module =
    crate::ptx::Module::new("kv_moves", include_str!("../../../cuda/ptx/kv_moves.ptx"));

impl Executor {
    /// Moves the keys of every kept path's rows to the positions after its root's, one after
    /// another, in every layer's cache: from then on the sequences are ordinary ones of
    /// `n_past + path.len()` positions. Queued behind the last step on the GPU; the next step
    /// runs after it. One stage on this machine only; keys in its host tier move too.
    pub fn keep_tree_paths(&mut self, keeps: &[TreeKeep<'_>]) -> Result<(), ModelError> {
        if self.tp.is_some() || self.remote.is_some() || self.stages.len() != 1 {
            return Err(ModelError::Node(
                "draft trees run on one GPU, not over a layer split or ranks".into(),
            ));
        }
        let s = &mut self.stages[0];
        for k in keeps {
            s.kv.move_cells(&s.backend, &moves(&s.kv, k))?;
        }
        Ok(())
    }
}

/// The cells of `k`'s moves, in order.
fn moves(kv: &KvPool, k: &TreeKeep<'_>) -> Vec<Move> {
    let cell = |p: usize| (k.blocks[p / KV_BLOCK] as usize * KV_BLOCK + p % KV_BLOCK) as u32;
    let ring = |p: usize| kv.ring().map_or(0, |r| r.cell(k.ring, p) as u32);
    (path_moves(k.path).into_iter())
        .map(|(from, to)| (k.n_past + from, k.n_past + to))
        .map(|(a, b)| [cell(a), cell(b), ring(a), ring(b)])
        .collect()
}

impl KvPool {
    /// Copies cells to cells in every cache tensor, `moves` in order.
    pub(in crate::model::core) fn move_cells(
        &self,
        backend: &Backend,
        moves: &[Move],
    ) -> Result<(), ModelError> {
        if moves.is_empty() {
            return Ok(());
        }
        let tensors = self.cell_tensors().map_err(ModelError::Node)?;
        #[cfg(feature = "cuda")]
        if let Some(stream) = backend.cuda_launch_stream() {
            // SAFETY: the pool's own tensors on this backend's device, cells of its blocks; the
            // stream orders the launch between the steps.
            return unsafe { launch(&tensors, moves, stream) }.map_err(ModelError::Node);
        }
        let _ = backend;
        for (t, ring) in tensors {
            let row = t.nb()[1];
            for m in moves {
                let [from, to] = if ring { [m[2], m[3]] } else { [m[0], m[1]] };
                t.copy_bytes_to(from as usize * row, t, to as usize * row, row);
            }
        }
        Ok(())
    }
}

/// # Safety
/// `tensors` are cache tensors in memory of the current device, `stream` a stream of it, and
/// every cell of `moves` is inside them.
#[cfg(feature = "cuda")]
unsafe fn launch(
    tensors: &[(Tensor<'_>, bool)],
    moves: &[Move],
    stream: *mut std::ffi::c_void,
) -> Result<(), String> {
    use std::ffi::c_void;
    let f = crate::ptx::function(&MODULE, "legion_kv_moves")?;
    // The cells' bytes differ where layers' heads do: a launch per width.
    let mut widths: Vec<usize> = tensors.iter().map(|(t, _)| t.nb()[1]).collect();
    widths.sort_unstable();
    widths.dedup();
    for row in widths {
        // A host tier's cells are in the GPU's address range of the tensor as well.
        // SAFETY: allocated tensors.
        let bases: Vec<u64> = (tensors.iter())
            .filter(|(t, _)| t.nb()[1] == row)
            .map(|(t, ring)| unsafe { (*t.raw()).data } as u64 | u64::from(*ring))
            .collect();
        if row % 16 != 0 || bases.iter().any(|b| b % 16 > 1) {
            return Err(format!(
                "KV cells of {row} bytes do not move in 16-byte units"
            ));
        }
        for bases in bases.chunks(TENSORS) {
            for moves in moves.chunks(MOVES) {
                let mut b = [0u64; TENSORS];
                b[..bases.len()].copy_from_slice(bases);
                let mut m = [[0u32; 4]; MOVES];
                m[..moves.len()].copy_from_slice(moves);
                let (mut n, mut row) = (moves.len() as u32, row as u32);
                let mut args = [
                    b.as_mut_ptr().cast::<c_void>(),
                    m.as_mut_ptr().cast(),
                    (&raw mut n).cast(),
                    (&raw mut row).cast(),
                ];
                let grid = [bases.len() as u32, row.div_ceil(16 * 32), 1];
                // SAFETY: the kernel's four parameters; the addresses as the caller promises.
                unsafe { crate::ptx::launch(f, grid, [32, 1, 1], 0, stream, &mut args) }?;
            }
        }
    }
    Ok(())
}
