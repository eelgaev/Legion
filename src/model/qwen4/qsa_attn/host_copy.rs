//! A prompt step's sparse attention over a KV pool with blocks in host memory (#1531): each layer
//! copies the host blocks its sequences hold to VRAM once, then reads them there.
//!
//! Read in place, every token fetches its picks over the link for itself, and neighbouring tokens
//! pick mostly the same positions: a 100K prompt of Qwen4-35B-A3B on an L40S, 40,448 of its
//! positions in host memory, read 100 GB a layer where those positions take 83 MB, and seven
//! eighths of the prompt's 80 seconds were that.
//!
//! The copy is a node of its own ([`table`]) whose memory is part of the step's compute buffer and
//! free again after the layer's attention. It holds the K and V of the copied blocks and a block
//! table in which those blocks' entries are `-1 - slot`; the attention reads that table instead of
//! the step's, and so gives the same bits. Kernels do the copy, not the copy engine: which blocks
//! it is stands in the step's table on the device, so the launch is the same for every step of a
//! shape, and the layer's own rows of this step have to be written first. It is the copy the dense
//! attention's staging makes ([`paged::copy_host_blocks`]).

#[cfg(feature = "cuda")]
use std::os::raw::c_void;

use crate::ggml::{ExternalOp, Tensor, ffi, types};
#[cfg(feature = "cuda")]
use crate::model::core::paged;
use crate::model::core::state::KvPool;
use crate::model::core::{AttnInputs, Group, GroupShape, Hparams, KV_BLOCK, Pass};

#[cfg(test)]
pub(super) mod tests;

/// Host blocks a group's copy grows by, so that a long prompt's chunks share graphs.
const PAD: usize = 64;

/// The node's K and V start on multiples of this many bytes.
const ALIGN: usize = 256;

static HOST_COPY: ExternalOp = ExternalOp {
    name: "qsa_host_copy",
    cpu: |_, _, _| unreachable!("a KV pool with a host tier is on a GPU"),
    #[cfg(feature = "cuda")]
    cuda: Some(cuda_copy),
    #[cfg(not(feature = "cuda"))]
    cuda: None,
};

/// Whether the prompt kernels of CUDA device `device` read copies: the sm_80+ F16 ones, which the
/// launcher picks at head size 256 where the build has their code.
pub(crate) fn supported(hp: &Hparams, device: usize) -> bool {
    #[cfg(feature = "cuda")]
    // SAFETY: a query of the device.
    let kernels = unsafe { super::cuda::legion_qsa_attn_mma256(device as i32) == 1 };
    #[cfg(not(feature = "cuda"))]
    let kernels = {
        let _ = device;
        false
    };
    kernels && hp.head_dim == 256
}

/// The host blocks group `g` of shape `sh` copies per layer ([`GroupShape::host_copy`]), padded: all
/// its sequences hold. 0 without any, for groups that write (one token a sequence, or a verify
/// group, however many rows they have together), for steps the decode kernels take, and for a step
/// of so few tokens that it reads less than two copies' worth of them (each token reads `top` of
/// its sequence's positions, spread over host memory and VRAM alike).
pub(crate) fn blocks(g: &Group<'_>, sh: &GroupShape, kv: &KvPool) -> usize {
    if sh.table == 0 || sh.n_pool == 0 || sh.tokens() as i64 <= super::DECODE_TOKENS {
        return 0;
    }
    if sh.verify || sh.n_tok == 1 {
        return 0;
    }
    let ends = g.seqs.iter().map(|s| s.n_past + sh.n_tok);
    if !worth(sh.n_tok, ends, kv.sparse_top()) {
        return 0;
    }
    let first = kv.hbm_blocks() as u32;
    let mut host = 0;
    for s in &g.seqs {
        let end = s.n_past + sh.n_tok;
        let held = &s.blocks[..end.div_ceil(KV_BLOCK).min(s.blocks.len())];
        host += held.iter().filter(|&&b| b >= first).count();
    }
    host.next_multiple_of(PAD)
}

/// Whether sequences of `ends` positions, each with `n_tok` tokens that attend to `top` positions,
/// read at least twice what they hold, all together: the copy takes every sequence's blocks.
fn worth(n_tok: usize, ends: impl Iterator<Item = usize>, top: usize) -> bool {
    let (mut reads, mut held) = (0, 0);
    for end in ends {
        reads += n_tok * top.min(end);
        held += end;
    }
    reads >= 2 * held
}

/// The host blocks a layer over the pool `kv` copies for a group of shape `sh`: the shape's, or 0
/// where `kv`'s device has no kernels that read copies. A pipeline's stages share the first one's
/// shape, and their GPUs can differ.
fn slots(sh: &GroupShape, kv: &KvPool) -> usize {
    if kv.sparse_top() == 0 {
        0
    } else {
        sh.host_copy
    }
}

/// Where a node's parts are, in bytes from its start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Layout {
    /// I32: the pool block of each of the table's entries (`paged_piece_build`'s walk), then the
    /// entries per sequence, the blocks copied and each slot's pool block.
    walk: usize,
    k: usize,
    v: usize,
    bytes: usize,
}

/// The parts of a node for `slots` blocks of `k_cell` and `v_cell` bytes a position and a table of
/// `width` entries for each of `n_seqs` sequences, which it starts with.
fn layout(width: usize, n_seqs: usize, slots: usize, k_cell: usize, v_cell: usize) -> Layout {
    let walk = 4 * width * n_seqs;
    let k = (walk + 4 * (width * n_seqs + n_seqs + 1 + slots)).next_multiple_of(ALIGN);
    let v = (k + slots * KV_BLOCK * k_cell).next_multiple_of(ALIGN);
    let bytes = (v + slots * KV_BLOCK * v_cell).next_multiple_of(ALIGN);
    Layout { walk, k, v, bytes }
}

/// Parameters of the node: the copied blocks at most, the pool's first host block and the group's
/// tokens per sequence.
const P_SLOTS: usize = 0;
const P_FIRST: usize = 1;
const P_TOKENS: usize = 2;

/// The block table group `gi`'s sparse attention over the pools `k`, `v` reads: where the layer
/// copies host blocks ([`slots`]) that of its copies, else the step's `table`. Made after the
/// layer's K and V of the step are written, as the attention itself.
pub(crate) fn table<'a>(
    pass: &Pass<'a>,
    gi: usize,
    [k, v]: [Tensor<'a>; 2],
    table: Tensor<'a>,
) -> Tensor<'a> {
    let (_, sh) = pass.groups().nth(gi).expect("group index");
    let AttnInputs::Paged { n_past, .. } = pass.attn[gi] else {
        return table;
    };
    let slots = slots(sh, pass.kv);
    if slots == 0 {
        return table;
    }
    node(
        pass.ctx,
        [k, v],
        table,
        n_past,
        slots,
        pass.kv.hbm_blocks(),
        sh.n_tok,
    )
}

/// [`table`]'s node for at most `slots` host blocks, those from `first` on.
pub(super) fn node<'a>(
    ctx: &'a crate::ggml::Context,
    [k, v]: [Tensor<'a>; 2],
    table: Tensor<'a>,
    n_past: Tensor<'a>,
    slots: usize,
    first: usize,
    n_tok: usize,
) -> Tensor<'a> {
    let [width, n_seqs, ..] = table.ne();
    let l = layout(width as usize, n_seqs as usize, slots, k.nb()[1], v.nb()[1]);
    let node = ctx.external_with(
        &HOST_COPY,
        types::I32,
        [(l.bytes / 4) as i64, 1, 1, 1],
        &[k, v, table, n_past],
        &[slots as i32, first as i32, n_tok as i32],
    );
    ctx.view_2d(node, [width, n_seqs], table.nb()[1], 0)
}

/// `node`'s operands and layout.
///
/// # Safety
/// `node` is a [`HOST_COPY`] node.
unsafe fn parts(node: &ffi::ggml_tensor) -> (Layout, [i32; 3]) {
    let p = crate::ggml::external_params(node);
    // SAFETY: the caller's; its sources are valid tensors.
    let (k, v, table) = unsafe { (&*node.src[0], &*node.src[1], &*node.src[2]) };
    let l = layout(
        table.ne[0] as usize,
        table.ne[1] as usize,
        p[P_SLOTS] as usize,
        k.nb[1],
        v.nb[1],
    );
    (l, [p[P_SLOTS], p[P_FIRST], p[P_TOKENS]])
}

/// The copied K and V whose slots the entries of `table` below 0 are; `None` for a step's own
/// table.
///
/// # Safety
/// `table` is a valid, allocated tensor.
pub(super) unsafe fn of_table(table: &ffi::ggml_tensor) -> Option<(*const u8, *const u8)> {
    // SAFETY: a view's source is a valid tensor, a node of this op allocated with its layout.
    unsafe {
        let node = table.view_src.as_ref()?;
        if !crate::ggml::op_of(node).is_some_and(|op| std::ptr::eq(op, &HOST_COPY)) {
            return None;
        }
        let (l, _) = parts(node);
        let at = node.data as *const u8;
        Some((at.add(l.k), at.add(l.v)))
    }
}

#[cfg(feature = "cuda")]
unsafe fn cuda_copy(dst: &ffi::ggml_tensor, stream: *mut c_void) -> Result<(), String> {
    // SAFETY: a node made by `node`: device tensors of the stream's device, its memory laid out by
    // `layout`.
    unsafe {
        let (l, [slots, first, n_tok]) = parts(dst);
        let (k, v, table) = (&*dst.src[0], &*dst.src[1], &*dst.src[2]);
        let at = dst.data as *mut u8;
        paged::copy_host_blocks(
            &paged::HostBlocks {
                k: k.data as *const u8,
                v: v.data as *const u8,
                k_cell: k.nb[1],
                v_cell: v.nb[1],
                table: table.data as *const i32,
                table_width: table.ne[0] as usize,
                n_seqs: table.ne[1] as usize,
                n_past: (*dst.src[3]).data as *const i32,
                n_tok: n_tok as usize,
                first: first as usize,
                slots: slots as usize,
                entries: at as *mut i32,
                walk: at.add(l.walk) as *mut i32,
                k_copy: at.add(l.k),
                v_copy: at.add(l.v),
            },
            stream,
        )
        .map_err(|e| format!("qsa_host_copy: {e}"))
    }
}
