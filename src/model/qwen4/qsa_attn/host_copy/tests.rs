use super::*;
use crate::ggml::Backend;
use crate::model::core::KvTypes;
use crate::model::qwen4::qsa_attn::tests::Case;

/// Whether `backend`'s kernels read copies in case `c`: a prompt step at head size 256 over F16
/// caches on a GPU with the sm_80+ kernels.
pub(in super::super) fn reads_copies(backend: &Backend, c: &Case, types: KvTypes) -> bool {
    let device = backend
        .name()
        .strip_prefix("CUDA")
        .and_then(|d| d.parse().ok());
    let mut hp = super::super::tests::hparams(c.d as i64, c.n_head as i64, c.n_head_kv as i64);
    hp.head_dim = c.d as i64;
    types.is_f16()
        && c.tokens() as i64 > super::super::DECODE_TOKENS
        && device.is_some_and(|d| supported(&hp, d))
}

#[test]
fn parts_do_not_overlap() {
    for (width, seqs, slots) in [(1, 1, 64), (4096, 1, 640), (37, 5, 128)] {
        for cell in [512, 1024] {
            let l = layout(width, seqs, slots, cell, cell);
            assert_eq!(l.walk, 4 * width * seqs);
            assert!(l.k >= l.walk + 4 * (width * seqs + seqs + 1 + slots));
            assert!(l.v >= l.k + slots * KV_BLOCK * cell);
            assert!(l.bytes >= l.v + slots * KV_BLOCK * cell);
            assert_eq!((l.k % ALIGN, l.v % ALIGN), (0, 0));
        }
    }
}

#[test]
fn few_tokens_deep_in_a_text_read_in_place() {
    let worth = |n_tok, ends: &[usize]| super::worth(n_tok, ends.iter().copied(), 2048);
    // Each token reads 2,048 positions: 100 of them read 100K positions twice.
    assert!(!worth(65, &[100_000]));
    assert!(worth(98, &[100_000]));
    assert!(worth(8192, &[200_000]));
    // A text shorter than the picks: every token reads all of it.
    assert!(worth(65, &[1_000]));
    // Sequences together as each alone: the copy takes the blocks of both.
    assert!(!worth(65, &[100_000, 100_000]));
    assert!(worth(98, &[100_000, 100_000]));
    // The short one's tokens read no more than it holds: 65 x (1,000 + 2,048) of 2 x 101,000.
    assert!(!worth(65, &[1_000, 100_000]));
}

fn cpu() -> crate::ggml::BufferType {
    let cpu = crate::ggml::device_by_kind(crate::ggml::DeviceKind::Cpu);
    cpu.unwrap().buffer_type()
}

/// A pool of `hp` that says its blocks from the third on are in host memory.
fn tiered(hp: &Hparams, sparse_top: usize) -> KvPool {
    let mut kv = KvPool::new(hp, cpu(), 1).unwrap();
    kv.pretend_tier(2, sparse_top);
    kv
}

/// `n_seqs` sequences of `n_tok` tokens after 1,000, each in blocks 0, 1, 2, ..., and their shape
/// before its copies.
fn with_group<R>(
    n_seqs: usize,
    n_tok: usize,
    verify: bool,
    f: impl FnOnce(&Group<'_>, GroupShape) -> R,
) -> R {
    use crate::model::core::{Logits, SeqInput, batch_shape};
    let tokens = vec![0; n_tok];
    let blocks: Vec<u32> = (0..(1000 + n_tok).div_ceil(KV_BLOCK) as u32).collect();
    let seq = SeqInput {
        tokens: &tokens,
        n_past: 1000,
        blocks: &blocks,
        ring: 0,
        logits: Logits::Last,
        media: None,
        tree: None,
    };
    let g = Group {
        slot: 0,
        seqs: vec![seq; n_seqs],
        verify,
    };
    let mut shape = batch_shape(std::slice::from_ref(&g), Some(blocks.len()), None);
    shape[0].n_pool = 64;
    f(&g, shape.remove(0))
}

#[test]
fn groups_that_write_read_in_place() {
    let hp = super::super::tests::hparams(32, 2, 1);
    let kv = tiered(&hp, 2048);
    let copied =
        |n_seqs, n_tok, verify| with_group(n_seqs, n_tok, verify, |g, sh| blocks(g, &sh, &kv));
    // A prompt chunk: 18 blocks, all but the first two of them in host memory.
    assert_eq!(copied(1, 100, false), PAD);
    // Five drafting sequences of 17 rows: more rows than the decode kernels take.
    assert_eq!(copied(5, 17, false), 2 * PAD);
    assert_eq!(copied(5, 17, true), 0);
    // As many sequences of one token.
    assert_eq!(copied(80, 1, false), 0);
}

/// Over a q8_0 / q4_0 pool every step that reads blocks in host memory unpacks them, a decode step
/// and a verify group too; not one whose sequences lie in VRAM.
#[test]
fn quantized_rows_in_host_memory_are_unpacked() {
    use crate::model::core::unpack::host_blocks;
    let hp = super::super::tests::hparams(32, 2, 1);
    let (near, far) = (KvPool::new(&hp, cpu(), 32).unwrap(), tiered(&hp, 0));
    for (n_seqs, n_tok, verify) in [(1, 100, false), (4, 1, false), (5, 17, true)] {
        with_group(n_seqs, n_tok, verify, |g, mut sh| {
            assert_eq!(host_blocks(g, &sh, &far), 1);
            assert_eq!(host_blocks(g, &sh, &near), 0);
            sh.n_pool = 0;
            assert_eq!(host_blocks(g, &sh, &far), 0);
        });
    }
}

/// The stages of a pipeline get the first one's shape: one whose GPU has no kernels that read
/// copies keeps the step's table.
#[test]
fn a_stage_that_reads_no_copies_makes_none() {
    let hp = super::super::tests::hparams(32, 2, 1);
    let (first, later) = (tiered(&hp, 2048), tiered(&hp, 0));
    with_group(1, 100, false, |g, mut sh| {
        sh.host_copy = blocks(g, &sh, &first);
        assert_eq!(slots(&sh, &first), PAD);
        assert_eq!(slots(&sh, &later), 0);
    });
}

/// Every prompt kernel reads the copied blocks where it read the pool's own (#1531): the same bits
/// from two sequences whose blocks lie out of order on both sides of the pool's first host block.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_copied_blocks_give_the_same_bits() {
    use crate::ggml::{DeviceKind, device_by_kind};
    use crate::model::qwen4::qsa_attn::{PromptKernel, set_prompt_kernel, tests::outputs};
    let mut backend = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    // 40 blocks for each sequence, those of the first the even ones from the last down.
    let c = Case {
        d: 256,
        n_head: 16,
        n_head_kv: 2,
        kpool: 1,
        n_top: 700,
        n_tok: 200,
        n_past: vec![2300, 1111],
        tables: vec![
            (0..40).rev().map(|b| 2 * b).collect(),
            (0..40).map(|b| 2 * b + 1).collect(),
        ],
    };
    let types = KvTypes::default();
    if !reads_copies(&backend, &c, types) {
        eprintln!("skipped: this GPU has no kernel that reads copies");
        return;
    }
    // `outputs` compares the attention over the copies with the one over the pool at each run.
    let mut hashes = Vec::new();
    outputs(&c, &mut backend, 1.0, types, &mut |run| {
        for k in [
            PromptKernel::Auto,
            PromptKernel::Mma,
            PromptKernel::Gb,
            PromptKernel::Gw,
            PromptKernel::GwCg,
            PromptKernel::GwPass,
        ] {
            set_prompt_kernel(k);
            hashes.push(run());
        }
        set_prompt_kernel(PromptKernel::Auto);
    });
    assert_eq!(hashes.len(), 6);
    assert!(hashes.iter().all(|h| *h == hashes[0]), "{hashes:x?}");
}
