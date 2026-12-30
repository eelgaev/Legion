//! Draft trees (#1513) through Gemma 4's layers: sliding-window and global ones with their own
//! heads and RoPEs, and layers that read another layer's cache.

use super::*;
use crate::ggml::Backend;
use crate::model::core::{KV_BLOCK, KvRing};
use crate::model::muse::tree_tests::{Limits, rows_are_their_branches};

/// Where the first sequence's tree starts: just before a block edge, and just before its ring's
/// end, so that the tree's rows and the keys moved after it wrap around.
fn starts() -> [[usize; 2]; 2] {
    let ring = KvRing::for_window(tiny::WINDOW as usize, 64, 2).positions();
    assert!(ring + 8 < 256 && ring.is_multiple_of(KV_BLOCK));
    [[61, 130], [ring - 4, 61]]
}

fn cpu() -> Backend {
    let mut b = Backend::cpu().unwrap();
    b.set_threads(1);
    b
}

#[test]
fn tree_rows_are_their_branches() {
    // The paged path is equal to the bit. The gathered one rounds: up to 8.6e-4 off on aarch64,
    // 2.5e-3 on POWER9 (of the largest logit), a wrong row 0.76.
    let limits = Limits {
        paged: 1e-6,
        gather: 5e-3,
    };
    let dir = tempfile::tempdir().unwrap();
    // With shared caches in both; experts and per-layer embeddings, then the 31B's dense layers.
    let write: [fn(&std::path::Path) -> _; 2] =
        [|p| tiny::write(p, 3), |p| tiny::write_dense(p, 3)];
    for (i, write) in write.into_iter().enumerate() {
        let path = dir.path().join(format!("tiny{i}.gguf"));
        write(&path).unwrap();
        let gguf = GgufFile::open(&path).unwrap();
        for at in starts() {
            rows_are_their_branches(&gguf, tiny::WINDOW as usize, at, &cpu, limits);
        }
    }
}

/// The same on the GPU with the 31B's heads: the kernels' trees, and key moves of two widths.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU (compute capability 8.0+)"]
fn cuda_tree_rows_are_their_branches() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    tiny::write_31b_heads(&path, 3).unwrap();
    let gguf = GgufFile::open(&path).unwrap();
    let gpu = || {
        device_by_kind(DeviceKind::Gpu)
            .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
            .expect("no GPU device")
            .init()
            .unwrap()
    };
    // Two plain lines, one and two sequences a step, are up to 1.5e-3 apart here (measured), the
    // trees' rows 3.6e-3.
    let limits = Limits {
        paged: 5e-3,
        gather: 5e-3,
    };
    for at in starts() {
        rows_are_their_branches(&gguf, tiny::WINDOW as usize, at, &gpu, limits);
    }
}
