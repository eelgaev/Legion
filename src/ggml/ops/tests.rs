use super::{FLASH_TILE_ROWS, mask_spare_rows};
use crate::ggml::{Backend, ComputeAllocator, Context, Tensor, ffi, types};

/// The bytes from `mask`'s data to the end of the tensor it lies in.
fn room(mask: Tensor<'_>) -> usize {
    // SAFETY: a live tensor; a view's source is one too.
    unsafe {
        let t = &*mask.raw();
        match t.view_src.is_null() {
            true => ffi::ggml_nbytes(t),
            false => ffi::ggml_nbytes(t.view_src) - t.view_offs,
        }
    }
}

/// #1483: whatever tile ggml-cuda picks, its scan of a mask (whole tiles of rows, of every
/// sequence) stays inside the memory of the mask [`Context::flash_mask`] makes, and the mask
/// keeps the shape and strides `ggml_flash_attn_ext` asks for.
#[test]
fn the_scan_of_a_flash_mask_stays_in_its_memory() {
    let ctx = Context::new(4096, 0);
    for n_seqs in [1usize, 2, 3, 16] {
        for n_tok in [
            1usize, 2, 4, 5, 63, 64, 65, 511, 512, 1023, 1024, 1025, 1500, 2048,
        ] {
            let ne = [256, n_tok as i64, 1, n_seqs as i64];
            let mask = ctx.new_tensor(types::F32, &ne);
            let m = ctx.flash_mask(mask, n_seqs);
            assert_eq!((m.ne(), m.ty()), (ne, types::F16));
            // SAFETY: a live tensor.
            assert!(unsafe { ffi::ggml_is_contiguous(m.raw()) });
            if n_seqs == 1 && n_tok < 1024 {
                assert_eq!(mask_spare_rows(n_tok, n_seqs), 0, "no scan, no spare rows");
                continue;
            }
            for tile in [1, 2, 4, 8, 16, 32, FLASH_TILE_ROWS] {
                let nb = m.nb();
                let first = (n_seqs - 1) * nb[3];
                let end = first + n_tok.next_multiple_of(tile) * nb[1];
                assert!(end <= room(m), "{n_seqs} x {n_tok}, tiles of {tile}");
            }
        }
    }
}

/// One call per sequence below the scan's size takes the plain cast.
#[test]
fn a_mask_that_is_not_scanned_is_cast() {
    let ctx = Context::new(64, 0);
    let mask = ctx.new_tensor(types::F32, &[256, 3, 1, 2]);
    let plain = ctx.flash_mask(mask, 1);
    // SAFETY: a live tensor.
    assert_eq!(unsafe { (*plain.raw()).src[0] }, mask.raw());
    assert_eq!(room(plain), 256 * 3 * 2 * 2);
}

/// The mask's values, and the last row again in the rows behind it.
#[test]
fn the_spare_rows_repeat_the_last_one() {
    let mut cpu = Backend::cpu().unwrap();
    let ctx = Context::new(32, 32);
    let mask = ctx.new_tensor(types::F32, &[8, 3, 1, 2]).as_input();
    let m = ctx.flash_mask(mask, 2);
    let rows = 6 + mask_spare_rows(3, 2);
    assert_eq!(rows, 6 + 61);
    let all = ctx.view_2d(m, [8, rows as i64], m.nb()[1], 0);
    let out = ctx.cast(all, types::F32).as_output();
    let mut graph = ctx.new_graph(32);
    graph.expand(out);
    ctx.alloc_graph(&graph, ComputeAllocator::new(cpu.buffer_type()))
        .unwrap();
    let values: Vec<f32> = (0..48)
        .map(|i| {
            if i % 5 == 0 {
                f32::NEG_INFINITY
            } else {
                i as f32
            }
        })
        .collect();
    mask.set_f32(&values);
    cpu.compute(&graph).unwrap();
    let mut want = values.clone();
    for _ in 6..rows {
        want.extend(&values[40..]);
    }
    assert_eq!(out.to_f32(), want);
}
