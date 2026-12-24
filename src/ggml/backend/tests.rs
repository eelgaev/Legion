use super::*;
use crate::ggml::{Context, types};

/// A sibling is a backend of its own on the same device, and shares the record of which kept
/// graphs need initializing again: a reinit counted on one is seen by the other.
#[test]
fn sibling_shares_the_kept_state() {
    let a = Backend::cpu().expect("the CPU backend");
    let b = a.sibling().expect("a second CPU backend");
    assert_ne!(a.raw, b.raw);
    assert_eq!(a.device().name(), b.device().name());
    assert!(std::sync::Arc::ptr_eq(&a.kept_state, &b.kept_state));
    a.kept_state().reinits = (2, 5);
    assert_eq!(b.reinit_counts(), (2, 5));
    let c = Backend::cpu().expect("another CPU backend");
    assert_eq!(c.reinit_counts(), (0, 0));
}

/// Host memory for `n` F32s: pinned where the device has such a buffer type.
fn host_floats(b: &Backend, n: usize) -> Context {
    let ctx = Context::new(1, 0);
    ctx.new_tensor(types::F32, &[n as i64]).named("via");
    let cpu = Backend::cpu().expect("the CPU backend");
    let buft = (b.device().host_buffer_type()).unwrap_or_else(|| cpu.buffer_type());
    ctx.alloc_tensors(buft).expect("host memory");
    ctx
}

/// Ranges read with one wait hold what each holds read by itself, in the order asked for:
/// unequal ones with gaps between them, out of order, overlapping, the first and last values.
#[test]
fn ranges_read_with_one_wait_are_the_single_reads() {
    let Some(dev) = gpu_device() else {
        eprintln!("skipped: no CUDA device");
        return;
    };
    let mut b = dev.init().expect("the GPU's backend");
    let (width, rows) = (4099usize, 7usize);
    let ctx = Context::new(1, 0);
    let t = ctx.new_tensor(types::F32, &[width as i64, rows as i64]);
    ctx.alloc_tensors(b.buffer_type()).expect("GPU memory");
    // Every value its own place, so that a wrong offset or order cannot pass.
    let values: Vec<f32> = (0..width * rows).map(|i| i as f32 + 0.5).collect();
    t.set_f32(&values);
    let end = width * rows;
    let ranges = [
        (3 * width + 17, 1000),
        (0, 1),
        (width - 3, 7),
        (end - 129, 129),
        (3 * width + 500, 2048),
        (5, 64),
    ];
    let total: usize = ranges.iter().map(|r| r.1).sum();
    let host = host_floats(&b, total);
    let via = host.tensor("via").unwrap();
    let got = b.f32_ranges(t, via, &ranges).expect("queued reads");
    assert_eq!(got.len(), ranges.len());
    for (&(at, n), got) in ranges.iter().zip(&got) {
        assert_eq!(got, &values[at..at + n], "{at} + {n}");
        assert_eq!(got, &t.f32_range(at, n), "{at} + {n}, read by itself");
    }
    assert_eq!(b.f32_ranges(t, via, &[]), Some(Vec::new()));

    // Nothing is read into host memory that is too small, nor from past the tensor's end.
    let small = host_floats(&b, total - 1);
    let small = small.tensor("via").unwrap();
    assert_eq!(b.f32_ranges(t, small, &ranges), None);
    assert_eq!(b.f32_ranges(t, via, &[(end - 4, 5)]), None);
    assert_eq!(b.f32_ranges(t, via, &[(usize::MAX, 2)]), None);
}
