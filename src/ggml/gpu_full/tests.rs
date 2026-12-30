use super::{Fail, SAY_EVERY, due, names::wanted};

#[test]
fn the_debug_switch_names_the_allocations_that_fail() {
    let one = Fail::parse("3").unwrap();
    assert_eq!((1..6).filter(|&n| one.at(n)).collect::<Vec<_>>(), [3]);
    let some = Fail::parse("2:3").unwrap();
    assert_eq!(
        (1..8).filter(|&n| some.at(n)).collect::<Vec<_>>(),
        [2, 3, 4]
    );
    // Every one from the first: no overflow at the end.
    let all = Fail::parse(&format!("1:{}", u64::MAX)).unwrap();
    assert!(all.at(1) && all.at(u64::MAX - 1));
    for bad in ["", "0", "2:0", "x", "2:", ":2", "-1", "1:2:3"] {
        assert_eq!(Fail::parse(bad), None, "{bad:?}");
    }
}

#[test]
fn a_gpu_that_stays_full_is_said_now_and_then() {
    let mut last = None;
    assert!(due(&mut last) && !due(&mut last));
    let Some(old) = std::time::Instant::now().checked_sub(SAY_EVERY) else {
        return;
    };
    last = Some(old);
    assert!(due(&mut last) && !due(&mut last));
}

#[test]
fn the_kernels_loaded_ahead_are_the_models() {
    let w = |name: &str| wanted(name, &[256, 512], &[1], &[2, 8]);
    let vec = |d: i64, k: u32, v: u32| {
        format!("_Z18flash_attn_ext_vecILi{d}ELi2EL9ggml_type{k}ELS0_{v}ELb0EEvPKcS2_S2_S2_S2_PKi")
    };
    assert!(w(&vec(256, 1, 1)) && w(&vec(512, 1, 1)));
    // Another head size, another cache type (either of the two).
    assert!(!w(&vec(128, 1, 1)) && !w(&vec(256, 2, 1)) && !w(&vec(256, 1, 8)));
    assert!(w(
        "_Z18flash_attn_ext_f16ILi256ELi256ELi64ELi1ELb0ELb0ELb0EEvPKcS1_S1_S1_S1_PKi"
    ));
    assert!(!w(
        "_Z18flash_attn_ext_f16ILi80ELi80ELi32ELi1ELb0ELb0ELb0EEvPKcS1_S1_S1_S1_PKi"
    ));
    // The mask scan is there per rows of a tile (32 here), not per head size.
    assert!(w("_Z25flash_attn_mask_to_KV_maxILi32EEvPK5half2Piill"));
    // A q8_0 cache is gathered as F16: both, but no mix of the two.
    let q8 = |k: u32, v: u32| wanted(&vec(256, k, v), &[256, 512], &[8], &[2]);
    assert!(q8(8, 8) && q8(1, 1));
    assert!(!q8(8, 1) && !q8(1, 8) && !q8(2, 2));
    // Matrix products of the weights' types; `L9ggml_prec30E` is no type.
    assert!(w(
        "_Z9mul_mat_qIL9ggml_type2ELi32ELb0EL9ggml_prec30EEvPKcPKiS5_S5_PfS6_PKf5uint3i"
    ));
    assert!(w(
        "_Z13mul_mat_vec_qIL9ggml_type8ELi3ELb0ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fus"
    ));
    assert!(!w(
        "_Z9mul_mat_qIL9ggml_type19ELi128ELb1EL9ggml_prec30EEvPKcPKiS5_S5_PfS6_PKf5ui"
    ));
    // No type to tell by, and Legion's own.
    assert!(!w(
        "_Z13mul_mat_vec_fI6__halfS0_Li1ELi128ELb1ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fus"
    ));
    assert!(!w(
        "_ZN41_GLOBAL__N__903a7b65_9_q4k_mv_cu_b7dc21eb6q4k_mvILi16ELi3ELi8ELi1EEEv13l"
    ));
}

/// Meta buffers over two CPU devices with a part that finds no memory: null, their parts
/// freed, where ggml alone ended the process.
#[cfg(target_os = "linux")]
mod meta {
    use crate::ggml::meta::{Split, meta_device};
    use crate::ggml::{
        BufferType, ComputeAllocator, Context, DeviceKind, GgmlError, SharedAllocator,
        device_by_kind, types,
    };
    use std::cell::Cell;
    use std::sync::{Arc, Mutex};

    thread_local! {
        /// Parts that still find memory on this thread; `None`: all.
        static LEFT: Cell<Option<usize>> = const { Cell::new(None) };
    }

    /// Whether a part asked for on this thread fails (`super::super::buffers`).
    pub(in crate::ggml::gpu_full) fn fails() -> bool {
        match LEFT.get() {
            None => false,
            Some(0) => true,
            Some(n) => {
                LEFT.set(Some(n - 1));
                false
            }
        }
    }

    fn with_parts<T>(left: Option<usize>, f: impl FnOnce() -> T) -> T {
        LEFT.set(left);
        let r = f();
        LEFT.set(None);
        r
    }

    fn meta_type() -> BufferType {
        let cpu = device_by_kind(DeviceKind::Cpu).unwrap();
        meta_device(&[cpu, cpu], Box::new(|_, _, _| Split::Mirrored))
            .unwrap()
            .buffer_type()
    }

    /// A graph over `n` values from `a`, `left` parts of its buffer finding memory.
    fn plan(
        buft: BufferType,
        n: i64,
        a: &SharedAllocator,
        left: Option<usize>,
    ) -> Result<bool, GgmlError> {
        let ctx = Context::new(16, 16);
        let x = ctx.new_tensor(types::F32, &[n]);
        ctx.alloc_tensors(buft).unwrap();
        let mut graph = ctx.new_graph(16);
        graph.expand(ctx.scale(ctx.scale(x, 2.0), 3.0));
        with_parts(left, || ctx.alloc_graph_shared(&graph, a))
    }

    #[test]
    fn a_step_buffer_whose_part_finds_no_memory_is_an_error() {
        let buft = meta_type();
        let a: SharedAllocator = Arc::new(Mutex::new(ComputeAllocator::new(buft)));
        // The first part, then the second (the crash of #1523: GPU 1).
        for left in [0, 1] {
            let r = plan(buft, 1 << 12, &a, Some(left));
            assert!(matches!(r, Err(GgmlError::Alloc { .. })), "{left}: {r:?}");
            assert_eq!(a.lock().unwrap().buffer_size(), 0, "nothing kept");
        }
        // The same allocator goes on once there is memory.
        assert!(plan(buft, 1 << 12, &a, None).unwrap());
        assert!(a.lock().unwrap().buffer_size() > 0);
        // A kept buffer that has to grow and cannot: gone, then made again.
        assert!(plan(buft, 1 << 16, &a, Some(1)).is_err());
        assert!(plan(buft, 1 << 12, &a, None).unwrap(), "it moved");
    }

    #[test]
    fn tensors_of_a_failed_buffer_have_no_memory_and_can_be_placed_again() {
        let buft = meta_type();
        for left in [0, 1] {
            let ctx = Context::new(16, 16);
            let x = ctx.new_tensor(types::F32, &[1024]);
            let y = ctx.new_tensor(types::F32, &[8]);
            let r = with_parts(Some(left), || ctx.alloc_tensors(buft));
            assert!(matches!(r, Err(GgmlError::Alloc { .. })), "{left}: {r:?}");
            assert!(!x.is_meta() && !y.is_meta());
            ctx.alloc_tensors(buft).unwrap();
            assert!(x.is_meta() && y.is_meta());
        }
    }
}
#[cfg(target_os = "linux")]
pub(super) use meta::fails;
