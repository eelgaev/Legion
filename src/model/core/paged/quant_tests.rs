//! The paged attention op over quantized caches (q8_0, q4_0, K and V separately): the CUDA
//! kernels (decode and the sm_80+ prefill) against the f64 oracle over the dequantized cache,
//! and the CPU op the same.

use super::tests::{Shape, noise, oracle};
use super::*;
use crate::ggml::{Backend, ComputeAllocator};
use crate::model::core::{KV_BLOCK, KvType};

/// One run of the op: what it computed, and K, V (as the cache holds them, dequantized), Q and
/// the table it ran over.
struct Run {
    got: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    q: Vec<f32>,
    table: Vec<u32>,
}

/// `d`-wide heads, one sequence at `n_past` with `n_tok` tokens, caches of `kt` / `vt` holding
/// `kd` / `vd` (or the default noise).
#[allow(clippy::too_many_arguments)]
fn run_op(
    backend: &mut Backend,
    d: usize,
    n_head: usize,
    n_head_kv: usize,
    window: usize,
    n_past: usize,
    n_tok: usize,
    kt: KvType,
    vt: KvType,
    kv: Option<(&[f32], &[f32])>,
) -> Run {
    let row = d * n_head_kv;
    let len = n_past + n_tok;
    let n_blocks = len.div_ceil(KV_BLOCK) + 1;
    let cells = n_blocks * KV_BLOCK;
    // Blocks reversed: sequence block i in pool block n_blocks - 1 - i.
    let table: Vec<u32> = (0..len.div_ceil(KV_BLOCK))
        .map(|i| (n_blocks - 1 - i) as u32)
        .collect();
    let (kd, vd) = match kv {
        Some((k, v)) => (k.to_vec(), v.to_vec()),
        None => (noise(cells * row, 41), noise(cells * row, 43)),
    };
    let ctx = Context::new(64, 64);
    let input = |ne: &[i64], ty| ctx.new_tensor(ty, ne).as_input();
    let q = input(&[d as i64, n_head as i64, n_tok as i64, 1], types::F32);
    let kp = input(&[row as i64, cells as i64], kt.ggml());
    let vp = input(&[row as i64, cells as i64], vt.ggml());
    let tab = input(&[table.len() as i64, 1], types::I32);
    let past = input(&[1], types::I32);
    let scratch_ne = scratch_shape(d as i64, n_head as i64, n_head_kv as i64, n_tok, 1);
    let scratch = input(&scratch_ne, types::F32);
    let scale = 1.0 / (d as f32).sqrt();
    let out = attention_with(&ctx, q, kp, vp, tab, past, scratch, scale, window, 0).as_output();
    let mut graph = ctx.new_graph(64);
    graph.expand(out);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    let store = |t: crate::ggml::Tensor<'_>, ty: KvType, x: &[f32]| -> Vec<f32> {
        if ty == KvType::F16 {
            t.set_bytes(&super::tests::f16_bytes(x));
            let mut y = x.to_vec();
            round_f16(&mut y);
            y
        } else {
            let raw = crate::ggml::quantize(ty.ggml(), x, row);
            t.set_bytes(&raw);
            crate::ggml::dequantize(ty.ggml(), &raw, x.len())
        }
    };
    let k = store(kp, kt, &kd);
    let v = store(vp, vt, &vd);
    let qv: Vec<f32> = noise(q.elements(), 47).iter().map(|x| 2.0 * x).collect();
    q.set_f32(&qv);
    tab.set_i32(&table.iter().map(|&b| b as i32).collect::<Vec<_>>());
    past.set_i32(&[n_past as i32]);
    backend.compute(&graph).unwrap();
    Run {
        got: out.to_f32(),
        k,
        v,
        q: qv,
        table,
    }
}

/// [`run_op`] over the default noise against the f64 oracle, within `tol`.
#[allow(clippy::too_many_arguments)]
pub(super) fn quant_case(
    backend: &mut Backend,
    d: usize,
    n_head: usize,
    n_head_kv: usize,
    window: usize,
    n_past: usize,
    n_tok: usize,
    kt: KvType,
    vt: KvType,
    tol: f32,
) {
    let Run {
        got,
        k,
        v,
        q: qv,
        table,
    } = run_op(
        backend, d, n_head, n_head_kv, window, n_past, n_tok, kt, vt, None,
    );
    let scale = 1.0 / (d as f32).sqrt();
    let sh = Shape {
        d,
        n_head,
        n_head_kv,
        n_tok,
        scale: scale as f64,
        window,
    };
    // The prefill kernel rounds dequantized values to F16 for its MMAs; the oracle takes them
    // as they are, so the tolerance carries one F16 rounding of K and V too.
    let want = oracle(&sh, &qv, &k, &v, &[n_past], std::slice::from_ref(&table));
    // f32::max skips NaN: every output must be finite before the max error means anything.
    let bad = got.iter().filter(|x| !x.is_finite()).count();
    assert_eq!(
        bad, 0,
        "{kt:?}/{vt:?}, d {d}, heads {n_head}/{n_head_kv}, window {window}, n_past {n_past}, \
         {n_tok} tokens: {bad} outputs not finite"
    );
    let diff = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(
        diff < tol,
        "{kt:?}/{vt:?}, d {d}, heads {n_head}/{n_head_kv}, window {window}, n_past {n_past}, \
         {n_tok} tokens: max |diff| {diff}"
    );
}

fn cases(backend: &mut Backend, tol: f32) {
    use KvType::*;
    for (kt, vt) in [(Q8_0, Q8_0), (Q8_0, Q4_0), (Q4_0, Q4_0), (F16, Q8_0)] {
        for (d, n_head, n_head_kv, window) in [(128, 8, 2, 0), (256, 16, 8, 100), (512, 16, 2, 0)] {
            quant_case(backend, d, n_head, n_head_kv, window, 300, 37, kt, vt, tol);
            quant_case(backend, d, n_head, n_head_kv, window, 700, 1, kt, vt, tol);
        }
    }
}

/// One-token groups only (the decode kernel), the shapes of [`cases`] and Qwen3.5-4B's (heads
/// of 256, 16 query heads over 4 kv heads), short and over many key blocks.
fn decode_cases(backend: &mut Backend, tol: f32) {
    use KvType::*;
    for (kt, vt) in [(Q8_0, Q8_0), (Q8_0, Q4_0), (Q4_0, Q4_0), (F16, Q8_0)] {
        for (d, n_head, n_head_kv, window) in [
            (128, 8, 2, 0),
            (256, 16, 8, 100),
            (256, 16, 4, 0),
            (512, 16, 2, 0),
        ] {
            for n_past in [0, 700, 3000] {
                quant_case(
                    backend, d, n_head, n_head_kv, window, n_past, 1, kt, vt, tol,
                );
            }
        }
    }
}

#[test]
fn quant_decode_is_off_by_default_and_never_for_f16_or_other_types() {
    use crate::model::core::KvTypes;
    let types = |k, v| KvTypes { k, v };
    // Off (the model's default): never.
    assert!(!decode_reads_types(
        types(KvType::Q8_0, KvType::Q8_0),
        false
    ));
    assert!(!decode_reads_types(types(KvType::F16, KvType::Q4_0), false));
    // On: never for F16 or other quantized types.
    assert!(!decode_reads_types(KvTypes::default(), true));
    assert!(!decode_reads_types(types(KvType::Q5_1, KvType::Q5_1), true));
}

#[test]
fn cpu_op_over_quantized_caches_matches_oracle() {
    let mut backend = Backend::cpu().unwrap();
    backend.set_threads(4);
    cases(&mut backend, 1e-4);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_kernels_over_quantized_caches_match_oracle() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut backend = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    // Elsewhere production sends quantized caches to the decode kernel only
    // (`--paged-quant-decode`): its one-token cases, which accumulate in F32 throughout.
    if !quant_ok() {
        decode_cases(&mut backend, 1e-4);
        eprintln!("prefill cases skipped: the quantized-cache prefill kernel needs sm_80+");
        return;
    }
    // The prefill kernel's F16 weights against the running max and F16 K/V (see tests.rs).
    cases(&mut backend, 1e-3);
}

#[test]
fn mtp_head_keeps_its_types_but_where_the_target_pages_and_it_cannot() {
    use crate::model::core::KvTypes;
    let q8 = KvTypes {
        k: KvType::Q8_0,
        v: KvType::Q8_0,
    };
    // On the CPU and beside dense attention (which gathers then too): the target's types.
    assert_eq!(mtp_head_types(q8, false, true), q8);
    assert_eq!(mtp_head_types(q8, true, false), q8);
    // F16 stays F16.
    assert_eq!(
        mtp_head_types(KvTypes::default(), true, true),
        KvTypes::default()
    );
    // On a GPU next to sparse attention: what the paged kernels read on it, else F16.
    let want = if reads_types(q8, false) {
        q8
    } else {
        KvTypes::default()
    };
    assert_eq!(mtp_head_types(q8, true, true), want);
    let q5 = KvTypes {
        k: KvType::Q5_1,
        v: KvType::Q5_1,
    };
    assert_eq!(mtp_head_types(q5, true, true), KvTypes::default());
}

/// Which caches the paged kernels read, on a device whose prefill kernels read q8_0 / q4_0
/// (sm_80+, or sm_70 / sm_75 with `--paged-quant-prefill`, #1398) or not.
#[test]
fn reads_quantized_types_only_where_the_prefill_kernels_do() {
    use crate::model::core::KvTypes;
    use KvType::*;
    let t = |k, v| KvTypes { k, v };
    for quant in [false, true] {
        assert!(reads_types_on(KvTypes::default(), quant));
        assert_eq!(reads_types_on(t(Q8_0, Q8_0), quant), quant);
        assert_eq!(reads_types_on(t(Q8_0, Q4_0), quant), quant);
        assert_eq!(reads_types_on(t(F16, Q4_0), quant), quant);
        assert!(!reads_types_on(t(Q5_1, Q5_1), quant));
        assert!(!reads_types_on(t(Q8_0, Q5_1), quant));
    }
    // Off by default: without the switch only sm_80+ GPUs read them.
    if !quant_ok() {
        assert!(!reads_types(t(Q8_0, Q4_0), false));
    }
}

#[cfg(feature = "cuda")]
fn gpu() -> Backend {
    use crate::ggml::{DeviceKind, device_by_kind};
    device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap()
}

/// sm_70 / sm_75's prefill kernels over quantized caches (#1398), on any GPU from sm_70: the
/// WMMA kernel's staged variant and the FP32 FMA kernel against the f64 oracle, and each bit
/// for bit itself over an F16 cache holding the dequantized values (the gather path's F16 copy
/// of the cache): the same products in the same order.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_staged_prefill_over_quantized_caches() {
    let mut backend = gpu();
    if !wmma_quant_ok() {
        eprintln!("skipped: needs sm_70+");
        return;
    }
    force_wmma_prefill_here(true);
    let before = wq_launches();
    cases(&mut backend, 1e-3);
    assert!(wq_launches() > before, "the staged variant did not run");
    same_bits_as_f16_cache(&mut backend, "staged");
    force_wmma_prefill_here(false);
    set_ffma_prefill_here(true);
    let before = wq_launches();
    cases(&mut backend, 1e-3);
    assert!(wq_launches() > before, "the FMA kernel did not run");
    same_bits_as_f16_cache(&mut backend, "ffma");
    set_ffma_prefill_here(false);
}

/// The prefill kernel the calling thread runs over quantized caches, bit for bit itself over an
/// F16 cache holding the dequantized values (the gather path's F16 copy of the cache): the same
/// products in the same order.
#[cfg(feature = "cuda")]
fn same_bits_as_f16_cache(backend: &mut Backend, kernel: &str) {
    use KvType::*;
    for (kt, vt) in [(Q8_0, Q8_0), (Q8_0, Q4_0), (Q4_0, Q4_0), (F16, Q4_0)] {
        for (d, n_head, n_head_kv, window, n_tok) in [
            (128, 8, 2, 0, 37),
            (256, 16, 4, 0, 200),
            (256, 16, 8, 100, 37),
            (512, 16, 2, 0, 37),
            // Groups one 32-row CTA holds (verify steps): the 32-row variant, the same bits.
            (512, 16, 2, 0, 4),
            (256, 16, 4, 0, 3),
        ] {
            let qr = run_op(
                backend, d, n_head, n_head_kv, window, 300, n_tok, kt, vt, None,
            );
            let fr = run_op(
                backend,
                d,
                n_head,
                n_head_kv,
                window,
                300,
                n_tok,
                F16,
                F16,
                Some((qr.k.as_slice(), qr.v.as_slice())),
            );
            let differ = qr
                .got
                .iter()
                .zip(&fr.got)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                differ, 0,
                "{kernel}: {kt:?}/{vt:?}, d {d}, heads {n_head}/{n_head_kv}, window {window}, \
                 {n_tok} tokens: {differ} values differ from the F16 cache's"
            );
        }
    }
}

/// The m8n8k4 kernel (`--paged-prefill-m884`, written for Volta; it runs on any GPU from sm_70)
/// over quantized caches (#1398): against the f64 oracle, and bit for bit itself over an F16
/// cache holding the dequantized values.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_m884_prefill_over_quantized_caches() {
    let mut backend = gpu();
    set_m884_prefill_here(true);
    let (m884, wq) = (m884_launches(), wq_launches());
    cases(&mut backend, 1e-3);
    assert!(m884_launches() > m884, "the m8n8k4 kernel did not run");
    assert!(
        wq_launches() > wq,
        "the m8n8k4 kernel's quantized variant did not run"
    );
    same_bits_as_f16_cache(&mut backend, "m884");
    set_m884_prefill_here(false);
}
