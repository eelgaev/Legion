use super::*;

const K: i64 = 5376;

/// A Q4_0 `[K, rows]` weight's matmul over an F32 input of `n` columns at `addr`.
fn node(rows: i64, n: i64, addr: usize) -> MvNode {
    let row = (K / 32) as usize * Q4_0_BYTES;
    MvNode {
        w: (
            types::Q4_0,
            [K, rows, 1, 1],
            [Q4_0_BYTES, row, row * rows as usize, row * rows as usize],
        ),
        w_is_weight: true,
        x: (
            types::F32,
            [K, n, 1, 1],
            [
                4,
                4 * K as usize,
                4 * (K * n) as usize,
                4 * (K * n) as usize,
            ],
            addr,
        ),
        dst: (
            types::F32,
            [rows, n, 1, 1],
            [
                4,
                4 * rows as usize,
                4 * (rows * n) as usize,
                4 * (rows * n) as usize,
            ],
        ),
        plain: true,
    }
}

fn never(_: usize) -> bool {
    false
}

#[test]
fn gemma_qkv_shares_fit() {
    // Gemma 4 31B over two GPUs: Q, K, V of 4096, 2048, 2048 rows a GPU; a global layer's Q
    // and K of 8192 and 1024.
    for n in 1..=8 {
        for rows in [4096, 2048, 8192, 1024, 10752] {
            assert!(fits(&node(rows, n, 0x1000)), "{rows} rows, {n} columns");
        }
    }
}

#[test]
fn shapes_ggml_runs_otherwise_do_not_fit() {
    let ok = node(4096, 4, 0x1000);
    let mut m = ok;
    m.w.0 = types::Q8_0;
    assert!(!fits(&m), "Q4_0 only");
    let mut m = ok;
    m.w_is_weight = false;
    assert!(
        !fits(&m),
        "a compute-buffer weight (ggml clears its padding)"
    );
    let mut m = ok;
    m.plain = false;
    assert!(!fits(&m), "a precision or hint mark");
    assert!(
        !fits(&node(4096, 17, 0x1000)),
        "past one MMQ tile of columns"
    );
    assert!(!fits(&node(4095, 4, 0x1000)), "odd rows at 2+ columns");
    assert!(fits(&node(4095, 1, 0x1000)), "odd rows at one column");
    let mut m = ok;
    m.dst.2[1] = 4 * 4096 + 4;
    assert!(!fits(&m), "output columns not packed");
    let mut m = ok;
    m.x.2[0] = 8;
    assert!(!fits(&m), "input values not contiguous");
    let mut m = node(4096, 1, 0x1000);
    let small = 32 * 63;
    m.w.1[0] = small;
    m.x.1[0] = small;
    assert!(!fits(&m), "one column on ggml's small-K variant");
    m.x.1[1] = 2;
    m.dst.1[1] = 2;
    assert!(fits(&m), "small K at two columns is the plain kernel");
    let mut m = node(4096, 8, 0x1000);
    m.w.1[0] = 16_384 + 32;
    m.x.1[0] = 16_384 + 32;
    assert!(!fits(&m), "past a slot's blocks");
}

#[test]
fn runs_of_one_input() {
    let q = Some(node(4096, 4, 0x1000));
    let k = Some(node(2048, 4, 0x1000));
    let v = Some(node(2048, 4, 0x1000));
    let other = Some(node(2048, 4, 0x2000));
    assert_eq!(run_len(&[q, k, v], never), 3);
    assert_eq!(run_len(&[q, k, v, None], never), 3);
    assert_eq!(run_len(&[q, k, other], never), 2);
    assert_eq!(
        run_len(&[q, other], never),
        0,
        "one weight alone stays on ggml"
    );
    assert_eq!(run_len(&[q], never), 0);
    assert_eq!(run_len(&[None, q, k], never), 0);
    assert_eq!(run_len(&[q, q, q, q, q], never), MAX_WEIGHTS_TEST);
}

const MAX_WEIGHTS_TEST: usize = crate::model::core::q8_group::MAX_WEIGHTS;

#[test]
fn one_column_leaves_ggml_its_fusions() {
    let gate = Some(node(10752, 1, 0x1000));
    let up = Some(node(10752, 1, 0x1000));
    // ggml fuses gate, up and the GeGLU at one column.
    assert_eq!(run_len(&[gate, up], |_| true), 0);
    assert_eq!(run_len(&[gate, up], never), 2);
    // At 2-8 columns ggml fuses no matvec.
    let gate = Some(node(10752, 4, 0x1000));
    let up = Some(node(10752, 4, 0x1000));
    assert_eq!(run_len(&[gate, up], |_| true), 2);
}

#[test]
fn gemma_takes_it_by_default() {
    assert!(default_on("gemma4"));
    assert!(!default_on("qwen35"));
}

#[test]
fn plain_params_take_the_q8_input_mark() {
    let mut p = [0i32; 16];
    assert!(plain_params(&p));
    p[3] = crate::ggml::ffi::ggml_prec_GGML_PREC_Q8 as i32;
    assert!(plain_params(&p), "Legion marks every matmul's input Q8");
    p[3] = crate::ggml::ffi::ggml_prec_GGML_PREC_Q4 as i32;
    assert!(!plain_params(&p));
    p[3] = 0;
    p[0] = crate::ggml::ffi::ggml_prec_GGML_PREC_F32 as i32;
    assert!(!plain_params(&p), "accumulator precision");
    p[0] = 0;
    p[1] = 1;
    assert!(!plain_params(&p), "hint");
}

#[test]
fn mmq_columns_fit_whole_tiles() {
    // MTP verify steps of 3-4 users: 9-16 columns, which ggml runs on MMQ.
    for n in 9..=MAX_COLUMNS {
        for rows in [4096, 2048, 8192, 1024, 10752] {
            assert!(fits(&node(rows, n, 0x1000)), "{rows} rows, {n} columns");
        }
    }
    assert!(!fits(&node(4160, 12, 0x1000)), "a partial MMQ tile");
    assert!(
        fits(&node(4160, 8, 0x1000)),
        "the matvec takes any even rows"
    );
    let mut m = node(4096, 12, 0x1000);
    m.w.1[0] = 5376 - 32 * 4;
    m.x.1[0] = 5376 - 32 * 4;
    m.w.2[1] = (5376 - 32 * 4) / 32 * Q4_0_BYTES;
    assert!(!fits(&m), "a partial K iteration");
    let mut m = node(4096, 12, 0x1000);
    m.w.2[1] += Q4_0_BYTES;
    assert!(!fits(&m), "rows not of whole 16-byte words");
    let mut m = node(4096, 12, 0x1000);
    m.x.2[1] += 4;
    assert!(!fits(&m), "input columns not 16-byte aligned");
}

#[test]
fn mmq_fits_shapes() {
    assert!(mmq_fits(5376, 10752, 168 * Q4_0_BYTES, 4 * 5376));
    assert!(!mmq_fits(5376 + 32, 10752, 169 * Q4_0_BYTES, 4 * 5408));
    assert!(!mmq_fits(5376, 10752 + 64, 168 * Q4_0_BYTES, 4 * 5376));
}

/// The GPU tests run one at a time (the meta slots are per device and stream).
#[cfg(feature = "cuda")]
static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A Q4_0 matrix of `rows` rows of `k` values: random nibbles, scales in [0.002, 0.012).
#[cfg(feature = "cuda")]
fn q4_0_matrix(k: i64, rows: i64, seed: u64) -> Vec<u8> {
    use crate::model::core::mmq_preq::tests::noise;
    let blocks = (k * rows / QK) as usize;
    let qs = noise(blocks * 16, seed);
    let ds = noise(blocks, seed + 1);
    let mut out = Vec::with_capacity(blocks * Q4_0_BYTES);
    for (b, d) in ds.iter().enumerate() {
        // SAFETY: a plain conversion.
        let h = unsafe { ffi::ggml_fp32_to_fp16(0.007 + 0.005 * d) };
        out.extend_from_slice(&h.to_le_bytes());
        for q in &qs[b * 16..(b + 1) * 16] {
            out.push(((q + 1.0) * 128.0).min(255.0) as u8);
        }
    }
    out
}

/// `n` input columns of `k` values over several magnitudes, one all zero (ggml's d = 0 case).
#[cfg(feature = "cuda")]
fn input(k: i64, n: i64, seed: u64) -> Vec<f32> {
    use crate::model::core::mmq_preq::tests::noise;
    let k = k as usize;
    let mut x: Vec<f32> = noise(k * n as usize, seed)
        .iter()
        .enumerate()
        .map(|(i, v)| v * 4f32.powi((i / k % 5) as i32 - 2))
        .collect();
    if n > 2 {
        x[k..2 * k].fill(0.0);
    }
    x
}

/// The outputs of `[k, rows_i]` Q4_0 weights over one `[k, n]` input, as ggml-cuda's `mul_mat`
/// nodes compute them and as [`run`] computes the same nodes: (ggml's bytes, the run's bytes)
/// per weight.
#[cfg(feature = "cuda")]
fn ggml_and_run(
    gpu: &mut crate::ggml::Backend,
    k: i64,
    rows: &[i64],
    n: i64,
) -> Vec<(Vec<u8>, Vec<u8>)> {
    use crate::ggml::{ComputeAllocator, Context};
    let ctx = Context::new(16, 16);
    // Inputs and outputs both: the allocator must not reuse the weights' or the input's memory
    // after their last ggml reader, since `run` reads them again afterwards.
    let x = ctx.new_tensor(types::F32, &[k, n]).as_input().as_output();
    let ws: Vec<_> = rows
        .iter()
        .map(|&r| ctx.new_tensor(types::Q4_0, &[k, r]).as_input().as_output())
        .collect();
    let ys: Vec<_> = ws.iter().map(|&w| ctx.mul_mat(w, x).as_output()).collect();
    let mut graph = ctx.new_graph(16);
    for &y in &ys {
        graph.expand(y);
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(gpu.buffer_type()))
        .unwrap();
    for (i, (&w, &r)) in ws.iter().zip(rows).enumerate() {
        w.set_bytes(&q4_0_matrix(k, r, (k + r + i as i64) as u64));
    }
    x.set_f32(&input(k, n, n as u64));
    gpu.compute(&graph).unwrap();
    let ggml: Vec<Vec<u8>> = ys.iter().map(|y| y.bytes()).collect();
    let stream = gpu.cuda_stream().expect("a CUDA backend");
    // SAFETY: the graph's nodes 0 .. len are the mul_mats (the weights and input are leafs),
    // allocated on the backend's device; `stream` is its stream.
    let took = unsafe { run(graph.raw(), 0, ys.len() as i32, stream) }.unwrap();
    assert!(took, "no meta slot for the stream");
    gpu.synchronize();
    ggml.into_iter().zip(ys.iter().map(|y| y.bytes())).collect()
}

/// On a V100 the grouped launch gives every output of ggml-cuda's own `mul_mat` bit for bit:
/// `quantize` + `mv_q40` at one column, `quantize_lane` + `mv_q40_lane` at 2-8 (against ggml's
/// `quantize_q8_1` + `mul_mat_vec_q<Q4_0>`), `quantize_mmq_lane` + `mv_q40_mmq` at 9-16 (against
/// ggml's `quantize_mmq_q8_1` + stream-k `mul_mat_q<Q4_0>` and its fixup), at Gemma 4 31B's
/// shapes a GPU under `--tp 2` and odd ones (a K of 33 or 63 blocks, rows that are not a multiple
/// of 4, two or four weights; at 9-16 tiles that ggml's stream-k splits unevenly).
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_meta_group_is_ggml_bit_for_bit() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let _one = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let Some(dev) = device_by_kind(DeviceKind::Gpu) else {
        println!("no GPU: skipped");
        return;
    };
    let mut gpu = dev.init().unwrap();
    if !super::super::launch::compute_capability().is_some_and(|cc| (70..80).contains(&cc)) {
        println!("not compute capability 7.x: skipped");
        return;
    }
    let cases: [(i64, &[i64]); 7] = [
        (5376, &[4096, 2048, 2048]),
        (2304, &[384, 128, 640]),
        (5376, &[10752, 10752]),
        (5376, &[8192, 1024]),
        (32 * 33, &[2050, 1026, 4094]),
        (32 * 63, &[512, 256, 128, 64]),
        (16_384, &[1024, 1024]),
    ];
    let mut checked = 0;
    let mut failed = 0;
    for (k, rows) in cases {
        for n in 1..=MAX_COLUMNS {
            let row_bytes = (k / QK) as usize * Q4_0_BYTES;
            if k * n > MAX_VALUES
                || (n == 1 && k / QK < super::super::ggml_warps(1) * Q4_0_BLOCKS_PER_WARP_STEP)
                || (n > crate::model::core::q8_group::MAX_TOKENS
                    && !rows
                        .iter()
                        .all(|&r| mmq_fits(k, r, row_bytes, 4 * k as usize)))
            {
                continue;
            }
            for (i, (ggml, ours)) in ggml_and_run(&mut gpu, k, rows, n).iter().enumerate() {
                let f = |b: &[u8]| f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                let diffs: Vec<(usize, f32, f32)> = ggml
                    .chunks(4)
                    .zip(ours.chunks(4))
                    .enumerate()
                    .filter(|(_, (a, b))| a != b)
                    .map(|(j, (a, b))| (j, f(a), f(b)))
                    .collect();
                if let Some(&(j, a, b)) = diffs.first() {
                    println!(
                        "k {k}, weight {i} of {rows:?}, {n} columns: {} outputs differ (first {j}: ggml {a:e}, run {b:e})",
                        diffs.len()
                    );
                    failed += 1;
                }
            }
            checked += 1;
        }
    }
    println!("{checked} cases, {failed} weights with outputs that differ");
    assert_eq!(failed, 0, "outputs differ from ggml's");
}
