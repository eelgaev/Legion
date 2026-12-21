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
