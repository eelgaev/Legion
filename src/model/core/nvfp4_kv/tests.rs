//! The nvfp4 cache's write: its groups against a search in f64 and against the usual max rule, its
//! bytes as ggml reads them, the CUDA kernel's bytes against the CPU's, and the startup checks.

use super::*;
use crate::ggml::{Backend, ComputeAllocator, dequantize, row_size};

/// Normal values, with groups of zeros, one value alone, ties, subnormal scales and values past
/// the largest scale.
fn rows(row: usize, n: usize) -> Vec<f32> {
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut uniform = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        ((x >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let mut v: Vec<f32> = (0..row * n)
        .map(|_| {
            let (a, b) = (uniform(), uniform());
            ((-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()) as f32
        })
        .collect();
    for (i, g) in v.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        match i % 11 {
            1 => *g = [0.0; 16],
            2 => {
                let x = g[3];
                *g = [-0.0; 16];
                g[3] = x;
            }
            3 => *g = std::array::from_fn(|j| (j as f32 - 8.0) * 0.25),
            4 => g.iter_mut().for_each(|x| *x *= 1e-3),
            5 => g.iter_mut().for_each(|x| *x *= 1e-6),
            6 => g.iter_mut().for_each(|x| *x *= 3e3),
            _ => {}
        }
    }
    v
}

fn error(x: &[f32; 16], s: f64) -> f64 {
    x.iter()
        .map(|&v| {
            E2M1.iter()
                .map(|&m| (f64::from(v.abs()) - f64::from(m) * s).powi(2))
                .fold(f64::INFINITY, f64::min)
        })
        .sum()
}

#[test]
fn scale_codes_round_trip() {
    for c in 0..=126 {
        assert_eq!(ue4m3(ue4m3_value(c)), c);
    }
    assert_eq!(ue4m3_value(126), 448.0);
    assert_eq!(ue4m3(1e9), 126);
    for (c, m) in E2M1.iter().enumerate() {
        assert_eq!(e2m1(*m), c as u8);
    }
    // Halfway: the even code.
    assert_eq!(
        [0.25, 0.75, 2.5, 3.5, 5.0, 99.0].map(e2m1),
        [0, 2, 4, 6, 6, 7]
    );
}

#[test]
fn groups_have_the_least_squared_error() {
    for x in rows(512, 64).as_chunks::<16>().0 {
        let (s, q) = encode_group(x);
        // Its error is the smallest of any scale code's (to F32 rounding), but for groups with one
        // value alone, whose best code can be anywhere: those at most as far off as the format is.
        let e: f64 = (x.iter().zip(&q))
            .map(|(&v, &q)| {
                let m = E2M1[(q & 7) as usize] * ue4m3_value(s.into());
                (f64::from(v) - f64::from(if q & 8 != 0 { -m } else { m })).powi(2)
            })
            .sum();
        let least = (1..=126)
            .map(|c| error(x, ue4m3_value(c).into()))
            .fold(f64::INFINITY, f64::min);
        let norm: f64 = x.iter().map(|&v| f64::from(v).powi(2)).sum();
        let lone = x.iter().filter(|v| **v != 0.0).count() == 1;
        let slack = if lone { 7e-3 } else { 1e-6 };
        assert!(e <= least + slack * norm, "{e} against {least}: {x:?}");
    }
}

fn cpu() -> Backend {
    crate::ggml::device_by_kind(crate::ggml::DeviceKind::Cpu)
        .expect("no CPU device")
        .init()
        .unwrap()
}

/// Writes `x` to `cells` of a cache of `n_cells` rows on `backend`; returns the cache's bytes (0xa5
/// where nothing was written).
fn written(backend: &mut Backend, x: &[f32], row: usize, cells: &[i32], n_cells: usize) -> Vec<u8> {
    let ctx = Context::new(16, 16);
    let cache = ctx
        .new_tensor(types::NVFP4, &[row as i64, n_cells as i64])
        .as_input();
    let rows = ctx
        .new_tensor(types::F32, &[row as i64, cells.len() as i64])
        .as_input();
    let at = ctx.new_tensor(types::I32, &[cells.len() as i64]).as_input();
    let mut graph = ctx.new_graph(8);
    write(&ctx, &mut graph, cache, rows, at);
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    cache.set_bytes(&vec![0xa5; row_size(types::NVFP4, row) * n_cells]);
    rows.set_f32(x);
    at.set_i32(cells);
    backend.compute(&graph).unwrap();
    cache.bytes()
}

/// 9 rows to scattered cells, two of them negative (skipped).
const CELLS: [i32; 9] = [5, 0, -1, 11, 2, 3, -1, 8, 7];

#[test]
fn write_puts_ggml_blocks_in_the_cells() {
    let row = 512;
    let x = rows(row, CELLS.len());
    let got = written(&mut cpu(), &x, row, &CELLS, 12);
    let bytes = row_size(types::NVFP4, row);
    for cell in 0..12 {
        let raw = &got[cell * bytes..][..bytes];
        let Some(t) = CELLS.iter().position(|&c| c == cell as i32) else {
            assert!(
                raw.iter().all(|&b| b == 0xa5),
                "cell {cell} was not written"
            );
            continue;
        };
        let y = dequantize(types::NVFP4, raw, row);
        for (x, y) in x[t * row..][..row]
            .as_chunks::<16>()
            .0
            .iter()
            .zip(y.as_chunks::<16>().0)
        {
            let (s, q) = encode_group(x);
            let want = q.map(|q| {
                let m = E2M1[(q & 7) as usize] * ue4m3_value(s.into());
                if q & 8 != 0 { -m } else { m }
            });
            assert_eq!(*y, want);
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_writes_the_cpus_bytes() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let mut gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("no GPU device")
        .init()
        .unwrap();
    let mut cpu = cpu();
    // Rows of whole and of half kernel blocks (128 values).
    for row in [512, 192] {
        let x = rows(row, CELLS.len());
        let a = written(&mut cpu, &x, row, &CELLS, 12);
        let b = written(&mut gpu, &x, row, &CELLS, 12);
        assert!(a == b, "rows of {row}: the CUDA write's bytes differ");
    }
    let n = 4096;
    let x = rows(512, n);
    let cells: Vec<i32> = (0..n as i32).map(|i| i ^ 5).collect();
    assert!(written(&mut cpu, &x, 512, &cells, n) == written(&mut gpu, &x, 512, &cells, n));
}

#[test]
fn startup_checks() {
    let mut hp = crate::model::core::turboquant::tests::hparams(256);
    let nv = KvTypes {
        k: KvType::Nvfp4,
        v: KvType::Nvfp4,
    };
    let q4 = KvTypes {
        k: KvType::Q4_0,
        v: KvType::Q4_0,
    };
    assert!(check(&hp, nv, true, false, 1, Some(true)).is_ok());
    assert!(check(&hp, nv, true, false, 1, None).is_ok());
    // Other types: never this check's business.
    assert!(check(&hp, q4, false, true, 2, Some(false)).is_ok());
    let refused = |r: Result<(), String>, why: &str| {
        let e = r.unwrap_err();
        assert!(e.contains(why), "{e}");
    };
    let half = KvTypes { k: nv.k, v: q4.v };
    refused(check(&hp, half, true, false, 1, None), "both");
    refused(
        check(&hp, nv, false, false, 1, None),
        "not every attention step",
    );
    refused(check(&hp, nv, true, true, 1, None), "gather");
    refused(check(&hp, nv, true, false, 2, None), "--tp");
    refused(check(&hp, nv, true, false, 1, Some(false)), "12.x");
    hp.head_dim = 128;
    refused(check(&hp, nv, true, false, 1, None), "this model's is 128");
}
