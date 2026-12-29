use super::*;
use crate::ggml::Backend;
use crate::vision::glm5v::tests::{assert_close, gradient, matvec, rms, values};
use crate::vision::{Projector, tiny};

fn encoder(dir: &std::path::Path) -> Encoder {
    let path = dir.join("mmproj.gguf");
    tiny::write_pixtral(&path, 24, 13).unwrap();
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(2);
    Encoder::load(&path, cpu).unwrap()
}

/// One head's `d` values at patch (row `r`, column `c`) as Pixtral rotates them: values
/// `2 i` and `2 i + 1` are a pair; of the `d / 2` frequencies `base^(-2 f / d)` the rows take the
/// even ones, for the first half, the columns the odd ones, for the second.
fn rope(x: &mut [f32], r: usize, c: usize) {
    let d = x.len();
    let quarter = d / 4;
    for i in 0..d / 2 {
        let (pos, f) = if i < quarter {
            (r, 2 * i)
        } else {
            (c, 2 * (i - quarter) + 1)
        };
        let theta = pos as f32 * ROPE_THETA.powf(-2.0 * f as f32 / d as f32);
        let (s, cs) = theta.sin_cos();
        let (a, b) = (x[2 * i], x[2 * i + 1]);
        x[2 * i] = a * cs - b * s;
        x[2 * i + 1] = a * s + b * cs;
    }
}

/// The tower written out loop by loop from the module docs, patches row by row: the oracle of
/// the graph's layout. The blocks' rows, without the row breaks.
pub(crate) fn reference(enc: &Encoder, p: &Preprocessed) -> Vec<f32> {
    let c = enc.config().clone();
    let (gx, gy) = (p.grid_w as usize, p.grid_h as usize);
    let (e, ps, heads, d) = (c.n_embd, c.patch_size, c.n_head, c.d_head());
    let n = gx * gy;
    let (w_px, h_px) = (p.width as usize, p.height as usize);
    let kernel = values(enc, "v.patch_embd.weight");
    let pre = values(enc, "v.pre_ln.weight");
    let mut x = Vec::with_capacity(n * e);
    for i in 0..n {
        let (px, py) = (i % gx, i / gx);
        let mut patch = Vec::with_capacity(3 * ps * ps);
        for ch in 0..3 {
            for ky in 0..ps {
                let at = ch * w_px * h_px + (py * ps + ky) * w_px + px * ps;
                patch.extend_from_slice(&p.pixels[at..][..ps]);
            }
        }
        let mut row = matvec(&kernel, None, &patch, e);
        rms(&mut row, &pre, c.eps);
        x.extend(row);
    }
    for il in 0..c.n_layer {
        let w = |s: &str| values(enc, &format!("v.blk.{il}.{s}.weight"));
        let (ln1, ln2) = (w("ln1"), w("ln2"));
        let qkv = [w("attn_q"), w("attn_k"), w("attn_v")];
        let out = w("attn_out");
        let [mut q, mut k, mut v] = [(); 3].map(|_| Vec::with_capacity(n * e));
        for i in 0..n {
            let mut h = x[i * e..][..e].to_vec();
            rms(&mut h, &ln1, c.eps);
            let [mut qi, mut ki, vi] = [0, 1, 2].map(|m: usize| matvec(&qkv[m], None, &h, e));
            for part in [&mut qi, &mut ki] {
                for head in part.chunks_mut(d) {
                    rope(head, i / gx, i % gx);
                }
            }
            q.extend(qi);
            k.extend(ki);
            v.extend(vi);
        }
        let scale = 1.0 / (d as f32).sqrt();
        for i in 0..n {
            let mut attn = vec![0f32; e];
            for hd in 0..heads {
                let at = |m: &[f32], j: usize| m[j * e + hd * d..][..d].to_vec();
                let qi = at(&q, i);
                let s: Vec<f32> = (0..n)
                    .map(|j| qi.iter().zip(at(&k, j)).map(|(a, b)| a * b).sum::<f32>() * scale)
                    .collect();
                let m = s.iter().cloned().fold(f32::MIN, f32::max);
                let ex: Vec<f32> = s.iter().map(|v| (v - m).exp()).collect();
                let z: f32 = ex.iter().sum();
                for (j, pj) in ex.iter().enumerate() {
                    for (a, vj) in attn[hd * d..][..d].iter_mut().zip(at(&v, j)) {
                        *a += pj / z * vj;
                    }
                }
            }
            for (a, b) in x[i * e..][..e].iter_mut().zip(matvec(&out, None, &attn, e)) {
                *a += b;
            }
        }
        let (gate, up, down) = (w("ffn_gate"), w("ffn_up"), w("ffn_down"));
        let ff = gate.len() / e;
        for row in x.chunks_mut(e) {
            let mut h = row.to_vec();
            rms(&mut h, &ln2, c.eps);
            let g = matvec(&gate, None, &h, ff);
            let u = matvec(&up, None, &h, ff);
            let s: Vec<f32> = (g.iter().zip(&u))
                .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                .collect();
            for (a, b) in row.iter_mut().zip(matvec(&down, None, &s, e)) {
                *a += b;
            }
        }
    }
    let norm = values(enc, "mm.input_norm.weight");
    x.chunks_mut(e).for_each(|row| rms(row, &norm, c.eps));
    let [merger, mm1, mm2] =
        ["mm.patch_merger", "mm.1", "mm.2"].map(|m| values(enc, &format!("{m}.weight")));
    let mw = mm1.len() / e;
    let mut rows = Vec::new();
    for by in 0..gy / 2 {
        for bx in 0..gx / 2 {
            // Mistral's unfold: value by value, each value's 2 × 2 patches row by row.
            let mut m = Vec::with_capacity(4 * e);
            for ch in 0..e {
                for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    m.push(x[((by * 2 + dy) * gx + bx * 2 + dx) * e + ch]);
                }
            }
            let mut h = matvec(&mm1, None, &matvec(&merger, None, &m, e), mw);
            for v in &mut h {
                let t = (2.0 / std::f32::consts::PI).sqrt() * (*v + 0.044715 * v.powi(3));
                *v = 0.5 * *v * (1.0 + t.tanh());
            }
            rows.extend(matvec(&mm2, None, &h, c.n_out));
        }
    }
    rows
}

/// The mmproj's keys and tensors: Pixtral's tower, the longest side from `preproc_image_size`,
/// the budget that side rounded up to whole tokens and squared.
#[test]
fn reads_the_mmproj() {
    let dir = tempfile::tempdir().unwrap();
    let enc = encoder(dir.path());
    let hp = enc.hparams();
    assert_eq!(hp.projector, Projector::Pixtral);
    assert_eq!((hp.patch_size, hp.spatial_merge_size), (6, 2));
    assert_eq!(
        (hp.image_longest_edge, hp.image_max_pixels),
        (100, 108 * 108)
    );
    assert_eq!(hp.max_image_tokens(), 81);
    assert_eq!(hp.rows_of(9, 9), (89, 1));
    let c = enc.config();
    assert_eq!((c.n_embd, c.n_head, c.n_layer, c.n_out), (16, 2, 2, 24));
    assert_eq!(c.eps, 1e-5);
}

/// The other `pixtral` files (no `image_resize_algo`: Pixtral 12B, Mistral Small 3.1) and one
/// without a break row are refused with what is missing, not run wrongly.
#[test]
fn refuses_other_pixtral_files() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mmproj.gguf");
    tiny::write_pixtral(&path, 24, 13).unwrap();
    let g = crate::gguf::GgufFile::open(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    for gone in [
        "clip.vision.image_resize_algo",
        "clip.vision.preproc_image_size",
        "clip.use_silu",
        BREAK,
    ] {
        let mut w = crate::gguf::GgufWriter::new();
        for (k, v) in g.metadata() {
            if k != gone && !k.starts_with("GGUF.") {
                w.set(&k, &v).unwrap();
            }
        }
        for t in g.tensors() {
            if t.name != gone {
                let shape: Vec<i64> = t.shape.iter().map(|&v| v as i64).collect();
                let data = &bytes[t.offset as usize..][..t.size as usize];
                w.add_tensor(&t.name, t.ggml_type, &shape, data).unwrap();
            }
        }
        let stripped = dir.path().join("stripped.gguf");
        w.write(&stripped).unwrap();
        let err = Encoder::load(&stripped, Backend::cpu().unwrap())
            .err()
            .unwrap_or_else(|| panic!("a file without {gone} loaded"))
            .to_string();
        let said = gone.rsplit('.').next().unwrap();
        assert!(err.contains(said), "{gone}: {err}");
    }
}

/// The graph computes what the loops of [`reference`] compute, on a square grid, a wide one, a
/// tall one, one line of tokens and one column; with the break row after every line but the
/// last.
#[test]
fn matches_the_reference_loops() {
    let dir = tempfile::tempdir().unwrap();
    let mut enc = encoder(dir.path());
    let brk = values(&enc, BREAK);
    for ((w, h), (nx, ny)) in [
        ((48, 48), (4, 4)),
        ((78, 45), (7, 4)),
        ((30, 90), (3, 8)),
        ((96, 5), (8, 1)),
        ((7, 60), (1, 5)),
        ((400, 200), (9, 5)),
    ] {
        let p = crate::vision::preprocess(enc.hparams(), &gradient(w, h)).unwrap();
        assert_eq!((p.grid_w / 2, p.grid_h / 2), (nx, ny), "{w}x{h}");
        let got = enc.encode(&p).unwrap();
        let (nx, ny) = (nx as usize, ny as usize);
        assert_eq!((got.nx, got.ny), (nx * ny + ny - 1, 1));
        assert_eq!(got.n_tokens(), rows(nx, ny));
        let want = reference(&enc, &p);
        assert_eq!(want.len(), nx * ny * 24);
        let mut image = Vec::new();
        for i in 0..got.n_tokens() {
            if i % (nx + 1) == nx {
                assert_eq!(got.row(i), brk, "{w}x{h}: row {i}");
            } else {
                image.extend_from_slice(got.row(i));
            }
        }
        assert_close(&image, &want, 2e-3);
        assert_eq!(got, enc.encode(&p).unwrap(), "the same bits again");
    }
}

/// NemoChonk's sizes (28-pixel tokens, 1,540 at most a side): rounded up, never grown further,
/// and a big image shrunk by one ratio, its short side rounded half to even before it is
/// rounded up.
#[test]
fn sizes() {
    use crate::vision::preprocess::longest_edge;
    let size = |w, h| longest_edge(w, h, 28, 1540).unwrap();
    for ((w, h), want) in [
        ((1, 1), (28, 28)),
        ((28, 29), (28, 56)),
        ((640, 480), (644, 504)),
        ((1540, 1540), (1540, 1540)),
        ((1541, 1541), (1540, 1540)),
        ((3000, 2000), (1540, 1036)),
        ((2000, 3000), (1036, 1540)),
        ((10_000, 10), (1540, 28)),
        ((10, 10_000), (28, 1540)),
        // 28.5 is 28, 29.5 is 30.
        ((3080, 57), (1540, 28)),
        ((3080, 59), (1540, 56)),
        ((100_000, 1), (1540, 28)),
    ] {
        assert_eq!(size(w, h), want, "{w}x{h}");
    }
    assert!(longest_edge(0, 5, 28, 1540).is_err());
    assert!(longest_edge(5, 5, 28, 0).is_err());
    assert!(longest_edge(u32::MAX, u32::MAX, 28, u32::MAX).is_err());
}

/// OpenCV 5.1's `resize(..., INTER_CUBIC)` of the same float images, over 255: larger, and
/// smaller without antialiasing.
#[test]
fn resizes_as_opencv() {
    use crate::vision::preprocess::bicubic_opencv;
    type Points = [((usize, usize), [f32; 3]); 6];
    let up: Points = [
        ((0, 0), [-0.004636, -0.009075, -0.004687]),
        ((35, 0), [0.122283, -0.009075, 0.604227]),
        ((5, 7), [0.153989, 0.541890, 0.213718]),
        ((18, 12), [0.579071, 0.615064, 0.542053]),
        ((34, 21), [0.098895, 0.666013, 0.642575]),
        ((35, 23), [0.122283, 0.824762, 0.051187]),
    ];
    let down: Points = [
        ((0, 0), [0.003908, 0.003048, 0.002840]),
        ((107, 0), [0.549033, 0.003048, 0.528043]),
        ((5, 7), [0.314068, 0.956318, 0.375732]),
        ((54, 42), [0.309010, 0.078915, -0.071543]),
        ((106, 81), [0.484280, 0.833153, 0.866636]),
        ((107, 83), [0.549033, 0.107134, 0.961866]),
    ];
    for ((w, h), (ow, oh), points) in [((23, 17), (36, 24), up), ((130, 90), (108, 84), down)] {
        let src: Vec<u8> = (0..h)
            .flat_map(|y| (0..w).flat_map(move |x| [x * 13, y * 29, (x + y) * 7]))
            .map(|v| v as u8)
            .collect();
        let got = bicubic_opencv(&src, (w, h), (ow, oh));
        assert_eq!(got.len(), 3 * ow * oh);
        for ((x, y), want) in points {
            for (a, b) in got[3 * (y * ow + x)..][..3].iter().zip(want) {
                assert!((a - b).abs() < 2e-5, "({x}, {y}): {a} vs {b}");
            }
        }
        // The same size is the bytes themselves.
        let same = bicubic_opencv(&src, (w, h), (w, h));
        assert!(
            same.iter()
                .zip(&src)
                .all(|(a, &b)| *a == f32::from(b) / 255.0)
        );
    }
}

/// A real file's CPU tower (`LEGION_TEST_MMPROJ=<file>`) against the plain loops, on small
/// pictures (the loops are slow): a square, a wide and a tall one.
#[test]
#[ignore = "needs a model (a pixtral mmproj, slow)"]
fn cpu_tower_matches_the_reference_on_a_real_file() {
    let Some(path) = std::env::var_os("LEGION_TEST_MMPROJ") else {
        return;
    };
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(8);
    let mut enc = Encoder::load(std::path::Path::new(&path), cpu).unwrap();
    for (w, h) in [(112, 112), (224, 56), (56, 224)] {
        let p = crate::vision::preprocess(enc.hparams(), &gradient(w, h)).unwrap();
        let mut taps = Vec::new();
        encode_tapped(&mut enc, &p, Some(&mut taps)).unwrap();
        let (_, got) = taps.pop().unwrap();
        let want = reference(&enc, &p);
        let rows = got.len() / enc.config().n_out;
        let d = crate::vision::glm5v::Diff::new(&got, &want, rows);
        println!("{w} x {h}: {d}");
        assert!(got.iter().all(|v| v.is_finite()));
        assert!(d.bad == 0 && d.min_cos > 0.99, "{w} x {h}: {d}");
    }
}

/// A last block whose SwiGLU passes F16's range (the real file's does on some pictures: NaN rows)
/// gives the loops' rows, with F16 matrices as the file has them.
#[test]
fn a_swiglu_past_f16_gives_the_loops_rows() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mmproj.gguf");
    tiny::write_pixtral_with(&path, 24, 13, 400.0, true).unwrap();
    let mut cpu = Backend::cpu().unwrap();
    cpu.set_threads(2);
    let mut enc = Encoder::load(&path, cpu).unwrap();
    assert_eq!(enc.ff_scale[0], 1.0);
    assert!(enc.ff_scale[1] > 1.0, "{:?}", enc.ff_scale);
    let p = crate::vision::preprocess(enc.hparams(), &gradient(78, 45)).unwrap();
    let got = enc.encode(&p).unwrap();
    assert!(got.data.iter().all(|v| v.is_finite()));
    let nx = (p.grid_w / 2) as usize;
    let rows: Vec<f32> = (0..got.n_tokens())
        .filter(|i| i % (nx + 1) != nx)
        .flat_map(|i| got.row(i).to_vec())
        .collect();
    assert_close(&rows, &reference(&enc, &p), 1e-2);
}

/// The scale is the smallest power of two that keeps the largest possible product within F16.
#[test]
fn the_swiglu_scale_follows_the_weights() {
    // One output, inputs of 4 values: gate and up at most `2 g` and `2 u`.
    let s = |g: f32, u: f32| ff_scale(&[1.0; 4], &[g, 0.0, 0.0, 0.0], &[0.0, u, 0.0, 0.0]);
    assert_eq!(s(1.0, 1.0), 1.0);
    assert_eq!(s(100.0, 160.0), 1.0);
    assert_eq!(s(100.0, 170.0), 2.0);
    assert_eq!(s(1000.0, 1000.0), 64.0);
    // The norm's weights count.
    assert_eq!(ff_scale(&[0.5; 4], &[1000.0; 4], &[1.0; 4]), 1.0);
    // An output's own gate and up: a large gate beside another's large up is no large product.
    let (gate, up) = ([1000.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1000.0, 0.0]);
    assert_eq!(ff_scale(&[1.0; 2], &gate, &up), 1.0);
}
