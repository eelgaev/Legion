//! TurboQuant caches split by heads over a meta device (`--tp`, #1538): each device writes, copies,
//! attends over and gathers its own heads, against one device with all of them. The stored bytes
//! of every head are the same.

use super::tests::{hparams, kv, noise};
use super::*;
use crate::ggml::meta::{Split, meta_device};
use crate::ggml::{Backend, ComputeAllocator, Device, DeviceKind, device_by_kind};
use crate::model::core::tp::megatron_rule;
use crate::model::core::turboquant::Layout;
use crate::model::core::{KvPool, KvType, KvTypes};

/// Head size, query heads, kv heads.
type Heads = (i64, i64, i64);

/// What a run leaves: every cell's heads (K then V; a TurboQuant head's index words and norm,
/// else its bytes as words), the attention of a prompt and of a decode step, the cells gathered.
#[derive(PartialEq)]
struct Ran {
    stored: Vec<(Vec<u32>, u16)>,
    attended: [Vec<f32>; 2],
    gathered: Vec<f32>,
}

/// Tokens written: two sequences of two blocks, in blocks 3, 0 and 1, 2.
const TABLES: [[i32; 2]; 2] = [[3, 0], [1, 2]];
const CELLS: usize = 4 * KV_BLOCK;

/// The heads of the pool tensor `t`, stored as `parts` cells per cell.
fn heads_of(t: Tensor<'_>, ty: KvType, (d, _, n_kv): Heads, parts: usize) -> Vec<(Vec<u32>, u16)> {
    let (raw, row, n_kv) = (t.bytes(), t.nb()[1], n_kv as usize);
    let mut out = Vec::new();
    for cell in raw.chunks_exact(row) {
        for h in 0..n_kv {
            out.push(match ty.tq_bits() {
                Some(bits) => {
                    let (d, n_kv) = (d as usize, n_kv / parts);
                    let part = &cell[h / n_kv * (row / parts)..][..row / parts];
                    Layout { d, n_kv, bits }.head(part, h % n_kv)
                }
                None => {
                    let bytes = &cell[h * (row / n_kv)..][..row / n_kv];
                    let words = bytes.chunks_exact(4);
                    (
                        words
                            .map(|w| u32::from_ne_bytes(w.try_into().unwrap()))
                            .collect(),
                        0,
                    )
                }
            });
        }
    }
    out
}

/// Writes, copies block 0 to block 4, attends and gathers on `backend`, the pool over `parts`
/// devices (1: each whole).
fn run(mut backend: Backend, heads: Heads, types: KvTypes, parts: usize) -> Ran {
    let (d, n_head, n_kv) = heads;
    let hp = hparams(d, n_head, n_kv);
    let pool = KvPool::new_ring(&hp, backend.buffer_type(), 5, &[0], None, types).unwrap();
    // The projections' outputs, split by heads as the weights split them.
    let fixed = Context::new(8, 0);
    let (long, n_seqs) = (20i64, 2i64);
    let n = CELLS as i64;
    let k = fixed.new_tensor(types::F32, &[d, n_kv, n]).named("x_kv");
    let v = fixed.new_tensor(types::F32, &[d, n_kv, n]).named("x_kv");
    let q = [long, 1].map(|n_tok| {
        fixed
            .new_tensor(types::F32, &[d, n_head, n_tok, n_seqs])
            .named("x_q")
    });
    fixed.alloc_tensors(backend.buffer_type()).unwrap();
    for (i, t) in [k, v, q[0], q[1]].into_iter().enumerate() {
        t.set_f32(&noise(t.elements(), i as u64 + 1));
    }
    let ctx = Context::new(256, 256);
    let cells = ctx.new_tensor(types::I32, &[n]).as_input();
    let table = ctx.new_tensor(types::I32, &[2, n_seqs]).as_input();
    let past = [0, 1].map(|_| ctx.new_tensor(types::I32, &[n_seqs]).as_input());
    let mut graph = ctx.new_graph(256);
    pool.write(&ctx, &mut graph, 0, k, v, cells);
    let (kp, vp) = pool.pools(0);
    let caches = pool.tq(0).expect("a TurboQuant cache");
    let scale = 1.0 / (d as f32).sqrt();
    let attended = [0, 1].map(|i| {
        let o = attention(&ctx, q[i], kp, vp, table, past[i], caches, scale, 0, 0);
        ctx.cont(o).as_output()
    });
    let (gk, gv) = pool.read_cells(&ctx, 0, cells, n / 2, 2);
    let gathered = [gk, gv].map(|g| ctx.cast(g, types::F32).as_output());
    for t in attended.into_iter().chain(gathered) {
        graph.expand(t);
    }
    ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
        .unwrap();
    // Sequence by sequence, each in its blocks.
    let at = |i: usize| {
        let (s, p) = (i / (2 * KV_BLOCK), i % (2 * KV_BLOCK));
        TABLES[s][p / KV_BLOCK] * KV_BLOCK as i32 + (p % KV_BLOCK) as i32
    };
    cells.set_i32(&(0..CELLS).map(at).collect::<Vec<_>>());
    table.set_i32(TABLES.as_flattened());
    past[0].set_i32(&[100, 30]);
    past[1].set_i32(&[127, 64]);
    backend.compute(&graph).unwrap();
    // ggml's meta device takes no graph that ends in a view of host memory, as a copy's over CPU
    // devices does: copies are checked on GPUs.
    if !backend.buffer_type().is_host() {
        assert!(pool.copy_blocks(&mut backend, &[(0, 4)]).unwrap());
    }
    backend.synchronize();
    let mut stored = heads_of(kp, types.k, heads, parts);
    stored.extend(heads_of(vp, types.v, heads, parts));
    Ran {
        stored,
        attended: attended.map(Tensor::to_f32),
        gathered: gathered.iter().flat_map(|t| t.to_f32()).collect(),
    }
}

/// `tp` devices (`devices` in turn) against the first alone; `tol`: of the attention's values.
fn check(devices: &[Device], heads: Heads, types: KvTypes, tp: usize, tol: f32) {
    let what = format!("{heads:?}, {types:?}, --tp {tp}");
    let (d, n_head, n_kv) = heads;
    let even = n_kv % tp as i64 == 0;
    let rule = megatron_rule(&hparams(d, n_head, n_kv), tp);
    let over: Vec<Device> = devices.iter().copied().cycle().take(tp).collect();
    let meta = meta_device(
        &over,
        Box::new(move |name, ne, ty| match name {
            "x_kv" | "x_q" if even => Split::Axis {
                axis: 1,
                granularity: ne[1] / tp as i64,
            },
            _ => rule(name, ne, ty),
        }),
    )
    .unwrap();
    let one = run(devices[0].init().unwrap(), heads, types, 1);
    let split = run(
        meta.init().unwrap(),
        heads,
        types,
        if even { tp } else { 1 },
    );
    assert!(one.stored == split.stored, "{what}: stored heads differ");
    // The copied block holds block 0's.
    let per = n_kv as usize * KV_BLOCK;
    assert!(
        devices[0].kind() == DeviceKind::Cpu
            || split.stored[..per] == split.stored[4 * per..5 * per],
        "{what}: the copied block differs"
    );
    assert!(one.stored[..per].iter().any(|h| h.0.iter().any(|&w| w > 0)));
    assert!(
        one.gathered == split.gathered,
        "{what}: gathered cells differ"
    );
    for (a, b) in one.attended.iter().zip(&split.attended) {
        assert!(a.len() == b.len() && a.iter().any(|x| x.abs() > 1e-3));
        assert!(a.iter().chain(b).all(|x| x.is_finite()), "{what}");
        let diff = (a.iter().zip(b)).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(diff <= tol, "{what}: max |split - one| {diff}");
    }
}

fn every_split(devices: &[Device], tol: f32) {
    let types = [
        kv(KvType::Tq4, KvType::Tq4),
        kv(KvType::Tq3, KvType::Tq3),
        kv(KvType::F16, KvType::Tq3),
        kv(KvType::Tq4, KvType::F16),
    ];
    // Kv heads that 3, or 2 and 4, or all but 4 do not divide (then whole on every device).
    for (i, heads) in [(128, 24, 12), (256, 16, 8), (128, 9, 9), (512, 12, 6)]
        .into_iter()
        .enumerate()
    {
        for tp in [2, 3, 4, 6] {
            check(devices, heads, types[(i + tp) % 4], tp, tol);
        }
    }
    // Gemma 4 31B's.
    for heads in [(256, 32, 16), (512, 32, 4)] {
        for types in types {
            check(devices, heads, types, 2, tol);
        }
    }
}

#[test]
fn split_by_heads() {
    every_split(&[device_by_kind(DeviceKind::Cpu).unwrap()], 0.0);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GPU"]
fn cuda_split_by_heads() {
    crate::ggml::meta_ext::set_enabled(true);
    let gpus: Vec<Device> = (crate::ggml::devices().into_iter())
        .filter(|d| d.kind() == DeviceKind::Gpu)
        .take(2)
        .collect();
    every_split(&gpus, 2e-5);
}
