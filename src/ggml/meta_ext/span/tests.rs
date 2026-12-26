use super::*;
use crate::ggml::{Backend, ComputeAllocator, Context, types};

/// A window that wraps around its ring's end, read where it lies in a ring of two equal laps
/// ([`mark`], [`place`]), gives the bits of the same keys gathered cell by cell; the same graph
/// then reads another window.
#[test]
fn a_marked_attention_reads_its_span() {
    const D: i64 = 4;
    const HEADS: i64 = 2;
    const RING: usize = 24;
    const N_KV: usize = 16;
    let cpu = Backend::cpu().unwrap();
    let row = (D * HEADS) as usize;
    // One lap of F16 values between 0.5 and 1 (either sign), twice.
    let lap = |salt: usize| -> Vec<u8> {
        let one: Vec<u8> = (0..RING * row)
            .map(|i| (i * 37 + salt) % 101)
            .flat_map(|x| (0x3800u16 + 8 * x as u16 + ((x as u16 & 1) << 15)).to_le_bytes())
            .collect();
        [one.clone(), one].concat()
    };
    let run = |starts_at: &[usize], spans: bool| -> Vec<Vec<f32>> {
        let ctx = Context::new(64, 64);
        let cells = 2 * RING as i64;
        let [k, v] = ["k", "v"].map(|n| {
            ctx.new_tensor(types::F16, &[D * HEADS, cells])
                .named(n)
                .as_input()
        });
        let q = ctx.new_tensor(types::F32, &[D, 1, HEADS]).as_input();
        let mask = ctx.new_tensor(types::F16, &[N_KV as i64, 1]).as_input();
        let rows = ctx.new_tensor(types::I32, &[N_KV as i64]).as_input();
        let start = ctx.new_tensor(types::I32, &[1]).named("start");
        let (d, nb) = (D, 2 * D as usize);
        let (kk, vv) = if spans {
            let view = |t| ctx.view_3d(t, [d, HEADS, N_KV as i64], [nb, nb * HEADS as usize], 0);
            (view(k), view(v))
        } else {
            let get = |t| {
                ctx.reshape_3d(
                    ctx.cast(ctx.get_rows(t, rows), types::F16),
                    d,
                    HEADS,
                    N_KV as i64,
                )
            };
            (get(k), get(v))
        };
        let o = ctx.flash_attn_ext(
            q,
            ctx.permute(kk, [0, 2, 1, 3]),
            ctx.permute(vv, [0, 2, 1, 3]),
            mask,
            0.5,
        );
        if spans {
            mark(o, start);
        }
        let o = o.as_output();
        let mut graph = ctx.new_graph(64);
        graph.expand(o);
        ctx.alloc_graph(&graph, ComputeAllocator::new(cpu.buffer_type()))
            .unwrap();
        let mut cpu = Backend::cpu().unwrap();
        cpu.set_threads(1);
        starts_at
            .iter()
            .map(|&s| {
                k.set_bytes(&lap(0));
                v.set_bytes(&lap(13));
                q.set_f32(&(0..row).map(|i| i as f32 / 7.0 - 0.4).collect::<Vec<_>>());
                mask.set_bytes(&[0; 2 * N_KV]);
                if spans {
                    set_start(start, s);
                    // SAFETY: the allocated node of a graph that is not running.
                    unsafe {
                        assert_eq!(start_of(o.raw()), Some(s));
                        let before = (*o.raw()).op_params;
                        place(o.raw(), s);
                        // Every launch looks changed to ggml-cuda, the same start's too.
                        assert_ne!(before, (*o.raw()).op_params);
                    }
                } else {
                    let ids: Vec<i32> = (0..N_KV).map(|j| ((s + j) % RING) as i32).collect();
                    rows.set_i32(&ids);
                }
                cpu.compute(&graph).unwrap();
                o.to_f32()
            })
            .collect()
    };
    let starts = [0, 5, RING - 1, RING - 8, RING - 1];
    let (spans, gathered) = (run(&starts, true), run(&starts, false));
    assert_eq!(spans, gathered);
    assert_ne!(spans[0], spans[2], "the windows differ");
}

/// Nodes without a mark have no start: ggml's flash attention as built, and any other op.
#[test]
fn other_nodes_have_no_start() {
    let ctx = Context::new(16, 16);
    let x = ctx.new_tensor(types::F32, &[4, 1, 1]);
    let k = ctx.new_tensor(types::F16, &[4, 8, 1]);
    let mask = ctx.new_tensor(types::F16, &[8, 1]);
    let o = ctx.flash_attn_ext(x, k, k, mask, 1.0);
    // SAFETY: live tensors.
    unsafe {
        assert_eq!(start_of(o.raw()), None);
        assert_eq!(start_of(ctx.scale(x, 2.0).raw()), None);
    }
}
