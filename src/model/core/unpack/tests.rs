use super::*;
use crate::ggml::{Backend, ComputeAllocator};

#[test]
fn the_plan_reads_the_fewer_rows_and_stays_under_the_limit() {
    let mib = |m: usize| m << 20;
    // GLM-5.3-Flash: 1 KiB a position, up to 2,048 + 7 positions a token.
    let p = |n, blocks: i64| plan(n, Some(2055), blocks, blocks * 64, 1024, mib(256));
    // A decode step picks; over a short chat the whole of it is less.
    assert_eq!(p(1, 1000), Plan::Picked(1));
    assert_eq!(p(1, 16), Plan::Listed(16));
    // A prompt step takes every block once, up to 262,144 positions ...
    assert_eq!(p(4096, 4096), Plan::Listed(4096));
    // ... and past them pieces of as many tokens as fit.
    assert_eq!(p(4096, 4112), Plan::Picked(127));
    assert!(127 * 2055 * 1024 <= mib(256) && 128 * 2055 * 1024 > mib(256));
    // Dense attention can't be cut by tokens.
    let dense = plan(4096, None, 16384, 1 << 20, 1024, mib(256));
    assert_eq!(dense, Plan::Listed(16384));
    // At least a token a piece, whatever it takes.
    assert_eq!(plan(9, Some(99), 64, 4096, 1024, 1), Plan::Picked(1));
}

/// Two sequences of three tokens: each row's cells through its own sequence's blocks, and a table
/// and selection that find the copies. `backend` runs it.
fn picks(mut b: Backend) {
    let (cap, n_tok) = (130usize, 3usize);
    let table: Vec<i32> = vec![5, 2, 9, 7, 1, 4];
    let counts = [1, 130, 0, 64, 129, 2];
    let mut sel = Vec::new();
    for (t, &c) in counts.iter().enumerate() {
        sel.push(c);
        sel.extend((0..cap as i32).map(|j| if j < c { j + t as i32 * 11 } else { -1 }));
    }
    // From the group's second token on.
    let (first, n) = (1usize, 5usize);
    let inputs = Context::new(4, 0);
    let tt = inputs.new_tensor(types::I32, &[3, 2]);
    let ts = inputs.new_tensor(types::I32, &[1 + cap as i64, 6]);
    inputs.alloc_tensors(b.buffer_type()).unwrap();
    let bytes = |v: &[i32]| v.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>();
    tt.set_bytes(&bytes(&table));
    ts.set_bytes(&bytes(&sel));
    let ctx = Context::new(64, 64);
    let nb1 = ts.nb()[1];
    let part = ctx.view_2d(ts, [1 + cap as i64, n as i64], nb1, first * nb1);
    let p = picked(&ctx, tt, part, first as i64, n_tok as i64);
    let outs = [p.ids, p.table, p.sel].map(|t| ctx.cont(t));
    let mut graph = ctx.new_graph(64);
    outs.iter().for_each(|&t| graph.expand(t));
    ctx.alloc_graph(&graph, ComputeAllocator::new(b.buffer_type()))
        .unwrap();
    b.compute(&graph).unwrap();
    let [ids, tab, new] = outs.map(|t| t.to_i32());
    assert_eq!(tab, (0..(cap * n).div_ceil(64) as i32).collect::<Vec<_>>());
    for i in 0..n {
        let t = first + i;
        assert_eq!(new[i * (1 + cap)], counts[t], "token {t}");
        for j in 0..cap {
            let at = new[i * (1 + cap) + 1 + j] as usize;
            assert_eq!(at, i * cap + j, "token {t}, position {j}");
            let want = if (j as i32) < counts[t] {
                let pos = j + t * 11;
                table[t / n_tok * 3 + pos / 64] * 64 + (pos % 64) as i32
            } else {
                0
            };
            assert_eq!(ids[at], want, "token {t}, position {j}");
        }
    }
}

#[test]
fn picked_rows_are_found_where_their_copies_lie() {
    picks(Backend::cpu().unwrap());
}

#[test]
#[ignore = "needs a GPU"]
fn picked_rows_are_the_same_on_a_gpu() {
    use crate::ggml::{DeviceKind, device_by_kind};
    let gpu = device_by_kind(DeviceKind::Gpu)
        .or_else(|| device_by_kind(DeviceKind::IntegratedGpu))
        .expect("a GPU");
    picks(gpu.init().unwrap());
}

/// A dense group lists its longest sequence's positions for every sequence; sparse attention stays
/// under its limit, but within its budget it is dense.
#[test]
fn the_fit_counts_every_sequence_of_a_group() {
    use crate::gguf::GgufFile;
    use crate::model::{glm_dsa, nemochonk};
    let q8 = KvTypes {
        k: KvType::Q8_0,
        v: KvType::Q8_0,
    };
    let dir = tempfile::tempdir().unwrap();
    let (dense, sparse) = (dir.path().join("dense"), dir.path().join("sparse"));
    glm_dsa::tiny::write_gguf(&dense, 5, glm_dsa::tiny::Form::Plain).unwrap();
    nemochonk::tiny::write_for_gpu(&sparse, 5, 2048).unwrap();
    let hp = |p| Hparams::from_gguf(&GgufFile::open(p).unwrap()).unwrap();
    let (dense, sparse) = (hp(&dense), hp(&sparse));
    let one = step_bytes(&dense, q8, 4096, 1);
    assert!(one > 0);
    assert_eq!(step_bytes(&dense, q8, 4096, 16), 16 * one);
    assert_eq!(step_bytes(&dense, KvTypes::default(), 4096, 16), 0);
    // K and V of 128 values each.
    let cell = 2 * 128 * 2;
    assert_eq!(step_bytes(&sparse, q8, 4096, 16), 16 * 4096 * cell);
    assert_eq!(step_bytes(&sparse, q8, 1 << 20, 16), MAX_BYTES);
    assert_eq!(step_bytes(&sparse, q8, 1 << 20, 512), 512 * 2048 * cell);
    // IQ4_NL rows of 128 values are read by whole blocks, every position of them.
    let iq4 = KvTypes {
        k: KvType::Iq4Nl,
        v: KvType::Iq4Nl,
    };
    assert_eq!(step_bytes(&sparse, iq4, 1 << 20, 16), (16 << 20) * cell);
}

/// A model with sparse and dense attention layers: the limit holds for the sparse ones only.
#[test]
fn the_fit_counts_a_dense_layer_beside_sparse_ones() {
    use crate::gguf::GgufFile;
    use crate::model::qwen4;
    let bf16 = KvTypes {
        k: KvType::Bf16,
        v: KvType::Bf16,
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("qwen4");
    qwen4::tiny::write_cuda_indexer(&path, None, 5).unwrap();
    let hp = || Hparams::from_gguf(&GgufFile::open(&path).unwrap()).unwrap();
    let before = hp();
    assert_eq!(step_bytes(&before, bf16, 1 << 20, 16), MAX_BYTES);

    // Every second layer attends, not every fourth: layer 1 too, which has no compress ratio. The
    // value's type and the value (u32 each) follow its key.
    let mut bytes = std::fs::read(&path).unwrap();
    let key = b"full_attention_interval";
    let at = bytes.windows(key.len()).position(|w| w == key).unwrap() + key.len() + 4;
    assert_eq!(bytes[at..at + 4], 4u32.to_le_bytes());
    bytes[at..at + 4].copy_from_slice(&2u32.to_le_bytes());
    std::fs::write(&path, bytes).unwrap();
    let hp = hp();
    assert!(hp.is_attention(1) && !hp.arch.indexed(1) && hp.arch.indexed(3));
    let (d, heads) = hp.kv_dims(1);
    let cell = (d * heads) as usize * 2 * 2;
    assert_eq!(step_bytes(&hp, bf16, 1 << 20, 16), (16 << 20) * cell);
}

/// Small sparse steps, prompts and dense attention each say for themselves whether they read copies.
#[test]
fn each_kind_of_step_has_its_own_rule() {
    let n = crate::model::qwen4::qsa_attn::DECODE_TOKENS;
    let prompts = Copies {
        prompts: true,
        ..Default::default()
    };
    assert!(prompts.any() && !Copies::default().any());
    assert!(!prompts.step(true, n) && prompts.step(true, n + 1));
    assert!(!prompts.step(false, n + 1));
    let small = Copies {
        small: true,
        ..Default::default()
    };
    assert!(small.step(true, n) && !small.step(true, n + 1));
    let dense = Copies {
        dense: true,
        ..Default::default()
    };
    assert!(dense.step(false, 1) && !dense.step(true, 1));
}
