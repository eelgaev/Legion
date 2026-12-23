use std::path::Path;

use super::*;
use crate::model::qwen35::tiny::{self, TinyConfig};
use crate::tp::view;
use crate::tp_net::shard;
use crate::tp_net::tests::tensor_bytes;

/// The tiny dense Qwen3.5, with its MTP head in the same file (`mtp`), and the head alone.
fn files(dir: &Path, mtp: bool) -> [GgufFile; 2] {
    let (m, h) = (dir.join("m.gguf"), dir.join("h.gguf"));
    let cfg = TinyConfig {
        mtp,
        ..Default::default()
    };
    tiny::write(&m, &cfg).unwrap();
    tiny::write_mtp_head(&h, &cfg).unwrap();
    [m, h].map(|p| GgufFile::open(p).unwrap())
}

fn same(mine: &GgufFile, hand: &GgufFile) {
    assert_eq!(mine.tensors().len(), hand.tensors().len());
    for t in hand.tensors() {
        assert_eq!(mine.tensor(&t.name).unwrap().shape, t.shape, "{}", t.name);
        let bytes = tensor_bytes(mine, &t.name);
        assert_eq!(bytes, tensor_bytes(hand, &t.name), "{}", t.name);
    }
}

/// Both ranks' shares of the model and of its MTP head, in the model's file or in its own, are
/// to the byte those of the split by hand.
#[test]
fn the_head_is_cut_as_by_hand() {
    let dir = tempfile::tempdir().unwrap();
    let [m, h] = files(dir.path(), false);
    let p = plan(&[&m, &h], 2).unwrap();
    for rank in 0..2 {
        let hand = shard::view(&m, rank, 2).unwrap();
        same(&view(&m, 0, &p, rank).unwrap(), &hand);
        let hp = Hparams::from_gguf(&hand).unwrap();
        let hand = shard::qwen35::head_view(&h, &hp, rank, 2).unwrap();
        same(&view(&h, 1, &p, rank).unwrap(), &hand);
    }
    let [m, _] = files(dir.path(), true);
    let p = plan(&[&m], 2).unwrap();
    for rank in 0..2 {
        let hand = shard::view(&m, rank, 2).unwrap();
        same(&view(&m, 0, &p, rank).unwrap(), &hand);
    }
}

/// The report has every kind of cut once, the counts, and the sums of a step and of a draft.
#[test]
fn report_lines() {
    let dir = tempfile::tempdir().unwrap();
    let [m, h] = files(dir.path(), false);
    let all = [&m, &h];
    let p = plan(&all, 2).unwrap();
    let r = report(&all, &p);
    for line in [
        "  blk.*.ffn_down.weight x5: columns 0..64 | 64..128\n",
        "  blk.*.ffn_up.weight x5: rows 0..64 | 64..128\n",
        "  qwen35.attention.head_count: 2 | 2\n",
        "sums: 8 a step, 2 a drafted token",
    ] {
        assert!(r.contains(line), "{line:?} in\n{r}");
    }
}

/// Ranks make the same plan of the same files, and another one of others.
#[test]
fn digests() {
    let dir = tempfile::tempdir().unwrap();
    let [m, h] = files(dir.path(), false);
    let of = |files: &[&GgufFile], n| plan(files, n).unwrap().digest;
    assert_eq!(of(&[&m, &h], 2), of(&[&m, &h], 2));
    assert_ne!(of(&[&m, &h], 2), of(&[&m], 2));
    let wide = dir.path().join("w.gguf");
    let cfg = TinyConfig {
        extra_tokens: 1,
        ..Default::default()
    };
    tiny::write(&wide, &cfg).unwrap();
    assert_ne!(of(&[&GgufFile::open(&wide).unwrap()], 2), of(&[&m], 2));
}

#[test]
fn muse_views_and_sums() {
    use crate::model::muse::tiny;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    for (q, kv) in [(tiny::N_HEAD, tiny::N_HEAD_KV), (32, 2)] {
        tiny::write_heads(&path, 3, q, kv).unwrap();
        let g = GgufFile::open(&path).unwrap();
        for n in 2..=8 {
            let p = plan(&[&g], n).unwrap();
            let split = n <= q as usize;
            let said = report(&[&g], &p);
            if !split {
                assert!(said.contains("head_count whole: fewer entries than ranks"));
            }
            if kv == 2 && n == 3 {
                assert!(said.contains(
                    "Q 0..12, KV 0..1, 512 B | Q 12..20, KV 0..2, 1024 B | Q 20..32, KV 1..2, 512 B"
                ));
                assert!(said.contains("2 extra KV copies, uneven"));
            }
            let mut bytes = vec![];
            assert_eq!(p.joins.len(), tiny::N_LAYER * if split { 2 } else { 1 });
            let mut heads = 0;
            let mut rows = 0;
            for rank in 0..n {
                let mine = view(&g, 0, &p, rank).unwrap();
                let hp = Hparams::from_gguf(&mine).unwrap();
                assert!(hp.arch.sliding_layer(&hp, 0));
                assert!(!hp.arch.sliding_layer(&hp, 3));
                if q == 32 && n == 3 {
                    use crate::model::core::{KV_BLOCK, KvPool, KvRing};
                    let cpu = crate::ggml::Backend::cpu().unwrap().buffer_type();
                    let ring = KvRing::for_window(tiny::WINDOW as usize, 16, 1);
                    let layers: Vec<_> = (0..hp.n_layer).collect();
                    let pool =
                        KvPool::new_ring(&hp, cpu, 4, &layers, Some(ring), KvTypes::default())
                            .unwrap();
                    assert_eq!(pool.n_blocks(), 4);
                    assert!(pool.is_ring(0) && !pool.is_ring(3));
                    let bytes = if rank == 1 { 1024 } else { 512 };
                    assert_eq!(pool.bytes_per_block(), bytes * KV_BLOCK);
                    let (k, v) = pool.pools(0);
                    assert_eq!(k.nb()[1] + v.nb()[1], bytes);
                }
                let group = q / kv;
                let start = if split { heads } else { 0 };
                let first = start / group;
                assert_eq!(hp.n_head_kv, (start + hp.n_head - 1) / group + 1 - first);
                for name in ["blk.0.attn_k.weight", "blk.0.attn_v.weight"] {
                    let all = tensor_bytes(&g, name);
                    let stride = all.len() / kv as usize;
                    let offset = first as usize * stride;
                    assert_eq!(
                        tensor_bytes(&mine, name),
                        all[offset..offset + hp.n_head_kv as usize * stride]
                    );
                }
                let total: u64 = mine.tensors().iter().map(|t| t.size).sum();
                bytes.push(total.to_string());
                assert!(crate::model::core::paged::supported(
                    hp.head_dim,
                    hp.n_head,
                    hp.n_head_kv
                ));
                heads += hp.n_head;
                let ff = mine.get_u64("muse-glimmer.feed_forward_length").unwrap();
                rows += ff;
                for il in 0..hp.n_layer {
                    let shape = |name| {
                        mine.tensor(&format!("blk.{il}.{name}.weight"))
                            .unwrap()
                            .shape
                    };
                    assert_eq!(shape("ffn_down")[0], ff);
                    assert_eq!(shape("ffn_gate")[1], ff);
                    assert_eq!(shape("ffn_up")[1], ff);
                    assert_eq!(shape("attn_gate")[1], (hp.n_head * hp.head_dim) as u64);
                    assert_eq!(shape("attn_output")[0], shape("attn_gate")[1]);
                }
                if n == 2 {
                    let hand = shard::view(&g, rank, 2).unwrap();
                    same(&mine, &hand);
                    assert_eq!(hp, Hparams::from_gguf(&hand).unwrap());
                }
            }
            assert!(said.contains(&format!("weight bytes: {} of", bytes.join(" | "))));
            assert_eq!(heads, if split { q } else { q * n as i64 });
            assert_eq!(rows, tiny::N_FF as u64);
        }
    }
}

#[test]
fn nemochonk_matches_the_pair_including_the_head() {
    use crate::model::nemochonk;
    let dir = tempfile::tempdir().unwrap();
    let (m, h) = (dir.path().join("m.gguf"), dir.path().join("h.gguf"));
    nemochonk::tiny::write_with_mtp(&m, &h, 5, 8).unwrap();
    let files = [m, h].map(|f| GgufFile::open(f).unwrap());
    let p = plan_for(&[&files[0], &files[1]], &[SPEED; 2], true).unwrap();
    let writes = p
        .global
        .nodes
        .iter()
        .filter(|n| n.site.op == crate::tp::Role::Steer as u16);
    assert_eq!(writes.map(|n| n.site.space).collect::<Vec<_>>(), [0; 10]);
    for rank in 0..2 {
        for (file, g) in files.iter().enumerate() {
            let hand = shard::view(g, rank, 2).unwrap();
            let mine = view(g, file as u32, &p, rank).unwrap();
            same(&mine, &hand);
            let hp = |g| Hparams::from_gguf(g).unwrap();
            assert_eq!(hp(&mine).n_head, hp(&hand).n_head);
            assert_eq!(nemochonk::params(&hp(&mine)), nemochonk::params(&hp(&hand)));
        }
    }
}

#[test]
fn qwen4_pair_keeps_the_host_table_and_cuts_both_experts() {
    use crate::model::qwen4;
    let dir = tempfile::tempdir().unwrap();
    let (m, h) = (dir.path().join("target.gguf"), dir.path().join("head.gguf"));
    qwen4::tiny::write_tp(&m, Some(&h), 11).unwrap();
    let files = [m, h].map(|path| GgufFile::open(path).unwrap());
    let all = [&files[0], &files[1]];
    let mut tensors = files[0].tensors();
    tensors.extend(files[1].tensors());
    let both = header(
        &files[0],
        &[
            ("qwen4exp.block_count", Some(5)),
            ("qwen4exp.nextn_predict_layers", Some(1)),
        ],
        tensors,
    );
    let replaced = plan(&[&both, &files[1]], 2).unwrap();
    let params = &replaced.global.params;
    let mut head = params.iter().filter(|x| x.name.starts_with("blk.4."));
    assert!(head.clone().any(|x| x.file == 1));
    assert!(head.all(|x| x.file == 1));
    let p = plan_for(&all, &[SPEED; 2], true).unwrap();
    let said = report(&all, &p);
    assert!(said.contains("sums: 8 a step, 2 a drafted token"), "{said}");
    let writes = p
        .global
        .nodes
        .iter()
        .filter(|n| n.site.op == crate::tp::Role::Steer as u16);
    assert_eq!(writes.map(|n| n.site.space).collect::<Vec<_>>(), [0; 8]);
    for rank in 0..2 {
        for (i, g) in all.iter().enumerate() {
            let hand = shard::view(g, rank, 2).unwrap();
            let mine = view(g, i as u32, &p, rank).unwrap();
            same(&mine, &hand);
            for (key, _) in hand.metadata() {
                if key.starts_with("qwen4exp.") {
                    assert_eq!(mine.get_u64(&key), hand.get_u64(&key), "{key}");
                }
            }
            if i == 0 {
                assert!(crate::model::core::Model::ngram_table_info(&mine).is_some());
            }
        }
    }
}

fn header(
    g: &GgufFile,
    changes: &[(&str, Option<u32>)],
    tensors: Vec<crate::gguf::TensorInfo>,
) -> GgufFile {
    use crate::gguf::{GgufWriter, Value};
    let mut meta = GgufWriter::new();
    for (key, v) in g.metadata() {
        if !changes.iter().any(|c| c.0 == key) {
            meta.set(&key, &v).unwrap();
        }
    }
    for &(key, value) in changes {
        if let Some(n) = value {
            meta.set(key, &Value::U32(n)).unwrap();
        }
    }
    GgufFile::synthetic(
        meta,
        g.path().into(),
        vec![g.path().into()],
        tensors,
        Default::default(),
    )
    .unwrap()
}

#[test]
fn qwen35_checks_counts_and_derives_missing_ffn_width() {
    let dir = tempfile::tempdir().unwrap();
    let [m, _] = files(dir.path(), false);
    for bad in [
        ("qwen35.ssm.time_step_rank", Some(0)),
        ("qwen35.nextn_predict_layers", Some(99)),
    ] {
        assert!(plan(&[&header(&m, &[bad], m.tensors())], 2).is_err());
    }
    let mut tensors = m.tensors();
    tensors
        .iter_mut()
        .find(|t| t.name == "token_embd.weight")
        .unwrap()
        .shape
        .truncate(1);
    assert!(plan(&[&header(&m, &[], tensors)], 2).is_err());
    let key = "qwen35.feed_forward_length";
    let g = header(&m, &[(key, None)], m.tensors());
    let p = plan(&[&g], 2).unwrap();
    assert_eq!(view(&g, 0, &p, 0).unwrap().get_u64(key), Some(64));
    assert!(plan(&[&m, &m], 2).is_err());
}

#[test]
fn gemma_pair_cuts_target_and_assistant_as_by_hand() {
    use crate::model::gemma4::tiny;
    let dir = tempfile::tempdir().unwrap();
    let (m, h) = (dir.path().join("m.gguf"), dir.path().join("h.gguf"));
    tiny::write_dense(&m, 11).unwrap();
    tiny::write_assistant(&h, 5).unwrap();
    let [m, h] = [m, h].map(|p| GgufFile::open(p).unwrap());
    let files = [&m, &h];
    let p = plan_for(&files, &[SPEED; 2], true).unwrap();
    let writes = p
        .global
        .nodes
        .iter()
        .filter(|n| n.site.op == crate::tp::Role::Steer as u16);
    assert_eq!(writes.map(|n| n.site.space).collect::<Vec<_>>(), [0; 14]);
    assert!(report(&files, &p).contains("sums: 14 a step, 4 a drafted token"));
    for rank in 0..2 {
        let mine = view(&m, 0, &p, rank).unwrap();
        let hand = shard::view(&m, rank, 2).unwrap();
        same(&mine, &hand);
        assert_eq!(
            Hparams::from_gguf(&mine).unwrap(),
            Hparams::from_gguf(&hand).unwrap()
        );
        let hand = shard::assistant_view(&h, (128, 2), (256, 2), rank, 2).unwrap();
        same(&view(&h, 1, &p, rank).unwrap(), &hand);
    }
    let missing = header(
        &m,
        &[("gemma4.attention.shared_kv_layers", Some(99))],
        m.tensors(),
    );
    assert!(plan(&[&missing], 2).is_err());
    let error = plan(&files, 5).unwrap_err();
    assert!(error.contains("query heads"), "{error}");
}

#[test]
fn gemma_logits_on_both_sides_of_the_window() {
    use crate::ggml::Backend;
    use crate::model::core::{Model, pair::sum::PairSum};
    use crate::model::gemma4::tiny;
    use std::sync::Arc;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    let prompt: Vec<u32> = (0..12).map(|i| (i * 7 + 3) % 50).collect();
    let logits = |m: Model| {
        let mut b = Backend::cpu().unwrap();
        b.set_threads(1);
        m.prompt_logits_all(&mut b, &prompt).unwrap()
    };
    for dense in [true, false] {
        if dense {
            tiny::write_dense(&path, 3).unwrap();
        } else {
            tiny::write(&path, 3).unwrap();
        }
        let g = GgufFile::open(&path).unwrap();
        let cpu = Backend::cpu().unwrap().buffer_type();
        let whole = logits(Model::load(&g, |_| cpu).unwrap());
        let run = |hand| {
            let p = plan(&[&g], 2).unwrap();
            if !dense {
                assert_eq!(p.joins.len(), 16);
                let share = view(&g, 0, &p, 0).unwrap();
                assert_eq!(
                    share.tensor("blk.1.ffn_gate_up_exps.weight").unwrap().shape,
                    [64, 32, 8]
                );
                assert_eq!(
                    share.tensor("blk.1.ffn_down_exps.scale").unwrap().shape,
                    [8]
                );
            }
            let sum = Arc::new(PairSum::new([cpu; 2], cpu, 4096).unwrap());
            let forward = |rank| {
                let share = if hand {
                    shard::view(&g, rank, 2)
                } else {
                    view(&g, 0, &p, rank)
                }
                .unwrap();
                let mut m = Model::load(&share, |_| cpu).unwrap();
                m.set_tp_pair(Some((sum.clone(), rank)));
                if !hand {
                    m.set_tp_plan(&p, rank);
                }
                logits(m)
            };
            std::thread::scope(|s| {
                let other = s.spawn(|| forward(1));
                let result = forward(0);
                assert_eq!(result, other.join().unwrap());
                result
            })
        };
        let got = run(false);
        if dense {
            let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
            assert_eq!(bits(got.clone()), bits(run(true)));
        }
        let scale = whole.iter().map(|x| x.abs()).fold(1., f32::max);
        assert_eq!(whole.len(), got.len());
        for (a, b) in whole.iter().zip(got) {
            assert!((a - b).abs() <= 5e-3 * scale, "dense {dense}: {a} vs {b}");
        }
    }
}
