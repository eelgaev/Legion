use std::time::Duration;

use super::*;
use crate::ggml::Backend;
use crate::model::core::Model;
use crate::model::deepseek41::tiny;

fn tiny_gguf(dir: &tempfile::TempDir) -> GgufFile {
    let path = dir.path().join("tiny.gguf");
    tiny::write(&path, 5).unwrap();
    GgufFile::open(&path).unwrap()
}

#[test]
fn shares_halve_heads_groups_and_experts() {
    let dir = tempfile::tempdir().unwrap();
    let g = tiny_gguf(&dir);
    for rank in 0..2 {
        let s = view(&g, rank, 2).unwrap();
        let shape = |n: &str| s.tensor(n).unwrap().shape;
        assert_eq!(s.get_u64("deepseek41.attention.head_count"), Some(2));
        assert_eq!(
            s.get_u64("deepseek41.attention.output_group_count"),
            Some(1)
        );
        let half_heads = (tiny::N_HEAD / 2 * tiny::HEAD) as u64;
        assert_eq!(
            shape("blk.0.attn_q_b.weight"),
            [tiny::Q_LORA as u64, half_heads]
        );
        assert_eq!(shape("blk.0.attn_sinks.weight"), [2]);
        assert_eq!(shape("blk.0.attn_output_a.weight")[2], 1);
        assert_eq!(
            shape("blk.0.attn_output_b.weight"),
            [tiny::O_LORA as u64, tiny::E as u64]
        );
        assert_eq!(
            shape("blk.0.ffn_up_exps.weight")[2],
            tiny::N_EXPERT as u64 / 2
        );
        // Mirrored: the latent, the indexer, the router and the Engram.
        assert_eq!(
            shape("blk.0.attn_kv.weight"),
            g.tensor("blk.0.attn_kv.weight").unwrap().shape
        );
        assert_eq!(
            shape("blk.1.engram_wkv.weight"),
            g.tensor("blk.1.engram_wkv.weight").unwrap().shape
        );
        // The shared expert (F32 in the tiny model) by its width.
        let half = tiny::N_FF as u64 / 2;
        assert_eq!(shape("blk.0.ffn_up_shexp.weight"), [tiny::E as u64, half]);
        assert_eq!(shape("blk.0.ffn_down_shexp.weight"), [half, tiny::E as u64]);
    }
}

fn down(ty: crate::ggml::ffi::ggml_type, width: u64) -> TensorInfo {
    TensorInfo {
        name: "blk.3.ffn_down_shexp.weight".into(),
        ggml_type: ty,
        shape: vec![width, 5120],
        file_index: 0,
        offset: 0,
        size: 0,
    }
}

/// The 1214 GGUFs' shared experts: Q8_0 splits (1152 is 36 blocks of 32), Q5_K and Q6_K don't
/// (1152 is not whole 256-blocks), so their layers alternate between the ranks.
#[test]
fn shared_experts_split_where_blocks_allow_else_alternate() {
    use crate::ggml::types;
    assert_eq!(shared_cut(&down(types::Q8_0, 2304), 3, 2), Shared::Split);
    assert_eq!(shared_cut(&down(types::Q5_K, 2304), 3, 2), Shared::On(1));
    assert_eq!(shared_cut(&down(types::Q6_K, 2304), 4, 2), Shared::On(0));
    assert_eq!(shared_cut(&down(types::Q5_K, 4608), 4, 2), Shared::Split);
    assert_eq!(shared_cut(&down(types::Q8_0, 2304), 5, 1), Shared::Split);
}

#[test]
fn groups_that_do_not_divide_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let g = tiny_gguf(&dir);
    let msg = view(&g, 0, 4).err().unwrap();
    assert!(msg.contains("output_group_count"), "{msg}");
}

/// Two ranks over loopback, each its share on the CPU, summing their partials: the one-rank
/// model's logits up to the rounding of the sums' order.
#[test]
fn two_ranks_give_the_whole_models_logits() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    tiny::write(&path, 5).unwrap();
    let prompt: Vec<u32> = (0..24).map(|i| (i * 37 + 11) % 250).collect();
    let want = {
        let g = GgufFile::open(&path).unwrap();
        let mut b = Backend::cpu().unwrap();
        b.set_threads(2);
        let m = Model::load(&g, |_| b.buffer_type()).unwrap();
        m.prompt_logits_all(&mut b, &prompt).unwrap()
    };
    let cs = crate::tp_net::tests::comms(2, Duration::from_secs(60));
    let threads: Vec<_> = cs
        .into_iter()
        .enumerate()
        .map(|(rank, c)| {
            let (path, prompt) = (path.clone(), prompt.clone());
            std::thread::spawn(move || {
                let handle = crate::tp_net::register(c);
                let g = view(&GgufFile::open(&path).unwrap(), rank, 2).unwrap();
                let mut b = Backend::cpu().unwrap();
                b.set_threads(2);
                let mut m = Model::load(&g, |_| b.buffer_type()).unwrap();
                m.set_tp_comm(Some(handle.id()));
                m.set_tp_moe_ep(rank, 2, None).unwrap();
                let out = m.prompt_logits_all(&mut b, &prompt).unwrap();
                assert!(handle.comm().error().is_none());
                out
            })
        })
        .collect();
    let got: Vec<Vec<f32>> = threads.into_iter().map(|t| t.join().unwrap()).collect();
    let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
    for r in &got {
        let d = want
            .iter()
            .zip(r)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(d <= 1e-4 * scale, "{d} (scale {scale})");
    }
    assert_eq!(got[0], got[1], "every rank's logits alike");
}
