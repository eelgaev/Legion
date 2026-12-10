use super::*;

#[test]
fn only_one_stage_rounds_of_one_micro_chunk_gather_ahead() {
    assert!(applies(true, 1, 1, true, true));
    // Switched off, several stages or micro-chunks (their rounds gather their own), no rows
    // gathered on the host from memory, or no tokens named.
    assert!(!applies(false, 1, 1, true, true));
    assert!(!applies(true, 2, 1, true, true));
    assert!(!applies(true, 1, 2, true, true));
    assert!(!applies(true, 1, 1, false, true));
    assert!(!applies(true, 1, 1, true, false));
}

#[test]
fn the_next_group_is_the_named_tokens_in_their_slot() {
    let next = PromptNextTokens {
        slot: 3,
        tokens: vec![7, 8, 9],
    };
    let g = next_group(&next);
    assert_eq!(g.slot, 3);
    assert!(!g.verify);
    let [s] = &g.seqs[..] else {
        panic!("one sequence")
    };
    assert_eq!(s.tokens, &[7, 8, 9]);
    assert!(s.media.is_none());
}

/// The tiny qwen4exp on one CPU stage, a prompt in three steps, each naming the next one's
/// tokens: the second and third steps' fills write the rows gathered while the step before
/// computed, and the logits are bit-identical to the same steps without it. Tokens named
/// wrongly are never written (the fill gathers its own rows), with the same bits too.
#[test]
fn next_chunk_rows_gathered_ahead_change_no_bit() {
    use crate::ggml::Backend;
    use crate::model::core::Model;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    crate::model::qwen4::tiny::write(&path, None, 5).unwrap();
    let gguf = crate::gguf::GgufFile::open(&path).unwrap();
    let prompt: Vec<u32> = (0..90u32).map(|i| 32 + (i * 13 + 7) % 90).collect();
    // `ahead`: gather ahead at all; `wrong`: name other tokens than the next step's.
    let run = |ahead: bool, wrong: bool| -> (Vec<f32>, u64) {
        let mut b = Backend::cpu().unwrap();
        b.set_threads(2);
        b.set_use_ref(true);
        let host = b.buffer_type();
        let model = Model::load(&gguf, |_| host).unwrap();
        let n = model.hp.n_layer;
        let mut exec = Executor::new_staged(model, vec![(b, 0..n)], 8, 1, 0).unwrap();
        exec.set_ple_ahead(ahead);
        let blocks: Vec<u32> = (0..8).collect();
        let mut rows = Vec::new();
        let mut n_past = 0;
        let lens = [40, 30, 20];
        for (i, &len) in lens.iter().enumerate() {
            let next = lens.get(i + 1).map(|&l| {
                let mut tokens = prompt[n_past + len..n_past + len + l].to_vec();
                if wrong {
                    tokens[0] ^= 1;
                }
                PromptNextTokens { slot: 0, tokens }
            });
            exec.set_prompt_next_tokens(next);
            let out = exec
                .step(&[Group {
                    slot: 0,
                    verify: false,
                    seqs: vec![SeqInput {
                        tokens: &prompt[n_past..n_past + len],
                        n_past,
                        blocks: &blocks,
                        ring: 0,
                        logits: Logits::Last,
                        media: None,
                    }],
                }])
                .unwrap();
            rows.extend(out.rows.into_iter().flatten());
            n_past += len;
        }
        (rows, exec.ple_ahead_hits())
    };
    let (plain, no_hits) = run(false, false);
    let (ahead, hits) = run(true, false);
    let (wrong, wrong_hits) = run(true, true);
    assert_eq!(no_hits, 0);
    assert_eq!(hits, 2);
    assert_eq!(wrong_hits, 0);
    assert!(plain.iter().all(|x| x.is_finite()));
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&plain), bits(&ahead));
    assert_eq!(bits(&plain), bits(&wrong));
}
