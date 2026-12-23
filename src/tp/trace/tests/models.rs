//! The tiny models, run through Legion's executor and drafters on the CPU.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::engine::sampling::Rng;
use crate::ggml::Backend;
use crate::gguf::GgufFile;

use crate::model::core::{Executor, Group, Hparams, Logits, Model, ModelError, Pool, SeqInput};
use crate::model::{
    deepseek41, gemma4, glm_dsa, glm5next, inkling2, muse, nemochonk, nemotron_h, qwen4, qwen35,
};
use crate::spec::dflash::tiny as dflash;
use crate::spec::dflash::weights::{FfnCut, cut_matrix, ffn_cut_of};
use crate::spec::dflash::{DflashDrafter, DflashOptions};
use crate::spec::dspark::DsparkDrafter;
use crate::spec::dspark_ds41::{self, Ds41Dspark};
use crate::spec::eagle3::{self, DraftMode, Eagle3Drafter, Eagle3Options};
use crate::spec::{Draft, DraftRequest, ModelDrafter, TargetInfo};
use crate::tp::trace::record::{Trace, record};
use crate::tp_net::shard;
use crate::tp_net::tests::tensor_bytes;

/// A tiny model (or drafter), its files and its steps' graphs.
pub struct Case {
    pub name: &'static str,
    pub files: Vec<PathBuf>,
    pub trace: Trace,
    /// Rank `r`'s bytes of every tensor of the files over `n` ranks by the hand-written rules, or
    /// why there are none.
    pub hand: Box<dyn Fn(usize, usize) -> Result<Vec<Bytes>, String>>,
    _dir: tempfile::TempDir,
}

/// Tensors' bytes by name.
pub type Bytes = HashMap<String, Vec<u8>>;

const PROMPT: usize = 12;

fn bytes_of(g: &GgufFile) -> Bytes {
    let all = g.tensors().into_iter().map(|t| t.name);
    all.map(|n| (n.clone(), tensor_bytes(g, &n))).collect()
}

fn group<'a>(tokens: &'a [u32], n_past: usize, blocks: &'a [u32], logits: Logits) -> Group<'a> {
    Group {
        slot: 0,
        verify: false,
        seqs: vec![SeqInput {
            tokens,
            n_past,
            blocks,
            ring: 0,
            logits,
            media: None,
        }],
    }
}

/// A model's steps, each followed by its MTP head's step if it has one (in its own file, or in
/// another one): a prompt and a decode step; a verify step of four tokens of which two are kept;
/// a decode step; the state before the verify step restored, and a decode step from there.
fn model(name: &'static str, write: impl FnOnce(&Path, &Path)) -> Case {
    let dir = tempfile::tempdir().unwrap();
    let (path, head) = (dir.path().join("m.gguf"), dir.path().join("head.gguf"));
    write(&path, &head);
    let mut b = Backend::cpu().unwrap();
    b.set_threads(2);
    let mut m = Model::load(&GgufFile::open(&path).unwrap(), |_| b.buffer_type()).unwrap();
    let mut files = vec![path];
    if head.exists() {
        m.load_mtp(&GgufFile::open(&head).unwrap(), |_| b.buffer_type())
            .unwrap();
        files.push(head);
    }
    let mtp = m.has_mtp();
    let n_layer = m.hp.n_layer;
    let mut e = Executor::new(m, b, 16, 2, 1).unwrap();
    e.enable_spec(4).unwrap();
    if mtp {
        e.enable_mtp().unwrap();
        e.capture_hidden(vec![n_layer - 1]);
    }
    let blocks: Vec<u32> = (0..16).collect();
    let step = |e: &mut Executor, tokens: &[u32], past: usize, verify: bool| -> Option<u32> {
        let mut g = group(tokens, past, &blocks, Logits::All);
        g.verify = verify;
        let out = match e.step(&[g]) {
            // Not every architecture verifies drafts.
            Err(ModelError::Unsupported(_)) if verify => return None,
            out => out.unwrap(),
        };
        let next = *out.argmax.last().unwrap();
        if mtp {
            let mut fed = tokens[1..].to_vec();
            fed.push(next);
            let g = [group(&fed, past, &blocks, Logits::Last)];
            e.mtp_step(&g, &out.hidden[0]).unwrap();
        }
        Some(next)
    };
    let prompt: Vec<u32> = (0..PROMPT as u32).map(|i| (i * 7 + 3) % 50).collect();
    let trace = record(|| {
        let a = step(&mut e, &prompt, 0, false).unwrap();
        let b = step(&mut e, &[a], PROMPT, false).unwrap();
        let past = PROMPT + 1;
        e.copy_states(&[(Pool::Seq, 0, Pool::Saved, 0)]).unwrap();
        if step(&mut e, &[b, 5, 6, 7], past, true).is_some() {
            e.commit(&[(0, 2)]).unwrap();
            step(&mut e, &[9], past + 2, false);
            e.copy_states(&[(Pool::Saved, 0, Pool::Seq, 0)]).unwrap();
        }
        step(&mut e, &[b], past, false);
    });
    let paths = files.clone();
    let hand = move |r, n| {
        let open = |i: usize| GgufFile::open(&paths[i]).unwrap();
        let share = shard::view(&open(0), r, n)?;
        let mut out = vec![share];
        if paths.len() > 1 {
            let h = open(1);
            let all = Hparams::from_gguf(&open(0)).unwrap();
            out.push(match h.architecture().unwrap().as_str() {
                "qwen35" => {
                    let here = Hparams::from_gguf(&out[0]).unwrap();
                    shard::qwen35::head_view(&h, &here, r, n)?
                }
                "gemma4-assistant" => {
                    let kv = |il| {
                        let (d, kv) = gemma4::params(&all).unwrap().kv_dims(il);
                        (d as u64, kv as u64)
                    };
                    let last = all.n_layer - 1;
                    shard::assistant_view(&h, kv(last - 1), kv(last), r, n)?
                }
                _ => shard::view(&h, r, n)?,
            });
        }
        Ok(out.iter().map(bytes_of).collect())
    };
    Case {
        name,
        files,
        trace,
        hand: Box::new(hand),
        _dir: dir,
    }
}

/// Two calls of a drafter that reads `layers` hidden rows of width `e` a position.
fn drafter(
    name: &'static str,
    write: impl FnOnce(&Path, &Path),
    target: (usize, usize, usize),
    load: impl FnOnce(&TargetInfo) -> Box<dyn ModelDrafter>,
    hand: impl Fn(&GgufFile, usize, usize) -> Result<Bytes, String> + 'static,
) -> Case {
    let dir = tempfile::tempdir().unwrap();
    let (model, draft) = (dir.path().join("m.gguf"), dir.path().join("d.gguf"));
    write(&model, &draft);
    let (n_layer, n_embd, n_vocab) = target;
    let info = TargetInfo {
        n_layer,
        n_embd,
        n_vocab,
        model,
        draft: Some(draft.clone()),
        gpu: false,
        threads: 2,
        ctx_size: 512,
        max_seqs: 1,
        use_ref: false,
    };
    let mut d = load(&info);
    let layers = d.hidden_layers().len();
    let mut rng = Rng::new(3);
    let tokens: Vec<u32> = (0..PROMPT as u32 + 3).map(|i| (i * 7 + 3) % 50).collect();
    let trace = record(|| {
        for (start, ran) in [(0, PROMPT), (PROMPT, 2)] {
            let rows: Vec<Vec<f32>> = (0..layers)
                .map(|_| {
                    (0..ran * n_embd)
                        .map(|_| rng.next_f64() as f32 * 2.0 - 1.0)
                        .collect()
                })
                .collect();
            d.step(&mut [DraftRequest {
                seq: 1,
                tokens: &tokens[..start + ran + 1],
                start,
                ran,
                hidden: rows.iter().map(|r| r.as_slice()).collect(),
                max: 4,
                out: &mut Draft::default(),
            }])
            .unwrap()
        }
    });
    let bytes = draft.clone();
    let hand = move |r, n| hand(&GgufFile::open(&bytes).map_err(|e| e.to_string())?, r, n);
    Case {
        name,
        files: vec![draft],
        trace,
        hand: Box::new(move |r, n| hand(r, n).map(|b| vec![b])),
        _dir: dir,
    }
}

/// A DFlash-family drafter of the tiny qwen35.
fn dflash_of(name: &'static str, c: dflash::TinyDraft) -> Case {
    let spark = c.markov_rank.is_some();
    drafter(
        name,
        |m, d| {
            qwen35::tiny::write(m, &Default::default()).unwrap();
            dflash::write_gguf(d, &c).unwrap();
        },
        (4, 64, 259),
        |i| {
            let o = DflashOptions::default();
            match spark {
                true => Box::new(DsparkDrafter::load(i, o).unwrap()),
                false => Box::new(DflashDrafter::load(i, o).unwrap()),
            }
        },
        // `--tp-draft-split`: every layer's FFN.
        |g, r, n| {
            let n_ff = g.tensor("blk.0.ffn_down.weight").unwrap().shape[0] as usize;
            let rows = r * n_ff / n..(r + 1) * n_ff / n;
            let mut all = bytes_of(g);
            for t in g.tensors() {
                let shape: Vec<i64> = t.shape.iter().map(|&s| s as i64).collect();
                let cut = FfnCut {
                    rows: rows.clone(),
                    n_ff,
                };
                if let Some((cut, _)) = ffn_cut_of(&t.name, &shape, &cut)? {
                    let part = cut_matrix(&all[&t.name], 4, shape[0] as usize, &cut);
                    all.insert(t.name, part);
                }
            }
            Ok(all)
        },
    )
}

/// Makes a case.
pub type Make = Box<dyn FnOnce() -> Case>;

/// The models that describe themselves.
pub fn described() -> Vec<Make> {
    let mut all = all();
    vec![all.remove(MUSE), all.remove(0)]
}

/// Muse's place in [`all`]; dense Qwen3.5 is the first.
const MUSE: usize = 10;

/// Every tiny model and drafter.
pub fn all() -> Vec<Make> {
    fn make(f: impl FnOnce() -> Case + 'static) -> Make {
        Box::new(f)
    }
    vec![
        make(|| {
            model("qwen35 + MTP", |m, h| {
                qwen35::tiny::write(m, &Default::default()).unwrap();
                qwen35::tiny::write_mtp_head(h, &Default::default()).unwrap();
            })
        }),
        make(|| {
            model("qwen4exp + MTP", |m, h| {
                qwen4::tiny::write_tp(m, Some(h), 5).unwrap()
            })
        }),
        make(|| {
            model("nemotron_h_moe + MTP", |m, _| {
                nemotron_h::tiny::write(m, 5).unwrap()
            })
        }),
        make(|| {
            model("nemotron_h_moe, latent MoE", |m, _| {
                nemotron_h::tiny::write_puzzle(m, 5, nemotron_h::tiny::Latent::Random).unwrap()
            })
        }),
        make(|| {
            model("gemma4 dense + assistant", |m, h| {
                gemma4::tiny::write_dense(m, 3).unwrap();
                gemma4::tiny::write_assistant(h, 5).unwrap();
            })
        }),
        make(|| {
            model("gemma4 MoE + PLE", |m, _| {
                gemma4::tiny::write(m, 3).unwrap();
            })
        }),
        make(|| {
            model("glm5-next + MTP", |m, _| {
                glm5next::tiny::write(m, 5).unwrap()
            })
        }),
        make(|| {
            model("glm-dsa", |m, _| {
                glm_dsa::tiny::write_gguf(m, 5, glm_dsa::tiny::Form::Looped).unwrap()
            })
        }),
        make(|| {
            model("deepseek41", |m, _| {
                deepseek41::tiny::write(m, 5).unwrap();
            })
        }),
        make(|| {
            model("inkling2", |m, _| {
                inkling2::tiny::write(m, 5, inkling2::tiny::Layout::Mainline).unwrap()
            })
        }),
        make(|| model("muse-glimmer", |m, _| muse::tiny::write(m, 3).unwrap())),
        make(|| {
            model("nemochonk + MTP", |m, h| {
                nemochonk::tiny::write_with_mtp(m, h, 5, 4096).unwrap()
            })
        }),
        make(|| dflash_of("DFlash", Default::default())),
        make(|| {
            dflash_of(
                "DFlash 2",
                dflash::TinyDraft {
                    v2: Some(dflash::TINY_V2),
                    ..Default::default()
                },
            )
        }),
        make(|| {
            dflash_of(
                "DSpark",
                dflash::TinyDraft {
                    markov_rank: Some(16),
                    ..Default::default()
                },
            )
        }),
        make(|| {
            drafter(
                "DSpark (deepseek41)",
                |m, d| {
                    deepseek41::tiny::write(m, 5).unwrap();
                    dspark_ds41::tiny::write(d, 7).unwrap();
                },
                (
                    deepseek41::tiny::N_LAYER,
                    deepseek41::tiny::E as usize,
                    deepseek41::tiny::n_vocab() as usize,
                ),
                |i| Box::new(Ds41Dspark::load(i, 0.0).unwrap()),
                |_, _, _| Err("none".into()),
            )
        }),
        make(|| {
            drafter(
                "EAGLE-3",
                |m, d| {
                    qwen35::tiny::write(m, &Default::default()).unwrap();
                    std::fs::create_dir(d).unwrap();
                    eagle3::tiny::write(d, &Default::default()).unwrap();
                },
                (4, 64, 259),
                |i| {
                    let o = Eagle3Options {
                        mode: DraftMode::Greedy,
                    };
                    Box::new(Eagle3Drafter::load(i, o).unwrap())
                },
                |_, _, _| Err("none".into()),
            )
        }),
    ]
}
