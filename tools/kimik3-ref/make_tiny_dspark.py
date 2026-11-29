#!/usr/bin/env python3
"""A tiny random Kimi-K3 DSpark drafter, for Legion's tests against make_tiny.py's target.

numpy only (run it as `python3 -I`). Two layouts, each with the tensor names, dtypes and
config keys of a released drafter, the sizes shrunk to the tiny target's hidden size:

- `radixark`: RadixArk/Kimi-K3-DSpark (SpecForge `DSparkDraftModel`, a Qwen3-style
  backbone): `fc` + `hidden_norm` over the target layers' hidden states, five GQA layers with
  q/k norms and YaRN RoPE, the final `norm`, a vanilla Markov head and a confidence head on
  the normed hidden state joined with `markov_w1[prev]`. No embedding or head of its own: the
  target's are borrowed.
- `inferact`: Inferact/Kimi-K3-DSpark (vLLM `K3DSparkModel`): `context_proj` +
  `context_norm`, five MLA layers (`q_a`/`q_b`, `kv_a_proj_with_mqa`, `kv_b`), its own
  `embed_tokens`, `final_norm`, the same Markov and confidence heads.

All of it BF16, as released. With --header FILE (a released checkpoint's safetensors header as
JSON, read with an HTTP range request) the names, dtypes and the number of dimensions are
checked against it.

    make_tiny_dspark.py --target DIR --out DIR [--layout radixark|inferact]
                        [--layers 0,1,3,4,5] [--rank 16] [--seed N] [--header FILE]

--target is the tiny target (make_tiny.py --hidden 256 --layers 6): its hidden size is the
drafter's, and --layers (5 of them, as released) must be its layers. --bigrams IDS makes the
Markov head follow a token sequence (see `bigram_rows`), so that verify steps accept drafts.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_tiny import Writer  # noqa: E402

VOCAB = 163840


def radixark(e, rank, layers, rng):
    n_head, n_kv, d, ff, n_layer = 4, 1, 64, 2 * e, 5
    cfg = {
        "architectures": ["DSparkDraftModel"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "block_size": 7,
        "bos_token_id": 163584,
        "confidence_head_with_markov": True,
        "dflash_config": {"mask_token_id": 163824, "target_layer_ids": layers},
        "dtype": "bfloat16",
        "enable_confidence_head": True,
        "eos_token_id": 163586,
        "head_dim": d,
        "hidden_act": "silu",
        "hidden_size": e,
        "intermediate_size": ff,
        "layer_types": ["full_attention"] * n_layer,
        "markov_head_type": "vanilla",
        "markov_rank": rank,
        "max_position_embeddings": 1048576,
        "max_window_layers": n_layer,
        "model_type": "qwen3",
        "num_attention_heads": n_head,
        "num_hidden_layers": n_layer,
        "num_key_value_heads": n_kv,
        "num_target_layers": max(layers) + 1,
        "pad_token_id": 163839,
        "rms_norm_eps": 1e-05,
        "rope_parameters": {"factor": 16.0, "original_max_position_embeddings": 65536,
                            "rope_theta": 10000.0, "rope_type": "yarn"},
        "sliding_window": None,
        "tie_word_embeddings": False,
        "use_cache": True,
        "use_sliding_window": False,
        "vocab_size": VOCAB,
    }
    t = {
        "fc.weight": (e, len(layers) * e),
        "hidden_norm.weight": (e,),
        "norm.weight": (e,),
    }
    for il in range(n_layer):
        p = f"layers.{il}."
        t.update({
            p + "input_layernorm.weight": (e,),
            p + "post_attention_layernorm.weight": (e,),
            p + "self_attn.q_proj.weight": (n_head * d, e),
            p + "self_attn.k_proj.weight": (n_kv * d, e),
            p + "self_attn.v_proj.weight": (n_kv * d, e),
            p + "self_attn.o_proj.weight": (e, n_head * d),
            p + "self_attn.q_norm.weight": (d,),
            p + "self_attn.k_norm.weight": (d,),
            p + "mlp.gate_proj.weight": (ff, e),
            p + "mlp.up_proj.weight": (ff, e),
            p + "mlp.down_proj.weight": (e, ff),
        })
    return cfg, t


def inferact(e, rank, layers, rng):
    n_head, q_lora, kv_lora, nope, rot, vd, ff, n_layer = 2, 64, 512, 128, 64, 128, 2 * e, 5
    cfg = {
        "architectures": ["K3DSparkModel"],
        "model_type": "k3_dspark",
        "hidden_size": e,
        "intermediate_size": ff,
        "num_hidden_layers": n_layer,
        "num_attention_heads": n_head,
        "num_key_value_heads": n_head,
        "q_lora_rank": q_lora,
        "kv_lora_rank": kv_lora,
        "qk_nope_head_dim": nope,
        "qk_rope_head_dim": rot,
        "v_head_dim": vd,
        "mla_use_nope": False,
        "mla_use_output_gate": False,
        "vocab_size": VOCAB,
        "rms_norm_eps": 1e-05,
        "max_position_embeddings": 1048576,
        "rope_theta": 50000.0,
        "num_target_layers": len(layers),
        "target_hidden_size": e,
        "target_num_hidden_layers": max(layers) + 1,
        "target_layer_ids": layers,
        "mask_token_id": 163837,
        "bos_token_id": 163584,
        "eos_token_id": 163586,
        "pad_token_id": 163839,
        "markov_rank": rank,
        "markov_head_type": "vanilla",
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
        "tie_word_embeddings": False,
        "draft_vocab_size": VOCAB,
        "torch_dtype": "bfloat16",
        "rope_parameters": {"rope_type": "yarn", "factor": 32.0,
                            "original_max_position_embeddings": 32768, "rope_theta": 50000.0,
                            "beta_fast": 32, "beta_slow": 1, "mscale": 1.0,
                            "mscale_all_dim": 1.0},
    }
    t = {
        "context_proj.weight": (e, len(layers) * e),
        "context_norm.weight": (e,),
        "embed_tokens.weight": (VOCAB, e),
        "final_norm.weight": (e,),
    }
    for il in range(n_layer):
        p = f"layers.{il}."
        t.update({
            p + "input_layernorm.weight": (e,),
            p + "post_attention_layernorm.weight": (e,),
            p + "self_attn.q_a_proj.weight": (q_lora, e),
            p + "self_attn.q_a_layernorm.weight": (q_lora,),
            p + "self_attn.q_b_proj.weight": (n_head * (nope + rot), q_lora),
            p + "self_attn.kv_a_proj_with_mqa.weight": (kv_lora + rot, e),
            p + "self_attn.kv_a_layernorm.weight": (kv_lora,),
            p + "self_attn.kv_b_proj.weight": (n_head * (nope + vd), kv_lora),
            p + "self_attn.o_proj.weight": (e, n_head * vd),
            p + "mlp.gate_proj.weight": (ff, e),
            p + "mlp.up_proj.weight": (ff, e),
            p + "mlp.down_proj.weight": (e, ff),
        })
    return cfg, t


def bigram_rows(name, x, ids, rank):
    """The Markov head of `x` made to predict `ids` (comma-separated, e.g. the target's greedy
    reply): each distinct token gets one of the rank's slots, `markov_w1[t]` that slot's unit
    vector and `markov_w2[next]` a large weight on it, so the drafts follow the sequence (the
    last successor of a repeated token wins) and the verify steps accept several tokens."""
    seq = [int(t) for t in ids.split(",") if t]
    succ = {}
    for t, nxt in zip(seq, seq[1:]):
        succ[t] = nxt
    if len(succ) > rank:
        sys.exit(f"--bigrams: {len(succ)} distinct tokens, more than the rank {rank}")
    x = x.copy()
    for slot, (t, nxt) in enumerate(succ.items()):
        if name.endswith("markov_w1.weight"):
            x[t] = 0.0
            x[t, slot] = 1.0
        else:
            x[nxt, slot] = 100.0
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layout", choices=["radixark", "inferact"], default="radixark")
    ap.add_argument("--layers", default="0,1,3,4,5")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1223)
    ap.add_argument("--header")
    ap.add_argument("--bigrams", default="")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    with open(os.path.join(a.target, "config.json")) as f:
        tc = json.load(f)
    tc = tc.get("text_config", tc)
    e = tc["hidden_size"]
    layers = [int(x) for x in a.layers.split(",")]
    if len(layers) != 5 or max(layers) >= tc["num_hidden_layers"]:
        sys.exit(f"--layers {layers}: five layers of the target's {tc['num_hidden_layers']}")
    cfg, t = (radixark if a.layout == "radixark" else inferact)(e, a.rank, layers, rng)
    r = a.rank
    t.update({
        "markov_head.markov_w1.weight": (VOCAB, r),
        "markov_head.markov_w2.weight": (VOCAB, r),
        "confidence_head.proj.weight": (1, e + r),
        "confidence_head.proj.bias": (1,),
    })
    if a.header:
        with open(a.header) as f:
            h = json.load(f)
        h.pop("__metadata__", None)
        want = {k: (v["dtype"], len(v["shape"])) for k, v in h.items()}
        have = {k: ("BF16", len(s)) for k, s in t.items()}
        if want != have:
            missing = sorted(set(want) - set(have))
            extra = sorted(set(have) - set(want))
            odd = sorted(k for k in set(want) & set(have) if want[k] != have[k])
            sys.exit(f"layout differs: missing {missing}, extra {extra}, other {odd}")
        print(f"layout matches the header: {len(want)} tensors")

    w = Writer()
    for name in sorted(t):
        shape = t[name]
        if len(shape) == 1 and name.endswith("norm.weight"):
            x = 1.0 + 0.1 * rng.normal(size=shape)
        elif name == "confidence_head.proj.bias":
            x = rng.normal(0.0, 0.5, shape)
        elif name == "markov_head.markov_w1.weight" or name == "embed_tokens.weight":
            x = rng.normal(0.0, 1.0, shape)
        else:
            x = rng.normal(0.0, shape[1] ** -0.5, shape)
        if name.startswith("markov_head.") and a.bigrams:
            x = bigram_rows(name, x, a.bigrams, r)
        w.bf16(name, x.astype(np.float32))
    os.makedirs(a.out, exist_ok=True)
    w.save(os.path.join(a.out, "model.safetensors"))
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
