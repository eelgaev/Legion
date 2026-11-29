#!/usr/bin/env python3
"""Reference draft blocks of a Kimi-K3 DSpark drafter (RadixArk layout) on a Kimi-K3 target.

numpy only (run it as `python3 -I`), with reference.py's target. For a token sequence and the
block anchors to check, it computes what one DSpark draft pass gives, after the reference
`dflash.py` / `dspark.py` (read as a spec, not copied):

- the target's hidden states of the drafter's `target_layer_ids` at the context positions
  (each the decoder layer's output, `hidden_states[layer + 1]`), joined, through `fc` and
  `hidden_norm`;
- the noise block `[last token, mask x 6]` at positions `anchor..anchor + 7`, embedded with
  the target's embeddings, through the five Qwen3-style layers: q/k RMS norms per head, YaRN
  RoPE (Hugging Face's `_compute_yarn_parameters`), non-causal attention of the block over
  the context and itself (keys and values from the context's fused states as they are and the
  block's normed rows), SiLU MLP;
- the final norm and the target's LM head for every block position (`sample_from_anchor`:
  position 0 drafts too), plus the vanilla Markov bias `markov_w2 · markov_w1[prev]`, picked
  in order (greedy), `prev` the token picked before (the last token for the first);
- the confidence `sigmoid(proj · [normed hidden, markov_w1[prev]] + bias)`; with
  --min-confidence the block stops before the first position under it.

With --log (Legion's `RUST_LOG=legion::spec::dspark=trace` output), every logged block of
sequence --log-seq is checked: the sequence is put together from the logged steps' tokens,
the anchor is the logged length minus one, the block has the logged `max` rows when that is
under the block size (Legion runs no more rows than it wants drafts, near the end of a reply),
and the drafts must equal the reference's first ones. With `--spec-min-confidence` Legion also logs each position's confidence: those must be
within --conf-tol of the reference's for the same token before them. The confidence is the
sharper check of the block pass: with the full 163,840-token vocabulary an argmax flips at
small differences (the target's hidden states in BF16-rounded steps against this F32 one), so
--drafts-informational reports draft differences without failing on them.

    dspark_ref.py --target DIR --draft DIR (--log FILE [--log-seq N] | --seq 1,2,3 --at 12,13)
                  [--min-confidence X] [--max N] [--conf-tol X] [--legion-rounding]
                  [--drafts-informational]
"""

import argparse
import json
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reference import Ckpt, Model, rms  # noqa: E402


def yarn_inv_freq(d, base, rope, max_pos):
    """Hugging Face's default / YaRN inverse frequencies and cos/sin scale."""
    pos_freqs = base ** (np.arange(0, d, 2, dtype=np.float64) / d)
    if rope.get("rope_type", "default") == "default":
        return 1.0 / pos_freqs, 1.0
    assert rope["rope_type"] == "yarn"
    factor = rope["factor"]
    orig = rope.get("original_max_position_embeddings")
    if orig:
        factor = max_pos / orig
    else:
        orig = max_pos

    def mscale(s, m=1.0):
        return 1.0 if s <= 1 else 0.1 * m * math.log(s) + 1.0

    att = rope.get("attention_factor")
    if att is None:
        m, mall = rope.get("mscale"), rope.get("mscale_all_dim")
        att = mscale(factor, m) / mscale(factor, mall) if m and mall else mscale(factor)
    beta_fast, beta_slow = rope.get("beta_fast") or 32, rope.get("beta_slow") or 1

    def corr(rot):
        return (d * math.log(orig / (rot * 2 * math.pi))) / (2 * math.log(base))

    low = max(math.floor(corr(beta_fast)), 0)
    high = min(math.ceil(corr(beta_slow)), d - 1)
    if low == high:
        high += 0.001
    ramp = np.clip((np.arange(d // 2, dtype=np.float64) - low) / (high - low), 0, 1)
    extra = 1 - ramp
    inv = (1.0 / (factor * pos_freqs)) * (1 - extra) + (1.0 / pos_freqs) * extra
    return inv, att


def rope(x, pos, inv, att):
    """NeoX RoPE of `x` `[n, heads, d]` at `pos` `[n]`."""
    th = pos[:, None].astype(np.float64) * inv[None, :]
    cos = (np.cos(th) * att).astype(np.float32)[:, None, :]
    sin = (np.sin(th) * att).astype(np.float32)[:, None, :]
    h = x.shape[-1] // 2
    a, b = x[..., :h], x[..., h:]
    return np.concatenate([a * cos - b * sin, a * sin + b * cos], axis=-1)


class Drafter:
    def __init__(self, d, target):
        with open(os.path.join(d, "config.json")) as f:
            self.cfg = json.load(f)
        c = self.cfg
        if "DSparkDraftModel" not in c.get("architectures", []):
            sys.exit(f"{d}: not a DSparkDraftModel (RadixArk layout)")
        self.ck = Ckpt(d)
        self.t = target
        self.layers = c["dflash_config"]["target_layer_ids"]
        self.mask = c["dflash_config"]["mask_token_id"]
        self.block = c["block_size"]
        self.eps = c["rms_norm_eps"]
        self.n_layer = c["num_hidden_layers"]
        self.nh, self.nkv = c["num_attention_heads"], c["num_key_value_heads"]
        self.hd = c.get("head_dim") or c["hidden_size"] // self.nh
        rp = c.get("rope_parameters") or c.get("rope_scaling") or {}
        base = c.get("rope_theta") or rp.get("rope_theta", 10000.0)
        self.inv, self.att = yarn_inv_freq(self.hd, base, rp, c["max_position_embeddings"])
        self.w = {}

    def f(self, name):
        if name not in self.w:
            self.w[name] = self.ck.f(name)
        return self.w[name]

    def block_pass(self, feats, last, anchor, rows=None):
        """Final-normed hidden states `[rows, e]` of the block anchored at `anchor`, over the
        context's joined features `feats` `[anchor, layers × e]`. `rows`: the whole block when
        not given; Legion runs only as many rows as it wants drafts near the end of a reply."""
        eps, nh, nkv, d = self.eps, self.nh, self.nkv, self.hd
        ctx = rms(feats @ self.f("fc.weight").T, self.f("hidden_norm.weight"), eps)
        n, m = min(rows or self.block, self.block), ctx.shape[0]
        h = self.t.embed[np.array([last] + [self.mask] * (n - 1))]
        pos_q = anchor + np.arange(n)
        pos_k = np.concatenate([np.arange(m), pos_q])
        for il in range(self.n_layer):
            p = f"layers.{il}."
            a = p + "self_attn."
            x = rms(h, self.f(p + "input_layernorm.weight"), eps)
            q = (x @ self.f(a + "q_proj.weight").T).reshape(n, nh, d)
            q = rope(rms(q, self.f(a + "q_norm.weight"), eps), pos_q, self.inv, self.att)
            kin = np.concatenate([ctx, x], axis=0)
            k = (kin @ self.f(a + "k_proj.weight").T).reshape(m + n, nkv, d)
            k = rope(rms(k, self.f(a + "k_norm.weight"), eps), pos_k, self.inv, self.att)
            v = (kin @ self.f(a + "v_proj.weight").T).reshape(m + n, nkv, d)
            g = nh // nkv
            o = np.zeros((n, nh, d), dtype=np.float32)
            for hh in range(nh):
                s = (q[:, hh] @ k[:, hh // g].T) * d ** -0.5
                s = np.exp(s - s.max(axis=-1, keepdims=True))
                s /= s.sum(axis=-1, keepdims=True)
                o[:, hh] = s @ v[:, hh // g]
            h = h + o.reshape(n, nh * d) @ self.f(a + "o_proj.weight").T
            x = rms(h, self.f(p + "post_attention_layernorm.weight"), eps)
            gt = x @ self.f(p + "mlp.gate_proj.weight").T
            up = x @ self.f(p + "mlp.up_proj.weight").T
            h = h + (gt / (1 + np.exp(-gt)) * up) @ self.f(p + "mlp.down_proj.weight").T
        return rms(h, self.f("norm.weight"), eps)

    def confidence(self, hn, i, prev):
        """Block position `i`'s confidence with `prev` the token before it."""
        w1 = self.f("markov_head.markov_w1.weight")
        cw = self.f("confidence_head.proj.weight").reshape(-1)
        cb = float(self.f("confidence_head.proj.bias").reshape(-1)[0])
        return 1.0 / (1.0 + math.exp(-(float(cw @ np.concatenate([hn[i], w1[prev]])) + cb)))

    def draft(self, feats, last, anchor, max_n, min_conf, rows=None):
        """The greedy drafts and each position's confidence (all of them, also past a cut)."""
        hn = self.block_pass(feats, last, anchor, rows)
        logits = hn @ self.t.lm_head.T
        w1, w2 = self.f("markov_head.markov_w1.weight"), self.f("markov_head.markov_w2.weight")
        out, conf, margins, prev = [], [], [], last
        for i in range(min(max_n, hn.shape[0])):
            z = logits[i] + w2 @ w1[prev]
            c = self.confidence(hn, i, prev)
            conf.append(c)
            if min_conf > 0 and c < min_conf:
                break
            top2 = np.sort(z)[-2:]
            margins.append(float(top2[1] - top2[0]))
            prev = int(np.argmax(z))
            out.append(prev)
        return out, conf, margins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--seq", default="")
    ap.add_argument("--log")
    ap.add_argument("--log-seq", type=int)
    ap.add_argument("--at", default="")
    ap.add_argument("--min-confidence", type=float, default=0.0)
    ap.add_argument("--max", type=int, default=7)
    ap.add_argument("--conf-tol", type=float, default=0.01)
    ap.add_argument("--legion-rounding", action="store_true")
    ap.add_argument("--drafts-informational", action="store_true")
    a = ap.parse_args()
    ints = lambda s: [int(x) for x in s.split(",") if x.strip()]  # noqa: E731
    blocks, seq, confs, rows_at = [], [], [], {}
    if a.log:
        # `start=S tail=[...] len=N max=M drafts=[...]`: the step's tokens from position S on,
        # the sequence's length, the drafts asked for and the block's drafts; the tails put the
        # sequence together. Legion's block has `max` rows when that is under the block size.
        pat = re.compile(r"seq=(\d+)\s+start=(\d+)\s+tail=\[([^\]]*)\]\s+len=(\d+)\s+"
                         r"(?:max=(\d+)\s+)?drafts=\[([^\]]*)\]")
        # With --spec-min-confidence: `seq=S len=N pos=I prev=T confidence=C` per position.
        cpat = re.compile(r"seq=(\d+)\s+len=(\d+)\s+pos=(\d+)\s+prev=(\d+)\s+"
                          r"confidence=([-0-9.eE+]+)")
        with open(a.log) as f:
            for line in f:
                line = re.sub(r"\x1b\[[0-9;]*m", "", line)
                mc = cpat.search(line)
                if mc and (a.log_seq is None or int(mc.group(1)) == a.log_seq):
                    a.log_seq = int(mc.group(1))
                    confs.append(tuple(int(x) for x in mc.groups()[1:4]) + (float(mc.group(5)),))
                    continue
                mt = pat.search(line)
                if not mt:
                    continue
                if a.log_seq is None:
                    a.log_seq = int(mt.group(1))
                if int(mt.group(1)) != a.log_seq:
                    continue
                start, tail, n = int(mt.group(2)), ints(mt.group(3)), int(mt.group(4))
                if start > len(seq):
                    sys.exit(f"{a.log}: a step from {start} on, {len(seq)} tokens known")
                seq[start:] = tail
                if mt.group(5):
                    rows_at[n] = int(mt.group(5))
                d = ints(mt.group(6))
                if d:
                    blocks.append((n, d))
    if a.seq:
        seq = ints(a.seq)
    blocks += [(int(x), None) for x in a.at.split(",") if x]
    # --legion-rounding: the target's 4-bit expert inputs in BF16 and its MLA cache in F16, as
    # Legion runs them (reference.py's --bf16-expert-inputs --f16-kv).
    target = Model(Ckpt(a.target), a.legion_rounding, a.legion_rounding)
    dr = Drafter(a.draft, target)
    cap = {il: None for il in dr.layers}
    target.forward(seq, cap)
    feats = np.concatenate([cap[il] for il in dr.layers], axis=-1)
    print(f"sequence of {len(seq)} tokens: {seq}")
    same = differ = shorter = 0
    for n, got in blocks:
        if n > len(seq):
            print(f"len {n}: past the sequence ({len(seq)} tokens), skipped")
            continue
        want, conf, margins = dr.draft(feats[: n - 1], seq[n - 1], n - 1, a.max, a.min_confidence,
                                       rows_at.get(n))
        line = f"len {n}: reference {want} confidence {[round(c, 4) for c in conf]}"
        if got is not None:
            # Legion's block may be shorter (fewer drafts asked for near the end of a reply),
            # never longer, and its drafts are the reference's first ones.
            ok = got == want[: len(got)]
            same += ok
            differ += not ok
            shorter += ok and len(got) < len(want)
            line += f" legion {got} {'ok' if ok else 'DIFFERS'}"
            if not ok:
                line += f" (margins {[round(x, 4) for x in margins]})"
        print(line)
    # The confidences, each from Legion's own token before it (so a different pick earlier in
    # the block does not carry over): a smooth function of the block pass's hidden state, so
    # it checks the pass where an argmax over the vocabulary flips at small differences.
    worst, cdiffer, hn_at = 0.0, 0, {}
    for n, i, prev, c in confs:
        if n > len(seq):
            continue
        if n not in hn_at:
            hn_at[n] = dr.block_pass(feats[: n - 1], seq[n - 1], n - 1, rows_at.get(n))
        want = dr.confidence(hn_at[n], i, prev)
        worst = max(worst, abs(want - c))
        if abs(want - c) > a.conf_tol:
            cdiffer += 1
            print(f"len {n} pos {i}: confidence reference {want:.4f} legion {c:.4f} DIFFERS")
    if confs:
        print(f"confidences: {len(confs)}, largest difference {worst:.2e}, {cdiffer} over "
              f"{a.conf_tol}")
    if blocks and any(g is not None for _, g in blocks):
        print(f"blocks: {same} the same ({shorter} of them shorter), {differ} different")
    if a.log:
        sys.exit(1 if (differ and not a.drafts_informational) or cdiffer else 0)


if __name__ == "__main__":
    main()
