"""Per arm vs the reference arm over the same scored positions.

  ana.py REF_DIR ARM_DIR... [--paired A B]...   (each dir holds tf.jsonl)

Per position, with the reference's top-K set S (K = the TOP the client asked for):
  KL(ref || arm) = sum_{i in S} p_i log(p_i / q_i) + p_rest log(p_rest / q_rest)
where p_rest = 1 - sum_S p_i, q_rest = 1 - sum_S q_i, and q_i is the arm's log probability of i (from the arm's
top-K; an id missing there gets the arm's K-th log probability, an upper bound on it, clamped so q_rest >= 1e-9).
This is the KL of the two distributions coarsened to S plus one "rest" bucket: a lower bound of the full KL (and
exact when S holds all the mass). NLL is the scored token's -log p (perplexity = exp(mean NLL)). Top-1: the arms'
argmaxes agree. Means are over positions, pooled over docs; 95% CIs from 2,000 bootstrap resamples of the docs.
Paired: the difference of two arms' per-doc sums, resampled together (same docs).
"""
import json, lzma, math, os, random, sys

args = sys.argv[1:]
pairs = []
while "--paired" in args:
    i = args.index("--paired")
    pairs.append((args[i + 1], args[i + 2]))
    del args[i:i + 3]
ref_dir, arm_dirs = args[0], args[1:]


def load(d):
    f = os.path.join(d, "tf.jsonl")
    fh = open(f) if os.path.exists(f) else lzma.open(f + ".xz", "rt")
    return {r["id"]: r for r in map(json.loads, fh)}


ref = load(ref_dir)


def kl_pos(rt, at):
    p = {i: lp for i, lp in rt}
    q = dict((i, lp) for i, lp in at)
    qmin = at[-1][1] if at else -1e9
    ps = sum(math.exp(lp) for lp in p.values())
    qs, kl = 0.0, 0.0
    for i, lp in p.items():
        lq = q.get(i, qmin)
        qs += math.exp(lq)
        kl += math.exp(lp) * (lp - lq)
    pr, qr = max(1.0 - ps, 0.0), max(1.0 - qs, 1e-9)
    if pr > 0:
        kl += pr * math.log(pr / qr)
    return max(kl, 0.0)


def per_doc(arm):
    """id -> (n positions, sum KL, sum NLL arm, sum NLL ref, top-1 agreements, n compared top-1)"""
    out = {}
    for did, r in ref.items():
        a = arm.get(did)
        if a is None or a.get("token_ids") != r.get("token_ids") or a.get("positions") != r.get("positions"):
            continue
        n = len(r["positions"])
        skl = sum(kl_pos(rt, at) for rt, at in zip(r["top_logprobs"], a["top_logprobs"]))
        top1 = sum(1 for rt, at in zip(r["top_logprobs"], a["top_logprobs"]) if rt and at and rt[0][0] == at[0][0])
        out[did] = (n, skl, -sum(a["token_logprobs"]), -sum(r["token_logprobs"]), top1)
    return out


def boot(ids, f, n=2000, seed=1392):
    rng = random.Random(seed)
    vals = sorted(f([rng.choice(ids) for _ in ids]) for _ in range(n))
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def stats(d):
    ids = sorted(d)
    pos = lambda s: sum(d[i][0] for i in s)
    kl = lambda s: sum(d[i][1] for i in s) / pos(s)
    nll = lambda s: sum(d[i][2] for i in s) / pos(s)
    dnll = lambda s: sum(d[i][2] - d[i][3] for i in s) / pos(s)
    t1 = lambda s: sum(d[i][4] for i in s) / pos(s)
    return ids, {"kl": (kl(ids), *boot(ids, kl)), "nll": (nll(ids), *boot(ids, nll)),
                 "dnll": (dnll(ids), *boot(ids, dnll)), "top1": (t1(ids), *boot(ids, t1))}


print(f"reference: {ref_dir} ({len(ref)} docs, {sum(len(r['positions']) for r in ref.values())} positions)")
print("| arm | docs | positions | KL vs ref [95% CI] | PPL [95% CI] | dNLL vs ref (nats/token) [95% CI] | top-1 vs ref |")
print("|--|--:|--:|--|--|--|--|")
allp = {}
for d in [ref_dir] + arm_dirs:
    pd = per_doc(load(d))
    allp[d] = pd
    ids, s = stats(pd)
    kl, nll, dn, t1 = s["kl"], s["nll"], s["dnll"], s["top1"]
    print(f"| {os.path.basename(d.rstrip('/'))} | {len(ids)} | {sum(pd[i][0] for i in ids)} | "
          f"{kl[0]:.4f} [{kl[1]:.4f}, {kl[2]:.4f}] | {math.exp(nll[0]):.4f} [{math.exp(nll[1]):.4f}, "
          f"{math.exp(nll[2]):.4f}] | {dn[0]:+.4f} [{dn[1]:+.4f}, {dn[2]:+.4f}] | "
          f"{100 * t1[0]:.2f}% [{100 * t1[1]:.2f}, {100 * t1[2]:.2f}] |")

# per domain KL
doms = sorted({r["domain"] for r in ref.values()})
print("\nKL vs ref by domain (mean over positions):")
print("| arm | " + " | ".join(doms) + " |")
print("|--|" + "--:|" * len(doms))
for d in arm_dirs:
    pd = allp[d]
    cells = []
    for dom in doms:
        ids = [i for i in pd if ref[i]["domain"] == dom]
        cells.append(f"{sum(pd[i][1] for i in ids) / max(sum(pd[i][0] for i in ids), 1):.4f}")
    print(f"| {os.path.basename(d.rstrip('/'))} | " + " | ".join(cells) + " |")

if pairs:
    print("\nPaired differences (A - B, same docs; negative = A closer to the reference / lower NLL):")
    print("| A - B | KL diff [95% CI] | dNLL diff [95% CI] |")
    print("|--|--|--|")
    for a, b in pairs:
        A = next(v for k, v in allp.items() if os.path.basename(k.rstrip('/')) == a)
        B = next(v for k, v in allp.items() if os.path.basename(k.rstrip('/')) == b)
        ids = sorted(set(A) & set(B))
        pos = lambda s: sum(A[i][0] for i in s)
        dk = lambda s: (sum(A[i][1] for i in s) - sum(B[i][1] for i in s)) / pos(s)
        dn = lambda s: (sum(A[i][2] for i in s) - sum(B[i][2] for i in s)) / pos(s)
        k, n = (dk(ids), *boot(ids, dk)), (dn(ids), *boot(ids, dn))
        print(f"| {a} - {b} | {k[0]:+.4f} [{k[1]:+.4f}, {k[2]:+.4f}] | {n[0]:+.4f} [{n[1]:+.4f}, {n[2]:+.4f}] |")
