"""tfp.py URL TOKEN MODEL CORPUS.jsonl OUT.jsonl [LAST=400] [TOP=100]: teacher-forced log probabilities from a running server, Legion (MODEL m) or vLLM.
vLLM gives the log probabilities of every prompt token as {id: {logprob, rank}}; they become Legion's fields for the last
LAST tokens, its TOP best ids each, so ana.py reads both. Raw text through /v1/completions, one document at a time."""
import json, sys, time, urllib.request
url, token, model, corpus, out = sys.argv[1:6]; LAST = int((sys.argv[6:7] or [400])[0]); TOP = int((sys.argv[7:8] or [100])[0])
vllm = model != "m"; bad = 0; t0 = time.monotonic()
with open(out, "w") as fo:
    for d in map(json.loads, open(corpus)):
        b = {"model": model, "prompt": d["text"], "max_tokens": 1, "temperature": 0, "prompt_logprobs": TOP, **({"return_token_ids": True} if vllm else {})}
        if not vllm: b["prompt_logprobs_last"] = LAST
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/completions", json.dumps(b).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + token}), timeout=300))
        except Exception as e:
            bad += 1; print(d["id"], "ERROR", e, getattr(e, "read", lambda: b"")()[:300], flush=True); continue
        ch = r["choices"][0]; n = r["usage"]["prompt_tokens"]; pl = ch.get("prompt_logprobs")
        if vllm:
            ids = ch.get("prompt_token_ids") or r.get("prompt_token_ids")
            rows = list(enumerate(pl))[max(1, n - LAST):]
            f = dict(positions=[], token_ids=[], token_logprobs=[], top_logprobs=[])
            for i, m in rows:
                s = sorted(((int(k), v["logprob"], v.get("rank") or 0) for k, v in m.items()), key=lambda x: -x[1])
                # The prompt's own token: named by the request's ids, else the entry past TOP, else unknown.
                own = ids[i] if ids else None
                f["positions"].append(i); f["token_ids"].append(own); f["token_logprobs"].append(next((lp for k, lp, _ in s if k == own), None)); f["top_logprobs"].append([[k, lp] for k, lp, _ in s[:TOP]])
            pl = f
        fo.write(json.dumps(dict(id=d["id"], domain=d["domain"], prompt_tokens=n, text=ch["text"], **pl), separators=(",", ":")) + "\n")
print("all: %.0f s, errors %d" % (time.monotonic() - t0, bad))
