#!/usr/bin/env python3
"""Does a server still read a long chat exactly? 64 codes hidden in four chats of ~85,000 tokens, asked for in two wordings.

  python3 ask.py --url http://127.0.0.1:8080 --model NAME [--key KEY] --out tq4-a.json [--copy 1] [--repeat 2] [--users 4]

Needs a context of 96K tokens and room for four such chats in the cache. Temperature 0, no reasoning.
--copy N    puts "Copy N." in front of every chat: other rounding everywhere, an independent sample of the same questions
--repeat N  asks everything N times in the same cache: the answers should be the same each time
--users N   asks N chats at once (1: one by one)
--chats N   only the first N chats
Compare two results: python3 ask.py --compare a.json b.json ...
"""
import argparse, collections, json, os, sys, threading, time, urllib.request
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--url"); p.add_argument("--model"); p.add_argument("--key", default=os.environ.get("API_KEY", "")); p.add_argument("--out", default="codes64-result.json")
p.add_argument("--copy", type=int, default=0); p.add_argument("--repeat", type=int, default=1); p.add_argument("--users", type=int, default=1); p.add_argument("--chats", type=int, default=4)
p.add_argument("--data", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "codes64.json")); p.add_argument("--compare", nargs="+")
a = p.parse_args()

def table(name, rows):
    bad = [r for r in rows if not r["ok"]]
    print("%s: %d of %d wrong; codes missed in any wording %d of %d; another code of the chat %d, a changed code %d, no answer %d" % (
        name, len(bad), len(rows), len({(r["chat"], r["place"]) for r in bad}), len({(r["chat"], r["place"]) for r in rows}),
        sum(r["other"] for r in bad), sum(not r["other"] and not r.get("failed") for r in bad), sum(bool(r.get("failed")) for r in bad)))
    lp = sorted(-r["right_lp"] for r in rows if r.get("right_lp") is not None)
    if lp: print("  nats against the right code, %d answers (0: certain): mean %.3f, median %.4f, worst %s" % (len(lp), sum(lp) / len(lp), lp[len(lp) // 2], " ".join("%.1f" % x for x in lp[-6:])))
    by = lambda k: dict(sorted(collections.Counter(r[k] for r in bad).items()))
    print("  wrong by place in the chat (0 first line, 15 last):", by("place"), " by chat:", by("chat"), " by wording:", by("wording"))

if a.compare:
    sets = [(f, json.load(open(f))["rows"]) for f in a.compare]
    for f, rows in sets: table(f, rows)
    first = {(r["repeat"], r["chat"], r["place"], r["wording"]): r["got"] for r in sets[0][1]}
    for f, rows in sets[1:]:
        k = [(r["got"] == first[key]) for r in rows for key in [(r["repeat"], r["chat"], r["place"], r["wording"])] if key in first]
        print("same answers %s and %s: %d of %d" % (sets[0][0], f, sum(k), len(k)))
    sys.exit()

d = json.load(open(a.data)); chats = d["chats"][:a.chats]; n = len(chats[0]["facts"]); url = a.url.rstrip("/")
url += "" if url.endswith("/v1") else "/v1"
def right(content, want):
    """Log probability of the right code, token by token, up to where the answer leaves it; None without log probabilities."""
    total = 0.0; rest = want; seen = False
    for t in content or []:
        top = [x for x in t.get("top_logprobs") or [] if x["token"] and (rest.startswith(x["token"]))]
        if t["token"] and rest.startswith(t["token"]): total += t["logprob"]; rest = rest[len(t["token"]):]; seen = True
        elif top: return round(total + max(x["logprob"] for x in top), 4)
        else: low = min((x["logprob"] for x in t.get("top_logprobs") or []), default=None); return None if low is None else round(total + low, 4)
        if not rest: break
    return round(total, 4) if seen else None
def post(msgs, most, lp=False):
    body = {"model": a.model, "messages": msgs, "max_tokens": most, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    if lp: body.update(logprobs=True, top_logprobs=20)
    h = {"Content-Type": "application/json"}
    if a.key: h["Authorization"] = "Bearer " + a.key
    try: return json.loads(urllib.request.urlopen(urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(), h), timeout=1800).read().decode())
    except Exception as e: print("FAILED", repr(e)[:200]); return None
def ask(i, j, w):
    head = "Copy %d.\n" % a.copy if a.copy else ""
    return [{"role": "user", "content": head + chats[i]["text"]}, {"role": "assistant", "content": d["first_answer"]}, {"role": "user", "content": d["questions"][w].format(chats[i]["facts"][j][0])}]
rows = []; lock = threading.Lock(); t0 = time.time()
for i in range(len(chats)):  # always one after the other, so that the cache is built the same way each time
    r = post(ask(i, 0, 0), 1)
    if r is None: sys.exit("the first request failed")
    print("chat %d read: %d tokens, %.0f s" % (i, r["usage"]["prompt_tokens"], time.time() - t0)); sys.stdout.flush()
def one(rep, i, j, w):
    t = time.time(); r = post(ask(i, j, w), 40, w == 0); m = r["choices"][0]["message"] if r else {}; lp = (r["choices"][0].get("logprobs") or {}).get("content") if r else None
    got = (m.get("reasoning_content") or "") + (m.get("content") or ""); want = chats[i]["facts"][j][1]; u = r["usage"] if r else {}
    with lock: rows.append({"repeat": rep, "chat": i, "place": j, "wording": w, "want": want, "got": got, "ok": want in got, "failed": r is None, "other": want not in got and any(c in got for _, c in chats[i]["facts"]),
                            "right_lp": right(lp, chats[i]["facts"][j][1]) if w == 0 else None, "prompt": u.get("prompt_tokens"), "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"), "s": round(time.time() - t, 2)})
for rep in range(a.repeat):
    for w in range(len(d["questions"])):
        todo = [(i, (5 * k + 3 * i) % n) for k in range(n) for i in range(len(chats))]
        for s in range(0, len(todo), a.users):
            th = [threading.Thread(target=one, args=(rep, i, j, w)) for i, j in todo[s:s + a.users]]
            for x in th: x.start()
            for x in th: x.join()
    rs = [r for r in rows if r["repeat"] == rep]; table("repeat %d" % rep, rs)
    json.dump({"model": a.model, "copy": a.copy, "users": a.users, "rows": rows}, open(a.out, "w"), indent=1)
if a.repeat > 1:
    k = lambda rep: {(r["chat"], r["place"], r["wording"]): r["got"] for r in rows if r["repeat"] == rep}
    x = k(0); print("same answers in every repeat: %d of %d" % (sum(all(k(r)[q] == x[q] for r in range(1, a.repeat)) for q in x), len(x)))
for r in rows:
    if not r["ok"]: print("  repeat %d chat %d place %2d wording %d: want %s, got %r" % (r["repeat"], r["chat"], r["place"], r["wording"], r["want"], r["got"][:70]))
print("not from the cache: %d; %.0f s in all" % (sum((r["cached"] or 0) < 60000 for r in rows), time.time() - t0))
