#!/usr/bin/env python3
"""Build the Benchmarks pages from the result files people submit (main's benchmarks/ folder).

    python3 benchmarks.py <results dir> <site dir> <repo> <commit>
                                    build into a staged site, and add the menu entry. <results dir> is the
                                    benchmarks/ folder of <commit> in the git repository <repo>
    python3 benchmarks.py --preview ...same...
                                    also show results whose submitter GitHub could not name (yet)
    python3 benchmarks.py --strict ...same...
                                    like --preview, but a bad file stops the build (publish.sh --check)
    python3 benchmarks.py --sample <site dir>
                                    a preview from the sample files in tools/testdata: a big "sample data"
                                    line on the pages, and noindex
    python3 benchmarks.py --self-test
                                    check the builder (publish.sh --check)

Sources: <results dir>/<machine>/<date>-<model>-<github name>.toml, written by `legion bench --submit`
(the format is described in docs/bench.md on main). The page around the content is tools/benchmarks_page.html.

The submitter is not in the file: it is the GitHub account that opened the pull request which first added the
file, else the account of that commit's author (GitHub's API, asked once per file; the answers are kept in
~/.cache/legion-site/submitters.json). A result without such an account is left off the page with a warning and
comes back with the next publish; the author name in git is never shown.

Output (in <site dir>): benchmarks/index.html (per model), benchmarks/machines.html (per machine), the
submitters' pictures in benchmarks/people/, and a "Benchmarks" entry in the menu of every page. Without any
result file nothing is written and the menu stays as it is. A file with an unknown format, a missing or unknown
field, a value out of bounds or something private in it is left out, and a warning names it and says why; with
--strict or --sample it stops the build.

Everything in the files is text from strangers: it is checked here, escaped on output, and links are only made
from a checked GitHub name or a checked link to a model (LINK_HOSTS). Python standard library only (3.11 or later, for tomllib).
"""

import contextlib
import copy
import datetime
import html
import io
import json
import math
import os
import pathlib
import re
import shlex
import subprocess
import sys
import tempfile
import tomllib
import unicodedata
import urllib.error
import urllib.request

from blog import REPO, BuildError, fail, privacy
from contributors import api

TOOLS = pathlib.Path(__file__).resolve().parent
SAMPLES = TOOLS / "testdata" / "benchmarks"
SAMPLE_PEOPLE = TOOLS / "testdata" / "submitters.json"  # sample file -> GitHub name, or null for "not known yet"
CACHE = pathlib.Path(os.environ.get("XDG_CACHE_HOME") or pathlib.Path.home() / ".cache") / "legion-site" / "submitters.json"
FORMATS = {1}
PROJECT = "eelgaev"  # results by this account carry "measured by the project"
SAMPLE_MARK = "Sample data"  # how the description of every sample file starts
MADE_UP = "Made up"  # how the title of every example in main's tests/data/benchmarks starts
FEW = 4  # below this many results there is one plain page: no filters and no second view
HOWTO = REPO + "/blob/main/benchmarks/README.md"
TWO_MACHINES = REPO + "/blob/main/docs/bench.md#two-machines"
NEW_FILE = REPO + "/new/main?filename=benchmarks/"
LINK_HOSTS = ("huggingface.co",)  # where weights_link and drafter_link may point
COMPARISON = re.compile(re.escape(REPO) + r"/blob((?:/[A-Za-z0-9._-]+){2,})\.md")  # a Markdown file of the repo
COMMIT = re.compile(r"[0-9a-f]{7,40}")
LINK = re.compile(r"https://(?:" + "|".join(map(re.escape, LINK_HOSTS)) + r")((?:/[A-Za-z0-9._-]+){2,})")
GITHUB_NAME = re.compile(r"[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}")

# ---------------------------------------------------------------- the file format

# name: (type, required[, lowest, highest]). Types: "text" (may be empty), "name" (not empty), "int", "num",
# "link" (empty, or a checked https link), "comparison" (a link to a .md file of the repo), "commit", "bool", "date", "texts" (a list of texts), "pairs" (of GPU numbers), or a tuple of allowed words. A field marked
# not required may be missing: Legion could not find it out, or it does not apply. A field not listed here is an
# error. The same fields as in scripts/check_benchmarks.py on main, which CI runs on every pull request: a file
# that passes there has to build here.
TOP = {
    "date": ("date", True), "model": ("name", True), "model_file": ("text", True),
    "command": ("name", True), "experts_on_gpu": ("num", False, 0, 1),
    "changes_output": ("texts", True), "title": ("name", True), "description": ("text", True),
    "weights_link": ("link", True), "drafter": ("text", False), "drafter_file": ("text", False),
    "drafter_link": ("link", False), "comparison": ("comparison", False),
}
MACHINE = {
    "name": ("name", True), "vendor": ("text", False), "product": ("text", False), "family": ("text", False),
    "machines": ("int", True, 1, 1024), "gpu": ("name", True), "gpus": ("int", True, 1, 64),
    "gpus_used": ("int", True, 1, 64), "vram_gb": ("num", False, 0, 1 << 20), "memory": (("shared", "separate"), False),
    "power_w": ("num", False, 0, 5000), "cpu": ("text", False), "sockets": ("int", False, 0, 64),
    "cores": ("int", False, 0, 4096), "smt": ("int", False, 0, 8), "smt_max": ("int", False, 0, 8),
    "ram_gb": ("num", False, 0, 1 << 20), "ram_type": ("text", False), "ram_mts": ("num", False, 0, 100000),
    "ram_channels": ("int", False, 0, 256), "numa": ("text", False),
    "cooling": ("text", False), "extra": ("text", False),
}
# One [[machine.other]] per machine that differs from the first; only what differs is there.
OTHER = {"machine": ("int", True, 2, 1024)} | {
    k: (MACHINE[k][0], False, *MACHINE[k][2:]) for k in
    ("vendor", "product", "gpu", "gpus", "vram_gb", "cpu", "ram_gb", "ram_type", "ram_mts")
} | {"gpus": ("int", False, 0, 64), "driver": ("text", False), "legion": ("commit", False)}
NETWORK = {
    "used": (("rdma", "tcp"), True), "type": (("roce", "infiniband", "ethernet"), False), "card": ("text", False),
    "gbit": ("num", False, 0, 100000), "links": ("int", False, 0, 64),
}
GPU_LINK = {
    "gpu_to_gpu": (("nvlink", "pcie", "none"), False), "gpu_to_gpu_links": ("int", False, 0, 64),
    "gpu_to_gpu_gb_s": ("num", False, 0, 100000), "gpu_to_cpu": (("nvlink", "nvlink-c2c", "pcie"), True),
    "gpu_to_cpu_links": ("int", False, 0, 64), "gpu_to_cpu_gb_s": ("num", False, 0, 100000),
    "addressing": (("ats", "hmm", "none"), False), "pcie_gen": ("num", False, 0, 20),
    "pcie_lanes": ("int", False, 0, 32), "pcie_gen_max": ("num", False, 0, 20), "pcie_lanes_max": ("int", False, 0, 32),
    "gpu_pairs": ("pairs", False),
}
DISK = {
    "used_for": (("experts", "chats", "ngram-table"), True), "model": ("text", False),
    "size_gb": ("num", False, 0, 10_000_000), "link": ("text", False),
}
SOFTWARE = {
    "legion": ("commit", True), "virtual_machine": ("bool", False), "distro": ("text", False), "kernel": ("text", False), "arch": ("name", True),
    "container": ("bool", True), "driver": ("text", False), "cuda_driver": ("text", False), "cuda_build": ("text", False),
}
RESULT = {
    "prompts": ("name", True),
    "users": ("int", True, 1, 100_000), "prompt": ("int", True, 1, 100_000_000), "reply": ("int", True, 1, 100_000_000),
    "read_tok_s": ("num", True, 0, 10_000_000), "write_tok_s": ("num", True, 0, 10_000_000),
    "first_token_s": ("num", True, 0, 1_000_000), "cached_tokens": ("int", True, 0, 0), "failed": ("int", True, 0, 0),
    "runs": ("int", True, 1, 10_000),
}
LENGTH = {"title": 80, "command": 4000, "description": 1000, "extra": 1000,
          "weights_link": 300, "drafter_link": 300, "comparison": 300}  # characters; everything else 200


def text_value(v, key, where):
    if not isinstance(v, str):
        fail(where, f"{key} must be text")
    if key == "description":  # the one text of several lines
        v = v.replace("\r\n", "\n").replace("\t", " ")
    lines = v.split("\n") if key == "description" else [v]
    # No control or invisible formatting characters (they can reorder or hide what a reader sees).
    if any(unicodedata.category(c) in ("Cc", "Cf", "Co", "Cs", "Zl", "Zp") for x in lines for c in x):
        fail(where, f"{key} has a control or invisible character")
    if len(v) > LENGTH.get(key, 200):
        fail(where, f"{key} is longer than {LENGTH.get(key, 200)} characters")
    return v.strip()


def value(v, key, spec, where):
    kind = spec[0]
    if isinstance(kind, tuple):
        if v not in kind or not isinstance(v, str):
            fail(where, f"{key} must be one of: {', '.join(kind)}")
        return v
    if kind in ("text", "name"):
        v = text_value(v, key, where)
        if kind == "name" and not v:
            fail(where, f"{key} is empty")
        return v
    if kind == "link":
        v = text_value(v, key, where)
        path = LINK.fullmatch(v)
        if v and (not path or {".", ".."} & set(path[1].split("/"))):
            fail(where, f"{key} must be a plain https link to a model on {' or '.join(LINK_HOSTS)}, or empty")
        return v
    if kind == "comparison":
        path = COMPARISON.fullmatch(text_value(v, key, where))
        if not path or {".", ".."} & set(path[1].split("/")):
            fail(where, f"{key} must be a link to a .md file in {REPO.removeprefix('https://')}")
        return v
    if kind == "commit":
        if not isinstance(v, str) or not COMMIT.fullmatch(v):
            fail(where, f"{key} must be the commit Legion was built from")
        return v
    if kind == "texts":
        if not isinstance(v, list) or len(v) > 50:
            fail(where, f"{key} must be a list of at most 50 texts")
        return [text_value(x, key, where) for x in v]
    if kind == "pairs":
        if not isinstance(v, list) or not all(isinstance(p, list) and len(p) == 2 and
                                              all(type(i) is int and 0 <= i < 64 for i in p) for p in v):
            fail(where, f"{key} must be pairs of GPU numbers")
        return v
    if kind == "bool":
        if not isinstance(v, bool):
            fail(where, f"{key} must be true or false")
        return v
    if kind == "date":
        if not isinstance(v, datetime.date) or isinstance(v, datetime.datetime):
            fail(where, f"{key} must be a date like 2026-12-24, without quotes")
        return v
    if isinstance(v, bool) or not isinstance(v, int if kind == "int" else (int, float)) or not math.isfinite(v):
        fail(where, f"{key} must be a {'whole ' if kind == 'int' else ''}number")
    if not spec[2] <= v <= spec[3]:
        fail(where, f"{key} is {v}, expected {spec[2]} to {spec[3]}")
    return v


def section(data, spec, where, name="", inner=()):
    """One table, checked against `spec`; `inner` are the tables inside it, which the caller checks."""
    if not isinstance(data, dict):
        fail(where, f"[{name}] must be a table")
    prefix = f"{name}." if name else ""
    missing = [prefix + k for k, s in spec.items() if s[1] and k not in data]
    if missing:
        fail(where, "missing " + ", ".join(missing))
    unknown = [prefix + k for k in data if k not in spec and k not in inner]
    if unknown:
        fail(where, "unknown field " + ", ".join(repr(k[:60]) for k in unknown))
    out = {}
    for k, s in spec.items():
        if k in data:
            try:
                out[k] = value(data[k], k, s, where)
            except BuildError as e:
                fail(where, prefix + str(e).removeprefix(f"{where}: "))
    return out


def tables(v, name, where, most):
    if not isinstance(v, list) or len(v) > most:
        fail(where, f"[[{name}]] must be a list of at most {most} tables")
    return v


def command_words(cmd, where):
    """The words of the command. It is offered for copying, so it may only be one plain `legion serve` call:
    nothing a shell would run, expand or redirect."""
    # <file>, <folder>, <address>, <rank0>: what `legion bench` writes in place of private values.
    if re.search(r"[;|&$`<>()\\!{}#]", re.sub(r"<[a-z]+\d*>", "", cmd)):
        fail(where, "command has a character a shell acts on; only a plain `legion serve ...` is allowed")
    try:
        words = shlex.split(cmd)
    except ValueError as e:
        fail(where, f"command cannot be read: {e}")
    if words[:2] != ["legion", "serve"]:
        fail(where, "command must start with `legion serve`")
    return words


def check(data, where):
    """One parsed file -> its checked fields, plus `words` (the command's words)."""
    if "format" not in data:
        fail(where, "missing format")
    if type(data["format"]) is not int or data["format"] not in FORMATS:
        fail(where, f"unknown format {data['format']!r}; this builder reads: {', '.join(map(str, sorted(FORMATS)))}")
    missing = [k for k in ("machine", "software", "result") if k not in data]
    if missing:
        fail(where, "missing " + ", ".join(f"[{k}]" for k in missing))
    s = section(data, TOP, where, "", ("format", "machine", "software", "result"))
    s["words"] = command_words(s["command"], where)
    raw = data["machine"]
    m = s["machine"] = section(raw, MACHINE, where, "machine", ("network", "gpu_link", "disk", "other"))
    m.setdefault("vendor", "")
    m.setdefault("product", "")
    if m["gpus_used"] > m["gpus"]:
        fail(where, "machine.gpus_used is more than machine.gpus")
    if "network" in raw:
        m["network"] = section(raw["network"], NETWORK, where, "machine.network")
    if "gpu_link" in raw:
        m["gpu_link"] = section(raw["gpu_link"], GPU_LINK, where, "machine.gpu_link")
    m["disk"] = [section(d, DISK, where, "machine.disk") for d in tables(raw.get("disk", []), "machine.disk", where, 20)]
    m["other"] = [section(o, OTHER, where, "machine.other")
                  for o in tables(raw.get("other", []), "machine.other", where, 1024)]
    if any(o["machine"] > m["machines"] for o in m["other"]):
        fail(where, "machine.other.machine is more than machine.machines")
    s["software"] = section(data["software"], SOFTWARE, where, "software")
    s["result"] = [section(r, RESULT, where, "result") for r in tables(data["result"], "result", where, 200)]
    if not s["result"]:
        fail(where, "no [[result]]")
    return s


def strings(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, (list, dict)):
        for x in (v.values() if isinstance(v, dict) else v):
            yield from strings(x)


KEY = re.compile(r"(?i)(?<![\w-])(?:hf_|sk-|ghp_|gho_|ghs_|github_pat_|glpat-|xoxb-|akia)[\w-]{9,}"
                 r"|(?<![\w-])(?=[a-z]*\d)(?=\d*[a-z])[a-z0-9]{32,}(?![\w-])")


def private(s, where):
    """The site's privacy check on every text of a file, and no keys. Links hold a commit, which looks like a key."""
    text = "\n".join(strings(s))
    privacy(text, where, ordinary=True)
    if KEY.search("\n".join(strings({k: v for k, v in s.items() if k not in ("weights_link", "drafter_link", "comparison")}))):
        fail(where, "looks like it holds a key")


def warn(text):
    # Names and reasons may hold a stranger's text: no line breaks or terminal codes in the log.
    print("benchmarks.py: WARNING: " + ascii(text)[1:-1], file=sys.stderr)


def read_all(root, sample, strict):
    """The results of all good files. A bad one is left out with a warning; with `strict` it stops the build."""
    subs, errors = [], []
    for path in sorted(root.rglob("*.toml")):
        where = str(path.relative_to(root))
        try:
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                fail(where, "is a link, not a file")
            if path.stat().st_size > 64 * 1024:
                fail(where, "is larger than 64 KB")
            try:
                s = check(tomllib.loads(path.read_bytes().decode()), where)
            except (tomllib.TOMLDecodeError, UnicodeDecodeError, RecursionError) as e:
                fail(where, f"not valid TOML: {e}")
            if s.get("description", "").startswith(SAMPLE_MARK) != sample:
                fail(where, "only sample files go into a --sample page" if sample else "is a sample file, not a result")
            if s["title"].startswith(MADE_UP):
                fail(where, "is an example with made-up numbers, not a result")
            private(s, where)  # names the file; the finished pages are scanned again
            s.update(file=where, by=None)
            for name in VIEWS:  # whatever could go wrong with this file alone goes wrong here
                privacy(page(name, [s], {}, sample), where, ordinary=True)
            subs.append(s)
        except BuildError as e:
            errors.append(str(e))
        except Exception as e:  # noqa: BLE001 - one file must not stop the others
            errors.append(f"{where}: {type(e).__name__}: {e}")
    if errors and strict:
        raise BuildError("\n".join(ascii(e)[1:-1] for e in errors))
    for e in errors:
        warn(f"result file LEFT OUT of the page: benchmarks/{e}")
    return subs


# ---------------------------------------------------------------- small formatting

esc = html.escape  # quotes too: the texts also go into attributes


def number(v):
    """12345.6 -> 12,346; 42.53 -> 42.5"""
    return f"{v:,.0f}" if v >= 99.95 or v == int(v) else f"{v:,.1f}"


def speed(v):
    """For the tables: 70.96 -> 71.0, 470.4 -> 470, so that numbers above each other look alike."""
    return f"{v:,.0f}" if v >= 99.95 else f"{v:.1f}"


def seconds(v):
    return f"{v:,.0f}" if v >= 99.5 else f"{v:.1f}" if v >= 0.95 else f"{v:.2f}"


def tokens(n):
    """8192 -> 8K, 1048576 -> 1M; anything uneven in full"""
    for unit, name in ((1 << 20, "M"), (1 << 10, "K")):
        if n >= unit and n % unit == 0:
            return f"{n // unit:,}{name}"
    return f"{n:,}"


def count(n, one, many=None):
    return f"{n:,} {one if n == 1 else many or one + 's'}"


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "x"


DRAFTERS = {"mtp": "MTP", "dflash": "DFlash", "eagle3": "EAGLE-3", "ngram": "n-gram drafter",
            "suffix": "suffix-tree drafter", "draft": "draft model"}


def option(words, name):
    """The value of --name in the command (the last one wins), or None."""
    got = None
    for i, w in enumerate(words):
        if w == name and i + 1 < len(words):
            got = words[i + 1]
        elif w.startswith(name + "="):
            got = w[len(name) + 1:]
    return got


def setup(s):
    """The tags of a row: drafter, --tp / --gpus, and options that may change replies."""
    spec = option(s["words"], "--spec")
    tags = [f'<span class="tag on">{esc(DRAFTERS.get(spec, spec))}</span>' if spec and spec != "none"
            else '<span class="tag">no drafter</span>']
    for name in ("--tp", "--gpus"):
        v = option(s["words"], name)
        if v:
            tags.append(f'<span class="tag">{name} {esc(v)}</span>')
    if s["machine"]["machines"] > 1 and not option(s["words"], "--tp") and option(s["words"], "--tp-peers"):
        tags.append(f'<span class="tag">tp, {s["machine"]["machines"]} machines</span>')
    tags += [f'<span class="tag amber">{esc(o)}</span>' for o in s.get("changes_output", []) if o]
    return " ".join(tags)


def maker(s):
    """Who made the machine. In a virtual one the vendor's name is the hypervisor's and says nothing."""
    return "virtual machine" if s["software"].get("virtual_machine") else product(s["machine"])


def product(m):
    v, p = m["vendor"], m["product"]
    return p if v and p.lower().startswith(v.lower()) else f"{v} {p}".strip()


# ---------------------------------------------------------------- the details of a row

def joined(*parts):
    return ", ".join(p for p in parts if p)


def pcie(gen, lanes):
    return joined(f"PCIe {float(gen):.1f}" if gen else "PCIe") + (f" x{lanes}" if lanes else "")


def pcie_html(g):
    """'PCIe 3.0 x16', marked when the slot or the card could do more."""
    gen, lanes, top_gen, top_lanes = (g.get(k, 0) for k in ("pcie_gen", "pcie_lanes", "pcie_gen_max", "pcie_lanes_max"))
    now = esc(pcie(gen, lanes))
    if (gen and gen < top_gen) or (lanes and lanes < top_lanes):
        return f'{now} <span class="tag amber">below its maximum, {esc(pcie(top_gen or gen, top_lanes or lanes))}</span>'
    return now


def wire(kind, links, gb_s):
    name = {"nvlink": "NVLink", "nvlink-c2c": "NVLink-C2C", "pcie": "PCIe"}[kind]
    return esc(joined(name, count(links, "link") if links else "", f"{number(gb_s)} GB/s each way" if gb_s else ""))


def ram(m, each=""):
    return joined(f"{number(m['ram_gb'])} GB{each}" if m.get("ram_gb") else "", m.get("ram_type"),
                  f"{number(m['ram_mts'])} MT/s" if m.get("ram_mts") else "",
                  count(m["ram_channels"], "channel") if m.get("ram_channels") else "")


def differs(o):
    """One [[machine.other]]: what is different on that machine."""
    gpu = joined(f"{o['gpus']}x {o.get('gpu') or 'GPU'}" if o.get("gpus") else o.get("gpu"),
                 f"{number(o['vram_gb'])} GB per GPU" if o.get("vram_gb") else "")
    memory = ram(o)
    return joined(product({"vendor": "", "product": "", **o}), gpu, o.get("cpu"), f"RAM {memory}" if memory else "",
                  f"driver {o['driver']}" if o.get("driver") else "", f"Legion {o['legion']}" if o.get("legion") else "")


def repo(s):
    """The repository the weights came from: the link's, else the model's name."""
    link = LINK.fullmatch(s.get("weights_link", ""))
    return "/".join(link[1].split("/")[1:3]) if link else s["model"]


def weights(s):
    """What makes two results the same weights."""
    return s["model"], s["model_file"], repo(s)


def linked(name, link):
    return f'<a href="{esc(link)}" rel="nofollow noopener">{esc(name)}</a>' if link else esc(name)


def drafter(s):
    """The drafter's file, linked if the file has a link; empty for a drafter inside the model."""
    link = s.get("drafter_link", "")
    name = s.get("drafter_file") or s.get("drafter") or option(s["words"], "--spec-draft") or ""
    if not name or name.startswith("<"):  # "<file>": the command does not say
        name = link.rsplit("/", 1)[-1]
    source = s.get("drafter", "")
    return linked(name, link) + (f", {esc(source)}" if source and source != name else "")


NO_PEER = "The cards can't read each other's memory. What they share goes through the computer's own memory."


def details(s):
    """The rows of the fold-out list, as (label, HTML)."""
    m, sw = s["machine"], s["software"]
    n, each = m["machines"], " per machine" if m["machines"] > 1 else ""
    shared = m.get("memory") == "shared"
    out = [("Model", linked(s["model_file"] or s["model"], s.get("weights_link"))), ("Drafter", drafter(s))]
    out += [("Machine", esc(joined(m["name"], product(m), m.get("family"), count(n, "machine") if n > 1 else "")))]
    vram = f"{number(m['vram_gb'])} GB" + (" shared with the CPU" if shared else "") if m.get("vram_gb") else ""
    used = f"{m['gpus_used']} of {m['gpus']} used" if m["gpus_used"] < m["gpus"] else ""
    out.append(("GPU", esc(joined(f"{m['gpus']}x {m['gpu']}{each}", used, vram,
                                  f"{number(m['power_w'])} W limit" if m.get("power_w") else ""))))
    smt = m.get("smt", 0)
    smt_max = m.get("smt_max", 0)
    out.append(("CPU", esc(joined(m.get("cpu"), count(m["sockets"], "socket") if m.get("sockets") else "",
                                  count(m["cores"], "core") if m.get("cores") else "",
                                  f"SMT {smt}" + (f" of {smt_max}" if smt_max > smt else "") if smt_max > 1 and smt else "",
                                  f"NUMA {m['numa']}" if m.get("numa") else ""))))
    out.append(("RAM", esc(ram(m, each))))
    g = m.get("gpu_link", {})
    if g.get("gpu_to_gpu") == "none" and m["gpus"] > 1:
        out.append(("GPU to GPU", esc(NO_PEER)))
    elif g.get("gpu_to_gpu", "none") != "none":
        pairs = " and ".join(f"{a}-{b}" for a, b in g.get("gpu_pairs", []))
        out.append(("GPU to GPU", wire(g["gpu_to_gpu"], g.get("gpu_to_gpu_links"), g.get("gpu_to_gpu_gb_s"))
                    + (f", pairs {pairs}" if pairs else "")))
    if "gpu_to_cpu" in g:
        link = pcie_html(g) if g["gpu_to_cpu"] == "pcie" and (g.get("pcie_gen") or g.get("pcie_lanes")) else \
            wire(g["gpu_to_cpu"], g.get("gpu_to_cpu_links"), g.get("gpu_to_cpu_gb_s"))
        ats = g.get("addressing", "none")
        out.append(("GPU to CPU", link + (f", {ats.upper()}" if ats != "none" else "")))
    if "network" in m:
        w = m["network"]
        name = {"roce": "RoCE", "infiniband": "InfiniBand", "ethernet": "Ethernet"}.get(w.get("type"), "Network")
        out.append(("Network", esc(joined(name + (" (RDMA)" if w["used"] == "rdma" else " (TCP)"), w.get("card"),
                                          f"{number(w['gbit'])} Gbit/s" if w.get("gbit") else "",
                                          count(w["links"], "link") if w.get("links") else ""))))
    for d in m["disk"]:
        what = {"experts": "experts", "chats": "chats", "ngram-table": "n-gram table"}[d["used_for"]]
        out.append(("Disk", esc(joined(d.get("model"), f"{number(d['size_gb'])} GB" if d.get("size_gb") else "",
                                       d.get("link"), f"used for: {what}"))))
    out += [(f"Machine {o['machine']} differs", esc(differs(o))) for o in m["other"]]
    out.append(("Cooling", esc(m.get("cooling", ""))))
    out.append(("Also", esc(m.get("extra", ""))))
    if "experts_on_gpu" in s:
        out.append(("Experts", f"{s['experts_on_gpu'] * 100:.0f}% in GPU memory"))
    out.append(("Software", esc(joined(f"Legion {sw['legion']}", sw.get("distro"),
                                       f"kernel {sw['kernel']}" if sw.get("kernel") else "", sw.get("arch"),
                                       f"driver {sw['driver']}" if sw.get("driver") else "",
                                       f"CUDA {sw['cuda_build']}" if sw.get("cuda_build") else "",
                                       f"driver supports CUDA {sw['cuda_driver']}" if sw.get("cuda_driver") else "",
                                       "in a container" if sw.get("container") else "",
                                       "in a virtual machine" if sw.get("virtual_machine") else ""))))
    lengths = {}
    for r in s["result"]:
        lengths.setdefault(r["reply"], []).append(r)
    usual = max(lengths, key=lambda n: len(lengths[n]))
    replies = [f"{tokens(usual)} tokens"] + [f"{tokens(n)} for " + " and ".join(dict.fromkeys(map(test_line, rows)))
                                             for n, rows in sorted(lengths.items()) if n != usual]
    out.append(("Replies", esc("; ".join(replies))))
    out.append(("Texts", esc(joined(*sorted({r["prompts"] for r in s["result"]})))))
    runs = sorted({r["runs"] for r in s["result"]})
    out.append(("Runs", "each number is the middle of " + " or ".join(map(str, runs)) if runs != [1] else "one"))
    changes = [o for o in s.get("changes_output", []) if o]
    if changes:
        out.append(("May change replies slightly", " ".join(f"<code>{esc(o)}</code>" for o in changes)))
    return [(k, v) for k, v in out if v]


# ---------------------------------------------------------------- the submitters

def first_commits(repo, commit, files):
    """{file: the commit that first added it}, back through renames; `files` are relative to benchmarks/.
    Not `git log --follow`: it also follows copies, and result files look alike, so it would give a new file to
    the submitter of an older one."""
    out = subprocess.run(["git", "-C", str(repo), "-c", "diff.renameLimit=0", "log", "-M", "--diff-filter=AR",
                          "--name-status", "-z", "--format=commit %H", commit, "--", "benchmarks"],
                         capture_output=True, text=True, check=True).stdout
    path = {f: f"benchmarks/{f}" for f in files}  # what each file was called at the commit being looked at
    found = {}
    sha = None
    words = iter(w.lstrip("\n") for w in out.split("\0"))
    for w in words:
        if w.startswith("commit "):
            sha = w[7:]
        elif w == "A":
            added = next(words)
            found.update({f: sha for f, p in path.items() if p == added})
        elif re.fullmatch(r"R\d+", w):
            old, new = next(words), next(words)
            path.update({f: old for f, p in path.items() if p == new})
    return found


def login(user):
    name = (user or {}).get("login") or ""
    return name if GITHUB_NAME.fullmatch(name) else None


def ask_github(sha, ask):
    """Who opened the pull request that brought this commit, else the account of the commit's author, else None."""
    pulls = [p for p in ask(f"commits/{sha}/pulls") if p.get("merged_at")]
    pulls.sort(key=lambda p: p.get("merge_commit_sha") != sha)  # the one squashed into this very commit first
    for p in pulls:
        if login(p.get("user")):
            return login(p["user"])
    return login(ask(f"commits/{sha}").get("author"))


def submitters(files, repo, commit, ask=api, cache=CACHE):
    """{file: GitHub name}; a file nobody could be found for is not in it. Never fails because of GitHub."""
    try:
        known = {k: v for k, v in json.loads(cache.read_text()).items() if GITHUB_NAME.fullmatch(v)}
    except (OSError, ValueError, AttributeError, TypeError):
        known = {}
    commits = first_commits(repo, commit, files)
    before = dict(known)
    for sha in sorted(set(commits.values()) - set(known)):
        try:
            name = ask_github(sha, ask)
        except urllib.error.HTTPError as e:
            print(f"benchmarks.py: GitHub answered HTTP {e.code} for commit {sha[:10]}", file=sys.stderr)
            if e.code in (403, 429):  # the hourly limit: the rest would get the same answer
                break
            continue
        except (OSError, ValueError, AttributeError, TypeError) as e:
            print(f"benchmarks.py: GitHub not reachable ({e})", file=sys.stderr)
            break
        if name:
            known[sha] = name
    if known != before:
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            new = cache.with_suffix(".new")
            new.write_text(json.dumps(known, indent=1, sort_keys=True))
            new.replace(cache)
        except OSError as e:
            print(f"benchmarks.py: the submitters are not remembered: {e}", file=sys.stderr)
    return {f: known[sha] for f, sha in commits.items() if sha in known}



MAGIC = [(b"\x89PNG\r\n\x1a\n", "png"), (b"\xff\xd8\xff", "jpg"), (b"GIF8", "gif")]


def fetch_picture(name):
    req = urllib.request.Request(f"https://github.com/{name}.png?size=64", headers={"User-Agent": "legion-site"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.read(200_001)


def pictures(names, folder, fetch=fetch_picture):
    """Store each account's picture in `folder`; {name: file name}. A missing one falls back to initials."""
    got = {}
    for name in sorted(names):
        try:
            data = fetch(name)
        except urllib.error.HTTPError as e:
            print(f"benchmarks.py: no picture for {name} (HTTP {e.code}), using initials", file=sys.stderr)
            continue
        except OSError as e:
            print(f"benchmarks.py: GitHub not reachable ({e}), using initials", file=sys.stderr)
            break
        ext = next((x for magic, x in MAGIC if data.startswith(magic)), None)
        if ext is None or len(data) > 200_000:
            print(f"benchmarks.py: the picture of {name} is not a small PNG, JPEG or GIF, using initials", file=sys.stderr)
            continue
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.{ext}").write_bytes(data)
        got[name] = f"{name}.{ext}"
    return got


def initials(name):
    parts = name.split("-")
    return (parts[0][0] + parts[1][0] if len(parts) > 1 else name[:2]).upper()


def person(name, pics):
    if not name:  # only in a preview
        return '<span class="muted">(no GitHub name yet)</span>'
    face = f'<img src="people/{esc(pics[name])}" alt="" width="24" height="24" loading="lazy">' if name in pics \
        else f'<span class="initials" aria-hidden="true">{esc(initials(name))}</span>'
    ours = '<small>measured by the project</small>' if name.lower() == PROJECT else ""
    return f'<a class="person" href="https://github.com/{esc(name)}">{face}{esc(name)}</a>{ours}'


# ---------------------------------------------------------------- the two pages

TEXTS = {"prose": "Writing a story", "code": "Writing code"}


def text_set(r):
    """v1-code -> ("Writing code", "v1"); the version only matters between results."""
    version, _, kind = r["prompts"].partition("-")
    return TEXTS.get(kind, r["prompts"]), version


def test_line(r):
    return f"{count(r['users'], 'user')} with a {tokens(r['prompt'])}-token prompt"


def test_row(r):
    each = r["write_tok_s"] / r["users"]
    each = f'<small>{number(round(each) if each >= 10 else each)} each</small>' if r["users"] > 1 else ""
    return f"""              <tr data-users="{r["users"]}" data-prompt="{r["prompt"]}" data-text="{esc(r["prompts"])}" data-write="{r["write_tok_s"]}">
                <th scope="row">{count(r["users"], "user")}<small>{tokens(r["prompt"])}-token prompt</small></th>
                <td><b>{speed(r["write_tok_s"])}</b>{each}</td>
                <td><b>{speed(r["read_tok_s"])}</b></td>
                <td><b>{seconds(r["first_token_s"])}</b></td>
              </tr>
"""


def tests(s):
    """The numbers of one result: a small table for each kind of text, four columns."""
    out = ""
    for _, rows in sorted(grouped(s["result"], lambda r: r["prompts"]).items(), reverse=True):
        rows.sort(key=lambda r: (r["prompt"], r["users"]))
        out += f"""            <table>
              <caption>{esc(text_set(rows[0])[0])}</caption>
              <thead><tr><th>Test</th><th>Writes<small>tokens/s</small></th><th>Reads<small>tokens/s</small></th><th>First word<small>seconds</small></th></tr></thead>
              <tbody>
{"".join(map(test_row, rows))}              </tbody>
            </table>
"""
    return out


def card(s, view, pics):
    """One result file: whose machine and which setup, its numbers, and everything else folded away."""
    m = s["machine"]
    used = f"{m['gpus_used']} of {m['gpus']} GPUs used" if m["gpus_used"] < m["gpus"] else ""
    if view == "model":
        name, sub = m["name"], joined(maker(s), used)
    else:
        name, sub = model_title(s)
        sub = joined(sub, used, "virtual machine" if s["software"].get("virtual_machine") else "")
    tags = setup(s)
    about = f'          <p class="about">{esc(s["description"])}</p>\n' if s.get("description") else ""
    dl = "".join(f"<dt>{esc(k)}</dt><dd>{v}</dd>" for k, v in details(s))
    compare = f'          <p class="compare"><a href="{esc(s["comparison"])}">Comparison with other engines</a></p>\n' \
        if s.get("comparison") else ""
    data = " ".join(f'data-{k}="{esc(v)}"' for k, v in facets(s).items())
    commit = s["software"]["legion"]
    half = " half" if len({r["prompts"] for r in s["result"]}) == 1 else ""
    return f"""        <article class="result{half}" {data}>
          <header>
            <div>
              <h3>{esc(name)}</h3>{f'<p class="muted small">{esc(sub)}</p>' if sub else ""}
              <p class="build">Legion <a href="{REPO}/commit/{esc(commit)}" title="This commit on GitHub">{esc(commit[:8])}</a> <span class="muted">{s["date"].isoformat()}</span></p>
            </div>
            <div class="by">{person(s["by"], pics)}</div>
          </header>
          <p class="setup">{tags}</p>
{about}          <div class="tests">
{tests(s)}          </div>
{compare}          <details><summary>Machine, versions and command</summary>
            <p><strong>{esc(s["title"])}</strong></p>
            <dl>{dl}</dl>
            <div class="command"><pre><code>{esc(s["command"])}</code></pre><button type="button" class="copy" hidden>Copy</button></div>
          </details>
        </article>
"""


def facets(s):
    return {"model": s["model_file"] or s["model"], "machine": s["machine"]["name"], "vendor": "" if s["software"].get("virtual_machine") else s["machine"]["vendor"]}


def grouped(items, key):
    out = {}
    for x in items:
        out.setdefault(key(x), []).append(x)
    return out


def fastest(s):
    """Fastest first: by its best writing speed. The filter for one test sorts by that test (benchmarks.js)."""
    return (-max(r["write_tok_s"] for r in s["result"]), -s["date"].toordinal(), s["file"])


def model_title(s):
    """(what the model is called, the line under it)"""
    source = "" if repo(s).lower() == s["model"].lower() else f"weights from {repo(s)}"
    return (s["model_file"], joined(s["model"], source)) if s["model_file"] else (s["model"], source)


def sections(subs, view, pics):
    """A section for each model with a card for each machine, or the other way around."""
    key = weights if view == "model" else lambda s: s["machine"]["name"]
    out = ""
    for _, same in sorted(grouped(subs, key).items(), key=lambda kv: (str(kv[0]).lower(), str(kv[0]))):
        if view == "model":
            title, sub = model_title(same[0])
        else:
            title, sub = same[0]["machine"]["name"], joined(*sorted({maker(s) for s in same} - {"", "virtual machine"}))
        out += (f'    <section class="bench" id="{slug(title)}">\n      <h2>{esc(title)}</h2>\n'
                + (f'      <p class="muted small">{esc(sub)}</p>\n' if sub else "")
                + "      <div class=\"results\">\n" + "".join(card(s, view, pics) for s in sorted(same, key=fastest))
                + "      </div>\n    </section>\n")
    return out


def filters(subs):
    values = {k: {facets(s)[k] for s in subs} - {""} for k in ("model", "machine", "vendor")}
    for key, field in (("users", "users"), ("prompt", "prompt"), ("text", "prompts")):
        values[key] = {r[field] for s in subs for r in s["result"]}
    show = {"prompt": tokens, "text": lambda v: joined(*text_set({"prompts": v}))}
    out = ""
    for key, label in (("model", "Model"), ("machine", "Machine"), ("vendor", "Vendor"), ("users", "Users"),
                       ("prompt", "Prompt length"), ("text", "Text")):
        if len(values[key]) < 2:  # nothing to choose
            continue
        opts = "".join(f'<option value="{esc(str(v))}">{esc(show.get(key, str)(v))}</option>'
                       for v in sorted(values[key], key=lambda v: (v.lower(), v) if isinstance(v, str) else v))
        out += f'      <label>{label}<select name="{key}"><option value="">All</option>{opts}</select></label>\n'
    return (f'    <form class="filters" hidden>\n{out}      <button type="reset">Show all</button>\n'
            '      <output class="muted small" aria-live="polite"></output>\n    </form>\n')


SAMPLE_BANNER = """    <p class="sample"><strong>Sample data.</strong> Every speed on this page is invented, to show what the page
    looks like. None of it was measured.</p>
"""
VIEWS = {
    "index.html": ("model", "Benchmarks", "Speeds people measured with Legion on their own machines, per model."),
    "machines.html": ("machine", "Benchmarks by machine", "Speeds people measured with Legion, per machine: which "
                      "models run on it, and how fast."),
}


CURRENT = ' aria-current="page"'


def page(name, subs, pics, sample):
    view, title, desc = VIEWS[name]
    switch = "".join(f'<a class="tag{" on" if v == view else ""}" href="{href}"{CURRENT if v == view else ""}>{text}</a>'
                     for v, href, text in (("model", "./", "By model"), ("machine", "machines.html", "By machine")))
    many = len(subs) >= FEW
    content = (SAMPLE_BANNER if sample else "") \
        + (f'    <nav class="tabs" aria-label="View">{switch}</nav>\n' + filters(subs) if many else "") \
        + sections(subs, view, pics)
    compare = " To compare two of them, pick the same\n    users, prompt length and text." if many else ""
    out = (TOOLS / "benchmarks_page.html").read_text()
    # The content goes in last, so that nothing in a result file is taken for a placeholder.
    for key, v in (("title", esc(title)), ("description", esc(desc)), ("howto", HOWTO), ("two-machines", TWO_MACHINES), ("compare", compare), ("new-file", NEW_FILE),
                   ("robots", '\n  <meta name="robots" content="noindex">' if sample else ""), ("content", content)):
        if out.count("{{" + key + "}}") < 1:
            fail("benchmarks_page.html", f"no {{{{{key}}}}}")
        out = out.replace("{{" + key + "}}", v)
    return out


NAV = re.compile(r'<nav class="site-nav".*?</nav>', re.S)
NAV_MODELS = re.compile(r'(\n\s*)<a href="([^"]*)models\.html"[^>]*>Models</a>')


def add_to_menu(site):
    """A Benchmarks entry after Models, on every page with the site's menu."""
    pages = {}
    for f in sorted(site.rglob("*.html")):
        text = f.read_text()
        nav = NAV.search(text)
        if not nav:
            continue
        current = CURRENT if f.parent == site / "benchmarks" else ""
        new, n = NAV_MODELS.subn(lambda m: f'{m[0]}{m[1]}<a href="{m[2]}benchmarks/"{current}>Benchmarks</a>', nav[0])
        if n != 1:
            fail(str(f.relative_to(site)), "the menu has no Models entry to put Benchmarks after")
        pages[f] = text[:nav.start()] + new + text[nav.end():]
    for f, text in pages.items():  # only when all of them have worked out
        f.write_text(text)


def build(results, site, people, preview=False, sample=False, strict=False, fetch=fetch_picture):
    """`people`: the list of files -> {file: GitHub name}"""
    if results.exists() and not results.is_dir():
        fail("benchmarks", "is not a folder")
    subs = read_all(results, sample, strict or sample) if results.is_dir() else []
    names = people([s["file"] for s in subs]) if subs else {}
    for s in subs:
        s["by"] = names.get(s["file"])
        if not s["by"]:
            warn(f"no GitHub name for benchmarks/{s['file']}: "
                 + ("a publish would leave it out" if preview else "LEFT OUT of the page, publish again later"))
    if not preview:
        subs = [s for s in subs if s["by"]]
    if not subs:
        print("benchmarks.py: no results to show, so no Benchmarks page and no menu entry")
        return
    out = site / "benchmarks"
    out.mkdir()
    pics = pictures({s["by"] for s in subs if s["by"]}, out / "people", fetch)
    for name in VIEWS if len(subs) >= FEW else ["index.html"]:
        text = page(name, subs, pics, sample)
        privacy(text, f"benchmarks/{name}", ordinary=True)
        (out / name).write_text(text)
    add_to_menu(site)
    print(f"benchmarks.py: {count(len(subs), 'file')}, {count(sum(len(s['result']) for s in subs), 'test')}, "
          f"{count(len(pics), 'picture')}" + (" (SAMPLE DATA)" if sample else ""))


def sample_people(files):
    return {f: name for f, name in json.loads(SAMPLE_PEOPLE.read_text()).items() if name}


# ---------------------------------------------------------------- self-test

def test_submitters(tmp, want):
    """Who a file is from, on a small repository of its own and with GitHub's answers made up."""
    repo = tmp / "repo"
    (repo / "benchmarks" / "m").mkdir(parents=True)

    def git(*args):
        who = ["-c", "user.name=Git Name", "-c", "user.email=mail@example.com", "-c", "commit.gpgsign=false"]
        return subprocess.run(["git", "-C", str(repo), *who, *args], check=True, capture_output=True, text=True).stdout.strip()

    def commit(**files):
        for name, text in files.items():
            (repo / "benchmarks" / "m" / f"{name}.toml").write_text(text)
        git("add", "-A")
        git("commit", "-q", "-m", "x")
        return git("rev-parse", "HEAD")

    git("init", "-q")
    body = "".join(f"line {i}\n" for i in range(40))
    a = commit(a=body + "a")
    b = commit(b=body + "b")  # nearly a copy of a.toml, from someone else
    git("mv", "benchmarks/m/a.toml", "benchmarks/m/c.toml")
    commit(c=body + "a, renamed and fixed")
    d = commit(d="d")
    commit(b=body + "b, fixed")
    e = commit(e="e")
    files = [f"m/{x}.toml" for x in "bcde"]
    first = first_commits(repo, "HEAD", files)
    want(first == dict(zip(files, (b, a, d, e))), f"first commits: {first}")

    pull = {"merged_at": "2026-12-24T00:00:00Z", "merge_commit_sha": a}
    answers = {
        f"commits/{a}/pulls": [{**pull, "merge_commit_sha": "x", "user": {"login": "wrong"}}, {**pull, "user": {"login": "opener"}}],
        f"commits/{b}/pulls": [{"merged_at": None, "user": {"login": "not-merged"}}],
        f"commits/{b}": {"author": {"login": "author"}, "commit": {"author": {"name": "Git Name"}}},
        f"commits/{d}/pulls": [], f"commits/{d}": {"author": None, "commit": {"author": {"name": "Git Name"}}},
        f"commits/{e}/pulls": [{**pull, "user": {"login": "a/b"}}], f"commits/{e}": {"author": {"login": "x[bot]"}},
    }
    cache = tmp / "cache" / "submitters.json"
    names = {"m/c.toml": "opener", "m/b.toml": "author"}
    got = submitters(files, repo, "HEAD", answers.__getitem__, cache)
    want(got == names, f"submitters: {got}")

    def offline(path):
        want(a not in path and b not in path, "a known commit was asked for again")
        raise urllib.error.URLError("offline")
    want(submitters(files, repo, "HEAD", offline, cache) == names, "an outage loses known names")
    cache.write_text("broken")
    want(submitters(files, repo, "HEAD", lambda p: (_ for _ in ()).throw(OSError("offline")), cache) == {}, "a broken cache")


def self_test():
    """The samples build, matching rows stand together, strangers' text stays text, and bad files stop the build."""
    def want(cond, what):
        if not cond:
            fail("self-test", what)

    def offline(_):
        raise urllib.error.URLError("offline")

    def refused(what, data=None, run=None):
        try:
            run() if run else check(data, "test.toml")
        except BuildError as e:
            return str(e)
        fail("self-test", f"{what} was accepted")

    menu = ('<title>x</title><nav class="site-nav" aria-label="Site">\n        <a href="./">Home</a>\n'
            '        <a href="models.html">Models</a>\n      </nav>')
    first = sorted(SAMPLES.rglob("*.toml"))[0]
    good = tomllib.loads(first.read_text())
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)

        def site(name):
            (tmp / name / "blog").mkdir(parents=True)
            (tmp / name / "index.html").write_text(menu)
            (tmp / name / "blog" / "a.html").write_text(menu.replace("models.html", "../models.html"))
            return tmp / name

        # No files: no page and the menu untouched.
        for i, folder in enumerate((tmp / "missing", tmp / "empty")):
            if i:
                folder.mkdir()
            s = site(f"none{i}")
            build(folder, s, sample_people)
            want(not (s / "benchmarks").exists() and (s / "index.html").read_text() == menu, "a page without results")

        (tmp / "file").write_text("x")
        refused("a results folder that is a file", run=lambda: build(tmp / "file", site("file-site"), sample_people))
        s = site("samples")
        build(SAMPLES, s, sample_people, True, True, fetch=lambda n: b"\x89PNG\r\n\x1a\n" if n == PROJECT else offline(n))
        index, machines = ((s / "benchmarks" / n).read_text() for n in VIEWS)
        want('<a href="benchmarks/">Benchmarks</a>' in (s / "index.html").read_text(), "no menu entry on the home page")
        want('<a href="../benchmarks/">Benchmarks</a>' in (s / "blog" / "a.html").read_text(), "no menu entry in blog/")
        samples = [tomllib.loads(f.read_text()) for f in SAMPLES.rglob("*.toml")]
        want("(no GitHub name yet)" in index, "a preview without the line for an unknown submitter")
        for text in (index, machines):
            want(text.count('<article class="result') == len(samples)
                 and text.count("<tr data-users=") == sum(len(s["result"]) for s in samples), "a result is missing or listed twice")
            want("in a virtual machine" in text and "virtual machine</p>" in text, "no word about a virtual machine")
            want(esc(NO_PEER) in text and "GPU to GPU</dt><dd>The cards" in text, "no word about cards without peer access")
            want(re.search(r'<a href="' + re.escape(REPO) + r'/blob/main/[^"]*\.md">Comparison with other engines</a>', text), "no comparison link")
            want('class="sample"' in text and "noindex" in text, "samples without the sample line")
            want('href="../benchmarks/" aria-current="page"' in text, "the page is not marked in its own menu")
            want(text.count(f'<p class="build">Legion <a href="{REPO}/commit/') == len(samples), "a result without a link to its commit")
            want("measured by the project" in text and 'class="initials"' in text and "people/eelgaev.png" in text,
                 "pictures, initials or the project's mark")
            want("{{" not in text, "a placeholder is left")
        # In each section the fastest card first, and four columns at most.
        for part in index.split('<section class="bench"')[1:]:
            best = [max(map(float, re.findall(r'data-write="([\d.]+)"', c))) for c in part.split("<article")[1:]]
            want(best == sorted(best, reverse=True), f"not fastest first: {best}")
        want(all(len(re.findall("<t[hd]", tr)) <= 4 for tr in re.findall(r"<tr.*?</tr>", index, re.S)), "a wide table")
        refused("a sample on the real page", run=lambda: build(SAMPLES, site("real"), sample_people, strict=True, fetch=offline))

        def one(name, change):
            d = tmp / name / "m"
            d.mkdir(parents=True)
            (d / "x.toml").write_text(change(first.read_text()))
            return tmp / name

        # The privacy check covers the files, and names the one it stopped on. Put together here, so that this
        # public file does not trip the check itself.
        for secret in ("/ho" + "me/me/model.gguf", ".".join(["10", "1", "2", "3"]), "spark" + "2", "hf" + "_abcdefghijkl"):
            d = one(slug(secret), lambda t: re.sub(r"(?m)^description .*", f'description = "{SAMPLE_MARK}, {secret}"', t))
            want("m/x.toml" in refused(f"private {secret}", run=lambda: build(d, site(f"p{slug(secret)}"), sample_people, True, True, fetch=offline)),
                 "the message does not name the file")
        d = one("broken", lambda t: t + "\n[machine")
        want("not valid TOML" in refused("broken TOML", run=lambda: build(d, site("b"), sample_people, True, True, fetch=offline)), "TOML message")

        # A publish leaves out a result without a GitHub name; with none left there is no page.
        real = tmp / "results"
        for i, name in enumerate(("one", "two")):
            d = one(f"r{i}", lambda t: re.sub(r"(?m)^(title|description) .*", rf'\1 = "{name}"', t))
            (real / name).mkdir(parents=True)
            (d / "m" / "x.toml").rename(real / name / "x.toml")
        s = site("left-out")
        build(real, s, lambda files: {"one/x.toml": "octocat"}, fetch=offline)
        text = (s / "benchmarks" / "index.html").read_text()
        want("<strong>one</strong>" in text and "<strong>two</strong>" not in text and "no GitHub name" not in text, "left-out result")
        # With few results: one page, nothing to filter, no link to a second view, and the copy button's script.
        want("<form" not in text and "machines.html" not in text and "To compare" not in text and "benchmarks.js" in text
             and not (s / "benchmarks" / "machines.html").exists(), "filters for one result")
        want("<form" in index and "machines.html" in index and "To compare" in index, "no filters for many results")
        # Neither kind of invented numbers gets on the real page, wherever the file lies.
        for key, mark in (("title", MADE_UP + ": x"), ("description", SAMPLE_MARK + ", x")):
            d = one("fake-" + key, lambda t: re.sub(r"(?m)^(title|description) .*", r'\1 = "x"', t).replace(f'{key} = "x"', f'{key} = "{mark}"', 1))
            s, err = site("fake-site-" + key), io.StringIO()
            with contextlib.redirect_stderr(err):
                build(d, s, lambda files: {f: "octocat" for f in files}, fetch=offline)
            want(not (s / "benchmarks").exists() and "LEFT OUT" in err.getvalue(), f"invented numbers online ({key})")
        # A bad file is left out with a warning that names it, and the good one still gets its page. With strict it
        # stops the build. Ordinary words are fine in a result.
        (real / "bad").mkdir()
        (real / "bad" / "x.toml").write_text("format = 1\n")
        (real / "bad" / "y.toml").write_bytes(b"\xff\x00")
        x = real / "one" / "x.toml"
        x.write_text(x.read_text().replace('description = "one"', 'description = "two spark boxes and a nas"'))
        s, err = site("bad-file"), io.StringIO()
        with contextlib.redirect_stderr(err):
            build(real, s, lambda files: {f: "octocat" for f in files}, fetch=offline)
        text = (s / "benchmarks" / "index.html").read_text()
        want("two spark boxes and a nas" in text and "<strong>two</strong>" in text, "good files next to a bad one")
        want(all(f"LEFT OUT of the page: benchmarks/bad/{n}.toml: " in err.getvalue() for n in "xy"), err.getvalue())
        msg = refused("a bad file with strict", run=lambda: build(real, site("strict"), dict, strict=True, fetch=offline))
        want("bad/x.toml: missing" in msg and "bad/y.toml" in msg, msg)
        s = site("all-out")
        build(real, s, lambda files: {}, fetch=offline)
        want(not (s / "benchmarks").exists() and (s / "index.html").read_text() == menu, "a page without results")
        test_submitters(tmp, want)

        # Markup in every text field stays text, and no field makes a link.
        evil = '"><img src=x onerror=alert(1)><a href="https://example.com">'
        bad = copy.deepcopy(good)
        for k in ("model", "model_file", "title", "description", "drafter", "drafter_file"):
            bad[k] = evil[:80]
        bad["result"][0]["prompts"] = evil
        bad["machine"]["other"] = [{"machine": 2, "driver": evil, "cpu": evil}]
        bad["machine"]["machines"] = 2
        bad["changes_output"] = [evil]
        for t, spec in ((bad["machine"], MACHINE), (bad["software"], SOFTWARE)):
            for k, f in spec.items():
                if f[0] in ("text", "name"):
                    t[k] = evil
        bad["command"] = f"legion serve --spec '\"x' --tp '\"y' --model x"
        bad["machine"]["disk"] = [{"used_for": "chats", "model": evil, "link": evil}]
        sub = check(bad, "evil")
        sub.update(file="evil", by=PROJECT)
        for name in VIEWS:
            text = page(name, [sub], {}, False)
            want("<img src=x" not in text and 'href="https://example.com' not in text and "&quot;&gt;&lt;img" in text,
                 "markup from a file reached the page")
            links = set(re.findall(r'href="(https?://[^"]*)"', text)) - {f"https://github.com/{PROJECT}"}
            want(all(x.startswith((REPO, "https://eelgaev.github.io/", "https://huggingface.co/")) for x in links), f"links: {links}")

        got = pictures({"a", "b"}, tmp / "pics", lambda n: b"<svg onload=alert(1)>" if n == "a" else b"GIF89a")
        want(got == {"b": "b.gif"} and [f.name for f in (tmp / "pics").iterdir()] == ["b.gif"], f"pictures: {got}")

    def changed(path, v=None):
        d = copy.deepcopy(good)
        t = d
        *parents, last = path.split(".")
        for p in parents:
            t = t[int(p)] if p.isdigit() else t[p]
        if v is None:
            del t[last]
        else:
            t[last] = v
        return d

    want("unknown format 2" in refused("format 2", changed("format", 2)), "format message")
    for path in ("format", "title", "date", "model", "command", "machine", "machine.name", "software.legion",
                 "result", "result.0.write_tok_s", "result.0.prompts"):
        msg = refused(f"a file without {path}", changed(path))
        want("missing" in msg and path.split(".")[-1] in msg, f"message for a missing {path}: {msg}")
    for path, v in (("format", True), ("date", "2026-12-24"), ("title", "a" * 81), ("title", "a\nb"),
                    ("description", "a" * 1001), ("description", "a\x1bb"), ("model", ""), ("model", "a‮b"), ("result", []),
                    ("result.0.write_tok_s", "fast"), ("result.0.write_tok_s", float("nan")), ("result.0.users", 0),
                    ("result.0.users", True), ("result.0.failed", 1), ("result.0.cached_tokens", 5),
                    ("machine.gpus_used", 99), ("machine.memory", "both"), ("machine.disk", [{"used_for": "x"}]),
                    ("machine.other", [{"driver": "1"}]), ("machine.other", [{"machine": 1000}]),
                    ("command", "curl x"), ("command", "legion serve; reboot"), ("command", "legion serve --model $(x)"),
                    ("command", "legion serve 'x")):
        refused(f"{path} = {v!r}", changed(path, v))
    check(changed("command", 'legion serve --model x --chat-template <file> --tp-peers "<rank0>,<rank1>"'), "test.toml")
    # The same file name from two repositories is not the same weights; the repository is shown when it differs.
    subs = []
    for i, link in enumerate(("", "https://huggingface.co/a/m", "https://huggingface.co/b/m/blob/main/f.gguf")):
        subs.append({**check({**good, "model": "a/m", "model_file": "f.gguf", "weights_link": link, "drafter_link": ""},
                             "link"), "file": str(i), "by": None})
    text = page("index.html", subs, {}, False)
    want(text.count('<section class="bench"') == 2 and text.count("weights from b/m") == 1, "grouping by repository")
    want(text.count('blob/main/f.gguf" rel="nofollow noopener">f.gguf</a>') == 1 and "<dd></dd>" not in text, "model link")
    for link in ("http://huggingface.co/a/b", "https://example.com/a/b", "https://huggingface.co.example.com/a/b",
                 "https://x@huggingface.co/a/b", "https://huggingface.co:1/a/b", "https://huggingface.co/a/b?x=1",
                 "https://huggingface.co/a/b#x", "https://huggingface.co/a/../b", "https://huggingface.co/a/b%22",
                 "https://huggingface.co/a", "javascript:alert(1)"):
        for key in ("weights_link", "drafter_link"):
            refused(f"{key} {link}", {**good, key: link})
    # A row whose replies were made longer says so in the details.
    sub = {**check(changed("result.0.reply", 1024), "reply"), "file": "x", "by": None}
    r = sub["result"][0]
    want(f"<dt>Replies</dt><dd>256 tokens; 1K for {test_line(r)}</dd>" in page("index.html", [sub], {}, False), "longer replies")
    # Only Legion, and only a comparison in its own repository.
    good_link = REPO + "/blob/main/docs/run/a.md"
    check({**good, "comparison": good_link}, "test.toml")
    for link in ("", "docs/a.md", good_link + "#x", good_link + "?x=1", REPO + "/blob/main/a.html", REPO + "/blob/main/../a.md",
                 REPO + "/raw/main/a.md", "https://example.com/a.md", good_link.replace("eelgaev/", "other/")):
        refused(f"comparison {link}", {**good, "comparison": link})
    for path, v in (("software.legion", "vLLM 0.33"), ("command", "vllm serve"), ("engine", "vllm"), ("software.virtual_machine", 1)):
        refused(f"{path} = {v!r}", changed(path, v))
    # A description keeps its line breaks.
    want(check(changed("description", "one\r\n\ntwo"), "test.toml")["description"] == "one\n\ntwo", "line breaks")
    # Every optional field may be missing.
    bare = check({"format": 1, "date": good["date"], "title": "t", "description": "", "weights_link": "", "changes_output": [], "model": "m", "model_file": "", "command": "legion serve",
                  "machine": {k: good["machine"][k] for k, f in MACHINE.items() if f[1]},
                  "software": {"legion": "a49f607b", "arch": "x86_64", "container": False}, "result": good["result"]}, "bare")
    bare.update(file="bare", by=None)
    for name in VIEWS:
        page(name, [bare], {}, False)
    want(differs({"machine": 2, "ram_mts": 8000, "driver": "580.1"}) == "RAM 8,000 MT/s, driver 580.1", "differs()")
    for path in ("submitted_by", "note", "machine.pcie", "software.x", "result.0.x", "machine.gpu_link.x"):
        d = changed("machine.gpu_link", {"gpu_to_cpu": "pcie"})
        *parents, last = path.split(".")
        t = d
        for p in parents:
            t = t[int(p)] if p.isdigit() else t[p]
        t[last] = "x"
        msg = refused(f"an unknown {path}", d)
        want("unknown field" in msg and last in msg, f"message for an unknown {path}: {msg}")

    want([tokens(n) for n in (512, 8192, 125952, 1 << 20, 10000)] == ["512", "8K", "123K", "1M", "10,000"], "tokens()")
    want([speed(n) for n in (71, 70.96, 99.96, 4800.4)] == ["71.0", "71.0", "100", "4,800"], "speed()")
    want([number(n) for n in (42.53, 160, 4800.4, 99.96)] == ["42.5", "160", "4,800", "100"], "number()")
    slot = {"pcie_gen": 3, "pcie_lanes": 16, "pcie_gen_max": 3, "pcie_lanes_max": 16}
    want(pcie_html(slot) == "PCIe 3.0 x16", "PCIe at its maximum")
    for k, v in (("pcie_gen_max", 4), ("pcie_lanes", 8)):
        want("below its maximum" in pcie_html({**slot, k: v}), "PCIe below its maximum is not marked")
    want(option(["--spec=mtp", "--tp", "2"], "--spec") == "mtp" and option(["--spec-k", "2"], "--spec") is None, "option()")


# ---------------------------------------------------------------- main

def main():
    args = sys.argv[1:]
    try:
        if args == ["--self-test"]:
            # The bad cases warn by design; that would look like trouble in publish.sh --check.
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                self_test()
            print("benchmarks.py: self-test passed")
        elif len(args) == 2 and args[0] == "--sample":
            build(SAMPLES, pathlib.Path(args[1]), sample_people, preview=True, sample=True)
        elif len(args) == 4 + (args[:1] in (["--preview"], ["--strict"])):
            results, site, repo, commit = args[-4:]
            build(pathlib.Path(results), pathlib.Path(site), lambda files: submitters(files, repo, commit),
                  preview=len(args) == 5, strict=args[0] == "--strict")
        else:
            sys.exit(__doc__)
    except BuildError as e:
        sys.exit(f"benchmarks.py: build failed\n{e}")


if __name__ == "__main__":
    main()
