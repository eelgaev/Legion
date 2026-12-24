#!/usr/bin/env python3
"""Checks the benchmark files people send in (benchmarks/<machine>/<date>-<model>-<hash>.toml).

Every file must parse, have the fields of the format (src/submission.rs) and no others, sane
numbers, no failed requests and no cached prompts, and no text that looks like a path, an address
or a key. CI runs it on every pull request that touches benchmarks/.

Usage: scripts/check_benchmarks.py [folder]     (default: benchmarks)
Prints one line per problem and exits with status 1 if there is one. Needs Python 3.11 or newer.
"""

import datetime
import re
import sys
import tomllib
import unicodedata
from pathlib import Path

FORMATS = {1}
# Where a link to the weights may point.
LINK_HOSTS = ["huggingface.co"]
MAX_BYTES = 64 * 1024
MAX_TITLE, MAX_DESCRIPTION, MAX_LINK, MAX_COMMAND, MAX_TEXT = 80, 1000, 300, 4000, 160

HF_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}")
FILE_NAME = re.compile(r"\d{4}-\d{2}-\d{2}-[a-z0-9]+(-[a-z0-9]+)*-[0-9a-f]{8}\.toml")
FOLDER = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
# What a shell acts on. People copy the command from the page.
SHELL = set(";|&$`<>()\\!{}#")
PLACEHOLDER = re.compile(r"<(file|folder|address|model|rank\d+)>")


def private(text):
    """What is private about one line of text, if anything. The same rules as submission::private."""
    if any(ord(c) < 32 or 127 <= ord(c) < 160 for c in text):
        return "a line break or control character"
    # Formatting (zero width, right to left), private use, surrogates, line and paragraph separators.
    if any(unicodedata.category(c) in ("Cc", "Cf", "Co", "Cs", "Zl", "Zp") for c in text):
        return "an invisible character"
    for word in re.split(r"[\s\"'`=,;()\[\]{}<>|]+", text):
        word = word.rstrip(".:!?")
        if "://" in word or "\\" in word:
            return "a link or path"
        many = word.count("/") > 1 and not re.fullmatch(r"[\d.]+(/[\d.]+)+", word)
        if (word.startswith("/") and len(word) > 1) or word.startswith(("~/", "./", "../")) or many:
            return "a path"
        if "@" in word and "." in word.rsplit("@", 1)[1]:
            return "a mail address or login"
        v4 = word.split(":")[0].split(".")
        if len(v4) == 4 and all(re.fullmatch(r"\d{1,3}", p) and int(p) < 256 for p in v4):
            return "an address"
        if "::" in word or re.fullmatch(r"[0-9A-Fa-f]*(:[0-9A-Fa-f]*){4,}", word):
            return "an address"
        if re.fullmatch(r"(GPU-)?[0-9A-Fa-f]{8}(-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}", word):
            return "a UUID"
        key = r"(hf_|sk-|ghp_|gho_|ghs_|github_pat_|glpat-|xoxb-|akia).{9,}"
        random = re.fullmatch(r"(?=.*\d)(?=.*[A-Za-z])[A-Za-z0-9]{32,}", word)
        if re.fullmatch(key, word, re.IGNORECASE) or random:
            return "a key"
    return None


# Each kind of value: a function that returns what is wrong with it, or None.


def text(most=MAX_TEXT, lines=False, empty=False):
    def check(v):
        if not isinstance(v, str):
            return "must be text"
        if not v.strip() and not empty:
            return "is empty"
        if len(v) > most:
            return f"has {len(v)} characters, the most is {most}"
        for line in v.split("\n") if lines else [v]:
            if what := private(line):
                return f"looks like it holds {what}"
        return None

    return check


def number(low, high, whole=True):
    def check(v):
        kinds = int if whole else (int, float)
        if isinstance(v, bool) or not isinstance(v, kinds):
            return "must be a whole number" if whole else "must be a number"
        return None if low <= v <= high else f"must be {low} to {high}"

    return check


def one_of(*values):
    # With the type: true and 1.0 are equal to 1 in Python.
    ok = lambda v: any(type(v) is type(w) and v == w for w in values)
    return lambda v: None if ok(v) else f"must be one of {', '.join(map(repr, values))}"


def only(value, why):
    ok = lambda v: type(v) is type(value) and v == value
    return lambda v: None if ok(v) else f"must be {value}: {why}"


def hf_name(empty):
    def check(v):
        if isinstance(v, str) and (HF_NAME.fullmatch(v) or (empty and v == "")):
            return None
        return "must be a Hugging Face name (org/name)"

    return check


def link(v):
    if v == "":
        return None
    hosts = "|".join(map(re.escape, LINK_HOSTS))
    if isinstance(v, str) and len(v) <= MAX_LINK:
        # At least org/repo, and no part that is empty, "." or "..".
        found = re.fullmatch(rf"https://({hosts})((/[A-Za-z0-9._-]+){{2,}})", v)
        if found and not {".", ".."} & set(found[2].split("/")):
            return None
    return f"must be empty or a link like https://{LINK_HOSTS[0]}/<org>/<repo>/blob/<commit>/<file>"


def comparison(v):
    """A Markdown file of this repo; one on main has to be there."""
    found = isinstance(v, str) and len(v) <= MAX_LINK and re.fullmatch(
        r"https://github\.com/eelgaev/Legion/blob/([A-Za-z0-9._-]+)((/[A-Za-z0-9._-]+)+\.md)", v
    )
    if not found or {".", ".."} & set(v.split("/")):
        return "must be a link to a .md file in github.com/eelgaev/Legion"
    if found[1] == "main" and not Path(__file__).resolve().parents[1].joinpath(found[2][1:]).is_file():
        return "there is no such file on main"
    return None


def commit(v):
    ok = isinstance(v, str) and re.fullmatch(r"[0-9a-f]{7,40}", v)
    return None if ok else "must be the commit Legion was built from"


def date(v):
    if type(v) is not datetime.date:
        return "must be a date like 2026-12-24, without quotes"
    # A day ahead: it may be tomorrow already where the result comes from.
    latest = datetime.date.today() + datetime.timedelta(days=1)
    return None if datetime.date(2026, 1, 1) <= v <= latest else f"is {v}"


def flag(v):
    return None if isinstance(v, bool) else "must be true or false"


def options(v):
    ok = isinstance(v, list) and all(
        isinstance(o, str) and re.fullmatch(r"--[a-z0-9-]+([ =][A-Za-z0-9_.,:%/-]+)?", o) for o in v
    )
    return None if ok else "must be a list of options"


def quoted(m):
    """A closed quote without its quotes; placeholders count only in double quotes."""
    inner = m[0][1:-1]
    if m[0][0] == '"':
        inner = PLACEHOLDER.sub("x", inner)
    return re.sub("[\"']", "x", inner)


def command(v):
    """One plain `legion serve`: closed quotes, and nothing a shell acts on but quoted placeholders."""
    if not isinstance(v, str) or not (v == "legion serve" or v.startswith("legion serve ")):
        return "must start with legion serve"
    if not re.fullmatch(r"[ -~]*", v):
        return "must have only plain characters on one line"
    plain = re.sub(r'"[^"]*"|\'[^\']*\'', quoted, v)
    if found := sorted(SHELL & set(plain)):
        return f"must not have {' '.join(found)}"
    if '"' in plain or "'" in plain:
        return "has a quote that is not closed"
    # Whole names: --host-experts is fine.
    if found := re.search(r" (--(api-key|admin-key|host|port|tls-[a-z]+|registry-[a-z]+))(?![a-z-])", v):
        return f"must not have {found[1]}"
    return text(MAX_COMMAND)(PLACEHOLDER.sub("x", v))


def pairs(v):
    ok = isinstance(v, list) and all(
        isinstance(p, list) and len(p) == 2 and all(type(i) is int and 0 <= i < 64 for i in p)
        for p in v
    )
    return None if ok else "must be pairs of GPU numbers"


SHORT = text()
GB = number(1, 1 << 20)

# field: (check, required); a dict or a list of one dict is a section.
GPU_LINK = {
    "gpu_to_gpu": (one_of("nvlink", "pcie", "none"), False),
    "gpu_to_gpu_links": (number(1, 64), False),
    "gpu_to_gpu_gb_s": (number(1, 100_000), False),
    "gpu_to_cpu": (one_of("nvlink", "nvlink-c2c", "pcie"), True),
    "gpu_to_cpu_links": (number(1, 64), False),
    "gpu_to_cpu_gb_s": (number(1, 100_000), False),
    "pcie_gen": (number(1, 8), False),
    "pcie_lanes": (number(1, 32), False),
    "pcie_gen_max": (number(1, 8), False),
    "pcie_lanes_max": (number(1, 32), False),
    "gpu_pairs": (pairs, False),
    "addressing": (one_of("ats", "hmm", "none"), False),
}
NETWORK = {
    "used": (one_of("rdma", "tcp"), True),
    "type": (one_of("roce", "infiniband", "ethernet"), False),
    "card": (SHORT, False),
    "gbit": (number(1, 10_000), False),
    "links": (number(1, 64), False),
}
DISK = {
    "used_for": (one_of("experts", "chats", "ngram-table"), True),
    "model": (SHORT, False),
    "size_gb": (number(1, 10_000_000), False),
    "link": (SHORT, False),
}
OTHER = {
    "machine": (number(2, 64), True),
    "vendor": (SHORT, False),
    "product": (SHORT, False),
    "gpu": (SHORT, False),
    "gpus": (number(0, 64), False),
    "vram_gb": (GB, False),
    "cpu": (SHORT, False),
    "ram_gb": (GB, False),
    "ram_type": (SHORT, False),
    "ram_mts": (number(100, 100_000), False),
    "driver": (SHORT, False),
    "legion": (commit, False),
}
MACHINE = {
    "name": (SHORT, True),
    "vendor": (SHORT, False),
    "product": (SHORT, False),
    "family": (SHORT, False),
    "machines": (number(1, 64), True),
    "gpu": (SHORT, True),
    "gpus": (number(1, 64), True),
    "gpus_used": (number(1, 64), True),
    "vram_gb": (GB, False),
    "memory": (one_of("shared", "separate"), False),
    "power_w": (number(0, 5000), False),
    "cpu": (SHORT, False),
    "sockets": (number(1, 64), False),
    "cores": (number(1, 4096), False),
    "smt": (number(1, 8), False),
    "smt_max": (number(1, 8), False),
    "numa": (SHORT, False),
    "ram_gb": (GB, False),
    "ram_type": (SHORT, False),
    "ram_mts": (number(100, 100_000), False),
    "ram_channels": (number(1, 64), False),
    "cooling": (SHORT, False),
    "extra": (SHORT, False),
    "gpu_link": (GPU_LINK, False),
    "network": (NETWORK, False),
    "disk": ([DISK], False),
    "other": ([OTHER], False),
}
SOFTWARE = {
    "legion": (commit, True),
    "distro": (SHORT, False),
    "kernel": (SHORT, False),
    "arch": (one_of("x86_64", "aarch64", "ppc64le"), True),
    "container": (flag, True),
    "virtual_machine": (flag, False),
    "driver": (SHORT, False),
    "cuda_driver": (SHORT, False),
    "cuda_build": (SHORT, False),
}
RESULT = {
    "prompts": (one_of("v1-prose", "v1-code"), True),
    "users": (number(1, 4096), True),
    "prompt": (number(1, 100_000_000), True),
    "reply": (number(2, 1_000_000), True),
    "read_tok_s": (number(0.001, 10_000_000, whole=False), True),
    "write_tok_s": (number(0.001, 1_000_000, whole=False), True),
    "first_token_s": (number(0.0001, 100_000, whole=False), True),
    "cached_tokens": (only(0, "each prompt has to be read in full"), True),
    "failed": (only(0, "leave out rows with failed requests"), True),
    "runs": (number(1, 100), True),
}
TOP = {
    "format": (one_of(*FORMATS), True),
    "title": (text(MAX_TITLE), True),
    "description": (text(MAX_DESCRIPTION, lines=True, empty=True), True),
    "date": (date, True),
    "model": (hf_name(empty=False), True),
    "model_file": (text(empty=True), True),
    "weights_link": (link, True),
    "drafter": (hf_name(empty=True), False),
    "drafter_file": (text(empty=True), False),
    "drafter_link": (link, False),
    "comparison": (comparison, False),
    "command": (command, True),
    "experts_on_gpu": (number(0, 1, whole=False), False),
    "changes_output": (options, True),
    "machine": (MACHINE, True),
    "software": (SOFTWARE, True),
    "result": ([RESULT], True),
}


def check_table(table, fields, at=""):
    """Yields what is wrong with `table`, whose fields should be `fields`."""
    if not isinstance(table, dict):
        yield f"{at.rstrip('.')}: must be a section"
        return
    for name in table:
        if name not in fields:
            yield f"{at}{name[:40]!r}: no such field"
    for name, (check, required) in fields.items():
        if name not in table:
            if required:
                yield f"{at}{name}: missing"
            continue
        value = table[name]
        if isinstance(check, dict):
            yield from check_table(value, check, f"{at}{name}.")
        elif isinstance(check, list):
            if not isinstance(value, list) or not value:
                yield f"{at}{name}: must be one or more [[{at}{name}]] sections"
                continue
            for i, item in enumerate(value, 1):
                yield from check_table(item, check[0], f"{at}{name} {i}: ")
        elif problem := check(value):
            yield f"{at}{name}: {problem}"


def check_sense(d):
    """What the fields say together; only for a file whose fields are fine."""
    m = d["machine"]
    if m["gpus_used"] > m["gpus"]:
        yield "machine.gpus_used: more than machine.gpus"
    if (m["machines"] > 1) != ("network" in m):
        yield "machine.network: belongs to more than one machine"
    others = [o["machine"] for o in m.get("other", [])]
    if any(n > m["machines"] for n in others) or len(set(others)) != len(others):
        yield f"machine.other: each machine from 2 to {m['machines']} once at most"
    if len({k for k in d if k.startswith("drafter")}) not in (0, 3):
        yield "drafter, drafter_file and drafter_link belong together"
    seen = set()
    for i, r in enumerate(d["result"], 1):
        key = (r["prompts"], r["users"], r["prompt"], r["reply"])
        if key in seen:
            yield f"result {i}: the same row twice"
        seen.add(key)
        # Reading ends with the last user's first token; the middle of three runs may shift it.
        read = r["users"] * r["prompt"] / r["first_token_s"]
        if not 0.6 < read / r["read_tok_s"] < 1.6:
            yield f"result {i}: read_tok_s and first_token_s do not fit together"


def check_file(path):
    if path.is_symlink() or not path.is_file():
        return ["must be a plain file"]
    if path.stat().st_size > MAX_BYTES:
        return ["too big"]
    try:
        data = tomllib.loads(path.read_bytes().decode("utf-8"))
    except (ValueError, RecursionError) as e:
        return [f"does not parse: {str(e)[:200]!r}"]
    if one_of(*FORMATS)(data.get("format")):
        return [f"format: this checker knows {sorted(FORMATS)}"]
    problems = list(check_table(data, TOP))
    return problems or list(check_sense(data))


def check_folder(root):
    """All problems under `root`, as (path, problem)."""
    out, files = [], 0
    for path in sorted(root.rglob("*")):
        parts = path.relative_to(root).parts
        if path.is_symlink():
            out.append((path, "links are not allowed"))
        elif path.is_dir():
            if len(parts) > 1 or not FOLDER.fullmatch(parts[0]):
                out.append((path, "expected <machine>/ in lower case letters, digits and dashes"))
        elif parts == ("README.md",):
            continue
        elif len(parts) != 2 or not FILE_NAME.fullmatch(parts[1]):
            out.append((path, "expected <machine>/<date>-<model>-<8 hex digits>.toml"))
        else:
            files += 1
            out.extend((path, p) for p in check_file(path))
    return out, files


def main(argv):
    root = Path(argv[1] if len(argv) > 1 else "benchmarks")
    if not root.is_dir():
        print(f"no folder {root}")
        return 1
    problems, files = check_folder(root)
    for path, problem in problems:
        # Names and texts come from strangers: ascii() keeps line breaks and controls out of the log.
        print(f"- {ascii(str(path))}: {ascii(problem)[1:-1]}")
    print(f"{files} files, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
