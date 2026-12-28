#!/usr/bin/env python3
"""Tests of scripts/determinism.py: python3 tests/determinism_test.py"""

import contextlib
import io
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.dont_write_bytecode = True
import determinism as d  # noqa: E402


def reply(text="ab", logprobs=None):
    asked = logprobs is not None
    return {"step": "chat1", "text": text, "completion_tokens": 2, "logprobs": logprobs, "logprobs_asked": asked}


ONE, TWO = ["a", -0.1, -0.1], ["b", -0.2, -0.2]


class Compare(unittest.TestCase):
    def compare(self, a, b):
        """The exit status and the output for runs of one reply each."""
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / n for n in ("a.json", "b.json")]
            for path, r in zip(paths, (a, b)):
                path.write_text(json.dumps([r]))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                status = d.compare(paths)
            return status, out.getvalue()

    def test_the_same(self):
        for lps in (None, [ONE, TWO]):
            status, out = self.compare(reply(logprobs=lps), reply(logprobs=lps))
            self.assertEqual(status, 0, out)
            self.assertNotIn("missing", out)

    def test_missing_logprobs_fail(self):
        full = [ONE, TWO]
        for a, b in (([], []), (full, []), ([], full), (full, None), (full, [ONE])):
            status, out = self.compare(reply(logprobs=a), reply(logprobs=b))
            self.assertEqual(status, 1, (a, b))
            self.assertIn("logprobs missing", out)

    def test_old_files_without_logprobs_compare(self):
        old = reply(logprobs=[])
        del old["logprobs_asked"]
        for a, b in ((old, old), (old, reply()), (reply(), old)):
            status, out = self.compare(a, b)
            self.assertEqual(status, 0, out)
            self.assertIn("an old file", out)
        self.assertEqual(self.compare(old, reply(logprobs=[ONE, TWO]))[0], 1)

    def test_another_text_fails(self):
        status, out = self.compare(reply(), reply("ac"))
        self.assertEqual((status, "@1" in out), (1, True))


class Server(BaseHTTPRequestHandler):
    """Streams two tokens; their logprobs only with thinking off, as for a reasoning model."""

    silent = False

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        off = body.get("chat_template_kwargs") == {"enable_thinking": False}
        self.send_response(200)
        self.end_headers()
        for t in "ab":
            lp = {"token": t, "logprob": -0.5, "top_logprobs": [{"logprob": -0.5}]}
            given = body.get("logprobs") and off and not self.silent
            choice = {
                "delta": {"content" if off else "reasoning_content": t},
                "logprobs": {"content": [lp]} if given else None,
            }
            self.wfile.write(b"data: %s\n\n" % json.dumps({"choices": [choice]}).encode())
        usage = {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}
        self.wfile.write(b"data: %s\n\ndata: [DONE]\n\n" % json.dumps(usage).encode())

    def log_message(self, *_):
        pass


class Run(unittest.TestCase):
    def go(self, *flags, silent=False):
        """The exit status and the saved replies of `run` against [`Server`]."""
        handler = type("Handler", (Server,), {"silent": silent})
        server = HTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.json"
            url = "http://127.0.0.1:%d" % server.server_port
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                status = d.run([url, str(out), *flags, "long:30:2"])
            return status, json.loads(out.read_text())

    def test_logprobs_are_saved(self):
        status, runs = self.go("--logprobs")
        self.assertEqual((status, runs[0]["logprobs"]), (0, [["a", -0.5, -0.5], ["b", -0.5, -0.5]]))

    def test_a_reply_without_them_fails(self):
        status, runs = self.go("--logprobs", silent=True)
        self.assertEqual((status, runs[0]["logprobs"]), (1, []))

    def test_none_asked_for(self):
        status, runs = self.go()
        self.assertEqual((status, runs[0]["logprobs"], runs[0]["text"]), (0, None, "ab"))


if __name__ == "__main__":
    unittest.main()
