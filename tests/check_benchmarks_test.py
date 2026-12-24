#!/usr/bin/env python3
"""Tests of scripts/check_benchmarks.py: python3 tests/check_benchmarks_test.py"""

import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.dont_write_bytecode = True
import check_benchmarks as cb  # noqa: E402

EXAMPLES = REPO / "tests/data/benchmarks"
TWO = next((EXAMPLES / "2x-gb10").glob("*.toml"))


class Checker(unittest.TestCase):
    def problems(self, old="", new="", name=TWO.name, folder="2x-gb10"):
        """What the checker says about the two-machine example with `old` replaced by `new`."""
        text = TWO.read_text()
        self.assertIn(old, text)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / folder / name
            path.parent.mkdir(parents=True)
            path.write_text(text.replace(old, new, 1) if old else text)
            return " | ".join(p for _, p in cb.check_folder(Path(tmp))[0])

    def test_the_examples_are_fine(self):
        problems, files = cb.check_folder(EXAMPLES)
        self.assertEqual((problems, files), ([], 3))

    def test_unknown_and_missing_fields(self):
        self.assertIn("no such field", self.problems("format = 1", 'format = 1\nsubmitted_by = "x"'))
        self.assertIn("software.legion: missing", self.problems('legion = "a49f607b"\n'))
        self.assertIn("format", self.problems("format = 1", "format = 2"))
        self.assertIn("weights_link: missing", self.problems("weights_link", "#"))

    def test_private_texts(self):
        for bad in (
            "/home/john/x",
            "~/x",
            "a/b/c",
            "10.0.0.1",
            "10.0.0.1:80",
            "fe80::1",
            "02:00:5e:10:00:01",
            "john@example.org",
            "http://box",
            "hf_abcdefghijkl",
            "0123456789abcdef0123456789abcdef",
            "550e8400-e29b-41d4-a716-446655440000",
        ):
            with self.subTest(bad):
                self.assertIn("looks like", self.problems('"AI TOP ATOM"', f'"{bad}"'))
                self.assertIn("looks like", self.problems("An example", f"See {bad} for"))
                self.assertIn("looks like", self.problems("--device cuda", f"--x {bad}"))

    def test_commands(self):
        for bad in (
            "--api-key x",
            "--host x",
            "--host=x",
            "--port 80",
            "--admin-key x",
            "--tls-cert x",
            "--registry-api x",
        ):
            self.assertIn("must not have", self.problems("--device cuda", bad))
        self.assertIn("legion serve", self.problems("legion serve", "rm -rf"))
        self.assertEqual("", self.problems("--device cuda", "--device cuda --host-experts"))

    def test_a_command_is_one_plain_legion_serve(self):
        for good in (
            "legion serve",
            "legion serve --max-seqs 4",
            'legion serve --tp-peers "<rank0>,<rank1>" --x "<file>:0.5"',
            "legion serve --x \"it's\"",
        ):
            self.assertIsNone(cb.command(good), good)
        for bad in (
            "legion",
            "legion  serve",
            "legion server",
            "legion serve-x",
            " legion serve",
            "sudo legion serve",
            "legion serve\n--x",
            "legion serve\t--x",
            "legion serve \u00a0--x",
            'legion serve "--x',
            "legion serve '--x",
            "legion serve <file>",
            'legion serve "<other>"',
            'legion serve "<rank>"',
            'legion serve "<file"',
            "legion serve '<file>'",
        ):
            self.assertIsNotNone(cb.command(bad), bad)
        for c in ";|&$`<>()\\!{}#":
            for quote in ("", '"', "'"):
                self.assertIsNotNone(cb.command(f"legion serve --x {quote}a{c}b{quote}"), c)

    def test_invisible_characters(self):
        for bad in ("200b", "202e", "2028", "2029", "e000", "00ad", "feff", "0085"):
            with self.subTest(bad):
                self.assertIn("looks like", self.problems("Made up: Q", f"Made\\u{bad} up: Q"))
                self.assertIn("looks like", self.problems("An example", f"An\\u{bad} example"))
                self.assertIn("looks like", self.problems("AI TOP ATOM", f"AI\\u{bad} TOP"))
                self.assertIn("command", self.problems("--device cuda", f"--device\\u{bad} cuda"))
        self.assertEqual("", self.problems("An example", "Ein schönes Beispiel, 2×"))

    def test_other_machines(self):
        self.assertIn("must be 2", self.problems("machine = 2", "machine = 1"))
        self.assertIn("machine.other", self.problems("machine = 2", "machine = 3"))
        twice = "[[machine.other]]\nmachine = 2\n\n[[machine.other]]\nmachine = 2"
        self.assertIn("machine.other", self.problems("[[machine.other]]\nmachine = 2", twice))

    def test_true_is_no_number(self):
        for field in ("format = 1", "machines = 2", "gpus = 1\n", "users = 1\n", "runs = 3"):
            name = field.split(" = ")[0]
            end = "\n" if field.endswith("\n") else ""
            self.assertIn(name, self.problems(field, f"{name} = true{end}"), name)
        self.assertIn("format", self.problems("format = 1", "format = 1.0"))
        self.assertIn("format", self.problems("format = 1", "format = [1]"))
        self.assertIn("read_tok_s", self.problems("read_tok_s = 4800", "read_tok_s = true"))
        self.assertIn("experts_on_gpu", self.problems("experts_on_gpu = 1.0", "experts_on_gpu = true"))
        self.assertIn("gpu_pairs", self.problems('addressing = "ats"', "gpu_pairs = [[false, true]]"))
        self.assertIn("users", self.problems("users = 1\n", "users = 0x" + "f" * 9000 + "\n"))

    def test_a_virtual_machine_may_be_named(self):
        more = "container = false\nvirtual_machine = "
        self.assertEqual("", self.problems("container = false", more + "true"))
        self.assertIn("virtual_machine", self.problems("container = false", more + "1"))
        option = 'changes_output = ["--hc-fp8-mma=5"]'
        self.assertEqual("", self.problems('changes_output = ["--dense-fp8"]', option))

    def test_a_gpu_is_needed(self):
        self.assertIn("machine.gpu: missing", self.problems('gpu = "NVIDIA GB10"\n'))
        self.assertIn("machine.gpus:", self.problems("gpus = 1\n", "gpus = 0\n"))

    def test_title_and_description(self):
        self.assertIn("title", self.problems("Made up: Qwen", "x" * 80 + "Qwen"))
        self.assertIn("title", self.problems("Made up: Qwen", "two\\nlines"))
        self.assertIn("description", self.problems("An example", "x" * 1000))
        self.assertIn("control", self.problems("An example", "\\u001b[31m"))

    def test_links(self):
        good = "https://huggingface.co/nvidia/"
        for bad in (
            "https://huggingface.co.example.org/nvidia/",
            "https://x@huggingface.co/nvidia/",
            "http://huggingface.co/nvidia/",
            "https://huggingface.co/nvidia/?a=",
            "https://huggingface.co/" + "a" * 300,
            "https://huggingface.co//nvidia/",
            "https://huggingface.co/../nvidia/",
            "https://huggingface.co/nvidia/./",
        ):
            self.assertIn("weights_link", self.problems(good, bad), bad)
        hf = "https://huggingface.co"
        for bad in (f"{hf}/a", f"{hf}/a/", f"{hf}/a/b/", f"{hf}/a//b", f"{hf}/a/..", f"{hf}/"):
            self.assertIsNotNone(cb.link(bad), bad)
        self.assertIsNone(cb.link(f"{hf}/a/b"))

    def test_comparison(self):
        blob = "https://github.com/eelgaev/Legion/blob"
        for good in (f"{blob}/main/docs/bench.md", f"{blob}/a49f607b/docs/run/gone.md"):
            self.assertIsNone(cb.comparison(good), good)
        for bad in (
            "",
            "docs/bench.md",
            1,
            f"{blob}/main/docs/gone.md",
            f"{blob}/main.md",
            f"{blob}/main/build.rs",
            f"{blob}/main/docs/bench.md?plain=1",
            f"{blob}/main/docs/bench.md#two-machines",
            f"{blob}/main/docs/../README.md",
            f"{blob}/main//README.md",
            "https://github.com/other/Legion/blob/main/README.md",
            "https://github.com.example.org/eelgaev/Legion/blob/main/README.md",
        ):
            self.assertIsNotNone(cb.comparison(bad), bad)
        line = f'comparison = "{blob}/main/docs/bench.md"\nchanges_output'
        self.assertEqual("", self.problems("changes_output", line))

    def test_only_legion(self):
        self.assertIn("legion serve", self.problems("legion serve", "vllm serve"))
        self.assertIn("no such field", self.problems("format = 1", 'format = 1\nengine = "vllm"'))
        for bad in ("vLLM 0.33", "unknown", "b12062"):
            self.assertIn("software.legion", self.problems('"a49f607b"', f'"{bad}"'))

    def test_numbers(self):
        self.assertIn("cached_tokens", self.problems("cached_tokens = 0", "cached_tokens = 64"))
        self.assertIn("failed", self.problems("failed = 0", "failed = 1"))
        self.assertIn("failed", self.problems("failed = 0", "failed = false"))
        self.assertIn("users", self.problems("users = 1\n", "users = 0\n"))
        self.assertIn("read_tok_s", self.problems("read_tok_s = 4800", "read_tok_s = inf"))
        self.assertIn("read_tok_s", self.problems("read_tok_s = 4800", "read_tok_s = nan"))
        self.assertIn("fit together", self.problems("read_tok_s = 4800", "read_tok_s = 48000"))
        self.assertIn("date", self.problems("date = 2026-12-24", 'date = "2026-12-24"'))
        self.assertIn("date", self.problems("date = 2026-12-24", "date = 2999-12-24"))

    def test_places_and_names(self):
        self.assertEqual(self.problems(), "")
        self.assertIn("expected", self.problems(name="result.toml"))
        self.assertIn("expected", self.problems(name=TWO.name.replace(".toml", ".sh")))
        self.assertIn("expected", self.problems(folder="My Machine"))
        self.assertIn("expected", self.problems(folder="a/b"))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "x"
            folder.mkdir()
            (folder / TWO.name).symlink_to(TWO)
            self.assertIn("links", cb.check_folder(Path(tmp))[0][0][1])

    def test_a_broken_file(self):
        self.assertIn("does not parse", self.problems("format = 1", "format ="))


if __name__ == "__main__":
    unittest.main()
