"""Run after building the C and C++ programs. No third-party packages needed."""

import json
from pathlib import Path
import random
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
PROGRAMS = {
    "C": [str(ROOT / "build" / "tokenizer-c")],
    "C++": [str(ROOT / "build" / "tokenizer-cpp")],
    "Python": [sys.executable, str(ROOT / "python" / "tokenizer.py")],
}

# Joining each row's pieces gives the input. The boundaries below are the
# expected splits, independently specified rather than copied from a program.
CASES = {
    "empty": [],
    "whitespace": [("space", "\t\n\v\f\r \u0085\u00a0\u2003\u2028\u2029\u3000")],
    "sentence": [
        ("word", "Hello"), ("punct", ","), ("space", " "), ("word", "world"),
        ("punct", "!"), ("space", "\r\n"), ("number", "42"), ("punct", "."),
    ],
    "identifiers": [
        ("word", "_v2_"), ("space", " "), ("word", "abc٣"), ("space", " "),
        ("number", "3"), ("word", "D"), ("space", " "), ("word", "_"),
    ],
    "apostrophes": [
        ("word", "O'Neil"), ("space", " "), ("word", "l’amitié"),
        ("space", " "), ("word", "e\u0301's"),
    ],
    "quote boundaries": [
        ("punct", "'"), ("word", "a"), ("punct", "'"), ("punct", "'"),
        ("word", "b2"), ("punct", "’"), ("word", "c_"), ("punct", "'"),
        ("word", "d"), ("punct", "'"), ("number", "2"), ("punct", "’"),
    ],
    "decimal boundaries": [
        ("punct", "."), ("number", "3.14"), ("punct", "."), ("number", "15"),
        ("punct", "."), ("punct", "."), ("number", "٠١.٢"), ("punct", ","),
        ("number", "000"), ("punct", "."),
    ],
    "scripts": [
        ("word", "Привет"), ("space", "\u00a0"), ("word", "你好"),
        ("punct", "。"), ("word", "नमस्ते"), ("space", " "), ("word", "𐐀x"),
    ],
    "marks": [
        ("other", "\u0301"), ("word", "a\u0308"), ("space", " "),
        ("number", "8"), ("other", "\u0308"),
    ],
    "emoji": [
        ("symbol", "👩"), ("other", "\u200d"), ("symbol", "💻"),
        ("symbol", "❤"), ("other", "\ufe0f"),
    ],
    "operators": [
        ("word", "x"), ("symbol", "+"), ("number", "3"), ("symbol", "="),
        ("symbol", "$"), ("number", "9"), ("punct", "%"), ("punct", "-"),
    ],
    "JSON escaping": [
        ("punct", '"'), ("punct", "\\"), ("other", "\x00"), ("other", "\b"),
        ("other", "\x1f"), ("word", "end"), ("space", "\n"),
    ],
    "scalar limits": [
        ("other", "\ufeff"), ("other", "\ue000"), ("other", "\U0010ffff"),
        ("word", "z"),
    ],
    "long input": [("word", "a" * 16383 + "é"), ("space", " "), ("number", "9")],
}

INVALID = {
    "bad first byte": b"\xff",
    "stray continuation": b"\x80",
    "overlong two": b"\xc0\xaf",
    "overlong three": b"\xe0\x80\x80",
    "overlong four": b"\xf0\x8f\xbf\xbf",
    "surrogate": b"\xed\xa0\x80",
    "above maximum": b"\xf4\x90\x80\x80",
    "bad continuation": b"\xe2(\xa1",
    "truncated two": b"\xc2",
    "truncated three": b"\xe2\x82",
    "truncated four": b"\xf0\x9f\x92",
}


def run_cli(program, data, *args):
    return subprocess.run(PROGRAMS[program] + list(args), input=data,
                          capture_output=True, timeout=15)


class TokenizerTests(unittest.TestCase):
    def read_tokens(self, program, data, keep):
        result = run_cli(program, data, *(["--keep-space"] if keep else []))
        self.assertEqual(result.returncode, 0, result.stderr)
        # Only a literal LF ends a JSON record, never a Unicode line separator.
        lines = result.stdout.split(b"\n")
        self.assertEqual(lines.pop(), b"", "missing final newline")
        tokens = [json.loads(line.decode("utf-8")) for line in lines]
        for line, token in zip(lines, tokens):
            compact = json.dumps(token, ensure_ascii=False, separators=(",", ":"))
            self.assertEqual(line, compact.encode("utf-8"))
        return tokens

    def test_examples(self):
        for name, pieces in CASES.items():
            data = bytearray()
            expected = []
            for kind, text in pieces:
                start = len(data)
                data.extend(text.encode("utf-8"))
                expected.append(dict(kind=kind, start=start, end=len(data), text=text))
            for keep in (False, True):
                wanted = [t for t in expected if keep or t["kind"] != "space"]
                for program in PROGRAMS:
                    with self.subTest(case=name, program=program, keep=keep):
                        self.assertEqual(self.read_tokens(program, bytes(data), keep), wanted)

    def test_invalid_utf8(self):
        # The offset counts bytes. No earlier token may leak to stdout.
        prefix = "café 🧪\x00 ".encode("utf-8")
        for name, bad in INVALID.items():
            first = b"" if name == "bad first byte" else prefix
            error = f"invalid UTF-8 at byte {len(first)}\n".encode("ascii")
            for program in PROGRAMS:
                with self.subTest(case=name, program=program):
                    result = run_cli(program, first + bad)
                    self.assertEqual(result.returncode, 2)
                    self.assertEqual(result.stdout, b"")
                    self.assertEqual(result.stderr, error)

    def test_arguments(self):
        for program in PROGRAMS:
            with self.subTest(program=program):
                self.assertEqual(run_cli(program, b"", "--help").returncode, 0)
                self.assertEqual(run_cli(program, b"", "--unknown").returncode, 2)

    def test_round_trip_and_parity(self):
        rng = random.Random(150)
        alphabet = "aZ_é中𐐀\u030112٣.'’+-?!👋\x00\t \r\n\u2028"
        data = bytes(range(128)) + "".join(rng.choices(alphabet, k=2048)).encode("utf-8")
        reference = None
        for program in PROGRAMS:
            with self.subTest(program=program):
                tokens = self.read_tokens(program, data, True)
                offset = 0
                for t in tokens:
                    self.assertEqual(t["start"], offset)
                    self.assertGreater(t["end"], offset)
                    self.assertEqual(data[offset:t["end"]], t["text"].encode("utf-8"))
                    offset = t["end"]
                self.assertEqual(offset, len(data))
                if reference is None:
                    reference = tokens
                self.assertEqual(tokens, reference)


if __name__ == "__main__":
    unittest.main(verbosity=2)
