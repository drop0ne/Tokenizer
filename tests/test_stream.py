"""Offline streaming equivalence, nonseekable readers and failure cases."""
import io
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from test_bpe import PROGRAMS, ROOT, reference

sys.path.insert(0, str(ROOT / "python"))
import bpe


class ShortReads:
    """Deliberately offers neither seek nor a full read."""
    def __init__(self, data, chunk=3):
        self.file = io.BytesIO(data)
        self.chunk = chunk

    def read(self, size):
        if size < 1 or size > 65536:
            raise AssertionError("invalid read size")
        return self.file.read(min(self.chunk, size))


class StreamTests(unittest.TestCase):
    def run_cmd(self, lang, args, data, code=0):
        p = subprocess.run(PROGRAMS[lang] + list(map(str, args)), input=data,
                           capture_output=True, timeout=40)
        self.assertEqual(p.returncode, code, (lang, args, p.stderr[:400]))
        if code:
            self.assertEqual(p.stdout, b"")
            self.assertTrue(p.stderr)
        else:
            self.assertFalse(p.stderr)
        return p.stdout

    def test_integer_oracle(self):
        rng = random.Random(112)
        cases = [(b"", 512, 2), (b"a", 65536, 1), (b"aaa", 260, 2),
                 (b"aaaaa", 257, 4), (b"\0\1" * 50, 258, 1),
                 (b"a b\rc\nd\te\ff\v" * 8, 320, 1),
                 (b"x" * 520, 65536, 1), (bytes(range(256)), 256, 1)]
        for _ in range(6):
            cases.append((bytes(rng.choices(b"abc\xff\x00abc def", k=500)), 275, 2))
        for i, (data, target, freq) in enumerate(cases):
            wanted = reference(data, target, freq)[0]
            for lang in PROGRAMS:
                with self.subTest(case=i, lang=lang):
                    self.assertEqual(self.run_cmd(lang, ["train-stream", target, freq], data), wanted)

    def test_block_edges_and_interop(self):
        for n in (4096, 8192, 65536):
            # Most frequent pair crosses native and Python block boundaries.
            data = (b" " * (n - 1) + b"xy") * 2 + b"xy" + b"z" * (n + 1)
            want = bpe.Model.train(data, 272, 1).dump()
            for lang in PROGRAMS:
                with self.subTest(n=n, lang=lang):
                    self.assertEqual(self.run_cmd(lang, ["train-stream", 272, 1], data), want)
        sample = "café 🌎 新しい known".encode() + b"\0\xff"
        with tempfile.TemporaryDirectory() as root:
            model = root + "/stream model.bpe"
            for trainer in PROGRAMS:
                wire = self.run_cmd(trainer, ["train-stream"], sample * 100)
                with open(model, "wb") as f:
                    f.write(wire)
                ids = self.run_cmd(trainer, ["encode", model], sample)
                for reader in PROGRAMS:
                    self.assertEqual(self.run_cmd(reader, ["decode", model], ids), sample)

    def test_beyond_old_cap(self):
        for lang in PROGRAMS:
            data = b" " * 1048576 + b"xyxyxy"
            want = bpe.Model([(120, 121)]).dump()
            self.assertEqual(self.run_cmd(lang, ["train-stream", 257, 2], data), want)

    def test_no_partial_models(self):
        for lang in PROGRAMS:
            for args in ([255], [65537], ["+300"], [280, 0], [300, 2, 1]):
                self.run_cmd(lang, ["train-stream", *args], b"abc", 2)

    def test_irregular_chunks(self):
        rng = random.Random(18)
        for i in range(60):
            data = bytes(rng.choices(b"abca\x00\xff\tyzx", k=100 + i))
            src = ShortReads(data, 1 + i % 11)
            old = bpe.Model.train(data, 285, 1)
            self.assertEqual(old, bpe.Model.train_stream(src, 285, 1, len(data)))
            self.assertFalse(src.file.closed)

    def test_api_bounds(self):
        for opt in (dict(max_pairs=0), dict(max_pairs=1048577),
                    dict(max_bytes=-1), dict(max_bytes=2**64), dict(vocab=255)):
            with self.assertRaises(ValueError):
                bpe.Model.train_stream(ShortReads(b"abc"), **opt)
        with self.assertRaises(TypeError):
            bpe.Model.train_stream(io.StringIO("not binary"))
        for target in (256, 257, 512):
            with self.assertRaises(bpe.LimitError):
                bpe.Model.train_stream(ShortReads(b"abcd"), target, max_bytes=3)
        with self.assertRaises(bpe.LimitError):
            bpe.Model.train_stream(ShortReads(b"abc"), max_pairs=1)
        self.assertEqual(len(bpe.Model.train_stream(ShortReads(b"abab"), max_pairs=2)), 257)

    def test_io_failures(self):
        class Broken(ShortReads):
            def read(self, n):
                if self.file.tell():
                    raise OSError("interrupted input")
                return super().read(n)

        class ShortWrite(io.BytesIO):
            def write(self, data):
                return len(data) - 1

        class Truncated(io.BytesIO):
            def read(self, n):
                return b""

        with self.assertRaises(OSError):
            bpe.Model.train_stream(Broken(b"abcabc"))
        for stub in (ShortWrite, Truncated):
            with patch.object(bpe, "TemporaryFile", stub), self.assertRaises(OSError):
                bpe.Model.train_stream(ShortReads(b"abcabc"))
        with patch.object(bpe, "TemporaryFile", side_effect=OSError), self.assertRaises(OSError):
            bpe.Model.train_stream(ShortReads(b"abcabc"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
