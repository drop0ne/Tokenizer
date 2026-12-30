"""Interop, canonical formatting, input limits and malformed-model checks."""
from pathlib import Path
from random import Random
from struct import pack
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zlib import crc32

ROOT = Path(__file__).resolve().parents[1]
PROGRAMS = {
    "C": [ROOT / "build/bpe-c"],
    "C++": [ROOT / "build/bpe-cpp"],
    "Python": [sys.executable, ROOT / "python/bpe_cli.py"],
}
SPACE = b" \t\n\r\v\f"
FORBIDDEN = set(SPACE)
RUNS = 0


def wire(pairs, magic=b"BPE1", count=None):
    body = magic + pack("<I", len(pairs) if count is None else count)
    body += b"".join(pack("<HH", a, b) for a, b in pairs)
    return body + pack("<I", crc32(body))


def pieces(pairs):
    table = [bytes([n]) for n in range(256)]
    for a, b in pairs:
        table.append(table[a] + table[b])
    return table


def reference(data, target, minimum):
    """Small independent integer-list oracle, only for short inputs."""
    ids, pairs, table = list(data), [], pieces([])
    while len(table) < target:
        counts = {}
        for a, b in zip(ids, ids[1:]):
            if a in FORBIDDEN or b in FORBIDDEN or len(table[a] + table[b]) > 256:
                continue
            counts[a, b] = counts.get((a, b), 0) + 1
        if not counts:
            break
        winner = min(counts, key=lambda pair: (-counts[pair], pair))
        if counts[winner] < minimum:
            break
        out = []
        for token in ids:
            if out and (out[-1], token) == winner:
                out[-1] = len(table)
            else:
                out.append(token)
        ids = out
        pairs.append(winner)
        table.append(table[winner[0]] + table[winner[1]])
    return wire(pairs), ids


def numbers(ids):
    return (" ".join(map(str, ids)) + "\n").encode("ascii")


class BpeTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "test model.bpe"

    def cli(self, lang, *args, data=b"", expected=0):
        global RUNS
        RUNS += 1
        p = subprocess.run(PROGRAMS[lang] + list(map(str, args)), input=data,
                           capture_output=True, timeout=40)
        self.assertEqual(p.returncode, expected, (lang, args, p.stderr[:400]))
        if expected:
            self.assertEqual(p.stdout, b"")
            self.assertTrue(p.stderr)
        else:
            self.assertEqual(p.stderr, b"")
        return p.stdout

    def test_every_trainer_and_reader(self):
        # The four manual merge ranks are an, ban, ana, banana.
        corpus = b"banana banana bandana\n"
        pairs = [(97, 110), (98, 256), (256, 97), (257, 258)]
        data = b"banana band\x00\xff\xf0\x9f\x8c\x8d\n"
        ids = numbers([259, 32, 257, 100, 0, 255, 240, 159, 140, 141, 10])
        vocab = b"".join(f"{i}\t{x.hex()}\n".encode() for i, x in enumerate(pieces(pairs)))
        for trainer in PROGRAMS:
            model = self.cli(trainer, "train", data=corpus)
            self.assertEqual(model, wire(pairs))
            self.path.write_bytes(model)
            for reader in PROGRAMS:
                with self.subTest(trainer=trainer, reader=reader):
                    self.assertEqual(self.cli(reader, "encode", self.path, data=data), ids)
                    self.assertEqual(self.cli(reader, "decode", self.path, data=ids), data)
                    self.assertEqual(self.cli(reader, "vocab", self.path), vocab)

    def test_reference_and_round_trip(self):
        rng = Random(27)
        examples = [
            (b"", 65536, 1), (b"x", 300, 1), (b"aaaaa", 257, 4),
            (b"babaabab", 266, 1), (b"ab" * 270, 65536, 1),
            (b"xy" * 4, 256, 1), (b"xyz", 65536, 2147483647),
            (SPACE * 4, 512, 1), (bytes(range(256)) * 2, 273, 2),
            ("Αθήνα 東京 🌍 café e\u0301\n".encode() * 3, 512, 2),
            (bytes(rng.choices(b"ab\xff\x00 cdefg\t", k=377)), 300, 2),
        ]
        for index, (data, size, minimum) in enumerate(examples):
            expected, ids = reference(data, size, minimum)
            for lang in PROGRAMS:
                with self.subTest(lang=lang, case=index):
                    model = self.cli(lang, "train", size, minimum, data=data)
                    self.assertEqual(model, expected)
                    self.path.write_bytes(model)
                    encoded = self.cli(lang, "encode", self.path, data=data)
                    self.assertEqual(encoded, numbers(ids))
                    self.assertEqual(self.cli(lang, "decode", self.path, data=encoded), data)

    def test_damaged_and_inconsistent_models(self):
        base = wire([(97, 98)])
        damaged = bytearray(base)
        damaged[8] ^= 1
        # Recompute checksums on structural errors to exercise the model loader.
        too_wide = [(97, 97)] + [(i, i) for i in range(256, 264)]
        cases = [
            b"", base[:-1], base + b"!", damaged, wire([], b"BPE2"), wire([], count=1),
            wire([], count=2**32 - 1), wire([(256, 97)]), wire([(97, 257)]),
            wire([(0, 0), (0, 0)]), wire([(32, 65)]), wire([(65, 13)]),
            wire(too_wide), bytes(261133),
        ]
        for i, bad in enumerate(cases):
            self.path.write_bytes(bad)
            for lang in PROGRAMS:
                with self.subTest(lang=lang, case=i):
                    self.cli(lang, "encode", self.path, data=b"test", expected=2)

    def test_arguments_and_tokens(self):
        self.path.write_bytes(wire([]))
        for lang in PROGRAMS:
            self.assertIn(b"train", self.cli(lang, "--help"))
            for args in [(), ("train", 255), ("train", 65537), ("train", 400, 0),
                         ("train", 400, 2147483648), ("train", "000256"),
                         ("train", 512, 2, 1), ("train", "+256"), ("unknown", self.path)]:
                self.cli(lang, *args, expected=2)
            self.cli(lang, "encode", str(self.path) + ".missing", expected=1)
            for bad in [b"0 256", b"65536", b"01", b"-1", b"+1", b"1.0", b"2\x00",
                        b"1 \xff", b"9" * 10000, "１２".encode()]:
                self.cli(lang, "decode", self.path, data=bad, expected=2)
            self.assertEqual(self.cli(lang, "decode", self.path, data=SPACE + b"0 255\t"),
                             b"\0\xff")

    def test_resource_limits(self):
        chain = [(97, 97)] + [(i, i) for i in range(256, 263)]
        for lang in PROGRAMS:
            self.cli(lang, "train", 256, data=bytes(1048577), expected=2)
            self.path.write_bytes(wire(chain))
            self.cli(lang, "encode", self.path, data=bytes(4194305), expected=2)
            self.cli(lang, "decode", self.path, data=b"263 " * 65537, expected=2)
            # No matching pair. Budget charged on every attempted rank.
            self.path.write_bytes(wire([(97, n) for n in range(40, 65)]))
            self.cli(lang, "encode", self.path, data=b"x" * 4194304, expected=2)

    def test_largest_model_and_deepest_piece(self):
        available = [i for i in range(256) if i not in SPACE]
        pairs = [(a, b) for a in available for b in available]
        pairs.extend((256, n) for n in range(256, 65536 - len(pairs)))
        top = pieces(pairs)[-1]
        self.path.write_bytes(wire(pairs))
        for lang in PROGRAMS:
            self.assertEqual(self.cli(lang, "decode", self.path, data=b"65535"), top)
        self.path.write_bytes(wire([(97, 97)] + [(i, 97) for i in range(256, 510)]))
        for lang in PROGRAMS:
            self.assertEqual(self.cli(lang, "decode", self.path, data=b"510"), b"a" * 256)


if __name__ == "__main__":
    suite = unittest.main(verbosity=2, exit=False)
    print(f"BPE CLI invocations: {RUNS}")
    sys.exit(not suite.result.wasSuccessful())
