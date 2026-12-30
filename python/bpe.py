"""Standalone, lossless byte-pair encoding. Pass UTF-8 bytes for text.

    model = Model.train(b"lower lower lowest", vocab=320)
    assert Model.load(model.dump()).decode(model.encode(b"lower")) == b"lower"

IDs 0..255 represent individual bytes. Every further ID joins two older IDs.
Only the six ASCII whitespace bytes are hard boundaries.
"""

from array import array
from collections import Counter
from collections.abc import Iterable
from contextlib import ExitStack
from dataclasses import dataclass
from tempfile import TemporaryFile
from struct import Struct
from zlib import crc32

MAX_VOCAB = 65536
MAX_TRAIN = 1 << 20
MAX_ENCODE = MAX_IDS = 4 << 20
MAX_OUTPUT = 16 << 20
MAX_WORK = 100_000_000
MAX_PIECE = 256
_HEADER, _PAIR, _CRC = Struct("<4sI"), Struct("<HH"), Struct("<I")
MAX_MODEL = _HEADER.size + (MAX_VOCAB - 256) * _PAIR.size + _CRC.size
_SPACE = frozenset(b" \t\n\r\v\f")
_BYTES = tuple(bytes([n]) for n in range(256))


class LimitError(ValueError):
    """A call exceeded a configured resource budget."""


def _check_data(data, limit):
    if not isinstance(data, bytes):
        raise TypeError("expected bytes")
    if len(data) > limit:
        raise LimitError(f"input exceeds {limit} bytes")


def _charge(work, size):
    work += size - 1
    if work > MAX_WORK:
        raise LimitError("pair scan budget exceeded")
    return work


def _allowed(left, right, pieces):
    return (left not in _SPACE and right not in _SPACE
            and len(pieces[left]) + len(pieces[right]) <= MAX_PIECE)


def _best_pair(stream, pieces, minimum):
    # zip counts overlaps. Numeric ID order breaks ties independently of
    # dictionary order, including when a pair occurs more than once in a run.
    counts = Counter(zip(stream, stream[1:]))
    best = None
    for (a, b), count in counts.items():
        if count < minimum:
            continue
        pair = ord(a), ord(b)
        if count == minimum and best is not None and pair >= best:
            continue
        if _allowed(pair[0], pair[1], pieces):
            best, minimum = pair, count
    return best


def _raw_blocks(source, limit):
    total = 0
    while True:
        request = min(65536, limit - total + 1)
        data = source.read(request)
        if not isinstance(data, bytes):
            raise TypeError("expected a blocking binary reader")
        if not data:
            return
        if len(data) > request:
            raise ValueError("source exceeded requested read size")
        total += len(data)
        if total > limit:
            raise LimitError("stream byte limit exceeded")
        # One Python character per token ID, independent of text encoding.
        yield data.decode("latin1")


def _merged_blocks(spool, pair, token, expected):
    spool.seek(0)
    old = chr(pair[0]) + chr(pair[1])
    new = chr(token)
    carry = ""
    while True:
        buf = spool.read(131072)
        if not buf:
            break
        values = array("H")
        if len(buf) % values.itemsize:
            raise OSError("misaligned scratch data")
        values.frombytes(buf)
        expected -= len(values)
        if expected < 0 or max(values) >= token:
            raise OSError("invalid BPE scratch stream")
        block = (carry + "".join(map(chr, values))).replace(old, new)
        # Only an unmatched left ID can match the next block. Keeping it
        # after replacement handles odd overlapping runs such as aaaaa.
        carry = ""
        if block.endswith(old[0]):
            carry, block = old[0], block[:-1]
        if block:
            yield block
    if expected:
        raise OSError('truncated BPE scratch stream')
    if carry:
        yield carry


def _scan(blocks, pieces, minimum, max_pairs, target):
    counts = {}
    tail = ""
    length = 0
    if target is not None:
        target.seek(0)
        target.truncate()
    for block in blocks:
        length += len(block)
        if target is not None:
            payload = array("H", map(ord, block)).tobytes()
            if target.write(payload) != len(payload):
                raise OSError("short BPE scratch write")
        # Count overlaps exactly. At most one local block of pairs is held
        # in addition to the bounded global table.
        joined = tail + block
        tail = joined[-1:]
        for (x, y), freq in Counter(zip(joined, joined[1:])).items():
            pair = ord(x), ord(y)
            if not _allowed(*pair, pieces):
                continue
            if pair not in counts and len(counts) == max_pairs:
                raise LimitError("too many distinct eligible pairs")
            counts[pair] = counts.get(pair, 0) + freq
    if target is not None:
        target.flush()
    if counts:
        winner = min(counts, key=lambda p: (-counts[p], p))
        if counts[winner] >= minimum:
            return winner, length
    return None, length


@dataclass(frozen=True, repr=False)
class Model:
    """Immutable ranked merge table with precomputed, bounded byte pieces."""

    _merges: tuple[tuple[int, int], ...]
    _pieces: tuple[bytes, ...]

    def __init__(self, merges: Iterable[tuple[int, int]] = ()):
        pieces = list(_BYTES)
        ranks = {}  # Insertion order preserves merge rank and detects repeats.
        for left, right in merges:
            if len(pieces) >= MAX_VOCAB:
                raise ValueError("too many merges")
            if type(left) is not int or type(right) is not int:
                raise TypeError("merge IDs must be integers")
            if not (0 <= left < len(pieces) and 0 <= right < len(pieces)):
                raise ValueError("merge references an unavailable ID")
            if (left, right) in ranks or not _allowed(left, right, pieces):
                raise ValueError("duplicate or forbidden merge")
            ranks[left, right] = None
            pieces.append(pieces[left] + pieces[right])
        object.__setattr__(self, "_merges", tuple(ranks))
        object.__setattr__(self, "_pieces", tuple(pieces))

    def __len__(self) -> int:
        return len(self._pieces)

    @classmethod
    def train(cls, data: bytes, vocab: int = 512, min_freq: int = 2) -> "Model":
        """Learn at most vocab - 256 merges, stopping if no pair qualifies."""
        _check_data(data, MAX_TRAIN)
        if type(vocab) is not int or type(min_freq) is not int:
            raise TypeError("vocab and min_freq must be integers")
        if not 256 <= vocab <= MAX_VOCAB or not 1 <= min_freq <= 2_147_483_647:
            raise ValueError("vocab or min_freq out of range")
        # One internal character per ID, not per input text character.
        # str.replace performs a left-to-right nonoverlapping pass in C.
        stream = data.decode("latin1")
        pieces = list(_BYTES)
        merges = []
        work = 0
        while len(pieces) < vocab and len(stream) >= 2:
            work = _charge(work, len(stream))
            pair = _best_pair(stream, pieces, min_freq)
            if pair is None:
                break
            left, right = pair
            stream = stream.replace(chr(left) + chr(right), chr(len(pieces)))
            merges.append(pair)
            pieces.append(pieces[left] + pieces[right])
        return cls(merges)

    @classmethod
    def train_stream(cls, source, vocab: int = 512, min_freq: int = 2,
                     max_bytes: int = 0, max_pairs: int = 262144) -> "Model":
        """Train exact BPE from a binary reader without seeking the input.

        max_bytes=0 permits up to UINT64_MAX bytes. Two local temporary files
        hold consecutive ID sequences. The caller retains the input stream.
        """
        if not callable(getattr(source, "read", None)):
            raise TypeError("expected a binary reader")
        if any(type(v) is not int for v in (vocab, min_freq, max_bytes, max_pairs)):
            raise TypeError("training options must be integers")
        if not 256 <= vocab <= MAX_VOCAB or not 1 <= min_freq <= 2_147_483_647:
            raise ValueError("vocab or min_freq out of range")
        if not 0 <= max_bytes < 2**64 or not 1 <= max_pairs <= 1048576:
            raise ValueError("max_bytes or max_pairs out of range")

        blocks = _raw_blocks(source, max_bytes or 2**64 - 1)
        if vocab == 256:
            for _ in blocks:
                pass
            return cls()
        pieces = list(_BYTES)
        merges = []
        with ExitStack() as files:
            current = files.enter_context(TemporaryFile()) if vocab > 257 else None
            spare = None
            pair, length = _scan(blocks, pieces, min_freq, max_pairs, current)
            while pair is not None:
                token = len(pieces)
                merges.append(pair)
                pieces.append(pieces[pair[0]] + pieces[pair[1]])
                if len(pieces) == vocab:
                    break
                if len(pieces) + 1 == vocab:
                    spare = None  # final counting pass needs no new output
                elif spare is None:
                    spare = files.enter_context(TemporaryFile())
                blocks = _merged_blocks(current, pair, token, length)
                pair, length = _scan(blocks, pieces, min_freq, max_pairs, spare)
                current, spare = spare, current
        return cls(merges)

    def encode(self, data: bytes) -> list[int]:
        """Replay ranked merges on arbitrary bytes. No unknown ID is needed."""
        _check_data(data, MAX_ENCODE)
        stream = data.decode("latin1")
        work = 0
        for token, (left, right) in enumerate(self._merges, 256):
            if len(stream) < 2:
                break
            work = _charge(work, len(stream))
            stream = stream.replace(chr(left) + chr(right), chr(token))
        return list(map(ord, stream))

    def decode(self, ids: Iterable[int]) -> bytes:
        """Validate the ID stream and total expansion before building output."""
        checked = array("H")
        total = 0
        for token in ids:
            if len(checked) >= MAX_IDS:
                raise LimitError("too many token IDs")
            if type(token) is not int:
                raise TypeError("token IDs must be integers")
            if not 0 <= token < len(self._pieces):
                raise ValueError("unknown token ID")
            total += len(self._pieces[token])
            if total > MAX_OUTPUT:
                raise LimitError("decoded output too large")
            checked.append(token)
        result = bytearray()
        for token in checked:
            result.extend(self._pieces[token])
        return bytes(result)

    def dump(self) -> bytes:
        """Serialize a portable little-endian BPE1 model with a CRC-32."""
        data = bytearray(_HEADER.pack(b"BPE1", len(self._merges)))
        for pair in self._merges:
            data.extend(_PAIR.pack(*pair))
        data.extend(_CRC.pack(crc32(data)))
        return bytes(data)

    @classmethod
    def load(cls, data: bytes) -> "Model":
        """Verify framing, checksum and merge constraints before returning."""
        _check_data(data, MAX_MODEL)
        if len(data) < _HEADER.size + _CRC.size:
            raise ValueError("truncated model")
        magic, count = _HEADER.unpack_from(data)
        if magic != b"BPE1" or len(data) != _HEADER.size + count * _PAIR.size + _CRC.size:
            raise ValueError("invalid model header or length")
        body = memoryview(data)[:-_CRC.size]
        if crc32(body) != _CRC.unpack_from(data, len(body))[0]:
            raise ValueError("model checksum mismatch")
        return cls(_PAIR.iter_unpack(body[_HEADER.size:]))
