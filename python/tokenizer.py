"""Lossless UTF-8 text tokenizer. All offsets are byte offsets in the input."""

from bisect import bisect_right
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from typing import Iterator, Union


def _load_categories():
    # Use the same Unicode boundaries as the native implementations even when
    # the local Python interpreter ships a newer or older Unicode database.
    table = Path(__file__).resolve().parents[1] / "common" / "categories.inc"
    starts, kinds = [], []
    for row in table.read_text(encoding="ascii").splitlines():
        start, kind = row.removeprefix("{").removesuffix("},").split(", UT_")
        starts.append(int(start, 16))
        kinds.append(kind.lower())
    return starts, kinds


_STARTS, _KINDS = _load_categories()


def _category(ch: str) -> str:
    return _KINDS[bisect_right(_STARTS, ord(ch)) - 1]


@dataclass(frozen=True)
class Token:
    kind: str
    start: int
    end: int
    text: str


def _word_end(text: str, pos: int) -> int:
    pos += 1
    while pos < len(text):
        ch = text[pos]
        if ch == "_" or _category(ch) in ("letter", "mark", "digit"):
            pos += 1
        elif (ch in ("'", "’") and pos + 1 < len(text)
              and _category(text[pos - 1]) in ("letter", "mark")
              and _category(text[pos + 1]) == "letter"):
            pos += 2
        else:
            break
    return pos


def _run_end(text: str, pos: int, category: str) -> int:
    while pos < len(text) and _category(text[pos]) == category:
        pos += 1
    return pos


def tokenize(data: Union[str, bytes], keep_space: bool = False) -> Iterator[Token]:
    """Yield tokens in order, raising UnicodeError before emitting invalid input."""
    if isinstance(data, bytes):
        text = data.decode("utf-8")
    elif isinstance(data, str):
        text = data
        text.encode("utf-8")  # Reject lone surrogates before yielding any tokens.
    else:
        raise TypeError("tokenize expects str or UTF-8 bytes")

    pos = byte_pos = 0
    while pos < len(text):
        start = pos
        group = _category(text[pos])
        if group == "letter" or text[pos] == "_":
            kind = "word"
            pos = _word_end(text, pos)
        elif group == "digit":
            kind = "number"
            pos = _run_end(text, pos, "digit")
            if (pos + 1 < len(text) and text[pos] == "."
                    and _category(text[pos + 1]) == "digit"):
                pos = _run_end(text, pos + 1, "digit")
        elif group == "space":
            kind = "space"
            pos = _run_end(text, pos, "space")
        else:
            kind = group if group in ("punct", "symbol") else "other"
            pos += 1

        piece = text[start:pos]
        end = byte_pos + len(piece.encode("utf-8"))
        if keep_space or kind != "space":
            yield Token(kind, byte_pos, end, piece)
        byte_pos = end


def main(args):
    usage = "Usage: tokenizer [--keep-space]"
    if args == ["--help"]:
        print(usage, "Read UTF-8 stdin and emit JSON Lines.", sep="\n")
        return 0
    if args not in ([], ["--keep-space"]):
        print(usage, file=sys.stderr)
        return 2
    try:
        for token in tokenize(sys.stdin.buffer.read(), keep_space=bool(args)):
            line = json.dumps(asdict(token), ensure_ascii=False, separators=(",", ":"))
            sys.stdout.buffer.write(line.encode("utf-8") + b"\n")
        sys.stdout.buffer.flush()
    except UnicodeDecodeError as exc:
        print(f"invalid UTF-8 at byte {exc.start}", file=sys.stderr)
        return 2
    except (OSError, MemoryError) as exc:
        print(f"Cannot process input or output ({exc})", file=sys.stderr)
        # Do not retry a failed buffered write at interpreter shutdown.
        try:
            sys.stdout.buffer.close()
        except OSError:
            pass
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
