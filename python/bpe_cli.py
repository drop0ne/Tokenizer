"""Command-line interface. Import bpe.py alone for the library."""

import re
import sys

from bpe import LimitError, MAX_MODEL, MAX_ENCODE, MAX_TRAIN, Model

USAGE = """Usage: bpe train [VOCAB [MIN_FREQ]] < corpus > model.bpe
       bpe train-stream [VOCAB [MIN_FREQ]] < corpus > model.bpe
       bpe encode MODEL < input > ids.txt
       bpe decode MODEL < ids.txt > output
       bpe vocab MODEL
Defaults: 512 tokens, 2 occurrences. Training writes binary stdout."""


def read_bytes(stream, limit):
    data = stream.read(limit + 1)
    if len(data) > limit:
        raise LimitError("input too large")
    return data


def decimal(value):
    if not re.fullmatch(rb"0|[1-9][0-9]{0,9}", value):
        raise ValueError("expected an unsigned decimal integer without leading zeroes")
    return int(value)


def parse_ids(data):
    # Use matches instead of splitting a large ID file into millions of objects.
    for match in re.finditer(rb"[^ \t\n\r\f\v]+", data):
        yield decimal(match[0])


def run(args, source, dest):
    if 1 <= len(args) <= 3 and args[0] in ("train", "train-stream"):
        options = [decimal(arg.encode()) for arg in args[1:]]
        if args[0] == "train-stream":
            model = Model.train_stream(source, *options)
        else:
            model = Model.train(read_bytes(source, MAX_TRAIN), *options)
        dest.write(model.dump())
        return
    if len(args) != 2 or args[0] not in ("encode", "decode", "vocab"):
        raise ValueError(USAGE)
    with open(args[1], "rb") as f:
        model = Model.load(read_bytes(f, MAX_MODEL))
    if args[0] == "encode":
        ids = model.encode(read_bytes(source, MAX_ENCODE))
        for pos in range(0, len(ids), 4096):
            if pos:
                dest.write(b" ")
            dest.write(" ".join(map(str, ids[pos:pos + 4096])).encode("ascii"))
        dest.write(b"\n")
    elif args[0] == "decode":
        dest.write(model.decode(parse_ids(read_bytes(source, 6 * MAX_ENCODE))))
    else:
        for token in range(len(model)):
            piece = model.decode([token])
            dest.write(f"{token}\t{piece.hex()}\n".encode("ascii"))


def main(args):
    if args == ["--help"]:
        print(USAGE)
        return 0
    try:
        run(args, sys.stdin.buffer, sys.stdout.buffer)
        sys.stdout.buffer.flush()
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    except (OSError, MemoryError) as exc:
        print(f"I/O or allocation failure ({exc})", file=sys.stderr)
        try:
            sys.stdout.buffer.close()
        except OSError:
            pass
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
