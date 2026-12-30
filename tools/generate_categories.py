"""Rebuild the shared Unicode category boundaries using Python 3.12."""
import sys
import unicodedata as u
from pathlib import Path

OUTPUT = Path(__file__).resolve().parents[1] / "common" / "categories.inc"
VERSION = "15.0.0"


def category(cp):
    general = u.category(chr(cp))
    if general.startswith("Z") or 9 <= cp <= 13 or cp == 0x85:
        return "SPACE"
    if general == "Nd":
        return "DIGIT"
    return {"L": "LETTER", "M": "MARK", "P": "PUNCT", "S": "SYMBOL"}.get(
        general[0], "OTHER"
    )


def generate():
    if u.unidata_version != VERSION:
        sys.exit(f"Need Unicode {VERSION} to regenerate, found {u.unidata_version}")
    previous = None
    rows = []
    for cp in range(0x110000):
        kind = category(cp)
        if kind != previous:
            rows.append(f"{{0x{cp:06X}, UT_{kind}}},\n")
            previous = kind
    OUTPUT.write_bytes("".join(rows).encode("ascii"))


if __name__ == "__main__":
    generate()
