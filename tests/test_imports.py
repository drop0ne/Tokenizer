"""Compile or import each BPE library in isolation. No CLI or lexical files."""
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]

C = r"""
    #include "bpe.h"
    #include <assert.h>
    #include <stdio.h>
    #include <stdlib.h>
    #include <string.h>

    int main(void) {
        const uint8_t data[] = "abc abc\0\xff";
        size_t n = sizeof(data) - 1, size = 0, count = 0, length = 0;
        bpe_model *m = NULL, *copy = NULL;
        uint8_t *wire = NULL, *text = NULL;
        uint16_t *ids = NULL;
        assert(bpe_train(data, n, 512, 2, &m) == BPE_OK);
        assert(bpe_size(m) == 258);
        assert(bpe_dump(m, &wire, &size) == BPE_OK);
        bpe_free(m);
        assert(bpe_load(wire, size, &copy) == BPE_OK);
        assert(bpe_encode(copy, data, n, &ids, &count) == BPE_OK);
        assert(count == 5 && ids[0] == 257);
        assert(bpe_decode(copy, ids, count, &text, &length) == BPE_OK);
        assert(length == n && memcmp(data, text, n) == 0);
        free(text);
        free(ids);
        const uint16_t bad = 258;
        assert(bpe_decode(copy, &bad, 1, &text, &length) == BPE_INVALID);
        assert(!text && length == 0);
        assert(bpe_encode(copy, NULL, 1, &ids, &count) == BPE_INVALID);
        assert(!ids && count == 0);
        bpe_free(copy);
        for (size_t i = 0; i < size; ++i) printf("%02x", (unsigned)wire[i]);
        free(wire);
    }
"""
CPP = r"""
    #include "bpe.hpp"
    #include <cassert>
    #include <cstdio>

    int main() {
        const std::string data("abc abc\0\xff", 9);
        auto wire = bpe::Model::train(data).dump();
        auto m = bpe::Model::load(wire);
        auto ids = m.encode(data);
        assert(m.size() == 258 && ids.size() == 5 && ids[0] == 257);
        assert(m.decode(ids) == data);
        try { m.decode({258}); return 1; }
        catch (const std::invalid_argument &) {}
        for (char c : wire) std::printf("%02x", static_cast<unsigned>(static_cast<unsigned char>(c)));
    }
"""
PYTHON = r"""
    from bpe import Model
    data = b"abc abc\0\xff"
    wire = Model.train(data).dump()
    m = Model.load(wire)
    ids = m.encode(data)
    assert len(m) == 258 and ids == [257, 32, 257, 0, 255]
    assert m.decode(iter(ids)) == data
    for bad in (-1, 258, False, "0"):
        try:
            m.decode([bad])
        except (ValueError, TypeError):
            continue
        raise AssertionError(bad)
    print(wire.hex(), end="")
"""


def isolated(files, program, source, compiler=None):
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for name in files:
            shutil.copyfile(ROOT / name, directory / Path(name).name)
        (directory / program).write_text(dedent(source), encoding="ascii")
        if compiler:
            cmd = compiler + [program, "-o", "demo"]
            subprocess.run(cmd, cwd=directory, check=True, timeout=60)
            run = [directory / "demo"]
        else:
            run = [sys.executable, "-B", "-E", "-S", program]
        return subprocess.check_output(run, cwd=directory, timeout=20)


if __name__ == "__main__":
    cc = shlex.split(os.getenv("CC", "cc"))
    cxx = shlex.split(os.getenv("CXX", "c++"))
    warn = ["-Wall", "-Wextra", "-Wpedantic", "-Werror"]
    c = isolated(["c/bpe.h", "c/bpe.c"], "demo.c", C, cc + warn + ["-std=c11", "bpe.c"])
    cpp = isolated(["cpp/bpe.hpp"], "demo.cpp", CPP, cxx + warn + ["-std=c++17"])
    py = isolated(["python/bpe.py"], "demo.py", PYTHON)
    if not (c == cpp == py and len(c) == 40 and c.startswith(b"42504531")):
        raise AssertionError("independent library models differ")
    print("Isolated C, C++ and Python libraries passed and emitted the same BPE1 model.")
