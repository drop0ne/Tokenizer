# Tokenizer 0.3.0

**Copyright © 2026 Jacob Dougherty. All rights reserved.**

This code is public for researchers and testers. For licensing and permissions,
contact [drop0ne@outlook.com](mailto:drop0ne@outlook.com). I’m open to fair,
good-faith proposals. [Read the full notice](LICENSE).

Pick the interface that fits your project. Each language has its own implementation.
The two tools run independently, require no external packages and make no network calls.

| Task | Guide | Build just this tool | Test |
| --- | --- | --- | --- |
| Train on large binary streams or pipes | [STREAMING.md](STREAMING.md) | make bpe | make test-stream |
| Train byte-pair encoding (BPE), encode to integer IDs, decode, export vocabulary | [BPE.md](BPE.md) | make bpe | make test-bpe |
| Split UTF-8 text into labeled spans with byte offsets | [LEXICAL.md](LEXICAL.md) | make lexical | make test-lexical |

The lexical library and CLI source from 0.1.0 are unchanged. BPE can read the
original bytes directly. Running the lexical tokenizer first with its default
options discards whitespace.

## Try one model in three languages

In a new directory containing this source tree, use a POSIX shell and Make
with C11, C++17 and Python 3.9 or newer. The Python CLI also works on its own.
Use fresh output filenames because shell redirection overwrites existing files.

~~~sh
make bpe
printf 'banana banana bandana\n' | ./build/bpe-c train 264 2 > demo.bpe
printf 'banana band' | ./build/bpe-cpp encode demo.bpe > demo.ids
cat demo.ids
python3 python/bpe_cli.py decode demo.bpe < demo.ids
printf '\n'
python3 python/bpe_cli.py vocab demo.bpe | tail -4
~~~

The ID line is **259 32 257 100**. Decoding produces **banana band**. The
trainer learned four useful pairs before it reached the requested ceiling.
The last four vocabulary entries spell an, ban, ana and banana.

## Commands

Use any of **./build/bpe-c**, **./build/bpe-cpp** or **python3 python/bpe_cli.py**
in place of **bpe** below. All three share the same model format.

| Command | Standard input | Standard output |
| --- | --- | --- |
| bpe train-stream [VOCAB [MIN_FREQ]] | Binary stream, no 1 MiB cutoff | Binary BPE1 model |
| bpe train [VOCAB [MIN_FREQ]] | Up to 1 MiB | Binary BPE1 model |
| bpe encode MODEL | Raw bytes | A line of space-separated decimal IDs |
| bpe decode MODEL | Decimal IDs separated by ASCII whitespace | Original bytes, without an added newline |
| bpe vocab MODEL | Unused | ID, tab and lowercase hexadecimal bytes per line |

MODEL is a local file path. Decimal arguments and IDs use unsigned digits
without leading zeroes. Defaults are 512 total IDs and two occurrences.
Commands return 0 on success, 1 for I/O or allocation errors, and 2 for bad
input or a resource limit. Check the exit code before using output. Only train-stream reads incrementally. The
CLI limits a textual ID stream to 24 MiB. The library
limits and merge rules appear in [BPE.md](BPE.md).

## Rebuild and verify

~~~sh
sha256sum -c SHA256SUMS
make test
make clean
~~~

The first command checks the unedited snapshot on systems with sha256sum.
Tests exercise the original UTF-8 behavior, deterministic training, every
trainer and reader pairing, round trips, malformed data, vocabulary boundaries,
resource limits and isolated imports. Tests create temporary local models.
No trained model, corpus or compiled executable is bundled. The generated
Unicode table belongs to the lexical tool only.
