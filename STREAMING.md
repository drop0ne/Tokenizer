# Exact streaming BPE · 0.3.0

Use train-stream to learn a BPE1 model from a blocking binary file or pipe.
This command reads from the current position through EOF once. It never seeks
the source. Each language runs entirely locally. No corpus leaves the process
except for temporary files managed by the local runtime. Use trusted local
scratch space on a volume appropriate for the sensitivity of your data.

## Run

Build native programs with make bpe. Each line below is an independent example
using a separate empty output path. Shell redirection can truncate files.
For a pipeline, check the status of every stage before accepting its output.
An EOF alone cannot tell a trainer that an upstream producer failed early.

~~~sh
./build/bpe-c train-stream 300 2 < corpus.txt > c.bpe
./build/bpe-cpp train-stream 300 2 < corpus.txt > cpp.bpe
python3 python/bpe_cli.py train-stream 300 2 < corpus.txt > py.bpe
cmp c.bpe cpp.bpe && cmp c.bpe py.bpe
~~~

The optional numbers are the maximum vocabulary size and minimum frequency.
Defaults are 512 and 2. Start with a modest number of merges. The target
is a ceiling. The trainer stops early when no eligible pair meets the floor.
For text, keep original whitespace and encode as UTF-8. The source can
also be arbitrary bytes.

## Import directly

The library files in BPE.md are still the only files to copy. The caller
retains stream ownership. Use a binary stream, including on Windows.
The first three parameters are source, total vocabulary target and minimum
frequency. The last two are a byte budget and a distinct pair budget.

~~~c
#include "bpe.h"
int main(void) {
    bpe_model *model = NULL;
    bpe_status status = bpe_train_stream(stdin, 300, 2, 0, 262144, &model);
    if (status != BPE_OK) return 1;
    bpe_free(model);
    return 0;
}
~~~

~~~cpp
#include "bpe.hpp"
#include <iostream>
int main() {
    auto model = bpe::Model::train_stream(std::cin, 300, 2);
    return model.size() < 256;
}
~~~

~~~python
from bpe import Model
with open("corpus.txt", "rb") as source:
    model = Model.train_stream(source, vocab=300, min_freq=2,
                               max_bytes=0, max_pairs=262144)
assert Model.load(model.dump()).dump() == model.dump()
~~~

C reports BPE_IO for stream and scratch failures. The C++ API can throw
std::runtime_error for I/O, std::length_error for resource limits and
std::invalid_argument for invalid parameters. Python requires read(n)
returning up to n bytes, with empty bytes denoting EOF. I/O exceptions
propagate. LimitError indicates a resource bound. On failure discard the
run, reopen the original bytes and retry from the start. These trainers do
not resume an interrupted pass. The legacy train command still accepts at
most 1 MiB. Its work cap and existing encode/decode limits are unchanged.

## How it works and how much it costs

The first pass counts overlapping adjacent bytes. Later passes compact
the previous sequence left to right, keeping an unmatched left ID across
block edges, and count adjacent pairs in the new sequence. A single global
winner per pass preserves the original BPE1 tie order. There is no splitting
by record, sampling or averaging of separately trained models. Whitespace,
piece lengths, ID assignment, checksums and serialization follow BPE.md.

- A zero byte budget allows up to 2^64 minus one raw bytes, subject to
  operating system, file and storage limits. A positive budget rejects an
  excess byte. The CLI uses zero.
- In-memory pair counts are bounded independently of corpus size. The
  default permits 262,144 distinct eligible pairs in a pass. The API accepts
  1 through 1,048,576. An overflow fails the run without pruning pairs.
- Two local temporary files can coexist. Allow up to four bytes per source
  byte plus filesystem overhead on ordinary 16-bit ID platforms. They are
  closed on success or a handled error. Temporary storage is not encrypted
  by the library. Scratch streams are transient, never model artifacts.
- This is an exact multi-pass algorithm. Each learned merge can require
  another scan of the compacted IDs. Runtime grows with both input size and
  requested merges. There is no wall-clock deadline or distributed training.
  Keep a finite byte budget for untrusted or potentially unending input.

## Reproduce the checks

Run make test for the legacy suite, interoperability, block boundaries,
short reads, cap checks and simulated I/O failures. Run make stress for the
pipe benchmark. The latter writes JSON to standard output when run with
make -s stress. Use optimized binaries. tests/stress-results.json records
one Linux run. Peak memory samples use Linux VmHWM every 10 ms and can
miss short peaks. They exclude scratch space and other processes. Times
include command startup, I/O and any host contention.

| Synthetic stream | C seconds | C++ seconds | Python seconds |
| --- | ---: | ---: | ---: |
| Single repeated byte, 64 MiB + 1 | 2.662 | 4.673 | 82.629 |
| Multilingual text, 8 MiB + 17 | 1.696 | 2.447 | 46.239 |
| All byte values, 2 MiB + 77 | 0.194 | 0.338 | 3.163 |

All models matched exactly within each row. The repeated-byte case also
matched a separately constructed merge table. These are workload-specific
observations. They do not predict throughput on a different corpus.

## Version history

0.3.0 adds streamed training and retains the original train command for
bounded in-memory calls. 0.2.0 introduced portable BPE1 and 0.1.0 supplied
the independent UTF-8 lexical tool. This package includes the earlier tests.
