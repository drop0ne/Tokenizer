# Byte-pair encoding libraries · 0.3.0

Train a reusable vocabulary from bytes. Save the model once, then load the
same model wherever its token IDs are used. All 256 byte values have a base
ID, so any byte sequence can round-trip, including NUL, arbitrary binary
data and unfamiliar scripts. Encode text as UTF-8 and decode the complete
byte sequence back to text. An individual piece may split a UTF-8 character.

## Copy only the library you need

| Language | Files to copy | Integration |
| --- | --- | --- |
| C11 | c/bpe.h and c/bpe.c | Include bpe.h and compile bpe.c with the project. |
| C++17 | cpp/bpe.hpp | Include the header. |
| Python 3.9+ | python/bpe.py | Place the module beside your program or in your package. |

The examples below run beside the copied files. No parts of the CLI,
Unicode table or other languages are required. The input is deliberately
small so you can check the exact output in each project.

### Python

~~~python
from bpe import Model

wire = Model.train(b"banana banana bandana\n", vocab=264, min_freq=2).dump()
model = Model.load(wire)
ids = model.encode(b"banana band")
assert ids == [259, 32, 257, 100]
assert model.decode(ids) == b"banana band"
assert len(model) == 260
~~~

Use bytes for the corpus and input. A type mismatch raises TypeError.
Invalid data raises ValueError. Resource limits raise LimitError, a
ValueError subclass. Decode accepts an iterable of integer IDs.

### C++17

~~~cpp
#include "bpe.hpp"
#include <cassert>

int main() {
    const auto wire = bpe::Model::train("banana banana bandana\n", 264, 2).dump();
    const auto model = bpe::Model::load(wire);
    const auto ids = model.encode("banana band");
    assert((ids == std::vector<std::uint16_t>{259, 32, 257, 100}));
    assert(model.decode(ids) == "banana band");
    assert(model.size() == 260);
}
~~~

Use a length-aware string or view for embedded zeroes. Model files contain
binary data. Open file streams in binary mode. Handle std::invalid_argument
for bad values and std::length_error for limits.

### C11

~~~c
#include "bpe.h"
#include <stdlib.h>
#include <string.h>

int main(void) {
    const uint8_t corpus[] = "banana banana bandana\n";
    const uint8_t input[] = "banana band";
    bpe_model *trained = NULL, *model = NULL;
    uint8_t *wire = NULL, *out = NULL;
    uint16_t *ids = NULL;
    size_t bytes = 0, count = 0, n = 0;
    int failed = 1;
    if (bpe_train(corpus, sizeof corpus - 1, 264, 2, &trained) != BPE_OK) goto done;
    if (bpe_dump(trained, &wire, &bytes) != BPE_OK) goto done;
    if (bpe_load(wire, bytes, &model) != BPE_OK) goto done;
    if (bpe_encode(model, input, sizeof input - 1, &ids, &count) != BPE_OK) goto done;
    if (bpe_decode(model, ids, count, &out, &n) != BPE_OK) goto done;
    failed = bpe_size(model) != 260 || count != 4 || ids[0] != 259 ||
             ids[1] != 32 || ids[2] != 257 || ids[3] != 100 ||
             n != sizeof input - 1 || memcmp(input, out, n) != 0;
done:
    free(wire);
    free(ids);
    free(out);
    bpe_free(trained);
    bpe_free(model);
    return failed;
}
~~~

All buffers use explicit lengths. Keep the inputs valid for the duration of
a call. Release each successful output buffer with free and each model with
bpe_free. Empty outputs may be NULL. The status codes distinguish malformed
input, resource limits and allocation failure.

## Training and inference

1. Start with IDs 0 through 255 equal to the corresponding unsigned byte.
2. Count every adjacent pair, including overlaps. ASCII whitespace bytes
   9 through 13 and 32 remain individual tokens. Ignore any merge that
   would make a piece longer than 256 bytes.
3. Select the most frequent eligible pair. Ties go to the smallest numeric
   left ID, then the smallest right ID. Stop if the count falls below the
   minimum or the target vocabulary is full.
4. Assign the next ID, starting at 256. Replace non-overlapping matches
   from left to right. Repeat from step 2.
5. To encode, replay the ranked merges in order. Decode by expanding each
   ID back into its bytes. The byte piece for any valid ID is the result
   of decoding that single ID.

Punctuation can participate in a merge. ASCII whitespace is the only hard
boundary. The libraries do no normalization, special-token substitution
or padding. Use the actual vocabulary size for embedding rows. Reserve any
project-specific control IDs separately and handle them before decoding.
A newly trained model can assign different meanings to the same integers.
Keep the exact model alongside the weights and tokenized data that use it.
A vocabulary can contain recognizable fragments of the training corpus.

## Limits for the original in-memory API

For larger training inputs use train_stream. See [STREAMING.md](STREAMING.md).

| Parameter | Accepted range or maximum |
| --- | --- |
| Total vocabulary target | 256 to 65,536, default 512 |
| Pair frequency floor | 1 to 2,147,483,647, default 2 |
| Training bytes | 1 MiB |
| Encoding bytes | 4 MiB |
| Decode input | 4,194,304 IDs |
| Decoded output | 16 MiB |
| Expanded bytes per token | 256 |
| Training or encoding work | 100 million adjacent positions |

These small implementations trade throughput for simplicity. They scan
the current sequence for each merge. Each attempted pass over N tokens
charges N minus one positions when N is at least two, even for an absent
pair. The work limit can be reached before a byte limit. A limit error
returns no partial model or ID sequence. Use a smaller representative
training sample or a lower target when training is too costly. For larger
encoding jobs split immediately after ASCII whitespace and retain every
byte. Splitting inside a word can change the IDs even when the bytes still
round-trip.

## Portable model format

BPE1 starts with the four ASCII bytes BPE1, followed by a little-endian
unsigned 32-bit merge count M. Each of M ordered rows is two little-endian
unsigned 16-bit IDs. Row i, counting from zero, creates ID 256 + i. The last
four bytes contain the little-endian CRC-32 of the preceding bytes, using
the same convention as zlib.crc32. Total size is 12 + 4M bytes, at most
261,132 bytes. The checksum detects accidental corruption. It supplies no
sender authentication or assurance of model identity.

Loaders check framing, count, checksum, prior-ID references, duplicate pairs,
whitespace boundaries and expansion lengths. A structurally valid file does
not establish how the model was trained. If a project changes the merge
rules or layout, use a distinct format identifier and new compatibility
fixtures before sharing those models between projects.
