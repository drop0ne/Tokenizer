#ifndef TK_BPE_H
#define TK_BPE_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bpe_model bpe_model;
typedef enum bpe_status {
    BPE_OK = 0, BPE_INVALID = 1, BPE_LIMIT = 2, BPE_NOMEM = 3, BPE_IO = 4
} bpe_status;

/*
 * Memory inputs are length-delimited. NULL is valid only at length 0.
 * Output pointers are required. On error, supplied outputs become NULL or 0.
 * Destroy models with bpe_free. Release dump, encode and decode buffers with
 * free, including empty results (which may be NULL). No NUL terminator is added.
 *
 * Train on up to 1 MiB of bytes. Target vocabulary includes the 256 byte IDs.
 * Valid targets are 256..65536, minimum pair frequency 1..2147483647.
 * ASCII whitespace stays separate. Learned tokens span at most 256 bytes.
 */
bpe_status bpe_train(const uint8_t *data, size_t n, uint32_t vocab,
                     uint32_t min_freq, bpe_model **out);

/*
 * Exact BPE1 training from a binary stream (pipes supported). Read once from
 * the current position to EOF on success. The caller retains and closes it.
 * max_bytes = 0 allows any uint64_t byte count. max_pairs (1..1048576) bounds
 * distinct eligible pairs per pass. Excess returns BPE_LIMIT, no partial model.
 * No in-memory training cutoff. Each merge may require a new disk pass. Allow
 * up to four temporary bytes per input byte. BPE_IO reports I/O failures.
 */
bpe_status bpe_train_stream(FILE *source, uint32_t vocab, uint32_t min_freq,
                            uint64_t max_bytes, uint32_t max_pairs, bpe_model **out);

bpe_status bpe_load(const uint8_t *data, size_t n, bpe_model **out);
bpe_status bpe_dump(const bpe_model *m, uint8_t **out, size_t *n);
void bpe_free(bpe_model *m);
size_t bpe_size(const bpe_model *m);  /* Actual vocabulary size, 0 for NULL. */

/*
 * Encode up to 4 MiB. bpe_train and bpe_encode have a 100 million adjacent-pair
 * budget per call. Decode up to 4194304 IDs to at most 16 MiB of output.
 * Models are immutable and may be reused across calls.
 */
bpe_status bpe_encode(const bpe_model *m, const uint8_t *data, size_t n,
                      uint16_t **out, size_t *count);
bpe_status bpe_decode(const bpe_model *m, const uint16_t *ids, size_t count,
                      uint8_t **out, size_t *n);

#ifdef __cplusplus
}
#endif

#endif
