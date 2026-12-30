#include "bpe.h"
#include "../common/bpe_cli.h"

static int translate(bpe_status status)
{
    switch (status) {
    case BPE_OK: return 0;
    case BPE_LIMIT: return LIMIT;
    case BPE_IO:
    case BPE_NOMEM: return IO_ERROR;
    default: return BAD_INPUT;
    }
}

static int execute(const request *r)
{
    bpe_model *m = NULL;
    bpe_status status = r->op == TRAIN_STREAM ?
        bpe_train_stream(stdin, r->vocab, r->min_freq, 0, 262144, &m) :
        r->op == TRAIN ?
        bpe_train(r->input, r->length, r->vocab, r->min_freq, &m) :
        bpe_load(r->model, r->model_len, &m);
    if (status != BPE_OK) return translate(status);

    uint8_t *bytes = NULL;
    uint16_t *ids = NULL;
    size_t n = 0;
    int rc = 0;
    if (r->op == VOCAB) {
        for (size_t i = 0; !rc && i < bpe_size(m); ++i) {
            const uint16_t id = (uint16_t)i;
            rc = translate(bpe_decode(m, &id, 1, &bytes, &n));
            if (!rc) rc = write_piece(id, bytes, n);
            free(bytes);
            bytes = NULL;
        }
    } else if (r->op == ENCODE) {
        rc = translate(bpe_encode(m, r->input, r->length, &ids, &n));
        if (!rc) rc = write_ids(ids, n);
    } else {
        rc = translate((r->op == TRAIN || r->op == TRAIN_STREAM) ? bpe_dump(m, &bytes, &n) :
                       bpe_decode(m, r->ids, r->count, &bytes, &n));
        if (!rc) rc = write_bytes(bytes, n);
    }
    free(bytes);
    free(ids);
    bpe_free(m);
    return rc;
}

int main(int argc, char **argv) { return run_cli(argc, argv, execute); }
