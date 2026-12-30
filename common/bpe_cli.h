#ifndef BPE_CLI_H
#define BPE_CLI_H

/* Shared command-line plumbing only. Neither BPE library includes this file. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

enum action { TRAIN, TRAIN_STREAM, ENCODE, DECODE, VOCAB };
enum { IO_ERROR = 1, BAD_INPUT = 2, LIMIT = 3 };
typedef struct {
    enum action op;
    uint32_t vocab, min_freq;
    uint8_t *model, *input;
    size_t model_len, length;
    uint16_t *ids;
    size_t count;
} request;

static const char usage[] =
    "Usage: bpe train [VOCAB [MIN_FREQ]] < corpus > model.bpe\n"
    "       bpe train-stream [VOCAB [MIN_FREQ]] < corpus > model.bpe\n"
    "       bpe encode MODEL < input > ids.txt\n"
    "       bpe decode MODEL < ids.txt > output\n"
    "       bpe vocab MODEL\n"
    "Defaults: 512 tokens, 2 occurrences. Training writes binary stdout.\n";

static int decimal(const char *s, size_t n, uint32_t max, uint32_t *value)
{
    if (!n || n > 10 || (n > 1 && *s == '0')) return 0;
    uint64_t v = 0;
    for (size_t i = 0; i < n; ++i) {
        if (s[i] < '0' || s[i] > '9') return 0;
        v = 10 * v + (unsigned)(s[i] - '0');
    }
    if (v > max) return 0;
    *value = (uint32_t)v;
    return 1;
}

static int parse_options(int argc, char **argv, request *r)
{
    if (argc < 2) return 0;
    if (!strcmp(argv[1], "train") || !strcmp(argv[1], "train-stream")) {
        r->op = !strcmp(argv[1], "train") ? TRAIN : TRAIN_STREAM;
        r->vocab = 512;
        r->min_freq = 2;
        return argc <= 4 &&
            (argc < 3 || decimal(argv[2], strlen(argv[2]), 65536, &r->vocab)) &&
            (argc < 4 || decimal(argv[3], strlen(argv[3]), 2147483647, &r->min_freq)) &&
            r->vocab >= 256 && r->min_freq >= 1;
    }
    if (argc != 3) return 0;
    if (strcmp(argv[1], "encode") == 0) r->op = ENCODE;
    else if (strcmp(argv[1], "decode") == 0) r->op = DECODE;
    else if (strcmp(argv[1], "vocab") == 0) r->op = VOCAB;
    else return 0;
    return 1;
}

/* Always allocate a buffer, even for zero bytes. Read one extra byte at the
   boundary to distinguish an exact fit from truncated input. */
static int read_bytes(FILE *f, size_t limit, uint8_t **p, size_t *n)
{
    size_t cap = 8192;
    for (;;) {
        if (cap > limit + 1) cap = limit + 1;
        void *grown = realloc(*p, cap);
        if (!grown) return IO_ERROR;
        *p = (uint8_t *)grown;
        *n += fread(*p + *n, 1, cap - *n, f);
        if (ferror(f)) return IO_ERROR;
        if (*n > limit) return LIMIT;
        if (*n < cap) return 0;
        cap *= 2;
    }
}

static int separator(uint8_t c) { return c == 32 || (c >= 9 && c <= 13); }

static int parse_ids(request *r)
{
    size_t cap = r->length / 2 + 1;
    if (cap > 4194304) cap = 4194304;
    r->ids = (uint16_t *)malloc(cap * sizeof *r->ids);
    if (!r->ids) return IO_ERROR;
    for (size_t pos = 0; pos < r->length;) {
        if (separator(r->input[pos])) { ++pos; continue; }
        size_t start = pos;
        while (pos < r->length && !separator(r->input[pos])) ++pos;
        uint32_t id;
        if (!decimal((const char *)r->input + start, pos - start, 65535, &id))
            return BAD_INPUT;
        if (r->count == cap) return LIMIT;
        r->ids[r->count++] = (uint16_t)id;
    }
    return 0;
}

static int read_request(request *r, const char *path)
{
    int status;
    if (r->op == TRAIN_STREAM) return 0;
    if (r->op != TRAIN) {
        FILE *file = fopen(path, "rb");
        if (!file) return IO_ERROR;
        status = read_bytes(file, 12 + 4 * (65536 - 256), &r->model, &r->model_len);
        if (fclose(file)) return IO_ERROR;
        if (status || r->op == VOCAB) return status;
    }
    const size_t cap = r->op == TRAIN ? 1048576 : r->op == DECODE ? 25165824 : 4194304;
    status = read_bytes(stdin, cap, &r->input, &r->length);
    if (!status && r->op == DECODE) status = parse_ids(r);
    return status;
}

static int write_bytes(const void *s, size_t n)
{
    return n && fwrite(s, 1, n, stdout) != n ? IO_ERROR : 0;
}

static int write_ids(const uint16_t *ids, size_t count)
{
    for (size_t i = 0; i < count; ++i)
        if (printf("%s%u", i ? " " : "", (unsigned)ids[i]) < 0) return IO_ERROR;
    return putchar('\n') == EOF ? IO_ERROR : 0;
}

static int write_piece(unsigned id, const uint8_t *bytes, size_t n)
{
    if (printf("%u\t", id) < 0) return IO_ERROR;
    for (size_t i = 0; i < n; ++i)
        if (printf("%02x", (unsigned)bytes[i]) < 0) return IO_ERROR;
    return putchar('\n') == EOF ? IO_ERROR : 0;
}

static int run_cli(int argc, char **argv, int (*execute)(const request *))
{
    if (argc == 2 && !strcmp(argv[1], "--help")) {
        fputs(usage, stdout);
        return 0;
    }
    request r;
    memset(&r, 0, sizeof r);
    if (!parse_options(argc, argv, &r)) {
        fputs(usage, stderr);
        return BAD_INPUT;
    }
#ifdef _WIN32
    if (_setmode(_fileno(stdin), _O_BINARY) < 0 || _setmode(_fileno(stdout), _O_BINARY) < 0)
        return IO_ERROR;
#endif
    int status = read_request(&r, argc > 2 ? argv[2] : NULL);
    if (!status) status = execute(&r);
    free(r.input);
    free(r.ids);
    free(r.model);
    if (fflush(stdout)) status = IO_ERROR;
    if (status) {
        fputs(status == IO_ERROR ? "I/O or allocation failure\n" :
              status == LIMIT ? "BPE resource limit exceeded\n" :
              "invalid BPE model or token IDs\n", stderr);
    }
    return status == LIMIT ? BAD_INPUT : status;
}
#endif
