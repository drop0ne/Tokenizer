#include "bpe.h"

#include <stdlib.h>
#include <string.h>

_Static_assert(SIZE_MAX >= UINT32_MAX, "BPE needs at least 32-bit size_t");

enum {
    BASE = 256, MAX_VOCAB = 65536, MAX_PIECE = 256, MIB = 1048576,
    MAX_IDS = 4 * MIB, MAX_OUTPUT = 16 * MIB, PAIR_BUDGET = 100000000
};

typedef struct {
    uint16_t left, right, length;
} rule;

struct bpe_model {
    size_t count;
    rule rules[];   /* Rule i defines ID 256 + i, referring only to earlier IDs. */
};

static bpe_model *new_model(size_t capacity)
{
    bpe_model *m = malloc(sizeof *m + capacity * sizeof(rule));
    if (m)
        m->count = 0;
    return m;
}

void bpe_free(bpe_model *m) { free(m); }
size_t bpe_size(const bpe_model *m) { return m ? BASE + m->count : 0; }

static unsigned width(const bpe_model *m, uint16_t id)
{
    return id < BASE ? 1u : m->rules[id - BASE].length;
}

static int space_id(uint16_t id)
{
    return id == 32 || (id >= 9 && id <= 13);
}

static int eligible(const bpe_model *m, uint16_t a, uint16_t b)
{
    return !space_id(a) && !space_id(b) && width(m, a) + width(m, b) <= MAX_PIECE;
}

static void append_rule(bpe_model *m, uint16_t a, uint16_t b)
{
    uint16_t len = (uint16_t)(width(m, a) + width(m, b));
    m->rules[m->count++] = (rule){a, b, len};
}

static uint32_t pair_key(uint16_t a, uint16_t b)
{
    return ((uint32_t)a << 16) | b;
}

/* Four stable byte passes sort numeric (left,right) keys. The caller reserves
 * space for n keys followed by n scratch entries. No hash collision chains. */
static void sort_pairs(uint32_t *keys, size_t n)
{
    if (n < 2)
        return;
    uint32_t *temp = keys + n;
    for (unsigned shift = 0; shift < 32; shift += 8) {
        size_t pos[256] = {0};
        for (size_t i = 0; i < n; ++i)
            ++pos[(keys[i] >> shift) & 255u];
        size_t start = 0;
        for (size_t i = 0; i < 256; ++i) {
            size_t occurrences = pos[i];
            pos[i] = start;
            start += occurrences;
        }
        for (size_t i = 0; i < n; ++i)
            temp[pos[(keys[i] >> shift) & 255u]++] = keys[i];
        uint32_t *swap = keys;
        keys = temp;
        temp = swap;
    }
}

/* Count overlaps, but only replace non-overlapping occurrences. Equal counts
 * keep the first sorted key, so the smallest pair wins every tie. */
static int learn_pair(bpe_model *m, const uint16_t *ids, size_t n,
                      uint32_t min_freq, uint32_t *keys)
{
    size_t used = 0;
    for (size_t i = 1; i < n; ++i) {
        uint16_t a = ids[i - 1], b = ids[i];
        if (eligible(m, a, b))
            keys[used++] = pair_key(a, b);
    }
    sort_pairs(keys, used);
    size_t best = 0;
    uint32_t winner = 0;
    for (size_t i = 0; i < used;) {
        size_t start = i++;
        while (i < used && keys[i] == keys[start])
            ++i;
        if (i - start > best) {
            best = i - start;
            winner = keys[start];
        }
    }
    if (best < min_freq)
        return 0;
    append_rule(m, (uint16_t)(winner >> 16), (uint16_t)winner);
    return 1;
}

static size_t replace_pair(uint16_t *ids, size_t n, rule r, uint16_t id)
{
    size_t used = 0;
    for (size_t i = 0; i < n; ++i) {
        if (ids[i] == r.left && i + 1 < n && ids[i + 1] == r.right) {
            ids[used++] = id;
            ++i;
        } else {
            ids[used++] = ids[i];
        }
    }
    return used;
}

static uint16_t *copy_bytes(const uint8_t *data, size_t n)
{
    uint16_t *ids = n ? malloc(n * sizeof *ids) : NULL;
    if (ids)
        for (size_t i = 0; i < n; ++i)
            ids[i] = data[i];
    return ids;
}

bpe_status bpe_train(const uint8_t *data, size_t n, uint32_t vocab,
                     uint32_t min_freq, bpe_model **out)
{
    if (!out)
        return BPE_INVALID;
    *out = NULL;
    if ((!data && n) || vocab < BASE || vocab > MAX_VOCAB ||
        !min_freq || min_freq > INT32_MAX)
        return BPE_INVALID;
    if (n > MIB)
        return BPE_LIMIT;

    size_t capacity = vocab - BASE;
    if (capacity >= n)
        capacity = n ? n - 1 : 0;
    bpe_model *m = new_model(capacity);
    if (!m)
        return BPE_NOMEM;
    if (capacity) {
        uint16_t *ids = copy_bytes(data, n);
        uint32_t *keys = malloc(2 * (n - 1) * sizeof *keys);
        bpe_status status = ids && keys ? BPE_OK : BPE_NOMEM;
        size_t budget = PAIR_BUDGET;
        while (status == BPE_OK && m->count < capacity && n >= 2) {
            if (n - 1 > budget) {
                status = BPE_LIMIT;
                break;
            }
            budget -= n - 1;
            if (!learn_pair(m, ids, n, min_freq, keys))
                break;
            size_t rank = m->count - 1;
            n = replace_pair(ids, n, m->rules[rank], (uint16_t)(BASE + rank));
        }
        free(ids);
        free(keys);
        if (status != BPE_OK) {
            free(m);
            return status;
        }
        if (m->count < capacity) {
            bpe_model *smaller = realloc(m, sizeof *m + m->count * sizeof(rule));
            if (smaller)
                m = smaller;
        }
    }
    *out = m;
    return BPE_OK;
}

/* Exact streaming counts. A zero frequency marks an unused slot. Capacity
 * stays a power of two, so the odd probe step can reach every slot. */
typedef struct { uint32_t key; uint64_t frequency; } pair_count;
typedef struct { pair_count *slots; size_t capacity, used; } histogram;

static pair_count *find_pair(histogram *h, uint32_t key)
{
    uint64_t hash = (uint64_t)key * UINT64_C(0x9e3779b97f4a7c15);
    size_t mask = h->capacity - 1;
    size_t pos = (size_t)(hash >> 32) & mask;
    size_t step = (size_t)hash | 1u;
    while (h->slots[pos].frequency && h->slots[pos].key != key)
        pos = (pos + step) & mask;
    return &h->slots[pos];
}

static bpe_status increment(histogram *h, uint32_t key, uint32_t limit)
{
    pair_count *slot = h->capacity ? find_pair(h, key) : NULL;
    if (slot && slot->frequency) {
        if (slot->frequency == UINT64_MAX)
            return BPE_LIMIT;
        ++slot->frequency;
        return BPE_OK;
    }
    if (h->used == limit)
        return BPE_LIMIT;
    if (!slot || h->used * 2 >= h->capacity) {
        /* The public pair limit bounds capacity to 2^21 slots. */
        size_t cap = h->capacity ? 2 * h->capacity : 64;
        histogram grown = {calloc(cap, sizeof(pair_count)), cap, h->used};
        if (!grown.slots)
            return BPE_NOMEM;
        for (size_t i = 0; i < h->capacity; ++i)
            if (h->slots[i].frequency)
                *find_pair(&grown, h->slots[i].key) = h->slots[i];
        free(h->slots);
        *h = grown;
        slot = find_pair(h, key);
    }
    *slot = (pair_count){key, 1};
    ++h->used;
    return BPE_OK;
}

/* Pass 0 reads raw bytes. Subsequent passes merge the last learned rule on
 * the previous spool's ID stream. A pending left half crosses read blocks.
 * The previous output ID crosses blocks separately for overlapping counts. */
static bpe_status stream_pass(FILE *in, FILE *spool, const bpe_model *m,
                              uint64_t *length, histogram *h, uint32_t limit)
{
    enum { BLOCK = 4096 };
    union { uint8_t bytes[BLOCK]; uint16_t ids[BLOCK]; } input;
    uint16_t ids[BLOCK + 1];
    uint32_t previous = UINT32_MAX;
    const rule *r = m->count ? &m->rules[m->count - 1] : NULL;
    uint16_t replacement = (uint16_t)(bpe_size(m) - 1);
    uint64_t remaining = *length, written = 0;
    int pending = 0;
    for (;;) {
        size_t width_bytes = r ? sizeof(uint16_t) : 1;
        size_t want = remaining < BLOCK ? (size_t)remaining + 1 : BLOCK;
        size_t bytes = fread(&input, 1, want * width_bytes, in);
        if (ferror(in) || bytes % width_bytes || (!bytes && !feof(in)))
            return BPE_IO;
        size_t got = bytes / width_bytes;
        if (got > remaining)
            return r ? BPE_IO : BPE_LIMIT;
        remaining -= got;
        if (!h) {  /* A base-only vocabulary still checks the full input. */
            if (!got)
                break;
            continue;
        }
        size_t n = 0;
        for (size_t i = 0; i < got; ++i) {
            if (!r) {
                ids[n++] = input.bytes[i];
                continue;
            }
            uint16_t id = input.ids[i];
            if (id >= replacement)
                return BPE_IO;
            if (pending && id == r->right) {
                ids[n++] = replacement;
                pending = 0;
            } else {
                if (pending)
                    ids[n++] = r->left;
                pending = id == r->left;
                if (!pending)
                    ids[n++] = id;
            }
        }
        if (!got && r && pending)
            ids[n++] = r->left;
        for (size_t i = 0; i < n; ++i) {
            if (previous != UINT32_MAX && eligible(m, (uint16_t)previous, ids[i])) {
                bpe_status s = increment(h, pair_key((uint16_t)previous, ids[i]), limit);
                if (s != BPE_OK)
                    return s;
            }
            previous = ids[i];
        }
        if (spool && n && (fwrite(ids, sizeof *ids, n, spool) != n || ferror(spool)))
            return BPE_IO;
        written += n; /* Merging never increases the consumed input count. */
        if (!got)
            break;
    }
    if (r && remaining)
        return BPE_IO;
    *length = written;
    return BPE_OK;
}

bpe_status bpe_train_stream(FILE *source, uint32_t vocab, uint32_t min_freq,
                            uint64_t max_bytes, uint32_t max_pairs, bpe_model **out)
{
    if (!out)
        return BPE_INVALID;
    *out = NULL;
    if (!source || vocab < BASE || vocab > MAX_VOCAB || !min_freq ||
        min_freq > INT32_MAX || !max_pairs || max_pairs > MIB)
        return BPE_INVALID;
    if (ferror(source))
        return BPE_IO;
    bpe_model *m = new_model(vocab - BASE);
    if (!m)
        return BPE_NOMEM;

    uint64_t length = max_bytes ? max_bytes : UINT64_MAX;
    bpe_status status = BPE_OK;
    FILE *in = source;
    for (;;) {
        histogram h = {0};
        int need_spool = bpe_size(m) + 1 < vocab;
        FILE *next = need_spool ? tmpfile() : NULL;
        if (need_spool && !next)
            status = BPE_IO;
        else
            status = stream_pass(in, next, m, &length, vocab == BASE ? NULL : &h, max_pairs);
        if (in != source && fclose(in))
            status = BPE_IO;
        in = next;
        pair_count best = {0};
        for (size_t i = 0; i < h.capacity; ++i) {
            pair_count p = h.slots[i];
            if (p.frequency > best.frequency ||
                (p.frequency == best.frequency && p.key < best.key))
                best = p;
        }
        free(h.slots);
        if (status != BPE_OK || best.frequency < min_freq)
            break;
        append_rule(m, (uint16_t)(best.key >> 16), (uint16_t)best.key);
        if (!in)
            break;
        if (fflush(in) || fseek(in, 0, SEEK_SET)) {
            status = BPE_IO;
            break;
        }
    }
    if (in && fclose(in))
        status = BPE_IO;
    if (status != BPE_OK) {
        free(m);
        return status;
    }
    *out = m;
    return BPE_OK;
}

bpe_status bpe_encode(const bpe_model *m, const uint8_t *data, size_t n,
                      uint16_t **out, size_t *count)
{
    if (out)
        *out = NULL;
    if (count)
        *count = 0;
    if (!m || (!data && n) || !out || !count)
        return BPE_INVALID;
    if (n > MAX_IDS)
        return BPE_LIMIT;
    uint16_t *ids = copy_bytes(data, n);
    if (!ids && n)
        return BPE_NOMEM;
    size_t budget = PAIR_BUDGET;
    for (size_t i = 0; i < m->count && n >= 2; ++i) {
        if (n - 1 > budget) {
            free(ids);
            return BPE_LIMIT;
        }
        budget -= n - 1;
        n = replace_pair(ids, n, m->rules[i], (uint16_t)(BASE + i));
    }
    *out = ids;
    *count = n;
    return BPE_OK;
}

bpe_status bpe_decode(const bpe_model *m, const uint16_t *ids, size_t count,
                      uint8_t **out, size_t *n)
{
    if (out)
        *out = NULL;
    if (n)
        *n = 0;
    if (!m || (!ids && count) || !out || !n)
        return BPE_INVALID;
    if (count > MAX_IDS)
        return BPE_LIMIT;
    if (count == 0)
        return BPE_OK;
    size_t length = 0;
    for (size_t i = 0; i < count; ++i) {
        if (ids[i] >= bpe_size(m))
            return BPE_INVALID;
        length += width(m, ids[i]);
        if (length > MAX_OUTPUT)
            return BPE_LIMIT;
    }
    uint8_t *data = malloc(length);
    if (!data)
        return BPE_NOMEM;
    size_t written = 0;
    for (size_t i = 0; i < count; ++i) {
        /* Every pending subtree represents at least one byte of this piece. */
        uint16_t stack[MAX_PIECE];
        stack[0] = ids[i];
        size_t top = 1;
        while (top) {
            uint16_t id = stack[--top];
            if (id < BASE) {
                data[written++] = (uint8_t)id;
            } else {
                rule r = m->rules[id - BASE];
                stack[top++] = r.right;
                stack[top++] = r.left;
            }
        }
    }
    *out = data;
    *n = length;
    return BPE_OK;
}

/* BPE1 stores little-endian integers, never a native structure image. */
static uint32_t read32(const uint8_t *p)
{
    return p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static void write32(uint8_t *p, uint32_t x)
{
    for (unsigned i = 0; i < 4; ++i)
        p[i] = (uint8_t)(x >> (8 * i));
}

static uint32_t checksum(const uint8_t *p, size_t n)
{
    uint32_t crc = UINT32_MAX;
    for (size_t i = 0; i < n; ++i) {
        crc ^= p[i];
        for (unsigned bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ ((crc & 1u) ? 0xedb88320u : 0u);
    }
    return ~crc;
}

bpe_status bpe_dump(const bpe_model *m, uint8_t **out, size_t *n)
{
    if (out)
        *out = NULL;
    if (n)
        *n = 0;
    if (!m || !out || !n)
        return BPE_INVALID;
    size_t length = 12 + 4 * m->count;
    uint8_t *data = malloc(length);
    if (!data)
        return BPE_NOMEM;
    memcpy(data, "BPE1", 4);
    write32(data + 4, (uint32_t)m->count);
    for (size_t i = 0; i < m->count; ++i) {
        rule r = m->rules[i];
        write32(data + 8 + 4 * i, r.left | ((uint32_t)r.right << 16));
    }
    write32(data + length - 4, checksum(data, length - 4));
    *n = length;
    *out = data;
    return BPE_OK;
}

bpe_status bpe_load(const uint8_t *data, size_t n, bpe_model **out)
{
    if (!out)
        return BPE_INVALID;
    *out = NULL;
    if (!data || n < 12 || memcmp(data, "BPE1", 4))
        return BPE_INVALID;
    size_t count = read32(data + 4);
    if (count > MAX_VOCAB - BASE || n != 12 + 4 * count ||
        read32(data + n - 4) != checksum(data, n - 4))
        return BPE_INVALID;

    bpe_model *m = new_model(count);
    uint32_t *keys = count ? malloc(2 * count * sizeof *keys) : NULL;
    if (!m || (count && !keys)) {
        free(m);
        free(keys);
        return BPE_NOMEM;
    }
    for (size_t i = 0; i < count; ++i) {
        uint32_t pair = read32(data + 8 + 4 * i);
        uint16_t a = (uint16_t)pair, b = (uint16_t)(pair >> 16);
        if (a >= BASE + i || b >= BASE + i || !eligible(m, a, b))
            goto invalid;
        append_rule(m, a, b);
        keys[i] = pair;
    }
    sort_pairs(keys, count);
    for (size_t i = 1; i < count; ++i)
        if (keys[i] == keys[i - 1])
            goto invalid;
    free(keys);
    *out = m;
    return BPE_OK;

invalid:
    free(keys);
    free(m);
    return BPE_INVALID;
}
