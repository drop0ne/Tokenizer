#ifndef TOKENIZER_UNICODE_H
#define TOKENIZER_UNICODE_H

#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
#define UT_INLINE inline
#else
#define UT_INLINE static inline
#endif

/* Private C11 / C++17 helpers. No locale, allocation, or global mutable state. */
enum ut_class {
    UT_LETTER, UT_MARK, UT_DIGIT, UT_SPACE, UT_PUNCT, UT_SYMBOL, UT_OTHER,
    UT_INVALID, UT_END
};

UT_INLINE enum ut_class ut_category(uint32_t cp)
{
    /* Each boundary starts a new category. The first one starts at U+0000. */
    static const struct {
        uint32_t first;
        enum ut_class kind;
    } ranges[] = {
#include "categories.inc"
    };
    size_t lo = 0, hi = sizeof ranges / sizeof ranges[0];
    while (hi - lo > 1) {
        const size_t mid = lo + (hi - lo) / 2;
        if (cp < ranges[mid].first)
            hi = mid;
        else
            lo = mid;
    }
    return ranges[lo].kind;
}

/* Decode one scalar or leave the cursor unchanged on EOF or malformed input. */
UT_INLINE enum ut_class ut_read(const char *data, size_t size, size_t offset,
                                    uint32_t *cp, size_t *next)
{
    *next = offset;
    *cp = 0;
    if (offset >= size)
        return UT_END;

    const unsigned char lead = (unsigned char)data[offset];
    size_t length;
    uint32_t value;
    if (lead <= 0x7f) {
        length = 1;
        value = lead;
    } else if (lead >= 0xc2 && lead <= 0xdf) {
        length = 2;
        value = lead & 0x1fu;
    } else if (lead >= 0xe0 && lead <= 0xef) {
        length = 3;
        value = lead & 0x0fu;
    } else if (lead >= 0xf0 && lead <= 0xf4) {
        length = 4;
        value = lead & 0x07u;
    } else {
        return UT_INVALID;
    }

    if (length > size - offset)
        return UT_INVALID;
    for (size_t i = 1; i < length; ++i) {
        const unsigned char byte = (unsigned char)data[offset + i];
        if ((byte & 0xc0u) != 0x80u)
            return UT_INVALID;
        value = (value << 6) | (byte & 0x3fu);
    }
    /* Two-byte overlong encodings were excluded by the lead check. */
    if ((length == 3 && value < 0x800u) ||
        (length == 4 && value < 0x10000u) ||
        (value >= 0xd800u && value <= 0xdfffu) || value > 0x10ffffu)
        return UT_INVALID;

    *cp = value;
    *next = offset + length;
    return ut_category(value);
}
#undef UT_INLINE
#endif
