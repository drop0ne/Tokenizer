#include "tokenizer.h"
#include "../common/unicode.h"

typedef struct {
    enum ut_class group;
    uint32_t cp;
    size_t next;
} scalar;

static scalar read_at(const char *data, size_t size, size_t pos)
{
    scalar s;
    s.group = ut_read(data, size, pos, &s.cp, &s.next);
    return s;
}

static size_t word_end(const char *data, size_t size, scalar previous)
{
    while (previous.next < size) {
        scalar s = read_at(data, size, previous.next);
        if (s.group == UT_LETTER || s.group == UT_MARK ||
            s.group == UT_DIGIT || s.cp == '_') {
            previous = s;
        } else if ((s.cp == '\'' || s.cp == 0x2019) &&
                   (previous.group == UT_LETTER || previous.group == UT_MARK)) {
            scalar after = read_at(data, size, s.next);
            if (after.group != UT_LETTER)
                break;
            previous = after;
        } else {
            break;
        }
    }
    return previous.next;
}

static size_t run_end(const char *data, size_t size, size_t pos, enum ut_class group)
{
    while (pos < size) {
        scalar s = read_at(data, size, pos);
        if (s.group != group)
            break;
        pos = s.next;
    }
    return pos;
}

static size_t number_end(const char *data, size_t size, size_t pos)
{
    pos = run_end(data, size, pos, UT_DIGIT);
    if (pos < size && data[pos] == '.') {
        size_t end = run_end(data, size, pos + 1, UT_DIGIT);
        if (end > pos + 1)
            return end;
    }
    return pos;
}

tk_status tk_tokenize(const char *data, size_t size, int keep_space,
                      tk_callback emit, void *context, size_t *error_offset)
{
    if ((!data && size != 0) || !emit)
        return TK_BAD_ARGUMENT;

    /* Validate before emitting anything, even if the caller would stop early. */
    for (size_t pos = 0; pos < size;) {
        scalar s = read_at(data, size, pos);
        if (s.group == UT_INVALID) {
            if (error_offset)
                *error_offset = pos;
            return TK_INVALID_UTF8;
        }
        pos = s.next;
    }

    size_t pos = 0;
    while (pos < size) {
        scalar s = read_at(data, size, pos);
        tk_token token = {"other", pos, s.next};
        if (s.group == UT_LETTER || s.cp == '_') {
            token.kind = "word";
            token.end = word_end(data, size, s);
        } else if (s.group == UT_DIGIT) {
            token.kind = "number";
            token.end = number_end(data, size, s.next);
        } else if (s.group == UT_SPACE) {
            token.kind = "space";
            token.end = run_end(data, size, s.next, UT_SPACE);
        } else if (s.group == UT_PUNCT) {
            token.kind = "punct";
        } else if (s.group == UT_SYMBOL) {
            token.kind = "symbol";
        }
        pos = token.end;
        if (s.group != UT_SPACE || keep_space) {
            if (emit(token, context) != 0)
                return TK_STOPPED;
        }
    }
    return TK_OK;
}
