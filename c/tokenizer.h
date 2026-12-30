#ifndef TK_TOKENIZER_H
#define TK_TOKENIZER_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char *kind;  /* Static string: word, number, space, punct, symbol, other */
    size_t start, end; /* Half-open byte range [start, end) in the original input */
} tk_token;

typedef enum {
    TK_OK,
    TK_INVALID_UTF8,
    TK_STOPPED,
    TK_BAD_ARGUMENT
} tk_status;

/* Return zero to continue or nonzero to stop with TK_STOPPED. */
typedef int (*tk_callback)(tk_token token, void *context);

/*
 * Scan exactly size bytes, including embedded NULs. Keep the buffer unchanged
 * during the call. data may be NULL only for empty input. emit is required.
 * Set keep_space to nonzero to receive whitespace runs as well.
 *
 * Malformed UTF-8 causes TK_INVALID_UTF8 before the first callback and sets
 * *error_offset (if non-NULL) to the byte starting the first bad sequence.
 * On other returns error_offset is untouched. No heap allocation is needed.
 */
tk_status tk_tokenize(const char *data, size_t size, int keep_space,
                      tk_callback emit, void *context, size_t *error_offset);

#ifdef __cplusplus
}
#endif

#endif
