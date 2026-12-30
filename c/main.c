#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "tokenizer.h"
#include "../common/cli.h"

/* The input is a byte buffer, so it needs no terminating NUL. */
static int read_input(char **data, size_t *size)
{
    size_t capacity = 8192;
    for (;;) {
        char *grown = realloc(*data, capacity);
        if (!grown)
            return 1;
        *data = grown;
        *size += fread(*data + *size, 1, capacity - *size, stdin);
        if (*size < capacity)
            return ferror(stdin) != 0;
        if (capacity > SIZE_MAX / 2)
            return 1;
        capacity *= 2;
    }
}

static int print_token(tk_token token, void *context)
{
    return cli_print(token.kind, token.start, token.end, context);
}

int main(int argc, char **argv)
{
    int keep_space = 0;
    int options = cli_options(argc, argv, &keep_space);
    if (options != 0)
        return options == 1 ? 0 : 2;

    char *data = NULL;
    size_t size = 0;
    if (read_input(&data, &size)) {
        free(data);
        fputs("Could not read input into memory.\n", stderr);
        return 1;
    }

    size_t error_offset = 0;
    tk_status result = tk_tokenize(data, size, keep_space, print_token, data, &error_offset);
    free(data);
    if (result == TK_INVALID_UTF8)
        return cli_invalid(error_offset);
    if (result != TK_OK || fflush(stdout) == EOF) {
        fputs("Could not write output.\n", stderr);
        return 1;
    }
    return 0;
}
