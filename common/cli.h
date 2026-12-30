#ifndef TOKENIZER_CLI_H
#define TOKENIZER_CLI_H

#include <stddef.h>
#include <stdio.h>
#include <string.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

static inline int cli_options(int argc, char **argv, int *keep_space)
{
    *keep_space = 0;
    if (argc == 2 && strcmp(argv[1], "--help") == 0) {
        puts("Usage: tokenizer [--keep-space]\nRead UTF-8 stdin and emit JSON Lines.");
        return 1;
    }
    if (argc == 2 && strcmp(argv[1], "--keep-space") == 0)
        *keep_space = 1;
    else if (argc != 1) {
        fputs("Usage: tokenizer [--keep-space]\n", stderr);
        return 2;
    }
#ifdef _WIN32
    if (_setmode(_fileno(stdin), _O_BINARY) == -1 ||
        _setmode(_fileno(stdout), _O_BINARY) == -1) {
        perror("binary mode");
        return 2;
    }
#endif
    return 0;
}

static inline int cli_invalid(size_t offset)
{
    fprintf(stderr, "invalid UTF-8 at byte %zu\n", offset);
    return 2;
}

/* The input has already been validated. Emit UTF-8 directly, escaping JSON
   metacharacters and control bytes, including embedded zeroes. */
static inline int cli_print(const char *kind, size_t start, size_t end, const char *data)
{
    if (printf("{\"kind\":\"%s\",\"start\":%zu,\"end\":%zu,\"text\":\"",
               kind, start, end) < 0)
        return 1;
    for (size_t i = start; i < end; ++i) {
        const unsigned char c = (unsigned char)data[i];
        /* Match the short JSON escapes used by Python's standard library. */
        int escape = 0;
        switch (c) {
        case '\b': escape = 'b'; break;
        case '\t': escape = 't'; break;
        case '\n': escape = 'n'; break;
        case '\f': escape = 'f'; break;
        case '\r': escape = 'r'; break;
        case '"':  escape = '"'; break;
        case '\\': escape = '\\'; break;
        }
        if (escape) {
            if (putchar('\\') == EOF || putchar(escape) == EOF)
                return 1;
        } else if (c < 0x20u) {
            if (printf("\\u%04x", (unsigned int)c) < 0)
                return 1;
        } else if (putchar(c) == EOF)
            return 1;
    }
    return fputs("\"}\n", stdout) == EOF;
}
#endif
