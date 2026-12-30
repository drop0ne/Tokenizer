#include "tokenizer.hpp"
#include "../common/cli.h"

#include <cstdio>
#include <exception>
#include <string>

int main(int argc, char **argv) {
    int keep_space = 0;
    const int status = cli_options(argc, argv, &keep_space);
    if (status != 0) {
        return status == 1 ? 0 : status;
    }

    try {
        std::string input;
        char buffer[8192];
        while (const auto count = std::fread(buffer, 1, sizeof buffer, stdin)) {
            input.append(buffer, count);
        }
        if (std::ferror(stdin)) {
            std::fputs("Could not read input into memory.\n", stderr);
            return 1;
        }

        // Finish decoding before emitting anything, including on malformed input.
        const auto tokens = tokenizer::tokenize(input, keep_space != 0);
        for (const auto &token : tokens) {
            if (cli_print(tokenizer::name(token.kind), token.start, token.end, input.data())) {
                std::fputs("Could not write output.\n", stderr);
                return 1;
            }
        }
        if (std::fflush(stdout) != 0) {
            std::fputs("Could not write output.\n", stderr);
            return 1;
        }
    } catch (const tokenizer::InvalidUtf8 &error) {
        return cli_invalid(error.offset);
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    return 0;
}
