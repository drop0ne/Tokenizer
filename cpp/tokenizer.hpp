#ifndef TOKENIZER_CPP_TOKENIZER_HPP
#define TOKENIZER_CPP_TOKENIZER_HPP

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../common/unicode.h"

namespace tokenizer {

enum class Kind { word, number, space, punct, symbol, other };

constexpr const char *name(Kind kind) noexcept {
    switch (kind) {
        case Kind::word:   return "word";
        case Kind::number: return "number";
        case Kind::space:  return "space";
        case Kind::punct:  return "punct";
        case Kind::symbol: return "symbol";
        case Kind::other:  return "other";
    }
    return "other";
}

struct Token {
    Kind kind;
    std::size_t start, end;  // Half-open byte range in the original UTF-8 input.

    // The returned view is valid only while the source storage is still valid.
    std::string_view text(std::string_view source) const {
        return source.substr(start, end - start);
    }
};

struct InvalidUtf8 : std::invalid_argument {
    std::size_t offset;

    explicit InvalidUtf8(std::size_t pos)
        : std::invalid_argument("invalid UTF-8 at byte " + std::to_string(pos)),
          offset(pos) {}
};

// Tokens store offsets only. Throws InvalidUtf8 on the first malformed sequence.
inline std::vector<Token> tokenize(std::string_view input, bool keep_space = false) {
    struct Scalar {
        std::size_t start, end;
        std::uint32_t value;
        ut_class type;
    };
    const auto read = [input](std::size_t pos) {
        Scalar c{};
        c.start = pos;
        c.type = ut_read(input.data(), input.size(), pos, &c.value, &c.end);
        if (c.type == UT_INVALID) {
            throw InvalidUtf8(pos);
        }
        return c;
    };

    std::vector<Token> result;
    Scalar c = read(0);
    const auto advance = [&] { c = read(c.end); };
    while (c.type != UT_END) {
        const auto start = c.start;
        Kind kind;
        if (c.type == UT_LETTER || c.value == U'_') {
            kind = Kind::word;
            do {
                const bool can_join = c.type == UT_LETTER || c.type == UT_MARK;
                advance();
                // Only consume an internal apostrophe with a letter on its right.
                if (can_join && (c.value == U'\'' || c.value == U'\u2019') &&
                    read(c.end).type == UT_LETTER) {
                    advance();
                }
            } while (c.type == UT_LETTER || c.type == UT_MARK ||
                     c.type == UT_DIGIT || c.value == U'_');
        } else if (c.type == UT_DIGIT) {
            kind = Kind::number;
            while (c.type == UT_DIGIT) {
                advance();
            }
            if (c.value == U'.' && read(c.end).type == UT_DIGIT) {
                advance();
                while (c.type == UT_DIGIT) {
                    advance();
                }
            }
        } else if (c.type == UT_SPACE) {
            while (c.type == UT_SPACE) {
                advance();
            }
            if (!keep_space) {
                continue;
            }
            kind = Kind::space;
        } else {
            kind = c.type == UT_PUNCT ? Kind::punct :
                   c.type == UT_SYMBOL ? Kind::symbol : Kind::other;
            advance();
        }
        result.push_back({kind, start, c.start});
    }
    return result;
}

}  // namespace tokenizer

#endif
