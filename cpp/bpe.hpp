#ifndef TOKENIZER_CPP_BPE_HPP
#define TOKENIZER_CPP_BPE_HPP

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <istream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace bpe {

// A default model represents all 256 bytes. Additional IDs follow merge order.
// All inputs and outputs are raw bytes, including embedded NULs.
class Model {
    static_assert(CHAR_BIT == 8, "BPE1 needs 8-bit bytes");
    using Id = std::uint16_t;
    using Pair = std::pair<Id, Id>;
    using Ids = std::vector<Id>;
    static constexpr std::size_t max_piece = 256, max_ids = 4194304;
    static constexpr std::size_t max_output = 16777216, work_limit = 100000000;
    struct Rule { Pair pair; Id length; };
    std::vector<Rule> rules_;

    std::size_t length(Id id) const {
        return id < 256 ? 1 : rules_[id - 256].length;
    }

    static bool space(Id id) {
        return id == 32 || (id >= 9 && id <= 13);
    }

    bool eligible(Pair p) const {
        return !space(p.first) && !space(p.second) &&
               length(p.first) + length(p.second) <= max_piece;
    }

    void add(Pair p) {
        rules_.push_back({p, static_cast<Id>(length(p.first) + length(p.second))});
    }

    static Ids bytes(std::string_view data, std::size_t limit) {
        if (data.size() > limit) throw std::length_error("BPE input too large");
        Ids ids;
        ids.reserve(data.size());
        for (char ch : data) ids.push_back(static_cast<unsigned char>(ch));
        return ids;
    }

    static void charge(std::size_t count, std::size_t &budget) {
        if (count - 1 > budget) throw std::length_error("BPE work limit exceeded");
        budget -= count - 1;
    }

    // Consume the caller's stream once, including for a byte-only vocabulary.
    // Read at most one byte beyond the requested limit to detect an overflow.
    template<class Emit>
    static void scan(std::istream &source, std::uint64_t limit, Emit emit) {
        if (!limit) limit = UINT64_MAX;
        char block[8192];
        for (;;) {
            const auto want = limit < sizeof block ? static_cast<std::size_t>(limit) + 1
                                                   : sizeof block;
            try {
                source.read(block, static_cast<std::streamsize>(want));
            } catch (const std::ios_base::failure &) {
                if (!source.eof() || source.bad()) throw;  // EOF may throw by request.
            }
            if (source.bad() || (source.fail() && !source.eof()))
                throw std::runtime_error("BPE input read failed");
            const auto n = static_cast<std::size_t>(source.gcount());
            if (n > limit) throw std::length_error("BPE source byte limit exceeded");
            limit -= n;
            for (std::size_t i = 0; i < n; ++i) emit(static_cast<unsigned char>(block[i]));
            if (source.eof()) {
                // A custom streambuf can return a short block before actual EOF.
                if (source.rdbuf()->sgetc() == std::char_traits<char>::eof()) break;
                source.clear();
            }
            if (!n) throw std::runtime_error("BPE input made no progress");
        }
    }

    // Compact in place, consuming matching pairs from the left without overlap.
    static void merge(Ids &ids, Pair p, Id replacement) {
        std::size_t out = 0;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] == p.first && i + 1 < ids.size() && ids[i + 1] == p.second) {
                ids[out++] = replacement;
                ++i;
            } else {
                ids[out++] = ids[i];
            }
        }
        ids.resize(out);
    }

    static std::uint32_t crc32(std::string_view data) {
        std::uint32_t crc = 0xffffffffu;
        for (char ch : data) {
            crc ^= static_cast<unsigned char>(ch);
            for (int i = 0; i < 8; ++i)
                crc = (crc >> 1) ^ ((crc & 1u) ? 0xedb88320u : 0u);
        }
        return ~crc;
    }

public:
    std::size_t size() const noexcept { return 256 + rules_.size(); }

    static Model train(std::string_view data, std::uint32_t vocab = 512,
                       std::uint32_t min_freq = 2) {
        if (vocab < 256 || vocab > 65536 || !min_freq || min_freq > 2147483647u)
            throw std::invalid_argument("invalid BPE training parameters");
        Model model;
        auto ids = bytes(data, 1048576);
        auto budget = work_limit;
        while (ids.size() >= 2 && model.size() < vocab) {
            charge(ids.size(), budget);
            std::map<Pair, std::uint32_t> counts;
            for (std::size_t i = 1; i < ids.size(); ++i) {
                const Pair p{ids[i - 1], ids[i]};
                if (model.eligible(p)) ++counts[p];
            }
            // Sorted traversal retains the lexicographically first pair on ties.
            Pair best{};
            std::uint32_t frequency = 0;
            for (const auto &[pair, count] : counts) {
                if (count > frequency) {
                    best = pair;
                    frequency = count;
                }
            }
            if (frequency < min_freq) break;
            merge(ids, best, static_cast<Id>(model.size()));
            model.add(best);
        }
        return model;
    }

    // Exact out-of-core training. Each pass counts overlapping pairs as it
    // writes the token stream for the next pass. The last pass needs no file.
    // The caller owns source. max_bytes == 0 permits any uint64_t byte count.
    static Model train_stream(std::istream &source, std::uint32_t vocab = 512,
                              std::uint32_t min_freq = 2, std::uint64_t max_bytes = 0,
                              std::uint32_t max_pairs = 262144) {
        if (vocab < 256 || vocab > 65536 || !min_freq || min_freq > 2147483647u ||
            !max_pairs || max_pairs > 1048576)
            throw std::invalid_argument("invalid streaming BPE parameters");
        Model model;
        if (vocab == 256) {
            scan(source, max_bytes, [](Id) {});
            return model;
        }

        // The deleter covers exceptions. On success also check close errors.
        struct Cleanup {
            void operator()(std::FILE *file) const noexcept { std::fclose(file); }
        };
        using File = std::unique_ptr<std::FILE, Cleanup>;
        const auto close = [](File &file) {
            if (file && std::fclose(file.release()))
                throw std::runtime_error("BPE temporary file close failed");
        };
        File current;
        std::uint64_t remaining = 0;
        constexpr std::size_t block = 8192;
        Id input[block], output[block];
        while (model.size() < vocab) {
            const bool save = model.size() + 1 < vocab;
            File next(save ? std::tmpfile() : nullptr);
            if (save && !next) throw std::runtime_error("BPE temporary file unavailable");
            std::map<Pair, std::uint64_t> counts;
            std::uint64_t emitted = 0;
            std::size_t used = 0;
            Id previous = 0;
            const auto flush = [&] {
                if (used && std::fwrite(output, sizeof(Id), used, next.get()) != used)
                    throw std::runtime_error("BPE temporary file write failed");
                used = 0;
            };
            const auto emit = [&](Id id) {
                const Pair p{previous, id};
                if (emitted && model.eligible(p)) {
                    // Each count is bounded by the checked input length minus one.
                    ++counts[p];
                    if (counts.size() > max_pairs)
                        throw std::length_error("BPE distinct pair limit exceeded");
                }
                previous = id;
                ++emitted;
                if (save) {
                    output[used++] = id;
                    if (used == block) flush();
                }
            };

            if (!current) {
                scan(source, max_bytes, emit);
            } else {
                // Carry a possible left ID across block boundaries. A successful
                // match consumes both inputs and cannot overlap the next match.
                const Pair pair = model.rules_.back().pair;
                const auto replacement = static_cast<Id>(model.size() - 1);
                bool pending = false;
                while (remaining) {
                    const auto want = remaining < block ? static_cast<std::size_t>(remaining)
                                                        : block;
                    if (std::fread(input, sizeof(Id), want, current.get()) != want ||
                        std::ferror(current.get()))
                        throw std::runtime_error("BPE temporary file read failed");
                    remaining -= want;
                    for (std::size_t i = 0; i < want; ++i) {
                        const Id id = input[i];
                        if (id >= replacement)
                            throw std::runtime_error("invalid temporary BPE ID");
                        if (pending && id == pair.second) {
                            emit(replacement);
                            pending = false;
                        } else {
                            if (pending) emit(pair.first);
                            pending = id == pair.first;
                            if (!pending) emit(id);
                        }
                    }
                }
                if (pending) emit(pair.first);
                close(current);
            }
            flush();
            if (next && (std::fflush(next.get()) || std::ferror(next.get())))
                throw std::runtime_error("BPE temporary file flush failed");

            Pair best{};
            std::uint64_t frequency = 0;
            for (const auto &[p, count] : counts) {
                if (count > frequency) {
                    best = p;
                    frequency = count;
                }
            }
            if (frequency < min_freq) {
                close(next);
                break;
            }
            model.add(best);
            if (next && std::fseek(next.get(), 0, SEEK_SET))
                throw std::runtime_error("BPE temporary file seek failed");
            current = std::move(next);
            remaining = emitted;
        }
        return model;
    }

    std::vector<std::uint16_t> encode(std::string_view data) const {
        auto ids = bytes(data, max_ids);
        auto budget = work_limit;
        for (std::size_t i = 0; i < rules_.size() && ids.size() >= 2; ++i) {
            charge(ids.size(), budget);
            merge(ids, rules_[i].pair, static_cast<Id>(256 + i));
        }
        return ids;
    }

    std::string decode(const std::vector<std::uint16_t> &ids) const {
        if (ids.size() > max_ids) throw std::length_error("too many BPE IDs");
        std::size_t total = 0;
        for (Id id : ids) {
            if (id >= size()) throw std::invalid_argument("unknown BPE ID");
            total += length(id);
            if (total > max_output) throw std::length_error("BPE output too large");
        }
        std::string out;
        out.reserve(total);
        // Each pending ID emits at least one byte of the current piece.
        Id stack[max_piece];
        for (Id id : ids) {
            std::size_t n = 0;
            stack[n++] = id;
            while (n) {
                const auto next = stack[--n];
                if (next < 256) {
                    out.push_back(static_cast<char>(next));
                } else {
                    const auto p = rules_[next - 256].pair;
                    stack[n++] = p.second;
                    stack[n++] = p.first;
                }
            }
        }
        return out;
    }

    // BPE1 stores a little-endian merge count, ID pairs and a trailing CRC-32.
    std::string dump() const {
        std::string out = "BPE1";
        out.reserve(12 + 4 * rules_.size());
        const auto put = [&](std::uint32_t word) {
            for (unsigned shift = 0; shift < 32; shift += 8)
                out.push_back(static_cast<char>((word >> shift) & 255u));
        };
        put(static_cast<std::uint32_t>(rules_.size()));
        for (const auto &rule : rules_)
            put(rule.pair.first | (std::uint32_t{rule.pair.second} << 16));
        put(crc32(out));
        return out;
    }

    static Model load(std::string_view data) {
        if (data.size() < 12 || data.substr(0, 4) != "BPE1")
            throw std::invalid_argument("invalid BPE header");
        const auto get = [&](std::size_t pos) {
            std::uint32_t word = 0;
            for (unsigned shift = 0; shift < 32; shift += 8) {
                const auto byte = static_cast<unsigned char>(data[pos++]);
                word |= std::uint32_t{byte} << shift;
            }
            return word;
        };
        const auto count = get(4);
        if (count > 65536 - 256 || data.size() != 12 + 4 * count)
            throw std::invalid_argument("invalid BPE size");
        if (get(data.size() - 4) != crc32(data.substr(0, data.size() - 4)))
            throw std::invalid_argument("invalid BPE checksum");
        Model model;
        model.rules_.reserve(count);
        std::set<Pair> seen;
        for (std::size_t i = 0; i < count; ++i) {
            const auto word = get(8 + 4 * i);
            const Pair p{static_cast<Id>(word), static_cast<Id>(word >> 16)};
            if (p.first >= model.size() || p.second >= model.size() ||
                !model.eligible(p) || !seen.insert(p).second)
                throw std::invalid_argument("invalid BPE merge");
            model.add(p);
        }
        return model;
    }
};

}  // namespace bpe

#endif
