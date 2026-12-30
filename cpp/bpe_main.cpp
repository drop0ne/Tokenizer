#include "bpe.hpp"
#include "../common/bpe_cli.h"
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

static int execute(const request *r) {
    try {
        const std::string_view input = r->input ?
            std::string_view(reinterpret_cast<const char *>(r->input), r->length) :
            std::string_view{};
        if (r->op == TRAIN_STREAM) {
            const auto model = bpe::Model::train_stream(std::cin, r->vocab, r->min_freq);
            if (std::ferror(stdin)) return IO_ERROR;
            const auto data = model.dump();
            return write_bytes(data.data(), data.size());
        }
        if (r->op == TRAIN) {
            const auto data = bpe::Model::train(input, r->vocab, r->min_freq).dump();
            return write_bytes(data.data(), data.size());
        }
        const auto model = bpe::Model::load(
            {reinterpret_cast<const char *>(r->model), r->model_len});
        if (r->op == ENCODE) {
            const auto ids = model.encode(input);
            return write_ids(ids.data(), ids.size());
        }
        if (r->op == DECODE) {
            const std::vector<uint16_t> ids(r->ids, r->ids + r->count);
            const auto data = model.decode(ids);
            return write_bytes(data.data(), data.size());
        }
        for (size_t i = 0; i < model.size(); ++i) {
            const auto id = static_cast<uint16_t>(i);
            const auto piece = model.decode({id});
            if (write_piece(id, reinterpret_cast<const uint8_t *>(piece.data()), piece.size()))
                return IO_ERROR;
        }
        return 0;
    } catch (const std::invalid_argument &) {
        return BAD_INPUT;
    } catch (const std::length_error &) {
        return LIMIT;
    } catch (const std::exception &) {
        return IO_ERROR;
    }
}

int main(int argc, char **argv) { return run_cli(argc, argv, execute); }
