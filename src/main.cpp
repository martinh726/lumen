#include <cstdio>
#include <exception>

#include "loader.hpp"

int main(int argc, char** argv) {
    const char* model_path = argc > 1 ? argv[1] : "models/gpt2.bin";
    try {
        lumen::BinFile file = lumen::load_bin(model_path);
        const auto& c = file.config;
        std::printf("loaded %zu tensors: n_layer=%u n_head=%u n_embd=%u vocab=%u n_ctx=%u\n",
                    file.tensors.size(), c.n_layer, c.n_head, c.n_embd, c.vocab_size, c.n_ctx);
        // Later: tokenize argv[1], run the transformer, sample, print text.
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
