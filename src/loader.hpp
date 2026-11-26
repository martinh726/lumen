#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace lumen {

// One tensor from a .bin file, its shape and its float values in row-major order.
struct Tensor {
    std::vector<uint32_t> shape;
    std::vector<float> data;

    // Total number of elements, all the dims multiplied together.
    size_t numel() const;
};

// Model settings, read from the file header.
struct Config {
    uint32_t n_layer = 0;
    uint32_t n_head = 0;
    uint32_t n_embd = 0;
    uint32_t vocab_size = 0;
    uint32_t n_ctx = 0;
};

// Everything in one .bin file, the config plus every tensor by name.
struct BinFile {
    Config config;
    std::map<std::string, Tensor> tensors;

    // Gets a tensor by name, throws if it's not there.
    const Tensor& get(const std::string& name) const;
};

// Loads a .bin file (format is in docs/format.md), throws if the file is missing or broken.
BinFile load_bin(const std::string& path);

}  // namespace lumen
