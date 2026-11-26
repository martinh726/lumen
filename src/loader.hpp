#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace lumen {

// One tensor read from a .bin file: its shape and its float32 values (row-major).
struct Tensor {
    std::vector<uint32_t> shape;
    std::vector<float> data;

    // Total number of elements = product of shape.
    size_t numel() const;
};

// The model's hyperparameters, read from the file header.
struct Config {
    uint32_t n_layer = 0;
    uint32_t n_head = 0;
    uint32_t n_embd = 0;
    uint32_t vocab_size = 0;
    uint32_t n_ctx = 0;
};

// Everything in one .bin file.
struct BinFile {
    Config config;
    std::map<std::string, Tensor> tensors;

    // Returns the tensor with this name, or throws std::runtime_error if it is missing.
    const Tensor& get(const std::string& name) const;
};

// Reads a file in the format described in docs/format.md.
// Throws std::runtime_error if the file can't be opened or is malformed.
BinFile load_bin(const std::string& path);

}  // namespace lumen
