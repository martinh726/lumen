#include "loader.hpp"

#include <fstream>
#include <stdexcept>

namespace lumen {

size_t Tensor::numel() const {
    size_t n = 1;
    for (uint32_t d : shape) n *= d;
    return n;
}

const Tensor& BinFile::get(const std::string& name) const {
    auto it = tensors.find(name);
    if (it == tensors.end()) throw std::runtime_error("tensor not found: " + name);
    return it->second;
}

BinFile load_bin(const std::string& path) {
    // Open the file in binary mode, gives the bytes exactly as they are.
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("could not open " + path);

    // Reads bytes from the file into a variable, errors out if the file runs out.
    auto read_bytes = [&](void* dst, size_t bytes, const char* what) {
        f.read(static_cast<char*>(dst), static_cast<std::streamsize>(bytes));
        if (!f) throw std::runtime_error(path + ": file ended while reading " + what);
    };
    // Reads one number, always 4 bytes.
    auto read_u32 = [&](const char* what) {
        uint32_t v;
        read_bytes(&v, sizeof(v), what);
        return v;
    };

    // Check it starts with "LUMN" and is version 1, makes sure it's actually our file.
    char magic[4];
    read_bytes(magic, 4, "magic");
    if (std::string(magic, 4) != "LUMN") throw std::runtime_error(path + ": not a lumen file (bad magic)");

    uint32_t version = read_u32("version");
    if (version != 1) throw std::runtime_error(path + ": unsupported version " + std::to_string(version));

    // Model settings, has to be the same order Python wrote them or the numbers get mixed up.
    BinFile out;
    out.config.n_layer = read_u32("n_layer");
    out.config.n_head = read_u32("n_head");
    out.config.n_embd = read_u32("n_embd");
    out.config.vocab_size = read_u32("vocab_size");
    out.config.n_ctx = read_u32("n_ctx");

    return out;
}

}  // namespace lumen
