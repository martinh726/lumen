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

    // Read every tensor, each one is name then shape then the numbers.
    uint32_t n_tensors = read_u32("n_tensors");
    for (uint32_t i = 0; i < n_tensors; i++) {
        // Name length then the letters, over 1024 means the file is broken.
        uint32_t name_len = read_u32("name_len");
        if (name_len == 0 || name_len > 1024) throw std::runtime_error(path + ": bad tensor name length");
        std::string name(name_len, '\0');
        read_bytes(name.data(), name_len, "tensor name");

        // How many dimensions then the size of each one, like 2 -> [50257, 768].
        uint32_t ndim = read_u32("ndim");
        if (ndim > 8) throw std::runtime_error(path + ": too many dimensions for " + name);
        Tensor t;
        t.shape.resize(ndim);
        read_bytes(t.shape.data(), ndim * sizeof(uint32_t), "tensor shape");

        // Make room for all the numbers then read them in one go, this is why it's fast.
        t.data.resize(t.numel());
        read_bytes(t.data.data(), t.data.size() * sizeof(float), "tensor data");

        // Save it under its name, std::move hands it over instead of copying it.
        out.tensors.emplace(std::move(name), std::move(t));
    }

    // Should be at the end of the file now, leftover bytes mean something went wrong.
    if (f.peek() != std::ifstream::traits_type::eof())
        throw std::runtime_error(path + ": unexpected data after last tensor");

    return out;
}

}  // namespace lumen
