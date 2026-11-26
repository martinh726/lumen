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
    // YOUR TURN: implement this by following docs/format.md.
    //
    // Hints:
    //   std::ifstream f(path, std::ios::binary);
    //   f.read(reinterpret_cast<char*>(&value), sizeof(value));   // reads one uint32
    //   f.read(reinterpret_cast<char*>(vec.data()), n * sizeof(float));  // reads n floats
    //
    // Steps:
    //   1. Open the file; throw if it fails.
    //   2. Read 4 bytes and check they are "LUMN"; read version and check it is 1.
    //   3. Read the 5 config values into a Config.
    //   4. Read n_tensors, then for each tensor: name_len, name, ndim, shape, data.
    //   5. Check f is still good after each read, so a truncated file gives a clear error.
    (void)path;
    throw std::runtime_error("load_bin is not implemented yet");
}

}  // namespace lumen
