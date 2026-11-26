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
    // TODO: read the header and tensors, format is in docs/format.md
    (void)path;
    throw std::runtime_error("load_bin is not implemented yet");
}

}  // namespace lumen
