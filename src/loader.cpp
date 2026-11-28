#include "loader.hpp"

#include <bit>
#include <cstring>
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

namespace {

// Reads exactly n bytes or throws, so a truncated file gives a clear error instead of garbage.
void read_bytes(std::ifstream& f, void* dst, size_t n, const char* what) {
    f.read(static_cast<char*>(dst), static_cast<std::streamsize>(n));
    if (!f || static_cast<size_t>(f.gcount()) != n)
        throw std::runtime_error(std::string("unexpected end of file while reading ") + what);
}

// The format is little-endian; we read the raw bytes directly, which is correct on
// little-endian hosts (x86, ARM). Fail loudly rather than silently misread on a big-endian one.
static_assert(std::endian::native == std::endian::little, "loader assumes a little-endian host");

uint32_t read_u32(std::ifstream& f, const char* what) {
    uint32_t v = 0;
    read_bytes(f, &v, sizeof(v), what);
    return v;
}

}  // namespace

BinFile load_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open file: " + path);

    char magic[4];
    read_bytes(f, magic, sizeof(magic), "magic");
    if (std::memcmp(magic, "LUMN", 4) != 0) throw std::runtime_error("bad magic (not a lumen .bin file): " + path);

    uint32_t version = read_u32(f, "version");
    if (version != 1) throw std::runtime_error("unsupported version " + std::to_string(version));

    BinFile out;
    out.config.n_layer = read_u32(f, "n_layer");
    out.config.n_head = read_u32(f, "n_head");
    out.config.n_embd = read_u32(f, "n_embd");
    out.config.vocab_size = read_u32(f, "vocab_size");
    out.config.n_ctx = read_u32(f, "n_ctx");
    uint32_t n_tensors = read_u32(f, "n_tensors");

    for (uint32_t t = 0; t < n_tensors; ++t) {
        // Sanity limits stop a corrupt length field from triggering a huge allocation.
        uint32_t name_len = read_u32(f, "name_len");
        if (name_len == 0 || name_len > 1024) throw std::runtime_error("implausible tensor name length");
        std::string name(name_len, '\0');
        read_bytes(f, name.data(), name_len, "tensor name");

        uint32_t ndim = read_u32(f, "ndim");
        if (ndim == 0 || ndim > 8) throw std::runtime_error("implausible ndim for tensor " + name);

        Tensor tensor;
        tensor.shape.resize(ndim);
        for (uint32_t& d : tensor.shape) d = read_u32(f, "shape");

        // Check the payload fits in what's left of the file before allocating for it.
        size_t numel = tensor.numel();
        auto here = f.tellg();
        f.seekg(0, std::ios::end);
        auto end = f.tellg();
        f.seekg(here);
        if (numel > static_cast<size_t>(end - here) / sizeof(float))
            throw std::runtime_error("tensor " + name + " is larger than the remaining file (truncated?)");

        tensor.data.resize(numel);
        read_bytes(f, tensor.data.data(), numel * sizeof(float), name.c_str());

        if (!out.tensors.emplace(name, std::move(tensor)).second)
            throw std::runtime_error("duplicate tensor name: " + name);
    }
    return out;
}

}  // namespace lumen
