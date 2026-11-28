#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "loader.hpp"

// These tests need models/gpt2.bin, which you create with scripts/export_gpt2.py.
// If it's missing (for example in CI), the tests are skipped instead of failing.
static const char* kModel = "models/gpt2.bin";

#define REQUIRE_MODEL()                                                   \
    if (!std::filesystem::exists(kModel))                                 \
        GTEST_SKIP() << kModel << " not found; run scripts/export_gpt2.py"

TEST(Loader, ReadsGpt2Config) {
    REQUIRE_MODEL();
    lumen::BinFile f = lumen::load_bin(kModel);
    EXPECT_EQ(f.config.n_layer, 12u);
    EXPECT_EQ(f.config.n_head, 12u);
    EXPECT_EQ(f.config.n_embd, 768u);
    EXPECT_EQ(f.config.vocab_size, 50257u);
    EXPECT_EQ(f.config.n_ctx, 1024u);
}

TEST(Loader, TensorShapesMatchConfig) {
    REQUIRE_MODEL();
    lumen::BinFile f = lumen::load_bin(kModel);
    const lumen::Tensor& wte = f.get("wte.weight");
    ASSERT_EQ(wte.shape.size(), 2u);
    EXPECT_EQ(wte.shape[0], 50257u);
    EXPECT_EQ(wte.shape[1], 768u);
    EXPECT_EQ(wte.data.size(), wte.numel());
}

TEST(Loader, MissingFileThrows) {
    EXPECT_THROW(lumen::load_bin("does/not/exist.bin"), std::runtime_error);
}

// ---- Synthetic fixtures: these tests need no model files, so they run in CI. ----

namespace {

// Builds a tiny .bin file following docs/format.md and removes it on destruction.
class TempBin {
public:
    TempBin() : path_((std::filesystem::temp_directory_path() / ("lumen_test_" + std::to_string(counter_++) + ".bin")).string()) {}
    ~TempBin() { std::remove(path_.c_str()); }
    const std::string& path() const { return path_; }

    void write(const std::string& bytes) {
        std::ofstream f(path_, std::ios::binary);
        f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }

private:
    static inline int counter_ = 0;
    std::string path_;
};

void put_u32(std::string& b, uint32_t v) { b.append(reinterpret_cast<const char*>(&v), 4); }

void put_tensor(std::string& b, const std::string& name, const std::vector<uint32_t>& shape,
                const std::vector<float>& data) {
    put_u32(b, static_cast<uint32_t>(name.size()));
    b += name;
    put_u32(b, static_cast<uint32_t>(shape.size()));
    for (uint32_t d : shape) put_u32(b, d);
    b.append(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(float));
}

std::string header(uint32_t n_tensors, const char* magic = "LUMN", uint32_t version = 1) {
    std::string b(magic, 4);
    put_u32(b, version);
    for (uint32_t v : {2u, 4u, 8u, 100u, 16u}) put_u32(b, v);  // n_layer n_head n_embd vocab n_ctx
    put_u32(b, n_tensors);
    return b;
}

std::string valid_file() {
    std::string b = header(2);
    put_tensor(b, "a", {2, 3}, {1, 2, 3, 4, 5, 6});
    put_tensor(b, "b.bias", {2}, {-0.5f, 0.25f});
    return b;
}

}  // namespace

TEST(LoaderSynthetic, ParsesConfigAndTensors) {
    TempBin t;
    t.write(valid_file());
    lumen::BinFile f = lumen::load_bin(t.path());
    EXPECT_EQ(f.config.n_layer, 2u);
    EXPECT_EQ(f.config.n_head, 4u);
    EXPECT_EQ(f.config.n_embd, 8u);
    EXPECT_EQ(f.config.vocab_size, 100u);
    EXPECT_EQ(f.config.n_ctx, 16u);
    ASSERT_EQ(f.tensors.size(), 2u);

    const lumen::Tensor& a = f.get("a");
    EXPECT_EQ(a.shape, (std::vector<uint32_t>{2, 3}));
    EXPECT_EQ(a.data, (std::vector<float>{1, 2, 3, 4, 5, 6}));  // row-major order preserved
    EXPECT_EQ(f.get("b.bias").data, (std::vector<float>{-0.5f, 0.25f}));
}

TEST(LoaderSynthetic, MissingTensorThrows) {
    TempBin t;
    t.write(valid_file());
    lumen::BinFile f = lumen::load_bin(t.path());
    EXPECT_THROW(f.get("nope"), std::runtime_error);
}

TEST(LoaderSynthetic, BadMagicThrows) {
    TempBin t;
    t.write(header(0, "XXXX"));
    EXPECT_THROW(lumen::load_bin(t.path()), std::runtime_error);
}

TEST(LoaderSynthetic, BadVersionThrows) {
    TempBin t;
    t.write(header(0, "LUMN", 2));
    EXPECT_THROW(lumen::load_bin(t.path()), std::runtime_error);
}

TEST(LoaderSynthetic, EveryTruncationThrows) {
    // Cutting the file at any byte before the end must give an error, never a crash or silent success.
    std::string full = valid_file();
    TempBin t;
    for (size_t n = 0; n < full.size(); ++n) {
        t.write(full.substr(0, n));
        EXPECT_THROW(lumen::load_bin(t.path()), std::runtime_error) << "truncated at " << n;
    }
}

TEST(LoaderSynthetic, HugeShapeDoesNotAllocate) {
    std::string b = header(1);
    put_u32(b, 1);
    b += "x";
    put_u32(b, 2);
    put_u32(b, 4000000000u);
    put_u32(b, 4000000000u);
    TempBin t;
    t.write(b);
    EXPECT_THROW(lumen::load_bin(t.path()), std::runtime_error);
}

TEST(LoaderSynthetic, DuplicateNameThrows) {
    std::string b = header(2);
    put_tensor(b, "a", {1}, {1.0f});
    put_tensor(b, "a", {1}, {2.0f});
    TempBin t;
    t.write(b);
    EXPECT_THROW(lumen::load_bin(t.path()), std::runtime_error);
}
