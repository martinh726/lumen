#include <gtest/gtest.h>

#include <filesystem>

#include "loader.hpp"

// Needs models/gpt2.bin from scripts/export_gpt2.py, skips if it's missing (like in CI).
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
