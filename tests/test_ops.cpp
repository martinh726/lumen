#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "ops.hpp"

// No model files needed: every expected value below is computed by hand.

TEST(Ops, MatmulWithBias) {
    // x[2,3] @ w[3,2] + b[2]
    std::vector<float> x = {1, 2, 3, 4, 5, 6};
    std::vector<float> w = {1, 0, 0, 1, 1, 1};
    std::vector<float> b = {10, 20};
    std::vector<float> out(4);
    lumen::matmul(x.data(), w.data(), b.data(), out.data(), 2, 3, 2);
    // row0: [1+3, 2+3] + b = [14, 25]; row1: [4+6, 5+6] + b = [20, 31]
    EXPECT_FLOAT_EQ(out[0], 14);
    EXPECT_FLOAT_EQ(out[1], 25);
    EXPECT_FLOAT_EQ(out[2], 20);
    EXPECT_FLOAT_EQ(out[3], 31);
}

TEST(Ops, MatmulNoBias) {
    std::vector<float> x = {1, 2};
    std::vector<float> w = {3, 4};  // [2,1]
    float out = 0;
    lumen::matmul(x.data(), w.data(), nullptr, &out, 1, 2, 1);
    EXPECT_FLOAT_EQ(out, 11);
}

TEST(Ops, LayerNormZeroMeanUnitVar) {
    std::vector<float> x = {1, 2, 3, 4};
    std::vector<float> g(4, 1.0f), b(4, 0.0f), out(4);
    lumen::layernorm(x.data(), g.data(), b.data(), out.data(), 1, 4);
    // mean 2.5, var 1.25 -> (x-2.5)/sqrt(1.25+1e-5)
    const float s = 1.0f / std::sqrt(1.25f + 1e-5f);
    EXPECT_NEAR(out[0], -1.5f * s, 1e-6);
    EXPECT_NEAR(out[1], -0.5f * s, 1e-6);
    EXPECT_NEAR(out[2], 0.5f * s, 1e-6);
    EXPECT_NEAR(out[3], 1.5f * s, 1e-6);
}

TEST(Ops, LayerNormAppliesGammaBetaAndRowsIndependently) {
    std::vector<float> x = {1, 3, 10, 30};  // two rows of 2
    std::vector<float> g = {2, 2}, b = {1, 1}, out(4);
    lumen::layernorm(x.data(), g.data(), b.data(), out.data(), 2, 2);
    // Each row normalizes to ~[-1, +1], so out ~ [-1, 3] for both rows.
    EXPECT_NEAR(out[0], -1.0f, 1e-3);
    EXPECT_NEAR(out[1], 3.0f, 1e-3);
    EXPECT_NEAR(out[2], -1.0f, 1e-3);
    EXPECT_NEAR(out[3], 3.0f, 1e-3);
}

TEST(Ops, GeluKnownValues) {
    std::vector<float> x = {0.0f, 1.0f, -1.0f, 10.0f};
    std::vector<float> out(4);
    lumen::gelu(x.data(), out.data(), 4);
    EXPECT_NEAR(out[0], 0.0f, 1e-7);
    EXPECT_NEAR(out[1], 0.841192f, 1e-5);   // tanh-approx GELU(1)
    EXPECT_NEAR(out[2], -0.158808f, 1e-5);  // GELU(-1)
    EXPECT_NEAR(out[3], 10.0f, 1e-4);       // ~identity for large positive x
}

TEST(Ops, SoftmaxSumsToOneAndIsStable) {
    std::vector<float> x = {1000.0f, 1000.0f, 1000.0f, 0.0f, 1.0f, 2.0f};  // would overflow naively
    std::vector<float> out(6);
    lumen::softmax(x.data(), out.data(), 2, 3);
    EXPECT_NEAR(out[0], 1.0f / 3, 1e-6);
    EXPECT_NEAR(out[0] + out[1] + out[2], 1.0f, 1e-6);
    EXPECT_NEAR(out[3] + out[4] + out[5], 1.0f, 1e-6);
    EXPECT_LT(out[3], out[4]);
    EXPECT_LT(out[4], out[5]);
    EXPECT_NEAR(out[5], 0.665241f, 1e-5);
}

TEST(Ops, InPlaceIsAllowedForElementwiseKernels) {
    std::vector<float> x = {1.0f, 2.0f, 3.0f};
    lumen::softmax(x.data(), x.data(), 1, 3);
    EXPECT_NEAR(x[0] + x[1] + x[2], 1.0f, 1e-6);
}
