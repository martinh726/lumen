#include "ops.hpp"

#include <algorithm>
#include <cmath>

namespace lumen {

void matmul(const float* x, const float* w, const float* bias, float* out,
            size_t M, size_t K, size_t N) {
    for (size_t i = 0; i < M; ++i) {
        float* o = out + i * N;
        for (size_t j = 0; j < N; ++j) o[j] = bias ? bias[j] : 0.0f;
        // i-k-j loop order: the inner loop walks w and out contiguously (cache friendly).
        for (size_t k = 0; k < K; ++k) {
            const float xv = x[i * K + k];
            const float* wr = w + k * N;
            for (size_t j = 0; j < N; ++j) o[j] += xv * wr[j];
        }
    }
}

void layernorm(const float* x, const float* gamma, const float* beta, float* out,
               size_t rows, size_t dim, float eps) {
    for (size_t r = 0; r < rows; ++r) {
        const float* xr = x + r * dim;
        float* o = out + r * dim;
        // Accumulate in double: cheap, and keeps us well inside the 1e-5 target.
        double mean = 0.0;
        for (size_t i = 0; i < dim; ++i) mean += xr[i];
        mean /= static_cast<double>(dim);
        double var = 0.0;
        for (size_t i = 0; i < dim; ++i) {
            const double d = xr[i] - mean;
            var += d * d;
        }
        var /= static_cast<double>(dim);  // biased variance, as in PyTorch
        const float inv = static_cast<float>(1.0 / std::sqrt(var + eps));
        for (size_t i = 0; i < dim; ++i)
            o[i] = (xr[i] - static_cast<float>(mean)) * inv * gamma[i] + beta[i];
    }
}

void gelu(const float* x, float* out, size_t n) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    for (size_t i = 0; i < n; ++i) {
        const float v = x[i];
        out[i] = 0.5f * v * (1.0f + std::tanh(kSqrt2OverPi * (v + 0.044715f * v * v * v)));
    }
}

void softmax(const float* x, float* out, size_t rows, size_t dim) {
    for (size_t r = 0; r < rows; ++r) {
        const float* xr = x + r * dim;
        float* o = out + r * dim;
        const float mx = *std::max_element(xr, xr + dim);
        float sum = 0.0f;
        for (size_t i = 0; i < dim; ++i) {
            o[i] = std::exp(xr[i] - mx);  // subtracting max avoids overflow in exp
            sum += o[i];
        }
        for (size_t i = 0; i < dim; ++i) o[i] /= sum;
    }
}

}  // namespace lumen
