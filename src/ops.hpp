#pragma once

#include <cstddef>

namespace lumen {

// All kernels work on raw row-major float32 buffers so they can be reused by the
// forward pass without copying. Shapes are passed explicitly.

// out[M,N] = x[M,K] @ w[K,N] + bias[N]. GPT-2 stores linear weights as [in, out],
// so there is no transpose. bias may be nullptr. out must not alias x or w.
void matmul(const float* x, const float* w, const float* bias, float* out,
            size_t M, size_t K, size_t N);

// Normalizes each of the `rows` rows of length `dim` to zero mean / unit variance,
// then scales by gamma and shifts by beta. GPT-2 uses eps = 1e-5.
// In-place (out == x) is allowed.
void layernorm(const float* x, const float* gamma, const float* beta, float* out,
               size_t rows, size_t dim, float eps = 1e-5f);

// GPT-2's GELU: the tanh approximation ("gelu_new"), not the exact erf version.
// In-place (out == x) is allowed.
void gelu(const float* x, float* out, size_t n);

// Numerically stable softmax over each row (subtracts the row max first).
// In-place (out == x) is allowed.
void softmax(const float* x, float* out, size_t rows, size_t dim);

}  // namespace lumen
