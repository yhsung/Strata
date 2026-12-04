#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>

namespace qwen4mlx {
enum class ScaleType { F32, F16, BF16 };

namespace affine {
// Dequantize one row whose input dimension is divisible by the MLX group size.
std::vector<float> dequant(const uint32_t* packed, const void* scales, const void* biases,
                           ScaleType scale_type, int bits, int group, size_t n);
}  // namespace affine
}  // namespace qwen4mlx
