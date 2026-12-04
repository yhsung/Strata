#pragma once

#include "mtl_rt.h"
#include "qwen4mlx/affine.h"
#include <cstddef>

namespace qwen4mlx {
mtl::Dispatch dispatch_gemv(const mtl::Pipeline& pipeline, const mtl::Buffer& packed,
                           const mtl::Buffer& scales, const mtl::Buffer& biases,
                           const mtl::Buffer& input, const mtl::Buffer& output,
                           int bits, int group, size_t n_in, size_t n_out, ScaleType type,
                           bool output_f16 = false, size_t packed_offset = 0,
                           size_t scales_offset = 0, size_t biases_offset = 0);
}
