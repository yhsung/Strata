#include "qwen4mlx/gemv.h"
#include <cstdint>

namespace qwen4mlx {
namespace {
struct Args { uint32_t n_in, n_out, bits, group, scale_type, output_f16; };
}

mtl::Dispatch dispatch_gemv(const mtl::Pipeline& pipeline, const mtl::Buffer& packed,
                           const mtl::Buffer& scales, const mtl::Buffer& biases,
                           const mtl::Buffer& input, const mtl::Buffer& output,
                           int bits, int group, size_t n_in, size_t n_out, ScaleType type,
                           bool output_f16, size_t packed_offset,
                           size_t scales_offset, size_t biases_offset) {
    Args args{static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_out),
              static_cast<uint32_t>(bits), static_cast<uint32_t>(group),
              static_cast<uint32_t>(type), output_f16 ? 1u : 0u};
    mtl::Dispatch d;
    d.p = &pipeline;
    d.args = {mtl::Arg::B(packed, packed_offset), mtl::Arg::B(scales, scales_offset),
              mtl::Arg::B(biases, biases_offset), mtl::Arg::B(input),
              mtl::Arg::B(output), mtl::Arg::V(args)};
    d.grid[0] = static_cast<uint32_t>((n_out + 31) / 32);
    d.tg[0] = 32;
    return d;
}
}  // namespace qwen4mlx
