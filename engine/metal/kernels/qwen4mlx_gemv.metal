#include <metal_stdlib>
using namespace metal;


struct Q4MLXArgs {
    uint n_in;
    uint n_out;
    uint bits;
    uint group;
    uint scale_type;
    uint output_f16;
};

kernel void q4mlx_gemv(const device uint* packed [[buffer(0)]],
                       const device uchar* scales [[buffer(1)]],
                       const device uchar* biases [[buffer(2)]],
                       const device float* input [[buffer(3)]],
                       device uchar* output [[buffer(4)]],
                       constant Q4MLXArgs& args [[buffer(5)]],
                       uint row [[thread_position_in_grid]]) {
    if (row >= args.n_out) return;
    const uint words_per_row = args.n_in * args.bits / 32;
    const uint groups_per_row = args.n_in / args.group;
    float sum = 0.0f;
    for (uint i = 0; i < args.n_in; ++i) {
        const uint group_idx = row * groups_per_row + i / args.group;
        const float scale = q4mlx_to_float(scales, group_idx, args.scale_type);
        const float bias = q4mlx_to_float(biases, group_idx, args.scale_type);
        const uint q = q4mlx_unpack(packed + row * words_per_row, i, args.bits);
        const float weight = q4mlx_round_scale(scale * float(q) + bias, args.scale_type);
        sum = fma(weight, input[i], sum);
    }
    if (args.output_f16) reinterpret_cast<device half*>(output)[row] = half(sum);
    else reinterpret_cast<device float*>(output)[row] = sum;
}
