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
                       uint tile [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_threadgroup]]) {
    const uint words_per_row = args.n_in * args.bits / 32;
    const uint groups_per_row = args.n_in / args.group;
    const uint row_begin = tile * 32;
    const uint row_end = min(row_begin + 32, args.n_out);
    for (uint row = row_begin; row < row_end; ++row) {
        float partial = 0.0f;
        for (uint g = 0; g < groups_per_row; ++g) {
            const uint group_idx = row * groups_per_row + g;
            const float scale = q4mlx_to_float(scales, group_idx, args.scale_type);
            const float bias = q4mlx_to_float(biases, group_idx, args.scale_type);
            const uint begin = g * args.group;
            for (uint i = begin + lane; i < begin + args.group; i += 32) {
                const uint q = q4mlx_unpack(packed + row * words_per_row, i, args.bits);
                const float weight = q4mlx_round_scale(scale * float(q) + bias, args.scale_type);
                partial = fma(weight, input[i], partial);
            }
        }
        const float sum = simd_sum(partial);
        if (lane == 0) {
            if (args.output_f16) reinterpret_cast<device half*>(output)[row] = half(sum);
            else reinterpret_cast<device float*>(output)[row] = sum;
        }
    }
}

struct Q4MLXDirectArgs { uint n_in, n_out; };
kernel void q4mlx_gemv_bf16(device const ushort* packed [[buffer(0)]], device const float* input [[buffer(1)]],
                            device float* output [[buffer(2)]], constant Q4MLXDirectArgs& a [[buffer(3)]],
                            uint row [[thread_position_in_grid]]) {
    if (row >= a.n_out) return;
    float sum = 0.0f;
    const uint base = row * a.n_in;
    for (uint i = 0; i < a.n_in; ++i)
        sum = fma(as_type<float>(uint(packed[base + i]) << 16), input[i], sum);
    output[row] = sum;
}
