#include <metal_stdlib>
using namespace metal;

struct Q4MLXMoEArgs { uint experts, top_k; };

kernel void q4mlx_moe_route(device const float* logits [[buffer(0)]], device uint* ids [[buffer(1)]],
                             device float* weights [[buffer(2)]], constant Q4MLXMoEArgs& a [[buffer(3)]],
                             uint tid [[thread_position_in_grid]]) {
    if (tid != 0) return;
    float selected[8];
    bool used[256];
    for (uint i = 0; i < a.experts; ++i) used[i] = false;
    for (uint k = 0; k < a.top_k; ++k) {
        uint best = 0;
        float value = -INFINITY;
        for (uint e = 0; e < a.experts; ++e) {
            if (!used[e] && logits[e] > value) { best = e; value = logits[e]; }
        }
        used[best] = true;
        ids[k] = best;
        selected[k] = value;
    }
    float maximum = selected[0], sum = 0.0f;
    for (uint k = 1; k < a.top_k; ++k) maximum = max(maximum, selected[k]);
    for (uint k = 0; k < a.top_k; ++k) { weights[k] = exp(selected[k] - maximum); sum += weights[k]; }
    for (uint k = 0; k < a.top_k; ++k) weights[k] /= sum;
}

struct Q4MLXExpertArgs {
    uint n_in, n_out, group, bits, scale_type, words_per_expert, groups_per_expert, slot;
};
kernel void q4mlx_moe_expert_gemv(device const uint* packed [[buffer(0)]],
                                  device const uchar* scales [[buffer(1)]],
                                  device const uchar* biases [[buffer(2)]],
                                  device const uint* ids [[buffer(3)]], device const float* x [[buffer(4)]],
                                  device float* y [[buffer(5)]], constant Q4MLXExpertArgs& a [[buffer(6)]],
                                  uint row [[thread_position_in_grid]]) {
    if (row >= a.n_out) return;
    const uint expert = ids[a.slot];
    const uint words_per_row = a.n_in * a.bits / 32;
    const uint groups_per_row = a.n_in / a.group;
    const uint expert_words = expert * a.words_per_expert;
    const uint expert_groups = expert * a.groups_per_expert;
    float sum = 0.0f;
    for (uint g = 0; g < groups_per_row; ++g) {
        const uint group = row * groups_per_row + g;
        float scale = a.scale_type == 2
            ? as_type<float>(uint(reinterpret_cast<const device ushort*>(scales)[expert_groups + group]) << 16)
            : float(reinterpret_cast<const device half*>(scales)[expert_groups + group]);
        float bias = a.scale_type == 2
            ? as_type<float>(uint(reinterpret_cast<const device ushort*>(biases)[expert_groups + group]) << 16)
            : float(reinterpret_cast<const device half*>(biases)[expert_groups + group]);
        const uint start = g * a.group;
        for (uint i = start; i < start + a.group; ++i) {
            const uint bit = i * a.bits;
            const uint word = bit >> 5, shift = bit & 31;
            uint q;
            if (a.bits == 4) q = (packed[expert_words + row * words_per_row + (i >> 3)] >> ((i & 7) * 4)) & 15u;
            else if (a.bits == 8) q = (packed[expert_words + row * words_per_row + (i >> 2)] >> ((i & 3) * 8)) & 255u;
            else {
                const ulong pair = ulong(packed[expert_words + row * words_per_row + word]) |
                                   (ulong(packed[expert_words + row * words_per_row + word + 1]) << 32);
                q = uint((pair >> shift) & 31ul);
            }
            sum = fma(scale * float(q) + bias, x[i], sum);
        }
    }
    y[a.slot * a.n_out + row] = sum;
}

kernel void q4mlx_moe_swiglu(device const float* gate [[buffer(0)]], device const float* up [[buffer(1)]],
                             device float* hidden [[buffer(2)]], constant uint2& shape [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
    if (i >= shape.x * shape.y) return;
    const float g = gate[i], u = up[i];
    hidden[i] = (g / (1.0f + exp(-g))) * u;
}

kernel void q4mlx_moe_shared_gate(device const float* x [[buffer(0)]], device const float* weight [[buffer(1)]],
                                 device float* gate [[buffer(2)]], constant uint& n [[buffer(3)]],
                                 uint tid [[thread_position_in_grid]]) {
    if (tid != 0) return;
    float dot = 0.0f;
    for (uint i = 0; i < n; ++i) dot = fma(x[i], weight[i], dot);
    gate[0] = 1.0f / (1.0f + exp(-dot));
}

kernel void q4mlx_moe_combine(device const float* expert_y [[buffer(0)]],
                              device const float* weights [[buffer(1)]], device const float* shared_y [[buffer(2)]],
                              device const float* shared_gate [[buffer(3)]], device float* y [[buffer(4)]],
                              constant uint2& shape [[buffer(5)]], uint d [[thread_position_in_grid]]) {
    if (d >= shape.x) return;
    float sum = shared_gate[0] * shared_y[d];
    for (uint k = 0; k < shape.y; ++k) sum = fma(weights[k], expert_y[k * shape.x + d], sum);
    y[d] = sum;
}
