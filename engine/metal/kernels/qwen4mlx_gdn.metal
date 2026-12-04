#include <metal_stdlib>
using namespace metal;

struct Q4MLXGdnArgs { uint channels, heads_k, heads_v, head_dim; float eps; };

// Depthwise causal convolution, SiLU, then the contiguous [q|k|v] split.
kernel void q4mlx_gdn_conv_split(device const float* input [[buffer(0)]],
                                 device const float* history [[buffer(1)]],
                                 device const float* weight [[buffer(2)]],
                                 device float* q [[buffer(3)]], device float* k [[buffer(4)]],
                                 device float* v [[buffer(5)]], constant Q4MLXGdnArgs& a [[buffer(6)]],
                                 uint c [[thread_position_in_grid]]) {
    if (c >= a.channels) return;
    float z = input[c] * weight[c * 4 + 3];
    for (uint tap = 0; tap < 3; ++tap) z = fma(history[c * 3 + tap], weight[c * 4 + tap], z);
    z = z / (1.0f + exp(-z));
    const uint key = 2 * a.heads_k * a.head_dim;
    if (c < key / 2) q[c] = z;
    else if (c < key) k[c - key / 2] = z;
    else v[c - key] = z;
}

// One thread normalizes one q/k coordinate. Epsilon is expressed in mean-RMS units.
kernel void q4mlx_gdn_normalize_qk(device const float* input [[buffer(0)]], device float* output [[buffer(1)]],
                                   constant uint& dim [[buffer(2)]], constant float& inv_scale [[buffer(3)]],
                                   constant float& eps [[buffer(4)]], uint h [[threadgroup_position_in_grid]],
                                   uint lane [[thread_position_in_threadgroup]]) {
    threadgroup float partial[32];
    float ss = 0.0f;
    for (uint i = lane; i < dim; i += 32) ss = fma(input[h * dim + i], input[h * dim + i], ss);
    ss = simd_sum(ss);
    if (lane == 0) partial[0] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rms = rsqrt(partial[0] / float(dim) + eps);
    for (uint i = lane; i < dim; i += 32) output[h * dim + i] = input[h * dim + i] * rms * inv_scale;
}

// Recurrent state is stored in FP32. Each output coordinate owns a matrix column; key/value mapping uses integer repeat.
kernel void q4mlx_gdn_step(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                           device const float* v [[buffer(2)]], device float* state [[buffer(3)]],
                           device float* y [[buffer(4)]], constant uint& heads_k [[buffer(5)]],
                           constant uint& heads_v [[buffer(6)]], constant uint& dim [[buffer(7)]],
                           uint2 gid [[thread_position_in_grid]]) {
    const uint h = gid.y, j = gid.x;
    if (h >= heads_v || j >= dim) return;
    const uint kh = h / (heads_v / heads_k);
    float kv = 0.0f;
    for (uint i = 0; i < dim; ++i) kv = fma(state[(h * dim + i) * dim + j], k[kh * dim + i], kv);
    const float delta = v[h * dim + j] - kv;
    float out = 0.0f;
    for (uint i = 0; i < dim; ++i) {
        device float& s = state[(h * dim + i) * dim + j];
        s = fma(s, 1.0f, k[kh * dim + i] * delta);
        out = fma(s, q[kh * dim + i], out);
    }
    y[h * dim + j] = out * rsqrt(float(dim));
}
