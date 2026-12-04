#include <metal_stdlib>
using namespace metal;

// One group per stream: this is a grouped RMSNorm, not a norm over the concatenated 8192 values.
kernel void q4mlx_hc_norm(device const float* x [[buffer(0)]], device const float* weight [[buffer(1)]],
                          device float* y [[buffer(2)]], constant uint& hidden [[buffer(3)]],
                          constant float& eps [[buffer(4)]], uint stream [[threadgroup_position_in_grid]],
                          uint lane [[thread_position_in_threadgroup]]) {
    threadgroup float partial[32];
    float ss = 0.0f;
    for (uint d = lane; d < hidden; d += 32) ss = fma(x[stream * hidden + d], x[stream * hidden + d], ss);
    ss = simd_sum(ss);
    if (lane == 0) partial[0] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = rsqrt(partial[0] / float(hidden) + eps);
    for (uint d = lane; d < hidden; d += 32) y[stream * hidden + d] = x[stream * hidden + d] * weight[stream * hidden + d] * scale;
}

// `down` has 260 rows: first 256 low-rank rows and the final four injection rows.
kernel void q4mlx_hc_mix(device const float* normed [[buffer(0)]], device const float* down [[buffer(1)]],
                         device const float* up [[buffer(2)]], device float* mixed [[buffer(3)]],
                         device float* inject [[buffer(4)]], constant uint& hidden [[buffer(5)]],
                         uint d [[thread_position_in_grid]]) {
    if (d >= hidden) return;
    float value = 0.0f;
    for (uint c = 0; c < 4; ++c) {
        float lo = 0.0f;
        for (uint i = 0; i < 4 * hidden; ++i) lo = fma(down[i], normed[i], lo);
        lo = lo / 4.0f;
        lo = lo / (1.0f + exp(-lo));
        const float gate = 1.0f / (1.0f + exp(-up[c * 256 + (d & 255)] * lo));
        value = fma(gate, normed[c * hidden + d], value);
    }
    mixed[d] = value * 0.25f;
    if (d < 4) {
        float z = 0.0f;
        for (uint i = 0; i < 4 * hidden; ++i) z = fma(down[(256 + d) * 4 * hidden + i], normed[i], z);
        inject[d] = 2.0f / (1.0f + exp(-z / 4.0f));
    }
}

kernel void q4mlx_hc_combine(device const float* residual [[buffer(0)]], device const float* inject [[buffer(1)]],
                             device const float* branch [[buffer(2)]], device float* output [[buffer(3)]],
                             constant uint& hidden [[buffer(4)]], uint d [[thread_position_in_grid]]) {
    if (d >= hidden) return;
    const float gate = 2.0f / (1.0f + exp(-inject[d / hidden]));
    output[d] = fma(gate, branch[d], residual[d]);
}
