#include <metal_stdlib>
using namespace metal;

struct Q4MLXHCArgs { uint hidden, streams, rank; float eps; };

kernel void q4mlx_hc_norm(device const float* x [[buffer(0)]], device const float* weight [[buffer(1)]],
                          device float* y [[buffer(2)]], constant Q4MLXHCArgs& a [[buffer(3)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint stream = tg.y;
    threadgroup float partial[8];
    float ss = 0.0f;
    for (uint d = tid; d < a.hidden; d += 256) ss = fma(x[stream * a.hidden + d], x[stream * a.hidden + d], ss);
    ss = simd_sum(ss);
    if (lane == 0) partial[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < 8; ++i) total += partial[i];
    const float scale = rsqrt(total / float(a.hidden) + a.eps);
    for (uint d = tid; d < a.hidden; d += 256)
        y[stream * a.hidden + d] = x[stream * a.hidden + d] * weight[stream * a.hidden + d] * scale;
}

// Rows 0..rank-1 are low-rank streams; the final `streams` rows are injection logits.
kernel void q4mlx_hc_down(device const float* x [[buffer(0)]], device const float* down [[buffer(1)]],
                          device float* low_and_inject [[buffer(2)]], constant Q4MLXHCArgs& a [[buffer(3)]],
                          uint row [[thread_position_in_grid]]) {
    if (row >= a.rank + a.streams) return;
    float sum = 0.0f;
    const uint n = a.streams * a.hidden;
    for (uint i = 0; i < n; ++i) sum = fma(down[row * n + i], x[i], sum);
    if (row < a.rank) {
        const float v = sum / 4.0f;
        low_and_inject[row] = v / (1.0f + exp(-v));
    } else {
        low_and_inject[row] = 2.0f / (1.0f + exp(-sum / 4.0f));
    }
}

// Each stream has its own up projection; mix is the mean of gated, normalized streams.
kernel void q4mlx_hc_mix(device const float* normed [[buffer(0)]], device const float* low [[buffer(1)]],
                         device const float* up [[buffer(2)]], device float* mixed [[buffer(3)]],
                         constant Q4MLXHCArgs& a [[buffer(4)]], uint d [[thread_position_in_grid]]) {
    if (d >= a.hidden) return;
    float sum = 0.0f;
    for (uint c = 0; c < a.streams; ++c) {
        float gate_logit = 0.0f;
        const uint row = (c * a.hidden + d) * a.rank;
        for (uint r = 0; r < a.rank; ++r) gate_logit = fma(up[row + r], low[r], gate_logit);
        sum = fma(1.0f / (1.0f + exp(-gate_logit)), normed[c * a.hidden + d], sum);
    }
    mixed[d] = sum / float(a.streams);
}

kernel void q4mlx_hc_combine(device const float* residual [[buffer(0)]], device const float* branch [[buffer(1)]],
                             device const float* low_and_inject [[buffer(2)]], device float* output [[buffer(3)]],
                             constant Q4MLXHCArgs& a [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.streams * a.hidden) return;
    output[i] = fma(branch[i], low_and_inject[a.rank + i / a.hidden], residual[i]);
}
