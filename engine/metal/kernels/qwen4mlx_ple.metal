#include <metal_stdlib>
using namespace metal;

struct Q4MLXPLEArgs { uint heads, head_dim; };

// The offsets locate the independently stored tables in their mapped buffers; row is always mixed % size[h].
kernel void q4mlx_ple_lookup(device const uint* packed [[buffer(0)]], device const uchar* scales [[buffer(1)]],
                             device const uchar* biases [[buffer(2)]], device const ulong* table_offsets [[buffer(3)]],
                             device const ulong* scale_offsets [[buffer(4)]], device const ulong* sizes [[buffer(5)]],
                             device const ulong* mixed [[buffer(6)]], device float* out [[buffer(7)]],
                             constant uint& scale_type [[buffer(8)]], uint d [[thread_position_in_grid]]) {
    const uint head = d / 128, dim = d % 128;
    if (head >= 16) return;
    const ulong row = mixed[head] % sizes[head];
    const ulong word = table_offsets[head] + row * 16 + (dim >> 3);
    const uint q = (packed[word] >> ((dim & 7) * 4)) & 15u;
    const ulong group = scale_offsets[head] + row * 2 + (dim >> 6);
    const float scale = scale_type == 2 ? as_type<float>(uint(reinterpret_cast<const device ushort*>(scales)[group]) << 16)
                                        : float(reinterpret_cast<const device half*>(scales)[group]);
    const float bias = scale_type == 2 ? as_type<float>(uint(reinterpret_cast<const device ushort*>(biases)[group]) << 16)
                                       : float(reinterpret_cast<const device half*>(biases)[group]);
    out[d] = scale * float(q) + bias;
}

kernel void q4mlx_ple_gate(device const float* key [[buffer(0)]], device const float* query [[buffer(1)]],
                           device const float* value [[buffer(2)]], device float* gated [[buffer(3)]],
                           uint2 pos [[thread_position_in_grid]]) {
    const uint stream = pos.y;
    if (stream >= 4 || pos.x >= 2048) return;
    float dot = 0.0f;
    for (uint d = 0; d < 2048; ++d) dot = fma(key[stream * 2048 + d], query[stream * 2048 + d], dot);
    const float scaled = dot * rsqrt(2048.0f);
    const float gate = copysign(sqrt(max(abs(scaled), 1e-6f)), scaled);
    gated[stream * 2048 + pos.x] = value[stream * 2048 + pos.x] / (1.0f + exp(-gate));
}

struct Q4MLXPLEConvArgs { uint seq, streams, hidden, conv_kernel; };
kernel void q4mlx_ple_conv(device const float* gated [[buffer(0)]], device const float* weight [[buffer(1)]],
                           device float* out [[buffer(2)]], constant Q4MLXPLEConvArgs& a [[buffer(3)]],
                           uint2 p [[thread_position_in_grid]]) {
    const uint d = p.x, t = p.y;
    if (d >= a.hidden || t >= a.seq) return;
    float conv = 0.0f;
    for (uint k = 0; k < a.conv_kernel; ++k) {
        const int src = int(t) - int(a.conv_kernel - 1 - k) * 3;
        if (src >= 0) conv = fma(weight[d * a.conv_kernel + k], gated[uint(src) * a.hidden + d], conv);
    }
    const float silu = conv / (1.0f + exp(-conv));
    const uint i = t * a.hidden + d;
    out[i] = gated[i] + silu;
}
