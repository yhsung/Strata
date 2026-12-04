#include <metal_stdlib>
using namespace metal;

struct Q4MLXGdnConvArgs { uint channels, heads_k, head_dim; };
struct Q4MLXNormArgs { uint dim; float eps, scale; };
struct Q4MLXStepArgs { uint heads_k, heads_v, dim; };

kernel void q4mlx_gdn_conv_split(device const float* input [[buffer(0)]],
                                 device const float* history [[buffer(1)]],
                                 device const float* weight [[buffer(2)]],
                                 device float* history_out [[buffer(3)]],
                                 device float* q [[buffer(4)]], device float* k [[buffer(5)]],
                                 device float* v [[buffer(6)]], constant Q4MLXGdnConvArgs& a [[buffer(7)]],
                                 uint c [[thread_position_in_grid]]) {
    if (c >= a.channels) return;
    const float current = input[c];
    float z = current * weight[c * 4 + 3];
    for (uint tap = 0; tap < 3; ++tap) z = fma(history[c * 3 + tap], weight[c * 4 + tap], z);
    z = z / (1.0f + exp(-z));
    const uint key_dim = 2 * a.heads_k * a.head_dim;
    if (c < key_dim / 2) q[c] = z;
    else if (c < key_dim) k[c - key_dim / 2] = z;
    else v[c - key_dim] = z;
    history_out[c * 3] = history[c * 3 + 1];
    history_out[c * 3 + 1] = history[c * 3 + 2];
    history_out[c * 3 + 2] = current;
}

// scale is inv_scale^2 for q, inv_scale for k; eps is eps*inv_scale^2 for both.
kernel void q4mlx_gdn_normalize_qk(device const float* input [[buffer(0)]], device float* output [[buffer(1)]],
                                   constant Q4MLXNormArgs& a [[buffer(2)]],
                                   uint h [[threadgroup_position_in_grid]], uint lane [[thread_position_in_threadgroup]]) {
    threadgroup float partial[32];
    float ss = 0.0f;
    for (uint i = lane; i < a.dim; i += 32) ss = fma(input[h * a.dim + i], input[h * a.dim + i], ss);
    ss = simd_sum(ss);
    if (lane == 0) partial[0] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rms = rsqrt(partial[0] / float(a.dim) + a.eps);
    for (uint i = lane; i < a.dim; i += 32) output[h * a.dim + i] = input[h * a.dim + i] * (rms * a.scale);
}

// Each thread owns one FP32 state column; the caller supplies precomputed per-head g and beta.
kernel void q4mlx_gdn_step(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                           device const float* v [[buffer(2)]], device const float* g [[buffer(3)]],
                           device const float* beta [[buffer(4)]], device float* state [[buffer(5)]],
                           device float* y [[buffer(6)]], constant Q4MLXStepArgs& a [[buffer(7)]],
                           uint2 gid [[thread_position_in_grid]]) {
    const uint h = gid.y, j = gid.x;
    if (h >= a.heads_v || j >= a.dim) return;
    const uint kh = h / (a.heads_v / a.heads_k);
    const float decay = g[h], b = beta[h];
    float kv = 0.0f;
    for (uint i = 0; i < a.dim; ++i) kv = fma(state[(h * a.dim + i) * a.dim + j], k[kh * a.dim + i], kv);
    const float delta = (v[h * a.dim + j] - decay * kv) * b;
    float out = 0.0f;
    for (uint i = 0; i < a.dim; ++i) {
        device float& s = state[(h * a.dim + i) * a.dim + j];
        s = fma(decay, s, k[kh * a.dim + i] * delta);
        out = fma(s, q[kh * a.dim + i], out);
    }
    y[h * a.dim + j] = out;
}

// RMSNormGated: direct folded weight; sigmoid is evaluated in FP32 before BF16 rounding.
kernel void q4mlx_gdn_rms_gated(device const float* y [[buffer(0)]], device const float* z [[buffer(1)]],
                                device const float* weight [[buffer(2)]], device ushort* out [[buffer(3)]],
                                constant uint& heads [[buffer(4)]], constant uint& dim [[buffer(5)]],
                                constant float& eps [[buffer(6)]], uint h [[threadgroup_position_in_grid]],
                                uint lane [[thread_position_in_threadgroup]]) {
    threadgroup float partial[32];
    float ss = 0.0f;
    for (uint i = lane; i < dim; i += 32) ss = fma(y[h * dim + i], y[h * dim + i], ss);
    ss = simd_sum(ss);
    if (lane == 0) partial[0] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rms = rsqrt(partial[0] / float(dim) + eps);
    for (uint i = lane; i < dim; i += 32) {
        const float v = (y[h * dim + i] * rms * weight[i]) / (1.0f + exp(-z[h * dim + i]));
        const uint bits = as_type<uint>(v);
        out[h * dim + i] = ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    }
}
