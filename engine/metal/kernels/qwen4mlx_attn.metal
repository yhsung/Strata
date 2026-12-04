#include <metal_stdlib>
using namespace metal;

struct Q4MLXAttnArgs { uint n_heads, head_dim, rotary_dim, n_positions; float base; };

// Split-half RoPE over only the requested prefix; all remaining head coordinates pass through unchanged.
kernel void q4mlx_rope(device float* x [[buffer(0)]], constant Q4MLXAttnArgs& a [[buffer(1)]],
                       constant uint& position [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    const uint h = gid.y, i = gid.x;
    if (h >= a.n_heads || i >= a.head_dim / 2) return;
    const float exponent = 2.0f * float(i) / float(a.rotary_dim);
    const float angle = float(position) / pow(a.base, exponent);
    const float c = cos(angle), s = sin(angle);
    const uint off = h * a.head_dim;
    const float lo = x[off + i], hi = x[off + i + a.rotary_dim / 2];
    x[off + i] = lo * c - hi * s;
    x[off + i + a.rotary_dim / 2] = hi * c + lo * s;
}

// FP32 mean pool in groups of four, cast to activation precision on store by caller's typed buffer.
kernel void q4mlx_indexer_pool(device const float* raw [[buffer(0)]], device float* pooled [[buffer(1)]],
                               constant uint& n_blocks [[buffer(2)]], constant uint& dim [[buffer(3)]],
                               uint2 gid [[thread_position_in_grid]]) {
    const uint b = gid.y, d = gid.x;
    if (b >= n_blocks || d >= dim) return;
    const uint start = b * 4;
    pooled[b * dim + d] = (raw[(start + 0) * dim + d] + raw[(start + 1) * dim + d] +
                           raw[(start + 2) * dim + d] + raw[(start + 3) * dim + d]) * 0.25f;
}

// One thread selects top-512 complete four-token blocks; ties retain the lower index.
kernel void q4mlx_indexer_select(device const float* q [[buffer(0)]], device const float* pooled [[buffer(1)]],
                                  device const float* raw [[buffer(2)]], device uchar* keep [[buffer(3)]],
                                  constant uint& blocks [[buffer(4)]], constant uint& heads [[buffer(5)]],
                                  constant uint& dim [[buffer(6)]], constant uint& kv_len [[buffer(7)]],
                                  uint lane [[thread_position_in_threadgroup]]) {
    if (lane != 0) return;
    for (uint b = 0; b <= blocks; ++b) keep[b] = 0;
    if (kv_len <= 2048) {
        for (uint b = 0; b < blocks; ++b) keep[b] = 1;
    } else {
        for (uint rank = 0; rank < min(512u, blocks); ++rank) {
            float best = -INFINITY;
            uint best_block = blocks;
            for (uint b = 0; b < blocks; ++b) {
                if (keep[b]) continue;
                float score = 0.0f;
                for (uint h = 0; h < heads; ++h) {
                    float dot = 0.0f;
                    for (uint d = 0; d < dim; ++d) dot = fma(q[h * dim + d], pooled[b * dim + d], dot);
                    score += max(dot, 0.0f);
                }
                if (score > best || (score == best && b < best_block)) {
                    best = score;
                    best_block = b;
                }
            }
            if (best_block < blocks) keep[best_block] = 1;
        }
    }
    if (kv_len % 4) keep[blocks] = 1;
}

// Causal scaled dot-product attention for one query/head. Keep-mask entries are complete pooled blocks;
// raw keys are used for the trailing partial block, and values remain dense.
kernel void q4mlx_attn(device const float* q [[buffer(0)]], device const float* keys [[buffer(1)]],
                       device const float* values [[buffer(2)]], device const uchar* keep [[buffer(3)]],
                       device float* out [[buffer(4)]], constant uint& kv_len [[buffer(5)]],
                       constant uint& dim [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
    const uint h = gid.y, d = gid.x;
    if (d >= dim) return;
    float max_score = -INFINITY;
    for (uint t = 0; t < kv_len; ++t) {
        const uint block = t / 4;
        if (keep && !keep[block] && block + 1 < (kv_len + 3) / 4) continue;
        float score = 0.0f;
        for (uint i = 0; i < dim; ++i) score = fma(q[h * dim + i], keys[(t * (h + 1)) + i], score);
        max_score = max(max_score, score / sqrt(float(dim)));
    }
    float denom = 0.0f, num = 0.0f;
    for (uint t = 0; t < kv_len; ++t) {
        const uint block = t / 4;
        if (keep && !keep[block] && block + 1 < (kv_len + 3) / 4) continue;
        float score = 0.0f;
        for (uint i = 0; i < dim; ++i) score = fma(q[h * dim + i], keys[(t * (h + 1)) + i], score);
        const float w = exp(score / sqrt(float(dim)) - max_score);
        denom += w; num = fma(w, values[t * dim + d], num);
    }
    out[h * dim + d] = num / denom;
}
