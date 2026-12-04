#include <metal_stdlib>
using namespace metal;

struct Q4MLXRopeArgs { uint heads, head_dim, rotary_dim, offset; float base, position_scale; };
struct Q4MLXAttentionArgs { uint batch, seq, kv_len, heads, kv_heads, dim, offset; };

kernel void q4mlx_rope(device float* x [[buffer(0)]], constant Q4MLXRopeArgs& a [[buffer(1)]],
                       uint3 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, h = gid.y, t = gid.z;
    if (i >= a.rotary_dim / 2 || h >= a.heads) return;
    const float exponent = 2.0f * float(i) / float(a.rotary_dim);
    const float pos = float(a.offset + t) * a.position_scale;
    const float angle = pos / pow(a.base, exponent);
    const float c = cos(angle), s = sin(angle);
    const uint off = (t * a.heads + h) * a.head_dim;
    const float lo = x[off + i], hi = x[off + i + a.rotary_dim / 2];
    x[off + i] = lo * c - hi * s;
    x[off + i + a.rotary_dim / 2] = hi * c + lo * s;
}

kernel void q4mlx_indexer_clear_values(device float* values [[buffer(0)]], constant uint& count [[buffer(1)]],
                                        uint i [[thread_position_in_grid]]) {
    if (i < count) values[i] = 0.0f;
}
kernel void q4mlx_indexer_pool(device const float* raw [[buffer(0)]], device float* pooled [[buffer(1)]],
                               constant uint& n_blocks [[buffer(2)]], constant uint& dim [[buffer(3)]],
                               uint2 gid [[thread_position_in_grid]]) {
    const uint b = gid.y, d = gid.x;
    if (b >= n_blocks || d >= dim) return;
    const uint start = b * 4 * dim + d;
    const float mean = (raw[start] + raw[start + dim] + raw[start + 2 * dim] + raw[start + 3 * dim]) * 0.25f;
    const uint bits = as_type<uint>(mean);
    pooled[b * dim + d] = as_type<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
}

kernel void q4mlx_indexer_score(device const float* q [[buffer(0)]], device const float* pooled [[buffer(1)]],
                                device float* scores [[buffer(2)]], constant uint& blocks [[buffer(3)]],
                                constant uint& dim [[buffer(4)]], uint b [[thread_position_in_grid]]) {
    if (b >= blocks) return;
    float score = 0.0f;
    for (uint h = 0; h < 4; ++h) {
        float dot = 0.0f;
        for (uint d = 0; d < dim; ++d) dot = fma(q[h * dim + d], pooled[b * 4 * dim + h * dim + d], dot);
        score += max(dot, 0.0f);
    }
    scores[b] = score / sqrt(float(dim));
}

kernel void q4mlx_indexer_select(device const float* scores [[buffer(0)]], device uchar* keep [[buffer(1)]],
                                  constant uint& blocks [[buffer(2)]], constant uint& kv_len [[buffer(3)]],
                                  uint lane [[thread_position_in_threadgroup]]) {
    if (lane != 0) return;
    for (uint b = 0; b < blocks + 1; ++b) keep[b] = 0;
    if (kv_len <= 2048) {
        for (uint b = 0; b < blocks; ++b) keep[b] = 1;
    } else {
        for (uint rank = 0; rank < min(512u, blocks); ++rank) {
            float best = -INFINITY;
            uint best_block = blocks;
            for (uint b = 0; b < blocks; ++b) {
                if (keep[b]) continue;
                if (scores[b] > best || (scores[b] == best && b < best_block)) {
                    best = scores[b];
                    best_block = b;
                }
            }
            if (best_block < blocks) keep[best_block] = 1;
        }
    }
    if (kv_len % 4) keep[blocks] = 1;
}
kernel void q4mlx_indexer_expand(device const uchar* selected [[buffer(0)]], device uchar* keep [[buffer(1)]],
                                  constant uint& seq [[buffer(2)]], constant uint& kv_len [[buffer(3)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.y, t = gid.x;
    if (row >= seq || t >= kv_len) return;
    const uint blocks = (kv_len + 3) / 4;
    keep[row * kv_len + t] = selected[row * (blocks + 1) + t / 4];
}

// QSA keep mask is [batch, query, kv_len]; complete blocks and the own trailing partial block are visible.
kernel void q4mlx_attn(device const float* q [[buffer(0)]], device const float* keys [[buffer(1)]],
                       device const float* values [[buffer(2)]], device const uchar* keep [[buffer(3)]],
                       device float* out [[buffer(4)]], constant Q4MLXAttentionArgs& a [[buffer(5)]],
                       uint3 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, hq = gid.y, row = gid.z;
    if (d >= a.dim || hq >= a.heads || row >= a.batch * a.seq) return;
    const uint b = row / a.seq, s = row % a.seq;
    const uint hk = hq / (a.heads / a.kv_heads);
    const uint qoff = row * a.heads * a.dim + hq * a.dim;
    const uint keepoff = row * a.kv_len;
    const float scale = rsqrt(float(a.dim));
    float max_score = -INFINITY;
    for (uint t = 0; t < a.kv_len; ++t) {
        if (t > a.offset + s || !keep[keepoff + t]) continue;
        const uint koff = ((b * a.kv_len + t) * a.kv_heads + hk) * a.dim;
        float dot = 0.0f;
        for (uint i = 0; i < a.dim; ++i) dot = fma(q[qoff + i], keys[koff + i], dot);
        max_score = max(max_score, dot * scale);
    }
    float denom = 0.0f, num = 0.0f;
    for (uint t = 0; t < a.kv_len; ++t) {
        if (t > a.offset + s || !keep[keepoff + t]) continue;
        const uint koff = ((b * a.kv_len + t) * a.kv_heads + hk) * a.dim;
        float dot = 0.0f;
        for (uint i = 0; i < a.dim; ++i) dot = fma(q[qoff + i], keys[koff + i], dot);
        const float w = exp(dot * scale - max_score);
        denom += w;
        const uint voff = ((b * a.kv_len + t) * a.kv_heads + hk) * a.dim;
        num = fma(w, values[voff + d], num);
    }
    out[qoff + d] = num / denom;
}
