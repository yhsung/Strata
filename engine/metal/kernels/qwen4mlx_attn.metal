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

struct Q4MLXIndexerNormArgs { uint dim, vectors; float eps; };
kernel void q4mlx_indexer_norm(device const float* x [[buffer(0)]], device const float* weight [[buffer(1)]],
                               device float* y [[buffer(2)]], constant Q4MLXIndexerNormArgs& a [[buffer(3)]],
                               uint vector [[threadgroup_position_in_grid]], uint lane [[thread_position_in_threadgroup]]) {
    if (vector >= a.vectors) return;
    threadgroup float partial[32];
    float ss = 0.0f;
    for (uint i = lane; i < a.dim; i += 32) ss = fma(x[vector * a.dim + i], x[vector * a.dim + i], ss);
    ss = simd_sum(ss);
    if (lane == 0) partial[0] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rms = rsqrt(partial[0] / float(a.dim) + a.eps);
    for (uint i = lane; i < a.dim; i += 32)
        y[vector * a.dim + i] = x[vector * a.dim + i] * rms * weight[i];
}

struct Q4MLXIndexerScoreArgs { uint batch, seq, blocks, dim; };
kernel void q4mlx_indexer_score(device const float* q [[buffer(0)]], device const float* pooled [[buffer(1)]],
                                device float* scores [[buffer(2)]], constant Q4MLXIndexerScoreArgs& a [[buffer(3)]],
                                uint2 gid [[thread_position_in_grid]]) {
    const uint b = gid.x, row = gid.y;
    if (b >= a.blocks || row >= a.batch * a.seq) return;
    float score = 0.0f;
    for (uint h = 0; h < 4; ++h) {
        float dot = 0.0f;
        for (uint d = 0; d < a.dim; ++d)
            dot = fma(q[row * 4 * a.dim + h * a.dim + d],
                      pooled[((row / a.seq) * a.blocks + b) * 4 * a.dim + h * a.dim + d], dot);
        score += max(dot, 0.0f);
    }
    scores[row * a.blocks + b] = score / sqrt(float(a.dim));
}

struct Q4MLXIndexerArgs { uint batch, seq, blocks, kv_len, offset; };
kernel void q4mlx_indexer_select(device const float* scores [[buffer(0)]], device uchar* selected [[buffer(1)]],
                                  device const uint* left_pad [[buffer(2)]], constant Q4MLXIndexerArgs& a [[buffer(3)]],
                                  uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    if (row >= a.batch * a.seq || lane != 0) return;
    const uint batch = row / a.seq, qpos = a.offset + row % a.seq;
    const uint pad = left_pad[batch];
    const uint content_len = qpos >= pad ? qpos - pad + 1 : 0;
    const uint n_complete = min(content_len / 4, a.blocks);
    device uchar* keep = selected + row * (a.blocks + 1);
    for (uint b = 0; b <= a.blocks; ++b) keep[b] = 0;
    if (a.kv_len <= 2048) {
        for (uint b = 0; b < n_complete; ++b) keep[b] = 1;
    } else {
        for (uint rank = 0; rank < min(512u, n_complete); ++rank) {
            float best = -INFINITY;
            uint best_block = a.blocks;
            for (uint b = 0; b < n_complete; ++b) {
                if (keep[b]) continue;
                const float score = scores[row * a.blocks + b];
                if (score > best || (score == best && b < best_block)) {
                    best = score;
                    best_block = b;
                }
            }
            if (best_block < n_complete) keep[best_block] = 1;
        }
    }
    if (qpos >= pad + n_complete * 4) keep[a.blocks] = 1;
}

kernel void q4mlx_indexer_expand(device const uchar* selected [[buffer(0)]], device uchar* keep [[buffer(1)]],
                                  device const uint* left_pad [[buffer(2)]], constant Q4MLXIndexerArgs& a [[buffer(3)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    const uint t = gid.x, row = gid.y;
    if (row >= a.batch * a.seq || t >= a.kv_len) return;
    const uint batch = row / a.seq, qpos = a.offset + row % a.seq;
    const uint pad = left_pad[batch];
    const uint content_len = qpos >= pad ? qpos - pad + 1 : 0;
    const uint n_complete = min(content_len / 4, a.blocks);
    const uint tail_start = pad + n_complete * 4;
    bool visible = false;
    if (t >= pad && t <= qpos) {
        if (t < tail_start) {
            const uint block = (t - pad) / 4;
            visible = selected[row * (a.blocks + 1) + block] != 0;
        } else visible = selected[row * (a.blocks + 1) + a.blocks] != 0;
    }
    keep[row * a.kv_len + t] = visible ? 1 : 0;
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
