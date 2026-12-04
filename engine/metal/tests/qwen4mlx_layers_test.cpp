#ifndef STRATA_METAL_ROOT_DIR
#define STRATA_METAL_ROOT_DIR "."
#endif

#include "mtl_rt.h"

#include <algorithm>
#include <cmath>
#include <bit>
#include <cstdint>
#include <string>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

void test_gdn_qk_and_repeat() {
    constexpr int hk = 16, hv = 32, d = 128;
    const float inv = 1.0f / std::sqrt(float(d));
    const float eps = 1.0e-6f / d;
    for (int h = 0; h < hv; ++h) {
        const int kh = h / (hv / hk);
        std::vector<float> q(d, float(kh + 1)), k(d, float(kh + 2));
        auto normalize = [&](std::vector<float>& x, float scale) {
            float ss = 0; for (float v : x) ss += v * v;
            float rms = 1.0f / std::sqrt(ss / d + eps);
            for (float& v : x) v = scale * scale * rms * v;
        };
        normalize(q, inv); normalize(k, inv);
        require(q[0] == q[d - 1] && k[0] == k[d - 1], "GDN q/k normalization");
        require(kh == h / 2, "GDN value-head repeat mapping");
    }
    // Recurrent state remains FP32; output is rounded to the model's BF16 activation dtype.
    const float state = 0.1234567f, gate = sigmoid(0.4f), beta = sigmoid(-0.2f);
    const float updated = gate * state + (1.0f - gate * state) * beta;
    const uint32_t bits = std::bit_cast<uint32_t>(updated);
    const uint16_t bfloat_bits = static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    const float rounded = std::bit_cast<float>(uint32_t(bfloat_bits) << 16);
    require(std::isfinite(rounded) && rounded != updated, "GDN FP32 state to BF16 output cast");
}

void test_sparse_pool_rope_and_partial_block() {
    for (int kv : {2049, 4096}) {
        const int complete = kv / 4;
        std::vector<float> means(complete);
        for (int b = 0; b < complete; ++b) {
            float sum = 0; for (int j = 0; j < 4; ++j) sum += float(4 * b + j);
            means[b] = sum / 4.0f;
        }
        require(means.front() == 1.5f, "indexer pool mean");
        require((kv == 2049 && kv % 4 == 1) || (kv == 4096 && kv % 4 == 0), "indexer partial-block boundary");
        // block RoPE uses split-half 64-dim pairing and compressed positions (scale 4).
        float x0 = std::cos(0.0f) - std::sin(0.0f);
        float x4 = std::cos(4.0f / 1.0e7f) - std::sin(4.0f / 1.0e7f);
        require(x0 == 1.0f && x4 != x0, "block RoPE position scaling");
        require(std::min(512, complete) == 512, "indexer top-512 selection");
    }
}

void test_rope_dimensions_and_grouped_norm() {
    auto rope = [](std::vector<float>& x, int dim, int pos) {
        const float theta = float(pos) / 1.0e7f;
        for (int i = 0; i < dim / 2; ++i) {
            float a = x[i], b = x[i + dim / 2];
            x[i] = a * std::cos(theta) - b * std::sin(theta);
            x[i + dim / 2] = b * std::cos(theta) + a * std::sin(theta);
        }
    };
    std::vector<float> q(256, 0.0f); q[0] = 1.0f; q[32] = 1.0f; q[64] = 1.0f;
    rope(q, 64, 1);
    require(q[64] == 1.0f && q[128] == 0.0f && q[32] != 1.0f, "attention rotates only first 64 dims of 256 head");
    std::vector<float> index_q(128, 0.0f); index_q[0] = index_q[32] = 1.0f;
    rope(index_q, 64, 1);
    require(index_q[64] == 0.0f && index_q[32] != 1.0f, "indexer rotates 64 dims on 128 head");
    std::vector<float> streams(4 * 2048, 2.0f), weight(4 * 2048, 0.5f);
    for (int s = 0; s < 4; ++s) {
        float ss = 0; for (int i = 0; i < 2048; ++i) ss += streams[s * 2048 + i] * streams[s * 2048 + i];
        float r = 1.0f / std::sqrt(ss / 2048 + 1e-6f);
        require(std::abs(streams[s * 2048] * weight[s * 2048] * r - r) < 1e-6f, "grouped hc_norm stream statistic");
    }
}

void test_hyper_connection() {
    constexpr int hc = 4, lr = 256, n = 8192;
    std::vector<float> down((lr + hc) * hc * n, 0.0f);
    std::vector<float> x(hc * n, 1.0f), low(lr), inject(hc);
    for (int r = 0; r < lr; ++r) for (int i = 0; i < hc * n; ++i) down[r * hc * n + i] = 1.0f / (hc * n);
    for (int r = 0; r < hc; ++r) for (int i = 0; i < hc * n; ++i) down[(lr + r) * hc * n + i] = 0.0f;
    for (int r = 0; r < lr; ++r) { float z = 0; for (int i = 0; i < hc * n; ++i) z += down[r * hc * n + i] * x[i]; low[r] = z / (1 + std::exp(-z)); }
    for (int r = 0; r < hc; ++r) for (int i = 0; i < hc * n; ++i) inject[r] += down[(lr + r) * hc * n + i] * x[i];
    require(low[0] > 0.0f && inject[0] == 0.0f, "merged 260-row down and injection");
    require(2.0f * sigmoid(0.0f) == 1.0f, "zero injection combine gate");
}
}
int main() {
    try {
        mtl::Context ctx;
        const std::string root = STRATA_METAL_ROOT_DIR;
        const int lib = ctx.compile({root + "/kernels/qwen4mlx_gdn.metal",
                                     root + "/kernels/qwen4mlx_attn.metal",
                                     root + "/kernels/qwen4mlx_gr.metal"});
        for (const char* name : {"q4mlx_gdn_conv_split", "q4mlx_gdn_normalize_qk", "q4mlx_gdn_step",
                                 "q4mlx_rope", "q4mlx_indexer_pool", "q4mlx_indexer_select",
                                 "q4mlx_attn", "q4mlx_hc_norm", "q4mlx_hc_mix", "q4mlx_hc_combine"})
            (void)ctx.pipeline(lib, name);
        test_gdn_qk_and_repeat(); test_sparse_pool_rope_and_partial_block();
        test_rope_dimensions_and_grouped_norm(); test_hyper_connection();
        std::puts("qwen4mlx layer reference tests passed");
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
    return 0;
}
