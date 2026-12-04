#ifndef STRATA_METAL_ROOT_DIR
#define STRATA_METAL_ROOT_DIR "."
#endif
#include "mtl_rt.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <tuple>
#include <utility>

namespace {
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
float silu(float x) { return x / (1.0f + std::exp(-x)); }
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
uint16_t to_bf16(float x) {
    uint32_t u = std::bit_cast<uint32_t>(x);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float from_bf16(uint16_t x) { return std::bit_cast<float>(uint32_t(x) << 16); }
bool near(float a, float b, float tol = 2e-5f) { return std::abs(a - b) <= tol * (1.0f + std::abs(b)); }
template<class T> mtl::Buffer upload(mtl::Context& c, const std::vector<T>& v) {
    auto b = c.alloc(v.size() * sizeof(T)); std::memcpy(b.ptr, v.data(), b.bytes); return b;
}
template<class T> void compare(const std::vector<T>& got, const std::vector<T>& want, const char* msg,
                               float tol = 2e-5f) {
    check(got.size() == want.size(), msg);
    for (size_t i = 0; i < got.size(); ++i)
        if (!near(float(got[i]), float(want[i]), tol)) throw std::runtime_error(msg);
}
mtl::Dispatch dispatch(const mtl::Pipeline& p, std::vector<mtl::Arg> args,
                       uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty = 1) {
    mtl::Dispatch d; d.p = &p; d.args = std::move(args);
    d.grid[0] = gx; d.grid[1] = gy; d.grid[2] = gz; d.tg[0] = tx; d.tg[1] = ty; return d;
}
std::vector<float> fixture(size_t n, float factor = 0.1f) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = factor * std::sin(float(i * 13 + 7));
    return v;
}

void gdn_gpu(mtl::Context& c, const mtl::Pipeline& conv, const mtl::Pipeline& norm,
             const mtl::Pipeline& step, const mtl::Pipeline& gated) {
    constexpr uint32_t hk = 16, hv = 32, dim = 128, channels = 8192, keydim = 2048, valuedim = 4096;
    struct ConvArgs { uint32_t channels, heads_k, head_dim; } ca{channels, hk, dim};
    struct NormArgs { uint32_t dim; float eps, scale; };
    struct StepArgs { uint32_t heads_k, heads_v, dim; } sa{hk, hv, dim};
    auto input = fixture(channels), hist = fixture(channels * 3), cw = fixture(channels * 4);
    auto q = upload(c, std::vector<float>(keydim)), k = upload(c, std::vector<float>(keydim));
    auto v = upload(c, std::vector<float>(valuedim)), hout = upload(c, std::vector<float>(channels * 3));
    auto ib = upload(c, input), hb = upload(c, hist), wb = upload(c, cw);
    c.run({dispatch(conv, {mtl::Arg::B(ib), mtl::Arg::B(hb), mtl::Arg::B(wb), mtl::Arg::B(hout),
                               mtl::Arg::B(q), mtl::Arg::B(k), mtl::Arg::B(v), mtl::Arg::V(ca)},
                    (channels + 127) / 128, 1, 1, 128)});
    std::vector<float> eq(keydim), ek(keydim), ev(valuedim), eh(channels * 3);
    for (uint32_t ch = 0; ch < channels; ++ch) {
        float z = input[ch] * cw[ch * 4 + 3];
        for (uint32_t t = 0; t < 3; ++t) z = std::fma(hist[ch * 3 + t], cw[ch * 4 + t], z);
        z = silu(z);
        if (ch < keydim) eq[ch] = z;
        else if (ch < 2 * keydim) ek[ch - keydim] = z;
        else ev[ch - 2 * keydim] = z;
        eh[ch * 3] = hist[ch * 3 + 1]; eh[ch * 3 + 1] = hist[ch * 3 + 2]; eh[ch * 3 + 2] = input[ch];
    }
    compare(std::vector<float>(q.as<float>(), q.as<float>() + keydim), eq, "GDN conv/split q");
    compare(std::vector<float>(k.as<float>(), k.as<float>() + keydim), ek, "GDN conv/split k");
    compare(std::vector<float>(v.as<float>(), v.as<float>() + valuedim), ev, "GDN conv/split v");
    compare(std::vector<float>(hout.as<float>(), hout.as<float>() + eh.size()), eh, "GDN conv state advance");

    std::vector<float> qn(keydim), kn(keydim);
    const float inv = 1.0f / std::sqrt(float(dim)), re = 1e-6f / dim;
    auto qnb = upload(c, qn), knb = upload(c, kn);
    NormArgs qa{dim, re, inv * inv}, ka{dim, re, inv};
    c.run({dispatch(norm, {mtl::Arg::B(q), mtl::Arg::B(qnb), mtl::Arg::V(qa)}, hk, 1, 1, 32),
           dispatch(norm, {mtl::Arg::B(k), mtl::Arg::B(knb), mtl::Arg::V(ka)}, hk, 1, 1, 32)});
    for (uint32_t h = 0; h < hk; ++h) {
        float qs = 0, ks = 0;
        for (uint32_t i = 0; i < dim; ++i) { qs = std::fma(eq[h * dim + i], eq[h * dim + i], qs); ks = std::fma(ek[h * dim + i], ek[h * dim + i], ks); }
        const float qr = 1.0f / std::sqrt(qs / dim + re), kr = 1.0f / std::sqrt(ks / dim + re);
        for (uint32_t i = 0; i < dim; ++i) {
            qn[h * dim + i] = eq[h * dim + i] * qr * inv * inv;
            kn[h * dim + i] = ek[h * dim + i] * kr * inv;
        }
    }
    compare(std::vector<float>(qnb.as<float>(), qnb.as<float>() + keydim), qn, "GDN asymmetric normalize_qk", 5e-5f);
    compare(std::vector<float>(knb.as<float>(), knb.as<float>() + keydim), kn, "GDN asymmetric normalize_qk", 5e-5f);

    auto qb = upload(c, qn), kb = upload(c, kn), vb = upload(c, ev);
    auto decay = fixture(hv, 0.2f), beta = fixture(hv, 0.25f);
    for (uint32_t h = 0; h < hv; ++h) { decay[h] = 0.7f + 0.01f * (h % 5); beta[h] = 0.2f + 0.01f * (h % 7); }
    auto gb = upload(c, decay), bb = upload(c, beta);
    auto state = fixture(size_t(hv) * dim * dim, 0.01f);
    auto expected_state = state, y = std::vector<float>(size_t(hv) * dim);
    for (uint32_t h = 0; h < hv; ++h) {
        const uint32_t kh = h / 2;
        for (uint32_t j = 0; j < dim; ++j) {
            float kv = 0;
            for (uint32_t i = 0; i < dim; ++i) kv = std::fma(expected_state[(h * dim + i) * dim + j], kn[kh * dim + i], kv);
            const float delta = (ev[h * dim + j] - decay[h] * kv) * beta[h];
            float out = 0;
            for (uint32_t i = 0; i < dim; ++i) {
                float& s = expected_state[(h * dim + i) * dim + j];
                s = std::fma(decay[h], s, kn[kh * dim + i] * delta);
                out = std::fma(s, qn[kh * dim + i], out);
            }
            y[h * dim + j] = out;
        }
    }
    auto sb = upload(c, state), yb = upload(c, std::vector<float>(y.size()));
    c.run({dispatch(step, {mtl::Arg::B(qb), mtl::Arg::B(kb), mtl::Arg::B(vb), mtl::Arg::B(gb),
                               mtl::Arg::B(bb), mtl::Arg::B(sb), mtl::Arg::B(yb), mtl::Arg::V(sa)},
                    (dim + 31) / 32, hv, 1, 32)});
    compare(std::vector<float>(sb.as<float>(), sb.as<float>() + expected_state.size()), expected_state, "GDN FP32 recurrent state", 5e-5f);
    compare(std::vector<float>(yb.as<float>(), yb.as<float>() + y.size()), y, "GDN recurrent output", 5e-5f);

    auto z = fixture(y.size(), 0.3f);
    auto gamma = fixture(dim, 0.4f);
    auto normalized = std::vector<uint16_t>(y.size());
    auto zb = upload(c, z), gam = upload(c, gamma), outb = upload(c, normalized);
    uint32_t heads = hv, d = dim; float eps = 1e-6f;
    std::vector<float> golden(y.size());
    for (uint32_t h = 0; h < hv; ++h) {
        float ss = 0;
        for (uint32_t i = 0; i < dim; ++i) ss = std::fma(y[h * dim + i], y[h * dim + i], ss);
        const float r = 1.0f / std::sqrt(ss / dim + eps);
        for (uint32_t i = 0; i < dim; ++i) golden[h * dim + i] = from_bf16(to_bf16(y[h * dim + i] * r * gamma[i] * sigmoid(z[h * dim + i])));
    }
    c.run({dispatch(gated, {mtl::Arg::B(yb), mtl::Arg::B(zb), mtl::Arg::B(gam), mtl::Arg::B(outb),
                                mtl::Arg::V(heads), mtl::Arg::V(d), mtl::Arg::V(eps)}, hv, 1, 1, 32)});
    std::vector<float> got(golden.size());
    for (size_t i = 0; i < got.size(); ++i) got[i] = from_bf16(outb.as<uint16_t>()[i]);
    compare(got, golden, "GDN RMSNormGated BF16 output", 1e-6f);
}

void rope_gpu(mtl::Context& c, const mtl::Pipeline& rope) {
    struct Args { uint32_t heads, head_dim, rotary_dim, offset; float base, position_scale; };
    for (auto [hd, heads, rd, scale] : {std::tuple{256u, 2u, 64u, 1.0f}, std::tuple{128u, 4u, 64u, 4.0f}}) {
        Args a{heads, hd, rd, 5, 1.0e7f, scale};
        auto x = fixture(size_t(heads) * hd, 0.4f), expected = x;
        for (uint32_t h = 0; h < heads; ++h) for (uint32_t i = 0; i < rd / 2; ++i) {
            const float angle = float(a.offset) * scale / std::pow(a.base, 2.0f * i / rd);
            const float l = x[h * hd + i], r = x[h * hd + i + rd / 2];
            expected[h * hd + i] = l * std::cos(angle) - r * std::sin(angle);
            expected[h * hd + i + rd / 2] = r * std::cos(angle) + l * std::sin(angle);
        }
        auto xb = upload(c, x);
        c.run({dispatch(rope, {mtl::Arg::B(xb), mtl::Arg::V(a)}, rd / 2, heads, 1, 32)});
        compare(std::vector<float>(xb.as<float>(), xb.as<float>() + x.size()), expected, "split-half partial RoPE", 5e-5f);
    }
}
void mlx_fixture_gpu(mtl::Context& c, const mtl::Pipeline& gdn_norm, const mtl::Pipeline& index_norm,
                    const mtl::Pipeline& rope) {
    struct GdnArgs { uint32_t dim; float eps, scale; };
    struct IndexArgs { uint32_t dim, vectors; float eps; };
    constexpr uint32_t dim = 128;
    std::vector<float> x(dim), weight(dim);
    for (uint32_t i = 0; i < dim; ++i) {
        x[i] = float(int(i % 17) - 8) * 0.03125f;
        weight[i] = 0.5f + float(i % 7) * 0.0625f;
    }
    auto xb = upload(c, x), qb = upload(c, std::vector<float>(dim)), kb = upload(c, std::vector<float>(dim));
    const float eps = 1e-6f / dim, inv = 1.0f / std::sqrt(float(dim));
    GdnArgs qa{dim, eps, inv * inv}, ka{dim, eps, inv};
    c.run({dispatch(gdn_norm, {mtl::Arg::B(xb), mtl::Arg::B(qb), mtl::Arg::V(qa)}, 1, 1, 1, 32),
           dispatch(gdn_norm, {mtl::Arg::B(xb), mtl::Arg::B(kb), mtl::Arg::V(ka)}, 1, 1, 1, 32)});
    const float gdn_q[] = {-0.0127827479f, -0.0111849047f, -0.00958706066f, -0.00798921753f,
                           -0.00639137393f, -0.00479353033f, -0.00319568696f, -0.00159784348f};
    const float gdn_k[] = {-0.144620284f, -0.126542747f, -0.10846521f, -0.0903876796f,
                           -0.0723101422f, -0.0542326048f, -0.0361550711f, -0.0180775356f};
    for (uint32_t i = 0; i < 8; ++i) {
        check(near(qb.as<float>()[i], gdn_q[i], 2e-6f), "mx.fast.rms_norm GDN q fixture");
        check(near(kb.as<float>()[i], gdn_k[i], 2e-6f), "mx.fast.rms_norm GDN k fixture");
    }
    auto ix = std::vector<float>(dim);
    for (uint32_t i = 0; i < dim; ++i) ix[i] = float(int(i % 11) - 5) * 0.0625f;
    auto ixb = upload(c, ix), wb = upload(c, weight), iyb = upload(c, std::vector<float>(dim));
    IndexArgs ia{dim, 1, 1e-6f};
    c.run({dispatch(index_norm, {mtl::Arg::B(ixb), mtl::Arg::B(wb), mtl::Arg::B(iyb), mtl::Arg::V(ia)}, 1, 1, 1, 32)});
    const float indexer_norm[] = {-0.794918418f, -0.715426564f, -0.596188784f, -0.437205106f,
                                  -0.238475516f, 0.0f, 0.278221428f, 0.317967355f};
    for (uint32_t i = 0; i < 8; ++i)
        check(near(iyb.as<float>()[i], indexer_norm[i], 2e-6f), "mx.fast.rms_norm indexer Q/K fixture");
    struct RopeArgs { uint32_t heads, head_dim, rotary_dim, offset; float base, position_scale; } ra{1,256,64,5,1e7f,1};
    auto r = std::vector<float>(256);
    for (uint32_t i = 0; i < r.size(); ++i) r[i] = float(int(i % 19) - 9) * 0.125f;
    auto rb = upload(c, r);
    c.run({dispatch(rope, {mtl::Arg::B(rb), mtl::Arg::V(ra)}, 32, 1, 1, 32)});
    const float rope_golden[] = {0.160342276f, 0.917906523f, -0.504955888f, -1.11908305f,
                                 -1.10958672f, -0.90108037f, -0.0927183405f, -0.100692704f,
                                 -0.0468089581f, 0.040278405f, 0.145223707f, 0.259761721f};
    for (uint32_t i = 0; i < 12; ++i)
        check(near(rb.as<float>()[i], rope_golden[i], 2e-6f), "mx.fast.rope split-half fixture");
}

void indexer_gpu(mtl::Context& c, const mtl::Pipeline& pool, const mtl::Pipeline& norm,
                 const mtl::Pipeline& rope, const mtl::Pipeline& score,
                 const mtl::Pipeline& select, const mtl::Pipeline& expand,
                 const mtl::Pipeline& clear_values) {
    constexpr uint32_t dim = 128, heads = 4, raw_dim = dim * heads, seq = 2;
    struct RopeArgs { uint32_t heads, head_dim, rotary_dim, offset; float base, position_scale; };
    struct NormArgs { uint32_t dim, vectors; float eps; };
    struct ScoreArgs { uint32_t batch, seq, blocks, dim; };
    struct SelectArgs { uint32_t batch, seq, blocks, kv_len, offset; };
    struct ExpandArgs { uint32_t batch, seq, blocks, kv_len, offset; };
    std::vector<float> cache_values(raw_dim, 1.0f);
    auto cache = upload(c, cache_values);
    uint32_t nvalues = raw_dim;
    c.run({dispatch(clear_values, {mtl::Arg::B(cache), mtl::Arg::V(nvalues)}, (nvalues + 127) / 128, 1, 1, 128)});
    check(std::all_of(cache.as<float>(), cache.as<float>() + raw_dim, [](float x) { return x == 0.0f; }),
          "indexer clears cached values");
    std::vector<float> norm_weight(dim);
    for (uint32_t i = 0; i < dim; ++i) norm_weight[i] = 0.7f + float(i % 9) * 0.05f;
    auto nwb = upload(c, norm_weight);
    const uint32_t pad = 0;
    auto pads = upload(c, std::vector<uint32_t>{pad});
    for (uint32_t kv : {2047u, 2048u, 2049u, 2052u, 4096u, 4100u}) {
        const uint32_t blocks = kv / 4, offset = kv - seq;
        auto raw = fixture(size_t(kv) * raw_dim, 0.15f);
        for (auto& x : raw) x = from_bf16(to_bf16(x));
        std::vector<float> pooled(size_t(blocks) * raw_dim);
        auto rb = upload(c, raw), pb = upload(c, pooled);
        uint32_t rawd = raw_dim;
        c.run({dispatch(pool, {mtl::Arg::B(rb), mtl::Arg::B(pb), mtl::Arg::V(blocks), mtl::Arg::V(rawd)},
                        (raw_dim + 127) / 128, blocks, 1, 128)});
        for (uint32_t b = 0; b < blocks; ++b) for (uint32_t j = 0; j < raw_dim; ++j) {
            const float mean = (raw[(b * 4) * raw_dim + j] + raw[(b * 4 + 1) * raw_dim + j] +
                                raw[(b * 4 + 2) * raw_dim + j] + raw[(b * 4 + 3) * raw_dim + j]) * 0.25f;
            pooled[b * raw_dim + j] = from_bf16(to_bf16(mean));
        }
        compare(std::vector<float>(pb.as<float>(), pb.as<float>() + pooled.size()), pooled, "indexer FP32 pool then BF16 cast");
        NormArgs kna{dim, blocks * heads, 1e-6f};
        auto k_normed = std::vector<float>(pooled.size());
        auto knb = upload(c, k_normed);
        c.run({dispatch(norm, {mtl::Arg::B(pb), mtl::Arg::B(nwb), mtl::Arg::B(knb), mtl::Arg::V(kna)},
                        blocks * heads, 1, 1, 32)});
        for (uint32_t v = 0; v < blocks * heads; ++v) {
            float ss = 0;
            for (uint32_t i = 0; i < dim; ++i) ss = std::fma(pooled[v * dim + i], pooled[v * dim + i], ss);
            const float r = 1.0f / std::sqrt(ss / dim + 1e-6f);
            for (uint32_t i = 0; i < dim; ++i) k_normed[v * dim + i] = pooled[v * dim + i] * r * norm_weight[i];
        }
        compare(std::vector<float>(knb.as<float>(), knb.as<float>() + k_normed.size()), k_normed, "indexer pooled K RMSNorm", 1e-4f);
        RopeArgs kra{heads, dim, 64, 0, 1.0e7f, 4.0f};
        c.run({dispatch(rope, {mtl::Arg::B(knb), mtl::Arg::V(kra)}, 32, heads, blocks, 32)});
        for (uint32_t b = 0; b < blocks; ++b) for (uint32_t h = 0; h < heads; ++h)
            for (uint32_t i = 0; i < 32; ++i) {
                const float theta = float(b * 4) / std::pow(1.0e7f, 2.0f * i / 64.0f);
                const size_t base = size_t(b) * raw_dim + h * dim;
                const float l = k_normed[base + i], r = k_normed[base + i + 32];
                k_normed[base + i] = l * std::cos(theta) - r * std::sin(theta);
                k_normed[base + i + 32] = r * std::cos(theta) + l * std::sin(theta);
            }
        const uint32_t qcount = seq * heads;
        auto query = fixture(size_t(seq) * raw_dim, 0.2f), q_normed = std::vector<float>(query.size());
        auto qb = upload(c, query), qnb = upload(c, q_normed);
        NormArgs qna{dim, qcount, 1e-6f};
        c.run({dispatch(norm, {mtl::Arg::B(qb), mtl::Arg::B(nwb), mtl::Arg::B(qnb), mtl::Arg::V(qna)},
                        qcount, 1, 1, 32)});
        for (uint32_t v = 0; v < qcount; ++v) {
            float ss = 0;
            for (uint32_t i = 0; i < dim; ++i) ss = std::fma(query[v * dim + i], query[v * dim + i], ss);
            const float r = 1.0f / std::sqrt(ss / dim + 1e-6f);
            for (uint32_t i = 0; i < dim; ++i) q_normed[v * dim + i] = query[v * dim + i] * r * norm_weight[i];
        }
        compare(std::vector<float>(qnb.as<float>(), qnb.as<float>() + q_normed.size()), q_normed, "indexer Q RMSNorm", 1e-4f);
        RopeArgs qra{heads, dim, 64, offset, 1.0e7f, 1.0f};
        c.run({dispatch(rope, {mtl::Arg::B(qnb), mtl::Arg::V(qra)}, 32, heads, seq, 32)});
        for (uint32_t s = 0; s < seq; ++s) for (uint32_t h = 0; h < heads; ++h)
            for (uint32_t i = 0; i < 32; ++i) {
                const float theta = float(offset + s) / std::pow(1.0e7f, 2.0f * i / 64.0f);
                const size_t base = size_t(s) * raw_dim + h * dim;
                const float l = q_normed[base + i], r = q_normed[base + i + 32];
                q_normed[base + i] = l * std::cos(theta) - r * std::sin(theta);
                q_normed[base + i + 32] = r * std::cos(theta) + l * std::sin(theta);
            }
        std::vector<float> scores(size_t(seq) * blocks);
        auto sb = upload(c, scores);
        ScoreArgs score_args{1, seq, blocks, dim};
        c.run({dispatch(score, {mtl::Arg::B(qnb), mtl::Arg::B(knb), mtl::Arg::B(sb), mtl::Arg::V(score_args)},
                        blocks, seq, 1, 1)});
        for (uint32_t s = 0; s < seq; ++s) for (uint32_t b = 0; b < blocks; ++b) {
            float total = 0;
            for (uint32_t h = 0; h < heads; ++h) {
                float dot = 0;
                for (uint32_t i = 0; i < dim; ++i)
                    dot = std::fma(q_normed[s * raw_dim + h * dim + i], k_normed[b * raw_dim + h * dim + i], dot);
                total += std::max(dot, 0.0f);
            }
            scores[s * blocks + b] = total / std::sqrt(float(dim));
        }
        compare(std::vector<float>(sb.as<float>(), sb.as<float>() + scores.size()), scores,
                "indexer score after Q/K norm and RoPE", 2e-4f);
        std::vector<uint8_t> selected(size_t(seq) * (blocks + 1));
        auto selb = upload(c, selected);
        SelectArgs sa{1, seq, blocks, kv, offset};
        c.run({dispatch(select, {mtl::Arg::B(sb), mtl::Arg::B(selb), mtl::Arg::B(pads), mtl::Arg::V(sa)},
                        seq, 1, 1, 32)});
        std::vector<uint8_t> expected(selected.size());
        for (uint32_t s = 0; s < seq; ++s) {
            const uint32_t qpos = offset + s, content_len = qpos >= pad ? qpos - pad + 1 : 0;
            const uint32_t ncomplete = std::min(content_len / 4, blocks);
            std::vector<uint32_t> order(ncomplete);
            for (uint32_t b = 0; b < ncomplete; ++b) order[b] = b;
            const size_t row = size_t(s) * (blocks + 1);
            if (kv <= 2048) {
                std::fill(expected.begin() + row, expected.begin() + row + ncomplete, uint8_t(1));
            } else {
                std::stable_sort(order.begin(), order.end(), [&](auto l, auto r) { return scores[s * blocks + l] > scores[s * blocks + r]; });
                for (uint32_t i = 0; i < std::min(512u, ncomplete); ++i) expected[row + order[i]] = 1;
            }
            if (qpos >= pad + ncomplete * 4) expected[row + blocks] = 1;
        }
        check(std::equal(expected.begin(), expected.end(), selb.as<uint8_t>()), "per-query visible top512 block selection");
        std::vector<uint8_t> keep(size_t(seq) * kv);
        auto keepb = upload(c, keep);
        ExpandArgs ea{1, seq, blocks, kv, offset};
        c.run({dispatch(expand, {mtl::Arg::B(selb), mtl::Arg::B(keepb), mtl::Arg::B(pads), mtl::Arg::V(ea)},
                        (kv + 127) / 128, seq, 1, 128)});
        for (uint32_t s = 0; s < seq; ++s) {
            const uint32_t qpos = offset + s, content_len = qpos >= pad ? qpos - pad + 1 : 0;
            const uint32_t ncomplete = std::min(content_len / 4, blocks);
            for (uint32_t t = 0; t < kv; ++t) {
                bool visible = false;
                if (t >= pad && t <= qpos) {
                    if (t < pad + ncomplete * 4)
                        visible = expected[size_t(s) * (blocks + 1) + (t - pad) / 4] != 0;
                    else visible = expected[size_t(s) * (blocks + 1) + blocks] != 0;
                }
                check(keepb.as<uint8_t>()[size_t(s) * kv + t] == uint8_t(visible),
                      "per-query token mask includes complete blocks and own partial block");
            }
        }
    }
    constexpr uint32_t batch_case = 2, seq_case = 8, kv_case = 2052;
    constexpr uint32_t blocks_case = kv_case / 4, offset_case = 7;
    const std::vector<uint32_t> pads_case{1, 3};
    auto pad_buffer = upload(c, pads_case);
    std::vector<float> scores_case(size_t(batch_case) * seq_case * blocks_case);
    for (size_t i = 0; i < scores_case.size(); ++i) scores_case[i] = float(i % blocks_case);
    auto score_buffer = upload(c, scores_case);
    std::vector<uint8_t> selected_case(size_t(batch_case) * seq_case * (blocks_case + 1));
    std::vector<uint8_t> keep_case(size_t(batch_case) * seq_case * kv_case);
    auto selected_buffer = upload(c, selected_case), keep_buffer = upload(c, keep_case);
    SelectArgs select_args{batch_case, seq_case, blocks_case, kv_case, offset_case};
    ExpandArgs expand_args{batch_case, seq_case, blocks_case, kv_case, offset_case};
    c.run({dispatch(select, {mtl::Arg::B(score_buffer), mtl::Arg::B(selected_buffer), mtl::Arg::B(pad_buffer), mtl::Arg::V(select_args)},
                    batch_case * seq_case, 1, 1, 32),
           dispatch(expand, {mtl::Arg::B(selected_buffer), mtl::Arg::B(keep_buffer), mtl::Arg::B(pad_buffer), mtl::Arg::V(expand_args)},
                    (kv_case + 127) / 128, batch_case * seq_case, 1, 128)});
    std::vector<uint8_t> expected_selected(selected_case.size()), expected_keep(keep_case.size());
    uint32_t row0_ncomplete = 0, row1_ncomplete = 0;
    bool row0_own_tail = false, row1_own_tail = false;
    for (uint32_t b = 0; b < batch_case; ++b) for (uint32_t s = 0; s < seq_case; ++s) {
        const uint32_t row = b * seq_case + s, qpos = offset_case + s, pad = pads_case[b];
        const uint32_t content_len = qpos >= pad ? qpos - pad + 1 : 0;
        const uint32_t n_complete = std::min(content_len / 4, blocks_case);
        const bool own_tail = qpos >= pad + n_complete * 4;
        if (b == 0 && s == 1) { row0_ncomplete = n_complete; row0_own_tail = own_tail; }
        if (b == 1 && s == 1) { row1_ncomplete = n_complete; row1_own_tail = own_tail; }
        const size_t selected_row = size_t(row) * (blocks_case + 1);
        std::fill(expected_selected.begin() + selected_row,
                  expected_selected.begin() + selected_row + n_complete, uint8_t(1));
        expected_selected[selected_row + blocks_case] = uint8_t(own_tail);
        for (uint32_t t = 0; t < kv_case; ++t) {
            bool visible = false;
            if (t >= pad && t <= qpos) {
                if (t < pad + n_complete * 4)
                    visible = expected_selected[selected_row + (t - pad) / 4] != 0;
                else visible = own_tail;
            }
            expected_keep[size_t(row) * kv_case + t] = uint8_t(visible);
        }
    }
    check(row0_ncomplete == 2 && row1_ncomplete == 1 && row0_own_tail != row1_own_tail,
          "differing left pads change content-relative complete blocks and own-tail visibility");
    check(std::equal(expected_selected.begin(), expected_selected.end(), selected_buffer.as<uint8_t>()),
          "batched left-padded sparse block selection");
    check(std::equal(expected_keep.begin(), expected_keep.end(), keep_buffer.as<uint8_t>()),
          "batched left-padded sparse token expansion");
}

void attention_gpu(mtl::Context& c, const mtl::Pipeline& attn) {
    struct Args { uint32_t batch, seq, kv_len, heads, kv_heads, dim, offset; } a{1, 2, 4, 4, 2, 8, 2};
    auto q = fixture(size_t(a.batch) * a.seq * a.heads * a.dim);
    auto keys = fixture(size_t(a.batch) * a.kv_len * a.kv_heads * a.dim, 0.3f);
    auto vals = fixture(keys.size(), 0.2f);
    std::vector<uint8_t> keep(size_t(a.batch) * a.seq * a.kv_len, 1);
    keep[0 * a.kv_len + 1] = 0; keep[1 * a.kv_len + 0] = 0;
    auto out = std::vector<float>(q.size());
    auto qb = upload(c, q), kb = upload(c, keys), vb = upload(c, vals), mb = upload(c, keep), ob = upload(c, out);
    c.run({dispatch(attn, {mtl::Arg::B(qb), mtl::Arg::B(kb), mtl::Arg::B(vb), mtl::Arg::B(mb), mtl::Arg::B(ob), mtl::Arg::V(a)},
                    (a.dim + 31) / 32, a.heads, a.batch * a.seq, 32)});
    std::vector<float> expected(out.size());
    for (uint32_t s = 0; s < a.seq; ++s) for (uint32_t h = 0; h < a.heads; ++h) {
        const uint32_t hk = h / (a.heads / a.kv_heads);
        std::vector<float> score;
        for (uint32_t t = 0; t <= a.offset + s; ++t) {
            if (!keep[s * a.kv_len + t]) continue;
            float dot = 0;
            for (uint32_t i = 0; i < a.dim; ++i) dot = std::fma(q[(s * a.heads + h) * a.dim + i], keys[(t * a.kv_heads + hk) * a.dim + i], dot);
            score.push_back(dot / std::sqrt(float(a.dim)));
        }
        const float mx = *std::max_element(score.begin(), score.end());
        float denom = 0;
        for (float x : score) denom += std::exp(x - mx);
        for (uint32_t d = 0; d < a.dim; ++d) {
            float n = 0; size_t j = 0;
            for (uint32_t t = 0; t <= a.offset + s; ++t) if (keep[s * a.kv_len + t]) {
                const float w = std::exp(score[j++] - mx);
                n = std::fma(w, vals[(t * a.kv_heads + hk) * a.dim + d], n);
            }
            expected[(s * a.heads + h) * a.dim + d] = n / denom;
        }
    }
    compare(std::vector<float>(ob.as<float>(), ob.as<float>() + out.size()), expected, "causal GQA attention head map");
}

void hyper_gpu(mtl::Context& c, const mtl::Pipeline& norm, const mtl::Pipeline& down,
               const mtl::Pipeline& mix, const mtl::Pipeline& combine) {
    constexpr uint32_t streams = 4, hidden = 2048, rank = 256;
    struct Args { uint32_t hidden, streams, rank; float eps; } a{hidden, streams, rank, 1e-6f};
    std::vector<float> x(size_t(streams) * hidden), weight(x.size()), xn(x.size());
    for (uint32_t s = 0; s < streams; ++s) for (uint32_t d = 0; d < hidden; ++d) {
        x[s * hidden + d] = float(int((d * 3 + s * 5) % 29) - 14) * 0.03125f;
        weight[s * hidden + d] = 0.75f + float(d % 5) * 0.0625f;
    }
    auto xb = upload(c, x), wb = upload(c, weight), xnb = upload(c, xn);
    c.run({dispatch(norm, {mtl::Arg::B(xb), mtl::Arg::B(wb), mtl::Arg::B(xnb), mtl::Arg::V(a)}, 1, streams, 1, 256)});
    for (uint32_t s = 0; s < streams; ++s) {
        float ss = 0; for (uint32_t d = 0; d < hidden; ++d) ss = std::fma(x[s * hidden + d], x[s * hidden + d], ss);
        const float r = 1.0f / std::sqrt(ss / hidden + 1e-6f);
        for (uint32_t d = 0; d < hidden; ++d) xn[s * hidden + d] = x[s * hidden + d] * weight[s * hidden + d] * r;
    }
    compare(std::vector<float>(xnb.as<float>(), xnb.as<float>() + xn.size()), xn, "grouped four-stream hc_norm");
    const float hc_golden[] = {-1.2553618f, -1.06855202f, -0.836907864f, -0.560429335f,
                               -0.239116535f, 0.0896686986f, 0.388564378f, 0.732294381f};
    for (uint32_t i = 0; i < 8; ++i)
        check(near(xnb.as<float>()[i], hc_golden[i], 2e-6f), "mx.fast.rms_norm grouped hc_norm fixture");
    auto down_w = std::vector<float>(size_t(rank + streams) * streams * hidden, 0.0f);
    for (uint32_t r = 0; r < rank + streams; ++r)
        for (uint32_t i = 0; i < streams * hidden; ++i)
            down_w[size_t(r) * streams * hidden + i] = 0.0001f * std::sin(float(r * 37 + i * 11));
    auto downb = upload(c, down_w);
    std::vector<float> low_inj(rank + streams);
    auto lib = upload(c, low_inj);
    c.run({dispatch(down, {mtl::Arg::B(xnb), mtl::Arg::B(downb), mtl::Arg::B(lib), mtl::Arg::V(a)},
                    (rank + streams + 31) / 32, 1, 1, 32)});
    for (uint32_t r = 0; r < rank + streams; ++r) {
        float dot = 0;
        for (uint32_t i = 0; i < streams * hidden; ++i) dot = std::fma(down_w[size_t(r) * streams * hidden + i], xn[i], dot);
        low_inj[r] = r < rank ? silu(dot / 4.0f) : 2.0f * sigmoid(dot / 4.0f);
    }
    compare(std::vector<float>(lib.as<float>(), lib.as<float>() + low_inj.size()), low_inj, "260-row down and injection", 1e-4f);
    auto up = fixture(size_t(streams) * hidden * rank, 0.0005f);
    std::vector<float> expected_mix(hidden);
    auto mixed = upload(c, expected_mix);
    auto upb = upload(c, up);
    for (uint32_t d = 0; d < hidden; ++d) {
        float sum = 0;
        for (uint32_t s = 0; s < streams; ++s) {
            float logit = 0; size_t off = (size_t(s) * hidden + d) * rank;
            for (uint32_t r = 0; r < rank; ++r) logit = std::fma(up[off + r], low_inj[r], logit);
            sum = std::fma(sigmoid(logit), xn[s * hidden + d], sum);
        }
        expected_mix[d] = sum / streams;
    }
    c.run({dispatch(mix, {mtl::Arg::B(xnb), mtl::Arg::B(lib), mtl::Arg::B(upb), mtl::Arg::B(mixed), mtl::Arg::V(a)},
                    (hidden + 127) / 128, 1, 1, 128)});
    compare(std::vector<float>(mixed.as<float>(), mixed.as<float>() + hidden), expected_mix, "gated hyper stream mix", 1e-4f);
    auto branch = fixture(x.size(), 0.3f);
    auto residual = fixture(x.size(), 0.2f);
    std::vector<float> expected(x.size());
    auto output = upload(c, expected);
    auto branchb = upload(c, branch), residualb = upload(c, residual);
    for (uint32_t s = 0; s < streams; ++s) for (uint32_t d = 0; d < hidden; ++d)
        expected[s * hidden + d] = residual[s * hidden + d] + branch[s * hidden + d] * low_inj[rank + s];
    c.run({dispatch(combine, {mtl::Arg::B(residualb), mtl::Arg::B(branchb), mtl::Arg::B(lib), mtl::Arg::B(output), mtl::Arg::V(a)},
                    (x.size() + 127) / 128, 1, 1, 128)});
    compare(std::vector<float>(output.as<float>(), output.as<float>() + expected.size()), expected, "hyper _inject broadcast and residual");
}
}

int main() {
    try {
        mtl::Context ctx;
        const std::string root = STRATA_METAL_ROOT_DIR;
        const int lib = ctx.compile({root + "/kernels/qwen4mlx_gdn.metal", root + "/kernels/qwen4mlx_attn.metal",
                                     root + "/kernels/qwen4mlx_gr.metal"});
        auto p = [&](const char* n) { return ctx.pipeline(lib, n); };
        auto conv=p("q4mlx_gdn_conv_split"), norm=p("q4mlx_gdn_normalize_qk"), step=p("q4mlx_gdn_step");
        auto gated=p("q4mlx_gdn_rms_gated"), rope=p("q4mlx_rope"), pool=p("q4mlx_indexer_pool");
        auto index_norm=p("q4mlx_indexer_norm");
        auto score=p("q4mlx_indexer_score"), select=p("q4mlx_indexer_select"), expand=p("q4mlx_indexer_expand");
        auto clear_values=p("q4mlx_indexer_clear_values");
        auto attn=p("q4mlx_attn"), hn=p("q4mlx_hc_norm"), hd=p("q4mlx_hc_down");
        auto hm=p("q4mlx_hc_mix"), hc=p("q4mlx_hc_combine");
        gdn_gpu(ctx, conv, norm, step, gated);
        rope_gpu(ctx, rope);
        mlx_fixture_gpu(ctx, norm, index_norm, rope);
        indexer_gpu(ctx, pool, index_norm, rope, score, select, expand, clear_values);
        attention_gpu(ctx, attn);
        hyper_gpu(ctx, hn, hd, hm, hc);
        std::puts("qwen4mlx Task 4 GPU parity passed");
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
    return 0;
}
