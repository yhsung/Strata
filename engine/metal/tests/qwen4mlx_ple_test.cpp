#include "mtl_rt.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <cstdio>
#include <utility>

#ifndef STRATA_METAL_ROOT_DIR
#define STRATA_METAL_ROOT_DIR "."
#endif

namespace {
void check(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }
mtl::Buffer upload(mtl::Context& c, const void* p, size_t n) {
    auto b = c.alloc(n); std::memcpy(b.ptr, p, n); return b;
}
mtl::Dispatch dispatch(const mtl::Pipeline& p, std::vector<mtl::Arg> args,
                       uint32_t gx, uint32_t gy = 1) {
    mtl::Dispatch d; d.p = &p; d.args = std::move(args); d.grid[0] = (gx + 31) / 32; d.grid[1] = gy;
    d.tg[0] = 32; return d;
}
uint16_t bf16(float x) {
    uint32_t bits; std::memcpy(&bits, &x, sizeof(bits));
    return static_cast<uint16_t>((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}
}

int main() {
    try {
        mtl::Context ctx;
        const std::string root = STRATA_METAL_ROOT_DIR;
        const int lib = ctx.compile({root + "/kernels/qwen4mlx_ple.metal"});
        auto lookup = ctx.pipeline(lib, "q4mlx_ple_lookup");
        auto gate = ctx.pipeline(lib, "q4mlx_ple_gate");
        auto conv = ctx.pipeline(lib, "q4mlx_ple_conv");

        // Compact independent per-head fixtures: lookup must use mixed[h] % size[h], never a flat/global id.
        std::vector<uint64_t> sizes(16), offsets(16), scale_offsets(16), mixed(16);
        std::vector<uint32_t> packed;
        std::vector<uint16_t> scales, biases;
        for (uint32_t h = 0; h < 16; ++h) {
            sizes[h] = 11 + 2 * h;
            offsets[h] = packed.size(); scale_offsets[h] = scales.size();
            mixed[h] = 0x1020304050607080ull + h * 7919;
            const uint32_t q = h % 14 + 1;
            packed.resize(packed.size() + sizes[h] * 16, q * 0x11111111u);
            scales.resize(scales.size() + sizes[h] * 2, bf16(1.0f));
            biases.resize(biases.size() + sizes[h] * 2, bf16(0.0f));
        }
        auto p = upload(ctx, packed.data(), packed.size() * sizeof(uint32_t));
        auto s = upload(ctx, scales.data(), scales.size() * sizeof(uint16_t));
        auto b = upload(ctx, biases.data(), biases.size() * sizeof(uint16_t));
        auto o = upload(ctx, offsets.data(), offsets.size() * sizeof(uint64_t));
        auto so = upload(ctx, scale_offsets.data(), scale_offsets.size() * sizeof(uint64_t));
        auto z = upload(ctx, sizes.data(), sizes.size() * sizeof(uint64_t));
        auto m = upload(ctx, mixed.data(), mixed.size() * sizeof(uint64_t));
        auto out = ctx.alloc(16 * 128 * sizeof(float));
        uint32_t type = 2;
        ctx.run({dispatch(lookup, {mtl::Arg::B(p), mtl::Arg::B(s), mtl::Arg::B(b), mtl::Arg::B(o),
                                    mtl::Arg::B(so), mtl::Arg::B(z), mtl::Arg::B(m), mtl::Arg::B(out),
                                    mtl::Arg::V(type)}, 16 * 128)});
        for (uint32_t h = 0; h < 16; ++h) {
            const float want = float(h % 14 + 1);
            for (uint32_t d = 0; d < 128; ++d)
                check(std::abs(out.as<float>()[h * 128 + d] - want) < 1e-5f, "per-head direct row lookup");
        }

        std::vector<float> key(8192, 1.0f), query(8192, 0.0f), value(8192, 2.0f);
        auto key_b = upload(ctx, key.data(), key.size() * sizeof(float));
        auto query_b = upload(ctx, query.data(), query.size() * sizeof(float));
        auto value_b = upload(ctx, value.data(), value.size() * sizeof(float));
        auto gated_b = ctx.alloc(8192 * sizeof(float));
        ctx.run({dispatch(gate, {mtl::Arg::B(key_b), mtl::Arg::B(query_b), mtl::Arg::B(value_b), mtl::Arg::B(gated_b)}, 2048, 4)});
        for (size_t i = 0; i < 8192; ++i) {
            const float want = 2.0f / (1.0f + std::exp(-std::sqrt(1e-6f)));
            check(std::abs(gated_b.as<float>()[i] - want) < 1e-4f, "PLE signed sqrt gate");
        }

        std::vector<float> conv_input(4 * 2048), conv_weight(2048 * 4, 0.0f);
        for (uint32_t t = 0; t < 4; ++t) std::fill(conv_input.begin() + t * 2048, conv_input.begin() + (t + 1) * 2048, float(t + 1));
        conv_weight[2] = 1.0f;
        auto ci = upload(ctx, conv_input.data(), conv_input.size() * sizeof(float));
        auto cw = upload(ctx, conv_weight.data(), conv_weight.size() * sizeof(float));
        auto co = ctx.alloc(conv_input.size() * sizeof(float));
        struct ConvArgs { uint32_t seq, streams, hidden, kernel; } ca{4, 4, 2048, 4};
        mtl::Dispatch cd = dispatch(conv, {mtl::Arg::B(ci), mtl::Arg::B(cw), mtl::Arg::B(co), mtl::Arg::V(ca)}, 2048, 4);
        ctx.run({cd});
        for (uint32_t t = 0; t < 4; ++t) {
            const float source = t == 3 ? 1.0f : 0.0f;
            const float want = float(t + 1) + source / (1.0f + std::exp(-source));
            check(std::abs(co.as<float>()[t * 2048] - want) < 1e-5f, "PLE dilation-3 residual convolution");
        }
    } catch (const std::exception& e) { std::fprintf(stderr, "qwen4mlx_ple_test: %s\n", e.what()); return 1; }
    return 0;
}
