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
struct RouteArgs { uint32_t experts, top_k; };
struct ExpertArgs { uint32_t n_in, n_out, group, bits, scale_type, words_per_expert, groups_per_expert, slot; };
mtl::Buffer upload(mtl::Context& c, const void* p, size_t n) {
    auto b = c.alloc(n); std::memcpy(b.ptr, p, n); return b;
}
mtl::Dispatch dispatch(const mtl::Pipeline& p, std::vector<mtl::Arg> args, uint32_t count) {
    mtl::Dispatch d; d.p = &p; d.args = std::move(args); d.grid[0] = (count + 31) / 32; d.tg[0] = 32; return d;
}
}

int main() {
    try {
        mtl::Context ctx;
        const std::string root = STRATA_METAL_ROOT_DIR;
        const int lib = ctx.compile({root + "/kernels/qwen4mlx_moe.metal"});
        auto route = ctx.pipeline(lib, "q4mlx_moe_route");
        auto expert = ctx.pipeline(lib, "q4mlx_moe_expert_gemv");
        auto shared_gate = ctx.pipeline(lib, "q4mlx_moe_shared_gate");
        auto combine = ctx.pipeline(lib, "q4mlx_moe_combine");

        std::vector<float> logits(256);
        for (uint32_t i = 0; i < logits.size(); ++i) logits[i] = float(i) * 0.01f;
        auto logits_b = upload(ctx, logits.data(), logits.size() * sizeof(float));
        auto ids = ctx.alloc(8 * sizeof(uint32_t)), weights = ctx.alloc(8 * sizeof(float));
        RouteArgs route_args{256, 8};
        ctx.run({dispatch(route, {mtl::Arg::B(logits_b), mtl::Arg::B(ids), mtl::Arg::B(weights), mtl::Arg::V(route_args)}, 1)});
        float maximum = logits[255], denominator = 0.0f;
        for (uint32_t k = 0; k < 8; ++k) {
            const uint32_t want_id = 255 - k;
            check(ids.as<uint32_t>()[k] == want_id, "top-8 expert ids");
            denominator += std::exp(logits[want_id] - maximum);
        }
        for (uint32_t k = 0; k < 8; ++k)
            check(std::abs(weights.as<float>()[k] - std::exp(logits[255-k] - maximum) / denominator) < 1e-6f,
                  "selected-logit softmax");

        constexpr uint32_t in = 64, out = 2, words_per_expert = out * in / 8;
        std::vector<uint32_t> packed(256 * words_per_expert);
        std::vector<uint16_t> scales(256 * out), biases(256 * out, 0);
        for (uint32_t e = 0; e < 256; ++e) {
            const uint32_t q = e % 15 + 1;
            const uint32_t nibble = q * 0x11111111u;
            std::fill(packed.begin() + e * words_per_expert, packed.begin() + (e + 1) * words_per_expert, nibble);
            for (uint32_t r = 0; r < out; ++r) scales[e * out + r] = 0x3f80; // bf16(1)
        }
        std::vector<float> x(in, 1.0f), expert_result(8 * out);
        auto packed_b = upload(ctx, packed.data(), packed.size() * sizeof(uint32_t));
        auto scales_b = upload(ctx, scales.data(), scales.size() * sizeof(uint16_t));
        auto biases_b = upload(ctx, biases.data(), biases.size() * sizeof(uint16_t));
        auto x_b = upload(ctx, x.data(), x.size() * sizeof(float));
        auto ey = upload(ctx, expert_result.data(), expert_result.size() * sizeof(float));
        for (uint32_t slot = 0; slot < 8; ++slot) {
            ExpertArgs a{in, out, 64, 4, 2, words_per_expert, out, slot};
            ctx.run({dispatch(expert, {mtl::Arg::B(packed_b), mtl::Arg::B(scales_b), mtl::Arg::B(biases_b),
                                       mtl::Arg::B(ids), mtl::Arg::B(x_b), mtl::Arg::B(ey), mtl::Arg::V(a)}, out)});
            const float want = float((255 - slot) % 15 + 1) * in;
            check(std::abs(ey.as<float>()[slot * out] - want) < 1e-3f &&
                  std::abs(ey.as<float>()[slot * out + 1] - want) < 1e-3f, "stacked expert leading-dimension slice");
        }

        std::vector<float> gate_weight(in, 0.1f), shared_y(out, 2.0f), result(out);
        auto gate_w_b = upload(ctx, gate_weight.data(), gate_weight.size() * sizeof(float));
        auto gate_b = ctx.alloc(sizeof(float));
        uint32_t n = in;
        ctx.run({dispatch(shared_gate, {mtl::Arg::B(x_b), mtl::Arg::B(gate_w_b), mtl::Arg::B(gate_b), mtl::Arg::V(n)}, 1)});
        check(std::abs(gate_b.as<float>()[0] - 1.0f / (1.0f + std::exp(-6.4f))) < 1e-6f, "shared expert sigmoid gate");
        auto shared_y_b = upload(ctx, shared_y.data(), shared_y.size() * sizeof(float));
        auto out_b = upload(ctx, result.data(), result.size() * sizeof(float));
        uint32_t shape[2] = {out, 8};
        mtl::Dispatch cd = dispatch(combine, {mtl::Arg::B(ey), mtl::Arg::B(weights), mtl::Arg::B(shared_y_b),
            mtl::Arg::B(gate_b), mtl::Arg::B(out_b), mtl::Arg::V(shape)}, out);
        ctx.run({cd});
        for (uint32_t d = 0; d < out; ++d) {
            float want = gate_b.as<float>()[0] * shared_y[d];
            for (uint32_t k = 0; k < 8; ++k) want += weights.as<float>()[k] * ey.as<float>()[k * out + d];
            check(std::abs(out_b.as<float>()[d] - want) < 1e-3f, "selected experts plus shared output");
        }
    } catch (const std::exception& e) { std::fprintf(stderr, "qwen4mlx_moe_test: %s\n", e.what()); return 1; }
    return 0;
}
