#include "mtl_rt.h"
#include "qwen4mlx/affine.h"
#include "qwen4mlx/gemv.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#ifndef STRATA_METAL_ROOT_DIR
#define STRATA_METAL_ROOT_DIR "."
#endif

static uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static bool run_case(mtl::Context& ctx, const mtl::Pipeline& pipe, int bits,
                     qwen4mlx::ScaleType type, uint32_t seed) {
    constexpr size_t in = 128, out = 9, group = 64;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> word;
    std::uniform_real_distribution<float> val(-0.2f, 0.2f), xv(-0.8f, 0.8f);
    std::vector<uint32_t> packed(out * in * bits / 32);
    for (auto& w : packed) w = word(rng);
    const size_t groups = out * in / group;
    std::vector<float> sf(groups), bf(groups);
    std::vector<uint16_t> s16(groups), b16(groups);
    for (size_t i = 0; i < groups; ++i) {
        sf[i] = 0.005f + std::abs(val(rng)); bf[i] = val(rng);
        s16[i] = bf16(sf[i]); b16[i] = bf16(bf[i]);
    }
    const void* scale_data = type == qwen4mlx::ScaleType::F32 ? static_cast<const void*>(sf.data()) : s16.data();
    const void* bias_data = type == qwen4mlx::ScaleType::F32 ? static_cast<const void*>(bf.data()) : b16.data();
    const size_t scalar_bytes = type == qwen4mlx::ScaleType::F32 ? sizeof(float) : sizeof(uint16_t);
    std::vector<float> input(in), expected(out);
    for (auto& x : input) x = xv(rng);
    for (size_t r = 0; r < out; ++r) {
        auto row = qwen4mlx::affine::dequant(packed.data() + r * (in * bits / 32),
            static_cast<const uint8_t*>(scale_data) + r * (in / group) * scalar_bytes,
            static_cast<const uint8_t*>(bias_data) + r * (in / group) * scalar_bytes, type,
            bits, group, in);
        for (size_t c = 0; c < in; ++c) expected[r] += row[c] * input[c];
    }
    auto wbuf = ctx.alloc(packed.size() * sizeof(uint32_t));
    auto sbuf = ctx.alloc(groups * scalar_bytes), bbuf = ctx.alloc(groups * scalar_bytes);
    auto xbuf = ctx.alloc(input.size() * sizeof(float)), ybuf = ctx.alloc(expected.size() * sizeof(float));
    std::memcpy(wbuf.ptr, packed.data(), wbuf.bytes);
    std::memcpy(sbuf.ptr, scale_data, sbuf.bytes); std::memcpy(bbuf.ptr, bias_data, bbuf.bytes);
    std::memcpy(xbuf.ptr, input.data(), xbuf.bytes);
    auto d = qwen4mlx::dispatch_gemv(pipe, wbuf, sbuf, bbuf, xbuf, ybuf, bits, group, in, out, type);
    ctx.run({d});
    const float* actual = ybuf.as<float>();
    float dot = 0, aa = 0, ee = 0, max_diff = 0;
    for (size_t i = 0; i < out; ++i) {
        dot += actual[i] * expected[i]; aa += actual[i] * actual[i]; ee += expected[i] * expected[i];
        max_diff = std::max(max_diff, std::abs(actual[i] - expected[i]));
    }
    const float cosine = dot / std::sqrt(aa * ee);
    if (!(cosine >= 0.9995f && max_diff < 1e-3f)) {
        std::fprintf(stderr, "bits=%d cosine=%.8f max_abs=%.8g\n", bits, cosine, max_diff);
        return false;
    }
    ctx.free(wbuf); ctx.free(sbuf); ctx.free(bbuf); ctx.free(xbuf); ctx.free(ybuf);
    return true;
}

int main() {
    mtl::Context ctx;
    const std::string root = STRATA_METAL_ROOT_DIR;
    const int lib = ctx.compile({root + "/kernels/qwen4mlx_quant.metal", root + "/kernels/qwen4mlx_gemv.metal"});
    const auto pipe = ctx.pipeline(lib, "q4mlx_gemv");
    if (!run_case(ctx, pipe, 4, qwen4mlx::ScaleType::BF16, 1) ||
        !run_case(ctx, pipe, 5, qwen4mlx::ScaleType::BF16, 2) ||
        !run_case(ctx, pipe, 8, qwen4mlx::ScaleType::BF16, 3) ||
        !run_case(ctx, pipe, 4, qwen4mlx::ScaleType::F32, 4)) return 1;
    std::puts("qwen4mlx GEMV parity passed: cosine >= 0.9995, max abs < 1e-3");
    return 0;
}
