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
static uint16_t f16(float x) {
    const _Float16 half = static_cast<_Float16>(x);
    uint16_t bits;
    std::memcpy(&bits, &half, sizeof(bits));
    return bits;
}
static float from_f16(uint16_t bits) {
    _Float16 half;
    std::memcpy(&half, &bits, sizeof(bits));
    return static_cast<float>(half);
}

static bool run_case(mtl::Context& ctx, const mtl::Pipeline& pipe, int bits,
                     qwen4mlx::ScaleType type, uint32_t seed,
                     bool output_f16 = false, bool use_offsets = false) {
    constexpr size_t in = 128, out = 9, group = 64;
    const size_t woff = use_offsets ? 16 : 0, soff = use_offsets ? 4 : 0, boff = use_offsets ? 8 : 0;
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
        s16[i] = type == qwen4mlx::ScaleType::BF16 ? bf16(sf[i]) : f16(sf[i]);
        b16[i] = type == qwen4mlx::ScaleType::BF16 ? bf16(bf[i]) : f16(bf[i]);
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
        if (output_f16) expected[r] = from_f16(f16(expected[r]));
    }
    const size_t output_bytes = out * (output_f16 ? sizeof(uint16_t) : sizeof(float));
    auto wbuf = ctx.alloc(woff + packed.size() * sizeof(uint32_t));
    auto sbuf = ctx.alloc(soff + groups * scalar_bytes), bbuf = ctx.alloc(boff + groups * scalar_bytes);
    auto xbuf = ctx.alloc(input.size() * sizeof(float)), ybuf = ctx.alloc(output_bytes);
    std::memcpy(static_cast<uint8_t*>(wbuf.ptr) + woff, packed.data(), packed.size() * sizeof(uint32_t));
    std::memcpy(static_cast<uint8_t*>(sbuf.ptr) + soff, scale_data, groups * scalar_bytes);
    std::memcpy(static_cast<uint8_t*>(bbuf.ptr) + boff, bias_data, groups * scalar_bytes);
    std::memcpy(xbuf.ptr, input.data(), xbuf.bytes);
    auto d = qwen4mlx::dispatch_gemv(pipe, wbuf, sbuf, bbuf, xbuf, ybuf, bits, group, in, out, type,
                                    output_f16, woff, soff, boff);
    ctx.run({d});
    float dot = 0, aa = 0, ee = 0, max_diff = 0;
    for (size_t i = 0; i < out; ++i) {
        const float actual = output_f16 ? from_f16(ybuf.as<uint16_t>()[i]) : ybuf.as<float>()[i];
        dot += actual * expected[i]; aa += actual * actual; ee += expected[i] * expected[i];
        max_diff = std::max(max_diff, std::abs(actual - expected[i]));
    }
    const float cosine = dot / std::sqrt(aa * ee);
    if (!(cosine >= 0.9995f && max_diff < 1e-3f)) {
        std::fprintf(stderr, "bits=%d scale=%d output_f16=%d offsets=%d cosine=%.8f max_abs=%.8g\n",
                     bits, static_cast<int>(type), output_f16, use_offsets, cosine, max_diff);
        return false;
    }
    std::printf("bits=%d scale=%d output_f16=%d offsets=%d cosine=%.8f max_abs=%.8g\n",
                bits, static_cast<int>(type), output_f16, use_offsets, cosine, max_diff);
    ctx.free(wbuf); ctx.free(sbuf); ctx.free(bbuf); ctx.free(xbuf); ctx.free(ybuf);
    return true;
}

static bool test_bf16_nan_rounding(mtl::Context& ctx, const mtl::Pipeline& pipe) {
    uint32_t packed[8];
    std::fill(std::begin(packed), std::end(packed), 0x11111111u);
    uint16_t scale = 0x7fffu, bias = 0;
    float input[64];
    std::fill(std::begin(input), std::end(input), 1.0f);
    auto w = ctx.alloc(sizeof(packed)), s = ctx.alloc(sizeof(scale)), b = ctx.alloc(sizeof(bias));
    auto x = ctx.alloc(sizeof(input)), y = ctx.alloc(sizeof(float));
    std::memcpy(w.ptr, packed, sizeof(packed)); std::memcpy(s.ptr, &scale, sizeof(scale));
    std::memcpy(b.ptr, &bias, sizeof(bias)); std::memcpy(x.ptr, input, sizeof(input));
    ctx.run({qwen4mlx::dispatch_gemv(pipe, w, s, b, x, y, 4, 64, 64, 1, qwen4mlx::ScaleType::BF16)});
    const bool ok = std::isnan(y.as<float>()[0]);
    ctx.free(w); ctx.free(s); ctx.free(b); ctx.free(x); ctx.free(y);
    if (!ok) std::fprintf(stderr, "BF16 quiet NaN dequantization did not remain NaN\n");
    return ok;
}

int main() {
    mtl::Context ctx;
    const std::string root = STRATA_METAL_ROOT_DIR;

    const int lib = ctx.compile({root + "/kernels/qwen4mlx_quant.metal", root + "/kernels/qwen4mlx_gemv.metal"});
    const auto pipe = ctx.pipeline(lib, "q4mlx_gemv");
    if (!run_case(ctx, pipe, 4, qwen4mlx::ScaleType::BF16, 1) ||
        !run_case(ctx, pipe, 5, qwen4mlx::ScaleType::BF16, 2) ||
        !run_case(ctx, pipe, 8, qwen4mlx::ScaleType::BF16, 3) ||
        !run_case(ctx, pipe, 4, qwen4mlx::ScaleType::F32, 4) ||
        !run_case(ctx, pipe, 4, qwen4mlx::ScaleType::F16, 5, true, true) ||
        !run_case(ctx, pipe, 5, qwen4mlx::ScaleType::F16, 6) ||
        !test_bf16_nan_rounding(ctx, pipe)) return 1;
    std::puts("qwen4mlx GEMV parity passed: cosine >= 0.9995, max abs < 1e-3");
    return 0;
}
