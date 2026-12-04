#include "qwen4mlx/affine.h"

#include <cstdio>
#include <stdexcept>

namespace {
void expect(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
void test_four_bit_order() {
    const uint32_t packed[16] = {0x76543210u, 0xfedcba98u};
    const float scale[] = {2.0f}, bias[] = {-1.0f};
    const auto out = qwen4mlx::affine::dequant(packed, scale, bias, qwen4mlx::ScaleType::F32, 4, 64, 64);
    for (int i = 0; i < 8; ++i) expect(out[i] == 2.0f * i - 1.0f, "4-bit low-field order");
}
void test_eight_bit_order() {
    const uint32_t packed[16] = {0x04030201u, 0x88776655u};
    const float scale[] = {0.5f}, bias[] = {1.0f};
    const auto out = qwen4mlx::affine::dequant(packed, scale, bias, qwen4mlx::ScaleType::F32, 8, 64, 64);
    for (int i = 0; i < 4; ++i) expect(out[i] == 0.5f * (i + 1) + 1.0f, "8-bit low-field order");
}
void test_five_bit_cross_word() {
    const uint32_t packed[10] = {0x8a418820u, 0xc5a92839u, 0xca307b9au, 0x38bdab49u, 0xffbbcdebu,
                                 0x8a418820u, 0xc5a92839u, 0xca307b9au, 0x38bdab49u, 0xffbbcdebu};
    const float scale[] = {1.0f}, bias[] = {0.0f};
    const auto out = qwen4mlx::affine::dequant(packed, scale, bias, qwen4mlx::ScaleType::F32, 5, 64, 64);
    for (size_t i = 0; i < out.size(); ++i) expect(out[i] == static_cast<float>(i % 32), "5-bit LSB stream across word boundary");
}
void test_bfloat16_round_to_even() {
    uint32_t packed[16];
    for (auto& word : packed) word = 0x11111111u;
    const uint16_t scale[] = {0x3f80}, bias[] = {0x3b80};
    const auto out = qwen4mlx::affine::dequant(packed, scale, bias, qwen4mlx::ScaleType::BF16, 4, 64, 64);
    for (float value : out) expect(value == 1.0f, "BF16 output ties round to even");
}
void test_half_round_to_even() {
    uint32_t packed[16];
    for (auto& word : packed) word = 0x11111111u;
    const uint16_t scale[] = {0x3c00}, bias[] = {0x1000};
    const auto out = qwen4mlx::affine::dequant(packed, scale, bias, qwen4mlx::ScaleType::F16, 4, 64, 64);
    for (float value : out) expect(value == 1.0f, "F16 output ties round to even");
}
void test_bfloat16_scales() {
    const uint32_t packed[16] = {};
    const uint16_t scale[] = {0x3f80}, bias[] = {0xbf80};
    const auto out = qwen4mlx::affine::dequant(packed, scale, bias, qwen4mlx::ScaleType::BF16, 4, 64, 64);
    for (float value : out) expect(value == -1.0f, "BF16 scales upcast exactly to FP32");
}
void test_half_scales() {
    const uint32_t packed[16] = {};
    const uint16_t scale[] = {0x3c00}, bias[] = {0xbc00};
    const auto out = qwen4mlx::affine::dequant(packed, scale, bias, qwen4mlx::ScaleType::F16, 4, 64, 64);
    for (float value : out) expect(value == -1.0f, "F16 scales convert to FP32");
}
void test_rejects_bad_group() {
    const uint32_t packed[16] = {};
    const float scale[] = {1}, bias[] = {0};
    bool threw = false;
    try { (void)qwen4mlx::affine::dequant(packed, scale, bias, qwen4mlx::ScaleType::F32, 4, 32, 64); }
    catch (const std::invalid_argument&) { threw = true; }
    expect(threw, "only group size 64 is supported");
}
void test_rejects_partial_group() {
    const uint32_t packed[16] = {};
    const float scale[] = {1}, bias[] = {0};
    bool threw = false;
    try { (void)qwen4mlx::affine::dequant(packed, scale, bias, qwen4mlx::ScaleType::F32, 4, 64, 63); }
    catch (const std::invalid_argument&) { threw = true; }
    expect(threw, "input dimension must be divisible by group size 64");
}
void test_rejects_unsupported_bits() {
    const uint32_t packed[16] = {};
    const float scale[] = {1}, bias[] = {0};
    bool threw = false;
    try { (void)qwen4mlx::affine::dequant(packed, scale, bias, qwen4mlx::ScaleType::F32, 3, 64, 64); }
    catch (const std::invalid_argument&) { threw = true; }
    expect(threw, "unsupported bit width rejected");
}
void test_rejects_unknown_scale_type() {
    const uint32_t packed[16] = {};
    const float scale[] = {1}, bias[] = {0};
    bool threw = false;
    try { (void)qwen4mlx::affine::dequant(packed, scale, bias, static_cast<qwen4mlx::ScaleType>(99), 4, 64, 64); }
    catch (const std::invalid_argument&) { threw = true; }
    expect(threw, "unknown scale dtype rejected");
}
}
int main() {
    try {
        test_four_bit_order();
        test_eight_bit_order();
        test_five_bit_cross_word();
        test_bfloat16_round_to_even();
        test_half_round_to_even();
        test_bfloat16_scales();
        test_half_scales();
        test_rejects_bad_group();
        test_rejects_partial_group();
        test_rejects_unsupported_bits();
        test_rejects_unknown_scale_type();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "qwen4mlx affine test failed: %s\n", e.what());
        return 1;
    }
    std::puts("qwen4mlx affine test passed");
    return 0;
}
