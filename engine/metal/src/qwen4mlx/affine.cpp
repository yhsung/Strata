#include "qwen4mlx/affine.h"

#include <bit>
#include <cmath>
#include <stdexcept>

namespace qwen4mlx::affine {
namespace {
float half_to_float(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exponent = (h >> 10) & 0x1fu;
    uint32_t fraction = h & 0x03ffu;
    uint32_t bits;
    if (exponent == 0) {
        if (fraction == 0) return std::bit_cast<float>(sign);
        int e = -14;
        while ((fraction & 0x0400u) == 0) { fraction <<= 1; --e; }
        fraction &= 0x03ffu;
        bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (fraction << 13);
    } else if (exponent == 0x1fu) {
        bits = sign | 0x7f800000u | (fraction << 13);
    } else {
        bits = sign | ((exponent + 112u) << 23) | (fraction << 13);
    }
    return std::bit_cast<float>(bits);
}

float load_scale(const void* data, ScaleType type, size_t i) {
    if (type == ScaleType::F32) return static_cast<const float*>(data)[i];
    const uint16_t raw = static_cast<const uint16_t*>(data)[i];
    if (type == ScaleType::BF16) return std::bit_cast<float>(static_cast<uint32_t>(raw) << 16);
    if (type == ScaleType::F16) return half_to_float(raw);
    throw std::invalid_argument("unknown affine scale dtype");
}
uint16_t float_to_bfloat16(float value) {
    uint32_t bits = std::bit_cast<uint32_t>(value);
    if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu))
        return static_cast<uint16_t>((bits >> 16) | 0x40u);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(bits >> 16);
}

uint16_t float_to_half(float value) {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const uint32_t exponent = (bits >> 23) & 0xffu;
    const uint32_t fraction = bits & 0x7fffffu;
    if (exponent == 0xffu) return static_cast<uint16_t>(sign | 0x7c00u | (fraction ? 0x0200u : 0u));
    const int e = static_cast<int>(exponent) - 127;
    if (e > 15) return static_cast<uint16_t>(sign | 0x7c00u);
    if (e >= -14) {
        uint32_t mantissa = fraction + 0xfffu + ((fraction >> 13) & 1u);
        uint32_t half_exp = static_cast<uint32_t>(e + 15);
        if (mantissa & 0x800000u) {
            mantissa = 0;
            if (++half_exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
        }
        return static_cast<uint16_t>(sign | (half_exp << 10) | (mantissa >> 13));
    }
    if (e < -25) return sign;
    const uint32_t significand = fraction | 0x800000u;
    const unsigned shift = static_cast<unsigned>(-e - 1);
    const uint32_t rounding = (1u << (shift - 1)) - 1u + ((significand >> shift) & 1u);
    return static_cast<uint16_t>(sign | ((significand + rounding) >> shift));
}

float round_to_scale_type(float value, ScaleType type) {
    if (type == ScaleType::F32) return value;
    if (type == ScaleType::BF16) return std::bit_cast<float>(static_cast<uint32_t>(float_to_bfloat16(value)) << 16);
    return half_to_float(float_to_half(value));
}
}  // namespace

std::vector<float> dequant(const uint32_t* packed, const void* scales, const void* biases,
                           ScaleType scale_type, int bits, int group, size_t n) {
    if (bits != 4 && bits != 5 && bits != 8) throw std::invalid_argument("affine dequant supports only 4-, 5-, and 8-bit weights");
    if (group != 64) throw std::invalid_argument("affine dequant supports only group size 64");
    if (n % static_cast<size_t>(group) != 0) throw std::invalid_argument("affine dequant input dimension must be divisible by group size 64");
    if (!packed || !scales || !biases) throw std::invalid_argument("affine dequant received null input");
    if (scale_type != ScaleType::F32 && scale_type != ScaleType::F16 && scale_type != ScaleType::BF16)
        throw std::invalid_argument("unknown affine scale dtype");

    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        uint32_t q;
        if (bits == 4) {
            q = (packed[i / 8] >> ((i % 8) * 4)) & 0xfu;
        } else if (bits == 8) {
            q = (packed[i / 4] >> ((i % 4) * 8)) & 0xffu;
        } else {
            const size_t bit = i * 5;
            const size_t word = bit / 32;
            const unsigned shift = static_cast<unsigned>(bit % 32);
            uint64_t bits_value = packed[word] >> shift;
            if (shift > 27) bits_value |= static_cast<uint64_t>(packed[word + 1]) << (32 - shift);
            q = static_cast<uint32_t>(bits_value & 31u);
        }
        const size_t group_index = i / static_cast<size_t>(group);
        out[i] = round_to_scale_type(load_scale(scales, scale_type, group_index) * static_cast<float>(q) +
                                     load_scale(biases, scale_type, group_index), scale_type);
    }
    return out;
}

}  // namespace qwen4mlx::affine
