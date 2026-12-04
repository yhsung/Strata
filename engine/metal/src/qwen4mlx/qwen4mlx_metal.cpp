#include <stdexcept>
#include "qwen4mlx/qwen4mlx_metal.h"
#include "qwen4mlx/safetensors.h"
#include "qwen4mlx/gemv.h"
#include "mtl_rt.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>

namespace qwen4mlx {
namespace {
constexpr uint64_t kMask64 = std::numeric_limits<uint64_t>::max();
constexpr uint64_t kGamma = 0x9E3779B97F4A7C15ull;
constexpr uint64_t kM1 = 0xBF58476D1CE4E5B9ull;
constexpr uint64_t kM2 = 0x94D049BB133111EBull;
constexpr uint64_t kSeed = 1234;
constexpr uint64_t kVocabSize = 248320;
constexpr uint64_t kVocabBase = 10000000;

uint64_t splitmix64(uint64_t v) {
    v = (v + kGamma) & kMask64;
    v = ((v ^ (v >> 30)) * kM1) & kMask64;
    v = ((v ^ (v >> 27)) * kM2) & kMask64;
    return (v ^ (v >> 31)) & kMask64;
}
bool is_prime(uint64_t n) {
    if (n < 2) return false;
    if ((n & 1) == 0) return n == 2;
    for (uint64_t d = 3; d <= n / d; d += 2) if (n % d == 0) return false;
    return true;
}
const std::array<uint64_t, 3>& ple_multipliers() {
    static const std::array<uint64_t, 3> values = [] {
        const uint64_t half = (((uint64_t(1) << 63) - 1) / kVocabSize) / 2;
        std::array<uint64_t, 3> result{};
        for (size_t i = 0; i < result.size(); ++i)
            result[i] = 2 * (splitmix64(kSeed + kGamma * (i + 1)) % half) + 1;
        return result;
    }();
    return values;
}
const std::array<uint64_t, 16>& ple_head_sizes() {
    static const std::array<uint64_t, 16> values = [] {
        std::array<uint64_t, 16> result{};
        uint64_t candidate = kVocabBase;
        for (auto& size : result) {
            do { ++candidate; } while (!is_prime(candidate));
            size = candidate;
        }
        return result;
    }();
    return values;
}
float bf16_to_float(uint16_t raw) {
    uint32_t bits = uint32_t(raw) << 16;
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}
}

std::vector<uint64_t> ple_ngram_rows(const int32_t* tokens, size_t count, int32_t eos_token) {
    std::vector<uint64_t> rows(count * 16);
    const auto& mult = ple_multipliers();
    const auto& sizes = ple_head_sizes();
    for (size_t t = 0; t < count; ++t) {
        const int32_t current = tokens[t];
        const int32_t previous = t ? tokens[t - 1] : eos_token;
        const int32_t older = (previous == eos_token) ? eos_token : (t >= 2 ? tokens[t - 2] : eos_token);
        const uint64_t bigram = (uint64_t(uint32_t(current)) * mult[0]) ^
                                (uint64_t(uint32_t(previous)) * mult[1]);
        const uint64_t trigram = bigram ^ (uint64_t(uint32_t(older)) * mult[2]);
        for (size_t h = 0; h < 8; ++h) rows[t * 16 + h] = bigram % sizes[h];
        for (size_t h = 8; h < 16; ++h) rows[t * 16 + h] = trigram % sizes[h];
    }
    return rows;
}

struct Qwen4MlxMetalEngine::Impl {
    std::unique_ptr<Reader> reader;
    mtl::Context ctx;
    int gemv_lib = -1;
    mtl::Pipeline gemv;
    mtl::Pipeline gemv_bf16;
    std::unordered_map<std::string, mtl::Buffer> tensors;
    mtl::Buffer hidden, logits;
    size_t position = 0;
    int max_context = 0;

    mtl::Buffer wrap_tensor(const Tensor& tensor) {
        const std::string key = tensor.shard + "@" + std::to_string(tensor.file_offset);
        auto it = tensors.find(key);
        if (it != tensors.end()) return it->second;
        const void* base = reader->shard_mapping_base(tensor.shard);
        if (!base) throw std::runtime_error("missing shard mapping for " + tensor.shard);
        mtl::Buffer buffer = ctx.wrap_ranges(const_cast<void*>(base),
                                             {{tensor.file_offset, tensor.file_offset + tensor.bytes}});
        tensors[key] = buffer;
        return buffer;
    }
    ~Impl() {
        for (auto& entry : tensors) ctx.free(entry.second);
        ctx.free(hidden);
        ctx.free(logits);
    }
};

Qwen4MlxMetalEngine::Qwen4MlxMetalEngine() = default;
Qwen4MlxMetalEngine::~Qwen4MlxMetalEngine() = default;

bool Qwen4MlxMetalEngine::open(const std::string& model_dir, int max_context, std::string& error) {
    if (max_context < 4100) { error = "--max-context must be >= 4100"; return false; }
    impl_ = std::make_unique<Impl>();
    impl_->reader = Reader::open(model_dir, &error);
    if (!impl_->reader) return false;
    if (impl_->reader->largest_tensor_bytes() >= impl_->ctx.max_buffer_length()) {
        error = "largest tensor exceeds device maxBufferLength"; return false;
    }
    std::string why;
#ifndef STRATA_METAL_ROOT_DIR
#define STRATA_METAL_ROOT_DIR "."
#endif
    impl_->gemv_lib = impl_->ctx.compile_try({
        std::string(STRATA_METAL_ROOT_DIR) + "/kernels/qwen4mlx_quant.metal",
        std::string(STRATA_METAL_ROOT_DIR) + "/kernels/qwen4mlx_gemv.metal"}, "", false, &why);
    if (impl_->gemv_lib < 0) { error = "Metal compile failed: " + why; return false; }
    impl_->gemv = impl_->ctx.pipeline(impl_->gemv_lib, "q4mlx_gemv");
    impl_->gemv_bf16 = impl_->ctx.pipeline(impl_->gemv_lib, "q4mlx_gemv_bf16");
    impl_->hidden = impl_->ctx.alloc(2048 * sizeof(float));
    impl_->logits = impl_->ctx.alloc(248320 * sizeof(float));
    impl_->max_context = max_context;
    return true;
}

void Qwen4MlxMetalEngine::reset() { if (impl_) impl_->position = 0; }

bool Qwen4MlxMetalEngine::forward_chunk(const int32_t* tokens, size_t count,
                                        const float*& logits, std::string& error) {
    if (!impl_) { error = "engine is not open"; return false; }
    if (!tokens || count == 0) { error = "tokens must contain at least one id"; return false; }
    if (impl_->position + count > static_cast<size_t>(impl_->max_context)) {
        error = "prompt exceeds --max-context"; return false;
    }
    for (size_t i = 0; i < count; ++i)
        if (tokens[i] < 0 || tokens[i] >= 248320) { error = "token id outside vocabulary"; return false; }

    const Tensor* embedding = impl_->reader->find("model.embed_tokens.weight");
    if (!embedding) { error = "missing model.embed_tokens.weight"; return false; }
    if (embedding->dtype == "BF16") {
        const uint16_t* row = reinterpret_cast<const uint16_t*>(embedding->data) +
                               static_cast<size_t>(tokens[count - 1]) * 2048;
        float* hidden = impl_->hidden.as<float>();
        for (size_t i = 0; i < 2048; ++i) hidden[i] = bf16_to_float(row[i]);
    } else { error = "unsupported embedding dtype: " + embedding->dtype; return false; }

    const Tensor* lm_weight = impl_->reader->find("lm_head.weight");
    if (!lm_weight) { error = "missing lm_head.weight"; return false; }
    mtl::Buffer weight = impl_->wrap_tensor(*lm_weight);
    if (lm_weight->dtype == "BF16") {
        struct Args { uint32_t n_in, n_out; } args{2048, 248320};
        mtl::Dispatch d;
        d.p = &impl_->gemv_bf16;
        d.args = {mtl::Arg::B(weight), mtl::Arg::B(impl_->hidden), mtl::Arg::B(impl_->logits), mtl::Arg::V(args)};
        d.grid[0] = 248320; d.tg[0] = 32;
        impl_->ctx.run({d});
    } else {
        const Tensor* lm_scales = impl_->reader->find("lm_head.scales");
        const Tensor* lm_biases = impl_->reader->find("lm_head.biases");
        if (!lm_scales || !lm_biases) { error = "missing lm_head scale tensors"; return false; }
        mtl::Buffer scales = impl_->wrap_tensor(*lm_scales);
        mtl::Buffer biases = impl_->wrap_tensor(*lm_biases);
        QuantSpec spec = impl_->reader->quant_spec("lm_head");
        if (spec.bits == 0) { error = "missing lm_head quantization spec"; return false; }
        mtl::Dispatch d = dispatch_gemv(impl_->gemv, weight, scales, biases, impl_->hidden, impl_->logits,
                                        spec.bits, spec.group, 2048, 248320, spec.scale_type);
        impl_->ctx.run({d});
    }
    impl_->position += count;
    logits = impl_->logits.as<float>();
    return true;
}

}  // namespace qwen4mlx
