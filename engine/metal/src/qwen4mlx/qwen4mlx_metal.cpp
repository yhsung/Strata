#include <filesystem>
#include <fstream>
#include <cstdlib>
#include <stdexcept>
#include "qwen4mlx/affine.h"
#include "qwen4mlx/qwen4mlx_metal.h"
#include "qwen4mlx/safetensors.h"
#include "qwen4mlx/gemv.h"
#include "mtl_rt.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <algorithm>
#include <cmath>
#include <numeric>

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
    mtl::Pipeline gemv_pipe;
    mtl::Pipeline gemv_bf16_pipe;
    std::unordered_map<std::string, mtl::Buffer> tensors;
    std::unordered_map<std::string, QuantSpec> specs;
    mtl::Buffer hidden, logits;
    mtl::Buffer x_scratch, y_scratch;  // persistent GPU GEMV I/O (shared storage)
    size_t position = 0;
    int max_context = 0;
    std::array<std::vector<float>, 40> gdn_state;
    std::array<std::vector<float>, 40> gdn_conv;
    std::array<std::vector<float>, 40> attn_k;
    std::array<std::vector<float>, 40> attn_v;
    std::array<std::vector<float>, 40> index_k;
    std::array<std::vector<float>, 40> ple_conv;
    std::vector<int32_t> ple_history;

    Impl() {
        for (size_t l = 0; l < 40; ++l) {
            gdn_state[l].assign(32 * 128 * 128, 0.0f);
            gdn_conv[l].assign(8192 * 3, 0.0f);
            ple_conv[l].assign(8192 * 9, 0.0f);
        }
    }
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
    const QuantSpec& spec_for(const std::string& weight_name) {
        auto it = specs.find(weight_name);
        if (it != specs.end()) return it->second;
        return specs.emplace(weight_name, reader->quant_spec(weight_name)).first->second;
    }
    // GPU-backed quantized GEMV (q4mlx_gemv handles 4/5/8-bit); direct-dtype
    // weights fall back to the CPU reference loop. Offsets are byte offsets
    // into the per-tensor wrap_ranges binding (BO() resolves the chunk).
    static void direct_dot(const Tensor* w, const float* x, size_t nin, size_t nout, float* y);
    void gemv(const std::string& name, const float* x, size_t nin, size_t nout, float* y);
    void stacked_gemv(const std::string& name, size_t expert,
                      const float* x, size_t nin, size_t nout, float* y);
    ~Impl() {
        for (auto& entry : tensors) ctx.free(entry.second);
        ctx.free(hidden);
        ctx.free(logits);
        ctx.free(x_scratch);
        ctx.free(y_scratch);
    }
};
namespace {
float f16_to_float(uint16_t raw) {
    _Float16 half;
    std::memcpy(&half, &raw, sizeof(raw));
    return float(half);
}
float tensor_float(const Tensor* tensor, size_t i) {
    if (tensor->dtype == "BF16") return bf16_to_float(reinterpret_cast<const uint16_t*>(tensor->data)[i]);
    if (tensor->dtype == "F16") return f16_to_float(reinterpret_cast<const uint16_t*>(tensor->data)[i]);
    if (tensor->dtype == "F32") return reinterpret_cast<const float*>(tensor->data)[i];
    throw std::runtime_error("unsupported direct tensor dtype: " + tensor->dtype);
}
void rms_cpu(const float* x, const Tensor* weight, float* y, size_t dim, float eps) {
    float ss = 0.0f;
    for (size_t i = 0; i < dim; ++i) ss = std::fma(x[i], x[i], ss);
    const float r = 1.0f / std::sqrt(ss / float(dim) + eps);
    for (size_t i = 0; i < dim; ++i) y[i] = x[i] * r * (weight ? tensor_float(weight, i) : 1.0f);
}
void rms_group_cpu(const float* x, const Tensor* weight, float* y, size_t streams, size_t dim, float eps) {
    if (!weight) { for (size_t s = 0; s < streams; ++s) rms_cpu(x + s * dim, nullptr, y + s * dim, dim, eps); return; }
    const size_t scalar_bytes = weight->dtype == "F32" ? 4 : 2;
    for (size_t s = 0; s < streams; ++s) {
        Tensor stream_weight = *weight;
        stream_weight.data = reinterpret_cast<const uint8_t*>(weight->data) + s * dim * scalar_bytes;
        rms_cpu(x + s * dim, &stream_weight, y + s * dim, dim, eps);
    }
}
void rope_cpu(float* x, size_t heads, size_t head_dim, size_t rotary_dim, size_t position, float scale) {
    for (size_t h = 0; h < heads; ++h) {
        float* v = x + h * head_dim;
        for (size_t i = 0; i < rotary_dim / 2; ++i) {
            const float theta = float(position) * scale / std::pow(1.0e7f, 2.0f * i / float(rotary_dim));
            const float l = v[i], r = v[i + rotary_dim / 2];
            v[i] = l * std::cos(theta) - r * std::sin(theta);
            v[i + rotary_dim / 2] = r * std::cos(theta) + l * std::sin(theta);
        }
    }
}
void embedding_row_cpu(Reader& reader, int32_t token, float* y) {
    const Tensor* w = reader.find("model.embed_tokens.weight");
    if (!w) throw std::runtime_error("missing embedding weight");
    if (w->dtype != "U32") {
        for (size_t i = 0; i < 2048; ++i) y[i] = tensor_float(w, static_cast<size_t>(token) * 2048 + i);
        return;
    }
    const Tensor* s = reader.find("model.embed_tokens.scales");
    const Tensor* b = reader.find("model.embed_tokens.biases");
    if (!s || !b) throw std::runtime_error("missing embedding scales/biases");
    QuantSpec spec = reader.quant_spec("model.embed_tokens");
    const size_t words = w->shape.back(), groups = s->shape.back();
    const size_t scalar_bytes = spec.scale_type == ScaleType::F32 ? 4 : 2;
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(w->data) + static_cast<size_t>(token) * words;
    const uint8_t* sp = reinterpret_cast<const uint8_t*>(s->data) + static_cast<size_t>(token) * groups * scalar_bytes;
    const uint8_t* bp = reinterpret_cast<const uint8_t*>(b->data) + static_cast<size_t>(token) * groups * scalar_bytes;
    const auto row = affine::dequant(wp, sp, bp, spec.scale_type, spec.bits, spec.group, 2048);
    std::copy(row.begin(), row.end(), y);
}
void hyper_cpu(Qwen4MlxMetalEngine::Impl& impl, const std::string& prefix, std::vector<float>& h, bool combine) {
    std::vector<float> normed(8192);
    const Tensor* weight = impl.reader->find(prefix + ".hc_norm.weight");
    rms_group_cpu(h.data(), weight, normed.data(), 4, 2048, 1e-6f);
    std::vector<float> down(combine ? 260 : 256);
    impl.gemv(prefix + ".input_mix_weight_down", normed.data(), 8192, down.size(), down.data());
    std::vector<float> low_silu(256);
    for (size_t i = 0; i < 256; ++i) {
        const float v = down[i] / 4.0f;
        low_silu[i] = v / (1.0f + std::exp(-v));
    }
    std::vector<float> up(8192);
    impl.gemv(prefix + ".input_mix_weight_up", low_silu.data(), 256, 8192, up.data());
    std::vector<float> mixed(2048, 0.0f);
    for (size_t s = 0; s < 4; ++s) {
        for (size_t d = 0; d < 2048; ++d) {
            const float gate = 1.0f / (1.0f + std::exp(-up[s * 2048 + d]));
            mixed[d] += gate * normed[s * 2048 + d] / 4.0f;
        }
    }
    if (!combine) { h = mixed; return; }
    for (size_t s = 0; s < 4; ++s) {
        const float inject = 2.0f / (1.0f + std::exp(-(down[256 + s] / 4.0f)));
        for (size_t d = 0; d < 2048; ++d) h[s * 2048 + d] += mixed[d] * inject;
    }
}
void gdn_cpu(Qwen4MlxMetalEngine::Impl& impl, size_t layer, const float* x, float* y,
             std::vector<float>& state, std::vector<float>& conv_state) {
    const std::string p = "model.layers." + std::to_string(layer) + ".linear_attn.";
    std::vector<float> qkv(8192), z(4096), a(32), b(32);
    impl.gemv(p + "in_proj_qkv", x, 2048, 8192, qkv.data());
    impl.gemv(p + "in_proj_z", x, 2048, 4096, z.data());
    impl.gemv(p + "in_proj_a", x, 2048, 32, a.data());
    impl.gemv(p + "in_proj_b", x, 2048, 32, b.data());
    const Tensor* conv_w = impl.reader->find(p + "conv1d.weight");
    if (!conv_w) throw std::runtime_error("missing GDN conv weight");
    std::vector<float> conv(8192);
    for (size_t c = 0; c < 8192; ++c) {
        float v = qkv[c] * tensor_float(conv_w, c * 4 + 3);
        v = std::fma(conv_state[c * 3], tensor_float(conv_w, c * 4), v);
        v = std::fma(conv_state[c * 3 + 1], tensor_float(conv_w, c * 4 + 1), v);
        v = std::fma(conv_state[c * 3 + 2], tensor_float(conv_w, c * 4 + 2), v);
        conv[c] = v / (1.0f + std::exp(-v));
    }
    for (size_t c = 0; c < 8192; ++c) {
        conv_state[c * 3] = conv_state[c * 3 + 1];
        conv_state[c * 3 + 1] = conv_state[c * 3 + 2];
        conv_state[c * 3 + 2] = qkv[c];
    }
    std::vector<float> q(2048), k(2048), v(4096);
    std::copy(conv.begin(), conv.begin() + 2048, q.begin());
    std::copy(conv.begin() + 2048, conv.begin() + 4096, k.begin());
    std::copy(conv.begin() + 4096, conv.end(), v.begin());
    for (size_t h = 0; h < 16; ++h) {
        float sq = 0.0f, sk = 0.0f;
        for (size_t i = 0; i < 128; ++i) {
            sq = std::fma(q[h * 128 + i], q[h * 128 + i], sq);
            sk = std::fma(k[h * 128 + i], k[h * 128 + i], sk);
        }
        const float rq = (1.0f / std::sqrt(sq / 128.0f + 7.8125e-9f)) / 128.0f;
        const float rk = (1.0f / std::sqrt(sk / 128.0f + 7.8125e-9f)) / std::sqrt(128.0f);
        for (size_t i = 0; i < 128; ++i) { q[h * 128 + i] *= rq; k[h * 128 + i] *= rk; }
    }
    const Tensor* alog = impl.reader->find(p + "A_log");
    const Tensor* dtb = impl.reader->find(p + "dt_bias");
    std::vector<float> decay(32), beta(32);
    for (size_t h = 0; h < 32; ++h) {
        const float al = tensor_float(alog, h), db = tensor_float(dtb, h);
        decay[h] = std::exp(-std::exp(al) * std::log1p(std::exp(a[h] + db)));
        beta[h] = 1.0f / (1.0f + std::exp(-b[h]));
    }
    std::vector<float> recurrent(4096);
    for (size_t h = 0; h < 32; ++h) {
        const size_t kh = h / 2;
        for (size_t j = 0; j < 128; ++j) {
            for (size_t i = 0; i < 128; ++i) state[(h * 128 + i) * 128 + j] *= decay[h];
            float kv = 0.0f;
            for (size_t i = 0; i < 128; ++i) kv = std::fma(state[(h * 128 + i) * 128 + j], k[kh * 128 + i], kv);
            const float delta = (v[h * 128 + j] - kv) * beta[h];
            float out = 0.0f;
            for (size_t i = 0; i < 128; ++i) {
                float& s = state[(h * 128 + i) * 128 + j];
                s = std::fma(k[kh * 128 + i], delta, s);
                out = std::fma(s, q[kh * 128 + i], out);
            }
            recurrent[h * 128 + j] = out;
        }
    }
    const Tensor* norm_weight = impl.reader->find(p + "norm.weight");
    std::vector<float> normalized(4096);
    for (size_t h = 0; h < 32; ++h) {
        float ss = 0.0f;
        for (size_t i = 0; i < 128; ++i) ss = std::fma(recurrent[h * 128 + i], recurrent[h * 128 + i], ss);
        const float r = 1.0f / std::sqrt(ss / 128.0f + 1e-6f);
        for (size_t i = 0; i < 128; ++i) {
            const float gate = 1.0f / (1.0f + std::exp(-z[h * 128 + i]));
            normalized[h * 128 + i] = recurrent[h * 128 + i] * r * tensor_float(norm_weight, i) * gate;
        }
    }
    impl.gemv(p + "out_proj", normalized.data(), 4096, 2048, y);
}

void moe_cpu(Qwen4MlxMetalEngine::Impl& impl, size_t layer, const float* x, float* y) {
    const std::string p = "model.layers." + std::to_string(layer) + ".mlp.";
    std::array<float, 256> logits{};
    impl.gemv(p + "gate", x, 2048, 256, logits.data());
    std::array<int, 8> top{};
    std::array<float, 8> weights{};
    std::vector<int> order(256);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + 8, order.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    float maximum = logits[order[0]], sum = 0.0f;
    for (size_t k = 0; k < 8; ++k) { top[k] = order[k]; weights[k] = std::exp(logits[top[k]] - maximum); sum += weights[k]; }
    for (float& w : weights) w /= sum;
    std::fill(y, y + 2048, 0.0f);
    for (size_t k = 0; k < 8; ++k) {
        std::vector<float> gate(512), up(512), hidden(512), down(2048);
        impl.stacked_gemv(p + "switch_mlp.gate_proj", top[k], x, 2048, 512, gate.data());
        impl.stacked_gemv(p + "switch_mlp.up_proj", top[k], x, 2048, 512, up.data());
        for (size_t i = 0; i < 512; ++i) hidden[i] = (gate[i] / (1.0f + std::exp(-gate[i]))) * up[i];
        impl.stacked_gemv(p + "switch_mlp.down_proj", top[k], hidden.data(), 512, 2048, down.data());
        for (size_t d = 0; d < 2048; ++d) y[d] += weights[k] * down[d];
    }
    std::vector<float> sg(512), su(512), sh(512), shared(2048);
    impl.gemv(p + "shared_expert.gate_proj", x, 2048, 512, sg.data());
    impl.gemv(p + "shared_expert.up_proj", x, 2048, 512, su.data());
    for (size_t i = 0; i < 512; ++i) sh[i] = (sg[i] / (1.0f + std::exp(-sg[i]))) * su[i];
    impl.gemv(p + "shared_expert.down_proj", sh.data(), 512, 2048, shared.data());
    std::vector<float> scalar(1);
    impl.gemv(p + "shared_expert_gate", x, 2048, 1, scalar.data());
    const float gate = 1.0f / (1.0f + std::exp(-scalar[0]));
    for (size_t d = 0; d < 2048; ++d) y[d] += gate * shared[d];
}

void attention_cpu(Qwen4MlxMetalEngine::Impl& impl, size_t layer, const float* x, size_t position,
                   std::vector<float>& k_cache, std::vector<float>& v_cache,
                   std::vector<float>& raw_k_cache, float* y) {
    const std::string p = "model.layers." + std::to_string(layer) + ".self_attn.";
    std::vector<float> qproj(8192), kproj(512), vproj(512);
    impl.gemv(p + "q_proj", x, 2048, 8192, qproj.data());
    impl.gemv(p + "k_proj", x, 2048, 512, kproj.data());
    impl.gemv(p + "v_proj", x, 2048, 512, vproj.data());
    std::vector<float> q(4096), gate(4096), k(512), v(512);
    const Tensor* qnorm = impl.reader->find(p + "q_norm.weight");
    const Tensor* knorm = impl.reader->find(p + "k_norm.weight");
    for (size_t h = 0; h < 16; ++h) {
        rms_cpu(qproj.data() + h * 512, qnorm, q.data() + h * 256, 256, 1e-6f);
        std::copy(qproj.begin() + h * 512 + 256, qproj.begin() + (h + 1) * 512, gate.begin() + h * 256);
    }
    for (size_t h = 0; h < 2; ++h) rms_cpu(kproj.data() + h * 256, knorm, k.data() + h * 256, 256, 1e-6f);
    std::copy(vproj.begin(), vproj.end(), v.begin());
    rope_cpu(q.data(), 16, 256, 64, position, 1.0f);
    rope_cpu(k.data(), 2, 256, 64, position, 1.0f);
    k_cache.insert(k_cache.end(), k.begin(), k.end());
    v_cache.insert(v_cache.end(), v.begin(), v.end());
    const char* stage_dir = std::getenv("QWEN4MLX_DUMP_STAGES_DIR");
    if (stage_dir) {
        std::ofstream(std::string(stage_dir) + "/attn_q.native.f32", std::ios::binary).write(reinterpret_cast<const char*>(q.data()), q.size() * sizeof(float));
        std::ofstream(std::string(stage_dir) + "/attn_k.native.f32", std::ios::binary).write(reinterpret_cast<const char*>(k.data()), k.size() * sizeof(float));
        std::ofstream(std::string(stage_dir) + "/attn_v.native.f32", std::ios::binary).write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(float));
    }

    std::vector<float> indexer(640);
    impl.gemv(p + "indexer.index_qk_proj", x, 2048, 640, indexer.data());
    std::vector<float> iq(512), ik(128);
    std::copy(indexer.begin(), indexer.begin() + 512, iq.begin());
    std::copy(indexer.begin() + 512, indexer.end(), ik.begin());
    const Tensor* iqnorm = impl.reader->find(p + "indexer.q_layernorm.weight");
    const Tensor* iknorm = impl.reader->find(p + "indexer.k_layernorm.weight");
    rms_group_cpu(iq.data(), iqnorm, iq.data(), 4, 128, 1e-6f);
    rms_cpu(ik.data(), iknorm, ik.data(), 128, 1e-6f);
    rope_cpu(iq.data(), 4, 128, 64, position, 1.0f);
    raw_k_cache.insert(raw_k_cache.end(), ik.begin(), ik.end());

    const size_t kv = k_cache.size() / 512;
    std::vector<uint8_t> keep(kv, 1);
    if (kv > 2048) {
        std::fill(keep.begin(), keep.end(), 0);
        const size_t blocks = kv / 4;
        std::vector<float> scores(blocks);
        for (size_t b = 0; b < blocks; ++b) {
            float total = 0.0f;
            for (size_t head = 0; head < 4; ++head) {
                std::vector<float> pooled(128, 0.0f);
                for (size_t c = 0; c < 4; ++c) {
                    const size_t pos = b * 4 + c;
                    if (pos >= raw_k_cache.size() / 128) break;
                    for (size_t d = 0; d < 128; ++d) pooled[d] += raw_k_cache[pos * 128 + d] / 4.0f;
                }
                rms_cpu(pooled.data(), iknorm, pooled.data(), 128, 1e-6f);
                rope_cpu(pooled.data(), 1, 128, 64, b * 4, 4.0f);
                float dot = 0.0f;
                for (size_t d = 0; d < 128; ++d) dot = std::fma(iq[head * 128 + d], pooled[d], dot);
                total += std::max(dot, 0.0f);
            }
            scores[b] = total / std::sqrt(128.0f);
        }
        std::vector<size_t> order(blocks);
        std::iota(order.begin(), order.end(), 0);
        const size_t keep_blocks = std::min(size_t(512), blocks);
        std::partial_sort(order.begin(), order.begin() + keep_blocks, order.end(), [&](size_t a, size_t b) { return scores[a] > scores[b]; });
        for (size_t i = 0; i < keep_blocks; ++i)
            for (size_t t = order[i] * 4; t < std::min((order[i] + 1) * 4, kv); ++t) keep[t] = 1;
        for (size_t t = blocks * 4; t < kv; ++t) keep[t] = 1;
    }

    std::vector<float> out(4096, 0.0f);
    for (size_t h = 0; h < 16; ++h) {
        const size_t kvh = h / 8;
        std::vector<float> weights(kv, 0.0f);
        float maximum = -std::numeric_limits<float>::infinity(), sum = 0.0f;
        for (size_t t = 0; t < kv; ++t) if (keep[t]) {
            float dot = 0.0f;
            for (size_t d = 0; d < 256; ++d) dot = std::fma(q[h * 256 + d], k_cache[t * 512 + kvh * 256 + d], dot);
            weights[t] = dot / std::sqrt(256.0f);
            maximum = std::max(maximum, weights[t]);
        }
        for (size_t t = 0; t < kv; ++t) if (keep[t]) { weights[t] = std::exp(weights[t] - maximum); sum += weights[t]; }
        for (size_t t = 0; t < kv; ++t) if (keep[t]) {
            const float w = weights[t] / sum;
            for (size_t d = 0; d < 256; ++d) out[h * 256 + d] += w * v_cache[t * 512 + kvh * 256 + d];
        }
    }
    for (size_t h = 0; h < 16; ++h) {
        for (size_t d = 0; d < 256; ++d) {
            const float sigmoid_gate = 1.0f / (1.0f + std::exp(-gate[h * 256 + d]));
            out[h * 256 + d] *= sigmoid_gate;
        }
    }
    if (stage_dir) std::ofstream(std::string(stage_dir) + "/attn_out.native.f32", std::ios::binary).write(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(float));
    impl.gemv(p + "o_proj", out.data(), 4096, 2048, y);
    if (stage_dir) std::ofstream(std::string(stage_dir) + "/attn_o.native.f32", std::ios::binary).write(reinterpret_cast<const char*>(y), 2048 * sizeof(float));
}

void ple_cpu(Qwen4MlxMetalEngine::Impl& impl, size_t layer, std::vector<float>& h,
             const int32_t* history, size_t history_count, std::vector<float>& ple_state) {
    const std::string p = "model.layers." + std::to_string(layer) + ".ple.";
    const auto rows = ple_ngram_rows(history, history_count, 248044);
    std::vector<float> emb(2048);
    for (size_t head = 0; head < 16; ++head) {
        const std::string t = p + "ple_embedding.ngram_embedding." + std::to_string(head);
        const Tensor* w = impl.reader->find(t + ".weight");
        const Tensor* s = impl.reader->find(t + ".scales");
        const Tensor* b = impl.reader->find(t + ".biases");
        if (!w || !s || !b) throw std::runtime_error("missing PLE per-head tensor for head " + std::to_string(head));
        const uint64_t row = rows[(history_count - 1) * 16 + head];
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(w->data) + row * 16;
        const uint16_t* sp = reinterpret_cast<const uint16_t*>(s->data) + row * 2;
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(b->data) + row * 2;
        const auto values = affine::dequant(wp, sp, bp, ScaleType::BF16, 4, 64, 128);
        std::copy(values.begin(), values.end(), emb.begin() + head * 128);
    }
    const char* stage_dir = std::getenv("QWEN4MLX_DUMP_STAGES_DIR");
    if (stage_dir) std::ofstream(std::string(stage_dir) + "/ple_emb.native.f32", std::ios::binary).write(reinterpret_cast<const char*>(emb.data()), emb.size() * sizeof(float));
    std::vector<float> key(8192), value(2048), query(8192);
    impl.gemv(p + "key_proj", emb.data(), 2048, 8192, key.data());
    impl.gemv(p + "value_proj", emb.data(), 2048, 2048, value.data());
    const Tensor* nk = impl.reader->find(p + "norm_key.weight");
    const Tensor* nq = impl.reader->find(p + "norm_query.weight");
    rms_group_cpu(key.data(), nk, key.data(), 4, 2048, 1e-6f);
    rms_group_cpu(h.data(), nq, query.data(), 4, 2048, 1e-6f);
    if (stage_dir) {
        std::ofstream(std::string(stage_dir) + "/ple_key.native.f32", std::ios::binary).write(reinterpret_cast<const char*>(key.data()), key.size() * sizeof(float));
        std::ofstream(std::string(stage_dir) + "/ple_value.native.f32", std::ios::binary).write(reinterpret_cast<const char*>(value.data()), value.size() * sizeof(float));
        std::ofstream(std::string(stage_dir) + "/ple_query.native.f32", std::ios::binary).write(reinterpret_cast<const char*>(query.data()), query.size() * sizeof(float));
    }
    std::vector<float> gated(8192);
    for (size_t stream = 0; stream < 4; ++stream) {
        float dot = 0.0f;
        for (size_t d = 0; d < 2048; ++d) dot = std::fma(key[stream * 2048 + d], query[stream * 2048 + d], dot);
        const float scaled = dot / std::sqrt(2048.0f);
        const float gate = std::sqrt(std::max(std::abs(scaled), 1e-6f)) * (scaled < 0.0f ? -1.0f : 1.0f);
        const float sigmoid = 1.0f / (1.0f + std::exp(-gate));
        for (size_t d = 0; d < 2048; ++d) gated[stream * 2048 + d] = sigmoid * value[d];
    }
    if (stage_dir) std::ofstream(std::string(stage_dir) + "/ple_gated.native.f32", std::ios::binary).write(reinterpret_cast<const char*>(gated.data()), gated.size() * sizeof(float));
    const Tensor* nconv = impl.reader->find(p + "norm_conv.weight");
    std::vector<float> normed(8192);
    rms_group_cpu(gated.data(), nconv, normed.data(), 4, 2048, 1e-6f);
    if (stage_dir) std::ofstream(std::string(stage_dir) + "/ple_normed.native.f32", std::ios::binary).write(reinterpret_cast<const char*>(normed.data()), normed.size() * sizeof(float));
    const Tensor* conv_w = impl.reader->find(p + "conv1d.weight");
    std::vector<float> conv(8192);
    for (size_t d = 0; d < 8192; ++d) {
        const float w4[4] = {tensor_float(conv_w, d * 4), tensor_float(conv_w, d * 4 + 1),
                             tensor_float(conv_w, d * 4 + 2), tensor_float(conv_w, d * 4 + 3)};
        const float v = ple_short_conv_tap(&ple_state[d * 9], normed[d], w4);
        conv[d] = v / (1.0f + std::exp(-v));
    }
    if (stage_dir) std::ofstream(std::string(stage_dir) + "/ple_conv.native.f32", std::ios::binary).write(reinterpret_cast<const char*>(conv.data()), conv.size() * sizeof(float));
    for (size_t d = 0; d < 8192; ++d) {
        for (size_t i = 0; i < 8; ++i) ple_state[d * 9 + i] = ple_state[d * 9 + i + 1];
        ple_state[d * 9 + 8] = normed[d];
    }
    for (size_t i = 0; i < 8192; ++i) h[i] += gated[i] + conv[i];
}
void hyper_branch_cpu(Qwen4MlxMetalEngine::Impl& impl, const std::string& prefix, const std::vector<float>& h,
                      std::vector<float>& mixed, std::vector<float>& inject) {
    std::vector<float> normed(8192);
    const Tensor* weight = impl.reader->find(prefix + ".hc_norm.weight");
    rms_group_cpu(h.data(), weight, normed.data(), 4, 2048, 1e-6f);
    std::vector<float> down(260);
    impl.gemv(prefix + ".input_mix_weight_down", normed.data(), 8192, 260, down.data());
    std::vector<float> low_silu(256);
    for (size_t i = 0; i < 256; ++i) {
        const float v = down[i] / 4.0f;
        low_silu[i] = v / (1.0f + std::exp(-v));
    }
    std::vector<float> up(8192);
    impl.gemv(prefix + ".input_mix_weight_up", low_silu.data(), 256, 8192, up.data());
    mixed.assign(2048, 0.0f);
    for (size_t s = 0; s < 4; ++s) {
        for (size_t d = 0; d < 2048; ++d) {
            const float gate = 1.0f / (1.0f + std::exp(-up[s * 2048 + d]));
            mixed[d] += gate * normed[s * 2048 + d] / 4.0f;
        }
    }
    inject.resize(4);
    for (size_t s = 0; s < 4; ++s) inject[s] = 2.0f / (1.0f + std::exp(-(down[256 + s] / 4.0f)));
}
}

float ple_short_conv_tap(const float* state9, float x, const float* w4) {
    return w4[0] * state9[0] + w4[1] * state9[3] + w4[2] * state9[6] + w4[3] * x;
}



void Qwen4MlxMetalEngine::Impl::direct_dot(const Tensor* w, const float* x,
                                           size_t nin, size_t nout, float* y) {
    const uint8_t* d = w->data;
    for (size_t r = 0; r < nout; ++r) {
        float sum = 0.0f;
        for (size_t i = 0; i < nin; ++i) {
            const size_t idx = r * nin + i;
            float wi = 0.0f;
            if (w->dtype == "BF16") {
                uint16_t h = 0;
                std::memcpy(&h, d + idx * 2, 2);
                uint32_t u = static_cast<uint32_t>(h) << 16;
                std::memcpy(&wi, &u, 4);
            } else if (w->dtype == "F16") {
                _Float16 h = 0;
                std::memcpy(&h, d + idx * 2, 2);
                wi = float(h);
            } else if (w->dtype == "F32") {
                std::memcpy(&wi, d + idx * 4, 4);
            } else {
                throw std::runtime_error("unsupported direct tensor dtype: " + w->dtype);
            }
            sum = std::fma(wi, x[i], sum);
        }
        y[r] = sum;
    }
}

void Qwen4MlxMetalEngine::Impl::gemv(const std::string& name, const float* x,
                                     size_t nin, size_t nout, float* y) {
    std::string weight_name = name;
    const Tensor* w = reader->find(weight_name);
    if (!w) {
        weight_name = name + ".weight";
        w = reader->find(weight_name);
    }
    if (!w) throw std::runtime_error("missing tensor: " + name);
    if (w->dtype != "U32") { direct_dot(w, x, nin, nout, y); return; }
    std::string base = weight_name;
    base.erase(base.size() - 7);  // strip ".weight"
    const Tensor* s = reader->find(base + ".scales");
    const Tensor* b = reader->find(base + ".biases");
    if (!s || !b) throw std::runtime_error("missing quant scale/bias: " + name);
    const QuantSpec& spec = spec_for(weight_name);
    // Diagnostic switch: QWEN4MLX_CPU_GEMV=1 forces the reference CPU dequant
    // loop (identical math to the pre-GPU forward) for GPU/CPU A-B isolation.
    if (std::getenv("QWEN4MLX_CPU_GEMV")) {
        const size_t words = w->shape.back(), groups = s->shape.back();
        const size_t scalar_bytes = spec.scale_type == ScaleType::F32 ? 4 : 2;
        const uint32_t* wp0 = reinterpret_cast<const uint32_t*>(w->data);
        const uint8_t* sp0 = reinterpret_cast<const uint8_t*>(s->data);
        const uint8_t* bp0 = reinterpret_cast<const uint8_t*>(b->data);
        for (size_t r = 0; r < nout; ++r) {
            const auto row = affine::dequant(wp0 + r * words, sp0 + r * groups * scalar_bytes,
                                             bp0 + r * groups * scalar_bytes,
                                             spec.scale_type, spec.bits, spec.group, nin);
            float sum = 0.0f;
            for (size_t i = 0; i < nin; ++i) sum = std::fma(row[i], x[i], sum);
            y[r] = sum;
        }
        return;
    }
    mtl::Buffer wb = wrap_tensor(*w), sb = wrap_tensor(*s), bb = wrap_tensor(*b);
    std::memcpy(x_scratch.as<float>(), x, nin * sizeof(float));
    ctx.run({dispatch_gemv(gemv_pipe, wb, sb, bb, x_scratch, y_scratch,
                           spec.bits, spec.group, nin, nout, spec.scale_type,
                           false, w->file_offset, s->file_offset, b->file_offset)});
    std::memcpy(y, y_scratch.as<float>(), nout * sizeof(float));
}

void Qwen4MlxMetalEngine::Impl::stacked_gemv(const std::string& name, size_t expert,
                                             const float* x, size_t nin, size_t nout, float* y) {
    std::string weight_name = name;
    const Tensor* w = reader->find(weight_name);
    if (!w) {
        weight_name = name + ".weight";
        w = reader->find(weight_name);
    }
    if (!w) throw std::runtime_error("missing stacked tensor: " + name);
    if (w->dtype != "U32") {
        // Direct-dtype stacked tensors are not expected; keep the CPU slice loop.
        throw std::runtime_error("stacked direct-dtype tensor unsupported on GPU path: " + name);
    }
    std::string base = weight_name;
    base.erase(base.size() - 7);
    const Tensor* s = reader->find(base + ".scales");
    const Tensor* b = reader->find(base + ".biases");
    if (!s || !b) throw std::runtime_error("missing stacked scales/biases: " + name);
    const QuantSpec& spec = spec_for(weight_name);
    const size_t words = w->shape.back(), groups = s->shape.back();
    const size_t scalar_bytes = spec.scale_type == ScaleType::F32 ? 4 : 2;
    const size_t packed_off = w->file_offset + expert * nout * words * sizeof(uint32_t);
    const size_t scales_off = s->file_offset + expert * nout * groups * scalar_bytes;
    const size_t biases_off = b->file_offset + expert * nout * groups * scalar_bytes;
    if (packed_off + nout * words * sizeof(uint32_t) > w->file_offset + w->bytes ||
        scales_off + nout * groups * scalar_bytes > s->file_offset + s->bytes ||
        biases_off + nout * groups * scalar_bytes > b->file_offset + b->bytes)
        throw std::runtime_error("stacked expert slice out of range: " + name);
    if (std::getenv("QWEN4MLX_CPU_GEMV")) {
        const uint32_t* wp0 = reinterpret_cast<const uint32_t*>(w->data);
        const uint8_t* sp0 = reinterpret_cast<const uint8_t*>(s->data);
        const uint8_t* bp0 = reinterpret_cast<const uint8_t*>(b->data);
        for (size_t r = 0; r < nout; ++r) {
            const size_t flat = expert * nout + r;
            const auto row = affine::dequant(wp0 + flat * words, sp0 + flat * groups * scalar_bytes,
                                             bp0 + flat * groups * scalar_bytes,
                                             spec.scale_type, spec.bits, spec.group, nin);
            float sum = 0.0f;
            for (size_t i = 0; i < nin; ++i) sum = std::fma(row[i], x[i], sum);
            y[r] = sum;
        }
        return;
    }
    mtl::Buffer wb = wrap_tensor(*w), sb = wrap_tensor(*s), bb = wrap_tensor(*b);
    std::memcpy(x_scratch.as<float>(), x, nin * sizeof(float));
    ctx.run({dispatch_gemv(gemv_pipe, wb, sb, bb, x_scratch, y_scratch,
                           spec.bits, spec.group, nin, nout, spec.scale_type,
                           false, packed_off, scales_off, biases_off)});
    std::memcpy(y, y_scratch.as<float>(), nout * sizeof(float));
}

Qwen4MlxMetalEngine::Qwen4MlxMetalEngine() = default;
Qwen4MlxMetalEngine::~Qwen4MlxMetalEngine() = default;

bool Qwen4MlxMetalEngine::open(const std::string& model_dir, int max_context, std::string& error) {
    if (max_context < 1) { error = "--max-context must be >= token count"; return false; }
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
    impl_->gemv_pipe = impl_->ctx.pipeline(impl_->gemv_lib, "q4mlx_gemv");
    impl_->gemv_bf16_pipe = impl_->ctx.pipeline(impl_->gemv_lib, "q4mlx_gemv_bf16");
    impl_->hidden = impl_->ctx.alloc(2048 * sizeof(float));
    impl_->logits = impl_->ctx.alloc(248320 * sizeof(float));
    impl_->x_scratch = impl_->ctx.alloc(8192 * sizeof(float));
    impl_->y_scratch = impl_->ctx.alloc(248320 * sizeof(float));
    impl_->max_context = max_context;
    return true;
}

void Qwen4MlxMetalEngine::reset() {
    if (!impl_) return;
    impl_->position = 0;
    for (size_t l = 0; l < 40; ++l) {
        std::fill(impl_->gdn_state[l].begin(), impl_->gdn_state[l].end(), 0.0f);
        std::fill(impl_->gdn_conv[l].begin(), impl_->gdn_conv[l].end(), 0.0f);
        std::fill(impl_->ple_conv[l].begin(), impl_->ple_conv[l].end(), 0.0f);
        impl_->attn_k[l].clear(); impl_->attn_v[l].clear(); impl_->index_k[l].clear();
    }
    impl_->ple_history.clear();
}

bool Qwen4MlxMetalEngine::forward_chunk(const int32_t* tokens, size_t count,
                                        const float*& logits, std::string& error) {
    if (!impl_) { error = "engine is not open"; return false; }
    if (!tokens || count == 0) { error = "tokens must contain at least one id"; return false; }
    if (impl_->position + count > static_cast<size_t>(impl_->max_context)) {
        error = "prompt exceeds --max-context"; return false;
    }
    for (size_t i = 0; i < count; ++i)
        if (tokens[i] < 0 || tokens[i] >= 248320) { error = "token id outside vocabulary"; return false; }

    for (size_t t = 0; t < count; ++t) {
        std::vector<float> embedding(2048);
        embedding_row_cpu(*impl_->reader, tokens[t], embedding.data());
        std::vector<float> h(8192);
        for (size_t s = 0; s < 4; ++s) std::copy(embedding.begin(), embedding.end(), h.begin() + s * 2048);
        const char* stage_dir = std::getenv("QWEN4MLX_DUMP_STAGES_DIR");
        if (stage_dir) {
            std::filesystem::create_directories(stage_dir);
            std::ofstream(std::string(stage_dir) + "/embedding.native.f32", std::ios::binary).write(reinterpret_cast<const char*>(h.data()), h.size() * sizeof(float));
        }
        for (size_t layer = 0; layer < 40; ++layer) {
            if (layer == 1) {
                int32_t older = impl_->ple_history.size() >= 2 ? impl_->ple_history[impl_->ple_history.size() - 2] : 248044;
                int32_t previous = impl_->ple_history.empty() ? 248044 : impl_->ple_history.back();
                if (previous == 248044) older = 248044;
                int32_t history3[3] = {older, previous, tokens[t]};
                ple_cpu(*impl_, layer, h, history3, 3, impl_->ple_conv[layer]);
            }
            const std::string attn_prefix = "model.layers." + std::to_string(layer) + ".attn_hyper_connection";
            std::vector<float> mixed(2048), inject(4);
            hyper_branch_cpu(*impl_, attn_prefix, h, mixed, inject);
            std::vector<float> branch(2048);
            if (layer == 3 || layer == 7 || layer == 11 || layer == 15 || layer == 19 ||
                layer == 23 || layer == 27 || layer == 31 || layer == 35 || layer == 39) {
                attention_cpu(*impl_, layer, mixed.data(), impl_->position + t,
                              impl_->attn_k[layer], impl_->attn_v[layer], impl_->index_k[layer], branch.data());
            } else {
                gdn_cpu(*impl_, layer, mixed.data(), branch.data(), impl_->gdn_state[layer], impl_->gdn_conv[layer]);
            }
            for (size_t s = 0; s < 4; ++s)
                for (size_t d = 0; d < 2048; ++d) h[s * 2048 + d] += branch[d] * inject[s];
            if (stage_dir && layer == 2) std::ofstream(std::string(stage_dir) + "/gdn_branch.native.f32", std::ios::binary).write(reinterpret_cast<const char*>(h.data()), h.size() * sizeof(float));
            if (stage_dir && layer == 3) std::ofstream(std::string(stage_dir) + "/attention_branch.native.f32", std::ios::binary).write(reinterpret_cast<const char*>(h.data()), h.size() * sizeof(float));
            const std::string mlp_prefix = "model.layers." + std::to_string(layer) + ".mlp_hyper_connection";
            hyper_branch_cpu(*impl_, mlp_prefix, h, mixed, inject);
            std::vector<float> moe_out(2048);
            moe_cpu(*impl_, layer, mixed.data(), moe_out.data());
            for (size_t s = 0; s < 4; ++s)
                for (size_t d = 0; d < 2048; ++d) h[s * 2048 + d] += moe_out[d] * inject[s];
            if (stage_dir && layer == 1) std::ofstream(std::string(stage_dir) + "/ple.native.f32", std::ios::binary).write(reinterpret_cast<const char*>(h.data()), h.size() * sizeof(float));
            if (stage_dir && layer == 2) std::ofstream(std::string(stage_dir) + "/gdn.native.f32", std::ios::binary).write(reinterpret_cast<const char*>(h.data()), h.size() * sizeof(float));
            if (stage_dir && layer == 2) std::ofstream(std::string(stage_dir) + "/gdn_moe.native.f32", std::ios::binary).write(reinterpret_cast<const char*>(h.data()), h.size() * sizeof(float));
            if (stage_dir && layer == 3) std::ofstream(std::string(stage_dir) + "/attention_moe.native.f32", std::ios::binary).write(reinterpret_cast<const char*>(h.data()), h.size() * sizeof(float));
        }
        impl_->ple_history.push_back(tokens[t]);
        if (impl_->ple_history.size() > 2) impl_->ple_history.erase(impl_->ple_history.begin());
        hyper_cpu(*impl_, "model.hyper_connection_mixer", h, false);
        if (stage_dir) std::ofstream(std::string(stage_dir) + "/final_mixer.native.f32", std::ios::binary).write(reinterpret_cast<const char*>(h.data()), h.size() * sizeof(float));
        // Only the final position's logits are observable (forward_chunk returns
        // the last token's logits); skip the 248320-wide head on prefill tokens.
        if (t + 1 == count) {
            impl_->gemv("lm_head", h.data(), 2048, 248320, impl_->logits.as<float>());
            if (stage_dir) std::ofstream(std::string(stage_dir) + "/lm_head.native.f32", std::ios::binary).write(reinterpret_cast<const char*>(impl_->logits.as<float>()), 248320 * sizeof(float));
        }
    }
    impl_->position += count;
    logits = impl_->logits.as<float>();
    return true;
}

}  // namespace qwen4mlx
