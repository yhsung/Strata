#include "qwen4mlx/safetensors.h"
#include "inkling2/ink_json.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <bit>
#include <chrono>
#include <filesystem>
#include <string>
#include <fstream>
#include <iterator>

#ifndef QWEN4MLX_TEST_MODEL_DIR
#error QWEN4MLX_TEST_MODEL_DIR must name the pinned HF snapshot
#endif

namespace {
void expect(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
}
int main() {
    try {
        std::string err;
        auto reader = qwen4mlx::Reader::open(QWEN4MLX_TEST_MODEL_DIR, &err);
        expect(reader != nullptr, err.empty() ? "reader open" : err.c_str());
        const auto* weight = reader->find("model.embed_tokens.weight");
        const auto* scales = reader->find("model.embed_tokens.scales");
        const auto* biases = reader->find("model.embed_tokens.biases");
        expect(weight && scales && biases, "embedding tensors present");
        expect(weight->dtype == "U32" && weight->shape == std::vector<uint64_t>{248320, 512}, "embedding packed weight metadata");
        expect(scales->dtype == "BF16" && scales->shape == std::vector<uint64_t>{248320, 32}, "embedding scale metadata");
        expect(biases->dtype == "BF16" && biases->shape == std::vector<uint64_t>{248320, 32}, "embedding bias metadata");
        expect(weight->bytes == 508559360, "embedding packed weight byte size");
        expect(weight->shard == "model-00001-of-00007.safetensors", "embedding shard");
        expect(reader->shard_mapping_base(weight->shard) != nullptr, "shard mapping base available");
        const auto ranges = reader->tensor_ranges(weight->shard);
        expect(ranges.size() == 114, "one mapped range per tensor in shard 1");
        for (const auto& [begin, end] : ranges)
            expect(begin % 16384 == 0 && end % 16384 == 0 && begin < end, "tensor ranges page aligned for wrap_ranges");
        const auto quant = reader->quant_spec("model.embed_tokens");
        std::ifstream config_file(std::string(QWEN4MLX_TEST_MODEL_DIR) + "/config.json", std::ios::binary);
        const std::string config_text(std::istreambuf_iterator<char>(config_file), {});
        const auto free_quant = qwen4mlx::quant_spec(ink2::json_parse(config_text), "model.embed_tokens");
        expect(free_quant.bits == quant.bits && free_quant.group == quant.group &&
               free_quant.mode == quant.mode && free_quant.scale_type == quant.scale_type, "config quant_spec API");
        bool non_affine_rejected = false;
        try {
            const auto bad = ink2::json_parse("{\"text_config\":{\"dtype\":\"bfloat16\"},\"quantization_config\":{\"bits\":4,\"group_size\":64,\"mode\":\"symmetric\"}}");
            (void)qwen4mlx::quant_spec(bad, "module");
        } catch (const std::runtime_error&) { non_affine_rejected = true; }
        expect(non_affine_rejected, "non-affine quantization rejected");
        const auto* ple_weight = reader->find("model.layers.1.ple.ple_embedding.ngram_embedding.0.weight");
        const auto* ple_scales = reader->find("model.layers.1.ple.ple_embedding.ngram_embedding.0.scales");
        const auto* ple_biases = reader->find("model.layers.1.ple.ple_embedding.ngram_embedding.0.biases");
        expect(ple_weight && ple_scales && ple_biases, "PLE real-shard tensor triplet present");
        expect(ple_weight->shape == std::vector<uint64_t>{10000019, 16} &&
               ple_scales->shape == std::vector<uint64_t>{10000019, 2} &&
               ple_biases->shape == std::vector<uint64_t>{10000019, 2}, "PLE stacked tensor shapes");
        std::array<uint32_t, 16> ple_packed{};
        std::array<uint16_t, 2> ple_scale_words{}, ple_bias_words{};
        std::memcpy(ple_packed.data(), ple_weight->data, sizeof(ple_packed));
        std::memcpy(ple_scale_words.data(), ple_scales->data, sizeof(ple_scale_words));
        std::memcpy(ple_bias_words.data(), ple_biases->data, sizeof(ple_bias_words));
        const auto ple_quant = reader->quant_spec("model.layers.1.ple.ple_embedding.ngram_embedding.0.weight");
        expect(ple_quant.bits == 4 && ple_quant.scale_type == qwen4mlx::ScaleType::BF16, "PLE quant spec");
        const auto ple_actual = qwen4mlx::affine::dequant(ple_packed.data(), ple_scale_words.data(), ple_bias_words.data(),
                                                          ple_quant.scale_type, ple_quant.bits, ple_quant.group, 64);
        const uint32_t ple_expected_bits[64] = {
            0x3e910000u, 0x3e5a0000u, 0x3d910000u, 0x3efe0000u, 0xbd910000u, 0x3e110000u, 0x3e5a0000u, 0xbe910000u,
            0xbeb50000u, 0xbf110000u, 0xbe110000u, 0x3e5a0000u, 0xbe5a0000u, 0x00000000u, 0xbeda0000u, 0xbd910000u,
            0x3e110000u, 0x3e910000u, 0x3e110000u, 0xbd910000u, 0xbe110000u, 0x3d910000u, 0xbe5a0000u, 0xbe5a0000u,
            0x3eb50000u, 0xbf110000u, 0x3efe0000u, 0xbe5a0000u, 0x00000000u, 0xbe910000u, 0xbeb50000u, 0xbf110000u,
            0x3efe0000u, 0x3d910000u, 0x00000000u, 0xbd910000u, 0x3e110000u, 0xbefe0000u, 0xbe5a0000u, 0x3e910000u,
            0xbefe0000u, 0xbd910000u, 0xbe5a0000u, 0xbeb50000u, 0xbeda0000u, 0xbefe0000u, 0xbe110000u, 0xbe110000u,
            0x3eb50000u, 0x00000000u, 0x00000000u, 0x3e5a0000u, 0xbe110000u, 0x3d910000u, 0x00000000u, 0x3d910000u,
            0x3e110000u, 0x00000000u, 0xbe910000u, 0x3efe0000u, 0xbeb50000u, 0x3e110000u, 0x3e910000u, 0xbd910000u};
        for (size_t i = 0; i < ple_actual.size(); ++i)
            expect(std::bit_cast<uint32_t>(ple_actual[i]) == ple_expected_bits[i],
                   "real PLE BF16 affine output bitwise matches MLX FP32 oracle");

        std::array<uint32_t, 16> packed{};
        uint16_t scale = 0, bias = 0;
        std::memcpy(packed.data(), weight->data, sizeof(packed));
        std::memcpy(&scale, scales->data, sizeof(scale));
        std::memcpy(&bias, biases->data, sizeof(bias));
        const auto actual = qwen4mlx::affine::dequant(packed.data(), &scale, &bias, quant.scale_type,
                                                      quant.bits, quant.group, 64);
        const float expected[64] = {
            0.000637054443359375f, 0.0009918212890625f, -0.003814697265625f, 0.006256103515625f,
            0.004302978515625f, -0.0010528564453125f, -0.00701904296875f, -0.00506591796875f,
            -0.000164031982421875f, -0.00034332275390625f, -0.00034332275390625f, 0.0023345947265625f,
            0.0011749267578125f, 0.00054931640625f, -0.00034332275390625f, -0.00194549560546875f,
            0.0021514892578125f, -0.0029296875f, -0.00311279296875f, 0.00010347366333007812f,
            -0.000965118408203125f, -0.00390625f, 0.0089111328125f, -0.00469970703125f,
            -0.004608154296875f, 0.0010833740234375f, 0.004730224609375f, 0.004547119140625f,
            -0.004608154296875f, -0.01068115234375f, -0.00131988525390625f, 0.002685546875f,
            -0.0022125244140625f, -0.00372314453125f, 0.003936767578125f, -0.004791259765625f,
            0.0009918212890625f, -0.005523681640625f, -0.006134033203125f, -0.0012359619140625f,
            -0.00141143798828125f, 0.00439453125f, -0.00141143798828125f, -0.004608154296875f,
            -0.003814697265625f, -0.000518798828125f, -0.0006103515625f, 0.0032196044921875f,
            0.0009918212890625f, 0.005645751953125f, -0.00506591796875f, 0.00153350830078125f,
            0.0021514892578125f, 0.0034027099609375f, 0.00081634521484375f, -0.00141143798828125f,
            -0.00775146484375f, 0.001708984375f, 0.00010347366333007812f, -0.00677490234375f,
            0.003753662109375f, 0.011962890625f, 0.0004596710205078125f, 0.0032196044921875f};
        for (size_t i = 0; i < actual.size(); ++i) {
            if (std::abs(actual[i] - expected[i]) > 1e-7f) {
                std::fprintf(stderr, "fixture[%zu] actual=%g expected=%g scale=%04x bias=%04x packed=%08x\n",
                             i, actual[i], expected[i], scale, bias, packed[i / 4]);
                throw std::runtime_error("BF16-affine output matches MLX FP32 oracle (absolute tolerance 1e-7)");
            }
        }
        expect(reader->max_buffer_length() == 41747087360ULL, "device maxBufferLength recorded");
        expect(reader->tensor_count() == 2271, "all indexed text tensors loaded");
        expect(reader->shard_count() == 7 && reader->complete(), "all seven text shards loaded completely");
        expect(reader->largest_tensor_bytes() == 640021696ULL, "largest tensor size");
        std::printf("loaded %zu text tensors from %zu/7 text shards (complete=%s); largest tensor=%llu bytes, device.maxBufferLength=%llu bytes\n",
                    reader->tensor_count(), reader->shard_count(), reader->complete() ? "yes" : "no",
                    static_cast<unsigned long long>(reader->largest_tensor_bytes()),
                    static_cast<unsigned long long>(reader->max_buffer_length()));
        expect(quant.bits == 8 && quant.group == 64 && quant.mode == "affine" &&
               quant.scale_type == qwen4mlx::ScaleType::BF16, "module quantization override and BF16 scale dtype");
        const auto down = reader->quant_spec("model.layers.1.mlp.switch_mlp.down_proj");
        expect(down.bits == 5 && down.scale_type == qwen4mlx::ScaleType::BF16, "routed down projection override");
        expect(reader->find("vision_tower.patch_embed.weight") == nullptr, "vision tensors excluded");
        expect(reader->find("not.a.tensor") == nullptr, "unknown tensor lookup");
        const auto temp_dir = std::filesystem::temp_directory_path() /
            ("qwen4mlx-missing-shard-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directory(temp_dir);
        const std::filesystem::path snapshot(QWEN4MLX_TEST_MODEL_DIR);
        std::filesystem::create_symlink(snapshot / "config.json", temp_dir / "config.json");
        std::filesystem::create_symlink(snapshot / "model.safetensors.index.json", temp_dir / "model.safetensors.index.json");
        constexpr const char* missing_shard = "model-00002-of-00007.safetensors";
        for (int i = 1; i <= 7; ++i) {
            char shard[40];
            std::snprintf(shard, sizeof(shard), "model-%05d-of-00007.safetensors", i);
            if (std::string(shard) != missing_shard)
                std::filesystem::create_symlink(snapshot / shard, temp_dir / shard);
        }
        std::string missing_err;
        const auto missing_reader = qwen4mlx::Reader::open(temp_dir.string(), &missing_err);
        std::filesystem::remove_all(temp_dir);
        expect(!missing_reader && missing_err.find(missing_shard) != std::string::npos,
               "missing required text shard rejected with filename");
        std::puts("qwen4mlx reader test passed");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "qwen4mlx reader test failed: %s\n", e.what());
        return 1;
    }
    return 0;
}
