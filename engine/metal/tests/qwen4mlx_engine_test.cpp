#include "qwen4mlx/qwen4mlx_metal.h"
#include "qwen4mlx/safetensors.h"
#include "qwen4mlx/affine.h"
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include <cmath>

namespace {
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
}

int main() {
    try {
        const std::vector<int32_t> ids{2, 1000, 248044, 1001, 1002};
        const std::vector<uint64_t> rows = qwen4mlx::ple_ngram_rows(ids.data(), ids.size(), 248044);
        check(rows.size() == ids.size() * 16, "PLE row count");
        const uint64_t reference[] = {
            2292733,3034235,1885110,1230738,2896893,8410515,7496715,439729,
            1163667,6059649,162968,4669486,4970986,7604420,9545969,4666215
        };
        for (size_t h = 0; h < 16; ++h) {
            if (rows[h] != reference[h]) std::printf("PLE mismatch h=%zu got=%llu want=%llu\n", h,
                (unsigned long long)rows[h], (unsigned long long)reference[h]);
            check(rows[h] == reference[h], "PLE per-head direct reference row");
        }

        {
            const float state9[9] = {1,2,3,4,5,6,7,8,9};
            const float w4[4] = {1,1,1,1};
            const float got = qwen4mlx::ple_short_conv_tap(state9, 10.0f, w4);
            check(std::abs(got - 22.0f) < 1e-6f, "PLE dilated taps use state 0/3/6 plus x");
        }

#ifdef QWEN4MLX_TEST_MODEL_DIR
        std::string reader_error;
        auto reader = qwen4mlx::Reader::open(QWEN4MLX_TEST_MODEL_DIR, &reader_error);
        check(reader != nullptr, reader_error.c_str());
        const qwen4mlx::Tensor* ple_weight = reader->find("model.layers.1.ple.ple_embedding.ngram_embedding.0.weight");
        const qwen4mlx::Tensor* ple_scales = reader->find("model.layers.1.ple.ple_embedding.ngram_embedding.0.scales");
        const qwen4mlx::Tensor* ple_biases = reader->find("model.layers.1.ple.ple_embedding.ngram_embedding.0.biases");
        check(ple_weight && ple_scales && ple_biases, "real PLE checkpoint tensors present");
        check(ple_weight->shape == std::vector<uint64_t>{10000019,16}, "PLE per-head weight has head_dim128 layout");
        const qwen4mlx::Tensor* key_proj = reader->find("model.layers.1.ple.key_proj.weight");
        const qwen4mlx::Tensor* value_proj = reader->find("model.layers.1.ple.value_proj.weight");
        const qwen4mlx::Tensor* conv_w = reader->find("model.layers.1.ple.conv1d.weight");
        check(key_proj && key_proj->shape == std::vector<uint64_t>{8192,512}, "PLE key_proj checkpoint shape");
        check(value_proj && value_proj->shape == std::vector<uint64_t>{2048,512}, "PLE value_proj checkpoint shape");
        check(conv_w && conv_w->shape == std::vector<uint64_t>{8192,4,1}, "PLE conv weight checkpoint shape");
#endif
#ifdef QWEN4MLX_TEST_MODEL_DIR
        qwen4mlx::Qwen4MlxMetalEngine engine;
        std::string error;
        check(engine.open(QWEN4MLX_TEST_MODEL_DIR, 1024, error), error.c_str());
        engine.reset();
        const int32_t prompt[] = {2};
        const float* logits = nullptr;
        check(engine.forward_chunk(prompt, 1, logits, error), error.c_str());
        check(logits != nullptr, "real forward returns final logits");
        bool finite = true;
        for (size_t i = 0; i < 248320; ++i) if (!std::isfinite(logits[i])) { finite = false; break; }
        check(finite, "real forward logits are finite");
#else
        qwen4mlx::Qwen4MlxMetalEngine engine;
        std::string error;
        check(!engine.open("/definitely/not/a/model", 1024, error), "1024 invalid model must fail");
#endif
        std::puts("qwen4mlx engine API and PLE reference passed");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "qwen4mlx_engine_test: %s\n", e.what());
        return 1;
    }
    return 0;
}
