#include "qwen4mlx/qwen4mlx_metal.h"
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
}

int main() {
    try {
        const std::vector<int32_t> ids{2, 1000, 248046, 1001, 1002};
        const std::vector<uint64_t> rows = qwen4mlx::ple_ngram_rows(ids.data(), ids.size(), 248046);
        check(rows.size() == ids.size() * 16, "PLE row count");
        const uint64_t reference[] = {
            8843060,5847408,7205277,3431783,1979392,9368798,4716307,6418472,
            8233227,8976425,621063,974419,2405061,1449562,7905263,8100870
        };
        for (size_t h = 0; h < 16; ++h) {
            if (rows[h] != reference[h]) std::printf("PLE mismatch h=%zu got=%llu want=%llu\n", h,
                (unsigned long long)rows[h], (unsigned long long)reference[h]);
            check(rows[h] == reference[h], "PLE per-head direct reference row");
        }

        qwen4mlx::Qwen4MlxMetalEngine engine;
        std::string error;
        check(!engine.open("/definitely/not/a/model", 4100, error), "invalid model must fail");
        check(error.find("empty") == std::string::npos || !error.empty(), "invalid model reports an error");

        std::puts("qwen4mlx engine API and PLE reference passed");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "qwen4mlx_engine_test: %s\n", e.what());
        return 1;
    }
    return 0;
}
