#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace qwen4mlx {

std::vector<uint64_t> ple_ngram_rows(const int32_t* tokens, size_t count, int32_t eos_token = 248044);

// PLE depthwise short-conv tap: Conv1d(kernel=4, dilation=3) over the 9-entry
// chronological ring plus current x -> w0*state[0] + w1*state[3] + w2*state[6] + w3*x.
float ple_short_conv_tap(const float* state9, float x, const float* w4);

class Qwen4MlxMetalEngine {
public:
    Qwen4MlxMetalEngine();
    ~Qwen4MlxMetalEngine();
    Qwen4MlxMetalEngine(const Qwen4MlxMetalEngine&) = delete;
    Qwen4MlxMetalEngine& operator=(const Qwen4MlxMetalEngine&) = delete;

    // Forward-declared only; the definition lives in qwen4mlx_metal.cpp. Public
    // so the file-static stage helpers can name it (they run the CPU-side
    // elementwise math around the GPU-backed Impl::gemv projections).
    struct Impl;

    bool open(const std::string& model_dir, int max_context, std::string& error);
    void reset();
    bool forward_chunk(const int32_t* tokens, size_t count, const float*& logits, std::string& error);

private:
    std::unique_ptr<Impl> impl_;
};
// Task 6 text-service loop (qwen4mlx_serve.cpp): the READY / GEN / PP / T /
// DONE / ERR stdio contract serve needs.  Returns the process exit code.
int serve_main(const std::string& model_dir, int ctx);

}  // namespace qwen4mlx
