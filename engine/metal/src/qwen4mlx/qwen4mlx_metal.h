#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace qwen4mlx {

std::vector<uint64_t> ple_ngram_rows(const int32_t* tokens, size_t count, int32_t eos_token = 248044);

class Qwen4MlxMetalEngine {
public:
    Qwen4MlxMetalEngine();
    ~Qwen4MlxMetalEngine();
    Qwen4MlxMetalEngine(const Qwen4MlxMetalEngine&) = delete;
    Qwen4MlxMetalEngine& operator=(const Qwen4MlxMetalEngine&) = delete;

    bool open(const std::string& model_dir, int max_context, std::string& error);
    void reset();
    bool forward_chunk(const int32_t* tokens, size_t count, const float*& logits, std::string& error);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace qwen4mlx
