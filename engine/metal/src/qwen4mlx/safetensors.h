#pragma once

#include "qwen4mlx/affine.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ink2 { struct JVal; }

namespace qwen4mlx {

struct QuantSpec {
    int bits = 0;
    int group = 0;
    std::string mode;
    ScaleType scale_type = ScaleType::F32;
};

QuantSpec quant_spec(const ink2::JVal& config, const std::string& tensor_or_module_name);

struct Tensor {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t offset = 0;  // Offset from the safetensors data area.
    uint64_t bytes = 0;
    std::string shard;
    const uint8_t* data = nullptr;
    uint64_t file_offset = 0;  // Safetensors tensor start relative to the mapped shard base.
};

class Reader {
public:
    static std::unique_ptr<Reader> open(const std::string& dir, std::string* err = nullptr);
    ~Reader();
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;

    const Tensor* find(const std::string& name) const;
    QuantSpec quant_spec(const std::string& tensor_or_module_name) const;
    size_t tensor_count() const { return tensors_.size(); }
    size_t shard_count() const { return mapped_shards_.size(); }
    uint64_t max_buffer_length() const { return max_buffer_length_; }
    const void* shard_mapping_base(const std::string& shard) const;
    std::vector<std::pair<size_t, size_t>> tensor_ranges(const std::string& shard) const;
    uint64_t largest_tensor_bytes() const { return largest_tensor_bytes_; }
    bool complete() const { return complete_; }

private:
    Reader() = default;
    struct MappedShard;
    std::unordered_map<std::string, Tensor> tensors_;
    std::vector<std::unique_ptr<MappedShard>> mapped_shards_;
    QuantSpec global_quant_;
    std::vector<std::pair<std::string, QuantSpec>> quant_overrides_;
    uint64_t max_buffer_length_ = 0;
    uint64_t largest_tensor_bytes_ = 0;
    bool complete_ = false;
};

}  // namespace qwen4mlx
