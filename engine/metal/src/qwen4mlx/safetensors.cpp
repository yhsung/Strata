#include "qwen4mlx/safetensors.h"

#include <cstring>
#include "inkling2/ink_json.h"
#include "mtl_rt.h"

#include <algorithm>
#include <cerrno>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

namespace qwen4mlx {
namespace {
constexpr size_t kExpectedTextTensors = 2271;
constexpr size_t kExpectedTextShards = 7;

std::string read_text(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path.string());
    return std::string(std::istreambuf_iterator<char>(in), {});
}

uint64_t as_u64(const ink2::JVal& value, const char* what) {
    if (value.t != ink2::JVal::NUM || !value.is_int || value.inum < 0)
        throw std::runtime_error(std::string("invalid nonnegative integer for ") + what);
    return static_cast<uint64_t>(value.inum);
}

size_t dtype_size(const std::string& dtype) {
    if (dtype == "U32" || dtype == "I32" || dtype == "F32") return 4;
    if (dtype == "BF16" || dtype == "F16" || dtype == "I16") return 2;
    if (dtype == "U8" || dtype == "I8" || dtype == "BOOL") return 1;
    if (dtype == "F64" || dtype == "I64" || dtype == "U64") return 8;
    throw std::runtime_error("unsupported safetensors dtype: " + dtype);
}

ScaleType scale_type_from_config(const ink2::JVal& config) {
    const ink2::JVal* dtype = nullptr;
    if (const auto* text = config.get("text_config")) dtype = text->get("dtype");
    if (!dtype) dtype = config.get("dtype");
    if (!dtype) throw std::runtime_error("config.json must specify dtype for affine scale tensors");
    const std::string& name = dtype->str();
    if (name == "float32" || name == "F32") return ScaleType::F32;
    if (name == "float16" || name == "F16") return ScaleType::F16;
    if (name == "bfloat16" || name == "BF16") return ScaleType::BF16;
    throw std::runtime_error("unsupported affine scale dtype in config: " + name);
}

QuantSpec parse_spec(const ink2::JVal& value, ScaleType scale_type) {
    QuantSpec spec;
    spec.bits = static_cast<int>(value.at("bits").i());
    spec.group = static_cast<int>(value.at("group_size").i());
    spec.mode = value.at("mode").str();
    spec.scale_type = scale_type;
    if ((spec.bits != 4 && spec.bits != 5 && spec.bits != 8) || spec.group != 64 || spec.mode != "affine")
        throw std::runtime_error("unsupported quantization spec (expected bits 4/5/8, group_size 64, mode affine)");
    return spec;
}

std::string module_name(std::string name) {
    for (const char* suffix : {".weight", ".scales", ".biases"}) {
        const std::string s(suffix);
        if (name.size() >= s.size() && name.compare(name.size() - s.size(), s.size(), s) == 0) {
            name.resize(name.size() - s.size());
            break;
        }
    }
    return name;
}

QuantSpec get_spec(const ink2::JVal& config, const std::string& tensor_or_module_name) {
    const ink2::JVal& q = config.at("quantization_config");
    const ScaleType scale_type = scale_type_from_config(config);
    QuantSpec result = parse_spec(q, scale_type);
    const std::string module = module_name(tensor_or_module_name);
    size_t longest = 0;
    for (const auto& [key, value] : q.o) {
        if (value.t != ink2::JVal::OBJ || key.empty() || module.size() < key.size() || module.compare(0, key.size(), key) != 0)
            continue;
        if (module.size() != key.size() && module[key.size()] != '.') continue;
        if (key.size() > longest) {
            result = parse_spec(value, scale_type);
            longest = key.size();
        }
    }
    return result;
}

struct IndexEntry { std::string shard; };

std::unordered_map<std::string, IndexEntry> read_index(const std::filesystem::path& path,
                                                        std::vector<std::string>* shards) {
    const auto root = ink2::json_parse(read_text(path));
    const auto& weight_map = root.at("weight_map");
    if (weight_map.t != ink2::JVal::OBJ) throw std::runtime_error("index weight_map is not an object");
    std::unordered_map<std::string, IndexEntry> index;
    std::unordered_map<std::string, bool> unique_shards;
    size_t text_count = 0;
    for (const auto& [name, value] : weight_map.o) {
        if (name.rfind("vision_tower.", 0) == 0) continue;
        const std::string& shard = value.str();
        index.emplace(name, IndexEntry{shard});
        unique_shards.emplace(shard, true);
        ++text_count;
    }
    if (text_count != kExpectedTextTensors || unique_shards.size() != kExpectedTextShards)
        throw std::runtime_error("index must contain exactly 2271 text tensors across seven text shards");
    for (const auto& [shard, unused] : unique_shards) {
        (void)unused;
        shards->push_back(shard);
    }
    std::sort(shards->begin(), shards->end());
    return index;
}

uint64_t checked_shape_bytes(const std::vector<uint64_t>& shape, size_t elem_size) {
    uint64_t elements = 1;
    for (uint64_t dim : shape) {
        if (dim && elements > std::numeric_limits<uint64_t>::max() / dim)
            throw std::runtime_error("safetensors shape element count overflows uint64");
        elements *= dim;
    }
    if (elem_size && elements > std::numeric_limits<uint64_t>::max() / elem_size)
        throw std::runtime_error("safetensors tensor byte size overflows uint64");
    return elements * elem_size;
}
}  // namespace

struct Reader::MappedShard {
    std::string name;
    int fd = -1;
    size_t file_size = 0;
    const uint8_t* base = nullptr;
    size_t data_start = 0;

    ~MappedShard() {
        if (base) munmap(const_cast<uint8_t*>(base), file_size);
        if (fd >= 0) close(fd);
    }
};

QuantSpec quant_spec(const ink2::JVal& config, const std::string& name) {
    return get_spec(config, name);
}

Reader::~Reader() = default;

const Tensor* Reader::find(const std::string& name) const {
    const auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}
const void* Reader::shard_mapping_base(const std::string& shard_name) const {
    for (const auto& shard : mapped_shards_) if (shard->name == shard_name) return shard->base;
    return nullptr;
}

std::vector<std::pair<size_t, size_t>> Reader::tensor_ranges(const std::string& shard_name) const {
    constexpr uint64_t page = 16384;
    std::vector<const Tensor*> tensors;
    for (const auto& [name, tensor] : tensors_) {
        (void)name;
        if (tensor.shard == shard_name) tensors.push_back(&tensor);
    }
    std::sort(tensors.begin(), tensors.end(), [](const Tensor* a, const Tensor* b) { return a->file_offset < b->file_offset; });
    std::vector<std::pair<size_t, size_t>> ranges;
    ranges.reserve(tensors.size());
    for (const Tensor* tensor : tensors) {
        const uint64_t begin = tensor->file_offset & ~(page - 1);
        const uint64_t raw_end = tensor->file_offset + tensor->bytes;
        if (raw_end > std::numeric_limits<uint64_t>::max() - (page - 1))
            throw std::overflow_error("tensor mapping range overflows uint64");
        const uint64_t end = (raw_end + page - 1) & ~(page - 1);
        ranges.emplace_back(static_cast<size_t>(begin), static_cast<size_t>(end));
    }
    return ranges;
}

QuantSpec Reader::quant_spec(const std::string& name) const {
    std::string module = module_name(name);
    const QuantSpec* selected = &global_quant_;
    size_t longest = 0;
    for (const auto& [prefix, spec] : quant_overrides_) {
        if (prefix.size() > longest && module.size() >= prefix.size() && module.compare(0, prefix.size(), prefix) == 0 &&
            (module.size() == prefix.size() || module[prefix.size()] == '.')) {
            selected = &spec;
            longest = prefix.size();
        }
    }
    return *selected;
}

std::unique_ptr<Reader> Reader::open(const std::string& dir, std::string* err) {
    if (err) err->clear();
    try {
        const std::filesystem::path root(dir);
        auto reader = std::unique_ptr<Reader>(new Reader());
        const auto config = ink2::json_parse(read_text(root / "config.json"));
        const ScaleType scale_type = scale_type_from_config(config);
        const auto& quantization = config.at("quantization_config");
        reader->global_quant_ = parse_spec(quantization, scale_type);
        for (const auto& [name, value] : quantization.o) {
            if (value.t == ink2::JVal::OBJ) reader->quant_overrides_.emplace_back(name, parse_spec(value, scale_type));
        }

        std::vector<std::string> expected_shards;
        const auto index = read_index(root / "model.safetensors.index.json", &expected_shards);
        for (const auto& shard_name : expected_shards) {
            if (!std::filesystem::exists(root / shard_name))
                throw std::runtime_error("missing required text shard: " + shard_name);
        }
        std::unordered_map<std::string, size_t> actual_per_shard;
        size_t present_shards = 0;
        for (const auto& shard_name : expected_shards) {
            auto shard = std::make_unique<MappedShard>();
            shard->name = shard_name;
            const auto path = root / shard_name;
            shard->fd = ::open(path.c_str(), O_RDONLY);
            if (shard->fd < 0) {
                if (errno == ENOENT) throw std::runtime_error("missing required text shard: " + shard_name);
                throw std::runtime_error("cannot open required text shard: " + path.string());
            }
            struct stat st {};
            if (fstat(shard->fd, &st) != 0 || st.st_size < 8)
                throw std::runtime_error("invalid or truncated safetensors shard " + path.string());
            if (static_cast<uintmax_t>(st.st_size) > std::numeric_limits<size_t>::max())
                throw std::runtime_error("safetensors shard is too large to map: " + path.string());
            shard->file_size = static_cast<size_t>(st.st_size);
            const void* mapped = mmap(nullptr, shard->file_size, PROT_READ, MAP_SHARED, shard->fd, 0);
            if (mapped == MAP_FAILED) throw std::runtime_error("cannot mmap shard " + path.string());
            shard->base = static_cast<const uint8_t*>(mapped);

            uint64_t header_size = 0;
            for (unsigned i = 0; i < 8; ++i) header_size |= static_cast<uint64_t>(shard->base[i]) << (i * 8);
            if (header_size > shard->file_size - 8 || header_size > std::numeric_limits<size_t>::max())
                throw std::runtime_error("invalid safetensors header length in " + path.string());
            shard->data_start = 8 + static_cast<size_t>(header_size);
            const std::string header_text(reinterpret_cast<const char*>(shard->base + 8), static_cast<size_t>(header_size));
            const auto header = ink2::json_parse(header_text);
            if (header.t != ink2::JVal::OBJ) throw std::runtime_error("safetensors header is not an object: " + path.string());
            std::vector<std::pair<uint64_t, uint64_t>> data_ranges;

            size_t this_shard_count = 0;
            for (const auto& [name, entry] : header.o) {
                if (name == "__metadata__") continue;
                if (name.rfind("vision_tower.", 0) == 0) throw std::runtime_error("vision tensor found in text shard: " + name);
                const auto expected = index.find(name);
                if (expected == index.end() || expected->second.shard != shard_name)
                    throw std::runtime_error("tensor header disagrees with index for " + name);
                const std::string& dtype = entry.at("dtype").str();
                const auto& shape_json = entry.at("shape");
                const auto& offsets = entry.at("data_offsets");
                if (shape_json.t != ink2::JVal::ARR || offsets.t != ink2::JVal::ARR || offsets.a.size() != 2)
                    throw std::runtime_error("malformed tensor metadata for " + name);
                std::vector<uint64_t> shape;
                shape.reserve(shape_json.a.size());
                for (const auto& dim : shape_json.a) shape.push_back(as_u64(dim, "shape dimension"));
                const uint64_t begin = as_u64(offsets[0], "data offset");
                const uint64_t end = as_u64(offsets[1], "data offset");
                if (end < begin || end > shard->file_size - shard->data_start)
                    throw std::runtime_error("tensor data offsets outside shard for " + name);
                data_ranges.emplace_back(begin, end);
                const uint64_t nbytes = end - begin;
                if (checked_shape_bytes(shape, dtype_size(dtype)) != nbytes)
                    throw std::runtime_error("tensor shape/dtype byte size mismatch for " + name);
                Tensor tensor{dtype, std::move(shape), begin, nbytes, shard_name,
                              shard->base + shard->data_start + begin, shard->data_start + begin};
                if (!reader->tensors_.emplace(name, std::move(tensor)).second)
                    throw std::runtime_error("duplicate tensor in safetensors headers: " + name);
                ++this_shard_count;
            }
            std::sort(data_ranges.begin(), data_ranges.end());
            uint64_t next_offset = 0;
            for (const auto& [begin, end] : data_ranges) {
                if (begin != next_offset) throw std::runtime_error("safetensors data ranges overlap or leave a gap in " + path.string());
                next_offset = end;
            }
            if (next_offset != shard->file_size - shard->data_start)
                throw std::runtime_error("safetensors tensor ranges do not cover shard data in " + path.string());
            actual_per_shard[shard_name] = this_shard_count;
            ++present_shards;
            reader->mapped_shards_.push_back(std::move(shard));
        }
        for (const auto& [name, item] : index) {
            if (actual_per_shard.find(item.shard) != actual_per_shard.end() && reader->tensors_.find(name) == reader->tensors_.end())
                throw std::runtime_error("index tensor missing from present shard: " + name);
        }
        for (const auto& [name, tensor] : reader->tensors_) {
            if (tensor.dtype != "U32" || name.size() < 7 || name.compare(name.size() - 7, 7, ".weight") != 0) continue;
            const std::string base = name.substr(0, name.size() - 7);
            const auto* scales = reader->find(base + ".scales");
            const auto* biases = reader->find(base + ".biases");
            if (!scales || !biases) throw std::runtime_error("quantized weight is missing scales/biases: " + name);
            const auto spec = reader->quant_spec(name);
            const std::string expected_dtype = spec.scale_type == ScaleType::F32 ? "F32" :
                                               spec.scale_type == ScaleType::F16 ? "F16" : "BF16";
            if (scales->dtype != expected_dtype || biases->dtype != expected_dtype || tensor.shape.empty() ||
                scales->shape.size() != tensor.shape.size() || biases->shape != scales->shape)
                throw std::runtime_error("quantized scale/bias dtype or rank mismatch: " + name);
            for (size_t d = 0; d + 1 < tensor.shape.size(); ++d) {
                if (tensor.shape[d] != scales->shape[d]) throw std::runtime_error("quantized scale shape mismatch: " + name);
            }
            const uint64_t words_per_group = static_cast<uint64_t>(spec.bits) * 2;
            if (tensor.shape.back() % words_per_group != 0 ||
                scales->shape.back() != tensor.shape.back() / words_per_group)
                throw std::runtime_error("quantized group shape mismatch: " + name);
        }
        reader->complete_ = present_shards == kExpectedTextShards && reader->tensors_.size() == kExpectedTextTensors;

        mtl::Context context;
        reader->max_buffer_length_ = context.max_buffer_length();
        if (reader->max_buffer_length_ == 0) throw std::runtime_error("Metal device returned maxBufferLength=0");
        uint64_t largest = 0;
        for (const auto& [name, tensor] : reader->tensors_) {
            (void)name;
            largest = std::max(largest, tensor.bytes);
        }
        reader->largest_tensor_bytes_ = largest;
        if (largest >= reader->max_buffer_length_)
            throw std::runtime_error("largest tensor is " + std::to_string(largest) + " bytes, >= device.maxBufferLength " +
                                     std::to_string(reader->max_buffer_length_));
        return reader;
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return nullptr;
    }
}

}  // namespace qwen4mlx
