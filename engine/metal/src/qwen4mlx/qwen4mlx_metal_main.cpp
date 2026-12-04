#include "qwen4mlx/qwen4mlx_metal.h"

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {
std::vector<int32_t> parse_tokens(const std::string& text) {
    std::vector<int32_t> result;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        char* end = nullptr;
        long value = std::strtol(item.c_str(), &end, 10);
        if (!end || *end != '\0' || value < 0) return {};
        result.push_back(static_cast<int32_t>(value));
    }
    return result;
}
}

int main(int argc, char** argv) {
    std::string native, tokens_text, dump, stages_dir;
    int n = -1;
    int max_context = 0;
    bool serve_mode = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--serve") serve_mode = true;
        else if ((arg == "--native" || arg == "--model") && i + 1 < argc) native = argv[++i];
        else if (arg == "--tokens" && i + 1 < argc) tokens_text = argv[++i];
        else if (arg == "--dump-logits" && i + 1 < argc) dump = argv[++i];
        else if (arg == "--n" && i + 1 < argc) n = std::atoi(argv[++i]);
        else if ((arg == "--max-context" || arg == "--ctx") && i + 1 < argc) max_context = std::atoi(argv[++i]);
        else if (arg == "--dump-stages-dir" && i + 1 < argc) stages_dir = argv[++i];
        else if (serve_mode && arg.rfind("--", 0) == 0) {
            std::fprintf(stderr, "strata-qwen4mlx-metal: ignoring unsupported serve flag %s\n", arg.c_str());
            if (i + 1 < argc && argv[i + 1][0] != '-') ++i;
        }
        else { std::cerr << "usage: " << argv[0] << " [--serve] --native DIR [--tokens CSV --dump-logits FILE --n N] --max-context N [--dump-stages-dir DIR]\n"; return 2; }
    }
    if (serve_mode) {
        if (native.empty()) { std::cerr << "strata-qwen4mlx-metal: --serve needs --native/--model DIR\n"; return 2; }
        if (max_context < 1) max_context = 8192;
        return qwen4mlx::serve_main(native, max_context);
    }
    if (native.empty() || tokens_text.empty() || dump.empty()) {
        std::cerr << "usage: " << argv[0] << " --native DIR --tokens CSV --dump-logits FILE --n N --max-context N [--dump-stages-dir DIR]\n";
        return 2;
    }
    if (max_context < 1) { std::cerr << "--max-context must be >= 1\n"; return 2; }
    std::vector<int32_t> tokens = parse_tokens(tokens_text);
    if (tokens.empty()) { std::cerr << "invalid --tokens CSV\n"; return 2; }
    if (n >= 0 && n != static_cast<int>(tokens.size())) { std::cerr << "--n does not match token count\n"; return 2; }
    if (max_context < static_cast<int>(tokens.size())) { std::cerr << "--max-context must be >= token count\n"; return 2; }
    if (!stages_dir.empty()) setenv("QWEN4MLX_DUMP_STAGES_DIR", stages_dir.c_str(), 1);
    qwen4mlx::Qwen4MlxMetalEngine engine;
    std::string error;
    if (!engine.open(native, max_context, error)) { std::cerr << error << '\n'; return 1; }
    engine.reset();
    const float* logits = nullptr;
    if (!engine.forward_chunk(tokens.data(), tokens.size(), logits, error)) { std::cerr << error << '\n'; return 1; }
    std::ofstream out(dump, std::ios::binary);
    if (!out) { std::cerr << "cannot open logits output: " << dump << '\n'; return 1; }
    out.write(reinterpret_cast<const char*>(logits), 248320 * sizeof(float));
    if (!out) { std::cerr << "cannot write logits output: " << dump << '\n'; return 1; }
    return 0;
}
