// qwen4mlx_serve.cpp - the Task 6 text-service loop for the Qwen4-35B-A3B Metal engine.
//
// The Task 5 binary only dumps one-shot logits (--tokens/--dump-logits); serve
// needs the same stdio contract the Q36 engine speaks (READY / GEN / PP / T /
// DONE / ERR, STOP to cancel), so this file adds it on top of the incremental
// Qwen4MlxMetalEngine (reset + forward_chunk keep the KV/GDN/PLE state across
// calls).  Single request at a time; an unknown GEN key is ignored the way
// the Q36 engine ignores the flags it does not take.
//
// Sampling is intentionally small: greedy by default, otherwise temperature /
// top_k / top_p / min_p with repeat/frequency/presence penalties over the
// trailing penalty_last_n tokens (prompt + this reply), seeded MT19937-64.
// The reply stops at 248046 (<|im_end|>) or 248044 (<|endoftext|>).
#include "qwen4mlx/qwen4mlx_metal.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <numeric>
#include <poll.h>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

constexpr int32_t kEosA = 248046;
constexpr int32_t kEosB = 248044;
constexpr int kVocab = 248320;

bool is_eos(int32_t t) { return t == kEosA || t == kEosB; }

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

struct Sampling {
    double temperature = 0.0;  // <= 0: greedy
    double top_p = 1.0;
    int top_k = 0;  // <= 0: off
    double min_p = 0.0;
    double repeat = 1.0;
    double freq = 0.0;
    double present = 0.0;
    int last_n = 64;
    uint64_t seed = 0;
    bool has_seed = false;
    bool needs_logits() const { return temperature > 0.0; }
};

int32_t argmax_logits(const float* lg) {
    int32_t best = 0;
    for (int32_t i = 1; i < kVocab; ++i)
        if (lg[i] > lg[best]) best = i;
    return best;
}

int32_t sample_logits(std::vector<float>& lg, const Sampling& smp, const std::vector<int32_t>& hist,
                      std::mt19937_64& rng) {
    if (!smp.needs_logits()) return argmax_logits(lg.data());
    // Penalties over the trailing window (llama.cpp shape: repeated logits are
    // scaled when positive, multiplied when negative).
    if ((smp.repeat != 1.0 || smp.freq != 0.0 || smp.present != 0.0) && !hist.empty()) {
        size_t start = hist.size() > (size_t)smp.last_n ? hist.size() - (size_t)smp.last_n : 0;
        std::vector<int> count(kVocab, 0);
        for (size_t i = start; i < hist.size(); ++i)
            if (hist[i] >= 0 && hist[i] < kVocab) count[(size_t)hist[i]]++;
        for (int i = 0; i < kVocab; ++i) {
            if (count[(size_t)i] == 0) continue;
            if (lg[(size_t)i] < 0.0f)
                lg[(size_t)i] = float(lg[(size_t)i] * smp.repeat);
            else
                lg[(size_t)i] = float(lg[(size_t)i] / smp.repeat);
            lg[(size_t)i] -= float(smp.freq * count[(size_t)i] + smp.present);
        }
    }
    const float temp = (float)smp.temperature;
    for (int i = 0; i < kVocab; ++i) lg[(size_t)i] /= temp;
    float mx = lg[0];
    for (int i = 1; i < kVocab; ++i) mx = std::max(mx, lg[i]);
    std::vector<double> prob(kVocab);
    double sum = 0.0;
    for (int i = 0; i < kVocab; ++i) {
        prob[(size_t)i] = std::exp((double)lg[(size_t)i] - mx);
        sum += prob[(size_t)i];
    }
    for (int i = 0; i < kVocab; ++i) prob[(size_t)i] /= sum;
    std::vector<int32_t> order(kVocab);
    std::iota(order.begin(), order.end(), 0);
    const int keep_k = smp.top_k > 0 ? std::min<int>(smp.top_k, kVocab) : kVocab;
    std::partial_sort(order.begin(), order.begin() + keep_k, order.end(),
                      [&](int32_t a, int32_t b) { return prob[(size_t)a] > prob[(size_t)b]; });
    int keep = keep_k;
    if (smp.top_p < 1.0) {
        double cum = 0.0;
        int n = 0;
        for (int i = 0; i < keep_k; ++i) {
            cum += prob[(size_t)order[(size_t)i]];
            ++n;
            if (cum >= smp.top_p) break;
        }
        keep = std::max(1, n);
    }
    if (smp.min_p > 0.0) {
        const double floor = prob[(size_t)order[0]] * smp.min_p;
        int n = 0;
        for (int i = 0; i < keep; ++i) {
            if (prob[(size_t)order[(size_t)i]] < floor) break;
            ++n;
        }
        keep = std::max(1, n);
    }
    std::vector<double> weight((size_t)keep);
    for (int i = 0; i < keep; ++i) weight[(size_t)i] = prob[(size_t)order[(size_t)i]];
    std::discrete_distribution<int> dist(weight.begin(), weight.end());
    return order[(size_t)dist(rng)];
}

std::vector<int32_t> parse_ids(const char* p) {
    std::vector<int32_t> out;
    while (*p) {
        while (*p == ' ') ++p;
        if (!*p) break;
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p || v < 0 || v >= kVocab) return {};
        out.push_back((int32_t)v);
        p = end;
        while (*p == ' ') ++p;
        if (*p == ',') ++p;
        else if (*p != '\0') return {};
    }
    return out;
}

// Non-blocking stdin line source: poll(-1) when idle, poll(0) while working.
struct LinePump {
    int fd = STDIN_FILENO;
    std::string buf;
    bool eof = false;
    LinePump() {
        const int f = fcntl(fd, F_GETFL, 0);
        if (f >= 0) fcntl(fd, F_SETFL, f | O_NONBLOCK);
    }
    // One line when a full one is waiting (block_ms<0: wait for it); "" = none yet.
    std::string next(int block_ms, bool& closed) {
        for (;;) {
            const size_t nl = buf.find('\n');
            if (nl != std::string::npos) {
                std::string line = buf.substr(0, nl);
                buf.erase(0, nl + 1);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                return line;
            }
            if (eof) {
                closed = true;
                return "";
            }
            pollfd p{fd, POLLIN, 0};
            const int r = poll(&p, 1, block_ms);
            if (r <= 0) {
                if (r < 0) {
                    closed = true;
                }
                return "";
            }
            char tmp[65536];
            const ssize_t n = read(fd, tmp, sizeof(tmp));
            if (n == 0) {
                eof = true;
            } else if (n < 0) {
                if (errno != EAGAIN && errno != EWOULDBLOCK) closed = true;
                return "";
            } else {
                buf.append(tmp, (size_t)n);
            }
        }
    }
};

}  // namespace

namespace qwen4mlx {

int serve_main(const std::string& model_dir, int ctx) {
    Qwen4MlxMetalEngine eng;
    std::string error;
    if (!eng.open(model_dir, ctx, error)) {
        std::fprintf(stderr, "qwen4mlx serve: %s\n", error.c_str());
        return 1;
    }
    std::printf("READY %d stop\n", ctx);
    std::fflush(stdout);

    LinePump pump;
    bool closed = false;
    std::atomic<bool> stop{false};
    auto drain_control = [&](int block_ms) -> std::string {
        // Pull every waiting line; STOP arms the flag, anything else is a request.
        std::string req;
        for (;;) {
            std::string line = pump.next(req.empty() ? block_ms : 0, closed);
            if (closed) return "";
            if (line.empty()) return req;
            if (line == "STOP") {
                stop.store(true);
                continue;
            }
            if (req.empty() && (line.rfind("GEN ", 0) == 0)) {
                req = line;
                continue;
            }
            if (line.rfind("GEN ", 0) == 0) {
                // A second GEN while one is queued cannot happen (serve
                // serializes); answer the protocol error, keep the first.
                std::printf("ERR one request at a time\n");
                std::fflush(stdout);
                continue;
            }
            if (line.rfind("GENI ", 0) == 0) {
                std::printf("ERR this engine was started without --vision\n");
                std::fflush(stdout);
                continue;
            }
            std::printf("ERR expected: GEN <max_new> [key=value ...] <id,id,...>\n");
            std::fflush(stdout);
        }
    };

    std::vector<float> scratch(kVocab);
    for (;;) {
        std::string line = drain_control(-1);
        if (closed) break;
        if (line.empty()) continue;
        const char* p = line.c_str() + 4;
        while (*p == ' ') ++p;
        char* end_max = nullptr;
        const long long max_new = std::strtoll(p, &end_max, 10);
        if (end_max == p) {
            std::printf("ERR bad max_new\n");
            std::fflush(stdout);
            continue;
        }
        p = end_max;
        Sampling smp;
        for (;;) {
            while (*p == ' ') ++p;
            const char* st0 = p;
            while (*p && *p != ' ') ++p;
            const std::string tk(st0, (size_t)(p - st0));
            const size_t eq = tk.find('=');
            if (tk.empty() || eq == std::string::npos) {
                p = st0;
                break;
            }
            const std::string key = tk.substr(0, eq);
            const char* v = tk.c_str() + eq + 1;
            if (key == "temperature") smp.temperature = std::strtod(v, nullptr);
            else if (key == "top_p") smp.top_p = std::strtod(v, nullptr);
            else if (key == "top_k") smp.top_k = std::atoi(v);
            else if (key == "min_p") smp.min_p = std::strtod(v, nullptr);
            else if (key == "penalty_last_n") smp.last_n = std::atoi(v);
            else if (key == "penalty_repeat") smp.repeat = std::strtod(v, nullptr);
            else if (key == "penalty_freq") smp.freq = std::strtod(v, nullptr);
            else if (key == "penalty_present") smp.present = std::strtod(v, nullptr);
            else if (key == "seed") {
                smp.seed = std::strtoull(v, nullptr, 10);
                smp.has_seed = smp.seed > 0;
            }
            // every other key (pen_from, ckpt, hold, image=, ...) is not ours
        }
        std::vector<int32_t> ids = parse_ids(p);
        if (max_new < 1 || ids.empty()) {
            std::printf("ERR bad request: max_new or ids\n");
            std::fflush(stdout);
            continue;
        }
        if ((int64_t)ids.size() + max_new > ctx) {
            std::printf("ERR prompt (%zu tokens) + max_new (%lld) exceeds context (%d)\n", ids.size(),
                        max_new, ctx);
            std::fflush(stdout);
            continue;
        }

        stop.store(false);
        eng.reset();
        std::mt19937_64 rng(smp.has_seed ? smp.seed : std::random_device{}());
        const double t0 = now_ms();
        bool cancelled = false;
        bool fwd_err = false;
        std::string err;
        const float* logits = nullptr;
        size_t done = 0;
        const size_t fresh = ids.size();
        // Prefill in small chunks so PP lines keep the server's silence
        // watchdog fed (~2.5 s/token on this engine).
        constexpr size_t kPrefillChunk = 4;
        while (done < fresh) {
            drain_control(0);
            if (closed) break;
            if (stop.load()) {
                cancelled = true;
                break;
            }
            const size_t n = std::min(kPrefillChunk, fresh - done);
            if (!eng.forward_chunk(ids.data() + done, n, logits, err)) {
                fwd_err = true;
                break;
            }
            done += n;
            const double pms = now_ms() - t0;
            std::printf("PP %zu %zu %.0f %.1f\n", done, fresh, pms,
                        (double)done / std::max(1e-9, pms / 1000.0));
            std::fflush(stdout);
        }
        if (closed) break;
        const double prompt_ms = now_ms() - t0;
        if (fwd_err) {
            std::printf("ERR %s\n", err.c_str());
            std::fflush(stdout);
            continue;
        }
        if (cancelled) {
            // q36-shaped cancellation DONE: integer/count fields stay integral,
            // never a decimal token such as 0.0 in f[2]/f[6]/f[8].
            std::printf("DONE 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0 0 0 0.0 %zu 0\n",
                        ids.size(), prompt_ms, (size_t)0, fresh);
            std::fflush(stdout);
            continue;
        }
        std::vector<int32_t> hist = ids;
        auto pick_from = [&](const float* lg_ptr) -> int32_t {
            if (!smp.needs_logits()) return argmax_logits(lg_ptr);
            std::memcpy(scratch.data(), lg_ptr, sizeof(float) * (size_t)kVocab);
            return sample_logits(scratch, smp, hist, rng);
        };
        const double t1 = now_ms();
        long long produced = 0;
        const char* finish = "length";
        int32_t nx = pick_from(logits);
        for (;;) {
            std::printf("T %d\n", nx);
            std::fflush(stdout);
            ++produced;
            hist.push_back(nx);
            if (is_eos(nx)) {
                finish = "stop";
                break;
            }
            if (produced >= max_new) {
                finish = "length";
                break;
            }
            drain_control(0);
            if (closed) break;
            if (stop.load()) {
                finish = "cancel";
                break;
            }
            if ((int64_t)ids.size() + produced + 1 > ctx) {
                finish = "length";
                break;
            }
            if (!eng.forward_chunk(&nx, 1, logits, err)) {
                finish = "cancel";
                std::fprintf(stderr, "qwen4mlx serve decode error: %s\n", err.c_str());
                break;
            }
            nx = pick_from(logits);
        }
        if (closed) break;
        const double decode_ms = now_ms() - t1;
        std::printf("DONE %lld %zu %.1f %.1f %s 0 0 %zu 0 0 0 0 0.0 %zu 0\n", produced, ids.size(),
                    prompt_ms, decode_ms, finish, (size_t)0, fresh);
        std::fflush(stdout);
    }
    return 0;
}

}  // namespace qwen4mlx
