#pragma once
#include "core/cuda_check.h"
#include <array>
#include <cstdio>
#include <cstring>

namespace seppia::models::qwen4 {
namespace kernels_q4 {
void lab_stamp(unsigned long long*, cudaStream_t);
}

// Lab only: one serialized decode. Graphs reuse the same pinned allocation.
// Read only after the existing download fence, including the remote join.
struct LabTime {
    using Tick = unsigned long long;
    enum Stage { enter, mlp, route_done, compute, combine, input, recur, output, post, gpu_begin, gpu_end, stride };
    static constexpr int limit = 64, head = limit * stride, end = head + 1,
                         draft = end + 1, proposed = draft + 1, count = proposed + 1;
    Tick *host{}, *dev{}, *peer{};
    const bool detail;
    explicit LabTime(bool gdn_detail) : detail(gdn_detail) {
        CUDA_CHECK(cudaHostAlloc(&host, sizeof(Tick) * count,
                                 cudaHostAllocPortable | cudaHostAllocMapped));
        std::memset(host, 0, sizeof(Tick) * count);
        try {
            CUDA_CHECK(cudaHostGetDevicePointer(&dev, host, 0));
        } catch (...) {
            (void)cudaFreeHost(host);
            throw;
        }
    }
    ~LabTime() { (void)cudaFreeHost(host); }
    LabTime(const LabTime&) = delete;
    LabTime& operator=(const LabTime&) = delete;
    void mark(int index, cudaStream_t s) const { kernels_q4::lab_stamp(dev + index, s); }
    void layer(int i, Stage stage, cudaStream_t s) const {
        if (static_cast<unsigned>(i) >= limit) return;
        auto ptr = stage >= gpu_begin ? peer : dev;
        kernels_q4::lab_stamp(ptr + i * stride + stage, s);
    }

    enum Metric { advance, gdn, qsa, routing, fill, local, remote, secondary,
                  merge, tail, gpu_span, submit, verify, projection, recurrence, out_proj, metrics };
    struct Stats {
        std::array<double, metrics> sum{};
        int n{}, skipped{};
        void report(int rows) const {
            std::fprintf(stderr, "LABTIME %d %d %d", rows, n, skipped);
            for (double v : sum) std::fprintf(stderr, " %.6f", v);
            std::fprintf(stderr, "\n");
        }
    };
    template<class Layers>
    void collect(Stats& out, const Layers& layers, double submit_ms, double wall_ms) const {
        ++out.skipped;
        const auto* t = host;
        if (layers.empty() || layers.size() > limit || !t[draft] ||
            t[proposed] < t[draft] || t[0] < t[proposed] || t[end] < t[head]) return;
        std::array<double, metrics> v{};
        auto ms = [](Tick a, Tick b) { return double(b - a) * 1e-6; };
        v[advance] = ms(t[draft], t[proposed]);
        v[tail] = ms(t[head], t[end]);
        v[gpu_span] = ms(t[0], t[end]);
        v[submit] = submit_ms;
        v[verify] = wall_ms;
        for (size_t i = 0; i < layers.size(); ++i) {
            auto p = t + i * stride;
            Tick next = i + 1 == layers.size() ? t[head] : p[stride];
            if (p[enter] > p[mlp] || p[mlp] > p[route_done] ||
                p[route_done] > p[compute] || p[compute] > p[combine] || p[combine] > next) return;
            v[layers[i].full_attn ? qsa : gdn] += ms(p[enter], p[mlp]);
            if (detail && !layers[i].full_attn) {
                if (p[enter] > p[input] || p[input] > p[recur] || p[recur] > p[output] ||
                    p[output] > p[post] || p[post] > p[mlp]) return;
                v[projection] += ms(p[input], p[recur]);
                v[recurrence] += ms(p[recur], p[output]);
                v[out_proj] += ms(p[output], p[post]);
            }
            v[routing] += ms(p[mlp], p[route_done]);
            v[fill] += ms(p[route_done], p[compute]);
            const double exec = ms(p[compute], p[combine]);
            if (layers[i].remote) {
                // Compare durations only. GPU clocks are not synchronized.
                if (!p[gpu_begin] || p[gpu_end] < p[gpu_begin]) return;
                v[remote] += exec;
                v[secondary] += ms(p[gpu_begin], p[gpu_end]);
            } else {
                v[local] += exec;
            }
            v[merge] += ms(p[combine], next);
        }
        for (int j = 0; j < metrics; ++j) out.sum[j] += v[j];
        --out.skipped;
        ++out.n;
    }
};
}  // namespace seppia::models::qwen4
