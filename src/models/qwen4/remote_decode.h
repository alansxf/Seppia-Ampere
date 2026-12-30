#pragma once
#include "lab_time.h"
#include "core/cuda_check.h"
#include "kernels/moe/cache.h"
#include "kernels/moe/moe.h"
#include <cuda_bf16.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace seppia::models::qwen4 {

namespace kernels_q4 {
void relay_pack(void*, const void*, const int*, const float*, int, cudaStream_t);
void relay_reduce(void*, const float*, const int*, int, cudaStream_t);
}

// Experimental, one serialized inference stream, logical GPU 0 -> 1.
// Keep the primary cache intact for prefill and noneligible shapes.
struct RemoteDecode {
    static constexpr int rows = 16, hidden = 2048, inter = 512, k = 8;
    static constexpr size_t xb = rows * hidden * 2, ib = rows * k * 4;
    static constexpr size_t result = xb + 2 * ib, bytes = result + 2 * xb;
    struct Restore {
        int id;
        Restore() { CUDA_CHECK(cudaGetDevice(&id)); }
        ~Restore() { (void)cudaSetDevice(id); }
    };
    cudaStream_t stream{};
    cudaEvent_t ready{}, done{}, x_ready{};
    char *host{}, *packet{}, *primary_map{}, *secondary_map{};
    bool overlap = false, compact = false, direct = false, pack = false;
    bool publish_route = false, read_result = false;
    unsigned char *gu{}, *down{}, *scratch{};
    uint32_t* counters{};
    uint16_t* act{};
    kernels::moe::LaunchConfig policy{};
    kernels::moe::Workspace ws{};
    weights::Expert ex{};
    LabTime* timer{};
    int layer = -1;
    size_t launches = 0;
    unsigned relay_reported = 0;

    static bool selected(int id) {
        const char* v = std::getenv("SEPPIA_LAB_REMOTE");
        if (!v) return false;
        return ("," + std::string(v) + ",").find("," + std::to_string(id) + ",") != std::string::npos;
    }
    void init(int id, const kernels::moe::cache::Table& t, const weights::Expert& e) {
        Restore restore;
        int n = 0;
        CUDA_CHECK(cudaGetDeviceCount(&n));
        // One SM86 expert uses 8192 gate/up and 4096 down blocks.
        // UD3.5 chooses gate/up and down precision independently per layer.
        using F = weights::ExpertFormat;
        const auto supported = [&]() {
            if (t.plane_count != 2) return false;
            const auto up = t.planes[0].stride_bytes;
            const auto down = t.planes[1].stride_bytes;
            if (e.w13_format == F::iq4_xs)
                return up == 1114112 && e.w2_format == F::q4_k && down == 589824;
            return ((e.w13_format == F::q4_k && up == 1179648) ||
                    (e.w13_format == F::q5_k && up == 1441792)) &&
                   ((e.w2_format == F::q5_k && down == 720896) ||
                    (e.w2_format == F::q6_k && down == 860160));
        };
        SEPPIA_CHECK(n == 2 && restore.id == 0 && t.experts == 256 && supported() &&
            e.gate_up == weights::GateUpLayout::split, "remote decode: unsupported layout");
        const char* link = std::getenv("SEPPIA_LAB_LINK");
        const std::string mode = link ? link : "base";
        direct = mode == "direct";
        pack = direct || mode == "pack";
        overlap = mode == "overlap";
        if (overlap) {
            const char* setting = std::getenv("SEPPIA_LAB_RELAY");
            const std::string relay = setting ? setting : "base";
            publish_route = relay == "route" || relay == "both";
            read_result = relay == "read" || relay == "both";
            SEPPIA_CHECK(publish_route || read_result || relay == "base", "unknown relay option");
        }
        compact = pack || overlap || mode == "compact";
        SEPPIA_CHECK(compact || mode == "base", "unknown remote link mode");
        CUDA_CHECK(cudaHostAlloc(&host, bytes, cudaHostAllocPortable | cudaHostAllocMapped));
        if (compact) CUDA_CHECK(cudaHostGetDevicePointer(&primary_map, host, 0));
        CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        if (overlap) CUDA_CHECK(cudaEventCreateWithFlags(&x_ready, cudaEventDisableTiming));
        CUDA_CHECK(cudaSetDevice(1));
        if (compact) CUDA_CHECK(cudaHostGetDevicePointer(&secondary_map, host, 0));
        if (timer && !timer->peer) CUDA_CHECK(cudaHostGetDevicePointer(&timer->peer, timer->host, 0));
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 1));
        SEPPIA_CHECK(prop.major == 8 && prop.minor == 6, "remote decode requires SM86");
        policy.cc = 86;
        policy.sms = prop.multiProcessorCount;
        policy.smem_block_optin_bytes = prop.sharedMemPerBlockOptin;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
        auto upload = [&](unsigned char*& ptr, int i) {
            size_t len = 256 * t.planes[i].stride_bytes;
            CUDA_CHECK(cudaMalloc(&ptr, len));
            CUDA_CHECK(cudaMemcpyAsync(ptr, t.planes[i].src, len, cudaMemcpyHostToDevice, stream));
        };
        upload(gu, 0);
        upload(down, 1);
        ex = e; // Includes the runtime S8TC repack layout.
        ex.w13 = gu;
        ex.w2 = down;
        CUDA_CHECK(cudaMalloc(&packet, bytes));
        CUDA_CHECK(cudaMalloc(&act, rows * k * inter * 2));
        auto b = kernels::moe::workspace_bytes(policy, rows, rows, {hidden,inter,256,k,false});
        b.scratch_bytes = std::max(b.scratch_bytes, kernels::moe::s8tc_decode_scratch_bytes(rows,{hidden,inter,256,k,false}));
        CUDA_CHECK(cudaMalloc(&scratch, b.scratch_bytes + 256));
        CUDA_CHECK(cudaMalloc(&counters, b.counter_bytes + 512));
        CUDA_CHECK(cudaMemsetAsync(counters, 0, b.counter_bytes + 512, stream));
        ws = {scratch,b.scratch_bytes + 256,counters,b.counter_bytes + 512};
        CUDA_CHECK(cudaStreamSynchronize(stream));
        layer = id;
        std::fprintf(stderr,"REMOTE layer=%d ready\n", layer);
    }

    // Publish only into the private route slice of this layer. The auxiliary
    // activation copy and the previous result use disjoint regions. The ready
    // event still follows the router and any inactive-row masking.
    bool relay_shape(int m, bool sent_x) const {
        return overlap && sent_x && (m == 5 || m == 8);
    }
    void route_targets(int m, bool sent_x, int32_t*& ids, float*& weights) const {
        if (!publish_route || !relay_shape(m, sent_x)) return;
        ids = reinterpret_cast<int32_t*>(primary_map + xb);
        weights = reinterpret_cast<float*>(primary_map + xb + ib);
    }

    // Called on the auxiliary stream after waiting for the input, before routing.
    void start_x(cudaStream_t aux, const void* x, int m) {
        Restore restore;
        SEPPIA_CHECK(restore.id == 0 && m > 0 && m <= rows, "bad relay input");
        const size_t n = m * hidden * sizeof(uint16_t);
        CUDA_CHECK(cudaMemcpyAsync(host, x, n, cudaMemcpyDeviceToHost, aux));
        CUDA_CHECK(cudaEventRecord(x_ready, aux));
        CUDA_CHECK(cudaSetDevice(1));
        CUDA_CHECK(cudaStreamWaitEvent(stream, x_ready));
        CUDA_CHECK(cudaMemcpyAsync(packet, host, n, cudaMemcpyHostToDevice, stream));
    }

    const __nv_bfloat16* run(cudaStream_t main, const void* x, const int* ids, const float* w,
             float* out, int m, kernels::moe::Shape shape, bool sent_x) {
        Restore restore;
        SEPPIA_CHECK(restore.id == 0 && m > 0 && m <= rows && shape.hidden == hidden &&
                     shape.inter == inter && shape.top_k == k && shape.experts == 256,
                     "remote decode shape mismatch");
        auto send = [&](size_t offset, const void* p, size_t len) {
            CUDA_CHECK(cudaMemcpyAsync(host+offset,p,len,cudaMemcpyDeviceToHost,main));
        };
        const bool fused = kernels::moe::supports_fused_s8tc_decode(ex, m, shape);
        const bool bf16 = compact && fused;
        const bool packed = bf16 && pack && (reinterpret_cast<uintptr_t>(x) % 16 == 0);
        const size_t xbytes = m * hidden * sizeof(uint16_t);
        const size_t route_bytes = m * k * sizeof(int);
        const bool mapped = publish_route && relay_shape(m, sent_x);
        if (layer == 0 && relay_shape(m, sent_x) && !(relay_reported & (1u << m))) {
            relay_reported |= 1u << m;
            std::fprintf(stderr, "LABRELAY rows=%d route=%d read=%d\n",
                         m, int(mapped), int(bf16 && read_result));
        }
        if (mapped) {
            SEPPIA_CHECK(ids == reinterpret_cast<int*>(primary_map + xb) &&
                         w == reinterpret_cast<float*>(primary_map + xb + ib),
                         "remote decode: expected mapped route");
        } else if (packed) {
            kernels_q4::relay_pack(primary_map, x, ids, w, m, main);
        } else {
            if (!sent_x) send(0, x, xbytes);
            send(xb, ids, route_bytes);
            send(xb + ib, w, route_bytes);
        }
        CUDA_CHECK(cudaEventRecord(ready, main));
        CUDA_CHECK(cudaSetDevice(1));
        CUDA_CHECK(cudaStreamWaitEvent(stream, ready));
        if (packed) {
            CUDA_CHECK(cudaMemcpyAsync(packet, host, xbytes + 2 * route_bytes,
                                       cudaMemcpyHostToDevice, stream));
        } else {
            if (!sent_x) CUDA_CHECK(cudaMemcpyAsync(packet, host, xbytes, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(packet + xb, host + xb, 2 * ib, cudaMemcpyHostToDevice, stream));
        }
        auto idx = reinterpret_cast<int*>(packet + (packed ? xbytes : xb));
        auto weights_ptr = reinterpret_cast<float*>(packet + (packed ? xbytes + route_bytes : xb + ib));
        auto y = reinterpret_cast<float*>(packet+result);
        if (timer) timer->layer(layer, LabTime::gpu_begin, stream);
        if (bf16) {
            const float* parts = kernels::moe::up_down_s8tc_slots(
                reinterpret_cast<uint16_t*>(packet), m, idx, weights_ptr, ex, ws, policy, stream, shape);
            kernels_q4::relay_reduce(secondary_map + result, parts, idx, m, stream);
        } else if (fused) {
            kernels::moe::up_down_s8tc(reinterpret_cast<uint16_t*>(packet),m,idx,weights_ptr,
                ex,nullptr,nullptr,y,nullptr,nullptr,ws,policy,stream,shape);
        } else {
            kernels::moe::up(reinterpret_cast<uint16_t*>(packet),m,idx,ex,act,policy,stream,shape,nullptr,&ws);
            kernels::moe::down(act,m,idx,weights_ptr,ex,nullptr,nullptr,y,nullptr,ws,policy,stream,shape);
        }
        if (timer) timer->layer(layer, LabTime::gpu_end, stream);
        if (launches < 24) std::fprintf(stderr,"REMOTE layer=%d rows=%d\n",layer,m);
        if (!bf16)
            CUDA_CHECK(cudaMemcpyAsync(host + result, y, m * hidden * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaEventRecord(done,stream));
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaStreamWaitEvent(main,done));
        ++launches;
        if (bf16 && (direct || (read_result && relay_shape(m, sent_x))))
            return reinterpret_cast<const __nv_bfloat16*>(primary_map + result);
        CUDA_CHECK(cudaMemcpyAsync(out, host + result, bf16 ? xbytes : 2 * xbytes,
                                   cudaMemcpyHostToDevice, main));
        return bf16 ? reinterpret_cast<const __nv_bfloat16*>(out) : nullptr;
    }
    ~RemoteDecode() {
        if (layer >= 0) std::fprintf(stderr,"REMOTE layer=%d submissions=%zu\n",layer,launches);
        int prev = 0;
        if (!host) return;
        if (cudaGetDevice(&prev) != cudaSuccess) return;
        if (cudaSetDevice(1) == cudaSuccess) {
            if (stream) (void)cudaStreamSynchronize(stream);
            for (void* p : std::array<void*,6>{packet,gu,down,scratch,counters,act})
                if (p) (void)cudaFree(p);
            if (done) (void)cudaEventDestroy(done);
            if (stream) (void)cudaStreamDestroy(stream);
        }
        (void)cudaSetDevice(0);
        if (ready) (void)cudaEventDestroy(ready);
        if (x_ready) (void)cudaEventDestroy(x_ready);
        if (host) (void)cudaFreeHost(host);
        (void)cudaSetDevice(prev);
    }
};

} // namespace seppia::models::qwen4
