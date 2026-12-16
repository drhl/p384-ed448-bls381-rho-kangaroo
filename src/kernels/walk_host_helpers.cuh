#pragma once

// Reusable Host-Side Device Buffer Managers & Launch Helpers for Paper #3 Walk Kernels.
// Handles split-SoA allocation, host<->device marshalling for 1T-P4 and P5-2T layouts,
// opt-in dynamic shared memory configuration, and deterministic jump/walker seeding.

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "cpu_baseline/ec_384_448_cpu.hpp"
#include "kernels/walk_384_448.cuh"

namespace p384_host {

using u32 = uint32_t;
using u64 = uint64_t;

#define WALK_CUDA_CHECK(call)                                                             \
    do {                                                                                  \
        cudaError_t err_ = (call);                                                        \
        if (err_ != cudaSuccess) {                                                        \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,         \
                         __LINE__, cudaGetErrorString(err_));                             \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

// ============================================================================
// Split-SoA RAII Device Holders (12-limb 1T/2T and 14-limb 1T/2T)
// ============================================================================

struct DevWalk12_1T {
    u32 n_walkers = 0;
    bool has_dist = false;
    p384_walk::Soa12_1T d{};

    void alloc(u32 n, bool with_dist = false) {
        free_all();
        n_walkers = n;
        has_dist = with_dist;
        WALK_CUDA_CHECK(cudaMalloc(&d.xa,   3ull * n * sizeof(uint4)));
        WALK_CUDA_CHECK(cudaMalloc(&d.ya,   3ull * n * sizeof(uint4)));
        WALK_CUDA_CHECK(cudaMalloc(&d.pref, 3ull * n * sizeof(uint4)));
        WALK_CUDA_CHECK(cudaMalloc(&d.meta, static_cast<size_t>(n) * sizeof(u32)));
        if (with_dist) {
            WALK_CUDA_CHECK(cudaMalloc(&d.dist, static_cast<size_t>(n) * sizeof(u64)));
        } else {
            d.dist = nullptr;
        }
    }

    void upload(const std::vector<p384_ec_cpu::Pt384>& pts, const std::vector<u32>& meta,
                const std::vector<u64>* dist = nullptr) {
        std::vector<uint4> hx(3ull * n_walkers), hy(3ull * n_walkers);
        for (u32 w = 0; w < n_walkers; ++w) {
            const auto& x = pts[w].x.v;
            const auto& y = pts[w].y.v;
            hx[w]                  = make_uint4(x[0], x[1], x[2],  x[3]);
            hx[n_walkers + w]      = make_uint4(x[4], x[5], x[6],  x[7]);
            hx[2u * n_walkers + w] = make_uint4(x[8], x[9], x[10], x[11]);
            hy[w]                  = make_uint4(y[0], y[1], y[2],  y[3]);
            hy[n_walkers + w]      = make_uint4(y[4], y[5], y[6],  y[7]);
            hy[2u * n_walkers + w] = make_uint4(y[8], y[9], y[10], y[11]);
        }
        WALK_CUDA_CHECK(cudaMemcpy(d.xa, hx.data(), hx.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(d.ya, hy.data(), hy.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(d.meta, meta.data(), n_walkers * sizeof(u32), cudaMemcpyHostToDevice));
        if (has_dist && dist) {
            WALK_CUDA_CHECK(cudaMemcpy(d.dist, dist->data(), n_walkers * sizeof(u64), cudaMemcpyHostToDevice));
        }
    }

    void download(std::vector<p384_ec_cpu::Pt384>& pts, std::vector<u32>& meta,
                  std::vector<u64>* dist = nullptr) const {
        std::vector<uint4> hx(3ull * n_walkers), hy(3ull * n_walkers);
        meta.resize(n_walkers);
        pts.resize(n_walkers);
        WALK_CUDA_CHECK(cudaMemcpy(hx.data(), d.xa, hx.size() * sizeof(uint4), cudaMemcpyDeviceToHost));
        WALK_CUDA_CHECK(cudaMemcpy(hy.data(), d.ya, hy.size() * sizeof(uint4), cudaMemcpyDeviceToHost));
        WALK_CUDA_CHECK(cudaMemcpy(meta.data(), d.meta, n_walkers * sizeof(u32), cudaMemcpyDeviceToHost));
        if (has_dist && dist) {
            dist->resize(n_walkers);
            WALK_CUDA_CHECK(cudaMemcpy(dist->data(), d.dist, n_walkers * sizeof(u64), cudaMemcpyDeviceToHost));
        }
        for (u32 w = 0; w < n_walkers; ++w) {
            uint4 a = hx[w], b = hx[n_walkers + w], c = hx[2u * n_walkers + w];
            pts[w].x.v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y, c.z, c.w};
            uint4 d0 = hy[w], d1 = hy[n_walkers + w], d2 = hy[2u * n_walkers + w];
            pts[w].y.v = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w, d2.x, d2.y, d2.z, d2.w};
            pts[w].inf = (meta[w] & p384_walk::META_INF_BIT) != 0u;
        }
    }

    void free_all() {
        if (d.xa) cudaFree(d.xa);
        if (d.ya) cudaFree(d.ya);
        if (d.pref) cudaFree(d.pref);
        if (d.meta) cudaFree(d.meta);
        if (d.dist) cudaFree(d.dist);
        d = {};
    }
    DevWalk12_1T() = default;
    DevWalk12_1T(const DevWalk12_1T&) = delete;
    DevWalk12_1T& operator=(const DevWalk12_1T&) = delete;
    DevWalk12_1T(DevWalk12_1T&& o) noexcept : n_walkers(o.n_walkers), has_dist(o.has_dist), d(o.d) {
        o.n_walkers = 0; o.has_dist = false; o.d = {};
    }
    DevWalk12_1T& operator=(DevWalk12_1T&& o) noexcept {
        if (this != &o) {
            free_all();
            n_walkers = o.n_walkers; has_dist = o.has_dist; d = o.d;
            o.n_walkers = 0; o.has_dist = false; o.d = {};
        }
        return *this;
    }
    ~DevWalk12_1T() { free_all(); }
};

struct DevWalk12_2T {
    u32 n_walkers = 0;
    bool has_dist = false;
    p384_walk::Soa12_2T d{};

    void alloc(u32 n, bool with_dist = false) {
        free_all();
        n_walkers = n;
        has_dist = with_dist;
        size_t slots = 2ull * n;
        WALK_CUDA_CHECK(cudaMalloc(&d.xa_q,   slots * sizeof(uint4)));
        WALK_CUDA_CHECK(cudaMalloc(&d.xa_t,   slots * sizeof(uint2)));
        WALK_CUDA_CHECK(cudaMalloc(&d.ya_q,   slots * sizeof(uint4)));
        WALK_CUDA_CHECK(cudaMalloc(&d.ya_t,   slots * sizeof(uint2)));
        WALK_CUDA_CHECK(cudaMalloc(&d.pref_q, slots * sizeof(uint4)));
        WALK_CUDA_CHECK(cudaMalloc(&d.pref_t, slots * sizeof(uint2)));
        WALK_CUDA_CHECK(cudaMalloc(&d.meta,   static_cast<size_t>(n) * sizeof(u32)));
        if (with_dist) {
            WALK_CUDA_CHECK(cudaMalloc(&d.dist, static_cast<size_t>(n) * sizeof(u64)));
        } else {
            d.dist = nullptr;
        }
    }

    void upload(const std::vector<p384_ec_cpu::Pt384>& pts, const std::vector<u32>& meta,
                const std::vector<u64>* dist = nullptr) {
        size_t slots = 2ull * n_walkers;
        std::vector<uint4> hxq(slots), hyq(slots);
        std::vector<uint2> hxt(slots), hyt(slots);
        for (u32 w = 0; w < n_walkers; ++w) {
            const auto& x = pts[w].x.v;
            const auto& y = pts[w].y.v;
            u32 s0 = w << 1, s1 = s0 | 1u;
            hxq[s0] = make_uint4(x[0], x[1], x[2],  x[3]);
            hxt[s0] = make_uint2(x[4], x[5]);
            hxq[s1] = make_uint4(x[6], x[7], x[8],  x[9]);
            hxt[s1] = make_uint2(x[10], x[11]);
            hyq[s0] = make_uint4(y[0], y[1], y[2],  y[3]);
            hyt[s0] = make_uint2(y[4], y[5]);
            hyq[s1] = make_uint4(y[6], y[7], y[8],  y[9]);
            hyt[s1] = make_uint2(y[10], y[11]);
        }
        WALK_CUDA_CHECK(cudaMemcpy(d.xa_q, hxq.data(), slots * sizeof(uint4), cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(d.xa_t, hxt.data(), slots * sizeof(uint2), cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(d.ya_q, hyq.data(), slots * sizeof(uint4), cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(d.ya_t, hyt.data(), slots * sizeof(uint2), cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(d.meta, meta.data(), n_walkers * sizeof(u32), cudaMemcpyHostToDevice));
        if (has_dist && dist) {
            WALK_CUDA_CHECK(cudaMemcpy(d.dist, dist->data(), n_walkers * sizeof(u64), cudaMemcpyHostToDevice));
        }
    }

    void download(std::vector<p384_ec_cpu::Pt384>& pts, std::vector<u32>& meta,
                  std::vector<u64>* dist = nullptr) const {
        size_t slots = 2ull * n_walkers;
        std::vector<uint4> hxq(slots), hyq(slots);
        std::vector<uint2> hxt(slots), hyt(slots);
        meta.resize(n_walkers);
        pts.resize(n_walkers);
        WALK_CUDA_CHECK(cudaMemcpy(hxq.data(), d.xa_q, slots * sizeof(uint4), cudaMemcpyDeviceToHost));
        WALK_CUDA_CHECK(cudaMemcpy(hxt.data(), d.xa_t, slots * sizeof(uint2), cudaMemcpyDeviceToHost));
        WALK_CUDA_CHECK(cudaMemcpy(hyq.data(), d.ya_q, slots * sizeof(uint4), cudaMemcpyDeviceToHost));
        WALK_CUDA_CHECK(cudaMemcpy(hyt.data(), d.ya_t, slots * sizeof(uint2), cudaMemcpyDeviceToHost));
        WALK_CUDA_CHECK(cudaMemcpy(meta.data(), d.meta, n_walkers * sizeof(u32), cudaMemcpyDeviceToHost));
        if (has_dist && dist) {
            dist->resize(n_walkers);
            WALK_CUDA_CHECK(cudaMemcpy(dist->data(), d.dist, n_walkers * sizeof(u64), cudaMemcpyDeviceToHost));
        }
        for (u32 w = 0; w < n_walkers; ++w) {
            u32 s0 = w << 1, s1 = s0 | 1u;
            pts[w].x.v = {hxq[s0].x, hxq[s0].y, hxq[s0].z, hxq[s0].w, hxt[s0].x, hxt[s0].y,
                          hxq[s1].x, hxq[s1].y, hxq[s1].z, hxq[s1].w, hxt[s1].x, hxt[s1].y};
            pts[w].y.v = {hyq[s0].x, hyq[s0].y, hyq[s0].z, hyq[s0].w, hyt[s0].x, hyt[s0].y,
                          hyq[s1].x, hyq[s1].y, hyq[s1].z, hyq[s1].w, hyt[s1].x, hyt[s1].y};
            pts[w].inf = (meta[w] & p384_walk::META_INF_BIT) != 0u;
        }
    }

    void free_all() {
        if (d.xa_q) cudaFree(d.xa_q);
        if (d.xa_t) cudaFree(d.xa_t);
        if (d.ya_q) cudaFree(d.ya_q);
        if (d.ya_t) cudaFree(d.ya_t);
        if (d.pref_q) cudaFree(d.pref_q);
        if (d.pref_t) cudaFree(d.pref_t);
        if (d.meta) cudaFree(d.meta);
        if (d.dist) cudaFree(d.dist);
        d = {};
    }
    DevWalk12_2T() = default;
    DevWalk12_2T(const DevWalk12_2T&) = delete;
    DevWalk12_2T& operator=(const DevWalk12_2T&) = delete;
    DevWalk12_2T(DevWalk12_2T&& o) noexcept : n_walkers(o.n_walkers), has_dist(o.has_dist), d(o.d) {
        o.n_walkers = 0; o.has_dist = false; o.d = {};
    }
    DevWalk12_2T& operator=(DevWalk12_2T&& o) noexcept {
        if (this != &o) {
            free_all();
            n_walkers = o.n_walkers; has_dist = o.has_dist; d = o.d;
            o.n_walkers = 0; o.has_dist = false; o.d = {};
        }
        return *this;
    }
    ~DevWalk12_2T() { free_all(); }
};

struct DevWalk14_1T {
    u32 n_walkers = 0;
    bool has_dist = false;
    p384_walk::Soa14_1T d{};

    void alloc(u32 n, bool with_dist = false) {
        free_all();
        n_walkers = n;
        has_dist = with_dist;
        WALK_CUDA_CHECK(cudaMalloc(&d.xa_q,   3ull * n * sizeof(uint4)));
        WALK_CUDA_CHECK(cudaMalloc(&d.xa_t,   static_cast<size_t>(n) * sizeof(uint2)));
        WALK_CUDA_CHECK(cudaMalloc(&d.ya_q,   3ull * n * sizeof(uint4)));
        WALK_CUDA_CHECK(cudaMalloc(&d.ya_t,   static_cast<size_t>(n) * sizeof(uint2)));
        WALK_CUDA_CHECK(cudaMalloc(&d.pref_q, 3ull * n * sizeof(uint4)));
        WALK_CUDA_CHECK(cudaMalloc(&d.pref_t, static_cast<size_t>(n) * sizeof(uint2)));
        WALK_CUDA_CHECK(cudaMalloc(&d.meta,   static_cast<size_t>(n) * sizeof(u32)));
        if (with_dist) {
            WALK_CUDA_CHECK(cudaMalloc(&d.dist, static_cast<size_t>(n) * sizeof(u64)));
        } else {
            d.dist = nullptr;
        }
    }

    void upload(const std::vector<p384_ec_cpu::Pt448>& pts, const std::vector<u32>& meta,
                const std::vector<u64>* dist = nullptr) {
        std::vector<uint4> hxq(3ull * n_walkers), hyq(3ull * n_walkers);
        std::vector<uint2> hxt(n_walkers), hyt(n_walkers);
        for (u32 w = 0; w < n_walkers; ++w) {
            const auto& x = pts[w].x.v;
            const auto& y = pts[w].y.v;
            hxq[w]                  = make_uint4(x[0], x[1], x[2],  x[3]);
            hxq[n_walkers + w]      = make_uint4(x[4], x[5], x[6],  x[7]);
            hxq[2u * n_walkers + w] = make_uint4(x[8], x[9], x[10], x[11]);
            hxt[w]                  = make_uint2(x[12], x[13]);
            hyq[w]                  = make_uint4(y[0], y[1], y[2],  y[3]);
            hyq[n_walkers + w]      = make_uint4(y[4], y[5], y[6],  y[7]);
            hyq[2u * n_walkers + w] = make_uint4(y[8], y[9], y[10], y[11]);
            hyt[w]                  = make_uint2(y[12], y[13]);
        }
        WALK_CUDA_CHECK(cudaMemcpy(d.xa_q, hxq.data(), hxq.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(d.xa_t, hxt.data(), hxt.size() * sizeof(uint2), cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(d.ya_q, hyq.data(), hyq.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(d.ya_t, hyt.data(), hyt.size() * sizeof(uint2), cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(d.meta, meta.data(), n_walkers * sizeof(u32), cudaMemcpyHostToDevice));
        if (has_dist && dist) {
            WALK_CUDA_CHECK(cudaMemcpy(d.dist, dist->data(), n_walkers * sizeof(u64), cudaMemcpyHostToDevice));
        }
    }

    void download(std::vector<p384_ec_cpu::Pt448>& pts, std::vector<u32>& meta,
                  std::vector<u64>* dist = nullptr) const {
        std::vector<uint4> hxq(3ull * n_walkers), hyq(3ull * n_walkers);
        std::vector<uint2> hxt(n_walkers), hyt(n_walkers);
        meta.resize(n_walkers);
        pts.resize(n_walkers);
        WALK_CUDA_CHECK(cudaMemcpy(hxq.data(), d.xa_q, hxq.size() * sizeof(uint4), cudaMemcpyDeviceToHost));
        WALK_CUDA_CHECK(cudaMemcpy(hxt.data(), d.xa_t, hxt.size() * sizeof(uint2), cudaMemcpyDeviceToHost));
        WALK_CUDA_CHECK(cudaMemcpy(hyq.data(), d.ya_q, hyq.size() * sizeof(uint4), cudaMemcpyDeviceToHost));
        WALK_CUDA_CHECK(cudaMemcpy(hyt.data(), d.ya_t, hyt.size() * sizeof(uint2), cudaMemcpyDeviceToHost));
        WALK_CUDA_CHECK(cudaMemcpy(meta.data(), d.meta, n_walkers * sizeof(u32), cudaMemcpyDeviceToHost));
        if (has_dist && dist) {
            dist->resize(n_walkers);
            WALK_CUDA_CHECK(cudaMemcpy(dist->data(), d.dist, n_walkers * sizeof(u64), cudaMemcpyDeviceToHost));
        }
        for (u32 w = 0; w < n_walkers; ++w) {
            uint4 a = hxq[w], b = hxq[n_walkers + w], c = hxq[2u * n_walkers + w];
            uint2 t = hxt[w];
            pts[w].x.v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y, c.z, c.w, t.x, t.y};
            uint4 d0 = hyq[w], d1 = hyq[n_walkers + w], d2 = hyq[2u * n_walkers + w];
            uint2 yt = hyt[w];
            pts[w].y.v = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w, d2.x, d2.y, d2.z, d2.w, yt.x, yt.y};
            pts[w].inf = (meta[w] & p384_walk::META_INF_BIT) != 0u;
        }
    }

    void free_all() {
        if (d.xa_q) cudaFree(d.xa_q);
        if (d.xa_t) cudaFree(d.xa_t);
        if (d.ya_q) cudaFree(d.ya_q);
        if (d.ya_t) cudaFree(d.ya_t);
        if (d.pref_q) cudaFree(d.pref_q);
        if (d.pref_t) cudaFree(d.pref_t);
        if (d.meta) cudaFree(d.meta);
        if (d.dist) cudaFree(d.dist);
        d = {};
    }
    DevWalk14_1T() = default;
    DevWalk14_1T(const DevWalk14_1T&) = delete;
    DevWalk14_1T& operator=(const DevWalk14_1T&) = delete;
    DevWalk14_1T(DevWalk14_1T&& o) noexcept : n_walkers(o.n_walkers), has_dist(o.has_dist), d(o.d) {
        o.n_walkers = 0; o.has_dist = false; o.d = {};
    }
    DevWalk14_1T& operator=(DevWalk14_1T&& o) noexcept {
        if (this != &o) {
            free_all();
            n_walkers = o.n_walkers; has_dist = o.has_dist; d = o.d;
            o.n_walkers = 0; o.has_dist = false; o.d = {};
        }
        return *this;
    }
    ~DevWalk14_1T() { free_all(); }
};

struct DevWalk14_2T {
    u32 n_walkers = 0;
    bool has_dist = false;
    p384_walk::Soa14_2T d{};

    void alloc(u32 n, bool with_dist = false) {
        free_all();
        n_walkers = n;
        has_dist = with_dist;
        size_t slots = 2ull * n;
        WALK_CUDA_CHECK(cudaMalloc(&d.xa_q,   slots * sizeof(uint4)));
        WALK_CUDA_CHECK(cudaMalloc(&d.xa_t,   slots * sizeof(uint2)));
        WALK_CUDA_CHECK(cudaMalloc(&d.xa_r,   slots * sizeof(u32)));
        WALK_CUDA_CHECK(cudaMalloc(&d.ya_q,   slots * sizeof(uint4)));
        WALK_CUDA_CHECK(cudaMalloc(&d.ya_t,   slots * sizeof(uint2)));
        WALK_CUDA_CHECK(cudaMalloc(&d.ya_r,   slots * sizeof(u32)));
        WALK_CUDA_CHECK(cudaMalloc(&d.pref_q, slots * sizeof(uint4)));
        WALK_CUDA_CHECK(cudaMalloc(&d.pref_t, slots * sizeof(uint2)));
        WALK_CUDA_CHECK(cudaMalloc(&d.pref_r, slots * sizeof(u32)));
        WALK_CUDA_CHECK(cudaMalloc(&d.meta,   static_cast<size_t>(n) * sizeof(u32)));
        if (with_dist) {
            WALK_CUDA_CHECK(cudaMalloc(&d.dist, static_cast<size_t>(n) * sizeof(u64)));
        } else {
            d.dist = nullptr;
        }
    }

    void upload(const std::vector<p384_ec_cpu::Pt448>& pts, const std::vector<u32>& meta,
                const std::vector<u64>* dist = nullptr) {
        size_t slots = 2ull * n_walkers;
        std::vector<uint4> hxq(slots), hyq(slots);
        std::vector<uint2> hxt(slots), hyt(slots);
        std::vector<u32>   hxr(slots), hyr(slots);
        for (u32 w = 0; w < n_walkers; ++w) {
            const auto& x = pts[w].x.v;
            const auto& y = pts[w].y.v;
            u32 s0 = w << 1, s1 = s0 | 1u;
            hxq[s0] = make_uint4(x[0], x[1], x[2],  x[3]);
            hxt[s0] = make_uint2(x[4], x[5]);
            hxr[s0] = x[6];
            hxq[s1] = make_uint4(x[7], x[8], x[9],  x[10]);
            hxt[s1] = make_uint2(x[11], x[12]);
            hxr[s1] = x[13];
            hyq[s0] = make_uint4(y[0], y[1], y[2],  y[3]);
            hyt[s0] = make_uint2(y[4], y[5]);
            hyr[s0] = y[6];
            hyq[s1] = make_uint4(y[7], y[8], y[9],  y[10]);
            hyt[s1] = make_uint2(y[11], y[12]);
            hyr[s1] = y[13];
        }
        WALK_CUDA_CHECK(cudaMemcpy(d.xa_q, hxq.data(), slots * sizeof(uint4), cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(d.xa_t, hxt.data(), slots * sizeof(uint2), cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(d.xa_r, hxr.data(), slots * sizeof(u32),   cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(d.ya_q, hyq.data(), slots * sizeof(uint4), cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(d.ya_t, hyt.data(), slots * sizeof(uint2), cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(d.ya_r, hyr.data(), slots * sizeof(u32),   cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(d.meta, meta.data(), n_walkers * sizeof(u32), cudaMemcpyHostToDevice));
        if (has_dist && dist) {
            WALK_CUDA_CHECK(cudaMemcpy(d.dist, dist->data(), n_walkers * sizeof(u64), cudaMemcpyHostToDevice));
        }
    }

    void download(std::vector<p384_ec_cpu::Pt448>& pts, std::vector<u32>& meta,
                  std::vector<u64>* dist = nullptr) const {
        size_t slots = 2ull * n_walkers;
        std::vector<uint4> hxq(slots), hyq(slots);
        std::vector<uint2> hxt(slots), hyt(slots);
        std::vector<u32>   hxr(slots), hyr(slots);
        meta.resize(n_walkers);
        pts.resize(n_walkers);
        WALK_CUDA_CHECK(cudaMemcpy(hxq.data(), d.xa_q, slots * sizeof(uint4), cudaMemcpyDeviceToHost));
        WALK_CUDA_CHECK(cudaMemcpy(hxt.data(), d.xa_t, slots * sizeof(uint2), cudaMemcpyDeviceToHost));
        WALK_CUDA_CHECK(cudaMemcpy(hxr.data(), d.xa_r, slots * sizeof(u32),   cudaMemcpyDeviceToHost));
        WALK_CUDA_CHECK(cudaMemcpy(hyq.data(), d.ya_q, slots * sizeof(uint4), cudaMemcpyDeviceToHost));
        WALK_CUDA_CHECK(cudaMemcpy(hyt.data(), d.ya_t, slots * sizeof(uint2), cudaMemcpyDeviceToHost));
        WALK_CUDA_CHECK(cudaMemcpy(hyr.data(), d.ya_r, slots * sizeof(u32),   cudaMemcpyDeviceToHost));
        WALK_CUDA_CHECK(cudaMemcpy(meta.data(), d.meta, n_walkers * sizeof(u32), cudaMemcpyDeviceToHost));
        if (has_dist && dist) {
            dist->resize(n_walkers);
            WALK_CUDA_CHECK(cudaMemcpy(dist->data(), d.dist, n_walkers * sizeof(u64), cudaMemcpyDeviceToHost));
        }
        for (u32 w = 0; w < n_walkers; ++w) {
            u32 s0 = w << 1, s1 = s0 | 1u;
            pts[w].x.v = {hxq[s0].x, hxq[s0].y, hxq[s0].z, hxq[s0].w, hxt[s0].x, hxt[s0].y, hxr[s0],
                          hxq[s1].x, hxq[s1].y, hxq[s1].z, hxq[s1].w, hxt[s1].x, hxt[s1].y, hxr[s1]};
            pts[w].y.v = {hyq[s0].x, hyq[s0].y, hyq[s0].z, hyq[s0].w, hyt[s0].x, hyt[s0].y, hyr[s0],
                          hyq[s1].x, hyq[s1].y, hyq[s1].z, hyq[s1].w, hyt[s1].x, hyt[s1].y, hyr[s1]};
            pts[w].inf = (meta[w] & p384_walk::META_INF_BIT) != 0u;
        }
    }

    void free_all() {
        if (d.xa_q) cudaFree(d.xa_q);
        if (d.xa_t) cudaFree(d.xa_t);
        if (d.xa_r) cudaFree(d.xa_r);
        if (d.ya_q) cudaFree(d.ya_q);
        if (d.ya_t) cudaFree(d.ya_t);
        if (d.ya_r) cudaFree(d.ya_r);
        if (d.pref_q) cudaFree(d.pref_q);
        if (d.pref_t) cudaFree(d.pref_t);
        if (d.pref_r) cudaFree(d.pref_r);
        if (d.meta) cudaFree(d.meta);
        if (d.dist) cudaFree(d.dist);
        d = {};
    }
    DevWalk14_2T() = default;
    DevWalk14_2T(const DevWalk14_2T&) = delete;
    DevWalk14_2T& operator=(const DevWalk14_2T&) = delete;
    DevWalk14_2T(DevWalk14_2T&& o) noexcept : n_walkers(o.n_walkers), has_dist(o.has_dist), d(o.d) {
        o.n_walkers = 0; o.has_dist = false; o.d = {};
    }
    DevWalk14_2T& operator=(DevWalk14_2T&& o) noexcept {
        if (this != &o) {
            free_all();
            n_walkers = o.n_walkers; has_dist = o.has_dist; d = o.d;
            o.n_walkers = 0; o.has_dist = false; o.d = {};
        }
        return *this;
    }
    ~DevWalk14_2T() { free_all(); }
};

// ============================================================================
// Jump Table Device Holders (simultaneously exposes 1T and 2T layouts!)
// ============================================================================

struct DevJump12 {
    u32 K = 0;
    uint4* rx1 = nullptr;
    uint4* ry1 = nullptr;
    uint4* rx2_q = nullptr;
    uint2* rx2_t = nullptr;
    uint4* ry2_q = nullptr;
    uint2* ry2_t = nullptr;
    u64*   steps = nullptr;

    p384_walk::Jump12_1T view_1t() const { return {rx1, ry1, steps}; }
    p384_walk::Jump12_2T view_2t() const { return {rx2_q, rx2_t, ry2_q, ry2_t, steps}; }

    void upload(const std::vector<p384_ec_cpu::Pt384>& tbl, const std::vector<u64>* step_sizes = nullptr) {
        free_all();
        K = static_cast<u32>(tbl.size());
        std::vector<uint4> hrx1(3ull * K), hry1(3ull * K);
        std::vector<uint4> hrx2q(2ull * K), hry2q(2ull * K);
        std::vector<uint2> hrx2t(2ull * K), hry2t(2ull * K);
        for (u32 s = 0; s < K; ++s) {
            const auto& x = tbl[s].x.v;
            const auto& y = tbl[s].y.v;
            hrx1[3u * s + 0u] = make_uint4(x[0], x[1], x[2],  x[3]);
            hrx1[3u * s + 1u] = make_uint4(x[4], x[5], x[6],  x[7]);
            hrx1[3u * s + 2u] = make_uint4(x[8], x[9], x[10], x[11]);
            hry1[3u * s + 0u] = make_uint4(y[0], y[1], y[2],  y[3]);
            hry1[3u * s + 1u] = make_uint4(y[4], y[5], y[6],  y[7]);
            hry1[3u * s + 2u] = make_uint4(y[8], y[9], y[10], y[11]);
            u32 s0 = s << 1, s1 = s0 | 1u;
            hrx2q[s0] = make_uint4(x[0], x[1], x[2],  x[3]);
            hrx2t[s0] = make_uint2(x[4], x[5]);
            hrx2q[s1] = make_uint4(x[6], x[7], x[8],  x[9]);
            hrx2t[s1] = make_uint2(x[10], x[11]);
            hry2q[s0] = make_uint4(y[0], y[1], y[2],  y[3]);
            hry2t[s0] = make_uint2(y[4], y[5]);
            hry2q[s1] = make_uint4(y[6], y[7], y[8],  y[9]);
            hry2t[s1] = make_uint2(y[10], y[11]);
        }
        WALK_CUDA_CHECK(cudaMalloc(&rx1,   hrx1.size() * sizeof(uint4)));
        WALK_CUDA_CHECK(cudaMalloc(&ry1,   hry1.size() * sizeof(uint4)));
        WALK_CUDA_CHECK(cudaMalloc(&rx2_q, hrx2q.size() * sizeof(uint4)));
        WALK_CUDA_CHECK(cudaMalloc(&rx2_t, hrx2t.size() * sizeof(uint2)));
        WALK_CUDA_CHECK(cudaMalloc(&ry2_q, hry2q.size() * sizeof(uint4)));
        WALK_CUDA_CHECK(cudaMalloc(&ry2_t, hry2t.size() * sizeof(uint2)));
        WALK_CUDA_CHECK(cudaMemcpy(rx1,   hrx1.data(),  hrx1.size() * sizeof(uint4),  cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(ry1,   hry1.data(),  hry1.size() * sizeof(uint4),  cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(rx2_q, hrx2q.data(), hrx2q.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(rx2_t, hrx2t.data(), hrx2t.size() * sizeof(uint2), cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(ry2_q, hry2q.data(), hry2q.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(ry2_t, hry2t.data(), hry2t.size() * sizeof(uint2), cudaMemcpyHostToDevice));
        if (step_sizes && !step_sizes->empty()) {
            WALK_CUDA_CHECK(cudaMalloc(&steps, K * sizeof(u64)));
            WALK_CUDA_CHECK(cudaMemcpy(steps, step_sizes->data(), K * sizeof(u64), cudaMemcpyHostToDevice));
        }
    }

    void free_all() {
        if (rx1) cudaFree(rx1);
        if (ry1) cudaFree(ry1);
        if (rx2_q) cudaFree(rx2_q);
        if (rx2_t) cudaFree(rx2_t);
        if (ry2_q) cudaFree(ry2_q);
        if (ry2_t) cudaFree(ry2_t);
        if (steps) cudaFree(steps);
        rx1 = ry1 = rx2_q = ry2_q = nullptr;
        rx2_t = ry2_t = nullptr;
        steps = nullptr;
    }
    DevJump12() = default;
    DevJump12(const DevJump12&) = delete;
    DevJump12& operator=(const DevJump12&) = delete;
    DevJump12(DevJump12&& o) noexcept
        : K(o.K), rx1(o.rx1), ry1(o.ry1), rx2_q(o.rx2_q), rx2_t(o.rx2_t), ry2_q(o.ry2_q), ry2_t(o.ry2_t), steps(o.steps) {
        o.K = 0; o.rx1 = o.ry1 = o.rx2_q = o.ry2_q = nullptr; o.rx2_t = o.ry2_t = nullptr; o.steps = nullptr;
    }
    DevJump12& operator=(DevJump12&& o) noexcept {
        if (this != &o) {
            free_all();
            K = o.K; rx1 = o.rx1; ry1 = o.ry1; rx2_q = o.rx2_q; rx2_t = o.rx2_t; ry2_q = o.ry2_q; ry2_t = o.ry2_t; steps = o.steps;
            o.K = 0; o.rx1 = o.ry1 = o.rx2_q = o.ry2_q = nullptr; o.rx2_t = o.ry2_t = nullptr; o.steps = nullptr;
        }
        return *this;
    }
    ~DevJump12() { free_all(); }
};

struct DevJump14 {
    u32 K = 0;
    uint4* rx1_q = nullptr;
    uint2* rx1_t = nullptr;
    uint4* ry1_q = nullptr;
    uint2* ry1_t = nullptr;
    uint4* rx2_q = nullptr;
    uint2* rx2_t = nullptr;
    u32*   rx2_r = nullptr;
    uint4* ry2_q = nullptr;
    uint2* ry2_t = nullptr;
    u32*   ry2_r = nullptr;
    u64*   steps = nullptr;

    p384_walk::Jump14_1T view_1t() const { return {rx1_q, rx1_t, ry1_q, ry1_t, steps}; }
    p384_walk::Jump14_2T view_2t() const { return {rx2_q, rx2_t, rx2_r, ry2_q, ry2_t, ry2_r, steps}; }

    void upload(const std::vector<p384_ec_cpu::Pt448>& tbl, const std::vector<u64>* step_sizes = nullptr) {
        free_all();
        K = static_cast<u32>(tbl.size());
        std::vector<uint4> hrx1q(3ull * K), hry1q(3ull * K);
        std::vector<uint2> hrx1t(K), hry1t(K);
        std::vector<uint4> hrx2q(2ull * K), hry2q(2ull * K);
        std::vector<uint2> hrx2t(2ull * K), hry2t(2ull * K);
        std::vector<u32>   hrx2r(2ull * K), hry2r(2ull * K);
        for (u32 s = 0; s < K; ++s) {
            const auto& x = tbl[s].x.v;
            const auto& y = tbl[s].y.v;
            hrx1q[3u * s + 0u] = make_uint4(x[0], x[1], x[2],  x[3]);
            hrx1q[3u * s + 1u] = make_uint4(x[4], x[5], x[6],  x[7]);
            hrx1q[3u * s + 2u] = make_uint4(x[8], x[9], x[10], x[11]);
            hrx1t[s]           = make_uint2(x[12], x[13]);
            hry1q[3u * s + 0u] = make_uint4(y[0], y[1], y[2],  y[3]);
            hry1q[3u * s + 1u] = make_uint4(y[4], y[5], y[6],  y[7]);
            hry1q[3u * s + 2u] = make_uint4(y[8], y[9], y[10], y[11]);
            hry1t[s]           = make_uint2(y[12], y[13]);
            u32 s0 = s << 1, s1 = s0 | 1u;
            hrx2q[s0] = make_uint4(x[0], x[1], x[2],  x[3]);
            hrx2t[s0] = make_uint2(x[4], x[5]);
            hrx2r[s0] = x[6];
            hrx2q[s1] = make_uint4(x[7], x[8], x[9],  x[10]);
            hrx2t[s1] = make_uint2(x[11], x[12]);
            hrx2r[s1] = x[13];
            hry2q[s0] = make_uint4(y[0], y[1], y[2],  y[3]);
            hry2t[s0] = make_uint2(y[4], y[5]);
            hry2r[s0] = y[6];
            hry2q[s1] = make_uint4(y[7], y[8], y[9],  y[10]);
            hry2t[s1] = make_uint2(y[11], y[12]);
            hry2r[s1] = y[13];
        }
        WALK_CUDA_CHECK(cudaMalloc(&rx1_q, hrx1q.size() * sizeof(uint4)));
        WALK_CUDA_CHECK(cudaMalloc(&rx1_t, hrx1t.size() * sizeof(uint2)));
        WALK_CUDA_CHECK(cudaMalloc(&ry1_q, hry1q.size() * sizeof(uint4)));
        WALK_CUDA_CHECK(cudaMalloc(&ry1_t, hry1t.size() * sizeof(uint2)));
        WALK_CUDA_CHECK(cudaMalloc(&rx2_q, hrx2q.size() * sizeof(uint4)));
        WALK_CUDA_CHECK(cudaMalloc(&rx2_t, hrx2t.size() * sizeof(uint2)));
        WALK_CUDA_CHECK(cudaMalloc(&rx2_r, hrx2r.size() * sizeof(u32)));
        WALK_CUDA_CHECK(cudaMalloc(&ry2_q, hry2q.size() * sizeof(uint4)));
        WALK_CUDA_CHECK(cudaMalloc(&ry2_t, hry2t.size() * sizeof(uint2)));
        WALK_CUDA_CHECK(cudaMalloc(&ry2_r, hry2r.size() * sizeof(u32)));
        WALK_CUDA_CHECK(cudaMemcpy(rx1_q, hrx1q.data(), hrx1q.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(rx1_t, hrx1t.data(), hrx1t.size() * sizeof(uint2), cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(ry1_q, hry1q.data(), hry1q.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(ry1_t, hry1t.data(), hry1t.size() * sizeof(uint2), cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(rx2_q, hrx2q.data(), hrx2q.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(rx2_t, hrx2t.data(), hrx2t.size() * sizeof(uint2), cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(rx2_r, hrx2r.data(), hrx2r.size() * sizeof(u32),   cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(ry2_q, hry2q.data(), hry2q.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(ry2_t, hry2t.data(), hry2t.size() * sizeof(uint2), cudaMemcpyHostToDevice));
        WALK_CUDA_CHECK(cudaMemcpy(ry2_r, hry2r.data(), hry2r.size() * sizeof(u32),   cudaMemcpyHostToDevice));
        if (step_sizes && !step_sizes->empty()) {
            WALK_CUDA_CHECK(cudaMalloc(&steps, K * sizeof(u64)));
            WALK_CUDA_CHECK(cudaMemcpy(steps, step_sizes->data(), K * sizeof(u64), cudaMemcpyHostToDevice));
        }
    }

    void free_all() {
        if (rx1_q) cudaFree(rx1_q);
        if (rx1_t) cudaFree(rx1_t);
        if (ry1_q) cudaFree(ry1_q);
        if (ry1_t) cudaFree(ry1_t);
        if (rx2_q) cudaFree(rx2_q);
        if (rx2_t) cudaFree(rx2_t);
        if (rx2_r) cudaFree(rx2_r);
        if (ry2_q) cudaFree(ry2_q);
        if (ry2_t) cudaFree(ry2_t);
        if (ry2_r) cudaFree(ry2_r);
        if (steps) cudaFree(steps);
        rx1_q = ry1_q = rx2_q = ry2_q = nullptr;
        rx1_t = ry1_t = rx2_t = ry2_t = nullptr;
        rx2_r = ry2_r = nullptr;
        steps = nullptr;
    }
    DevJump14() = default;
    DevJump14(const DevJump14&) = delete;
    DevJump14& operator=(const DevJump14&) = delete;
    DevJump14(DevJump14&& o) noexcept
        : K(o.K), rx1_q(o.rx1_q), rx1_t(o.rx1_t), ry1_q(o.ry1_q), ry1_t(o.ry1_t),
          rx2_q(o.rx2_q), rx2_t(o.rx2_t), rx2_r(o.rx2_r), ry2_q(o.ry2_q), ry2_t(o.ry2_t), ry2_r(o.ry2_r), steps(o.steps) {
        o.K = 0; o.rx1_q = o.ry1_q = o.rx2_q = o.ry2_q = nullptr; o.rx1_t = o.ry1_t = o.rx2_t = o.ry2_t = nullptr;
        o.rx2_r = o.ry2_r = nullptr; o.steps = nullptr;
    }
    DevJump14& operator=(DevJump14&& o) noexcept {
        if (this != &o) {
            free_all();
            K = o.K; rx1_q = o.rx1_q; rx1_t = o.rx1_t; ry1_q = o.ry1_q; ry1_t = o.ry1_t;
            rx2_q = o.rx2_q; rx2_t = o.rx2_t; rx2_r = o.rx2_r; ry2_q = o.ry2_q; ry2_t = o.ry2_t; ry2_r = o.ry2_r; steps = o.steps;
            o.K = 0; o.rx1_q = o.ry1_q = o.rx2_q = o.ry2_q = nullptr; o.rx1_t = o.ry1_t = o.rx2_t = o.ry2_t = nullptr;
            o.rx2_r = o.ry2_r = nullptr; o.steps = nullptr;
        }
        return *this;
    }
    ~DevJump14() { free_all(); }
};

// ============================================================================
// DP + Suspect + Counter Device Bundle
// ============================================================================

struct DevRuntime {
    u32 dp_cap = 0;
    u32 suspect_cap = 0;
    p384_walk::DpRecord* d_dp = nullptr;
    u32* d_suspect = nullptr;
    p384_walk::WalkCounters* d_cnt = nullptr;

    void alloc(u32 dp_c, u32 susp_c) {
        free_all();
        dp_cap = dp_c;
        suspect_cap = susp_c;
        WALK_CUDA_CHECK(cudaMalloc(&d_dp, static_cast<size_t>(dp_c) * sizeof(p384_walk::DpRecord)));
        WALK_CUDA_CHECK(cudaMalloc(&d_suspect, static_cast<size_t>(susp_c) * sizeof(u32)));
        WALK_CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(p384_walk::WalkCounters)));
        reset_counters();
    }

    void reset_counters() {
        WALK_CUDA_CHECK(cudaMemset(d_cnt, 0, sizeof(p384_walk::WalkCounters)));
    }

    p384_walk::WalkCounters read_counters() const {
        p384_walk::WalkCounters h{};
        WALK_CUDA_CHECK(cudaMemcpy(&h, d_cnt, sizeof(h), cudaMemcpyDeviceToHost));
        return h;
    }

    std::vector<p384_walk::DpRecord> download_dps(u32 count) const {
        u32 n = (count < dp_cap) ? count : dp_cap;
        std::vector<p384_walk::DpRecord> out(n);
        if (n > 0u) {
            WALK_CUDA_CHECK(cudaMemcpy(out.data(), d_dp, n * sizeof(p384_walk::DpRecord), cudaMemcpyDeviceToHost));
        }
        return out;
    }

    void free_all() {
        if (d_dp) cudaFree(d_dp);
        if (d_suspect) cudaFree(d_suspect);
        if (d_cnt) cudaFree(d_cnt);
        d_dp = nullptr; d_suspect = nullptr; d_cnt = nullptr;
    }
    DevRuntime() = default;
    DevRuntime(const DevRuntime&) = delete;
    DevRuntime& operator=(const DevRuntime&) = delete;
    DevRuntime(DevRuntime&& o) noexcept
        : dp_cap(o.dp_cap), suspect_cap(o.suspect_cap), d_dp(o.d_dp), d_suspect(o.d_suspect), d_cnt(o.d_cnt) {
        o.dp_cap = 0; o.suspect_cap = 0; o.d_dp = nullptr; o.d_suspect = nullptr; o.d_cnt = nullptr;
    }
    DevRuntime& operator=(DevRuntime&& o) noexcept {
        if (this != &o) {
            free_all();
            dp_cap = o.dp_cap; suspect_cap = o.suspect_cap; d_dp = o.d_dp; d_suspect = o.d_suspect; d_cnt = o.d_cnt;
            o.dp_cap = 0; o.suspect_cap = 0; o.d_dp = nullptr; o.d_suspect = nullptr; o.d_cnt = nullptr;
        }
        return *this;
    }
    ~DevRuntime() { free_all(); }
};

// ============================================================================
// Opt-in Shared Memory Helper & Clean Launchers
// ============================================================================

template <typename KernelFn>
inline void ensure_optin_smem(KernelFn fn, size_t smem_bytes) {
    if (smem_bytes > 48u * 1024u) {
        WALK_CUDA_CHECK(cudaFuncSetAttribute(
            reinterpret_cast<const void*>(fn),
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes)));
    }
}

template <typename Traits, int BDIM, int K_INV, int M, int STAGE, int MODE, int MIN_CTA = 1>
inline void launch_walk_1t(
        u32 grid, const typename Traits::Soa& soa, const typename Traits::Jump& jump,
        const p384_walk::WalkParams& wp, cudaStream_t stream = nullptr) {
    constexpr size_t SMEM = p384_walk::walk_smem_bytes<Traits, BDIM, K_INV>();
    auto fn = p384_walk::k_walk_1t_p4<Traits, BDIM, K_INV, M, STAGE, MODE, MIN_CTA>;
    ensure_optin_smem(fn, SMEM);
    fn<<<grid, BDIM, SMEM, stream>>>(soa, jump, wp);
}

template <typename Traits, int BDIM, int K_INV, int M, int STAGE, int MODE, int MIN_CTA = 1>
inline void launch_walk_2t(
        u32 grid, const typename Traits::Soa& soa, const typename Traits::Jump& jump,
        const p384_walk::WalkParams& wp, cudaStream_t stream = nullptr) {
    constexpr size_t SMEM = p384_walk::walk_smem_bytes<Traits, BDIM, K_INV>();
    auto fn = p384_walk::k_walk_2t_p5<Traits, BDIM, K_INV, M, STAGE, MODE, MIN_CTA>;
    ensure_optin_smem(fn, SMEM);
    fn<<<grid, BDIM, SMEM, stream>>>(soa, jump, wp);
}

template <typename Traits1T, typename SoaAny>
inline void launch_confirm_cycles(
        const SoaAny& soa, const typename Traits1T::Jump& jump1t,
        const p384_walk::WalkParams& wp, u32 max_len = 64u, cudaStream_t stream = nullptr) {
    constexpr size_t SMEM = Traits1T::NEEDS_INV_SMEM ? (64u * 8u * 12u * sizeof(u32)) : 0u;
    auto fn = p384_walk::k_confirm_cycles<Traits1T, SoaAny>;
    ensure_optin_smem(fn, SMEM);
    fn<<<1, 64, SMEM, stream>>>(soa, jump1t, wp, max_len);
}

// ============================================================================
// Fast On-Curve Cryptographically Independent Table & Walker Seeding
// Uses 128-bit SplitMix64 scalars + 16-byte comb + batched Montgomery inversion
// (eliminates any arithmetic-progression linear relations among jump points!).
// ============================================================================

inline u64 splitmix64_next(u64& state) {
    u64 z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

inline void seed_scalar128(u64 seed_base, u32 idx, u64& lo, u64& hi) {
    u64 st = (seed_base * 0xbf58476d1ce4e5b9ull) ^
             (static_cast<u64>(idx) * 0x9e3779b97f4a7c15ull + 0x243f6a8885a308d3ull);
    lo = splitmix64_next(st);
    hi = splitmix64_next(st);
    if ((lo | hi) == 0ull) lo = 1ull;
}

inline std::vector<p384_ec_cpu::Pt384> build_p384_points(u32 count, u64 seed_base, bool to_mont) {
    using namespace p384_ec_cpu::p384;
    using namespace p384_cpu::p384;
    std::vector<p384_ec_cpu::Pt384> out(count);
    if (count == 0u) return out;

    // 16-byte comb table: comb[w][v] = (v * 2^(8*w)) * G, w in 0..15, v in 0..255
    std::vector<p384_ec_cpu::Pt384> bases(16);
    bases[0] = generator();
    for (int w = 1; w < 16; ++w) {
        auto cur = bases[w - 1];
        for (int d = 0; d < 8; ++d) cur = pt_add_std(cur, cur);
        bases[w] = cur;
    }
    std::vector<std::vector<p384_ec_cpu::Pt384>> comb(16, std::vector<p384_ec_cpu::Pt384>(256));
    #pragma omp parallel for schedule(static)
    for (int w = 0; w < 16; ++w) {
        comb[w][0] = p384_ec_cpu::Pt384{{}, {}, true};
        comb[w][1] = bases[w];
        for (int v = 2; v < 256; ++v) {
            comb[w][v] = pt_add_std(comb[w][v - 1], bases[w]);
        }
    }

    constexpr u32 B = 256u;
    const u32 n_batches = (count + B - 1u) / B;
    #pragma omp parallel for schedule(static)
    for (int bi = 0; bi < static_cast<int>(n_batches); ++bi) {
        u32 start = static_cast<u32>(bi) * B;
        u32 end = (start + B < count) ? (start + B) : count;
        u32 len = end - start;
        std::vector<u64> slo(len), shi(len);
        std::vector<p384_ec_cpu::Pt384> acc(len, p384_ec_cpu::Pt384{{}, {}, true});
        for (u32 j = 0; j < len; ++j) seed_scalar128(seed_base, start + j, slo[j], shi[j]);

        std::vector<p384_cpu::Fe384> dx(len), pref(len);
        std::vector<uint8_t> mode(len); // 0=skip, 1=batch_add, 2=special
        std::vector<uint8_t> byte_v(len);

        for (int win = 0; win < 16; ++win) {
            p384_cpu::Fe384 prod = ONE_STD;
            bool any_batch = false;
            for (u32 j = 0; j < len; ++j) {
                uint8_t b = (win < 8)
                    ? static_cast<uint8_t>((slo[j] >> (8 * win)) & 0xFFu)
                    : static_cast<uint8_t>((shi[j] >> (8 * (win - 8))) & 0xFFu);
                byte_v[j] = b;
                if (b == 0u) {
                    mode[j] = 0u;
                } else if (acc[j].inf) {
                    acc[j] = comb[win][b];
                    mode[j] = 0u;
                } else if (acc[j].x == comb[win][b].x) {
                    mode[j] = 2u;
                } else {
                    mode[j] = 1u;
                    dx[j] = sub(comb[win][b].x, acc[j].x);
                    pref[j] = prod;
                    prod = mul_solinas(prod, dx[j]);
                    any_batch = true;
                }
            }
            p384_cpu::Fe384 inv_prod = any_batch ? inv_std(prod) : ONE_STD;
            for (u32 j = len; j-- > 0u; ) {
                if (mode[j] == 1u) {
                    const auto& Q = comb[win][byte_v[j]];
                    p384_cpu::Fe384 inv_d = mul_solinas(inv_prod, pref[j]);
                    inv_prod = mul_solinas(inv_prod, dx[j]);
                    p384_cpu::Fe384 lam = mul_solinas(sub(Q.y, acc[j].y), inv_d);
                    p384_cpu::Fe384 x3 = sub(sub(sqr_solinas(lam), acc[j].x), Q.x);
                    p384_cpu::Fe384 y3 = sub(mul_solinas(lam, sub(acc[j].x, x3)), acc[j].y);
                    acc[j] = p384_ec_cpu::Pt384{x3, y3, false};
                } else if (mode[j] == 2u) {
                    acc[j] = pt_add_std(acc[j], comb[win][byte_v[j]]);
                }
            }
        }
        for (u32 j = 0; j < len; ++j) {
            out[start + j] = to_mont ? to_mont_pt(acc[j]) : acc[j];
        }
    }
    return out;
}

inline std::vector<p384_ec_cpu::Pt448> build_ed448_points(u32 count, u64 seed_base, bool to_mont) {
    using namespace p384_ec_cpu::ed448;
    using namespace p384_cpu::ed448;
    std::vector<p384_ec_cpu::Pt448> out(count);
    if (count == 0u) return out;

    std::vector<p384_ec_cpu::Pt448> bases(16);
    bases[0] = generator_sw();
    for (int w = 1; w < 16; ++w) {
        auto cur = bases[w - 1];
        for (int d = 0; d < 8; ++d) cur = pt_add_std(cur, cur);
        bases[w] = cur;
    }
    std::vector<std::vector<p384_ec_cpu::Pt448>> comb(16, std::vector<p384_ec_cpu::Pt448>(256));
    #pragma omp parallel for schedule(static)
    for (int w = 0; w < 16; ++w) {
        comb[w][0] = p384_ec_cpu::Pt448{{}, {}, true};
        comb[w][1] = bases[w];
        for (int v = 2; v < 256; ++v) {
            comb[w][v] = pt_add_std(comb[w][v - 1], bases[w]);
        }
    }

    constexpr u32 B = 256u;
    const u32 n_batches = (count + B - 1u) / B;
    #pragma omp parallel for schedule(static)
    for (int bi = 0; bi < static_cast<int>(n_batches); ++bi) {
        u32 start = static_cast<u32>(bi) * B;
        u32 end = (start + B < count) ? (start + B) : count;
        u32 len = end - start;
        std::vector<u64> slo(len), shi(len);
        std::vector<p384_ec_cpu::Pt448> acc(len, p384_ec_cpu::Pt448{{}, {}, true});
        for (u32 j = 0; j < len; ++j) seed_scalar128(seed_base, start + j, slo[j], shi[j]);

        std::vector<p384_cpu::Fe448> dx(len), pref(len);
        std::vector<uint8_t> mode(len);
        std::vector<uint8_t> byte_v(len);

        for (int win = 0; win < 16; ++win) {
            p384_cpu::Fe448 prod = ONE_STD;
            bool any_batch = false;
            for (u32 j = 0; j < len; ++j) {
                uint8_t b = (win < 8)
                    ? static_cast<uint8_t>((slo[j] >> (8 * win)) & 0xFFu)
                    : static_cast<uint8_t>((shi[j] >> (8 * (win - 8))) & 0xFFu);
                byte_v[j] = b;
                if (b == 0u) {
                    mode[j] = 0u;
                } else if (acc[j].inf) {
                    acc[j] = comb[win][b];
                    mode[j] = 0u;
                } else if (acc[j].x == comb[win][b].x) {
                    mode[j] = 2u;
                } else {
                    mode[j] = 1u;
                    dx[j] = sub(comb[win][b].x, acc[j].x);
                    pref[j] = prod;
                    prod = mul_karatsuba(prod, dx[j]);
                    any_batch = true;
                }
            }
            p384_cpu::Fe448 inv_prod = any_batch ? inv_std(prod) : ONE_STD;
            for (u32 j = len; j-- > 0u; ) {
                if (mode[j] == 1u) {
                    const auto& Q = comb[win][byte_v[j]];
                    p384_cpu::Fe448 inv_d = mul_karatsuba(inv_prod, pref[j]);
                    inv_prod = mul_karatsuba(inv_prod, dx[j]);
                    p384_cpu::Fe448 lam = mul_karatsuba(sub(Q.y, acc[j].y), inv_d);
                    p384_cpu::Fe448 x3 = sub(sub(sqr_karatsuba(lam), acc[j].x), Q.x);
                    p384_cpu::Fe448 y3 = sub(mul_karatsuba(lam, sub(acc[j].x, x3)), acc[j].y);
                    acc[j] = p384_ec_cpu::Pt448{x3, y3, false};
                } else if (mode[j] == 2u) {
                    acc[j] = pt_add_std(acc[j], comb[win][byte_v[j]]);
                }
            }
        }
        for (u32 j = 0; j < len; ++j) {
            out[start + j] = to_mont ? to_mont_pt(acc[j]) : acc[j];
        }
    }
    return out;
}

inline std::vector<p384_ec_cpu::Pt384> build_bls381_points(u32 count, u64 seed_base) {
    using namespace p384_ec_cpu::bls381;
    using namespace p384_cpu::bls381;
    std::vector<p384_ec_cpu::Pt384> out(count);
    if (count == 0u) return out;

    std::vector<p384_ec_cpu::Pt384> bases(16);
    bases[0] = to_mont_pt(generator());
    for (int w = 1; w < 16; ++w) {
        auto cur = bases[w - 1];
        for (int d = 0; d < 8; ++d) cur = pt_add_mont(cur, cur);
        bases[w] = cur;
    }
    std::vector<std::vector<p384_ec_cpu::Pt384>> comb(16, std::vector<p384_ec_cpu::Pt384>(256));
    #pragma omp parallel for schedule(static)
    for (int w = 0; w < 16; ++w) {
        comb[w][0] = p384_ec_cpu::Pt384{{}, {}, true};
        comb[w][1] = bases[w];
        for (int v = 2; v < 256; ++v) {
            comb[w][v] = pt_add_mont(comb[w][v - 1], bases[w]);
        }
    }

    constexpr u32 B = 256u;
    const u32 n_batches = (count + B - 1u) / B;
    #pragma omp parallel for schedule(static)
    for (int bi = 0; bi < static_cast<int>(n_batches); ++bi) {
        u32 start = static_cast<u32>(bi) * B;
        u32 end = (start + B < count) ? (start + B) : count;
        u32 len = end - start;
        std::vector<u64> slo(len), shi(len);
        std::vector<p384_ec_cpu::Pt384> acc(len, p384_ec_cpu::Pt384{{}, {}, true});
        for (u32 j = 0; j < len; ++j) seed_scalar128(seed_base, start + j, slo[j], shi[j]);

        std::vector<p384_cpu::Fe384> dx(len), pref(len);
        std::vector<uint8_t> mode(len);
        std::vector<uint8_t> byte_v(len);

        for (int win = 0; win < 16; ++win) {
            p384_cpu::Fe384 prod = R_MONT;
            bool any_batch = false;
            for (u32 j = 0; j < len; ++j) {
                uint8_t b = (win < 8)
                    ? static_cast<uint8_t>((slo[j] >> (8 * win)) & 0xFFu)
                    : static_cast<uint8_t>((shi[j] >> (8 * (win - 8))) & 0xFFu);
                byte_v[j] = b;
                if (b == 0u) {
                    mode[j] = 0u;
                } else if (acc[j].inf) {
                    acc[j] = comb[win][b];
                    mode[j] = 0u;
                } else if (acc[j].x == comb[win][b].x) {
                    mode[j] = 2u;
                } else {
                    mode[j] = 1u;
                    dx[j] = sub(comb[win][b].x, acc[j].x);
                    pref[j] = prod;
                    prod = mul_cios(prod, dx[j]);
                    any_batch = true;
                }
            }
            p384_cpu::Fe384 inv_prod = any_batch ? inv_mont(prod) : R_MONT;
            for (u32 j = len; j-- > 0u; ) {
                if (mode[j] == 1u) {
                    const auto& Q = comb[win][byte_v[j]];
                    p384_cpu::Fe384 inv_d = mul_cios(inv_prod, pref[j]);
                    inv_prod = mul_cios(inv_prod, dx[j]);
                    p384_cpu::Fe384 lam = mul_cios(sub(Q.y, acc[j].y), inv_d);
                    p384_cpu::Fe384 x3 = sub(sub(sqr_cios(lam), acc[j].x), Q.x);
                    p384_cpu::Fe384 y3 = sub(mul_cios(lam, sub(acc[j].x, x3)), acc[j].y);
                    acc[j] = p384_ec_cpu::Pt384{x3, y3, false};
                } else if (mode[j] == 2u) {
                    acc[j] = pt_add_mont(acc[j], comb[win][byte_v[j]]);
                }
            }
        }
        for (u32 j = 0; j < len; ++j) {
            out[start + j] = acc[j];
        }
    }
    return out;
}

inline std::vector<p384_ec_cpu::Pt384> build_p384_jump_table(u32 K, u64 seed_base, bool to_mont) {
    return build_p384_points(K, seed_base, to_mont);
}

inline std::vector<p384_ec_cpu::Pt448> build_ed448_jump_table(u32 K, u64 seed_base, bool to_mont) {
    return build_ed448_points(K, seed_base, to_mont);
}

inline std::vector<p384_ec_cpu::Pt384> build_bls381_jump_table(u32 K, u64 seed_base) {
    return build_bls381_points(K, seed_base);
}

} // namespace p384_host
