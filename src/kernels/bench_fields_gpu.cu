// Phase 1 Isolated Field Microbenchmarks & Counterbalanced 2x6=12 Evaluation Harness
// Target GPU: NVIDIA Blackwell (sm_120) — runs cleanly on RTX 5090 Laptop (82 SM) and
// RTX PRO 6000 Max-Q (188 SM), plus Ampere (sm_86) and Ada (sm_89).
//
// Evaluates ALL isolated 1T and P5-2T field primitives (`mul`, `sqr`, `inv`) across:
//   - NIST P-384 (12x u32): 1T 128-128-128, 1T Solinas, 1T Generic CIOS, P5-2T 128-128-128
//   - Ed448 Goldilocks (14x u32): 1T 224-224, 1T Karatsuba, 1T Solinas, P5-2T Karatsuba, P5-2T 224-224
//   - BLS12-381 G1 (12x u32): 1T CIOS/SOS, 1T inv w=4 & w=5, P5-2T CIOS/SOS, P5-2T inv w=4 & w=5
//
// Protocol (PLAN_PAPER3.md §2 & §3):
//   - Thermal warm-up burn-in before timing
//   - Pre-registered 2 x 6 = 12 counterbalanced paired permutations per comparison group
//   - Exact two-sided binomial sign test S = sum(I(d_i > 0)) out of 12 + 99% bootstrap CI
//   - Live NVML telemetry (power W, SM clock MHz, GPU temp C) via dlopen("libnvidia-ml.so.1")

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "field/fe_bls381.cuh"
#include "field/fe_ed448.cuh"
#include "field/fe_p384.cuh"

using u32 = uint32_t;
using u64 = uint64_t;

#define CUDA_CHECK(call)                                                                  \
    do {                                                                                  \
        cudaError_t err_ = (call);                                                        \
        if (err_ != cudaSuccess) {                                                        \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,         \
                         __LINE__, cudaGetErrorString(err_));                             \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

// ============================================================================
// Dynamic NVML Telemetry Sampler (no compile-time libnvidia-ml link needed)
// ============================================================================

struct NvmlSample {
    double power_w = 0.0;
    double temp_c = 0.0;
    double sm_clock_mhz = 0.0;
    int samples = 0;
};

class NvmlMonitor {
public:
    NvmlMonitor() {
        lib_ = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
        if (!lib_) lib_ = dlopen("libnvidia-ml.so", RTLD_LAZY);
        if (!lib_) return;

        using InitFn = int (*)();
        using GetDevFn = int (*)(unsigned int, void**);
        auto fn_init = reinterpret_cast<InitFn>(dlsym(lib_, "nvmlInit_v2"));
        auto fn_get  = reinterpret_cast<GetDevFn>(dlsym(lib_, "nvmlDeviceGetHandleByIndex_v2"));
        fn_power_    = reinterpret_cast<PowerFn>(dlsym(lib_, "nvmlDeviceGetPowerUsage"));
        fn_temp_     = reinterpret_cast<TempFn>(dlsym(lib_, "nvmlDeviceGetTemperature"));
        fn_clock_    = reinterpret_cast<ClockFn>(dlsym(lib_, "nvmlDeviceGetClockInfo"));
        fn_shutdown_ = reinterpret_cast<ShutdownFn>(dlsym(lib_, "nvmlShutdown"));

        if (fn_init && fn_get && fn_init() == 0 && fn_get(0, &dev_) == 0) {
            available_ = true;
        }
    }

    ~NvmlMonitor() {
        if (available_ && fn_shutdown_) fn_shutdown_();
        if (lib_) dlclose(lib_);
    }

    bool available() const { return available_; }

    void start_window() {
        if (!available_) return;
        stop_flag_.store(false);
        sum_power_ = 0.0; sum_temp_ = 0.0; sum_clock_ = 0.0; count_ = 0;
        sampler_ = std::thread([this]() {
            while (!stop_flag_.load(std::memory_order_relaxed)) {
                sample_once();
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            sample_once();
        });
    }

    NvmlSample stop_window() {
        NvmlSample out{};
        if (!available_) return out;
        stop_flag_.store(true);
        if (sampler_.joinable()) sampler_.join();
        if (count_ > 0) {
            out.power_w      = sum_power_ / count_;
            out.temp_c       = sum_temp_  / count_;
            out.sm_clock_mhz = sum_clock_ / count_;
            out.samples      = count_;
        }
        return out;
    }

private:
    void sample_once() {
        unsigned int mw = 0, tc = 0, clk = 0;
        bool ok = false;
        if (fn_power_ && fn_power_(dev_, &mw) == 0) { sum_power_ += mw / 1000.0; ok = true; }
        if (fn_temp_  && fn_temp_(dev_, 0, &tc) == 0) { sum_temp_ += tc; ok = true; }
        if (fn_clock_ && fn_clock_(dev_, 1, &clk) == 0) { sum_clock_ += clk; ok = true; } // 1 = NVML_CLOCK_SM
        if (ok) ++count_;
    }

    using PowerFn    = int (*)(void*, unsigned int*);
    using TempFn     = int (*)(void*, int, unsigned int*);
    using ClockFn    = int (*)(void*, int, unsigned int*);
    using ShutdownFn = int (*)();

    void* lib_ = nullptr;
    void* dev_ = nullptr;
    bool available_ = false;
    PowerFn fn_power_ = nullptr;
    TempFn fn_temp_ = nullptr;
    ClockFn fn_clock_ = nullptr;
    ShutdownFn fn_shutdown_ = nullptr;

    std::atomic<bool> stop_flag_{false};
    std::thread sampler_;
    double sum_power_ = 0.0, sum_temp_ = 0.0, sum_clock_ = 0.0;
    int count_ = 0;
};

// ============================================================================
// Isolated Benchmark Kernels (34 distinct kernels for clean ptxas/SASS audit!)
// ============================================================================

// --- NIST P-384 (12x u32) ---

__global__ __launch_bounds__(256, 2)
void k_bench_p384_1t_mont128_mul(
        const p384_field::fe384* __restrict__ in_a,
        const p384_field::fe384* __restrict__ in_b,
        p384_field::fe384* __restrict__ out, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    p384_field::fe384 a = in_a[tid], b = in_b[tid];
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) a = p384_field::fe_p384_mul_mont128(a, b);
    out[tid] = p384_field::fe_p384_csub_p(a);
}

__global__ __launch_bounds__(256, 2)
void k_bench_p384_1t_mont128_sqr(
        const p384_field::fe384* __restrict__ in_a,
        p384_field::fe384* __restrict__ out, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    p384_field::fe384 a = in_a[tid];
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) a = p384_field::fe_p384_sqr_mont128(a);
    out[tid] = p384_field::fe_p384_csub_p(a);
}

__global__ __launch_bounds__(256, 2)
void k_bench_p384_1t_mont128_inv(
        const p384_field::fe384* __restrict__ in_a,
        p384_field::fe384* __restrict__ out, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    p384_field::fe384 a = in_a[tid];
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        a = p384_field::fe_p384_inv_mont128(a);
        a.v0 ^= 1u;
    }
    out[tid] = p384_field::fe_p384_csub_p(a);
}

__global__ __launch_bounds__(256, 2)
void k_bench_p384_1t_solinas_mul(
        const p384_field::fe384* __restrict__ in_a,
        const p384_field::fe384* __restrict__ in_b,
        p384_field::fe384* __restrict__ out, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    p384_field::fe384 a = in_a[tid], b = in_b[tid];
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) a = p384_field::fe_p384_mul_solinas(a, b);
    out[tid] = p384_field::fe_p384_csub_p(a);
}

__global__ __launch_bounds__(256, 2)
void k_bench_p384_1t_solinas_sqr(
        const p384_field::fe384* __restrict__ in_a,
        p384_field::fe384* __restrict__ out, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    p384_field::fe384 a = in_a[tid];
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) a = p384_field::fe_p384_sqr_solinas(a);
    out[tid] = p384_field::fe_p384_csub_p(a);
}

__global__ __launch_bounds__(256, 2)
void k_bench_p384_1t_solinas_inv(
        const p384_field::fe384* __restrict__ in_a,
        p384_field::fe384* __restrict__ out, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    p384_field::fe384 a = in_a[tid];
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        a = p384_field::fe_p384_inv_solinas(a);
        a.v0 ^= 1u;
    }
    out[tid] = p384_field::fe_p384_csub_p(a);
}

__global__ __launch_bounds__(256, 2)
void k_bench_p384_1t_cios_mul(
        const p384_field::fe384* __restrict__ in_a,
        const p384_field::fe384* __restrict__ in_b,
        p384_field::fe384* __restrict__ out, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    p384_field::fe384 a = in_a[tid], b = in_b[tid];
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) a = p384_field::fe_p384_mul_cios(a, b);
    out[tid] = p384_field::fe_p384_csub_p(a);
}

__global__ __launch_bounds__(256, 2)
void k_bench_p384_1t_cios_sqr(
        const p384_field::fe384* __restrict__ in_a,
        p384_field::fe384* __restrict__ out, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    p384_field::fe384 a = in_a[tid];
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) a = p384_field::fe_p384_sqr_cios(a);
    out[tid] = p384_field::fe_p384_csub_p(a);
}

__global__ __launch_bounds__(256, 2)
void k_bench_p384_1t_cios_inv(
        const p384_field::fe384* __restrict__ in_a,
        p384_field::fe384* __restrict__ out, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    p384_field::fe384 a = in_a[tid];
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        a = p384_field::fe_p384_inv_cios(a);
        a.v0 ^= 1u;
    }
    out[tid] = p384_field::fe_p384_csub_p(a);
}

__global__ __launch_bounds__(256, 2)
void k_bench_p384_2t_mont128_mul(
        const p384_field::fe384* __restrict__ in_a,
        const p384_field::fe384* __restrict__ in_b,
        p384_field::fe384* __restrict__ out, int iters) {
    using namespace p384_field;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = tid >> 1;
    u32 hi = threadIdx.x & 1u;
    const u32* ap = reinterpret_cast<const u32*>(in_a + idx) + (hi ? 6 : 0);
    const u32* bp = reinterpret_cast<const u32*>(in_b + idx) + (hi ? 6 : 0);
    fe384_half a{ap[0], ap[1], ap[2], ap[3], ap[4], ap[5]};
    fe384_half b{bp[0], bp[1], bp[2], bp[3], bp[4], bp[5]};
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) a = fe_p384_2t_mul_mont128(a, b, hi);
    a = fe_p384_2t_csub_p(a, hi);
    u32* op = reinterpret_cast<u32*>(out + idx) + (hi ? 6 : 0);
    op[0]=a.v0; op[1]=a.v1; op[2]=a.v2; op[3]=a.v3; op[4]=a.v4; op[5]=a.v5;
}

__global__ __launch_bounds__(256, 2)
void k_bench_p384_2t_mont128_sqr(
        const p384_field::fe384* __restrict__ in_a,
        p384_field::fe384* __restrict__ out, int iters) {
    using namespace p384_field;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = tid >> 1;
    u32 hi = threadIdx.x & 1u;
    const u32* ap = reinterpret_cast<const u32*>(in_a + idx) + (hi ? 6 : 0);
    fe384_half a{ap[0], ap[1], ap[2], ap[3], ap[4], ap[5]};
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) a = fe_p384_2t_sqr_mont128(a, hi);
    a = fe_p384_2t_csub_p(a, hi);
    u32* op = reinterpret_cast<u32*>(out + idx) + (hi ? 6 : 0);
    op[0]=a.v0; op[1]=a.v1; op[2]=a.v2; op[3]=a.v3; op[4]=a.v4; op[5]=a.v5;
}

__global__ __launch_bounds__(256, 2)
void k_bench_p384_2t_mont128_inv(
        const p384_field::fe384* __restrict__ in_a,
        p384_field::fe384* __restrict__ out, int iters) {
    using namespace p384_field;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = tid >> 1;
    u32 hi = threadIdx.x & 1u;
    const u32* ap = reinterpret_cast<const u32*>(in_a + idx) + (hi ? 6 : 0);
    fe384_half a{ap[0], ap[1], ap[2], ap[3], ap[4], ap[5]};
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        a = fe_p384_2t_inv_mont128(a, hi);
        if (!hi) a.v0 ^= 1u;
    }
    a = fe_p384_2t_csub_p(a, hi);
    u32* op = reinterpret_cast<u32*>(out + idx) + (hi ? 6 : 0);
    op[0]=a.v0; op[1]=a.v1; op[2]=a.v2; op[3]=a.v3; op[4]=a.v4; op[5]=a.v5;
}

// --- Ed448 Goldilocks (14x u32) ---

__global__ __launch_bounds__(256, 2)
void k_bench_ed448_1t_mont224_mul(
        const ed448_field::fe448* __restrict__ in_a,
        const ed448_field::fe448* __restrict__ in_b,
        ed448_field::fe448* __restrict__ out, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    ed448_field::fe448 a = in_a[tid], b = in_b[tid];
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) a = ed448_field::fe_ed448_mul_mont224(a, b);
    out[tid] = ed448_field::fe_ed448_csub_p(a);
}

__global__ __launch_bounds__(256, 2)
void k_bench_ed448_1t_mont224_sqr(
        const ed448_field::fe448* __restrict__ in_a,
        ed448_field::fe448* __restrict__ out, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    ed448_field::fe448 a = in_a[tid];
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) a = ed448_field::fe_ed448_sqr_mont224(a);
    out[tid] = ed448_field::fe_ed448_csub_p(a);
}

__global__ __launch_bounds__(256, 2)
void k_bench_ed448_1t_mont224_inv(
        const ed448_field::fe448* __restrict__ in_a,
        ed448_field::fe448* __restrict__ out, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    ed448_field::fe448 a = in_a[tid];
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        a = ed448_field::fe_ed448_inv_mont224(a);
        a.v0 ^= 1u;
    }
    out[tid] = ed448_field::fe_ed448_csub_p(a);
}

__global__ __launch_bounds__(256, 2)
void k_bench_ed448_1t_kar_mul(
        const ed448_field::fe448* __restrict__ in_a,
        const ed448_field::fe448* __restrict__ in_b,
        ed448_field::fe448* __restrict__ out, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    ed448_field::fe448 a = in_a[tid], b = in_b[tid];
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) a = ed448_field::fe_ed448_mul_karatsuba(a, b);
    out[tid] = ed448_field::fe_ed448_csub_p(a);
}

__global__ __launch_bounds__(256, 2)
void k_bench_ed448_1t_kar_sqr(
        const ed448_field::fe448* __restrict__ in_a,
        ed448_field::fe448* __restrict__ out, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    ed448_field::fe448 a = in_a[tid];
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) a = ed448_field::fe_ed448_sqr_karatsuba(a);
    out[tid] = ed448_field::fe_ed448_csub_p(a);
}

__global__ __launch_bounds__(256, 2)
void k_bench_ed448_1t_kar_inv(
        const ed448_field::fe448* __restrict__ in_a,
        ed448_field::fe448* __restrict__ out, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    ed448_field::fe448 a = in_a[tid];
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        a = ed448_field::fe_ed448_inv_karatsuba(a);
        a.v0 ^= 1u;
    }
    out[tid] = ed448_field::fe_ed448_csub_p(a);
}

__global__ __launch_bounds__(256, 2)
void k_bench_ed448_1t_solinas_mul(
        const ed448_field::fe448* __restrict__ in_a,
        const ed448_field::fe448* __restrict__ in_b,
        ed448_field::fe448* __restrict__ out, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    ed448_field::fe448 a = in_a[tid], b = in_b[tid];
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) a = ed448_field::fe_ed448_mul_solinas(a, b);
    out[tid] = ed448_field::fe_ed448_csub_p(a);
}

__global__ __launch_bounds__(256, 2)
void k_bench_ed448_1t_solinas_sqr(
        const ed448_field::fe448* __restrict__ in_a,
        ed448_field::fe448* __restrict__ out, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    ed448_field::fe448 a = in_a[tid];
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) a = ed448_field::fe_ed448_sqr_solinas(a);
    out[tid] = ed448_field::fe_ed448_csub_p(a);
}

__global__ __launch_bounds__(256, 2)
void k_bench_ed448_2t_kar_mul(
        const ed448_field::fe448* __restrict__ in_a,
        const ed448_field::fe448* __restrict__ in_b,
        ed448_field::fe448* __restrict__ out, int iters) {
    using namespace ed448_field;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = tid >> 1;
    u32 hi = threadIdx.x & 1u;
    const u32* ap = reinterpret_cast<const u32*>(in_a + idx) + (hi ? 7 : 0);
    const u32* bp = reinterpret_cast<const u32*>(in_b + idx) + (hi ? 7 : 0);
    fe448_half a{ap[0], ap[1], ap[2], ap[3], ap[4], ap[5], ap[6]};
    fe448_half b{bp[0], bp[1], bp[2], bp[3], bp[4], bp[5], bp[6]};
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) a = fe_ed448_2t_mul_kar(a, b, hi);
    a = fe_ed448_2t_csub_p(a, hi);
    u32* op = reinterpret_cast<u32*>(out + idx) + (hi ? 7 : 0);
    op[0]=a.v0; op[1]=a.v1; op[2]=a.v2; op[3]=a.v3; op[4]=a.v4; op[5]=a.v5; op[6]=a.v6;
}

__global__ __launch_bounds__(256, 2)
void k_bench_ed448_2t_kar_sqr(
        const ed448_field::fe448* __restrict__ in_a,
        ed448_field::fe448* __restrict__ out, int iters) {
    using namespace ed448_field;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = tid >> 1;
    u32 hi = threadIdx.x & 1u;
    const u32* ap = reinterpret_cast<const u32*>(in_a + idx) + (hi ? 7 : 0);
    fe448_half a{ap[0], ap[1], ap[2], ap[3], ap[4], ap[5], ap[6]};
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) a = fe_ed448_2t_sqr_kar(a, hi);
    a = fe_ed448_2t_csub_p(a, hi);
    u32* op = reinterpret_cast<u32*>(out + idx) + (hi ? 7 : 0);
    op[0]=a.v0; op[1]=a.v1; op[2]=a.v2; op[3]=a.v3; op[4]=a.v4; op[5]=a.v5; op[6]=a.v6;
}

__global__ __launch_bounds__(256, 2)
void k_bench_ed448_2t_kar_inv(
        const ed448_field::fe448* __restrict__ in_a,
        ed448_field::fe448* __restrict__ out, int iters) {
    using namespace ed448_field;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = tid >> 1;
    u32 hi = threadIdx.x & 1u;
    const u32* ap = reinterpret_cast<const u32*>(in_a + idx) + (hi ? 7 : 0);
    fe448_half a{ap[0], ap[1], ap[2], ap[3], ap[4], ap[5], ap[6]};
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        a = fe_ed448_2t_inv_kar(a, hi);
        if (!hi) a.v0 ^= 1u;
    }
    a = fe_ed448_2t_csub_p(a, hi);
    u32* op = reinterpret_cast<u32*>(out + idx) + (hi ? 7 : 0);
    op[0]=a.v0; op[1]=a.v1; op[2]=a.v2; op[3]=a.v3; op[4]=a.v4; op[5]=a.v5; op[6]=a.v6;
}

__global__ __launch_bounds__(256, 2)
void k_bench_ed448_2t_mont224_mul(
        const ed448_field::fe448* __restrict__ in_a,
        const ed448_field::fe448* __restrict__ in_b,
        ed448_field::fe448* __restrict__ out, int iters) {
    using namespace ed448_field;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = tid >> 1;
    u32 hi = threadIdx.x & 1u;
    const u32* ap = reinterpret_cast<const u32*>(in_a + idx) + (hi ? 7 : 0);
    const u32* bp = reinterpret_cast<const u32*>(in_b + idx) + (hi ? 7 : 0);
    fe448_half a{ap[0], ap[1], ap[2], ap[3], ap[4], ap[5], ap[6]};
    fe448_half b{bp[0], bp[1], bp[2], bp[3], bp[4], bp[5], bp[6]};
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) a = fe_ed448_2t_mul_mont224(a, b, hi);
    a = fe_ed448_2t_csub_p(a, hi);
    u32* op = reinterpret_cast<u32*>(out + idx) + (hi ? 7 : 0);
    op[0]=a.v0; op[1]=a.v1; op[2]=a.v2; op[3]=a.v3; op[4]=a.v4; op[5]=a.v5; op[6]=a.v6;
}

__global__ __launch_bounds__(256, 2)
void k_bench_ed448_2t_mont224_sqr(
        const ed448_field::fe448* __restrict__ in_a,
        ed448_field::fe448* __restrict__ out, int iters) {
    using namespace ed448_field;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = tid >> 1;
    u32 hi = threadIdx.x & 1u;
    const u32* ap = reinterpret_cast<const u32*>(in_a + idx) + (hi ? 7 : 0);
    fe448_half a{ap[0], ap[1], ap[2], ap[3], ap[4], ap[5], ap[6]};
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) a = fe_ed448_2t_sqr_mont224(a, hi);
    a = fe_ed448_2t_csub_p(a, hi);
    u32* op = reinterpret_cast<u32*>(out + idx) + (hi ? 7 : 0);
    op[0]=a.v0; op[1]=a.v1; op[2]=a.v2; op[3]=a.v3; op[4]=a.v4; op[5]=a.v5; op[6]=a.v6;
}

__global__ __launch_bounds__(256, 2)
void k_bench_ed448_2t_mont224_inv(
        const ed448_field::fe448* __restrict__ in_a,
        ed448_field::fe448* __restrict__ out, int iters) {
    using namespace ed448_field;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = tid >> 1;
    u32 hi = threadIdx.x & 1u;
    const u32* ap = reinterpret_cast<const u32*>(in_a + idx) + (hi ? 7 : 0);
    fe448_half a{ap[0], ap[1], ap[2], ap[3], ap[4], ap[5], ap[6]};
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        a = fe_ed448_2t_inv_mont224(a, hi);
        if (!hi) a.v0 ^= 1u;
    }
    a = fe_ed448_2t_csub_p(a, hi);
    u32* op = reinterpret_cast<u32*>(out + idx) + (hi ? 7 : 0);
    op[0]=a.v0; op[1]=a.v1; op[2]=a.v2; op[3]=a.v3; op[4]=a.v4; op[5]=a.v5; op[6]=a.v6;
}

// --- BLS12-381 G1 (12x u32) ---

__global__ __launch_bounds__(256, 2)
void k_bench_bls381_1t_cios_mul(
        const bls381_field::fe381* __restrict__ in_a,
        const bls381_field::fe381* __restrict__ in_b,
        bls381_field::fe381* __restrict__ out, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    bls381_field::fe381 a = in_a[tid], b = in_b[tid];
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) a = bls381_field::fe_bls381_mul(a, b);
    out[tid] = a;
}

__global__ __launch_bounds__(256, 2)
void k_bench_bls381_1t_sos_sqr(
        const bls381_field::fe381* __restrict__ in_a,
        bls381_field::fe381* __restrict__ out, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    bls381_field::fe381 a = in_a[tid];
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) a = bls381_field::fe_bls381_sqr(a);
    out[tid] = a;
}

__global__ __launch_bounds__(128, 2)
void k_bench_bls381_1t_inv_w4(
        const bls381_field::fe381* __restrict__ in_a,
        bls381_field::fe381* __restrict__ out, int iters) {
    extern __shared__ u32 smem[];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    bls381_field::fe381 a = in_a[tid];
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        a = bls381_field::fe_bls381_inv_smem<4>(a, smem, threadIdx.x, blockDim.x);
        a.v0 ^= 1u;
    }
    out[tid] = a;
}

__global__ __launch_bounds__(128, 1)
void k_bench_bls381_1t_inv_w5(
        const bls381_field::fe381* __restrict__ in_a,
        bls381_field::fe381* __restrict__ out, int iters) {
    extern __shared__ u32 smem[];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    bls381_field::fe381 a = in_a[tid];
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        a = bls381_field::fe_bls381_inv_smem<5>(a, smem, threadIdx.x, blockDim.x);
        a.v0 ^= 1u;
    }
    out[tid] = a;
}

__global__ __launch_bounds__(256, 2)
void k_bench_bls381_2t_cios_mul(
        const bls381_field::fe381* __restrict__ in_a,
        const bls381_field::fe381* __restrict__ in_b,
        bls381_field::fe381* __restrict__ out, int iters) {
    using namespace bls381_field;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = tid >> 1;
    u32 hi = threadIdx.x & 1u;
    const u32* ap = reinterpret_cast<const u32*>(in_a + idx) + (hi ? 6 : 0);
    const u32* bp = reinterpret_cast<const u32*>(in_b + idx) + (hi ? 6 : 0);
    fe381_half a{ap[0], ap[1], ap[2], ap[3], ap[4], ap[5]};
    fe381_half b{bp[0], bp[1], bp[2], bp[3], bp[4], bp[5]};
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) a = fe_bls381_2t_mul(a, b, hi);
    u32* op = reinterpret_cast<u32*>(out + idx) + (hi ? 6 : 0);
    op[0]=a.v0; op[1]=a.v1; op[2]=a.v2; op[3]=a.v3; op[4]=a.v4; op[5]=a.v5;
}

__global__ __launch_bounds__(256, 2)
void k_bench_bls381_2t_sos_sqr(
        const bls381_field::fe381* __restrict__ in_a,
        bls381_field::fe381* __restrict__ out, int iters) {
    using namespace bls381_field;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = tid >> 1;
    u32 hi = threadIdx.x & 1u;
    const u32* ap = reinterpret_cast<const u32*>(in_a + idx) + (hi ? 6 : 0);
    fe381_half a{ap[0], ap[1], ap[2], ap[3], ap[4], ap[5]};
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) a = fe_bls381_2t_sqr(a, hi);
    u32* op = reinterpret_cast<u32*>(out + idx) + (hi ? 6 : 0);
    op[0]=a.v0; op[1]=a.v1; op[2]=a.v2; op[3]=a.v3; op[4]=a.v4; op[5]=a.v5;
}

__global__ __launch_bounds__(256, 2)
void k_bench_bls381_2t_inv_w4(
        const bls381_field::fe381* __restrict__ in_a,
        bls381_field::fe381* __restrict__ out, int iters) {
    extern __shared__ u32 smem[];
    using namespace bls381_field;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = tid >> 1;
    u32 hi = threadIdx.x & 1u;
    const u32* ap = reinterpret_cast<const u32*>(in_a + idx) + (hi ? 6 : 0);
    fe381_half a{ap[0], ap[1], ap[2], ap[3], ap[4], ap[5]};
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        a = fe_bls381_2t_inv_smem<4>(a, smem, threadIdx.x, blockDim.x, hi);
        if (!hi) a.v0 ^= 1u;
    }
    u32* op = reinterpret_cast<u32*>(out + idx) + (hi ? 6 : 0);
    op[0]=a.v0; op[1]=a.v1; op[2]=a.v2; op[3]=a.v3; op[4]=a.v4; op[5]=a.v5;
}

__global__ __launch_bounds__(256, 1)
void k_bench_bls381_2t_inv_w5(
        const bls381_field::fe381* __restrict__ in_a,
        bls381_field::fe381* __restrict__ out, int iters) {
    extern __shared__ u32 smem[];
    using namespace bls381_field;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = tid >> 1;
    u32 hi = threadIdx.x & 1u;
    const u32* ap = reinterpret_cast<const u32*>(in_a + idx) + (hi ? 6 : 0);
    fe381_half a{ap[0], ap[1], ap[2], ap[3], ap[4], ap[5]};
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        a = fe_bls381_2t_inv_smem<5>(a, smem, threadIdx.x, blockDim.x, hi);
        if (!hi) a.v0 ^= 1u;
    }
    u32* op = reinterpret_cast<u32*>(out + idx) + (hi ? 6 : 0);
    op[0]=a.v0; op[1]=a.v1; op[2]=a.v2; op[3]=a.v3; op[4]=a.v4; op[5]=a.v5;
}

// ============================================================================
// Statistical Helpers: Median, IQR, CV%, Exact Binomial Sign Test & 99% Boot CI
// ============================================================================

struct SummaryStats {
    double median = 0.0;
    double mean   = 0.0;
    double iqr    = 0.0;
    double cv_pct = 0.0;
    double min_v  = 0.0;
    double max_v  = 0.0;
};

static SummaryStats compute_stats(const std::vector<double>& vals) {
    SummaryStats s{};
    if (vals.empty()) return s;
    std::vector<double> sorted = vals;
    std::sort(sorted.begin(), sorted.end());
    const size_t n = sorted.size();
    s.min_v = sorted.front();
    s.max_v = sorted.back();
    s.median = (n % 2 == 1) ? sorted[n / 2] : 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
    auto pct = [&](double p) {
        double idx = p * (n - 1);
        size_t lo = static_cast<size_t>(std::floor(idx));
        size_t hi = static_cast<size_t>(std::ceil(idx));
        return sorted[lo] + (idx - lo) * (sorted[hi] - sorted[lo]);
    };
    s.iqr = pct(0.75) - pct(0.25);
    double sum = std::accumulate(vals.begin(), vals.end(), 0.0);
    s.mean = sum / n;
    double var = 0.0;
    for (double v : vals) var += (v - s.mean) * (v - s.mean);
    double sd = (n > 1) ? std::sqrt(var / (n - 1)) : 0.0;
    s.cv_pct = (s.mean > 0.0) ? (100.0 * sd / s.mean) : 0.0;
    return s;
}

static double exact_two_sided_binomial_p(int s_wins, int n) {
    // Exact two-sided binomial p-value for S = sum(I(d_i > 0)) under H0: p = 0.5
    auto nCr = [](int N, int K) -> double {
        if (K < 0 || K > N) return 0.0;
        double r = 1.0;
        for (int i = 1; i <= K; ++i) r = r * (N - i + 1) / i;
        return r;
    };
    int k_tail = std::min(s_wins, n - s_wins);
    double tail = 0.0;
    for (int k = 0; k <= k_tail; ++k) tail += nCr(n, k);
    double p = 2.0 * tail / std::pow(2.0, n);
    return std::min(1.0, p);
}

struct PairComparison {
    std::string name;
    std::string prop_id;
    std::string ctrl_id;
    double median_delta_pct = 0.0;
    double mean_delta_pct = 0.0;
    int sign_wins = 0;
    int n_trials = 0;
    double sign_p_two_sided = 1.0;
    double ci99_lo_pct = 0.0;
    double ci99_hi_pct = 0.0;
};

static PairComparison compare_paired(
        const std::string& name,
        const std::string& prop_id, const std::vector<double>& prop,
        const std::string& ctrl_id, const std::vector<double>& ctrl,
        std::mt19937_64& boot_rng) {
    PairComparison pc{};
    pc.name = name;
    pc.prop_id = prop_id;
    pc.ctrl_id = ctrl_id;
    const int n = static_cast<int>(std::min(prop.size(), ctrl.size()));
    pc.n_trials = n;

    std::vector<double> rel_pcts;
    rel_pcts.reserve(n);
    int wins = 0;
    for (int i = 0; i < n; ++i) {
        double d = prop[i] - ctrl[i];
        if (d > 0.0) ++wins;
        rel_pcts.push_back(100.0 * d / ctrl[i]);
    }
    pc.sign_wins = wins;
    pc.sign_p_two_sided = exact_two_sided_binomial_p(wins, n);

    SummaryStats ps = compute_stats(prop);
    SummaryStats cs = compute_stats(ctrl);
    pc.median_delta_pct = 100.0 * (ps.median - cs.median) / cs.median;
    pc.mean_delta_pct   = 100.0 * (ps.mean   - cs.mean)   / cs.mean;

    // 99% bootstrap CI on mean paired relative percentage delta (20,000 resamples)
    constexpr int B = 20000;
    std::vector<double> boot_means(B);
    std::uniform_int_distribution<int> dist(0, n - 1);
    for (int b = 0; b < B; ++b) {
        double acc = 0.0;
        for (int i = 0; i < n; ++i) acc += rel_pcts[dist(boot_rng)];
        boot_means[b] = acc / n;
    }
    std::sort(boot_means.begin(), boot_means.end());
    pc.ci99_lo_pct = boot_means[static_cast<size_t>(0.005 * B)];
    pc.ci99_hi_pct = boot_means[static_cast<size_t>(0.995 * B)];
    return pc;
}

// ============================================================================
// Benchmark Harness Structures
// ============================================================================

struct TrialRecord {
    int trial_idx = 0;
    int order_pos = 0;
    double elapsed_ms = 0.0;
    double throughput = 0.0; // G op/s for mul/sqr, M inv/s for inv
    NvmlSample nvml{};
};

struct VariantResult {
    std::string id;
    std::string curve;
    std::string op;
    std::string unit;
    int threads_per_elem = 1;
    int blocks = 0;
    int tpb = 0;
    size_t smem_bytes = 0;
    int iters = 0;
    double total_ops_per_trial = 0.0;
    std::vector<TrialRecord> trials;
    SummaryStats stats{};
    double power_w_median = 0.0;
    double temp_c_median = 0.0;
    double sm_clock_mhz_median = 0.0;
    double efficiency_per_w = 0.0;
};

struct VariantRunner {
    VariantResult res;
    std::function<void()> launch;
};

static double run_timed_launch(const std::function<void()>& fn, NvmlMonitor& nvml, NvmlSample& sample) {
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaDeviceSynchronize());
    nvml.start_window();
    CUDA_CHECK(cudaEventRecord(ev0));
    fn();
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    sample = nvml.stop_window();
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return static_cast<double>(ms);
}

// Counterbalanced 2 x 6 = 12 ordering generator for K variants:
// Every variant appears in early, middle, and late positions symmetrically across the 12 trials.
static std::vector<std::vector<int>> make_balanced_12_orders(int k) {
    std::vector<std::vector<int>> orders;
    if (k == 2) {
        // 6 AB + 6 BA interleaved symmetrically
        for (int r = 0; r < 6; ++r) {
            orders.push_back({0, 1});
            orders.push_back({1, 0});
        }
    } else if (k == 3) {
        // Exact 2 x 6 = 12 full S_3 permutations {ABC, BCA, CAB, ACB, BAC, CBA} x 2
        const int p[6][3] = {
            {0, 1, 2}, {1, 2, 0}, {2, 0, 1},
            {0, 2, 1}, {1, 0, 2}, {2, 1, 0}
        };
        for (int blk = 0; blk < 2; ++blk) {
            for (int r = 0; r < 6; ++r) orders.push_back({p[r][0], p[r][1], p[r][2]});
        }
    } else {
        // Cyclic + reversed-cyclic balanced Latin schedule over 12 trials (exact position balance)
        for (int t = 0; t < 12; ++t) {
            std::vector<int> ord(k);
            int shift = (t / 2) % k;
            bool rev = (t % 2) == 1;
            for (int j = 0; j < k; ++j) {
                int idx = rev ? ((k - 1 - j + shift) % k) : ((j + shift) % k);
                ord[j] = idx;
            }
            orders.push_back(std::move(ord));
        }
    }
    return orders;
}

static void run_group_12_trials(
        const std::string& group_label,
        std::vector<VariantRunner>& runners,
        NvmlMonitor& nvml) {
    const int k = static_cast<int>(runners.size());
    auto orders = make_balanced_12_orders(k);

    // Quick 1-launch warmup of each kernel in the group
    for (auto& r : runners) {
        r.launch();
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::printf("\n=== Group: %s (%d variants x 12 balanced trials) ===\n", group_label.c_str(), k);
    for (int t = 0; t < 12; ++t) {
        for (int pos = 0; pos < k; ++pos) {
            int vid = orders[t][pos];
            auto& r = runners[vid];
            NvmlSample sample{};
            double ms = run_timed_launch(r.launch, nvml, sample);
            double scale = (r.res.unit == "G op/s") ? 1e6 : 1e3; // ops / (ms * 1e6) = G op/s; ops / (ms * 1e3) = M inv/s
            double thr = r.res.total_ops_per_trial / (ms * scale);
            r.res.trials.push_back(TrialRecord{t, pos, ms, thr, sample});
        }
    }

    for (auto& r : runners) {
        std::vector<double> thrs, pwrs, temps, clks;
        for (const auto& tr : r.res.trials) {
            thrs.push_back(tr.throughput);
            if (tr.nvml.samples > 0) {
                pwrs.push_back(tr.nvml.power_w);
                temps.push_back(tr.nvml.temp_c);
                clks.push_back(tr.nvml.sm_clock_mhz);
            }
        }
        r.res.stats = compute_stats(thrs);
        if (!pwrs.empty()) {
            r.res.power_w_median      = compute_stats(pwrs).median;
            r.res.temp_c_median       = compute_stats(temps).median;
            r.res.sm_clock_mhz_median = compute_stats(clks).median;
            if (r.res.power_w_median > 0.0) {
                double mops = (r.res.unit == "G op/s") ? (r.res.stats.median * 1000.0) : r.res.stats.median;
                r.res.efficiency_per_w = mops / r.res.power_w_median;
            }
        }
        std::printf("  %-26s : med=%7.4f %s (IQR=%6.4f, CV=%4.2f%%) | P=%5.1f W, T=%4.1f C, clk=%4.0f MHz\n",
                    r.res.id.c_str(), r.res.stats.median, r.res.unit.c_str(),
                    r.res.stats.iqr, r.res.stats.cv_pct,
                    r.res.power_w_median, r.res.temp_c_median, r.res.sm_clock_mhz_median);
    }
}

static std::string json_escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out;
}

int main(int argc, char** argv) {
    std::string out_json;
    int warmup_sec = 2;
    int iter_scale = 1; // >1 for longer trials if desired
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_json = argv[++i];
        } else if (std::strcmp(argv[i], "--warmup-sec") == 0 && i + 1 < argc) {
            warmup_sec = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--iter-scale") == 0 && i + 1 < argc) {
            iter_scale = std::max(1, std::atoi(argv[++i]));
        } else {
            std::fprintf(stderr, "Usage: %s [--out path.json] [--warmup-sec N] [--iter-scale N]\n", argv[0]);
            return 2;
        }
    }

    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (dev_count <= 0) {
        std::fprintf(stderr, "No CUDA GPU available.\n");
        return 1;
    }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int num_sms = prop.multiProcessorCount;
    int runtime_ver = 0, driver_ver = 0;
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime_ver));
    CUDA_CHECK(cudaDriverGetVersion(&driver_ver));

    NvmlMonitor nvml;
    std::printf("Benchmark GPU: %s (sm_%d%d, %d SMs, %.2f GiB) | CUDA runtime=%d driver=%d | NVML=%s\n",
                prop.name, prop.major, prop.minor, num_sms,
                prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
                runtime_ver, driver_ver, nvml.available() ? "ACTIVE" : "UNAVAILABLE");

    // Configure dynamic opt-in SMEM for BLS12-381 windowed inversion kernels
    constexpr int TPB_STD = 256;
    constexpr int TPB_BLS_1T = 128;
    constexpr int TPB_BLS_2T = 256;
    constexpr size_t SMEM_BLS_1T_W4 = TPB_BLS_1T * 8  * 12 * sizeof(u32); // 49,152 B
    constexpr size_t SMEM_BLS_1T_W5 = TPB_BLS_1T * 16 * 12 * sizeof(u32); // 98,304 B
    constexpr size_t SMEM_BLS_2T_W4 = TPB_BLS_2T * 8  * 6  * sizeof(u32); // 49,152 B
    constexpr size_t SMEM_BLS_2T_W5 = TPB_BLS_2T * 16 * 6  * sizeof(u32); // 98,304 B

    CUDA_CHECK(cudaFuncSetAttribute(k_bench_bls381_1t_inv_w4, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BLS_1T_W4));
    CUDA_CHECK(cudaFuncSetAttribute(k_bench_bls381_1t_inv_w5, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BLS_1T_W5));
    CUDA_CHECK(cudaFuncSetAttribute(k_bench_bls381_2t_inv_w4, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BLS_2T_W4));
    CUDA_CHECK(cudaFuncSetAttribute(k_bench_bls381_2t_inv_w5, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BLS_2T_W5));

    // Allocate device arrays sized for 8 blocks/SM * 256 threads/block
    const int blocks_256 = num_sms * 8;
    const int blocks_128 = num_sms * 16;
    const size_t n_elems = static_cast<size_t>(blocks_256) * TPB_STD;

    std::mt19937_64 rng(20261215ull);
    std::vector<p384_field::fe384> h_p384_a(n_elems), h_p384_b(n_elems);
    std::vector<ed448_field::fe448> h_ed_a(n_elems), h_ed_b(n_elems);
    std::vector<bls381_field::fe381> h_bls_a(n_elems), h_bls_b(n_elems);
    auto r32 = [&]() { return static_cast<u32>(rng()); };
    for (size_t i = 0; i < n_elems; ++i) {
        h_p384_a[i] = {r32() | 1u, r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32()};
        h_p384_b[i] = {r32() | 1u, r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32()};
        h_ed_a[i]   = {r32() | 1u, r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32()};
        h_ed_b[i]   = {r32() | 1u, r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32()};
        // BLS12-381 canonical inputs (< p_381): mask top limb to < 0x1A000000
        h_bls_a[i]  = {r32() | 1u, r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32() & 0x0FFFFFFFu};
        h_bls_b[i]  = {r32() | 1u, r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32(), r32() & 0x0FFFFFFFu};
    }

    p384_field::fe384 *d_p384_a, *d_p384_b, *d_p384_o;
    ed448_field::fe448 *d_ed_a, *d_ed_b, *d_ed_o;
    bls381_field::fe381 *d_bls_a, *d_bls_b, *d_bls_o;
    CUDA_CHECK(cudaMalloc(&d_p384_a, n_elems * sizeof(p384_field::fe384)));
    CUDA_CHECK(cudaMalloc(&d_p384_b, n_elems * sizeof(p384_field::fe384)));
    CUDA_CHECK(cudaMalloc(&d_p384_o, n_elems * sizeof(p384_field::fe384)));
    CUDA_CHECK(cudaMalloc(&d_ed_a,   n_elems * sizeof(ed448_field::fe448)));
    CUDA_CHECK(cudaMalloc(&d_ed_b,   n_elems * sizeof(ed448_field::fe448)));
    CUDA_CHECK(cudaMalloc(&d_ed_o,   n_elems * sizeof(ed448_field::fe448)));
    CUDA_CHECK(cudaMalloc(&d_bls_a,  n_elems * sizeof(bls381_field::fe381)));
    CUDA_CHECK(cudaMalloc(&d_bls_b,  n_elems * sizeof(bls381_field::fe381)));
    CUDA_CHECK(cudaMalloc(&d_bls_o,  n_elems * sizeof(bls381_field::fe381)));

    CUDA_CHECK(cudaMemcpy(d_p384_a, h_p384_a.data(), n_elems * sizeof(p384_field::fe384), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_p384_b, h_p384_b.data(), n_elems * sizeof(p384_field::fe384), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ed_a,   h_ed_a.data(),   n_elems * sizeof(ed448_field::fe448), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ed_b,   h_ed_b.data(),   n_elems * sizeof(ed448_field::fe448), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bls_a,  h_bls_a.data(),  n_elems * sizeof(bls381_field::fe381), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bls_b,  h_bls_b.data(),  n_elems * sizeof(bls381_field::fe381), cudaMemcpyHostToDevice));

    // Thermal warm-up burn-in
    if (warmup_sec > 0) {
        std::printf("Running %ds thermal warm-up burn-in...\n", warmup_sec);
        auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < warmup_sec) {
            k_bench_p384_1t_mont128_mul<<<blocks_256, TPB_STD>>>(d_p384_a, d_p384_b, d_p384_o, 2048);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    }

    const int iters_mul_1t = 8192 * iter_scale;
    const int iters_mul_2t = 16384 * iter_scale; // half as many pairs -> 2x iters keeps ~identical op count & window!
    const int iters_sqr_1t = 12288 * iter_scale;
    const int iters_sqr_2t = 24576 * iter_scale;
    const int iters_inv_1t = 24 * iter_scale;
    const int iters_inv_2t = 48 * iter_scale;

    auto mk = [&](std::string id, std::string curve, std::string op, std::string unit,
                  int tpe, int blk, int tpb, size_t smem, int iters, std::function<void()> fn) {
        VariantRunner r{};
        r.res.id = std::move(id);
        r.res.curve = std::move(curve);
        r.res.op = std::move(op);
        r.res.unit = std::move(unit);
        r.res.threads_per_elem = tpe;
        r.res.blocks = blk;
        r.res.tpb = tpb;
        r.res.smem_bytes = smem;
        r.res.iters = iters;
        r.res.total_ops_per_trial = (static_cast<double>(blk) * tpb / tpe) * iters;
        r.launch = std::move(fn);
        return r;
    };

    std::vector<VariantResult> all_results;
    std::vector<PairComparison> all_comparisons;
    std::mt19937_64 boot_rng(20261215ull);

    auto extract_thrs = [](const VariantResult& vr) {
        std::vector<double> v;
        for (const auto& t : vr.trials) v.push_back(t.throughput);
        return v;
    };

    // ---------------- 1. NIST P-384 MUL ----------------
    {
        std::vector<VariantRunner> grp;
        grp.push_back(mk("p384_1t_mont128_mul", "nist_p384", "mul", "G op/s", 1, blocks_256, TPB_STD, 0, iters_mul_1t,
                         [&]() { k_bench_p384_1t_mont128_mul<<<blocks_256, TPB_STD>>>(d_p384_a, d_p384_b, d_p384_o, iters_mul_1t); }));
        grp.push_back(mk("p384_1t_solinas_mul", "nist_p384", "mul", "G op/s", 1, blocks_256, TPB_STD, 0, iters_mul_1t,
                         [&]() { k_bench_p384_1t_solinas_mul<<<blocks_256, TPB_STD>>>(d_p384_a, d_p384_b, d_p384_o, iters_mul_1t); }));
        grp.push_back(mk("p384_1t_cios_mul", "nist_p384", "mul", "G op/s", 1, blocks_256, TPB_STD, 0, iters_mul_1t,
                         [&]() { k_bench_p384_1t_cios_mul<<<blocks_256, TPB_STD>>>(d_p384_a, d_p384_b, d_p384_o, iters_mul_1t); }));
        grp.push_back(mk("p384_2t_mont128_mul", "nist_p384", "mul", "G op/s", 2, blocks_256, TPB_STD, 0, iters_mul_2t,
                         [&]() { k_bench_p384_2t_mont128_mul<<<blocks_256, TPB_STD>>>(d_p384_a, d_p384_b, d_p384_o, iters_mul_2t); }));
        run_group_12_trials("NIST P-384 mul", grp, nvml);
        all_comparisons.push_back(compare_paired("p384_mul_1t_mont128_vs_solinas", grp[0].res.id, extract_thrs(grp[0].res), grp[1].res.id, extract_thrs(grp[1].res), boot_rng));
        all_comparisons.push_back(compare_paired("p384_mul_1t_mont128_vs_cios",    grp[0].res.id, extract_thrs(grp[0].res), grp[2].res.id, extract_thrs(grp[2].res), boot_rng));
        all_comparisons.push_back(compare_paired("p384_mul_2t_vs_1t_mont128",      grp[3].res.id, extract_thrs(grp[3].res), grp[0].res.id, extract_thrs(grp[0].res), boot_rng));
        for (auto& g : grp) all_results.push_back(std::move(g.res));
    }

    // ---------------- 2. NIST P-384 SQR ----------------
    {
        std::vector<VariantRunner> grp;
        grp.push_back(mk("p384_1t_mont128_sqr", "nist_p384", "sqr", "G op/s", 1, blocks_256, TPB_STD, 0, iters_sqr_1t,
                         [&]() { k_bench_p384_1t_mont128_sqr<<<blocks_256, TPB_STD>>>(d_p384_a, d_p384_o, iters_sqr_1t); }));
        grp.push_back(mk("p384_1t_solinas_sqr", "nist_p384", "sqr", "G op/s", 1, blocks_256, TPB_STD, 0, iters_sqr_1t,
                         [&]() { k_bench_p384_1t_solinas_sqr<<<blocks_256, TPB_STD>>>(d_p384_a, d_p384_o, iters_sqr_1t); }));
        grp.push_back(mk("p384_1t_cios_sqr", "nist_p384", "sqr", "G op/s", 1, blocks_256, TPB_STD, 0, iters_sqr_1t,
                         [&]() { k_bench_p384_1t_cios_sqr<<<blocks_256, TPB_STD>>>(d_p384_a, d_p384_o, iters_sqr_1t); }));
        grp.push_back(mk("p384_2t_mont128_sqr", "nist_p384", "sqr", "G op/s", 2, blocks_256, TPB_STD, 0, iters_sqr_2t,
                         [&]() { k_bench_p384_2t_mont128_sqr<<<blocks_256, TPB_STD>>>(d_p384_a, d_p384_o, iters_sqr_2t); }));
        run_group_12_trials("NIST P-384 sqr", grp, nvml);
        all_comparisons.push_back(compare_paired("p384_sqr_1t_mont128_vs_solinas", grp[0].res.id, extract_thrs(grp[0].res), grp[1].res.id, extract_thrs(grp[1].res), boot_rng));
        all_comparisons.push_back(compare_paired("p384_sqr_1t_mont128_vs_cios",    grp[0].res.id, extract_thrs(grp[0].res), grp[2].res.id, extract_thrs(grp[2].res), boot_rng));
        all_comparisons.push_back(compare_paired("p384_sqr_2t_vs_1t_mont128",      grp[3].res.id, extract_thrs(grp[3].res), grp[0].res.id, extract_thrs(grp[0].res), boot_rng));
        for (auto& g : grp) all_results.push_back(std::move(g.res));
    }

    // ---------------- 3. NIST P-384 INV ----------------
    {
        std::vector<VariantRunner> grp;
        grp.push_back(mk("p384_1t_mont128_inv", "nist_p384", "inv", "M inv/s", 1, blocks_256, TPB_STD, 0, iters_inv_1t,
                         [&]() { k_bench_p384_1t_mont128_inv<<<blocks_256, TPB_STD>>>(d_p384_a, d_p384_o, iters_inv_1t); }));
        grp.push_back(mk("p384_1t_solinas_inv", "nist_p384", "inv", "M inv/s", 1, blocks_256, TPB_STD, 0, iters_inv_1t,
                         [&]() { k_bench_p384_1t_solinas_inv<<<blocks_256, TPB_STD>>>(d_p384_a, d_p384_o, iters_inv_1t); }));
        grp.push_back(mk("p384_1t_cios_inv", "nist_p384", "inv", "M inv/s", 1, blocks_256, TPB_STD, 0, iters_inv_1t,
                         [&]() { k_bench_p384_1t_cios_inv<<<blocks_256, TPB_STD>>>(d_p384_a, d_p384_o, iters_inv_1t); }));
        grp.push_back(mk("p384_2t_mont128_inv", "nist_p384", "inv", "M inv/s", 2, blocks_256, TPB_STD, 0, iters_inv_2t,
                         [&]() { k_bench_p384_2t_mont128_inv<<<blocks_256, TPB_STD>>>(d_p384_a, d_p384_o, iters_inv_2t); }));
        run_group_12_trials("NIST P-384 inv (383S+14M)", grp, nvml);
        all_comparisons.push_back(compare_paired("p384_inv_1t_mont128_vs_solinas", grp[0].res.id, extract_thrs(grp[0].res), grp[1].res.id, extract_thrs(grp[1].res), boot_rng));
        all_comparisons.push_back(compare_paired("p384_inv_1t_mont128_vs_cios",    grp[0].res.id, extract_thrs(grp[0].res), grp[2].res.id, extract_thrs(grp[2].res), boot_rng));
        all_comparisons.push_back(compare_paired("p384_inv_2t_vs_1t_mont128",      grp[3].res.id, extract_thrs(grp[3].res), grp[0].res.id, extract_thrs(grp[0].res), boot_rng));
        for (auto& g : grp) all_results.push_back(std::move(g.res));
    }

    // ---------------- 4. Ed448 MUL ----------------
    {
        std::vector<VariantRunner> grp;
        grp.push_back(mk("ed448_1t_mont224_mul", "ed448", "mul", "G op/s", 1, blocks_256, TPB_STD, 0, iters_mul_1t,
                         [&]() { k_bench_ed448_1t_mont224_mul<<<blocks_256, TPB_STD>>>(d_ed_a, d_ed_b, d_ed_o, iters_mul_1t); }));
        grp.push_back(mk("ed448_1t_kar_mul", "ed448", "mul", "G op/s", 1, blocks_256, TPB_STD, 0, iters_mul_1t,
                         [&]() { k_bench_ed448_1t_kar_mul<<<blocks_256, TPB_STD>>>(d_ed_a, d_ed_b, d_ed_o, iters_mul_1t); }));
        grp.push_back(mk("ed448_1t_solinas_mul", "ed448", "mul", "G op/s", 1, blocks_256, TPB_STD, 0, iters_mul_1t,
                         [&]() { k_bench_ed448_1t_solinas_mul<<<blocks_256, TPB_STD>>>(d_ed_a, d_ed_b, d_ed_o, iters_mul_1t); }));
        grp.push_back(mk("ed448_2t_kar_mul", "ed448", "mul", "G op/s", 2, blocks_256, TPB_STD, 0, iters_mul_2t,
                         [&]() { k_bench_ed448_2t_kar_mul<<<blocks_256, TPB_STD>>>(d_ed_a, d_ed_b, d_ed_o, iters_mul_2t); }));
        grp.push_back(mk("ed448_2t_mont224_mul", "ed448", "mul", "G op/s", 2, blocks_256, TPB_STD, 0, iters_mul_2t,
                         [&]() { k_bench_ed448_2t_mont224_mul<<<blocks_256, TPB_STD>>>(d_ed_a, d_ed_b, d_ed_o, iters_mul_2t); }));
        run_group_12_trials("Ed448 Goldilocks mul", grp, nvml);
        all_comparisons.push_back(compare_paired("ed448_mul_2t_kar_vs_2t_mont224", grp[3].res.id, extract_thrs(grp[3].res), grp[4].res.id, extract_thrs(grp[4].res), boot_rng));
        all_comparisons.push_back(compare_paired("ed448_mul_2t_kar_vs_1t_mont224", grp[3].res.id, extract_thrs(grp[3].res), grp[0].res.id, extract_thrs(grp[0].res), boot_rng));
        all_comparisons.push_back(compare_paired("ed448_mul_1t_kar_vs_1t_mont224", grp[1].res.id, extract_thrs(grp[1].res), grp[0].res.id, extract_thrs(grp[0].res), boot_rng));
        all_comparisons.push_back(compare_paired("ed448_mul_1t_kar_vs_1t_solinas", grp[1].res.id, extract_thrs(grp[1].res), grp[2].res.id, extract_thrs(grp[2].res), boot_rng));
        all_comparisons.push_back(compare_paired("ed448_mul_2t_kar_vs_1t_kar",     grp[3].res.id, extract_thrs(grp[3].res), grp[1].res.id, extract_thrs(grp[1].res), boot_rng));
        for (auto& g : grp) all_results.push_back(std::move(g.res));
    }

    // ---------------- 5. Ed448 SQR ----------------
    {
        std::vector<VariantRunner> grp;
        grp.push_back(mk("ed448_1t_mont224_sqr", "ed448", "sqr", "G op/s", 1, blocks_256, TPB_STD, 0, iters_sqr_1t,
                         [&]() { k_bench_ed448_1t_mont224_sqr<<<blocks_256, TPB_STD>>>(d_ed_a, d_ed_o, iters_sqr_1t); }));
        grp.push_back(mk("ed448_1t_kar_sqr", "ed448", "sqr", "G op/s", 1, blocks_256, TPB_STD, 0, iters_sqr_1t,
                         [&]() { k_bench_ed448_1t_kar_sqr<<<blocks_256, TPB_STD>>>(d_ed_a, d_ed_o, iters_sqr_1t); }));
        grp.push_back(mk("ed448_1t_solinas_sqr", "ed448", "sqr", "G op/s", 1, blocks_256, TPB_STD, 0, iters_sqr_1t,
                         [&]() { k_bench_ed448_1t_solinas_sqr<<<blocks_256, TPB_STD>>>(d_ed_a, d_ed_o, iters_sqr_1t); }));
        grp.push_back(mk("ed448_2t_kar_sqr", "ed448", "sqr", "G op/s", 2, blocks_256, TPB_STD, 0, iters_sqr_2t,
                         [&]() { k_bench_ed448_2t_kar_sqr<<<blocks_256, TPB_STD>>>(d_ed_a, d_ed_o, iters_sqr_2t); }));
        grp.push_back(mk("ed448_2t_mont224_sqr", "ed448", "sqr", "G op/s", 2, blocks_256, TPB_STD, 0, iters_sqr_2t,
                         [&]() { k_bench_ed448_2t_mont224_sqr<<<blocks_256, TPB_STD>>>(d_ed_a, d_ed_o, iters_sqr_2t); }));
        run_group_12_trials("Ed448 Goldilocks sqr", grp, nvml);
        all_comparisons.push_back(compare_paired("ed448_sqr_2t_kar_vs_2t_mont224", grp[3].res.id, extract_thrs(grp[3].res), grp[4].res.id, extract_thrs(grp[4].res), boot_rng));
        all_comparisons.push_back(compare_paired("ed448_sqr_2t_kar_vs_1t_mont224", grp[3].res.id, extract_thrs(grp[3].res), grp[0].res.id, extract_thrs(grp[0].res), boot_rng));
        all_comparisons.push_back(compare_paired("ed448_sqr_1t_kar_vs_1t_mont224", grp[1].res.id, extract_thrs(grp[1].res), grp[0].res.id, extract_thrs(grp[0].res), boot_rng));
        all_comparisons.push_back(compare_paired("ed448_sqr_1t_kar_vs_1t_solinas", grp[1].res.id, extract_thrs(grp[1].res), grp[2].res.id, extract_thrs(grp[2].res), boot_rng));
        all_comparisons.push_back(compare_paired("ed448_sqr_2t_kar_vs_1t_kar",     grp[3].res.id, extract_thrs(grp[3].res), grp[1].res.id, extract_thrs(grp[1].res), boot_rng));
        for (auto& g : grp) all_results.push_back(std::move(g.res));
    }

    // ---------------- 6. Ed448 INV ----------------
    {
        std::vector<VariantRunner> grp;
        grp.push_back(mk("ed448_1t_mont224_inv", "ed448", "inv", "M inv/s", 1, blocks_256, TPB_STD, 0, iters_inv_1t,
                         [&]() { k_bench_ed448_1t_mont224_inv<<<blocks_256, TPB_STD>>>(d_ed_a, d_ed_o, iters_inv_1t); }));
        grp.push_back(mk("ed448_1t_kar_inv", "ed448", "inv", "M inv/s", 1, blocks_256, TPB_STD, 0, iters_inv_1t,
                         [&]() { k_bench_ed448_1t_kar_inv<<<blocks_256, TPB_STD>>>(d_ed_a, d_ed_o, iters_inv_1t); }));
        grp.push_back(mk("ed448_2t_kar_inv", "ed448", "inv", "M inv/s", 2, blocks_256, TPB_STD, 0, iters_inv_2t,
                         [&]() { k_bench_ed448_2t_kar_inv<<<blocks_256, TPB_STD>>>(d_ed_a, d_ed_o, iters_inv_2t); }));
        grp.push_back(mk("ed448_2t_mont224_inv", "ed448", "inv", "M inv/s", 2, blocks_256, TPB_STD, 0, iters_inv_2t,
                         [&]() { k_bench_ed448_2t_mont224_inv<<<blocks_256, TPB_STD>>>(d_ed_a, d_ed_o, iters_inv_2t); }));
        run_group_12_trials("Ed448 Goldilocks inv (447S+13M)", grp, nvml);
        all_comparisons.push_back(compare_paired("ed448_inv_2t_kar_vs_2t_mont224", grp[2].res.id, extract_thrs(grp[2].res), grp[3].res.id, extract_thrs(grp[3].res), boot_rng));
        all_comparisons.push_back(compare_paired("ed448_inv_2t_kar_vs_1t_mont224", grp[2].res.id, extract_thrs(grp[2].res), grp[0].res.id, extract_thrs(grp[0].res), boot_rng));
        all_comparisons.push_back(compare_paired("ed448_inv_1t_kar_vs_1t_mont224", grp[1].res.id, extract_thrs(grp[1].res), grp[0].res.id, extract_thrs(grp[0].res), boot_rng));
        all_comparisons.push_back(compare_paired("ed448_inv_2t_kar_vs_1t_kar",     grp[2].res.id, extract_thrs(grp[2].res), grp[1].res.id, extract_thrs(grp[1].res), boot_rng));
        for (auto& g : grp) all_results.push_back(std::move(g.res));
    }

    // ---------------- 7. BLS12-381 MUL ----------------
    {
        std::vector<VariantRunner> grp;
        grp.push_back(mk("bls381_1t_cios_mul", "bls12_381", "mul", "G op/s", 1, blocks_256, TPB_STD, 0, iters_mul_1t,
                         [&]() { k_bench_bls381_1t_cios_mul<<<blocks_256, TPB_STD>>>(d_bls_a, d_bls_b, d_bls_o, iters_mul_1t); }));
        grp.push_back(mk("bls381_2t_cios_mul", "bls12_381", "mul", "G op/s", 2, blocks_256, TPB_STD, 0, iters_mul_2t,
                         [&]() { k_bench_bls381_2t_cios_mul<<<blocks_256, TPB_STD>>>(d_bls_a, d_bls_b, d_bls_o, iters_mul_2t); }));
        run_group_12_trials("BLS12-381 G1 mul (CIOS)", grp, nvml);
        all_comparisons.push_back(compare_paired("bls381_mul_2t_vs_1t_cios", grp[1].res.id, extract_thrs(grp[1].res), grp[0].res.id, extract_thrs(grp[0].res), boot_rng));
        for (auto& g : grp) all_results.push_back(std::move(g.res));
    }

    // ---------------- 8. BLS12-381 SQR ----------------
    {
        std::vector<VariantRunner> grp;
        grp.push_back(mk("bls381_1t_sos_sqr", "bls12_381", "sqr", "G op/s", 1, blocks_256, TPB_STD, 0, iters_sqr_1t,
                         [&]() { k_bench_bls381_1t_sos_sqr<<<blocks_256, TPB_STD>>>(d_bls_a, d_bls_o, iters_sqr_1t); }));
        grp.push_back(mk("bls381_2t_sos_sqr", "bls12_381", "sqr", "G op/s", 2, blocks_256, TPB_STD, 0, iters_sqr_2t,
                         [&]() { k_bench_bls381_2t_sos_sqr<<<blocks_256, TPB_STD>>>(d_bls_a, d_bls_o, iters_sqr_2t); }));
        run_group_12_trials("BLS12-381 G1 sqr (SOS)", grp, nvml);
        all_comparisons.push_back(compare_paired("bls381_sqr_2t_vs_1t_sos", grp[1].res.id, extract_thrs(grp[1].res), grp[0].res.id, extract_thrs(grp[0].res), boot_rng));
        for (auto& g : grp) all_results.push_back(std::move(g.res));
    }

    // ---------------- 9. BLS12-381 INV (w=4 vs w=5, 1T vs P5-2T) ----------------
    {
        std::vector<VariantRunner> grp;
        grp.push_back(mk("bls381_1t_inv_w4", "bls12_381", "inv", "M inv/s", 1, blocks_128, TPB_BLS_1T, SMEM_BLS_1T_W4, iters_inv_1t,
                         [&]() { k_bench_bls381_1t_inv_w4<<<blocks_128, TPB_BLS_1T, SMEM_BLS_1T_W4>>>(d_bls_a, d_bls_o, iters_inv_1t); }));
        grp.push_back(mk("bls381_1t_inv_w5", "bls12_381", "inv", "M inv/s", 1, blocks_128, TPB_BLS_1T, SMEM_BLS_1T_W5, iters_inv_1t,
                         [&]() { k_bench_bls381_1t_inv_w5<<<blocks_128, TPB_BLS_1T, SMEM_BLS_1T_W5>>>(d_bls_a, d_bls_o, iters_inv_1t); }));
        grp.push_back(mk("bls381_2t_inv_w4", "bls12_381", "inv", "M inv/s", 2, blocks_256, TPB_BLS_2T, SMEM_BLS_2T_W4, iters_inv_2t,
                         [&]() { k_bench_bls381_2t_inv_w4<<<blocks_256, TPB_BLS_2T, SMEM_BLS_2T_W4>>>(d_bls_a, d_bls_o, iters_inv_2t); }));
        grp.push_back(mk("bls381_2t_inv_w5", "bls12_381", "inv", "M inv/s", 2, blocks_256, TPB_BLS_2T, SMEM_BLS_2T_W5, iters_inv_2t,
                         [&]() { k_bench_bls381_2t_inv_w5<<<blocks_256, TPB_BLS_2T, SMEM_BLS_2T_W5>>>(d_bls_a, d_bls_o, iters_inv_2t); }));
        run_group_12_trials("BLS12-381 G1 inv (w=4 vs w=5 SMEM)", grp, nvml);
        all_comparisons.push_back(compare_paired("bls381_inv_2t_w4_vs_1t_w4", grp[2].res.id, extract_thrs(grp[2].res), grp[0].res.id, extract_thrs(grp[0].res), boot_rng));
        all_comparisons.push_back(compare_paired("bls381_inv_2t_w5_vs_1t_w5", grp[3].res.id, extract_thrs(grp[3].res), grp[1].res.id, extract_thrs(grp[1].res), boot_rng));
        all_comparisons.push_back(compare_paired("bls381_inv_1t_w4_vs_1t_w5", grp[0].res.id, extract_thrs(grp[0].res), grp[1].res.id, extract_thrs(grp[1].res), boot_rng));
        all_comparisons.push_back(compare_paired("bls381_inv_2t_w4_vs_2t_w5", grp[2].res.id, extract_thrs(grp[2].res), grp[3].res.id, extract_thrs(grp[3].res), boot_rng));
        for (auto& g : grp) all_results.push_back(std::move(g.res));
    }

    std::printf("\n=== Paired Counterbalanced Comparisons (2x6=12, Exact Two-Sided Sign Test) ===\n");
    for (const auto& c : all_comparisons) {
        std::printf("  %-34s : med %+6.2f%% (99%% CI [%+6.2f%%, %+6.2f%%]) | S=%2d/%d (p=%.6f)\n",
                    c.name.c_str(), c.median_delta_pct, c.ci99_lo_pct, c.ci99_hi_pct,
                    c.sign_wins, c.n_trials, c.sign_p_two_sided);
    }

    if (!out_json.empty()) {
        std::ostringstream oss;
        oss << std::fixed;
        oss << "{\n";
        oss << "  \"schema_version\": \"phase1_fields_bench_v1\",\n";
        oss << "  \"protocol\": \"2x6_12_balanced_counterbalanced_paired\",\n";
        oss << "  \"sign_test_rule\": \"exact_two_sided_binomial_S_ge_11_p_0.006348\",\n";
        oss << "  \"gpu\": {\n";
        oss << "    \"name\": \"" << json_escape(prop.name) << "\",\n";
        oss << "    \"compute_capability\": \"sm_" << prop.major << prop.minor << "\",\n";
        oss << "    \"multiprocessors\": " << num_sms << ",\n";
        oss << "    \"memory_mib\": " << (prop.totalGlobalMem / (1024 * 1024)) << ",\n";
        oss << "    \"cuda_runtime_version\": " << runtime_ver << ",\n";
        oss << "    \"cuda_driver_version\": " << driver_ver << ",\n";
        oss << "    \"nvml_active\": " << (nvml.available() ? "true" : "false") << "\n";
        oss << "  },\n";
        oss << "  \"warmup_seconds\": " << warmup_sec << ",\n";
        oss << "  \"trials_per_variant\": 12,\n";

        oss << "  \"variants\": [\n";
        for (size_t i = 0; i < all_results.size(); ++i) {
            const auto& v = all_results[i];
            oss << "    {\n";
            oss << "      \"id\": \"" << v.id << "\",\n";
            oss << "      \"curve\": \"" << v.curve << "\",\n";
            oss << "      \"op\": \"" << v.op << "\",\n";
            oss << "      \"unit\": \"" << v.unit << "\",\n";
            oss << "      \"threads_per_elem\": " << v.threads_per_elem << ",\n";
            oss << "      \"grid_blocks\": " << v.blocks << ",\n";
            oss << "      \"threads_per_block\": " << v.tpb << ",\n";
            oss << "      \"dynamic_smem_bytes\": " << v.smem_bytes << ",\n";
            oss << "      \"iters_per_element\": " << v.iters << ",\n";
            oss << "      \"median_throughput\": " << std::setprecision(6) << v.stats.median << ",\n";
            oss << "      \"mean_throughput\": " << std::setprecision(6) << v.stats.mean << ",\n";
            oss << "      \"iqr_throughput\": " << std::setprecision(6) << v.stats.iqr << ",\n";
            oss << "      \"cv_pct\": " << std::setprecision(4) << v.stats.cv_pct << ",\n";
            oss << "      \"min_throughput\": " << std::setprecision(6) << v.stats.min_v << ",\n";
            oss << "      \"max_throughput\": " << std::setprecision(6) << v.stats.max_v << ",\n";
            oss << "      \"median_power_w\": " << std::setprecision(2) << v.power_w_median << ",\n";
            oss << "      \"median_temp_c\": " << std::setprecision(1) << v.temp_c_median << ",\n";
            oss << "      \"median_sm_clock_mhz\": " << std::setprecision(1) << v.sm_clock_mhz_median << ",\n";
            oss << "      \"efficiency_mops_or_minvs_per_w\": " << std::setprecision(4) << v.efficiency_per_w << ",\n";
            oss << "      \"trials\": [\n";
            for (size_t t = 0; t < v.trials.size(); ++t) {
                const auto& tr = v.trials[t];
                oss << "        {\"trial\": " << tr.trial_idx
                    << ", \"order_pos\": " << tr.order_pos
                    << ", \"elapsed_ms\": " << std::setprecision(4) << tr.elapsed_ms
                    << ", \"throughput\": " << std::setprecision(6) << tr.throughput
                    << ", \"power_w\": " << std::setprecision(2) << tr.nvml.power_w
                    << ", \"temp_c\": " << std::setprecision(1) << tr.nvml.temp_c
                    << ", \"sm_clock_mhz\": " << std::setprecision(1) << tr.nvml.sm_clock_mhz
                    << ", \"nvml_samples\": " << tr.nvml.samples << "}"
                    << (t + 1 < v.trials.size() ? "," : "") << "\n";
            }
            oss << "      ]\n";
            oss << "    }" << (i + 1 < all_results.size() ? "," : "") << "\n";
        }
        oss << "  ],\n";

        oss << "  \"paired_comparisons\": [\n";
        for (size_t i = 0; i < all_comparisons.size(); ++i) {
            const auto& c = all_comparisons[i];
            oss << "    {\n";
            oss << "      \"name\": \"" << c.name << "\",\n";
            oss << "      \"proposal\": \"" << c.prop_id << "\",\n";
            oss << "      \"control\": \"" << c.ctrl_id << "\",\n";
            oss << "      \"median_delta_pct\": " << std::setprecision(4) << c.median_delta_pct << ",\n";
            oss << "      \"mean_delta_pct\": " << std::setprecision(4) << c.mean_delta_pct << ",\n";
            oss << "      \"ci99_lo_pct\": " << std::setprecision(4) << c.ci99_lo_pct << ",\n";
            oss << "      \"ci99_hi_pct\": " << std::setprecision(4) << c.ci99_hi_pct << ",\n";
            oss << "      \"sign_test_S\": " << c.sign_wins << ",\n";
            oss << "      \"sign_test_n\": " << c.n_trials << ",\n";
            oss << "      \"sign_test_p_two_sided\": " << std::setprecision(6) << c.sign_p_two_sided << "\n";
            oss << "    }" << (i + 1 < all_comparisons.size() ? "," : "") << "\n";
        }
        oss << "  ]\n";
        oss << "}\n";

        std::ofstream ofs(out_json, std::ios::binary);
        ofs << oss.str();
        ofs.close();
        std::printf("\nSaved JSON benchmark archive to: %s\n", out_json.c_str());
    }

    CUDA_CHECK(cudaFree(d_p384_a)); CUDA_CHECK(cudaFree(d_p384_b)); CUDA_CHECK(cudaFree(d_p384_o));
    CUDA_CHECK(cudaFree(d_ed_a));   CUDA_CHECK(cudaFree(d_ed_b));   CUDA_CHECK(cudaFree(d_ed_o));
    CUDA_CHECK(cudaFree(d_bls_a));  CUDA_CHECK(cudaFree(d_bls_b));  CUDA_CHECK(cudaFree(d_bls_o));
    return 0;
}
