// Gate 1 Bit-Exact CPU+GPU Field Verification Suite (`p384-ed448-subwarp-rho`)
//
// Features:
//   - `--cpu-only`: short-circuits BEFORE any CUDA runtime call (passes without GPU).
//   - `--json <path>`: optional machine-readable per-primitive verification archive.
//   - Full GPU verification on 100,000 adversarial + random inputs PER PRIMITIVE
//     (`mul`, `sqr`, `add`, `sub`, `csub_p`, `inv`, and BLS12-381 `mul_beta`) across
//     ALL 1T and P5-2T engines for NIST P-384, Ed448 Goldilocks, and BLS12-381 G1
//     (54 primitive x engine pairs x 100,000 = 5,400,000 canonical bit-exact checks).
//   - Strict canonical `< p` enforcement and bit-exact agreement (0 mismatches) across
//     GPU 1T, GPU P5-2T, C++20 CPU reference, and Phase 0 verified constants.

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "cpu_baseline/fe_384_448_cpu.hpp"
#include "field/fe_bls381.cuh"
#include "field/fe_ed448.cuh"
#include "field/fe_p384.cuh"

using u32 = uint32_t;
using u64 = uint64_t;

static constexpr size_t N_FIELD_TESTS   = 100000;
static constexpr size_t N_INV_TESTS     = 100000;
static constexpr size_t N_INV_CPU_CROSS = 4096;

struct PrimCheckRecord {
    std::string curve;
    std::string engine;
    std::string primitive;
    int threads_per_elem;
    size_t tested;
    int mismatches;
};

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
// Conversion helpers between host FeU32<N> and device structs
// ============================================================================

static inline p384_field::fe384 to_dev_p384(const p384_cpu::Fe384& x) {
    return p384_field::fe384{x.v[0], x.v[1], x.v[2], x.v[3], x.v[4], x.v[5],
                             x.v[6], x.v[7], x.v[8], x.v[9], x.v[10], x.v[11]};
}
static inline p384_cpu::Fe384 from_dev_p384(const p384_field::fe384& x) {
    return p384_cpu::Fe384{{x.v0, x.v1, x.v2, x.v3, x.v4, x.v5,
                            x.v6, x.v7, x.v8, x.v9, x.v10, x.v11}};
}

static inline ed448_field::fe448 to_dev_ed448(const p384_cpu::Fe448& x) {
    return ed448_field::fe448{x.v[0], x.v[1], x.v[2], x.v[3], x.v[4], x.v[5], x.v[6],
                              x.v[7], x.v[8], x.v[9], x.v[10], x.v[11], x.v[12], x.v[13]};
}
static inline p384_cpu::Fe448 from_dev_ed448(const ed448_field::fe448& x) {
    return p384_cpu::Fe448{{x.v0, x.v1, x.v2, x.v3, x.v4, x.v5, x.v6,
                            x.v7, x.v8, x.v9, x.v10, x.v11, x.v12, x.v13}};
}

static inline bls381_field::fe381 to_dev_bls(const p384_cpu::Fe384& x) {
    return bls381_field::fe381{x.v[0], x.v[1], x.v[2], x.v[3], x.v[4], x.v[5],
                               x.v[6], x.v[7], x.v[8], x.v[9], x.v[10], x.v[11]};
}
static inline p384_cpu::Fe384 from_dev_bls(const bls381_field::fe381& x) {
    return p384_cpu::Fe384{{x.v0, x.v1, x.v2, x.v3, x.v4, x.v5,
                            x.v6, x.v7, x.v8, x.v9, x.v10, x.v11}};
}

// ============================================================================
// GPU Verification Kernels: NIST P-384 (1T & P5-2T)
// ============================================================================

__global__ void k_test_p384_1t(
        const p384_field::fe384* __restrict__ a_in,
        const p384_field::fe384* __restrict__ b_in,
        p384_field::fe384* __restrict__ out_mul_m128,
        p384_field::fe384* __restrict__ out_sqr_m128,
        p384_field::fe384* __restrict__ out_add,
        p384_field::fe384* __restrict__ out_sub,
        p384_field::fe384* __restrict__ out_csub,
        p384_field::fe384* __restrict__ out_mul_sol,
        p384_field::fe384* __restrict__ out_sqr_sol,
        p384_field::fe384* __restrict__ out_mul_cios,
        p384_field::fe384* __restrict__ out_sqr_cios,
        size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    using namespace p384_field;
    fe384 a = a_in[idx];
    fe384 b = b_in[idx];
    out_mul_m128[idx] = fe_p384_csub_p(fe_p384_mul_mont128(a, b));
    out_sqr_m128[idx] = fe_p384_csub_p(fe_p384_sqr_mont128(a));
    out_add[idx]      = fe_p384_csub_p(fe_p384_add(a, b));
    out_sub[idx]      = fe_p384_csub_p(fe_p384_sub(a, b));
    out_csub[idx]     = fe_p384_csub_p(a);
    out_mul_sol[idx]  = fe_p384_csub_p(fe_p384_mul_solinas(a, b));
    out_sqr_sol[idx]  = fe_p384_csub_p(fe_p384_sqr_solinas(a));
    out_mul_cios[idx] = fe_p384_csub_p(fe_p384_mul_cios(a, b));
    out_sqr_cios[idx] = fe_p384_csub_p(fe_p384_sqr_cios(a));
}

__global__ void k_test_p384_2t(
        const p384_field::fe384* __restrict__ a_in,
        const p384_field::fe384* __restrict__ b_in,
        p384_field::fe384* __restrict__ out_mul_m128,
        p384_field::fe384* __restrict__ out_sqr_m128,
        p384_field::fe384* __restrict__ out_add,
        p384_field::fe384* __restrict__ out_sub,
        p384_field::fe384* __restrict__ out_csub,
        size_t n) {
    using namespace p384_field;
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t idx = tid >> 1;
    u32 hi = threadIdx.x & 1u;
    size_t safe_idx = (idx < n) ? idx : 0;

    const u32* ap = reinterpret_cast<const u32*>(a_in + safe_idx) + (hi ? 6 : 0);
    const u32* bp = reinterpret_cast<const u32*>(b_in + safe_idx) + (hi ? 6 : 0);
    fe384_half ah{ap[0], ap[1], ap[2], ap[3], ap[4], ap[5]};
    fe384_half bh{bp[0], bp[1], bp[2], bp[3], bp[4], bp[5]};

    fe384_half r_mul  = fe_p384_2t_csub_p(fe_p384_2t_mul_mont128(ah, bh, hi), hi);
    fe384_half r_sqr  = fe_p384_2t_csub_p(fe_p384_2t_sqr_mont128(ah, hi), hi);
    fe384_half r_add  = fe_p384_2t_csub_p(fe_p384_2t_add(ah, bh, hi), hi);
    fe384_half r_sub  = fe_p384_2t_csub_p(fe_p384_2t_sub(ah, bh, hi), hi);
    fe384_half r_csub = fe_p384_2t_csub_p(ah, hi);

    if (idx < n) {
        auto store_half = [idx, hi](fe384* dst, fe384_half h) {
            u32* p = reinterpret_cast<u32*>(dst + idx) + (hi ? 6 : 0);
            p[0] = h.v0; p[1] = h.v1; p[2] = h.v2; p[3] = h.v3; p[4] = h.v4; p[5] = h.v5;
        };
        store_half(out_mul_m128, r_mul);
        store_half(out_sqr_m128, r_sqr);
        store_half(out_add,      r_add);
        store_half(out_sub,      r_sub);
        store_half(out_csub,     r_csub);
    }
}

__global__ void k_test_p384_inv_1t(
        const p384_field::fe384* __restrict__ a_mont,
        const p384_field::fe384* __restrict__ a_std,
        p384_field::fe384* __restrict__ out_m128,
        p384_field::fe384* __restrict__ out_sol,
        p384_field::fe384* __restrict__ out_cios,
        size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    using namespace p384_field;
    out_m128[idx] = fe_p384_csub_p(fe_p384_inv_mont128(a_mont[idx]));
    out_sol[idx]  = fe_p384_csub_p(fe_p384_inv_solinas(a_std[idx]));
    out_cios[idx] = fe_p384_csub_p(fe_p384_inv_cios(a_mont[idx]));
}

__global__ void k_test_p384_inv_2t(
        const p384_field::fe384* __restrict__ a_mont,
        p384_field::fe384* __restrict__ out_m128,
        size_t n) {
    using namespace p384_field;
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t idx = tid >> 1;
    u32 hi = threadIdx.x & 1u;
    size_t safe_idx = (idx < n) ? idx : 0;
    const u32* ap = reinterpret_cast<const u32*>(a_mont + safe_idx) + (hi ? 6 : 0);
    fe384_half ah{ap[0], ap[1], ap[2], ap[3], ap[4], ap[5]};
    fe384_half r = fe_p384_2t_csub_p(fe_p384_2t_inv_mont128(ah, hi), hi);
    if (idx < n) {
        u32* p = reinterpret_cast<u32*>(out_m128 + idx) + (hi ? 6 : 0);
        p[0] = r.v0; p[1] = r.v1; p[2] = r.v2; p[3] = r.v3; p[4] = r.v4; p[5] = r.v5;
    }
}

// ============================================================================
// GPU Verification Kernels: Ed448 Goldilocks (1T & P5-2T)
// ============================================================================

__global__ void k_test_ed448_1t(
        const ed448_field::fe448* __restrict__ a_in,
        const ed448_field::fe448* __restrict__ b_in,
        ed448_field::fe448* __restrict__ out_mul_m224,
        ed448_field::fe448* __restrict__ out_sqr_m224,
        ed448_field::fe448* __restrict__ out_mul_kar,
        ed448_field::fe448* __restrict__ out_sqr_kar,
        ed448_field::fe448* __restrict__ out_mul_sol,
        ed448_field::fe448* __restrict__ out_sqr_sol,
        ed448_field::fe448* __restrict__ out_add,
        ed448_field::fe448* __restrict__ out_sub,
        ed448_field::fe448* __restrict__ out_csub,
        size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    using namespace ed448_field;
    fe448 a = a_in[idx];
    fe448 b = b_in[idx];
    out_mul_m224[idx] = fe_ed448_csub_p(fe_ed448_mul_mont224(a, b));
    out_sqr_m224[idx] = fe_ed448_csub_p(fe_ed448_sqr_mont224(a));
    out_mul_kar[idx]  = fe_ed448_csub_p(fe_ed448_mul_karatsuba(a, b));
    out_sqr_kar[idx]  = fe_ed448_csub_p(fe_ed448_sqr_karatsuba(a));
    out_mul_sol[idx]  = fe_ed448_csub_p(fe_ed448_mul_solinas(a, b));
    out_sqr_sol[idx]  = fe_ed448_csub_p(fe_ed448_sqr_solinas(a));
    out_add[idx]      = fe_ed448_csub_p(fe_ed448_add(a, b));
    out_sub[idx]      = fe_ed448_csub_p(fe_ed448_sub(a, b));
    out_csub[idx]     = fe_ed448_csub_p(a);
}

__global__ void k_test_ed448_2t(
        const ed448_field::fe448* __restrict__ a_in,
        const ed448_field::fe448* __restrict__ b_in,
        ed448_field::fe448* __restrict__ out_mul_kar,
        ed448_field::fe448* __restrict__ out_sqr_kar,
        ed448_field::fe448* __restrict__ out_mul_m224,
        ed448_field::fe448* __restrict__ out_sqr_m224,
        ed448_field::fe448* __restrict__ out_add,
        ed448_field::fe448* __restrict__ out_sub,
        ed448_field::fe448* __restrict__ out_csub,
        size_t n) {
    using namespace ed448_field;
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t idx = tid >> 1;
    u32 hi = threadIdx.x & 1u;
    size_t safe_idx = (idx < n) ? idx : 0;

    const u32* ap = reinterpret_cast<const u32*>(a_in + safe_idx) + (hi ? 7 : 0);
    const u32* bp = reinterpret_cast<const u32*>(b_in + safe_idx) + (hi ? 7 : 0);
    fe448_half ah{ap[0], ap[1], ap[2], ap[3], ap[4], ap[5], ap[6]};
    fe448_half bh{bp[0], bp[1], bp[2], bp[3], bp[4], bp[5], bp[6]};

    fe448_half r_mk   = fe_ed448_2t_csub_p(fe_ed448_2t_mul_kar(ah, bh, hi), hi);
    fe448_half r_sk   = fe_ed448_2t_csub_p(fe_ed448_2t_sqr_kar(ah, hi), hi);
    fe448_half r_mm   = fe_ed448_2t_csub_p(fe_ed448_2t_mul_mont224(ah, bh, hi), hi);
    fe448_half r_sm   = fe_ed448_2t_csub_p(fe_ed448_2t_sqr_mont224(ah, hi), hi);
    fe448_half r_add  = fe_ed448_2t_csub_p(fe_ed448_2t_add(ah, bh, hi), hi);
    fe448_half r_sub  = fe_ed448_2t_csub_p(fe_ed448_2t_sub(ah, bh, hi), hi);
    fe448_half r_csub = fe_ed448_2t_csub_p(ah, hi);

    if (idx < n) {
        auto store_half = [idx, hi](fe448* dst, fe448_half h) {
            u32* p = reinterpret_cast<u32*>(dst + idx) + (hi ? 7 : 0);
            p[0] = h.v0; p[1] = h.v1; p[2] = h.v2; p[3] = h.v3;
            p[4] = h.v4; p[5] = h.v5; p[6] = h.v6;
        };
        store_half(out_mul_kar,  r_mk);
        store_half(out_sqr_kar,  r_sk);
        store_half(out_mul_m224, r_mm);
        store_half(out_sqr_m224, r_sm);
        store_half(out_add,      r_add);
        store_half(out_sub,      r_sub);
        store_half(out_csub,     r_csub);
    }
}

__global__ void k_test_ed448_inv_1t(
        const ed448_field::fe448* __restrict__ a_mont,
        const ed448_field::fe448* __restrict__ a_std,
        ed448_field::fe448* __restrict__ out_m224,
        ed448_field::fe448* __restrict__ out_kar,
        size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    using namespace ed448_field;
    out_m224[idx] = fe_ed448_csub_p(fe_ed448_inv_mont224(a_mont[idx]));
    out_kar[idx]  = fe_ed448_csub_p(fe_ed448_inv_karatsuba(a_std[idx]));
}

__global__ void k_test_ed448_inv_2t(
        const ed448_field::fe448* __restrict__ a_mont,
        const ed448_field::fe448* __restrict__ a_std,
        ed448_field::fe448* __restrict__ out_m224,
        ed448_field::fe448* __restrict__ out_kar,
        size_t n) {
    using namespace ed448_field;
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t idx = tid >> 1;
    u32 hi = threadIdx.x & 1u;
    size_t safe_idx = (idx < n) ? idx : 0;

    const u32* am = reinterpret_cast<const u32*>(a_mont + safe_idx) + (hi ? 7 : 0);
    const u32* as = reinterpret_cast<const u32*>(a_std  + safe_idx) + (hi ? 7 : 0);
    fe448_half h_m{am[0], am[1], am[2], am[3], am[4], am[5], am[6]};
    fe448_half h_s{as[0], as[1], as[2], as[3], as[4], as[5], as[6]};

    fe448_half r_m = fe_ed448_2t_csub_p(fe_ed448_2t_inv_mont224(h_m, hi), hi);
    fe448_half r_k = fe_ed448_2t_csub_p(fe_ed448_2t_inv_kar(h_s, hi), hi);
    if (idx < n) {
        u32* pm = reinterpret_cast<u32*>(out_m224 + idx) + (hi ? 7 : 0);
        u32* pk = reinterpret_cast<u32*>(out_kar  + idx) + (hi ? 7 : 0);
        pm[0]=r_m.v0; pm[1]=r_m.v1; pm[2]=r_m.v2; pm[3]=r_m.v3; pm[4]=r_m.v4; pm[5]=r_m.v5; pm[6]=r_m.v6;
        pk[0]=r_k.v0; pk[1]=r_k.v1; pk[2]=r_k.v2; pk[3]=r_k.v3; pk[4]=r_k.v4; pk[5]=r_k.v5; pk[6]=r_k.v6;
    }
}

// ============================================================================
// GPU Verification Kernels: BLS12-381 G1 (1T & P5-2T)
// ============================================================================

__global__ void k_test_bls_1t(
        const bls381_field::fe381* __restrict__ a_in,
        const bls381_field::fe381* __restrict__ b_in,
        const bls381_field::fe381* __restrict__ csub_in,
        bls381_field::fe381* __restrict__ out_mul,
        bls381_field::fe381* __restrict__ out_sqr,
        bls381_field::fe381* __restrict__ out_add,
        bls381_field::fe381* __restrict__ out_sub,
        bls381_field::fe381* __restrict__ out_csub,
        bls381_field::fe381* __restrict__ out_beta,
        size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    using namespace bls381_field;
    fe381 a = a_in[idx];
    fe381 b = b_in[idx];
    out_mul[idx]  = fe_bls381_mul(a, b);
    out_sqr[idx]  = fe_bls381_sqr(a);
    out_add[idx]  = fe_bls381_add(a, b);
    out_sub[idx]  = fe_bls381_sub(a, b);
    out_csub[idx] = fe_bls381_csub_p(csub_in[idx]);
    out_beta[idx] = fe_bls381_mul_beta(a);
}

__global__ void k_test_bls_2t(
        const bls381_field::fe381* __restrict__ a_in,
        const bls381_field::fe381* __restrict__ b_in,
        const bls381_field::fe381* __restrict__ csub_in,
        bls381_field::fe381* __restrict__ out_mul,
        bls381_field::fe381* __restrict__ out_sqr,
        bls381_field::fe381* __restrict__ out_add,
        bls381_field::fe381* __restrict__ out_sub,
        bls381_field::fe381* __restrict__ out_csub,
        bls381_field::fe381* __restrict__ out_beta,
        size_t n) {
    using namespace bls381_field;
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t idx = tid >> 1;
    u32 hi = threadIdx.x & 1u;
    size_t safe_idx = (idx < n) ? idx : 0;

    const u32* ap = reinterpret_cast<const u32*>(a_in    + safe_idx) + (hi ? 6 : 0);
    const u32* bp = reinterpret_cast<const u32*>(b_in    + safe_idx) + (hi ? 6 : 0);
    const u32* cp = reinterpret_cast<const u32*>(csub_in + safe_idx) + (hi ? 6 : 0);
    fe381_half ah{ap[0], ap[1], ap[2], ap[3], ap[4], ap[5]};
    fe381_half bh{bp[0], bp[1], bp[2], bp[3], bp[4], bp[5]};
    fe381_half ch{cp[0], cp[1], cp[2], cp[3], cp[4], cp[5]};

    fe381_half r_mul  = fe_bls381_2t_mul(ah, bh, hi);
    fe381_half r_sqr  = fe_bls381_2t_sqr(ah, hi);
    fe381_half r_add  = fe_bls381_2t_add(ah, bh, hi);
    fe381_half r_sub  = fe_bls381_2t_sub(ah, bh, hi);
    fe381_half r_csub = fe_bls381_2t_csub_p(ch, hi);
    fe381_half r_beta = fe_bls381_2t_mul_beta(ah, hi);

    if (idx < n) {
        auto store_half = [idx, hi](fe381* dst, fe381_half h) {
            u32* p = reinterpret_cast<u32*>(dst + idx) + (hi ? 6 : 0);
            p[0] = h.v0; p[1] = h.v1; p[2] = h.v2; p[3] = h.v3; p[4] = h.v4; p[5] = h.v5;
        };
        store_half(out_mul,  r_mul);
        store_half(out_sqr,  r_sqr);
        store_half(out_add,  r_add);
        store_half(out_sub,  r_sub);
        store_half(out_csub, r_csub);
        store_half(out_beta, r_beta);
    }
}

template <int W>
__global__ void k_test_bls_inv_1t(
        const bls381_field::fe381* __restrict__ a_mont,
        bls381_field::fe381* __restrict__ out_inv,
        size_t n) {
    extern __shared__ u32 smem[];
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    out_inv[idx] = bls381_field::fe_bls381_inv_smem<W>(a_mont[idx], smem, threadIdx.x, blockDim.x);
}

template <int W>
__global__ void k_test_bls_inv_2t(
        const bls381_field::fe381* __restrict__ a_mont,
        bls381_field::fe381* __restrict__ out_inv,
        size_t n) {
    extern __shared__ u32 smem[];
    using namespace bls381_field;
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t idx = tid >> 1;
    u32 hi = threadIdx.x & 1u;
    size_t safe_idx = (idx < n) ? idx : 0;

    const u32* ap = reinterpret_cast<const u32*>(a_mont + safe_idx) + (hi ? 6 : 0);
    fe381_half ah{ap[0], ap[1], ap[2], ap[3], ap[4], ap[5]};
    fe381_half r = fe_bls381_2t_inv_smem<W>(ah, smem, threadIdx.x, blockDim.x, hi);
    if (idx < n) {
        u32* p = reinterpret_cast<u32*>(out_inv + idx) + (hi ? 6 : 0);
        p[0] = r.v0; p[1] = r.v1; p[2] = r.v2; p[3] = r.v3; p[4] = r.v4; p[5] = r.v5;
    }
}

// ============================================================================
// Adversarial + Random Input Generators
// ============================================================================

static p384_cpu::Fe384 rand_fe384_full(std::mt19937_64& rng) {
    p384_cpu::Fe384 x{};
    for (size_t i = 0; i < 6; ++i) {
        u64 w = rng();
        x.v[2 * i]     = static_cast<u32>(w);
        x.v[2 * i + 1] = static_cast<u32>(w >> 32);
    }
    return x;
}

static p384_cpu::Fe448 rand_fe448_full(std::mt19937_64& rng) {
    p384_cpu::Fe448 x{};
    for (size_t i = 0; i < 7; ++i) {
        u64 w = rng();
        x.v[2 * i]     = static_cast<u32>(w);
        x.v[2 * i + 1] = static_cast<u32>(w >> 32);
    }
    return x;
}

static p384_cpu::Fe384 rand_fe381_canon(std::mt19937_64& rng) {
    while (true) {
        p384_cpu::Fe384 x = rand_fe384_full(rng);
        x.v[11] &= 0x1FFFFFFFu; // 381-bit range
        p384_cpu::Fe384 c = p384_cpu::bls381::csub(x);
        if (c == x) return x;
    }
}

static std::vector<p384_cpu::Fe384> make_p384_boundary() {
    using namespace p384_cpu;
    Fe384 zero{};
    Fe384 one = p384::ONE_STD;
    Fe384 p{p384::P};
    Fe384 pm1 = p; pm1.v[0] -= 1u;
    Fe384 pp1 = p; pp1.v[0] = 0u; pp1.v[1] = 1u;
    Fe384 all_ff{}; all_ff.v.fill(0xFFFFFFFFu);
    Fe384 low128{}; low128.v[0] = low128.v[1] = low128.v[2] = low128.v[3] = 0xFFFFFFFFu;
    Fe384 bit383{}; bit383.v[11] = 0x80000000u;
    Fe384 delta = p384::R_MONT;
    return {zero, one, pm1, p, pp1, all_ff, low128, bit383, delta};
}

static std::vector<p384_cpu::Fe448> make_ed448_boundary() {
    using namespace p384_cpu;
    Fe448 zero{};
    Fe448 one = ed448::ONE_STD;
    Fe448 p{ed448::P};
    Fe448 pm1 = p; pm1.v[0] -= 1u;
    Fe448 pp1{}; pp1.v[7] = 0xFFFFFFFFu; for (size_t i = 8; i < 14; ++i) pp1.v[i] = 0xFFFFFFFFu;
    Fe448 all_ff{}; all_ff.v.fill(0xFFFFFFFFu);
    Fe448 lo224{}; for (size_t i = 0; i < 7; ++i) lo224.v[i] = 0xFFFFFFFFu;
    Fe448 phi{}; phi.v[7] = 1u;
    Fe448 hi224{}; for (size_t i = 7; i < 14; ++i) hi224.v[i] = 0xFFFFFFFFu;
    return {zero, one, pm1, p, pp1, all_ff, lo224, phi, hi224};
}

static std::vector<p384_cpu::Fe384> make_bls_boundary_canon() {
    using namespace p384_cpu;
    Fe384 zero{};
    Fe384 one = {{1u}};
    Fe384 pm1{bls381::P}; pm1.v[0] -= 1u;
    Fe384 r = bls381::R_MONT;
    Fe384 beta = bls381::BETA_MONT;
    return {zero, one, pm1, r, beta};
}

static std::vector<p384_cpu::Fe384> make_bls_boundary_csub() {
    using namespace p384_cpu;
    Fe384 zero{};
    Fe384 one = {{1u}};
    Fe384 p{bls381::P};
    Fe384 pm1 = p; pm1.v[0] -= 1u;
    Fe384 pp1 = p; pp1.v[0] += 1u;
    // 2*p - 1
    Fe384 two_pm1{};
    u32 c = 0u;
    for (size_t i = 0; i < 12; ++i) two_pm1.v[i] = add32(p.v[i], p.v[i], c, c);
    u32 bw = 1u;
    for (size_t i = 0; i < 12; ++i) two_pm1.v[i] = sub32(two_pm1.v[i], 0u, bw, bw);
    return {zero, one, pm1, p, pp1, two_pm1};
}

// ============================================================================
// CPU-Only Self-Consistency & Phase 0 Reference Verification
// ============================================================================

static int run_cpu_reference_checks(std::mt19937_64& rng) {
    using namespace p384_cpu;
    int fails = 0;

    // 1. Verify Phase 0 exact hex constants & T = p -> sloppy p -> canonical 0 edge case
    if (to_hex(Fe384{p384::P}) !=
        "0xfffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffeffffffff0000000000000000ffffffff") {
        std::fprintf(stderr, "[CPU FAIL] P-384 p_hex mismatch!\n");
        ++fails;
    }
    {
        std::array<u32, 24> t_eq_p{};
        for (size_t i = 0; i < 12; ++i) t_eq_p[i] = p384::P[i];
        Fe384 sloppy = p384::mont_red768_sloppy(t_eq_p);
        Fe384 canon  = p384::csub(sloppy);
        if (sloppy != Fe384{p384::P} || !is_zero(canon)) {
            std::fprintf(stderr, "[CPU FAIL] P-384 T=p sloppy/csub_p check failed!\n");
            ++fails;
        }
    }
    {
        std::array<u32, 28> t_eq_p{};
        for (size_t i = 0; i < 14; ++i) t_eq_p[i] = ed448::P[i];
        Fe448 sloppy = ed448::mont_red896_sloppy(t_eq_p);
        Fe448 canon  = ed448::csub(sloppy);
        if (sloppy != Fe448{ed448::P} || !is_zero(canon)) {
            std::fprintf(stderr, "[CPU FAIL] Ed448 T=p sloppy/csub_p check failed!\n");
            ++fails;
        }
    }

    // 2. P-384 CPU cross-check: 128-128-128 vs Solinas vs CIOS (2,000 random + boundary) + 64 inv
    auto p384_b = make_p384_boundary();
    for (size_t i = 0; i < 2000; ++i) {
        Fe384 a = (i < p384_b.size() * p384_b.size())
                      ? p384_b[i / p384_b.size()] : rand_fe384_full(rng);
        Fe384 b = (i < p384_b.size() * p384_b.size())
                      ? p384_b[i % p384_b.size()] : rand_fe384_full(rng);
        Fe384 m128 = p384::mul_mont128(a, b);
        Fe384 mcio = p384::mul_cios(a, b);
        Fe384 sol  = p384::mul_solinas(a, b);
        Fe384 m128_std = p384::from_mont(p384::mul_mont128(p384::to_mont(a), p384::to_mont(b)));
        if (m128 != mcio || sol != m128_std) {
            std::fprintf(stderr, "[CPU FAIL] P-384 mul cross-check mismatch at %zu!\n", i);
            ++fails;
            break;
        }
    }
    for (size_t i = 0; i < 64; ++i) {
        Fe384 a = (i == 0) ? Fe384{} : (i == 1) ? Fe384{p384::P} : p384::csub(rand_fe384_full(rng));
        Fe384 inv_a = p384::inv_std(a);
        Fe384 ac = p384::csub(a);
        if (is_zero(ac)) {
            if (!is_zero(inv_a)) { ++fails; break; }
        } else {
            Fe384 prod = p384::mul_solinas(ac, inv_a);
            if (prod != p384::ONE_STD) {
                std::fprintf(stderr, "[CPU FAIL] P-384 inv failed at %zu!\n", i);
                ++fails;
                break;
            }
        }
    }

    // 3. Ed448 CPU cross-check: 224-224 vs Karatsuba vs Solinas + birational map + 64 inv
    auto ed_b = make_ed448_boundary();
    for (size_t i = 0; i < 2000; ++i) {
        Fe448 a = (i < ed_b.size() * ed_b.size())
                      ? ed_b[i / ed_b.size()] : rand_fe448_full(rng);
        Fe448 b = (i < ed_b.size() * ed_b.size())
                      ? ed_b[i % ed_b.size()] : rand_fe448_full(rng);
        Fe448 kar = ed448::mul_karatsuba(a, b);
        Fe448 sol = ed448::mul_solinas(a, b);
        Fe448 m224_std = ed448::from_mont(ed448::mul_mont224(ed448::to_mont(a), ed448::to_mont(b)));
        if (kar != sol || kar != m224_std) {
            std::fprintf(stderr, "[CPU FAIL] Ed448 mul cross-check mismatch at %zu!\n", i);
            ++fails;
            break;
        }
    }
    // Ed448 birational map roundtrip on basepoint B
    {
        ed448::Point448 B{from_u64(ed448::BX_U64), from_u64(ed448::BY_U64), false};
        ed448::Point448 B_sw = ed448::ed448_to_sw(B);
        ed448::Point448 B_rt = ed448::sw_to_ed448(B_sw);
        // Check y^2 == x^3 + a_sw*x + b_sw
        Fe448 lhs = ed448::sqr_karatsuba(B_sw.y);
        Fe448 x2  = ed448::sqr_karatsuba(B_sw.x);
        Fe448 x3  = ed448::mul_karatsuba(x2, B_sw.x);
        Fe448 rhs = ed448::add(ed448::add(x3, ed448::mul_karatsuba(from_u64(ed448::A_SW_U64), B_sw.x)),
                               from_u64(ed448::B_SW_U64));
        if (B_rt.x != B.x || B_rt.y != B.y || lhs != rhs) {
            std::fprintf(stderr, "[CPU FAIL] Ed448 birational map roundtrip/on-curve failed!\n");
            ++fails;
        }
    }
    for (size_t i = 0; i < 64; ++i) {
        Fe448 a = (i == 0) ? Fe448{} : (i == 1) ? Fe448{ed448::P} : ed448::csub(rand_fe448_full(rng));
        Fe448 inv_a = ed448::inv_std(a);
        Fe448 ac = ed448::csub(a);
        if (is_zero(ac)) {
            if (!is_zero(inv_a)) { ++fails; break; }
        } else {
            Fe448 prod = ed448::mul_karatsuba(ac, inv_a);
            if (prod != ed448::ONE_STD) {
                std::fprintf(stderr, "[CPU FAIL] Ed448 inv failed at %zu!\n", i);
                ++fails;
                break;
            }
        }
    }

    // 4. BLS12-381 CPU cross-check: 12x32 CIOS vs 6x64 CIOS + GLV beta + 64 inv
    for (size_t i = 0; i < 2000; ++i) {
        Fe384 a = rand_fe381_canon(rng);
        Fe384 b = rand_fe381_canon(rng);
        Fe384 m32 = bls381::mul_cios(a, b);
#if defined(__SIZEOF_INT128__)
        Fe384 m64 = from_u64(bls381::mul_cios_u64(to_u64(a), to_u64(b)));
        if (m32 != m64) {
            std::fprintf(stderr, "[CPU FAIL] BLS12-381 12x32 vs 6x64 CIOS mismatch at %zu!\n", i);
            ++fails;
            break;
        }
#endif
        if (i < 64) {
            // Check Z/6 GLV trace zero: x + beta*x + beta^2*x == 0
            Fe384 bx  = bls381::mul_beta_mont(a);
            Fe384 b2x = bls381::mul_beta_mont(bx);
            Fe384 tr  = bls381::add(bls381::add(a, bx), b2x);
            Fe384 b3x = bls381::mul_beta_mont(b2x);
            if (!is_zero(tr) || b3x != a) {
                std::fprintf(stderr, "[CPU FAIL] BLS12-381 Z/6 GLV identity failed at %zu!\n", i);
                ++fails;
                break;
            }
        }
    }
    for (size_t i = 0; i < 64; ++i) {
        Fe384 a = (i == 0) ? Fe384{} : (i == 1) ? Fe384{bls381::P} : rand_fe381_canon(rng);
        Fe384 am = bls381::to_mont(bls381::csub(a));
        Fe384 inv_m = bls381::inv_mont(am);
        if (is_zero(bls381::csub(a))) {
            if (!is_zero(inv_m)) { ++fails; break; }
        } else {
            Fe384 prod_m = bls381::mul_cios(am, inv_m);
            if (prod_m != bls381::R_MONT) {
                std::fprintf(stderr, "[CPU FAIL] BLS12-381 inv failed at %zu!\n", i);
                ++fails;
                break;
            }
        }
    }

    if (fails == 0) {
        std::printf("[PASS] CPU Reference Suite (P-384 + Ed448 + BLS12-381, birational map, Z/6 GLV, inv): 0 mismatches\n");
    }
    return fails;
}

// ============================================================================
// GPU Gate 1 Verification Runners (100,000 per primitive incl. inv for every engine)
// ============================================================================

static int run_gpu_p384_tests(std::mt19937_64& rng, std::vector<PrimCheckRecord>& ledger) {
    using namespace p384_cpu;
    std::vector<p384_field::fe384> h_a(N_FIELD_TESTS), h_b(N_FIELD_TESTS);
    std::vector<Fe384> cpu_a(N_FIELD_TESTS), cpu_b(N_FIELD_TESTS);

    auto bnd = make_p384_boundary();
    size_t k = 0;
    for (const auto& x : bnd) {
        for (const auto& y : bnd) {
            if (k < N_FIELD_TESTS) {
                cpu_a[k] = x; cpu_b[k] = y;
                h_a[k] = to_dev_p384(x); h_b[k] = to_dev_p384(y);
                ++k;
            }
        }
    }
    for (; k < N_FIELD_TESTS; ++k) {
        cpu_a[k] = rand_fe384_full(rng);
        cpu_b[k] = rand_fe384_full(rng);
        h_a[k] = to_dev_p384(cpu_a[k]);
        h_b[k] = to_dev_p384(cpu_b[k]);
    }

    const size_t bytes = N_FIELD_TESTS * sizeof(p384_field::fe384);
    p384_field::fe384 *d_a, *d_b;
    p384_field::fe384 *d_m128, *d_s128, *d_add, *d_sub, *d_csub, *d_msol, *d_ssol, *d_mcio, *d_scio;
    p384_field::fe384 *d_2m128, *d_2s128, *d_2add, *d_2sub, *d_2csub;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));     CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_m128, bytes));  CUDA_CHECK(cudaMalloc(&d_s128, bytes));
    CUDA_CHECK(cudaMalloc(&d_add, bytes));   CUDA_CHECK(cudaMalloc(&d_sub, bytes));
    CUDA_CHECK(cudaMalloc(&d_csub, bytes));  CUDA_CHECK(cudaMalloc(&d_msol, bytes));
    CUDA_CHECK(cudaMalloc(&d_ssol, bytes));  CUDA_CHECK(cudaMalloc(&d_mcio, bytes));
    CUDA_CHECK(cudaMalloc(&d_scio, bytes));
    CUDA_CHECK(cudaMalloc(&d_2m128, bytes)); CUDA_CHECK(cudaMalloc(&d_2s128, bytes));
    CUDA_CHECK(cudaMalloc(&d_2add, bytes));  CUDA_CHECK(cudaMalloc(&d_2sub, bytes));
    CUDA_CHECK(cudaMalloc(&d_2csub, bytes));

    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));

    constexpr int TPB = 256;
    k_test_p384_1t<<<static_cast<int>((N_FIELD_TESTS + TPB - 1) / TPB), TPB>>>(
        d_a, d_b, d_m128, d_s128, d_add, d_sub, d_csub, d_msol, d_ssol, d_mcio, d_scio, N_FIELD_TESTS);
    k_test_p384_2t<<<static_cast<int>((2 * N_FIELD_TESTS + TPB - 1) / TPB), TPB>>>(
        d_a, d_b, d_2m128, d_2s128, d_2add, d_2sub, d_2csub, N_FIELD_TESTS);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<p384_field::fe384> r_m128(N_FIELD_TESTS), r_s128(N_FIELD_TESTS), r_add(N_FIELD_TESTS),
        r_sub(N_FIELD_TESTS), r_csub(N_FIELD_TESTS), r_msol(N_FIELD_TESTS), r_ssol(N_FIELD_TESTS),
        r_mcio(N_FIELD_TESTS), r_scio(N_FIELD_TESTS), r_2m128(N_FIELD_TESTS), r_2s128(N_FIELD_TESTS),
        r_2add(N_FIELD_TESTS), r_2sub(N_FIELD_TESTS), r_2csub(N_FIELD_TESTS);
    CUDA_CHECK(cudaMemcpy(r_m128.data(),  d_m128,  bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_s128.data(),  d_s128,  bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_add.data(),   d_add,   bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_sub.data(),   d_sub,   bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_csub.data(),  d_csub,  bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_msol.data(),  d_msol,  bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_ssol.data(),  d_ssol,  bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_mcio.data(),  d_mcio,  bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_scio.data(),  d_scio,  bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_2m128.data(), d_2m128, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_2s128.data(), d_2s128, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_2add.data(),  d_2add,  bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_2sub.data(),  d_2sub,  bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_2csub.data(), d_2csub, bytes, cudaMemcpyDeviceToHost));

    int e_m128=0, e_s128=0, e_add=0, e_sub=0, e_csub=0, e_msol=0, e_ssol=0, e_mcio=0, e_scio=0;
    int e_2m128=0, e_2s128=0, e_2add=0, e_2sub=0, e_2csub=0;
#ifdef _OPENMP
    #pragma omp parallel for reduction(+:e_m128,e_s128,e_add,e_sub,e_csub,e_msol,e_ssol,e_mcio,e_scio,e_2m128,e_2s128,e_2add,e_2sub,e_2csub)
#endif
    for (size_t i = 0; i < N_FIELD_TESTS; ++i) {
        Fe384 ref_m128 = p384::mul_mont128(cpu_a[i], cpu_b[i]);
        Fe384 ref_s128 = p384::sqr_mont128(cpu_a[i]);
        Fe384 ref_add  = p384::add(cpu_a[i], cpu_b[i]);
        Fe384 ref_sub  = p384::sub(cpu_a[i], cpu_b[i]);
        Fe384 ref_csub = p384::csub(cpu_a[i]);
        Fe384 ref_msol = p384::mul_solinas(cpu_a[i], cpu_b[i]);
        Fe384 ref_ssol = p384::sqr_solinas(cpu_a[i]);

        if (from_dev_p384(r_m128[i])  != ref_m128) ++e_m128;
        if (from_dev_p384(r_s128[i])  != ref_s128) ++e_s128;
        if (from_dev_p384(r_add[i])   != ref_add)  ++e_add;
        if (from_dev_p384(r_sub[i])   != ref_sub)  ++e_sub;
        if (from_dev_p384(r_csub[i])  != ref_csub) ++e_csub;
        if (from_dev_p384(r_msol[i])  != ref_msol) ++e_msol;
        if (from_dev_p384(r_ssol[i])  != ref_ssol) ++e_ssol;
        if (from_dev_p384(r_mcio[i])  != ref_m128) ++e_mcio;
        if (from_dev_p384(r_scio[i])  != ref_s128) ++e_scio;
        if (from_dev_p384(r_2m128[i]) != ref_m128) ++e_2m128;
        if (from_dev_p384(r_2s128[i]) != ref_s128) ++e_2s128;
        if (from_dev_p384(r_2add[i])  != ref_add)  ++e_2add;
        if (from_dev_p384(r_2sub[i])  != ref_sub)  ++e_2sub;
        if (from_dev_p384(r_2csub[i]) != ref_csub) ++e_2csub;
    }
    int errs = e_m128+e_s128+e_add+e_sub+e_csub+e_msol+e_ssol+e_mcio+e_scio+e_2m128+e_2s128+e_2add+e_2sub+e_2csub;
    if (errs != 0) {
        std::fprintf(stderr, "  P-384 breakdown: m128=%d s128=%d add=%d sub=%d csub=%d msol=%d ssol=%d mcio=%d scio=%d | 2t: m128=%d s128=%d add=%d sub=%d csub=%d\n",
                     e_m128, e_s128, e_add, e_sub, e_csub, e_msol, e_ssol, e_mcio, e_scio,
                     e_2m128, e_2s128, e_2add, e_2sub, e_2csub);
    }

    // 100,000 Fermat inversions per engine (including all adversarial boundaries 0, 1, p-1, p, p+1, 2^k-1)
    std::vector<Fe384> inv_std(N_INV_TESTS), inv_mont(N_INV_TESTS);
    std::vector<p384_field::fe384> h_im(N_INV_TESTS), h_is(N_INV_TESTS);
    for (size_t i = 0; i < N_INV_TESTS; ++i) {
        if (i < bnd.size()) {
            inv_std[i]  = bnd[i];
            inv_mont[i] = (bnd[i] == Fe384{p384::P}) ? Fe384{p384::P} : p384::to_mont(p384::csub(bnd[i]));
        } else {
            inv_std[i]  = p384::csub(rand_fe384_full(rng));
            inv_mont[i] = p384::to_mont(inv_std[i]);
        }
        h_im[i] = to_dev_p384(inv_mont[i]);
        h_is[i] = to_dev_p384(inv_std[i]);
    }
    const size_t ibytes = N_INV_TESTS * sizeof(p384_field::fe384);
    CUDA_CHECK(cudaMemcpy(d_a, h_im.data(), ibytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_is.data(), ibytes, cudaMemcpyHostToDevice));
    k_test_p384_inv_1t<<<static_cast<int>((N_INV_TESTS + TPB - 1) / TPB), TPB>>>(
        d_a, d_b, d_m128, d_msol, d_mcio, N_INV_TESTS);
    k_test_p384_inv_2t<<<static_cast<int>((2 * N_INV_TESTS + TPB - 1) / TPB), TPB>>>(
        d_a, d_2m128, N_INV_TESTS);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(r_m128.data(),  d_m128,  ibytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_msol.data(),  d_msol,  ibytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_mcio.data(),  d_mcio,  ibytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_2m128.data(), d_2m128, ibytes, cudaMemcpyDeviceToHost));

    int ei_m128 = 0, ei_sol = 0, ei_cio = 0, ei_2m128 = 0;
#ifdef _OPENMP
    #pragma omp parallel for reduction(+:ei_m128,ei_sol,ei_cio,ei_2m128)
#endif
    for (size_t i = 0; i < N_INV_TESTS; ++i) {
        Fe384 ac = p384::csub(inv_std[i]);
        Fe384 am = p384::csub(inv_mont[i]);
        Fe384 g1 = from_dev_p384(r_m128[i]);
        Fe384 gs = from_dev_p384(r_msol[i]);
        Fe384 gc = from_dev_p384(r_mcio[i]);
        Fe384 g2 = from_dev_p384(r_2m128[i]);

        bool c1 = (p384::csub(g1) == g1);
        bool cs = (p384::csub(gs) == gs);
        bool cc = (p384::csub(gc) == gc);
        bool c2 = (p384::csub(g2) == g2);

        if (is_zero(ac)) {
            if (!c1 || !is_zero(g1)) ++ei_m128;
            if (!cs || !is_zero(gs)) ++ei_sol;
            if (!cc || !is_zero(gc)) ++ei_cio;
            if (!c2 || !is_zero(g2)) ++ei_2m128;
        } else {
            bool bad_m128  = (!c1 || p384::mul_mont128(am, g1) != p384::R_MONT);
            bool bad_sol   = (!cs || p384::mul_solinas(ac, gs) != p384::ONE_STD || p384::from_mont(g1) != gs);
            bool bad_cio   = (!cc || gc != g1);
            bool bad_2m128 = (!c2 || g2 != g1);
            if (i < N_INV_CPU_CROSS) {
                Fe384 cpu_ref = p384::inv_std(ac);
                if (gs != cpu_ref) bad_sol = true;
                if (p384::from_mont(g1) != cpu_ref) bad_m128 = true;
            }
            if (bad_m128)  ++ei_m128;
            if (bad_sol)   ++ei_sol;
            if (bad_cio)   ++ei_cio;
            if (bad_2m128) ++ei_2m128;
        }
    }
    int inv_errs = ei_m128 + ei_sol + ei_cio + ei_2m128;

    ledger.push_back({"nist_p384", "1t_mont128", "mul",    1, N_FIELD_TESTS, e_m128});
    ledger.push_back({"nist_p384", "1t_mont128", "sqr",    1, N_FIELD_TESTS, e_s128});
    ledger.push_back({"nist_p384", "1t_mont128", "inv",    1, N_INV_TESTS,   ei_m128});
    ledger.push_back({"nist_p384", "1t_solinas", "mul",    1, N_FIELD_TESTS, e_msol});
    ledger.push_back({"nist_p384", "1t_solinas", "sqr",    1, N_FIELD_TESTS, e_ssol});
    ledger.push_back({"nist_p384", "1t_solinas", "inv",    1, N_INV_TESTS,   ei_sol});
    ledger.push_back({"nist_p384", "1t_cios",    "mul",    1, N_FIELD_TESTS, e_mcio});
    ledger.push_back({"nist_p384", "1t_cios",    "sqr",    1, N_FIELD_TESTS, e_scio});
    ledger.push_back({"nist_p384", "1t_cios",    "inv",    1, N_INV_TESTS,   ei_cio});
    ledger.push_back({"nist_p384", "1t_shared",  "add",    1, N_FIELD_TESTS, e_add});
    ledger.push_back({"nist_p384", "1t_shared",  "sub",    1, N_FIELD_TESTS, e_sub});
    ledger.push_back({"nist_p384", "1t_shared",  "csub_p", 1, N_FIELD_TESTS, e_csub});
    ledger.push_back({"nist_p384", "2t_mont128", "mul",    2, N_FIELD_TESTS, e_2m128});
    ledger.push_back({"nist_p384", "2t_mont128", "sqr",    2, N_FIELD_TESTS, e_2s128});
    ledger.push_back({"nist_p384", "2t_mont128", "add",    2, N_FIELD_TESTS, e_2add});
    ledger.push_back({"nist_p384", "2t_mont128", "sub",    2, N_FIELD_TESTS, e_2sub});
    ledger.push_back({"nist_p384", "2t_mont128", "csub_p", 2, N_FIELD_TESTS, e_2csub});
    ledger.push_back({"nist_p384", "2t_mont128", "inv",    2, N_INV_TESTS,   ei_2m128});

    CUDA_CHECK(cudaFree(d_a));     CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_m128));  CUDA_CHECK(cudaFree(d_s128));
    CUDA_CHECK(cudaFree(d_add));   CUDA_CHECK(cudaFree(d_sub));
    CUDA_CHECK(cudaFree(d_csub));  CUDA_CHECK(cudaFree(d_msol));
    CUDA_CHECK(cudaFree(d_ssol));  CUDA_CHECK(cudaFree(d_mcio));
    CUDA_CHECK(cudaFree(d_scio));
    CUDA_CHECK(cudaFree(d_2m128)); CUDA_CHECK(cudaFree(d_2s128));
    CUDA_CHECK(cudaFree(d_2add));  CUDA_CHECK(cudaFree(d_2sub));
    CUDA_CHECK(cudaFree(d_2csub));

    std::printf("[%s] GPU NIST P-384   : 14x%zu field ops + 4x%zu inv (18 prim x eng = 1,800,000 canonical) -> mismatches=%d, inv_err=%d\n",
                (errs + inv_errs == 0) ? "PASS" : "FAIL",
                N_FIELD_TESTS, N_INV_TESTS, errs, inv_errs);
    return errs + inv_errs;
}

static int run_gpu_ed448_tests(std::mt19937_64& rng, std::vector<PrimCheckRecord>& ledger) {
    using namespace p384_cpu;
    std::vector<ed448_field::fe448> h_a(N_FIELD_TESTS), h_b(N_FIELD_TESTS);
    std::vector<Fe448> cpu_a(N_FIELD_TESTS), cpu_b(N_FIELD_TESTS);

    auto bnd = make_ed448_boundary();
    size_t k = 0;
    for (const auto& x : bnd) {
        for (const auto& y : bnd) {
            if (k < N_FIELD_TESTS) {
                cpu_a[k] = x; cpu_b[k] = y;
                h_a[k] = to_dev_ed448(x); h_b[k] = to_dev_ed448(y);
                ++k;
            }
        }
    }
    for (; k < N_FIELD_TESTS; ++k) {
        cpu_a[k] = rand_fe448_full(rng);
        cpu_b[k] = rand_fe448_full(rng);
        h_a[k] = to_dev_ed448(cpu_a[k]);
        h_b[k] = to_dev_ed448(cpu_b[k]);
    }

    const size_t bytes = N_FIELD_TESTS * sizeof(ed448_field::fe448);
    ed448_field::fe448 *d_a, *d_b;
    ed448_field::fe448 *d_mm, *d_sm, *d_mk, *d_sk, *d_ms, *d_ss, *d_add, *d_sub, *d_csub;
    ed448_field::fe448 *d_2mk, *d_2sk, *d_2mm, *d_2sm, *d_2add, *d_2sub, *d_2csub;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_mm, bytes));   CUDA_CHECK(cudaMalloc(&d_sm, bytes));
    CUDA_CHECK(cudaMalloc(&d_mk, bytes));   CUDA_CHECK(cudaMalloc(&d_sk, bytes));
    CUDA_CHECK(cudaMalloc(&d_ms, bytes));   CUDA_CHECK(cudaMalloc(&d_ss, bytes));
    CUDA_CHECK(cudaMalloc(&d_add, bytes));  CUDA_CHECK(cudaMalloc(&d_sub, bytes));
    CUDA_CHECK(cudaMalloc(&d_csub, bytes));
    CUDA_CHECK(cudaMalloc(&d_2mk, bytes));  CUDA_CHECK(cudaMalloc(&d_2sk, bytes));
    CUDA_CHECK(cudaMalloc(&d_2mm, bytes));  CUDA_CHECK(cudaMalloc(&d_2sm, bytes));
    CUDA_CHECK(cudaMalloc(&d_2add, bytes)); CUDA_CHECK(cudaMalloc(&d_2sub, bytes));
    CUDA_CHECK(cudaMalloc(&d_2csub, bytes));

    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));

    constexpr int TPB = 256;
    k_test_ed448_1t<<<static_cast<int>((N_FIELD_TESTS + TPB - 1) / TPB), TPB>>>(
        d_a, d_b, d_mm, d_sm, d_mk, d_sk, d_ms, d_ss, d_add, d_sub, d_csub, N_FIELD_TESTS);
    k_test_ed448_2t<<<static_cast<int>((2 * N_FIELD_TESTS + TPB - 1) / TPB), TPB>>>(
        d_a, d_b, d_2mk, d_2sk, d_2mm, d_2sm, d_2add, d_2sub, d_2csub, N_FIELD_TESTS);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<ed448_field::fe448> r_mm(N_FIELD_TESTS), r_sm(N_FIELD_TESTS), r_mk(N_FIELD_TESTS),
        r_sk(N_FIELD_TESTS), r_ms(N_FIELD_TESTS), r_ss(N_FIELD_TESTS), r_add(N_FIELD_TESTS),
        r_sub(N_FIELD_TESTS), r_csub(N_FIELD_TESTS), r_2mk(N_FIELD_TESTS), r_2sk(N_FIELD_TESTS),
        r_2mm(N_FIELD_TESTS), r_2sm(N_FIELD_TESTS), r_2add(N_FIELD_TESTS), r_2sub(N_FIELD_TESTS),
        r_2csub(N_FIELD_TESTS);
    CUDA_CHECK(cudaMemcpy(r_mm.data(),    d_mm,    bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_sm.data(),    d_sm,    bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_mk.data(),    d_mk,    bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_sk.data(),    d_sk,    bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_ms.data(),    d_ms,    bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_ss.data(),    d_ss,    bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_add.data(),   d_add,   bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_sub.data(),   d_sub,   bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_csub.data(),  d_csub,  bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_2mk.data(),   d_2mk,   bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_2sk.data(),   d_2sk,   bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_2mm.data(),   d_2mm,   bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_2sm.data(),   d_2sm,   bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_2add.data(),  d_2add,  bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_2sub.data(),  d_2sub,  bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_2csub.data(), d_2csub, bytes, cudaMemcpyDeviceToHost));

    int e_mm=0, e_sm=0, e_mk=0, e_sk=0, e_ms=0, e_ss=0, e_add=0, e_sub=0, e_csub=0;
    int e_2mk=0, e_2sk=0, e_2mm=0, e_2sm=0, e_2add=0, e_2sub=0, e_2csub=0;
#ifdef _OPENMP
    #pragma omp parallel for reduction(+:e_mm,e_sm,e_mk,e_sk,e_ms,e_ss,e_add,e_sub,e_csub,e_2mk,e_2sk,e_2mm,e_2sm,e_2add,e_2sub,e_2csub)
#endif
    for (size_t i = 0; i < N_FIELD_TESTS; ++i) {
        Fe448 ref_mm   = ed448::mul_mont224(cpu_a[i], cpu_b[i]);
        Fe448 ref_sm   = ed448::sqr_mont224(cpu_a[i]);
        Fe448 ref_mk   = ed448::mul_karatsuba(cpu_a[i], cpu_b[i]);
        Fe448 ref_sk   = ed448::sqr_karatsuba(cpu_a[i]);
        Fe448 ref_add  = ed448::add(cpu_a[i], cpu_b[i]);
        Fe448 ref_sub  = ed448::sub(cpu_a[i], cpu_b[i]);
        Fe448 ref_csub = ed448::csub(cpu_a[i]);

        if (from_dev_ed448(r_mm[i])    != ref_mm)   ++e_mm;
        if (from_dev_ed448(r_sm[i])    != ref_sm)   ++e_sm;
        if (from_dev_ed448(r_mk[i])    != ref_mk)   ++e_mk;
        if (from_dev_ed448(r_sk[i])    != ref_sk)   ++e_sk;
        if (from_dev_ed448(r_ms[i])    != ref_mk)   ++e_ms;
        if (from_dev_ed448(r_ss[i])    != ref_sk)   ++e_ss;
        if (from_dev_ed448(r_add[i])   != ref_add)  ++e_add;
        if (from_dev_ed448(r_sub[i])   != ref_sub)  ++e_sub;
        if (from_dev_ed448(r_csub[i])  != ref_csub) ++e_csub;
        if (from_dev_ed448(r_2mk[i])   != ref_mk)   ++e_2mk;
        if (from_dev_ed448(r_2sk[i])   != ref_sk)   ++e_2sk;
        if (from_dev_ed448(r_2mm[i])   != ref_mm)   ++e_2mm;
        if (from_dev_ed448(r_2sm[i])   != ref_sm)   ++e_2sm;
        if (from_dev_ed448(r_2add[i])  != ref_add)  ++e_2add;
        if (from_dev_ed448(r_2sub[i])  != ref_sub)  ++e_2sub;
        if (from_dev_ed448(r_2csub[i]) != ref_csub) ++e_2csub;
    }
    int errs = e_mm+e_sm+e_mk+e_sk+e_ms+e_ss+e_add+e_sub+e_csub+e_2mk+e_2sk+e_2mm+e_2sm+e_2add+e_2sub+e_2csub;

    // 100,000 Fermat inversions per engine (1T Mont224, 1T Karatsuba, P5-2T Mont224, P5-2T Karatsuba)
    std::vector<Fe448> inv_std(N_INV_TESTS), inv_mont(N_INV_TESTS);
    std::vector<ed448_field::fe448> h_im(N_INV_TESTS), h_is(N_INV_TESTS);
    for (size_t i = 0; i < N_INV_TESTS; ++i) {
        if (i < bnd.size()) {
            inv_std[i]  = bnd[i];
            inv_mont[i] = (bnd[i] == Fe448{ed448::P}) ? Fe448{ed448::P} : ed448::to_mont(ed448::csub(bnd[i]));
        } else {
            inv_std[i]  = ed448::csub(rand_fe448_full(rng));
            inv_mont[i] = ed448::to_mont(inv_std[i]);
        }
        h_im[i] = to_dev_ed448(inv_mont[i]);
        h_is[i] = to_dev_ed448(inv_std[i]);
    }
    const size_t ibytes = N_INV_TESTS * sizeof(ed448_field::fe448);
    CUDA_CHECK(cudaMemcpy(d_a, h_im.data(), ibytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_is.data(), ibytes, cudaMemcpyHostToDevice));
    k_test_ed448_inv_1t<<<static_cast<int>((N_INV_TESTS + TPB - 1) / TPB), TPB>>>(
        d_a, d_b, d_mm, d_mk, N_INV_TESTS);
    k_test_ed448_inv_2t<<<static_cast<int>((2 * N_INV_TESTS + TPB - 1) / TPB), TPB>>>(
        d_a, d_b, d_2mm, d_2mk, N_INV_TESTS);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(r_mm.data(),  d_mm,  ibytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_mk.data(),  d_mk,  ibytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_2mm.data(), d_2mm, ibytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_2mk.data(), d_2mk, ibytes, cudaMemcpyDeviceToHost));

    int ei_1m = 0, ei_1k = 0, ei_2m = 0, ei_2k = 0;
#ifdef _OPENMP
    #pragma omp parallel for reduction(+:ei_1m,ei_1k,ei_2m,ei_2k)
#endif
    for (size_t i = 0; i < N_INV_TESTS; ++i) {
        Fe448 ac = ed448::csub(inv_std[i]);
        Fe448 am = ed448::csub(inv_mont[i]);
        Fe448 g1m = from_dev_ed448(r_mm[i]);
        Fe448 g1k = from_dev_ed448(r_mk[i]);
        Fe448 g2m = from_dev_ed448(r_2mm[i]);
        Fe448 g2k = from_dev_ed448(r_2mk[i]);

        bool c1m = (ed448::csub(g1m) == g1m);
        bool c1k = (ed448::csub(g1k) == g1k);
        bool c2m = (ed448::csub(g2m) == g2m);
        bool c2k = (ed448::csub(g2k) == g2k);

        if (is_zero(ac)) {
            if (!c1m || !is_zero(g1m)) ++ei_1m;
            if (!c1k || !is_zero(g1k)) ++ei_1k;
            if (!c2m || !is_zero(g2m)) ++ei_2m;
            if (!c2k || !is_zero(g2k)) ++ei_2k;
        } else {
            bool bad_1m = (!c1m || ed448::mul_mont224(am, g1m) != ed448::R_MONT);
            bool bad_1k = (!c1k || ed448::mul_karatsuba(ac, g1k) != ed448::ONE_STD || ed448::from_mont(g1m) != g1k);
            bool bad_2m = (!c2m || g2m != g1m);
            bool bad_2k = (!c2k || g2k != g1k);
            if (i < N_INV_CPU_CROSS) {
                Fe448 cpu_ref = ed448::inv_std(ac);
                if (g1k != cpu_ref) bad_1k = true;
                if (ed448::from_mont(g1m) != cpu_ref) bad_1m = true;
            }
            if (bad_1m) ++ei_1m;
            if (bad_1k) ++ei_1k;
            if (bad_2m) ++ei_2m;
            if (bad_2k) ++ei_2k;
        }
    }
    int inv_errs = ei_1m + ei_1k + ei_2m + ei_2k;

    ledger.push_back({"ed448", "1t_mont224",   "mul",    1, N_FIELD_TESTS, e_mm});
    ledger.push_back({"ed448", "1t_mont224",   "sqr",    1, N_FIELD_TESTS, e_sm});
    ledger.push_back({"ed448", "1t_mont224",   "inv",    1, N_INV_TESTS,   ei_1m});
    ledger.push_back({"ed448", "1t_karatsuba", "mul",    1, N_FIELD_TESTS, e_mk});
    ledger.push_back({"ed448", "1t_karatsuba", "sqr",    1, N_FIELD_TESTS, e_sk});
    ledger.push_back({"ed448", "1t_karatsuba", "inv",    1, N_INV_TESTS,   ei_1k});
    ledger.push_back({"ed448", "1t_solinas",   "mul",    1, N_FIELD_TESTS, e_ms});
    ledger.push_back({"ed448", "1t_solinas",   "sqr",    1, N_FIELD_TESTS, e_ss});
    ledger.push_back({"ed448", "1t_shared",    "add",    1, N_FIELD_TESTS, e_add});
    ledger.push_back({"ed448", "1t_shared",    "sub",    1, N_FIELD_TESTS, e_sub});
    ledger.push_back({"ed448", "1t_shared",    "csub_p", 1, N_FIELD_TESTS, e_csub});
    ledger.push_back({"ed448", "2t_karatsuba", "mul",    2, N_FIELD_TESTS, e_2mk});
    ledger.push_back({"ed448", "2t_karatsuba", "sqr",    2, N_FIELD_TESTS, e_2sk});
    ledger.push_back({"ed448", "2t_karatsuba", "inv",    2, N_INV_TESTS,   ei_2k});
    ledger.push_back({"ed448", "2t_mont224",   "mul",    2, N_FIELD_TESTS, e_2mm});
    ledger.push_back({"ed448", "2t_mont224",   "sqr",    2, N_FIELD_TESTS, e_2sm});
    ledger.push_back({"ed448", "2t_mont224",   "inv",    2, N_INV_TESTS,   ei_2m});
    ledger.push_back({"ed448", "2t_shared",    "add",    2, N_FIELD_TESTS, e_2add});
    ledger.push_back({"ed448", "2t_shared",    "sub",    2, N_FIELD_TESTS, e_2sub});
    ledger.push_back({"ed448", "2t_shared",    "csub_p", 2, N_FIELD_TESTS, e_2csub});

    CUDA_CHECK(cudaFree(d_a));    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_mm));   CUDA_CHECK(cudaFree(d_sm));
    CUDA_CHECK(cudaFree(d_mk));   CUDA_CHECK(cudaFree(d_sk));
    CUDA_CHECK(cudaFree(d_ms));   CUDA_CHECK(cudaFree(d_ss));
    CUDA_CHECK(cudaFree(d_add));  CUDA_CHECK(cudaFree(d_sub));
    CUDA_CHECK(cudaFree(d_csub));
    CUDA_CHECK(cudaFree(d_2mk));  CUDA_CHECK(cudaFree(d_2sk));
    CUDA_CHECK(cudaFree(d_2mm));  CUDA_CHECK(cudaFree(d_2sm));
    CUDA_CHECK(cudaFree(d_2add)); CUDA_CHECK(cudaFree(d_2sub));
    CUDA_CHECK(cudaFree(d_2csub));

    std::printf("[%s] GPU Ed448        : 16x%zu field ops + 4x%zu inv (20 prim x eng = 2,000,000 canonical) -> mismatches=%d, inv_err=%d\n",
                (errs + inv_errs == 0) ? "PASS" : "FAIL",
                N_FIELD_TESTS, N_INV_TESTS, errs, inv_errs);
    return errs + inv_errs;
}

static int run_gpu_bls381_tests(std::mt19937_64& rng, std::vector<PrimCheckRecord>& ledger) {
    using namespace p384_cpu;
    std::vector<bls381_field::fe381> h_a(N_FIELD_TESTS), h_b(N_FIELD_TESTS), h_c(N_FIELD_TESTS);
    std::vector<Fe384> cpu_a(N_FIELD_TESTS), cpu_b(N_FIELD_TESTS), cpu_c(N_FIELD_TESTS);

    auto bnd = make_bls_boundary_canon();
    auto cbnd = make_bls_boundary_csub();
    size_t k = 0;
    for (const auto& x : bnd) {
        for (const auto& y : bnd) {
            if (k < N_FIELD_TESTS) {
                cpu_a[k] = x; cpu_b[k] = y;
                cpu_c[k] = cbnd[k % cbnd.size()];
                h_a[k] = to_dev_bls(x); h_b[k] = to_dev_bls(y); h_c[k] = to_dev_bls(cpu_c[k]);
                ++k;
            }
        }
    }
    for (; k < N_FIELD_TESTS; ++k) {
        cpu_a[k] = rand_fe381_canon(rng);
        cpu_b[k] = rand_fe381_canon(rng);
        // Generate [0, 2*p_381) for csub_p testing (50% < p, 50% in [p, 2p))
        Fe384 cval = rand_fe381_canon(rng);
        if (k & 1u) {
            u32 cy = 0u;
            for (size_t j = 0; j < 12; ++j) cval.v[j] = add32(cval.v[j], bls381::P[j], cy, cy);
        }
        cpu_c[k] = cval;
        h_a[k] = to_dev_bls(cpu_a[k]);
        h_b[k] = to_dev_bls(cpu_b[k]);
        h_c[k] = to_dev_bls(cpu_c[k]);
    }

    const size_t bytes = N_FIELD_TESTS * sizeof(bls381_field::fe381);
    bls381_field::fe381 *d_a, *d_b, *d_c;
    bls381_field::fe381 *d_mul, *d_sqr, *d_add, *d_sub, *d_csub, *d_beta;
    bls381_field::fe381 *d_2mul, *d_2sqr, *d_2add, *d_2sub, *d_2csub, *d_2beta;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));     CUDA_CHECK(cudaMalloc(&d_b, bytes));     CUDA_CHECK(cudaMalloc(&d_c, bytes));
    CUDA_CHECK(cudaMalloc(&d_mul, bytes));   CUDA_CHECK(cudaMalloc(&d_sqr, bytes));
    CUDA_CHECK(cudaMalloc(&d_add, bytes));   CUDA_CHECK(cudaMalloc(&d_sub, bytes));
    CUDA_CHECK(cudaMalloc(&d_csub, bytes));  CUDA_CHECK(cudaMalloc(&d_beta, bytes));
    CUDA_CHECK(cudaMalloc(&d_2mul, bytes));  CUDA_CHECK(cudaMalloc(&d_2sqr, bytes));
    CUDA_CHECK(cudaMalloc(&d_2add, bytes));  CUDA_CHECK(cudaMalloc(&d_2sub, bytes));
    CUDA_CHECK(cudaMalloc(&d_2csub, bytes)); CUDA_CHECK(cudaMalloc(&d_2beta, bytes));

    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c, h_c.data(), bytes, cudaMemcpyHostToDevice));

    constexpr int TPB = 256;
    k_test_bls_1t<<<static_cast<int>((N_FIELD_TESTS + TPB - 1) / TPB), TPB>>>(
        d_a, d_b, d_c, d_mul, d_sqr, d_add, d_sub, d_csub, d_beta, N_FIELD_TESTS);
    k_test_bls_2t<<<static_cast<int>((2 * N_FIELD_TESTS + TPB - 1) / TPB), TPB>>>(
        d_a, d_b, d_c, d_2mul, d_2sqr, d_2add, d_2sub, d_2csub, d_2beta, N_FIELD_TESTS);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<bls381_field::fe381> r_mul(N_FIELD_TESTS), r_sqr(N_FIELD_TESTS), r_add(N_FIELD_TESTS),
        r_sub(N_FIELD_TESTS), r_csub(N_FIELD_TESTS), r_beta(N_FIELD_TESTS),
        r_2mul(N_FIELD_TESTS), r_2sqr(N_FIELD_TESTS), r_2add(N_FIELD_TESTS),
        r_2sub(N_FIELD_TESTS), r_2csub(N_FIELD_TESTS), r_2beta(N_FIELD_TESTS);
    CUDA_CHECK(cudaMemcpy(r_mul.data(),   d_mul,   bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_sqr.data(),   d_sqr,   bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_add.data(),   d_add,   bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_sub.data(),   d_sub,   bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_csub.data(),  d_csub,  bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_beta.data(),  d_beta,  bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_2mul.data(),  d_2mul,  bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_2sqr.data(),  d_2sqr,  bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_2add.data(),  d_2add,  bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_2sub.data(),  d_2sub,  bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_2csub.data(), d_2csub, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_2beta.data(), d_2beta, bytes, cudaMemcpyDeviceToHost));

    int e_mul=0, e_sqr=0, e_add=0, e_sub=0, e_csub=0, e_beta=0;
    int e_2mul=0, e_2sqr=0, e_2add=0, e_2sub=0, e_2csub=0, e_2beta=0;
#ifdef _OPENMP
    #pragma omp parallel for reduction(+:e_mul,e_sqr,e_add,e_sub,e_csub,e_beta,e_2mul,e_2sqr,e_2add,e_2sub,e_2csub,e_2beta)
#endif
    for (size_t i = 0; i < N_FIELD_TESTS; ++i) {
        Fe384 ref_mul  = bls381::mul_cios(cpu_a[i], cpu_b[i]);
        Fe384 ref_sqr  = bls381::sqr_cios(cpu_a[i]);
        Fe384 ref_add  = bls381::add(cpu_a[i], cpu_b[i]);
        Fe384 ref_sub  = bls381::sub(cpu_a[i], cpu_b[i]);
        Fe384 ref_csub = bls381::csub(cpu_c[i]);
        Fe384 ref_beta = bls381::mul_beta_mont(cpu_a[i]);

        if (from_dev_bls(r_mul[i])   != ref_mul)  ++e_mul;
        if (from_dev_bls(r_sqr[i])   != ref_sqr)  ++e_sqr;
        if (from_dev_bls(r_add[i])   != ref_add)  ++e_add;
        if (from_dev_bls(r_sub[i])   != ref_sub)  ++e_sub;
        if (from_dev_bls(r_csub[i])  != ref_csub) ++e_csub;
        if (from_dev_bls(r_beta[i])  != ref_beta) ++e_beta;
        if (from_dev_bls(r_2mul[i])  != ref_mul)  ++e_2mul;
        if (from_dev_bls(r_2sqr[i])  != ref_sqr)  ++e_2sqr;
        if (from_dev_bls(r_2add[i])  != ref_add)  ++e_2add;
        if (from_dev_bls(r_2sub[i])  != ref_sub)  ++e_2sub;
        if (from_dev_bls(r_2csub[i]) != ref_csub) ++e_2csub;
        if (from_dev_bls(r_2beta[i]) != ref_beta) ++e_2beta;
    }
    int errs = e_mul+e_sqr+e_add+e_sub+e_csub+e_beta+e_2mul+e_2sqr+e_2add+e_2sub+e_2csub+e_2beta;

    // 100,000 Fermat inversions per engine: BOTH w=4 and w=5 in 1T AND P5-2T (opt-in dynamic SMEM)
    std::vector<Fe384> inv_mont(N_INV_TESTS);
    std::vector<bls381_field::fe381> h_im(N_INV_TESTS);
    for (size_t i = 0; i < N_INV_TESTS; ++i) {
        if (i == 0)                 inv_mont[i] = Fe384{};
        else if (i == 1)            inv_mont[i] = Fe384{bls381::P};
        else if (i - 2 < bnd.size()) inv_mont[i] = bnd[i - 2];
        else                        inv_mont[i] = bls381::to_mont(rand_fe381_canon(rng));
        h_im[i] = to_dev_bls(inv_mont[i]);
    }
    const size_t ibytes = N_INV_TESTS * sizeof(bls381_field::fe381);
    CUDA_CHECK(cudaMemcpy(d_a, h_im.data(), ibytes, cudaMemcpyHostToDevice));

    // Dynamic SMEM opt-in for 1T w=5 (128 thr * 768 B = 98,304 B) and P5-2T w=5 (256 thr * 384 B = 98,304 B)
    constexpr int TPB_1T_W4 = 128;
    constexpr int TPB_1T_W5 = 128;
    constexpr int TPB_2T_W4 = 256;
    constexpr int TPB_2T_W5 = 256;
    constexpr size_t SMEM_1T_W4 = TPB_1T_W4 * 8  * 12 * sizeof(u32); // 49,152 B
    constexpr size_t SMEM_1T_W5 = TPB_1T_W5 * 16 * 12 * sizeof(u32); // 98,304 B
    constexpr size_t SMEM_2T_W4 = TPB_2T_W4 * 8  * 6  * sizeof(u32); // 49,152 B
    constexpr size_t SMEM_2T_W5 = TPB_2T_W5 * 16 * 6  * sizeof(u32); // 98,304 B

    CUDA_CHECK(cudaFuncSetAttribute(k_test_bls_inv_1t<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_1T_W4));
    CUDA_CHECK(cudaFuncSetAttribute(k_test_bls_inv_1t<5>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_1T_W5));
    CUDA_CHECK(cudaFuncSetAttribute(k_test_bls_inv_2t<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_2T_W4));
    CUDA_CHECK(cudaFuncSetAttribute(k_test_bls_inv_2t<5>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_2T_W5));

    k_test_bls_inv_1t<4><<<static_cast<int>((N_INV_TESTS + TPB_1T_W4 - 1) / TPB_1T_W4), TPB_1T_W4, SMEM_1T_W4>>>(
        d_a, d_mul, N_INV_TESTS);
    k_test_bls_inv_1t<5><<<static_cast<int>((N_INV_TESTS + TPB_1T_W5 - 1) / TPB_1T_W5), TPB_1T_W5, SMEM_1T_W5>>>(
        d_a, d_sqr, N_INV_TESTS);
    k_test_bls_inv_2t<4><<<static_cast<int>((2 * N_INV_TESTS + TPB_2T_W4 - 1) / TPB_2T_W4), TPB_2T_W4, SMEM_2T_W4>>>(
        d_a, d_2mul, N_INV_TESTS);
    k_test_bls_inv_2t<5><<<static_cast<int>((2 * N_INV_TESTS + TPB_2T_W5 - 1) / TPB_2T_W5), TPB_2T_W5, SMEM_2T_W5>>>(
        d_a, d_2sqr, N_INV_TESTS);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(r_mul.data(),  d_mul,  ibytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_sqr.data(),  d_sqr,  ibytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_2mul.data(), d_2mul, ibytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_2sqr.data(), d_2sqr, ibytes, cudaMemcpyDeviceToHost));

    int ei_1w4 = 0, ei_1w5 = 0, ei_2w4 = 0, ei_2w5 = 0;
#ifdef _OPENMP
    #pragma omp parallel for reduction(+:ei_1w4,ei_1w5,ei_2w4,ei_2w5)
#endif
    for (size_t i = 0; i < N_INV_TESTS; ++i) {
        Fe384 ac = bls381::csub(inv_mont[i]);
        Fe384 g1w4 = from_dev_bls(r_mul[i]);
        Fe384 g1w5 = from_dev_bls(r_sqr[i]);
        Fe384 g2w4 = from_dev_bls(r_2mul[i]);
        Fe384 g2w5 = from_dev_bls(r_2sqr[i]);

        bool c1w4 = (bls381::csub(g1w4) == g1w4);
        bool c1w5 = (bls381::csub(g1w5) == g1w5);
        bool c2w4 = (bls381::csub(g2w4) == g2w4);
        bool c2w5 = (bls381::csub(g2w5) == g2w5);

        if (is_zero(ac)) {
            if (!c1w4 || !is_zero(g1w4)) ++ei_1w4;
            if (!c1w5 || !is_zero(g1w5)) ++ei_1w5;
            if (!c2w4 || !is_zero(g2w4)) ++ei_2w4;
            if (!c2w5 || !is_zero(g2w5)) ++ei_2w5;
        } else {
            bool bad_1w4 = (!c1w4 || bls381::mul_cios(ac, g1w4) != bls381::R_MONT);
            bool bad_1w5 = (!c1w5 || g1w5 != g1w4);
            bool bad_2w4 = (!c2w4 || g2w4 != g1w4);
            bool bad_2w5 = (!c2w5 || g2w5 != g1w4);
            if (i < N_INV_CPU_CROSS) {
                Fe384 cpu_ref = bls381::inv_mont(ac);
                if (g1w4 != cpu_ref) bad_1w4 = true;
            }
            if (bad_1w4) ++ei_1w4;
            if (bad_1w5) ++ei_1w5;
            if (bad_2w4) ++ei_2w4;
            if (bad_2w5) ++ei_2w5;
        }
    }
    int inv_errs = ei_1w4 + ei_1w5 + ei_2w4 + ei_2w5;

    ledger.push_back({"bls12_381", "1t_cios", "mul",      1, N_FIELD_TESTS, e_mul});
    ledger.push_back({"bls12_381", "1t_sos",  "sqr",      1, N_FIELD_TESTS, e_sqr});
    ledger.push_back({"bls12_381", "1t_cios", "add",      1, N_FIELD_TESTS, e_add});
    ledger.push_back({"bls12_381", "1t_cios", "sub",      1, N_FIELD_TESTS, e_sub});
    ledger.push_back({"bls12_381", "1t_cios", "csub_p",   1, N_FIELD_TESTS, e_csub});
    ledger.push_back({"bls12_381", "1t_cios", "mul_beta", 1, N_FIELD_TESTS, e_beta});
    ledger.push_back({"bls12_381", "1t_w4",   "inv",      1, N_INV_TESTS,   ei_1w4});
    ledger.push_back({"bls12_381", "1t_w5",   "inv",      1, N_INV_TESTS,   ei_1w5});
    ledger.push_back({"bls12_381", "2t_cios", "mul",      2, N_FIELD_TESTS, e_2mul});
    ledger.push_back({"bls12_381", "2t_sos",  "sqr",      2, N_FIELD_TESTS, e_2sqr});
    ledger.push_back({"bls12_381", "2t_cios", "add",      2, N_FIELD_TESTS, e_2add});
    ledger.push_back({"bls12_381", "2t_cios", "sub",      2, N_FIELD_TESTS, e_2sub});
    ledger.push_back({"bls12_381", "2t_cios", "csub_p",   2, N_FIELD_TESTS, e_2csub});
    ledger.push_back({"bls12_381", "2t_cios", "mul_beta", 2, N_FIELD_TESTS, e_2beta});
    ledger.push_back({"bls12_381", "2t_w4",   "inv",      2, N_INV_TESTS,   ei_2w4});
    ledger.push_back({"bls12_381", "2t_w5",   "inv",      2, N_INV_TESTS,   ei_2w5});

    CUDA_CHECK(cudaFree(d_a));     CUDA_CHECK(cudaFree(d_b));     CUDA_CHECK(cudaFree(d_c));
    CUDA_CHECK(cudaFree(d_mul));   CUDA_CHECK(cudaFree(d_sqr));
    CUDA_CHECK(cudaFree(d_add));   CUDA_CHECK(cudaFree(d_sub));
    CUDA_CHECK(cudaFree(d_csub));  CUDA_CHECK(cudaFree(d_beta));
    CUDA_CHECK(cudaFree(d_2mul));  CUDA_CHECK(cudaFree(d_2sqr));
    CUDA_CHECK(cudaFree(d_2add));  CUDA_CHECK(cudaFree(d_2sub));
    CUDA_CHECK(cudaFree(d_2csub)); CUDA_CHECK(cudaFree(d_2beta));

    std::printf("[%s] GPU BLS12-381 G1 : 12x%zu field ops + 4x%zu inv (16 prim x eng = 1,600,000 canonical) -> mismatches=%d, inv_err=%d\n",
                (errs + inv_errs == 0) ? "PASS" : "FAIL",
                N_FIELD_TESTS, N_INV_TESTS, errs, inv_errs);
    return errs + inv_errs;
}

static bool write_gate1_json(
        const std::string& path,
        const cudaDeviceProp& prop,
        const std::vector<PrimCheckRecord>& ledger,
        int total_mismatches) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        std::fprintf(stderr, "Failed to open JSON output path: %s\n", path.c_str());
        return false;
    }
    size_t total_checks = 0;
    for (const auto& r : ledger) total_checks += r.tested;
    out << "{\n";
    out << "  \"schema_version\": \"phase1_gate1_verification_v1\",\n";
    out << "  \"rng_seed\": 20261215,\n";
    out << "  \"n_field_tests_per_primitive\": " << N_FIELD_TESTS << ",\n";
    out << "  \"n_inv_tests_per_engine\": " << N_INV_TESTS << ",\n";
    out << "  \"n_inv_direct_cpu_fermat_crosscheck\": " << N_INV_CPU_CROSS << ",\n";
    out << "  \"gpu\": {\n";
    out << "    \"name\": \"" << prop.name << "\",\n";
    out << "    \"compute_capability\": \"sm_" << prop.major << prop.minor << "\",\n";
    out << "    \"multiprocessors\": " << prop.multiProcessorCount << "\n";
    out << "  },\n";
    out << "  \"total_primitive_engine_pairs\": " << ledger.size() << ",\n";
    out << "  \"total_canonical_checks\": " << total_checks << ",\n";
    out << "  \"total_mismatches\": " << total_mismatches << ",\n";
    out << "  \"all_passed\": " << (total_mismatches == 0 ? "true" : "false") << ",\n";
    out << "  \"checks\": [\n";
    for (size_t i = 0; i < ledger.size(); ++i) {
        const auto& r = ledger[i];
        out << "    {\"curve\": \"" << r.curve << "\", \"engine\": \"" << r.engine
            << "\", \"primitive\": \"" << r.primitive
            << "\", \"threads_per_elem\": " << r.threads_per_elem
            << ", \"tested\": " << r.tested
            << ", \"canonical_pass\": " << (r.tested - static_cast<size_t>(r.mismatches))
            << ", \"mismatches\": " << r.mismatches << "}"
            << (i + 1 < ledger.size() ? "," : "") << "\n";
    }
    out << "  ]\n";
    out << "}\n";
    return static_cast<bool>(out);
}

int main(int argc, char** argv) {
    bool cpu_only = false;
    std::string json_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) {
            cpu_only = true;
        } else if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
            json_path = argv[++i];
        } else {
            std::fprintf(stderr, "Usage: %s [--cpu-only] [--json <output.json>]\n", argv[0]);
            return 2;
        }
    }

    std::mt19937_64 rng(20261215ull);
    int cpu_fails = run_cpu_reference_checks(rng);
    if (cpu_fails != 0) return 1;

    if (cpu_only) {
        std::printf("GATE 1 CPU-ONLY MODE: ALL CHECKS PASSED (0 CUDA calls made).\n");
        return 0;
    }

    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (dev_count <= 0) {
        std::fprintf(stderr, "No CUDA GPU found (pass --cpu-only on CPU-only hosts).\n");
        return 1;
    }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Running Gate 1 GPU tests on: %s (sm_%d%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    std::vector<PrimCheckRecord> ledger;
    int total_gpu_errs = 0;
    total_gpu_errs += run_gpu_p384_tests(rng, ledger);
    total_gpu_errs += run_gpu_ed448_tests(rng, ledger);
    total_gpu_errs += run_gpu_bls381_tests(rng, ledger);

    size_t total_checks = 0;
    for (const auto& r : ledger) total_checks += r.tested;

    if (!json_path.empty()) {
        if (!write_gate1_json(json_path, prop, ledger, total_gpu_errs)) return 1;
        std::printf("Wrote Gate 1 verification archive to: %s\n", json_path.c_str());
    }

    if (total_gpu_errs == 0) {
        std::printf("\nGATE 1 BIT-EXACT VERIFICATION: ALL PASSED (0 mismatches across %zu primitive x engine pairs = %zu canonical checks, 100,000/100,000 per primitive incl. inv)!\n",
                    ledger.size(), total_checks);
        return 0;
    }
    std::fprintf(stderr, "\nGATE 1 VERIFICATION FAILED: %d total mismatches!\n", total_gpu_errs);
    return 1;
}
