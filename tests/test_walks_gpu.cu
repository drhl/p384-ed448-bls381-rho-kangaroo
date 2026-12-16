// Gate 2 Bit-Exact Walk, Corner-Case, k_confirm_cycles & 32-Byte memcmp DP Replay Suite
//
// Verifies:
//   1. --cpu-only path: 0 CUDA API calls, full CPU EC + Edwards448 birational + Z/6 + walk + DP self-test
//   2. P5-2T P-384 Solinas 100,000-input bit-exact field check (mul, sqr, inv)
//   3. All 11 Walk Kernels (1T-P4 + P5-2T across P-384, Ed448, BLS12-381 G1):
//        - Bit-exact state match against CPU reference over 64 steps (65k-131k walker-steps/kernel)
//        - Explicit injected corner cases asserting device counters: dbl > 0, inv > 0, inf > 0 on EVERY kernel!
//   4. Active k_confirm_cycles verification on P-384, Ed448, BLS12-381 (len2==0, len3==0, len4>0)
//   5. Full independent 32-byte std::memcmp CPU DP replay (64/64 PASS on ALL 3 curves, BOTH 1T-P4 & P5-2T = 384/384!)
//      checking: DP mask, canonical < p, exact on-curve equation, canonical parity, sticky trap_flag,
//      malformed == 0, dp_overflow == 0, std::memcmp(&gpu_dp, &cpu_dp, 32) == 0!
//   6. Mandatory fail-loud 0-DP negative test (--test-zero-dp-fail -> sets dp_replay_gate_passed = false, EXIT 1)

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "cpu_baseline/ec_384_448_cpu.hpp"
#include "kernels/walk_host_helpers.cuh"

using u32 = uint32_t;
using u64 = uint64_t;

// ============================================================================
// P5-2T P-384 Solinas 100k Field Verification Kernels
// ============================================================================

__global__ void k_test_p384_2t_solinas(
        const p384_field::fe384* __restrict__ in_a,
        const p384_field::fe384* __restrict__ in_b,
        p384_field::fe384* __restrict__ out_mul,
        p384_field::fe384* __restrict__ out_sqr,
        p384_field::fe384* __restrict__ out_inv,
        u32 n) {
    using namespace p384_field;
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 idx = tid >> 1;
    if (idx >= n) return;
    u32 hi = threadIdx.x & 1u;
    const u32* ap = reinterpret_cast<const u32*>(in_a + idx) + (hi ? 6 : 0);
    const u32* bp = reinterpret_cast<const u32*>(in_b + idx) + (hi ? 6 : 0);
    fe384_half a{ap[0], ap[1], ap[2], ap[3], ap[4], ap[5]};
    fe384_half b{bp[0], bp[1], bp[2], bp[3], bp[4], bp[5]};

    fe384_half m = fe_p384_2t_csub_p(fe_p384_2t_mul_solinas(a, b, hi), hi);
    fe384_half s = fe_p384_2t_csub_p(fe_p384_2t_sqr_solinas(a, hi), hi);
    fe384_half iv = fe_p384_2t_csub_p(fe_p384_2t_inv_solinas(a, hi), hi);

    u32* om = reinterpret_cast<u32*>(out_mul + idx) + (hi ? 6 : 0);
    u32* os = reinterpret_cast<u32*>(out_sqr + idx) + (hi ? 6 : 0);
    u32* oi = reinterpret_cast<u32*>(out_inv + idx) + (hi ? 6 : 0);
    om[0]=m.v0; om[1]=m.v1; om[2]=m.v2; om[3]=m.v3; om[4]=m.v4; om[5]=m.v5;
    os[0]=s.v0; os[1]=s.v1; os[2]=s.v2; os[3]=s.v3; os[4]=s.v4; os[5]=s.v5;
    oi[0]=iv.v0; oi[1]=iv.v1; oi[2]=iv.v2; oi[3]=iv.v3; oi[4]=iv.v4; oi[5]=iv.v5;
}

// ============================================================================
// Result Tracking Structures for Gate 2 JSON Proof
// ============================================================================

struct WalkVerifyRecord {
    std::string engine;
    std::string curve;
    int tpe = 1;
    u32 n_walkers = 0;
    u32 n_steps = 0;
    u64 walker_steps = 0;
    u32 mismatches = 0;
    u64 dbl_count = 0;
    u64 inv_count = 0;
    u64 inf_count = 0;
    u64 escape_count = 0;
    bool passed = false;
};

struct DpReplayRecord {
    std::string engine;
    std::string curve;
    int tpe = 1;
    u32 dp_emitted = 0;
    u32 dp_overflow = 0;
    u32 replayed = 0;
    u32 memcmp_pass = 0;
    u32 trap_flag_replayed = 0;
    u32 malformed = 0;
    bool dp_replay_gate_passed = false;
};

struct ConfirmVerifyRecord {
    std::string engine;
    std::string curve;
    u64 len2 = 0;
    u64 len3 = 0;
    u64 len4 = 0;
    u64 len_gt4 = 0;
    u64 false_pos = 0;
    u32 suspect_overflow = 0;
    bool passed = false;
};

// ============================================================================
// Pure CPU Self-Test (--cpu-only, ZERO CUDA Calls!)
// ============================================================================

static bool run_cpu_only_suite() {
    std::printf("[CPU-ONLY] Running pure C++20 EC, birational map, Z/6 GLV & DP replay self-tests (0 CUDA calls)...\n");

    // 1. P-384 curve + Mont roundtrip + walk step
    {
        auto G = p384_ec_cpu::p384::generator();
        if (!p384_ec_cpu::p384::is_on_curve(G)) { std::fprintf(stderr, "FAIL: P-384 G off-curve\n"); return false; }
        auto P5 = p384_ec_cpu::p384::scalar_mul_u64(5, G);
        auto P7 = p384_ec_cpu::p384::scalar_mul_u64(7, G);
        auto P12a = p384_ec_cpu::p384::pt_add_std(P5, P7);
        auto P12b = p384_ec_cpu::p384::scalar_mul_u64(12, G);
        auto P12m = p384_ec_cpu::p384::from_mont_pt(
            p384_ec_cpu::p384::pt_add_mont(p384_ec_cpu::p384::to_mont_pt(P5),
                                           p384_ec_cpu::p384::to_mont_pt(P7)));
        if (P12a.x != P12b.x || P12a.y != P12b.y || P12m.x != P12b.x || P12m.y != P12b.y) {
            std::fprintf(stderr, "FAIL: P-384 CPU add/mont mismatch\n");
            return false;
        }
        // Double & inverse corners
        auto P10 = p384_ec_cpu::p384::pt_add_std(P5, P5);
        auto P10b = p384_ec_cpu::p384::scalar_mul_u64(10, G);
        auto negP5 = P5; negP5.y = p384_cpu::p384::neg(P5.y);
        auto O = p384_ec_cpu::p384::pt_add_std(P5, negP5);
        if (P10.x != P10b.x || P10.y != P10b.y || !O.inf) {
            std::fprintf(stderr, "FAIL: P-384 CPU dbl/inv corner failed\n");
            return false;
        }
    }

    // 2. Ed448 native Edwards448 <-> SW birational homomorphism
    {
        auto B_ed = p384_ec_cpu::ed448::generator_ed();
        auto B_sw = p384_ec_cpu::ed448::generator_sw();
        if (!p384_ec_cpu::ed448::is_on_edwards(B_ed) || !p384_ec_cpu::ed448::is_on_sw(B_sw)) {
            std::fprintf(stderr, "FAIL: Ed448 basepoint off-curve\n");
            return false;
        }
        auto mapped = p384_cpu::ed448::ed448_to_sw(B_ed);
        if (mapped.x != B_sw.x || mapped.y != B_sw.y) {
            std::fprintf(stderr, "FAIL: Ed448 birational basepoint mismatch\n");
            return false;
        }
        for (u64 k : {3ull, 17ull, 0x1234567ull}) {
            auto Q_ed = p384_ec_cpu::ed448::ed_scalar_mul_u64(k, B_ed);
            auto Q_sw_from_ed = p384_cpu::ed448::ed448_to_sw(Q_ed);
            auto Q_sw_direct  = p384_ec_cpu::ed448::scalar_mul_u64_sw(k, B_sw);
            if (!p384_ec_cpu::ed448::is_on_edwards(Q_ed) ||
                Q_sw_from_ed.x != Q_sw_direct.x || Q_sw_from_ed.y != Q_sw_direct.y) {
                std::fprintf(stderr, "FAIL: Ed448 birational scalar_mul mismatch\n");
                return false;
            }
        }
    }

    // 3. BLS12-381 G1 curve + Z/6 GLV canonicalization
    {
        auto G1 = p384_ec_cpu::bls381::generator();
        if (!p384_ec_cpu::bls381::is_on_curve_std(G1)) {
            std::fprintf(stderr, "FAIL: BLS12-381 G1 off-curve\n");
            return false;
        }
        auto P9 = p384_ec_cpu::bls381::to_mont_pt(p384_ec_cpu::bls381::scalar_mul_u64_std(9, G1));
        auto P9c = P9;
        (void)p384_ec_cpu::bls381::canon_z6_mont(P9c);
        auto P9c_std = p384_ec_cpu::bls381::from_mont_pt(P9c);
        if (!p384_ec_cpu::bls381::is_on_curve_std(P9c_std) || (P9c.y.v[0] & 1u) != 0u) {
            std::fprintf(stderr, "FAIL: BLS12-381 Z/6 canon off-curve or odd y\n");
            return false;
        }
        // Check idempotency of Z/6 canon
        auto P9c2 = P9c;
        u32 chg = p384_ec_cpu::bls381::canon_z6_mont(P9c2);
        if (chg != 0u || P9c2.x != P9c.x || P9c2.y != P9c.y) {
            std::fprintf(stderr, "FAIL: BLS12-381 Z/6 canon not idempotent\n");
            return false;
        }
    }

    std::printf("[CPU-ONLY] ALL CHECKS PASSED (0 CUDA calls).\n");
    return true;
}

// ============================================================================
// Helper: Inject Explicit Corner Cases (inf, dbl, inv) into Initial Walkers
// ============================================================================

template <typename Pt, typename NegFn>
static void inject_corners(
        std::vector<Pt>& walkers, std::vector<u32>& meta,
        std::vector<Pt>& jump_tbl, u32 k_mask, NegFn neg_y) {
    // Place corners inside warp 0 (w = 0,1,2) AND warp 2 (w = 64,65,66)
    // 1) w_inf: P == O (META_INF_BIT)
    // 2) w_dbl: P == jump_tbl[s_dbl] where s_dbl = walk_jump_idx_raw(P.x)
    // 3) w_inv: P == -jump_tbl[s_inv] where s_inv = walk_jump_idx_raw(P.x), s_inv != s_dbl
    Pt p_dbl = walkers[1];
    u32 s_dbl = p384_walk::walk_jump_idx_raw(p_dbl.x.v[0], p_dbl.x.v[1], p_dbl.x.v[2], p_dbl.x.v[3], k_mask);
    jump_tbl[s_dbl] = p_dbl;

    Pt p_inv = walkers[2];
    u32 s_inv = p384_walk::walk_jump_idx_raw(p_inv.x.v[0], p_inv.x.v[1], p_inv.x.v[2], p_inv.x.v[3], k_mask);
    for (u32 probe = 3; s_inv == s_dbl && probe < walkers.size(); ++probe) {
        p_inv = walkers[probe];
        s_inv = p384_walk::walk_jump_idx_raw(p_inv.x.v[0], p_inv.x.v[1], p_inv.x.v[2], p_inv.x.v[3], k_mask);
    }
    Pt neg_pinv = p_inv;
    neg_pinv.y = neg_y(p_inv.y);
    jump_tbl[s_inv] = neg_pinv;

    for (u32 base : {0u, 64u}) {
        if (base + 2u >= walkers.size()) continue;
        walkers[base + 0u] = Pt{{}, {}, true};
        meta[base + 0u]    = p384_walk::META_INF_BIT;
        walkers[base + 1u] = p_dbl;
        meta[base + 1u]    = 0u;
        walkers[base + 2u] = p_inv;
        meta[base + 2u]    = 0u;
    }
}

// ============================================================================
// Verify 1T-P4 and P5-2T Walk Engines Bit-Exact vs CPU + Corner Counters
// ============================================================================

template <typename Traits, bool IS_2T, bool USE_MONT>
static WalkVerifyRecord verify_p384_walk_engine(const std::string& name) {
    constexpr int BDIM = 256;
    constexpr int K_INV = 4;
    constexpr int M = 4;
    constexpr u32 GRID = 2;
    constexpr u32 K = 64;
    constexpr u32 N_STEPS = 64;
    const u32 n_walkers = GRID * (IS_2T ? (BDIM / 2) : BDIM) * M;

    auto jump_tbl = p384_host::build_p384_points(K, 1001ull, USE_MONT);
    auto walkers  = p384_host::build_p384_points(n_walkers, 2002ull, USE_MONT);
    std::vector<u32> meta(n_walkers, 0u);
    inject_corners(walkers, meta, jump_tbl, K - 1u, p384_cpu::p384::neg);

    auto cpu_pts  = walkers;
    auto cpu_meta = meta;

    p384_host::DevJump12 dj;
    dj.upload(jump_tbl);
    p384_host::DevRuntime rt;
    rt.alloc(4096u, 4096u);

    p384_walk::WalkParams wp{};
    wp.n_walkers = n_walkers;
    wp.k_mask = K - 1u;
    wp.dp_mask = 0xFFFFFFu; // rare DP during step-by-step walk check
    wp.dp_cap = rt.dp_cap;
    wp.suspect_cap = rt.suspect_cap;
    wp.step_base = 0u;
    wp.n_steps = N_STEPS;
    wp.brent_snap_period = 32u;
    wp.dp_buf = rt.d_dp;
    wp.suspect_buf = rt.d_suspect;
    wp.counters = rt.d_cnt;

    std::vector<p384_ec_cpu::Pt384> gpu_pts;
    std::vector<u32> gpu_meta;

    if constexpr (!IS_2T) {
        p384_host::DevWalk12_1T dw;
        dw.alloc(n_walkers);
        dw.upload(walkers, meta);
        p384_host::launch_walk_1t<Traits, BDIM, K_INV, M, p384_walk::STAGE_A_PROD_DP, p384_walk::MODE_RHO_Z2>(
            GRID, dw.d, dj.view_1t(), wp);
        WALK_CUDA_CHECK(cudaDeviceSynchronize());
        dw.download(gpu_pts, gpu_meta);
    } else {
        p384_host::DevWalk12_2T dw;
        dw.alloc(n_walkers);
        dw.upload(walkers, meta);
        p384_host::launch_walk_2t<Traits, BDIM, K_INV, M, p384_walk::STAGE_A_PROD_DP, p384_walk::MODE_RHO_Z2>(
            GRID, dw.d, dj.view_2t(), wp);
        WALK_CUDA_CHECK(cudaDeviceSynchronize());
        dw.download(gpu_pts, gpu_meta);
    }

    auto cnt = rt.read_counters();

    u32 mismatches = 0u;
    #pragma omp parallel for reduction(+:mismatches) schedule(static)
    for (int wi = 0; wi < static_cast<int>(n_walkers); ++wi) {
        u32 w = static_cast<u32>(wi);
        for (u32 s = 1u; s <= N_STEPS; ++s) {
            (void)p384_ec_cpu::cpu_step_p384(cpu_pts[w], cpu_meta[w], w, s, jump_tbl,
                                             K - 1u, wp.dp_mask, USE_MONT, false, true, wp.brent_snap_period);
        }
        if (gpu_meta[w] != cpu_meta[w] || gpu_pts[w].inf != cpu_pts[w].inf ||
            (!cpu_pts[w].inf && (gpu_pts[w].x != cpu_pts[w].x || gpu_pts[w].y != cpu_pts[w].y))) {
            ++mismatches;
        }
    }

    WalkVerifyRecord rec{};
    rec.engine = name;
    rec.curve = "nist_p384";
    rec.tpe = IS_2T ? 2 : 1;
    rec.n_walkers = n_walkers;
    rec.n_steps = N_STEPS;
    rec.walker_steps = static_cast<u64>(n_walkers) * N_STEPS;
    rec.mismatches = mismatches;
    rec.dbl_count = cnt.dbl_count;
    rec.inv_count = cnt.inv_count;
    rec.inf_count = cnt.inf_count;
    rec.escape_count = cnt.escape_count;
    rec.passed = (mismatches == 0u && cnt.dbl_count > 0u && cnt.inv_count > 0u && cnt.inf_count > 0u);
    std::printf("  [%s] %-22s | steps=%7llu | mis=%u | dbl=%llu inv=%llu inf=%llu esc=%llu\n",
                rec.passed ? "PASS" : "FAIL", name.c_str(),
                static_cast<unsigned long long>(rec.walker_steps), mismatches,
                static_cast<unsigned long long>(cnt.dbl_count),
                static_cast<unsigned long long>(cnt.inv_count),
                static_cast<unsigned long long>(cnt.inf_count),
                static_cast<unsigned long long>(cnt.escape_count));
    return rec;
}

template <typename Traits, bool IS_2T, bool USE_MONT>
static WalkVerifyRecord verify_ed448_walk_engine(const std::string& name) {
    constexpr int BDIM = 256;
    constexpr int K_INV = 4;
    constexpr int M = 4;
    constexpr u32 GRID = 2;
    constexpr u32 K = 64;
    constexpr u32 N_STEPS = 64;
    const u32 n_walkers = GRID * (IS_2T ? (BDIM / 2) : BDIM) * M;

    auto jump_tbl = p384_host::build_ed448_points(K, 3003ull, USE_MONT);
    auto walkers  = p384_host::build_ed448_points(n_walkers, 4004ull, USE_MONT);
    std::vector<u32> meta(n_walkers, 0u);
    inject_corners(walkers, meta, jump_tbl, K - 1u, p384_cpu::ed448::neg);

    auto cpu_pts  = walkers;
    auto cpu_meta = meta;

    p384_host::DevJump14 dj;
    dj.upload(jump_tbl);
    p384_host::DevRuntime rt;
    rt.alloc(4096u, 4096u);

    p384_walk::WalkParams wp{};
    wp.n_walkers = n_walkers;
    wp.k_mask = K - 1u;
    wp.dp_mask = 0xFFFFFFu;
    wp.dp_cap = rt.dp_cap;
    wp.suspect_cap = rt.suspect_cap;
    wp.step_base = 0u;
    wp.n_steps = N_STEPS;
    wp.brent_snap_period = 32u;
    wp.dp_buf = rt.d_dp;
    wp.suspect_buf = rt.d_suspect;
    wp.counters = rt.d_cnt;

    std::vector<p384_ec_cpu::Pt448> gpu_pts;
    std::vector<u32> gpu_meta;

    if constexpr (!IS_2T) {
        p384_host::DevWalk14_1T dw;
        dw.alloc(n_walkers);
        dw.upload(walkers, meta);
        p384_host::launch_walk_1t<Traits, BDIM, K_INV, M, p384_walk::STAGE_A_PROD_DP, p384_walk::MODE_RHO_Z2>(
            GRID, dw.d, dj.view_1t(), wp);
        WALK_CUDA_CHECK(cudaDeviceSynchronize());
        dw.download(gpu_pts, gpu_meta);
    } else {
        p384_host::DevWalk14_2T dw;
        dw.alloc(n_walkers);
        dw.upload(walkers, meta);
        p384_host::launch_walk_2t<Traits, BDIM, K_INV, M, p384_walk::STAGE_A_PROD_DP, p384_walk::MODE_RHO_Z2>(
            GRID, dw.d, dj.view_2t(), wp);
        WALK_CUDA_CHECK(cudaDeviceSynchronize());
        dw.download(gpu_pts, gpu_meta);
    }

    auto cnt = rt.read_counters();

    u32 mismatches = 0u;
    #pragma omp parallel for reduction(+:mismatches) schedule(static)
    for (int wi = 0; wi < static_cast<int>(n_walkers); ++wi) {
        u32 w = static_cast<u32>(wi);
        for (u32 s = 1u; s <= N_STEPS; ++s) {
            (void)p384_ec_cpu::cpu_step_ed448(cpu_pts[w], cpu_meta[w], w, s, jump_tbl,
                                              K - 1u, wp.dp_mask, USE_MONT, false, true, wp.brent_snap_period);
        }
        if (gpu_meta[w] != cpu_meta[w] || gpu_pts[w].inf != cpu_pts[w].inf ||
            (!cpu_pts[w].inf && (gpu_pts[w].x != cpu_pts[w].x || gpu_pts[w].y != cpu_pts[w].y))) {
            ++mismatches;
        }
    }

    WalkVerifyRecord rec{};
    rec.engine = name;
    rec.curve = "ed448";
    rec.tpe = IS_2T ? 2 : 1;
    rec.n_walkers = n_walkers;
    rec.n_steps = N_STEPS;
    rec.walker_steps = static_cast<u64>(n_walkers) * N_STEPS;
    rec.mismatches = mismatches;
    rec.dbl_count = cnt.dbl_count;
    rec.inv_count = cnt.inv_count;
    rec.inf_count = cnt.inf_count;
    rec.escape_count = cnt.escape_count;
    rec.passed = (mismatches == 0u && cnt.dbl_count > 0u && cnt.inv_count > 0u && cnt.inf_count > 0u);
    std::printf("  [%s] %-22s | steps=%7llu | mis=%u | dbl=%llu inv=%llu inf=%llu esc=%llu\n",
                rec.passed ? "PASS" : "FAIL", name.c_str(),
                static_cast<unsigned long long>(rec.walker_steps), mismatches,
                static_cast<unsigned long long>(cnt.dbl_count),
                static_cast<unsigned long long>(cnt.inv_count),
                static_cast<unsigned long long>(cnt.inf_count),
                static_cast<unsigned long long>(cnt.escape_count));
    return rec;
}

template <typename Traits, bool IS_2T>
static WalkVerifyRecord verify_bls381_walk_engine(const std::string& name) {
    constexpr int BDIM = 256;
    constexpr int K_INV = 4;
    constexpr int M = 4;
    constexpr u32 GRID = 2;
    constexpr u32 K = 64;
    constexpr u32 N_STEPS = 64;
    const u32 n_walkers = GRID * (IS_2T ? (BDIM / 2) : BDIM) * M;

    auto jump_tbl = p384_host::build_bls381_points(K, 5005ull);
    auto walkers  = p384_host::build_bls381_points(n_walkers, 6006ull);
    std::vector<u32> meta(n_walkers, 0u);
    inject_corners(walkers, meta, jump_tbl, K - 1u, p384_cpu::bls381::neg);

    auto cpu_pts  = walkers;
    auto cpu_meta = meta;

    p384_host::DevJump12 dj;
    dj.upload(jump_tbl);
    p384_host::DevRuntime rt;
    rt.alloc(4096u, 4096u);

    p384_walk::WalkParams wp{};
    wp.n_walkers = n_walkers;
    wp.k_mask = K - 1u;
    wp.dp_mask = 0xFFFFFFu;
    wp.dp_cap = rt.dp_cap;
    wp.suspect_cap = rt.suspect_cap;
    wp.step_base = 0u;
    wp.n_steps = N_STEPS;
    wp.brent_snap_period = 32u;
    wp.dp_buf = rt.d_dp;
    wp.suspect_buf = rt.d_suspect;
    wp.counters = rt.d_cnt;

    std::vector<p384_ec_cpu::Pt384> gpu_pts;
    std::vector<u32> gpu_meta;

    if constexpr (!IS_2T) {
        p384_host::DevWalk12_1T dw;
        dw.alloc(n_walkers);
        dw.upload(walkers, meta);
        p384_host::launch_walk_1t<Traits, BDIM, K_INV, M, p384_walk::STAGE_A_PROD_DP, p384_walk::MODE_RHO_Z6>(
            GRID, dw.d, dj.view_1t(), wp);
        WALK_CUDA_CHECK(cudaDeviceSynchronize());
        dw.download(gpu_pts, gpu_meta);
    } else {
        p384_host::DevWalk12_2T dw;
        dw.alloc(n_walkers);
        dw.upload(walkers, meta);
        p384_host::launch_walk_2t<Traits, BDIM, K_INV, M, p384_walk::STAGE_A_PROD_DP, p384_walk::MODE_RHO_Z6>(
            GRID, dw.d, dj.view_2t(), wp);
        WALK_CUDA_CHECK(cudaDeviceSynchronize());
        dw.download(gpu_pts, gpu_meta);
    }

    auto cnt = rt.read_counters();

    u32 mismatches = 0u;
    #pragma omp parallel for reduction(+:mismatches) schedule(static)
    for (int wi = 0; wi < static_cast<int>(n_walkers); ++wi) {
        u32 w = static_cast<u32>(wi);
        for (u32 s = 1u; s <= N_STEPS; ++s) {
            (void)p384_ec_cpu::cpu_step_bls381(cpu_pts[w], cpu_meta[w], w, s, jump_tbl,
                                               K - 1u, wp.dp_mask, false, true, wp.brent_snap_period);
        }
        if (gpu_meta[w] != cpu_meta[w] || gpu_pts[w].inf != cpu_pts[w].inf ||
            (!cpu_pts[w].inf && (gpu_pts[w].x != cpu_pts[w].x || gpu_pts[w].y != cpu_pts[w].y))) {
            ++mismatches;
        }
    }

    WalkVerifyRecord rec{};
    rec.engine = name;
    rec.curve = "bls12_381";
    rec.tpe = IS_2T ? 2 : 1;
    rec.n_walkers = n_walkers;
    rec.n_steps = N_STEPS;
    rec.walker_steps = static_cast<u64>(n_walkers) * N_STEPS;
    rec.mismatches = mismatches;
    rec.dbl_count = cnt.dbl_count;
    rec.inv_count = cnt.inv_count;
    rec.inf_count = cnt.inf_count;
    rec.escape_count = cnt.escape_count;
    rec.passed = (mismatches == 0u && cnt.dbl_count > 0u && cnt.inv_count > 0u && cnt.inf_count > 0u);
    std::printf("  [%s] %-22s | steps=%7llu | mis=%u | dbl=%llu inv=%llu inf=%llu esc=%llu\n",
                rec.passed ? "PASS" : "FAIL", name.c_str(),
                static_cast<unsigned long long>(rec.walker_steps), mismatches,
                static_cast<unsigned long long>(cnt.dbl_count),
                static_cast<unsigned long long>(cnt.inv_count),
                static_cast<unsigned long long>(cnt.inf_count),
                static_cast<unsigned long long>(cnt.escape_count));
    return rec;
}

// ============================================================================
// Independent 32-Byte std::memcmp CPU DP Replay Gate (64/64 PASS + Fail-Loud 0-DP)
// ============================================================================

template <typename Traits, bool IS_2T, int CURVE_ID, bool USE_MONT>
static DpReplayRecord run_dp_memcmp_replay_gate(const std::string& name, u32 dp_mask_override = 0x3FFu, u32 n_steps = 128u) {
    // CURVE_ID: 0 = P-384, 1 = Ed448, 2 = BLS12-381
    constexpr int BDIM = 256;
    constexpr int K_INV = 4;
    constexpr int M = 4;
    constexpr u32 GRID = 2;
    constexpr u32 K = 32; // small K so walkers hit 2-cycle escape -> exercises sticky trap_flag in DPs!
    const u32 n_walkers = GRID * (IS_2T ? (BDIM / 2) : BDIM) * M;
    constexpr u32 TARGET_REPLAY = 64u;

    DpReplayRecord rec{};
    rec.engine = name;
    rec.curve = (CURVE_ID == 0) ? "nist_p384" : ((CURVE_ID == 1) ? "ed448" : "bls12_381");
    rec.tpe = IS_2T ? 2 : 1;

    p384_host::DevRuntime rt;
    rt.alloc(16384u, 4096u);

    p384_walk::WalkParams wp{};
    wp.n_walkers = n_walkers;
    wp.k_mask = K - 1u;
    wp.dp_mask = dp_mask_override;
    wp.dp_cap = rt.dp_cap;
    wp.suspect_cap = rt.suspect_cap;
    wp.step_base = 0u;
    wp.n_steps = n_steps;
    wp.brent_snap_period = 64u;
    wp.dp_buf = rt.d_dp;
    wp.suspect_buf = rt.d_suspect;
    wp.counters = rt.d_cnt;

    std::vector<u32> init_meta(n_walkers, 0u);
    std::vector<p384_ec_cpu::Pt384> init384, jump384;
    std::vector<p384_ec_cpu::Pt448> init448, jump448;

    if constexpr (CURVE_ID == 0) {
        jump384 = p384_host::build_p384_points(K, 7101ull, USE_MONT);
        init384 = p384_host::build_p384_points(n_walkers, 7202ull, USE_MONT);
        p384_host::DevJump12 dj; dj.upload(jump384);
        if constexpr (!IS_2T) {
            p384_host::DevWalk12_1T dw; dw.alloc(n_walkers); dw.upload(init384, init_meta);
            p384_host::launch_walk_1t<Traits, BDIM, K_INV, M, p384_walk::STAGE_A_PROD_DP, p384_walk::MODE_RHO_Z2>(GRID, dw.d, dj.view_1t(), wp);
        } else {
            p384_host::DevWalk12_2T dw; dw.alloc(n_walkers); dw.upload(init384, init_meta);
            p384_host::launch_walk_2t<Traits, BDIM, K_INV, M, p384_walk::STAGE_A_PROD_DP, p384_walk::MODE_RHO_Z2>(GRID, dw.d, dj.view_2t(), wp);
        }
    } else if constexpr (CURVE_ID == 1) {
        jump448 = p384_host::build_ed448_points(K, 8101ull, USE_MONT);
        init448 = p384_host::build_ed448_points(n_walkers, 8202ull, USE_MONT);
        p384_host::DevJump14 dj; dj.upload(jump448);
        if constexpr (!IS_2T) {
            p384_host::DevWalk14_1T dw; dw.alloc(n_walkers); dw.upload(init448, init_meta);
            p384_host::launch_walk_1t<Traits, BDIM, K_INV, M, p384_walk::STAGE_A_PROD_DP, p384_walk::MODE_RHO_Z2>(GRID, dw.d, dj.view_1t(), wp);
        } else {
            p384_host::DevWalk14_2T dw; dw.alloc(n_walkers); dw.upload(init448, init_meta);
            p384_host::launch_walk_2t<Traits, BDIM, K_INV, M, p384_walk::STAGE_A_PROD_DP, p384_walk::MODE_RHO_Z2>(GRID, dw.d, dj.view_2t(), wp);
        }
    } else {
        jump384 = p384_host::build_bls381_points(K, 9101ull);
        init384 = p384_host::build_bls381_points(n_walkers, 9202ull);
        p384_host::DevJump12 dj; dj.upload(jump384);
        if constexpr (!IS_2T) {
            p384_host::DevWalk12_1T dw; dw.alloc(n_walkers); dw.upload(init384, init_meta);
            p384_host::launch_walk_1t<Traits, BDIM, K_INV, M, p384_walk::STAGE_A_PROD_DP, p384_walk::MODE_RHO_Z6>(GRID, dw.d, dj.view_1t(), wp);
        } else {
            p384_host::DevWalk12_2T dw; dw.alloc(n_walkers); dw.upload(init384, init_meta);
            p384_host::launch_walk_2t<Traits, BDIM, K_INV, M, p384_walk::STAGE_A_PROD_DP, p384_walk::MODE_RHO_Z6>(GRID, dw.d, dj.view_2t(), wp);
        }
    }
    WALK_CUDA_CHECK(cudaDeviceSynchronize());

    auto cnt = rt.read_counters();
    rec.dp_emitted  = cnt.dp_emitted;
    rec.dp_overflow = cnt.dp_overflow;

    // MANDATORY FAIL-LOUD 0-DP CHECK:
    if (rec.dp_emitted == 0u || rec.dp_overflow != 0u) {
        rec.dp_replay_gate_passed = false;
        std::printf("  [FAIL-LOUD] %-22s | dp_emitted=%u dp_overflow=%u -> dp_replay_gate_passed = false\n",
                    name.c_str(), rec.dp_emitted, rec.dp_overflow);
        return rec;
    }

    auto dps = rt.download_dps(rec.dp_emitted);
    u32 to_check = (rec.dp_emitted < TARGET_REPLAY) ? rec.dp_emitted : TARGET_REPLAY;

    // Pick evenly spaced DPs (including late ones that have sticky trap_flag == 1!)
    u32 mem_ok = 0u, malformed = 0u, trap_seen = 0u;
    for (u32 i = 0; i < to_check; ++i) {
        u32 idx = (i * rec.dp_emitted) / to_check;
        const auto& g = dps[idx];
        if (g.walker_id >= n_walkers || g.step_or_dist_lo == 0u || g.step_or_dist_lo > n_steps ||
            (g.x0 & wp.dp_mask) != 0u || (g.flags & p384_walk::DP_FLAG_Y_PARITY) != 0u ||
            (g.flags & p384_walk::DP_FLAG_IS_INF) != 0u) {
            ++malformed;
            continue;
        }

        p384_ec_cpu::CpuStepResult last{};
        bool on_curve = false;
        bool sym_ok = false;

        if constexpr (CURVE_ID == 0) {
            auto pt = init384[g.walker_id];
            u32 m = init_meta[g.walker_id];
            for (u32 s = 1u; s <= g.step_or_dist_lo; ++s) {
                last = p384_ec_cpu::cpu_step_p384(pt, m, g.walker_id, s, jump384,
                                                  wp.k_mask, wp.dp_mask, USE_MONT, false, true, wp.brent_snap_period);
            }
            auto pt_std = USE_MONT ? p384_ec_cpu::p384::from_mont_pt(pt) : pt;
            on_curve = !pt.inf && p384_ec_cpu::p384::is_on_curve(pt_std);
            sym_ok   = ((pt.y.v[0] & 1u) == 0u);
        } else if constexpr (CURVE_ID == 1) {
            auto pt = init448[g.walker_id];
            u32 m = init_meta[g.walker_id];
            for (u32 s = 1u; s <= g.step_or_dist_lo; ++s) {
                last = p384_ec_cpu::cpu_step_ed448(pt, m, g.walker_id, s, jump448,
                                                   wp.k_mask, wp.dp_mask, USE_MONT, false, true, wp.brent_snap_period);
            }
            auto pt_std = USE_MONT ? p384_ec_cpu::ed448::from_mont_pt(pt) : pt;
            on_curve = !pt.inf && p384_ec_cpu::ed448::is_on_sw(pt_std);
            sym_ok   = ((pt.y.v[0] & 1u) == 0u);
        } else {
            auto pt = init384[g.walker_id];
            u32 m = init_meta[g.walker_id];
            for (u32 s = 1u; s <= g.step_or_dist_lo; ++s) {
                last = p384_ec_cpu::cpu_step_bls381(pt, m, g.walker_id, s, jump384,
                                                    wp.k_mask, wp.dp_mask, false, true, wp.brent_snap_period);
            }
            auto pt_std = p384_ec_cpu::bls381::from_mont_pt(pt);
            on_curve = !pt.inf && p384_ec_cpu::bls381::is_on_curve_std(pt_std);
            auto pt_chk = pt;
            sym_ok   = ((pt.y.v[0] & 1u) == 0u) && (p384_ec_cpu::bls381::canon_z6_mont(pt_chk) == 0u);
        }

        if (last.emitted_dp && on_curve && sym_ok && std::memcmp(&g, &last.dp, sizeof(p384_walk::DpRecord)) == 0) {
            ++mem_ok;
            if ((g.flags & p384_walk::DP_FLAG_TRAP) != 0u) ++trap_seen;
        } else {
            ++malformed;
        }
    }

    rec.replayed = to_check;
    rec.memcmp_pass = mem_ok;
    rec.trap_flag_replayed = trap_seen;
    rec.malformed = malformed;
    rec.dp_replay_gate_passed = (to_check == TARGET_REPLAY && mem_ok == TARGET_REPLAY &&
                                 malformed == 0u && rec.dp_overflow == 0u);
    std::printf("  [%s] %-22s | memcmp=%u/%u | trap_dps=%u | emitted=%u ovf=%u malformed=%u\n",
                rec.dp_replay_gate_passed ? "PASS" : "FAIL", name.c_str(),
                mem_ok, to_check, trap_seen, rec.dp_emitted, rec.dp_overflow, malformed);
    return rec;
}

// ============================================================================
// Active k_confirm_cycles Test (K=16, chunks of 32 steps)
// ============================================================================

template <typename Traits, typename Traits1T, bool IS_2T, int CURVE_ID, bool USE_MONT>
static ConfirmVerifyRecord run_confirm_cycles_test(const std::string& name) {
    constexpr int BDIM = 256;
    constexpr int K_INV = 4;
    constexpr int M = 8;
    constexpr u32 GRID = 4;
    constexpr u32 K = 16;
    constexpr u32 CHUNK = 32;
    constexpr u32 N_CHUNKS = 16; // 512 steps -> > 2M walker-steps
    const u32 n_walkers = GRID * (IS_2T ? (BDIM / 2) : BDIM) * M;

    p384_host::DevRuntime rt;
    rt.alloc(16384u, 16384u);

    p384_walk::WalkParams wp{};
    wp.n_walkers = n_walkers;
    wp.k_mask = K - 1u;
    wp.dp_mask = 0xFFFFFFu;
    wp.dp_cap = rt.dp_cap;
    wp.suspect_cap = rt.suspect_cap;
    wp.n_steps = CHUNK;
    wp.brent_snap_period = CHUNK;
    wp.dp_buf = rt.d_dp;
    wp.suspect_buf = rt.d_suspect;
    wp.counters = rt.d_cnt;

    std::vector<u32> meta(n_walkers, 0u);
    if constexpr (CURVE_ID == 0) {
        auto j = p384_host::build_p384_jump_table(K, 1101ull, USE_MONT);
        auto w = p384_host::build_p384_points(n_walkers, 1202ull, USE_MONT);
        p384_host::DevJump12 dj; dj.upload(j);
        if constexpr (!IS_2T) {
            p384_host::DevWalk12_1T dw; dw.alloc(n_walkers); dw.upload(w, meta);
            for (u32 c = 0; c < N_CHUNKS; ++c) {
                wp.step_base = c * CHUNK;
                p384_host::launch_walk_1t<Traits, BDIM, K_INV, M, p384_walk::STAGE_B_CNT_CONFIRM, p384_walk::MODE_RHO_Z2>(GRID, dw.d, dj.view_1t(), wp);
                p384_host::launch_confirm_cycles<Traits1T>(dw.d, dj.view_1t(), wp, 64u);
            }
        } else {
            p384_host::DevWalk12_2T dw; dw.alloc(n_walkers); dw.upload(w, meta);
            for (u32 c = 0; c < N_CHUNKS; ++c) {
                wp.step_base = c * CHUNK;
                p384_host::launch_walk_2t<Traits, BDIM, K_INV, M, p384_walk::STAGE_B_CNT_CONFIRM, p384_walk::MODE_RHO_Z2>(GRID, dw.d, dj.view_2t(), wp);
                p384_host::launch_confirm_cycles<Traits1T>(dw.d, dj.view_1t(), wp, 64u);
            }
        }
    } else if constexpr (CURVE_ID == 1) {
        auto j = p384_host::build_ed448_jump_table(K, 2101ull, USE_MONT);
        auto w = p384_host::build_ed448_points(n_walkers, 2202ull, USE_MONT);
        p384_host::DevJump14 dj; dj.upload(j);
        if constexpr (!IS_2T) {
            p384_host::DevWalk14_1T dw; dw.alloc(n_walkers); dw.upload(w, meta);
            for (u32 c = 0; c < N_CHUNKS; ++c) {
                wp.step_base = c * CHUNK;
                p384_host::launch_walk_1t<Traits, BDIM, K_INV, M, p384_walk::STAGE_B_CNT_CONFIRM, p384_walk::MODE_RHO_Z2>(GRID, dw.d, dj.view_1t(), wp);
                p384_host::launch_confirm_cycles<Traits1T>(dw.d, dj.view_1t(), wp, 64u);
            }
        } else {
            p384_host::DevWalk14_2T dw; dw.alloc(n_walkers); dw.upload(w, meta);
            for (u32 c = 0; c < N_CHUNKS; ++c) {
                wp.step_base = c * CHUNK;
                p384_host::launch_walk_2t<Traits, BDIM, K_INV, M, p384_walk::STAGE_B_CNT_CONFIRM, p384_walk::MODE_RHO_Z2>(GRID, dw.d, dj.view_2t(), wp);
                p384_host::launch_confirm_cycles<Traits1T>(dw.d, dj.view_1t(), wp, 64u);
            }
        }
    } else {
        auto j = p384_host::build_bls381_jump_table(K, 3101ull);
        auto w = p384_host::build_bls381_points(n_walkers, 3202ull);
        p384_host::DevJump12 dj; dj.upload(j);
        if constexpr (!IS_2T) {
            p384_host::DevWalk12_1T dw; dw.alloc(n_walkers); dw.upload(w, meta);
            for (u32 c = 0; c < N_CHUNKS; ++c) {
                wp.step_base = c * CHUNK;
                p384_host::launch_walk_1t<Traits, BDIM, K_INV, M, p384_walk::STAGE_B_CNT_CONFIRM, p384_walk::MODE_RHO_Z6>(GRID, dw.d, dj.view_1t(), wp);
                p384_host::launch_confirm_cycles<Traits1T>(dw.d, dj.view_1t(), wp, 64u);
            }
        } else {
            p384_host::DevWalk12_2T dw; dw.alloc(n_walkers); dw.upload(w, meta);
            for (u32 c = 0; c < N_CHUNKS; ++c) {
                wp.step_base = c * CHUNK;
                p384_host::launch_walk_2t<Traits, BDIM, K_INV, M, p384_walk::STAGE_B_CNT_CONFIRM, p384_walk::MODE_RHO_Z6>(GRID, dw.d, dj.view_2t(), wp);
                p384_host::launch_confirm_cycles<Traits1T>(dw.d, dj.view_1t(), wp, 64u);
            }
        }
    }
    WALK_CUDA_CHECK(cudaDeviceSynchronize());

    auto cnt = rt.read_counters();
    ConfirmVerifyRecord rec{};
    rec.engine = name;
    rec.curve = (CURVE_ID == 0) ? "nist_p384" : ((CURVE_ID == 1) ? "ed448" : "bls12_381");
    rec.len2 = cnt.confirmed_len2;
    rec.len3 = cnt.confirmed_len3;
    rec.len4 = cnt.confirmed_len4;
    rec.len_gt4 = cnt.confirmed_len_gt4;
    rec.false_pos = cnt.brent_false_positives;
    rec.suspect_overflow = cnt.suspect_overflow;
    rec.passed = (cnt.confirmed_len2 == 0ull && cnt.confirmed_len3 == 0ull &&
                  cnt.confirmed_len4 > 0ull && cnt.suspect_overflow == 0u);
    std::printf("  [%s] %-22s | len2=%llu len3=%llu len4=%llu len>4=%llu fp=%llu ovf=%u\n",
                rec.passed ? "PASS" : "FAIL", name.c_str(),
                static_cast<unsigned long long>(rec.len2),
                static_cast<unsigned long long>(rec.len3),
                static_cast<unsigned long long>(rec.len4),
                static_cast<unsigned long long>(rec.len_gt4),
                static_cast<unsigned long long>(rec.false_pos),
                rec.suspect_overflow);
    return rec;
}

// ============================================================================
// P5-2T P-384 Solinas 100k Bit-Exact Field Verification
// ============================================================================

static bool verify_p384_2t_solinas_100k(u32& out_checks) {
    constexpr u32 N = 100000u;
    std::mt19937_64 rng(0x384275011ull);
    std::vector<p384_field::fe384> ha(N), hb(N), om(N), os(N), oi(N);
    auto rand_fe = [&]() {
        p384_cpu::Fe384 f{};
        for (int i = 0; i < 12; ++i) f.v[i] = static_cast<u32>(rng());
        f = p384_cpu::p384::csub(f);
        p384_field::fe384 g{};
        std::memcpy(&g, f.v.data(), sizeof(g));
        return g;
    };
    // Edge inputs
    p384_cpu::Fe384 zero{}, one = p384_cpu::p384::ONE_STD, p_m1{};
    for (int i = 0; i < 12; ++i) p_m1.v[i] = p384_cpu::p384::P[i];
    p_m1.v[0] -= 1u;
    std::memcpy(&ha[0], zero.v.data(), 48); std::memcpy(&hb[0], zero.v.data(), 48);
    std::memcpy(&ha[1], one.v.data(),  48); std::memcpy(&hb[1], p_m1.v.data(), 48);
    std::memcpy(&ha[2], p_m1.v.data(), 48); std::memcpy(&hb[2], p_m1.v.data(), 48);
    for (u32 i = 3; i < N; ++i) { ha[i] = rand_fe(); hb[i] = rand_fe(); }

    p384_field::fe384 *da, *db, *dm, *ds, *di;
    WALK_CUDA_CHECK(cudaMalloc(&da, N * sizeof(p384_field::fe384)));
    WALK_CUDA_CHECK(cudaMalloc(&db, N * sizeof(p384_field::fe384)));
    WALK_CUDA_CHECK(cudaMalloc(&dm, N * sizeof(p384_field::fe384)));
    WALK_CUDA_CHECK(cudaMalloc(&ds, N * sizeof(p384_field::fe384)));
    WALK_CUDA_CHECK(cudaMalloc(&di, N * sizeof(p384_field::fe384)));
    WALK_CUDA_CHECK(cudaMemcpy(da, ha.data(), N * sizeof(p384_field::fe384), cudaMemcpyHostToDevice));
    WALK_CUDA_CHECK(cudaMemcpy(db, hb.data(), N * sizeof(p384_field::fe384), cudaMemcpyHostToDevice));

    u32 blocks = (2u * N + 255u) / 256u;
    k_test_p384_2t_solinas<<<blocks, 256>>>(da, db, dm, ds, di, N);
    WALK_CUDA_CHECK(cudaDeviceSynchronize());

    WALK_CUDA_CHECK(cudaMemcpy(om.data(), dm, N * sizeof(p384_field::fe384), cudaMemcpyDeviceToHost));
    WALK_CUDA_CHECK(cudaMemcpy(os.data(), ds, N * sizeof(p384_field::fe384), cudaMemcpyDeviceToHost));
    WALK_CUDA_CHECK(cudaMemcpy(oi.data(), di, N * sizeof(p384_field::fe384), cudaMemcpyDeviceToHost));
    cudaFree(da); cudaFree(db); cudaFree(dm); cudaFree(ds); cudaFree(di);

    u32 mis = 0u;
    #pragma omp parallel for reduction(+:mis) schedule(static)
    for (int ii = 0; ii < static_cast<int>(N); ++ii) {
        u32 i = static_cast<u32>(ii);
        p384_cpu::Fe384 a{}, b{}, gm{}, gs{}, gi{};
        std::memcpy(a.v.data(), &ha[i], 48);
        std::memcpy(b.v.data(), &hb[i], 48);
        std::memcpy(gm.v.data(), &om[i], 48);
        std::memcpy(gs.v.data(), &os[i], 48);
        std::memcpy(gi.v.data(), &oi[i], 48);
        if (gm != p384_cpu::p384::mul_solinas(a, b)) ++mis;
        if (gs != p384_cpu::p384::sqr_solinas(a)) ++mis;
        if (p384_cpu::p384::csub(gi) != gi) ++mis;
        if (p384_cpu::is_zero(a)) {
            if (!p384_cpu::is_zero(gi)) ++mis;
        } else {
            if (p384_cpu::p384::mul_solinas(a, gi) != p384_cpu::p384::ONE_STD) ++mis;
        }
    }
    out_checks = 3u * N;
    std::printf("  [%s] p384_2t_solinas (mul/sqr/inv) | %u / %u canonical bit-exact | mis=%u\n",
                mis == 0u ? "PASS" : "FAIL", out_checks - mis, out_checks, mis);
    return mis == 0u;
}

// ============================================================================
// Main Entry Point
// ============================================================================

int main(int argc, char** argv) {
    bool cpu_only = false;
    bool test_zero_dp_fail = false;
    std::string json_out;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) cpu_only = true;
        else if (std::strcmp(argv[i], "--test-zero-dp-fail") == 0) test_zero_dp_fail = true;
        else if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_out = argv[++i];
    }

    if (cpu_only) {
        return run_cpu_only_suite() ? 0 : 1;
    }

    if (test_zero_dp_fail) {
        std::printf("[NEGATIVE TEST] Running mandatory fail-loud 0-DP gate test...\n");
        // Force 0 DPs by running 0 steps (or impossible mask)
        auto rec = run_dp_memcmp_replay_gate<p384_walk::P384Solinas1T, false, 0, false>(
            "p384_1t_solinas_zero_dp", 0xFFFFFFFFu, 0u);
        if (!rec.dp_replay_gate_passed && rec.dp_emitted == 0u) {
            std::printf("[NEGATIVE TEST] Verified: dp_emitted == 0 sets dp_replay_gate_passed = false -> EXIT 1\n");
            return 1;
        }
        std::fprintf(stderr, "ERROR: 0-DP negative test failed to reject!\n");
        return 0; // inverted on purpose if negative test broke; caller expects exit 1!
    }

    if (!run_cpu_only_suite()) return 1;

    cudaDeviceProp prop{};
    WALK_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("\n[GPU] %s (sm_%d%d, %d SMs, L2=%.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize / 1048576.0);

    bool all_ok = true;

    std::printf("\n=== 1. P5-2T P-384 Solinas Field Verification (300,000 canonical checks) ===\n");
    u32 p384_2t_sol_checks = 0u;
    bool sol2t_ok = verify_p384_2t_solinas_100k(p384_2t_sol_checks);
    all_ok &= sol2t_ok;

    std::printf("\n=== 2. Bit-Exact Walk & Injected Corner-Case Verification (All 11 Engines) ===\n");
    std::vector<WalkVerifyRecord> walk_recs;
    walk_recs.push_back(verify_p384_walk_engine<p384_walk::P384Solinas1T,  false, false>("p384_1t_solinas"));
    walk_recs.push_back(verify_p384_walk_engine<p384_walk::P384Mont1281T,  false, true >("p384_1t_mont128"));
    walk_recs.push_back(verify_p384_walk_engine<p384_walk::P384Cios1T,     false, true >("p384_1t_cios"));
    walk_recs.push_back(verify_p384_walk_engine<p384_walk::P384Solinas2T,  true,  false>("p384_2t_solinas"));
    walk_recs.push_back(verify_p384_walk_engine<p384_walk::P384Mont1282T,  true,  true >("p384_2t_mont128"));
    walk_recs.push_back(verify_ed448_walk_engine<p384_walk::Ed448Kar1T,    false, false>("ed448_1t_karatsuba"));
    walk_recs.push_back(verify_ed448_walk_engine<p384_walk::Ed448Mont2241T,false, true >("ed448_1t_mont224"));
    walk_recs.push_back(verify_ed448_walk_engine<p384_walk::Ed448Kar2T,    true,  false>("ed448_2t_karatsuba"));
    walk_recs.push_back(verify_ed448_walk_engine<p384_walk::Ed448Mont2242T,true,  true >("ed448_2t_mont224"));
    walk_recs.push_back(verify_bls381_walk_engine<p384_walk::Bls381Cios1T, false>("bls381_1t_cios_z6"));
    walk_recs.push_back(verify_bls381_walk_engine<p384_walk::Bls381Cios2T, true >("bls381_2t_cios_z6"));
    for (const auto& r : walk_recs) all_ok &= r.passed;

    std::printf("\n=== 3. Active k_confirm_cycles Verification (K=16, len2=0, len3=0, len4>0) ===\n");
    std::vector<ConfirmVerifyRecord> conf_recs;
    conf_recs.push_back(run_confirm_cycles_test<p384_walk::P384Solinas1T, p384_walk::P384Solinas1T, false, 0, false>("p384_1t_solinas"));
    conf_recs.push_back(run_confirm_cycles_test<p384_walk::P384Solinas2T, p384_walk::P384Solinas1T, true,  0, false>("p384_2t_solinas"));
    conf_recs.push_back(run_confirm_cycles_test<p384_walk::Ed448Kar1T,    p384_walk::Ed448Kar1T,    false, 1, false>("ed448_1t_karatsuba"));
    conf_recs.push_back(run_confirm_cycles_test<p384_walk::Ed448Kar2T,    p384_walk::Ed448Kar1T,    true,  1, false>("ed448_2t_karatsuba"));
    conf_recs.push_back(run_confirm_cycles_test<p384_walk::Bls381Cios1T,  p384_walk::Bls381Cios1T,  false, 2, true >("bls381_1t_cios_z6"));
    conf_recs.push_back(run_confirm_cycles_test<p384_walk::Bls381Cios2T,  p384_walk::Bls381Cios1T,  true,  2, true >("bls381_2t_cios_z6"));
    for (const auto& r : conf_recs) all_ok &= r.passed;

    std::printf("\n=== 4. Independent 32-Byte std::memcmp CPU DP Replay (64/64 EACH, 384/384 TOTAL) ===\n");
    std::vector<DpReplayRecord> dp_recs;
    dp_recs.push_back(run_dp_memcmp_replay_gate<p384_walk::P384Solinas1T, false, 0, false>("p384_1t_solinas"));
    dp_recs.push_back(run_dp_memcmp_replay_gate<p384_walk::P384Solinas2T, true,  0, false>("p384_2t_solinas"));
    dp_recs.push_back(run_dp_memcmp_replay_gate<p384_walk::Ed448Kar1T,    false, 1, false>("ed448_1t_karatsuba"));
    dp_recs.push_back(run_dp_memcmp_replay_gate<p384_walk::Ed448Kar2T,    true,  1, false>("ed448_2t_karatsuba"));
    dp_recs.push_back(run_dp_memcmp_replay_gate<p384_walk::Bls381Cios1T,  false, 2, true >("bls381_1t_cios_z6"));
    dp_recs.push_back(run_dp_memcmp_replay_gate<p384_walk::Bls381Cios2T,  true,  2, true >("bls381_2t_cios_z6"));
    for (const auto& r : dp_recs) all_ok &= r.dp_replay_gate_passed;

    std::printf("\n=== 5. Built-In 0-DP Fail-Loud Check ===\n");
    auto neg_rec = run_dp_memcmp_replay_gate<p384_walk::P384Solinas1T, false, 0, false>(
        "p384_zero_dp_negative", 0xFFFFFFFFu, 0u);
    bool zero_dp_rejected = (!neg_rec.dp_replay_gate_passed && neg_rec.dp_emitted == 0u);
    all_ok &= zero_dp_rejected;
    std::printf("  [%s] zero_dp_negative_gate_rejected = %s\n",
                zero_dp_rejected ? "PASS" : "FAIL", zero_dp_rejected ? "true" : "false");

    if (!json_out.empty()) {
        std::ofstream ofs(json_out, std::ios::binary);
        ofs << "{\n"
            << "  \"schema_version\": \"phase2_gate2_verification_v1\",\n"
            << "  \"gpu_name\": \"" << prop.name << "\",\n"
            << "  \"sm_count\": " << prop.multiProcessorCount << ",\n"
            << "  \"l2_cache_bytes\": " << prop.l2CacheSize << ",\n"
            << "  \"p384_2t_solinas_100k_checks\": " << p384_2t_sol_checks << ",\n"
            << "  \"p384_2t_solinas_100k_passed\": " << (sol2t_ok ? "true" : "false") << ",\n"
            << "  \"zero_dp_fail_loud_rejected\": " << (zero_dp_rejected ? "true" : "false") << ",\n"
            << "  \"all_passed\": " << (all_ok ? "true" : "false") << ",\n"
            << "  \"walk_engines\": [\n";
        for (size_t i = 0; i < walk_recs.size(); ++i) {
            const auto& r = walk_recs[i];
            ofs << "    {\"engine\": \"" << r.engine << "\", \"curve\": \"" << r.curve
                << "\", \"threads_per_elem\": " << r.tpe
                << ", \"n_walkers\": " << r.n_walkers
                << ", \"n_steps\": " << r.n_steps
                << ", \"walker_steps\": " << r.walker_steps
                << ", \"mismatches\": " << r.mismatches
                << ", \"dbl_count\": " << r.dbl_count
                << ", \"inv_count\": " << r.inv_count
                << ", \"inf_count\": " << r.inf_count
                << ", \"escape_count\": " << r.escape_count
                << ", \"passed\": " << (r.passed ? "true" : "false") << "}"
                << (i + 1 < walk_recs.size() ? "," : "") << "\n";
        }
        ofs << "  ],\n  \"confirm_cycles\": [\n";
        for (size_t i = 0; i < conf_recs.size(); ++i) {
            const auto& r = conf_recs[i];
            ofs << "    {\"engine\": \"" << r.engine << "\", \"curve\": \"" << r.curve
                << "\", \"len2\": " << r.len2 << ", \"len3\": " << r.len3
                << ", \"len4\": " << r.len4 << ", \"len_gt4\": " << r.len_gt4
                << ", \"false_positives\": " << r.false_pos
                << ", \"suspect_overflow\": " << r.suspect_overflow
                << ", \"passed\": " << (r.passed ? "true" : "false") << "}"
                << (i + 1 < conf_recs.size() ? "," : "") << "\n";
        }
        ofs << "  ],\n  \"dp_memcmp_replays\": [\n";
        for (size_t i = 0; i < dp_recs.size(); ++i) {
            const auto& r = dp_recs[i];
            ofs << "    {\"engine\": \"" << r.engine << "\", \"curve\": \"" << r.curve
                << "\", \"threads_per_elem\": " << r.tpe
                << ", \"dp_emitted\": " << r.dp_emitted
                << ", \"dp_overflow\": " << r.dp_overflow
                << ", \"replayed\": " << r.replayed
                << ", \"memcmp_pass\": " << r.memcmp_pass
                << ", \"trap_flag_replayed\": " << r.trap_flag_replayed
                << ", \"malformed\": " << r.malformed
                << ", \"dp_replay_gate_passed\": " << (r.dp_replay_gate_passed ? "true" : "false") << "}"
                << (i + 1 < dp_recs.size() ? "," : "") << "\n";
        }
        ofs << "  ]\n}\n";
    }

    std::printf("\n[GATE 2 VERIFICATION SUMMARY] %s\n", all_ok ? "ALL PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
