#pragma once

// BLS12-381 G1 (381-bit prime p_381, 3 spare MSBs, j = 0, Z/6 GLV) CUDA/PTX field engines:
//   - 1T 12x u32 CIOS Montgomery (`n0 = 0xFFFCFFFD`, t[13] == 0 by 3 spare MSBs) + 78-product SOS sqr
//   - P5-2T 2-thread sub-warp 12x u32 CIOS Montgomery (6 + 6 limbs/thread, 100% convergent MACs)
//     + streaming 2-thread SOS squaring (111 warp-products vs 144 CIOS)
//   - Windowed Fermat inversion in SMEM (BOTH w=4 [378S+85M, 8 odd entries] AND w=5 [378S+82M, 16 odd entries])
//     with conflict-free SoA shared memory layout (0 B local stack spills!)
//   - Exact Z/6 GLV beta-multiplication (`beta * x mod p_381` in Montgomery domain)

#include <cstdint>
#include <cuda_runtime.h>

namespace bls381_field {

using u32 = uint32_t;
using u64 = uint64_t;

struct fe381 {
    u32 v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11;
};

struct fe381_half {
    u32 v0, v1, v2, v3, v4, v5;
};

inline constexpr u32 BLS_P0  = 0xFFFFAAABu;
inline constexpr u32 BLS_P1  = 0xB9FEFFFFu;
inline constexpr u32 BLS_P2  = 0xB153FFFFu;
inline constexpr u32 BLS_P3  = 0x1EABFFFEu;
inline constexpr u32 BLS_P4  = 0xF6B0F624u;
inline constexpr u32 BLS_P5  = 0x6730D2A0u;
inline constexpr u32 BLS_P6  = 0xF38512BFu;
inline constexpr u32 BLS_P7  = 0x64774B84u;
inline constexpr u32 BLS_P8  = 0x434BACD7u;
inline constexpr u32 BLS_P9  = 0x4B1BA7B6u;
inline constexpr u32 BLS_P10 = 0x397FE69Au;
inline constexpr u32 BLS_P11 = 0x1A0111EAu;

inline constexpr u32 BLS_N0  = 0xFFFCFFFDu;

// beta * R mod p_381 (Z/6 GLV cube root of unity in Montgomery domain)
inline constexpr u32 BLS_BETA_M0  = 0x8671F071u;
inline constexpr u32 BLS_BETA_M1  = 0xCD03C9E4u;
inline constexpr u32 BLS_BETA_M2  = 0x1FCDA5D2u;
inline constexpr u32 BLS_BETA_M3  = 0x5DAB2246u;
inline constexpr u32 BLS_BETA_M4  = 0xD3851B95u;
inline constexpr u32 BLS_BETA_M5  = 0x587042AFu;
inline constexpr u32 BLS_BETA_M6  = 0x01BACB9Eu;
inline constexpr u32 BLS_BETA_M7  = 0x8EB60EBEu;
inline constexpr u32 BLS_BETA_M8  = 0x83D050D2u;
inline constexpr u32 BLS_BETA_M9  = 0x03F97D6Eu;
inline constexpr u32 BLS_BETA_M10 = 0x54638741u;
inline constexpr u32 BLS_BETA_M11 = 0x18F02065u;

#ifdef __CUDACC__

// Compact sliding-window schedules in constant memory (packed: hi nibble = sqrs-1? No, 16-bit pair!)
struct BlsWinStep {
    uint8_t sqrs;
    uint8_t odd_idx;
};

// w=4: 378S + 85M (8 odd entries, initial odd_idx = 6 -> value 13)
__device__ __constant__ static const BlsWinStep kBlsW4Sched[78] = {
    {9,0}, {4,0}, {7,7}, {4,2}, {6,3}, {6,5}, {4,7}, {4,7}, {6,6}, {6,6},
    {6,4}, {3,1}, {7,6}, {4,6}, {6,7}, {5,6}, {4,4}, {8,6}, {6,5}, {3,2},
    {3,1}, {6,6}, {4,3}, {3,1}, {3,0}, {6,3}, {4,3}, {5,4}, {4,3}, {8,4},
    {3,3}, {5,3}, {7,2}, {7,4}, {5,5}, {4,7}, {3,1}, {5,3}, {4,1}, {8,6},
    {5,2}, {2,0}, {9,7}, {5,6}, {3,1}, {8,7}, {3,1}, {7,4}, {9,7}, {4,2},
    {5,5}, {4,7}, {4,7}, {4,7}, {3,3}, {5,5}, {6,2}, {5,4}, {4,7}, {4,7},
    {4,7}, {4,7}, {4,6}, {2,1}, {6,7}, {4,7}, {5,7}, {4,7}, {4,7}, {4,7},
    {4,7}, {4,7}, {4,7}, {4,7}, {3,2}, {4,2}, {4,2}, {5,4}
};

// w=5: 378S + 82M (16 odd entries, initial odd_idx = 6 -> value 13)
__device__ __constant__ static const BlsWinStep kBlsW5Sched[67] = {
    {13, 8}, { 7, 7}, { 4, 2}, { 6, 3}, { 7,11}, { 5,15}, { 5,12}, { 3, 2},
    { 6, 6}, { 6, 4}, { 3, 1}, { 8,13}, { 3, 2}, { 6, 7}, { 6,13}, { 3, 0},
    { 8, 6}, { 7,11}, { 5, 5}, { 6, 6}, { 6,14}, { 4, 4}, { 8,14}, { 4, 6},
    { 7,11}, { 9, 9}, { 5,12}, { 2, 1}, { 7, 2}, { 7, 4}, { 6,11}, { 5,14},
    { 5, 9}, { 5, 9}, { 8, 6}, { 7,10}, { 9, 7}, { 5, 6}, { 3, 1}, { 8, 7},
    { 3, 1}, { 7, 4}, { 9, 7}, { 6,10}, { 6,15}, { 5,15}, { 5,15}, { 4, 6},
    { 3, 1}, { 8,10}, { 7,15}, { 5,15}, { 5,15}, { 4, 7}, { 4, 3}, { 7,15},
    { 5,14}, { 5,15}, { 5,15}, { 5,15}, { 5,15}, { 5,15}, { 5,15}, { 4, 6},
    { 6,10}, { 4, 2}, { 3, 0}
};

// ============================================================================
// 1T Basic BLS12-381 Field Operations (csub_p, add, sub)
// ============================================================================

__device__ __forceinline__ fe381 fe_bls381_csub_p(fe381 a) {
    u32 t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, bw;
    asm(
        "sub.cc.u32  %0,  %13, 0xFFFFAAAB;\n\t"
        "subc.cc.u32 %1,  %14, 0xB9FEFFFF;\n\t"
        "subc.cc.u32 %2,  %15, 0xB153FFFF;\n\t"
        "subc.cc.u32 %3,  %16, 0x1EABFFFE;\n\t"
        "subc.cc.u32 %4,  %17, 0xF6B0F624;\n\t"
        "subc.cc.u32 %5,  %18, 0x6730D2A0;\n\t"
        "subc.cc.u32 %6,  %19, 0xF38512BF;\n\t"
        "subc.cc.u32 %7,  %20, 0x64774B84;\n\t"
        "subc.cc.u32 %8,  %21, 0x434BACD7;\n\t"
        "subc.cc.u32 %9,  %22, 0x4B1BA7B6;\n\t"
        "subc.cc.u32 %10, %23, 0x397FE69A;\n\t"
        "subc.cc.u32 %11, %24, 0x1A0111EA;\n\t"
        "subc.u32    %12, 0,   0;\n\t"
        : "=&r"(t0), "=&r"(t1), "=&r"(t2), "=&r"(t3),
          "=&r"(t4), "=&r"(t5), "=&r"(t6), "=&r"(t7),
          "=&r"(t8), "=&r"(t9), "=&r"(t10), "=&r"(t11), "=&r"(bw)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3),
          "r"(a.v4), "r"(a.v5), "r"(a.v6), "r"(a.v7),
          "r"(a.v8), "r"(a.v9), "r"(a.v10), "r"(a.v11)
    );
    return fe381{
        (a.v0  & bw) | (t0  & ~bw), (a.v1  & bw) | (t1  & ~bw),
        (a.v2  & bw) | (t2  & ~bw), (a.v3  & bw) | (t3  & ~bw),
        (a.v4  & bw) | (t4  & ~bw), (a.v5  & bw) | (t5  & ~bw),
        (a.v6  & bw) | (t6  & ~bw), (a.v7  & bw) | (t7  & ~bw),
        (a.v8  & bw) | (t8  & ~bw), (a.v9  & bw) | (t9  & ~bw),
        (a.v10 & bw) | (t10 & ~bw), (a.v11 & bw) | (t11 & ~bw)
    };
}

// Canonical addition for inputs in [0, p_381): sum < 2*p < 2^382, so 1-pass csub_p is exact!
__device__ __forceinline__ fe381 fe_bls381_add(fe381 a, fe381 b) {
    u32 s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11;
    asm(
        "add.cc.u32  %0,  %12, %24;\n\t"
        "addc.cc.u32 %1,  %13, %25;\n\t"
        "addc.cc.u32 %2,  %14, %26;\n\t"
        "addc.cc.u32 %3,  %15, %27;\n\t"
        "addc.cc.u32 %4,  %16, %28;\n\t"
        "addc.cc.u32 %5,  %17, %29;\n\t"
        "addc.cc.u32 %6,  %18, %30;\n\t"
        "addc.cc.u32 %7,  %19, %31;\n\t"
        "addc.cc.u32 %8,  %20, %32;\n\t"
        "addc.cc.u32 %9,  %21, %33;\n\t"
        "addc.cc.u32 %10, %22, %34;\n\t"
        "addc.u32    %11, %23, %35;\n\t"
        : "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3),
          "=&r"(s4), "=&r"(s5), "=&r"(s6), "=&r"(s7),
          "=&r"(s8), "=&r"(s9), "=&r"(s10), "=&r"(s11)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3),
          "r"(a.v4), "r"(a.v5), "r"(a.v6), "r"(a.v7),
          "r"(a.v8), "r"(a.v9), "r"(a.v10), "r"(a.v11),
          "r"(b.v0), "r"(b.v1), "r"(b.v2), "r"(b.v3),
          "r"(b.v4), "r"(b.v5), "r"(b.v6), "r"(b.v7),
          "r"(b.v8), "r"(b.v9), "r"(b.v10), "r"(b.v11)
    );
    return fe_bls381_csub_p(fe381{s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11});
}

// Canonical subtraction for inputs in [0, p_381): on borrow, add p_381 once!
__device__ __forceinline__ fe381 fe_bls381_sub(fe381 a, fe381 b) {
    u32 d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, bw;
    asm(
        "sub.cc.u32  %0,  %13, %25;\n\t"
        "subc.cc.u32 %1,  %14, %26;\n\t"
        "subc.cc.u32 %2,  %15, %27;\n\t"
        "subc.cc.u32 %3,  %16, %28;\n\t"
        "subc.cc.u32 %4,  %17, %29;\n\t"
        "subc.cc.u32 %5,  %18, %30;\n\t"
        "subc.cc.u32 %6,  %19, %31;\n\t"
        "subc.cc.u32 %7,  %20, %32;\n\t"
        "subc.cc.u32 %8,  %21, %33;\n\t"
        "subc.cc.u32 %9,  %22, %34;\n\t"
        "subc.cc.u32 %10, %23, %35;\n\t"
        "subc.cc.u32 %11, %24, %36;\n\t"
        "subc.u32    %12, 0,   0;\n\t"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3),
          "=&r"(d4), "=&r"(d5), "=&r"(d6), "=&r"(d7),
          "=&r"(d8), "=&r"(d9), "=&r"(d10), "=&r"(d11), "=&r"(bw)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3),
          "r"(a.v4), "r"(a.v5), "r"(a.v6), "r"(a.v7),
          "r"(a.v8), "r"(a.v9), "r"(a.v10), "r"(a.v11),
          "r"(b.v0), "r"(b.v1), "r"(b.v2), "r"(b.v3),
          "r"(b.v4), "r"(b.v5), "r"(b.v6), "r"(b.v7),
          "r"(b.v8), "r"(b.v9), "r"(b.v10), "r"(b.v11)
    );
    asm(
        "add.cc.u32  %0,  %0,  %12;\n\t"
        "addc.cc.u32 %1,  %1,  %13;\n\t"
        "addc.cc.u32 %2,  %2,  %14;\n\t"
        "addc.cc.u32 %3,  %3,  %15;\n\t"
        "addc.cc.u32 %4,  %4,  %16;\n\t"
        "addc.cc.u32 %5,  %5,  %17;\n\t"
        "addc.cc.u32 %6,  %6,  %18;\n\t"
        "addc.cc.u32 %7,  %7,  %19;\n\t"
        "addc.cc.u32 %8,  %8,  %20;\n\t"
        "addc.cc.u32 %9,  %9,  %21;\n\t"
        "addc.cc.u32 %10, %10, %22;\n\t"
        "addc.u32    %11, %11, %23;\n\t"
        : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3),
          "+&r"(d4), "+&r"(d5), "+&r"(d6), "+&r"(d7),
          "+&r"(d8), "+&r"(d9), "+&r"(d10), "+&r"(d11)
        : "r"(BLS_P0 & bw), "r"(BLS_P1 & bw), "r"(BLS_P2 & bw),  "r"(BLS_P3 & bw),
          "r"(BLS_P4 & bw), "r"(BLS_P5 & bw), "r"(BLS_P6 & bw),  "r"(BLS_P7 & bw),
          "r"(BLS_P8 & bw), "r"(BLS_P9 & bw), "r"(BLS_P10 & bw), "r"(BLS_P11 & bw)
    );
    return fe381{d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11};
}

// ============================================================================
// Engine 1: 1T 12x u32 CIOS Montgomery + 78-product SOS Squaring
// Exploits 3 spare MSBs of p_381 (t[13] == 0 unconditionally for inputs < 2*p).
// ============================================================================

__device__ __forceinline__ void bls381_cios_round_ptx_(
        u32& t0, u32& t1, u32& t2, u32& t3, u32& t4, u32& t5,
        u32& t6, u32& t7, u32& t8, u32& t9, u32& t10, u32& t11, u32& t12,
        fe381 a, u32 bi) {
    // 1. t[0..12] += a[0..11] * bi (guaranteed no carry out of t12!)
    asm(
        "mad.lo.cc.u32  %0,  %13, %14, %0;\n\t"
        "madc.lo.cc.u32 %1,  %13, %15, %1;\n\t"
        "madc.lo.cc.u32 %2,  %13, %16, %2;\n\t"
        "madc.lo.cc.u32 %3,  %13, %17, %3;\n\t"
        "madc.lo.cc.u32 %4,  %13, %18, %4;\n\t"
        "madc.lo.cc.u32 %5,  %13, %19, %5;\n\t"
        "madc.lo.cc.u32 %6,  %13, %20, %6;\n\t"
        "madc.lo.cc.u32 %7,  %13, %21, %7;\n\t"
        "madc.lo.cc.u32 %8,  %13, %22, %8;\n\t"
        "madc.lo.cc.u32 %9,  %13, %23, %9;\n\t"
        "madc.lo.cc.u32 %10, %13, %24, %10;\n\t"
        "madc.lo.cc.u32 %11, %13, %25, %11;\n\t"
        "addc.u32       %12, %12, 0;\n\t"
        "mad.hi.cc.u32  %1,  %13, %14, %1;\n\t"
        "madc.hi.cc.u32 %2,  %13, %15, %2;\n\t"
        "madc.hi.cc.u32 %3,  %13, %16, %3;\n\t"
        "madc.hi.cc.u32 %4,  %13, %17, %4;\n\t"
        "madc.hi.cc.u32 %5,  %13, %18, %5;\n\t"
        "madc.hi.cc.u32 %6,  %13, %19, %6;\n\t"
        "madc.hi.cc.u32 %7,  %13, %20, %7;\n\t"
        "madc.hi.cc.u32 %8,  %13, %21, %8;\n\t"
        "madc.hi.cc.u32 %9,  %13, %22, %9;\n\t"
        "madc.hi.cc.u32 %10, %13, %23, %10;\n\t"
        "madc.hi.cc.u32 %11, %13, %24, %11;\n\t"
        "madc.hi.u32    %12, %13, %25, %12;\n\t"
        : "+&r"(t0), "+&r"(t1), "+&r"(t2), "+&r"(t3),
          "+&r"(t4), "+&r"(t5), "+&r"(t6), "+&r"(t7),
          "+&r"(t8), "+&r"(t9), "+&r"(t10), "+&r"(t11), "+&r"(t12)
        : "r"(bi),
          "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3),
          "r"(a.v4), "r"(a.v5), "r"(a.v6), "r"(a.v7),
          "r"(a.v8), "r"(a.v9), "r"(a.v10), "r"(a.v11)
    );
    // 2. m = t0 * n0; t[0..11] = (t[0..12] + m * p) >> 32; t12 = carry_out
    u32 m = t0 * BLS_N0;
    asm(
        "{\n\t"
        ".reg .u32 z0, tc;\n\t"
        "mad.lo.cc.u32  z0,  %13, 0xFFFFAAAB, %0;\n\t"
        "madc.lo.cc.u32 %1,  %13, 0xB9FEFFFF, %1;\n\t"
        "madc.lo.cc.u32 %2,  %13, 0xB153FFFF, %2;\n\t"
        "madc.lo.cc.u32 %3,  %13, 0x1EABFFFE, %3;\n\t"
        "madc.lo.cc.u32 %4,  %13, 0xF6B0F624, %4;\n\t"
        "madc.lo.cc.u32 %5,  %13, 0x6730D2A0, %5;\n\t"
        "madc.lo.cc.u32 %6,  %13, 0xF38512BF, %6;\n\t"
        "madc.lo.cc.u32 %7,  %13, 0x64774B84, %7;\n\t"
        "madc.lo.cc.u32 %8,  %13, 0x434BACD7, %8;\n\t"
        "madc.lo.cc.u32 %9,  %13, 0x4B1BA7B6, %9;\n\t"
        "madc.lo.cc.u32 %10, %13, 0x397FE69A, %10;\n\t"
        "madc.lo.cc.u32 %11, %13, 0x1A0111EA, %11;\n\t"
        "addc.cc.u32    %12, %12, 0;\n\t"
        "addc.u32       tc,  0,   0;\n\t"
        "mad.hi.cc.u32  %0,  %13, 0xFFFFAAAB, %1;\n\t"
        "madc.hi.cc.u32 %1,  %13, 0xB9FEFFFF, %2;\n\t"
        "madc.hi.cc.u32 %2,  %13, 0xB153FFFF, %3;\n\t"
        "madc.hi.cc.u32 %3,  %13, 0x1EABFFFE, %4;\n\t"
        "madc.hi.cc.u32 %4,  %13, 0xF6B0F624, %5;\n\t"
        "madc.hi.cc.u32 %5,  %13, 0x6730D2A0, %6;\n\t"
        "madc.hi.cc.u32 %6,  %13, 0xF38512BF, %7;\n\t"
        "madc.hi.cc.u32 %7,  %13, 0x64774B84, %8;\n\t"
        "madc.hi.cc.u32 %8,  %13, 0x434BACD7, %9;\n\t"
        "madc.hi.cc.u32 %9,  %13, 0x4B1BA7B6, %10;\n\t"
        "madc.hi.cc.u32 %10, %13, 0x397FE69A, %11;\n\t"
        "madc.hi.cc.u32 %11, %13, 0x1A0111EA, %12;\n\t"
        "addc.u32       %12, tc,  0;\n\t"
        "}\n\t"
        : "+&r"(t0), "+&r"(t1), "+&r"(t2), "+&r"(t3),
          "+&r"(t4), "+&r"(t5), "+&r"(t6), "+&r"(t7),
          "+&r"(t8), "+&r"(t9), "+&r"(t10), "+&r"(t11), "+&r"(t12)
        : "r"(m)
    );
}

__device__ __forceinline__ fe381 fe_bls381_mul(fe381 a, fe381 b) {
    u32 t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u, t4 = 0u, t5 = 0u;
    u32 t6 = 0u, t7 = 0u, t8 = 0u, t9 = 0u, t10 = 0u, t11 = 0u, t12 = 0u;
    bls381_cios_round_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, a, b.v0);
    bls381_cios_round_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, a, b.v1);
    bls381_cios_round_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, a, b.v2);
    bls381_cios_round_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, a, b.v3);
    bls381_cios_round_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, a, b.v4);
    bls381_cios_round_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, a, b.v5);
    bls381_cios_round_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, a, b.v6);
    bls381_cios_round_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, a, b.v7);
    bls381_cios_round_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, a, b.v8);
    bls381_cios_round_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, a, b.v9);
    bls381_cios_round_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, a, b.v10);
    bls381_cios_round_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, a, b.v11);
    return fe_bls381_csub_p(fe381{t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11});
}

// 1T Dedicated 78-product squaring + 12-round SOS reduction (222 products vs 288!)
__device__ __forceinline__ void bls381_sos_step_ptx_(
        u32& w0, u32& w1, u32& w2, u32& w3, u32& w4, u32& w5,
        u32& w6, u32& w7, u32& w8, u32& w9, u32& w10, u32& w11,
        u32 next_u, u32& carry_top) {
    u32 m = w0 * BLS_N0;
    asm(
        "{\n\t"
        ".reg .u32 z0, c1, c2;\n\t"
        "mad.lo.cc.u32  z0,  %13, 0xFFFFAAAB, %0;\n\t"
        "madc.lo.cc.u32 %1,  %13, 0xB9FEFFFF, %1;\n\t"
        "madc.lo.cc.u32 %2,  %13, 0xB153FFFF, %2;\n\t"
        "madc.lo.cc.u32 %3,  %13, 0x1EABFFFE, %3;\n\t"
        "madc.lo.cc.u32 %4,  %13, 0xF6B0F624, %4;\n\t"
        "madc.lo.cc.u32 %5,  %13, 0x6730D2A0, %5;\n\t"
        "madc.lo.cc.u32 %6,  %13, 0xF38512BF, %6;\n\t"
        "madc.lo.cc.u32 %7,  %13, 0x64774B84, %7;\n\t"
        "madc.lo.cc.u32 %8,  %13, 0x434BACD7, %8;\n\t"
        "madc.lo.cc.u32 %9,  %13, 0x4B1BA7B6, %9;\n\t"
        "madc.lo.cc.u32 %10, %13, 0x397FE69A, %10;\n\t"
        "madc.lo.cc.u32 %11, %13, 0x1A0111EA, %11;\n\t"
        "addc.u32       c1,  0,   0;\n\t"
        "mad.hi.cc.u32  %0,  %13, 0xFFFFAAAB, %1;\n\t"
        "madc.hi.cc.u32 %1,  %13, 0xB9FEFFFF, %2;\n\t"
        "madc.hi.cc.u32 %2,  %13, 0xB153FFFF, %3;\n\t"
        "madc.hi.cc.u32 %3,  %13, 0x1EABFFFE, %4;\n\t"
        "madc.hi.cc.u32 %4,  %13, 0xF6B0F624, %5;\n\t"
        "madc.hi.cc.u32 %5,  %13, 0x6730D2A0, %6;\n\t"
        "madc.hi.cc.u32 %6,  %13, 0xF38512BF, %7;\n\t"
        "madc.hi.cc.u32 %7,  %13, 0x64774B84, %8;\n\t"
        "madc.hi.cc.u32 %8,  %13, 0x434BACD7, %9;\n\t"
        "madc.hi.cc.u32 %9,  %13, 0x4B1BA7B6, %10;\n\t"
        "madc.hi.cc.u32 %10, %13, 0x397FE69A, %11;\n\t"
        "madc.hi.cc.u32 %11, %13, 0x1A0111EA, %14;\n\t"
        "addc.u32       c2,  0,   0;\n\t"
        "add.cc.u32     %11, %11, c1;\n\t"
        "addc.u32       c2,  c2,  0;\n\t"
        "add.cc.u32     %11, %11, %12;\n\t"
        "addc.u32       %12, c2,  0;\n\t"
        "}\n\t"
        : "+&r"(w0), "+&r"(w1), "+&r"(w2), "+&r"(w3),
          "+&r"(w4), "+&r"(w5), "+&r"(w6), "+&r"(w7),
          "+&r"(w8), "+&r"(w9), "+&r"(w10), "+&r"(w11), "+&r"(carry_top)
        : "r"(m), "r"(next_u)
    );
}

__device__ __forceinline__ void bls381_sqr768_ptx_(
        fe381 a,
        u32& t0,  u32& t1,  u32& t2,  u32& t3,  u32& t4,  u32& t5,
        u32& t6,  u32& t7,  u32& t8,  u32& t9,  u32& t10, u32& t11,
        u32& t12, u32& t13, u32& t14, u32& t15, u32& t16, u32& t17,
        u32& t18, u32& t19, u32& t20, u32& t21, u32& t22, u32& t23) {
    // Row 0..4 cross products
    asm(
        "mul.lo.u32     %0,  %12, %13;\n\t"
        "mul.hi.u32     %1,  %12, %13;\n\t"
        "mul.hi.u32     %2,  %12, %14;\n\t"
        "mul.hi.u32     %3,  %12, %15;\n\t"
        "mul.hi.u32     %4,  %12, %16;\n\t"
        "mul.hi.u32     %5,  %12, %17;\n\t"
        "mul.hi.u32     %6,  %12, %18;\n\t"
        "mul.hi.u32     %7,  %12, %19;\n\t"
        "mul.hi.u32     %8,  %12, %20;\n\t"
        "mul.hi.u32     %9,  %12, %21;\n\t"
        "mul.hi.u32     %10, %12, %22;\n\t"
        "mul.hi.u32     %11, %12, %23;\n\t"
        "mad.lo.cc.u32  %1,  %12, %14, %1;\n\t"
        "madc.lo.cc.u32 %2,  %12, %15, %2;\n\t"
        "madc.lo.cc.u32 %3,  %12, %16, %3;\n\t"
        "madc.lo.cc.u32 %4,  %12, %17, %4;\n\t"
        "madc.lo.cc.u32 %5,  %12, %18, %5;\n\t"
        "madc.lo.cc.u32 %6,  %12, %19, %6;\n\t"
        "madc.lo.cc.u32 %7,  %12, %20, %7;\n\t"
        "madc.lo.cc.u32 %8,  %12, %21, %8;\n\t"
        "madc.lo.cc.u32 %9,  %12, %22, %9;\n\t"
        "madc.lo.cc.u32 %10, %12, %23, %10;\n\t"
        "addc.u32       %11, %11, 0;\n\t"
        : "=&r"(t1), "=&r"(t2), "=&r"(t3), "=&r"(t4),
          "=&r"(t5), "=&r"(t6), "=&r"(t7), "=&r"(t8),
          "=&r"(t9), "=&r"(t10), "=&r"(t11), "=&r"(t12)
        : "r"(a.v0),
          "r"(a.v1), "r"(a.v2), "r"(a.v3), "r"(a.v4), "r"(a.v5),
          "r"(a.v6), "r"(a.v7), "r"(a.v8), "r"(a.v9), "r"(a.v10), "r"(a.v11)
    );
    asm(
        "mad.lo.cc.u32  %0,  %11, %12, %0;\n\t"
        "madc.lo.cc.u32 %1,  %11, %13, %1;\n\t"
        "madc.lo.cc.u32 %2,  %11, %14, %2;\n\t"
        "madc.lo.cc.u32 %3,  %11, %15, %3;\n\t"
        "madc.lo.cc.u32 %4,  %11, %16, %4;\n\t"
        "madc.lo.cc.u32 %5,  %11, %17, %5;\n\t"
        "madc.lo.cc.u32 %6,  %11, %18, %6;\n\t"
        "madc.lo.cc.u32 %7,  %11, %19, %7;\n\t"
        "madc.lo.cc.u32 %8,  %11, %20, %8;\n\t"
        "madc.lo.cc.u32 %9,  %11, %21, %9;\n\t"
        "addc.u32       %10, 0,   0;\n\t"
        "mad.hi.cc.u32  %1,  %11, %12, %1;\n\t"
        "madc.hi.cc.u32 %2,  %11, %13, %2;\n\t"
        "madc.hi.cc.u32 %3,  %11, %14, %3;\n\t"
        "madc.hi.cc.u32 %4,  %11, %15, %4;\n\t"
        "madc.hi.cc.u32 %5,  %11, %16, %5;\n\t"
        "madc.hi.cc.u32 %6,  %11, %17, %6;\n\t"
        "madc.hi.cc.u32 %7,  %11, %18, %7;\n\t"
        "madc.hi.cc.u32 %8,  %11, %19, %8;\n\t"
        "madc.hi.cc.u32 %9,  %11, %20, %9;\n\t"
        "madc.hi.u32    %10, %11, %21, %10;\n\t"
        : "+&r"(t3), "+&r"(t4), "+&r"(t5), "+&r"(t6), "+&r"(t7),
          "+&r"(t8), "+&r"(t9), "+&r"(t10), "+&r"(t11), "+&r"(t12), "=&r"(t13)
        : "r"(a.v1),
          "r"(a.v2), "r"(a.v3), "r"(a.v4), "r"(a.v5), "r"(a.v6),
          "r"(a.v7), "r"(a.v8), "r"(a.v9), "r"(a.v10), "r"(a.v11)
    );
    asm(
        "mad.lo.cc.u32  %0, %10, %11, %0;\n\t"
        "madc.lo.cc.u32 %1, %10, %12, %1;\n\t"
        "madc.lo.cc.u32 %2, %10, %13, %2;\n\t"
        "madc.lo.cc.u32 %3, %10, %14, %3;\n\t"
        "madc.lo.cc.u32 %4, %10, %15, %4;\n\t"
        "madc.lo.cc.u32 %5, %10, %16, %5;\n\t"
        "madc.lo.cc.u32 %6, %10, %17, %6;\n\t"
        "madc.lo.cc.u32 %7, %10, %18, %7;\n\t"
        "madc.lo.cc.u32 %8, %10, %19, %8;\n\t"
        "addc.u32       %9, 0,   0;\n\t"
        "mad.hi.cc.u32  %1, %10, %11, %1;\n\t"
        "madc.hi.cc.u32 %2, %10, %12, %2;\n\t"
        "madc.hi.cc.u32 %3, %10, %13, %3;\n\t"
        "madc.hi.cc.u32 %4, %10, %14, %4;\n\t"
        "madc.hi.cc.u32 %5, %10, %15, %5;\n\t"
        "madc.hi.cc.u32 %6, %10, %16, %6;\n\t"
        "madc.hi.cc.u32 %7, %10, %17, %7;\n\t"
        "madc.hi.cc.u32 %8, %10, %18, %8;\n\t"
        "madc.hi.u32    %9, %10, %19, %9;\n\t"
        : "+&r"(t5), "+&r"(t6), "+&r"(t7), "+&r"(t8), "+&r"(t9),
          "+&r"(t10), "+&r"(t11), "+&r"(t12), "+&r"(t13), "=&r"(t14)
        : "r"(a.v2),
          "r"(a.v3), "r"(a.v4), "r"(a.v5), "r"(a.v6),
          "r"(a.v7), "r"(a.v8), "r"(a.v9), "r"(a.v10), "r"(a.v11)
    );
    asm(
        "mad.lo.cc.u32  %0, %9, %10, %0;\n\t"
        "madc.lo.cc.u32 %1, %9, %11, %1;\n\t"
        "madc.lo.cc.u32 %2, %9, %12, %2;\n\t"
        "madc.lo.cc.u32 %3, %9, %13, %3;\n\t"
        "madc.lo.cc.u32 %4, %9, %14, %4;\n\t"
        "madc.lo.cc.u32 %5, %9, %15, %5;\n\t"
        "madc.lo.cc.u32 %6, %9, %16, %6;\n\t"
        "madc.lo.cc.u32 %7, %9, %17, %7;\n\t"
        "addc.u32       %8, 0,  0;\n\t"
        "mad.hi.cc.u32  %1, %9, %10, %1;\n\t"
        "madc.hi.cc.u32 %2, %9, %11, %2;\n\t"
        "madc.hi.cc.u32 %3, %9, %12, %3;\n\t"
        "madc.hi.cc.u32 %4, %9, %13, %4;\n\t"
        "madc.hi.cc.u32 %5, %9, %14, %5;\n\t"
        "madc.hi.cc.u32 %6, %9, %15, %6;\n\t"
        "madc.hi.cc.u32 %7, %9, %16, %7;\n\t"
        "madc.hi.u32    %8, %9, %17, %8;\n\t"
        : "+&r"(t7), "+&r"(t8), "+&r"(t9), "+&r"(t10),
          "+&r"(t11), "+&r"(t12), "+&r"(t13), "+&r"(t14), "=&r"(t15)
        : "r"(a.v3),
          "r"(a.v4), "r"(a.v5), "r"(a.v6), "r"(a.v7),
          "r"(a.v8), "r"(a.v9), "r"(a.v10), "r"(a.v11)
    );
    asm(
        "mad.lo.cc.u32  %0, %8, %9,  %0;\n\t"
        "madc.lo.cc.u32 %1, %8, %10, %1;\n\t"
        "madc.lo.cc.u32 %2, %8, %11, %2;\n\t"
        "madc.lo.cc.u32 %3, %8, %12, %3;\n\t"
        "madc.lo.cc.u32 %4, %8, %13, %4;\n\t"
        "madc.lo.cc.u32 %5, %8, %14, %5;\n\t"
        "madc.lo.cc.u32 %6, %8, %15, %6;\n\t"
        "addc.u32       %7, 0,  0;\n\t"
        "mad.hi.cc.u32  %1, %8, %9,  %1;\n\t"
        "madc.hi.cc.u32 %2, %8, %10, %2;\n\t"
        "madc.hi.cc.u32 %3, %8, %11, %3;\n\t"
        "madc.hi.cc.u32 %4, %8, %12, %4;\n\t"
        "madc.hi.cc.u32 %5, %8, %13, %5;\n\t"
        "madc.hi.cc.u32 %6, %8, %14, %6;\n\t"
        "madc.hi.u32    %7, %8, %15, %7;\n\t"
        : "+&r"(t9), "+&r"(t10), "+&r"(t11), "+&r"(t12),
          "+&r"(t13), "+&r"(t14), "+&r"(t15), "=&r"(t16)
        : "r"(a.v4),
          "r"(a.v5), "r"(a.v6), "r"(a.v7), "r"(a.v8),
          "r"(a.v9), "r"(a.v10), "r"(a.v11)
    );
    asm(
        "mad.lo.cc.u32  %0,  %12, %13, %0;\n\t"
        "madc.lo.cc.u32 %1,  %12, %14, %1;\n\t"
        "madc.lo.cc.u32 %2,  %12, %15, %2;\n\t"
        "madc.lo.cc.u32 %3,  %12, %16, %3;\n\t"
        "madc.lo.cc.u32 %4,  %12, %17, %4;\n\t"
        "madc.lo.cc.u32 %5,  %12, %18, %5;\n\t"
        "addc.u32       %6,  0,   0;\n\t"
        "mad.hi.cc.u32  %1,  %12, %13, %1;\n\t"
        "madc.hi.cc.u32 %2,  %12, %14, %2;\n\t"
        "madc.hi.cc.u32 %3,  %12, %15, %3;\n\t"
        "madc.hi.cc.u32 %4,  %12, %16, %4;\n\t"
        "madc.hi.cc.u32 %5,  %12, %17, %5;\n\t"
        "madc.hi.u32    %6,  %12, %18, %6;\n\t"
        "mad.lo.cc.u32  %2,  %13, %14, %2;\n\t"
        "madc.lo.cc.u32 %3,  %13, %15, %3;\n\t"
        "madc.lo.cc.u32 %4,  %13, %16, %4;\n\t"
        "madc.lo.cc.u32 %5,  %13, %17, %5;\n\t"
        "madc.lo.cc.u32 %6,  %13, %18, %6;\n\t"
        "addc.u32       %7,  0,   0;\n\t"
        "mad.hi.cc.u32  %3,  %13, %14, %3;\n\t"
        "madc.hi.cc.u32 %4,  %13, %15, %4;\n\t"
        "madc.hi.cc.u32 %5,  %13, %16, %5;\n\t"
        "madc.hi.cc.u32 %6,  %13, %17, %6;\n\t"
        "madc.hi.u32    %7,  %13, %18, %7;\n\t"
        "mad.lo.cc.u32  %4,  %14, %15, %4;\n\t"
        "madc.lo.cc.u32 %5,  %14, %16, %5;\n\t"
        "madc.lo.cc.u32 %6,  %14, %17, %6;\n\t"
        "madc.lo.cc.u32 %7,  %14, %18, %7;\n\t"
        "addc.u32       %8,  0,   0;\n\t"
        "mad.hi.cc.u32  %5,  %14, %15, %5;\n\t"
        "madc.hi.cc.u32 %6,  %14, %16, %6;\n\t"
        "madc.hi.cc.u32 %7,  %14, %17, %7;\n\t"
        "madc.hi.u32    %8,  %14, %18, %8;\n\t"
        "mad.lo.cc.u32  %6,  %15, %16, %6;\n\t"
        "madc.lo.cc.u32 %7,  %15, %17, %7;\n\t"
        "madc.lo.cc.u32 %8,  %15, %18, %8;\n\t"
        "addc.u32       %9,  0,   0;\n\t"
        "mad.hi.cc.u32  %7,  %15, %16, %7;\n\t"
        "madc.hi.cc.u32 %8,  %15, %17, %8;\n\t"
        "madc.hi.u32    %9,  %15, %18, %9;\n\t"
        "mad.lo.cc.u32  %8,  %16, %17, %8;\n\t"
        "madc.lo.cc.u32 %9,  %16, %18, %9;\n\t"
        "addc.u32       %10, 0,   0;\n\t"
        "mad.hi.cc.u32  %9,  %16, %17, %9;\n\t"
        "madc.hi.u32    %10, %16, %18, %10;\n\t"
        "mad.lo.cc.u32  %10, %17, %18, %10;\n\t"
        "madc.hi.u32    %11, %17, %18, 0;\n\t"
        : "+&r"(t11), "+&r"(t12), "+&r"(t13), "+&r"(t14), "+&r"(t15), "+&r"(t16),
          "=&r"(t17), "=&r"(t18), "=&r"(t19), "=&r"(t20), "=&r"(t21), "=&r"(t22)
        : "r"(a.v5), "r"(a.v6), "r"(a.v7), "r"(a.v8), "r"(a.v9), "r"(a.v10), "r"(a.v11)
    );
    asm(
        "add.cc.u32  %0,  %0,  %0;\n\t"
        "addc.cc.u32 %1,  %1,  %1;\n\t"
        "addc.cc.u32 %2,  %2,  %2;\n\t"
        "addc.cc.u32 %3,  %3,  %3;\n\t"
        "addc.cc.u32 %4,  %4,  %4;\n\t"
        "addc.cc.u32 %5,  %5,  %5;\n\t"
        "addc.cc.u32 %6,  %6,  %6;\n\t"
        "addc.cc.u32 %7,  %7,  %7;\n\t"
        "addc.cc.u32 %8,  %8,  %8;\n\t"
        "addc.cc.u32 %9,  %9,  %9;\n\t"
        "addc.cc.u32 %10, %10, %10;\n\t"
        "addc.cc.u32 %11, %11, %11;\n\t"
        "addc.cc.u32 %12, %12, %12;\n\t"
        "addc.cc.u32 %13, %13, %13;\n\t"
        "addc.cc.u32 %14, %14, %14;\n\t"
        "addc.cc.u32 %15, %15, %15;\n\t"
        "addc.cc.u32 %16, %16, %16;\n\t"
        "addc.cc.u32 %17, %17, %17;\n\t"
        "addc.cc.u32 %18, %18, %18;\n\t"
        "addc.cc.u32 %19, %19, %19;\n\t"
        "addc.cc.u32 %20, %20, %20;\n\t"
        "addc.cc.u32 %21, %21, %21;\n\t"
        "addc.u32    %22, 0,   0;\n\t"
        : "+&r"(t1),  "+&r"(t2),  "+&r"(t3),  "+&r"(t4),  "+&r"(t5),  "+&r"(t6),
          "+&r"(t7),  "+&r"(t8),  "+&r"(t9),  "+&r"(t10), "+&r"(t11), "+&r"(t12),
          "+&r"(t13), "+&r"(t14), "+&r"(t15), "+&r"(t16), "+&r"(t17), "+&r"(t18),
          "+&r"(t19), "+&r"(t20), "+&r"(t21), "+&r"(t22), "=&r"(t23)
    );
    u32 c_mid;
    asm(
        "mul.lo.u32     %0,  %13, %13;\n\t"
        "mad.hi.cc.u32  %1,  %13, %13, %1;\n\t"
        "madc.lo.cc.u32 %2,  %14, %14, %2;\n\t"
        "madc.hi.cc.u32 %3,  %14, %14, %3;\n\t"
        "madc.lo.cc.u32 %4,  %15, %15, %4;\n\t"
        "madc.hi.cc.u32 %5,  %15, %15, %5;\n\t"
        "madc.lo.cc.u32 %6,  %16, %16, %6;\n\t"
        "madc.hi.cc.u32 %7,  %16, %16, %7;\n\t"
        "madc.lo.cc.u32 %8,  %17, %17, %8;\n\t"
        "madc.hi.cc.u32 %9,  %17, %17, %9;\n\t"
        "madc.lo.cc.u32 %10, %18, %18, %10;\n\t"
        "madc.hi.cc.u32 %11, %18, %18, %11;\n\t"
        "addc.u32       %12, 0,   0;\n\t"
        : "=&r"(t0),  "+&r"(t1),  "+&r"(t2),  "+&r"(t3),
          "+&r"(t4),  "+&r"(t5),  "+&r"(t6),  "+&r"(t7),
          "+&r"(t8),  "+&r"(t9),  "+&r"(t10), "+&r"(t11), "=&r"(c_mid)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3), "r"(a.v4), "r"(a.v5)
    );
    asm(
        "add.cc.u32     %0,  %0,  %12;\n\t"
        "addc.cc.u32    %1,  %1,  0;\n\t"
        "addc.cc.u32    %2,  %2,  0;\n\t"
        "addc.cc.u32    %3,  %3,  0;\n\t"
        "addc.cc.u32    %4,  %4,  0;\n\t"
        "addc.cc.u32    %5,  %5,  0;\n\t"
        "addc.cc.u32    %6,  %6,  0;\n\t"
        "addc.cc.u32    %7,  %7,  0;\n\t"
        "addc.cc.u32    %8,  %8,  0;\n\t"
        "addc.cc.u32    %9,  %9,  0;\n\t"
        "addc.cc.u32    %10, %10, 0;\n\t"
        "addc.u32       %11, %11, 0;\n\t"
        "mad.lo.cc.u32  %0,  %13, %13, %0;\n\t"
        "madc.hi.cc.u32 %1,  %13, %13, %1;\n\t"
        "madc.lo.cc.u32 %2,  %14, %14, %2;\n\t"
        "madc.hi.cc.u32 %3,  %14, %14, %3;\n\t"
        "madc.lo.cc.u32 %4,  %15, %15, %4;\n\t"
        "madc.hi.cc.u32 %5,  %15, %15, %5;\n\t"
        "madc.lo.cc.u32 %6,  %16, %16, %6;\n\t"
        "madc.hi.cc.u32 %7,  %16, %16, %7;\n\t"
        "madc.lo.cc.u32 %8,  %17, %17, %8;\n\t"
        "madc.hi.cc.u32 %9,  %17, %17, %9;\n\t"
        "madc.lo.cc.u32 %10, %18, %18, %10;\n\t"
        "madc.hi.u32    %11, %18, %18, %11;\n\t"
        : "+&r"(t12), "+&r"(t13), "+&r"(t14), "+&r"(t15),
          "+&r"(t16), "+&r"(t17), "+&r"(t18), "+&r"(t19),
          "+&r"(t20), "+&r"(t21), "+&r"(t22), "+&r"(t23)
        : "r"(c_mid), "r"(a.v6), "r"(a.v7), "r"(a.v8), "r"(a.v9), "r"(a.v10), "r"(a.v11)
    );
}

__device__ __forceinline__ fe381 fe_bls381_sqr(fe381 a) {
    u32 t0,  t1,  t2,  t3,  t4,  t5,  t6,  t7,  t8,  t9,  t10, t11;
    u32 t12, t13, t14, t15, t16, t17, t18, t19, t20, t21, t22, t23;
    bls381_sqr768_ptx_(a, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11,
                       t12, t13, t14, t15, t16, t17, t18, t19, t20, t21, t22, t23);
    u32 carry_top = 0u;
    bls381_sos_step_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, carry_top);
    bls381_sos_step_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t13, carry_top);
    bls381_sos_step_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t14, carry_top);
    bls381_sos_step_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t15, carry_top);
    bls381_sos_step_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t16, carry_top);
    bls381_sos_step_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t17, carry_top);
    bls381_sos_step_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t18, carry_top);
    bls381_sos_step_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t19, carry_top);
    bls381_sos_step_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t20, carry_top);
    bls381_sos_step_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t21, carry_top);
    bls381_sos_step_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t22, carry_top);
    bls381_sos_step_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t23, carry_top);
    return fe_bls381_csub_p(fe381{t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11});
}

// Z/6 GLV beta-multiplication in Montgomery domain
__device__ __forceinline__ fe381 fe_bls381_mul_beta(fe381 a) {
    fe381 beta_m{
        BLS_BETA_M0, BLS_BETA_M1, BLS_BETA_M2,  BLS_BETA_M3,
        BLS_BETA_M4, BLS_BETA_M5, BLS_BETA_M6,  BLS_BETA_M7,
        BLS_BETA_M8, BLS_BETA_M9, BLS_BETA_M10, BLS_BETA_M11
    };
    return fe_bls381_mul(a, beta_m);
}

// Conflict-free SoA shared memory helpers for 1T windowed inversion
// Layout: smem_base[(entry * 12 + limb) * stride + slot] -> 0 bank conflicts!
__device__ __forceinline__ void bls381_smem_store_1t_(
        u32* __restrict__ smem, int entry, int slot, int stride, fe381 a) {
    int base = (entry * 12) * stride + slot;
    smem[base + 0 * stride]  = a.v0;  smem[base + 1 * stride]  = a.v1;
    smem[base + 2 * stride]  = a.v2;  smem[base + 3 * stride]  = a.v3;
    smem[base + 4 * stride]  = a.v4;  smem[base + 5 * stride]  = a.v5;
    smem[base + 6 * stride]  = a.v6;  smem[base + 7 * stride]  = a.v7;
    smem[base + 8 * stride]  = a.v8;  smem[base + 9 * stride]  = a.v9;
    smem[base + 10 * stride] = a.v10; smem[base + 11 * stride] = a.v11;
}

__device__ __forceinline__ fe381 bls381_smem_load_1t_(
        const u32* __restrict__ smem, int entry, int slot, int stride) {
    int base = (entry * 12) * stride + slot;
    return fe381{
        smem[base + 0 * stride],  smem[base + 1 * stride],
        smem[base + 2 * stride],  smem[base + 3 * stride],
        smem[base + 4 * stride],  smem[base + 5 * stride],
        smem[base + 6 * stride],  smem[base + 7 * stride],
        smem[base + 8 * stride],  smem[base + 9 * stride],
        smem[base + 10 * stride], smem[base + 11 * stride]
    };
}

// 1T Windowed Fermat inversion in SMEM (W=4 -> 8 entries = 384 B/thr; W=5 -> 16 entries = 768 B/thr)
template <int W>
__device__ __forceinline__ fe381 fe_bls381_inv_smem(
        fe381 a, u32* __restrict__ smem, int slot, int stride) {
    static_assert(W == 4 || W == 5, "Supported BLS12-381 Fermat window widths: W=4 or W=5");
    constexpr int N_ODD = (W == 4) ? 8 : 16;
    constexpr int N_STEPS = (W == 4) ? 78 : 67;

    fe381 a2 = fe_bls381_sqr(a);
    fe381 cur = a;
    bls381_smem_store_1t_(smem, 0, slot, stride, cur);
    #pragma unroll 1
    for (int k = 1; k < N_ODD; ++k) {
        cur = fe_bls381_mul(cur, a2);
        bls381_smem_store_1t_(smem, k, slot, stride, cur);
    }

    fe381 res = bls381_smem_load_1t_(smem, 6, slot, stride); // INIT = 13 -> odd_idx = 6
    #pragma unroll 1
    for (int i = 0; i < N_STEPS; ++i) {
        BlsWinStep st = (W == 4) ? kBlsW4Sched[i] : kBlsW5Sched[i];
        #pragma unroll 1
        for (int s = 0; s < static_cast<int>(st.sqrs); ++s) {
            res = fe_bls381_sqr(res);
        }
        fe381 mult = bls381_smem_load_1t_(smem, st.odd_idx, slot, stride);
        res = fe_bls381_mul(res, mult);
    }
    return fe_bls381_csub_p(res);
}

// ============================================================================
// Engine 2: P5-2T 2-Thread Sub-Warp Cooperative BLS12-381 (6 + 6 limbs)
// ============================================================================

__device__ __forceinline__ fe381_half bls381_2t_p_half_(u32 hi) {
    return hi ? fe381_half{BLS_P6, BLS_P7, BLS_P8, BLS_P9, BLS_P10, BLS_P11}
              : fe381_half{BLS_P0, BLS_P1, BLS_P2, BLS_P3, BLS_P4,  BLS_P5};
}

__device__ __forceinline__ fe381_half fe_bls381_2t_csub_p(fe381_half a, u32 hi) {
    fe381_half p = bls381_2t_p_half_(hi);
    u32 t0, t1, t2, t3, t4, t5, bw_loc;
    asm(
        "sub.cc.u32  %0, %7,  %13;\n\t"
        "subc.cc.u32 %1, %8,  %14;\n\t"
        "subc.cc.u32 %2, %9,  %15;\n\t"
        "subc.cc.u32 %3, %10, %16;\n\t"
        "subc.cc.u32 %4, %11, %17;\n\t"
        "subc.cc.u32 %5, %12, %18;\n\t"
        "subc.u32    %6, 0,   0;\n\t"
        : "=&r"(t0), "=&r"(t1), "=&r"(t2), "=&r"(t3), "=&r"(t4), "=&r"(t5), "=&r"(bw_loc)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3), "r"(a.v4), "r"(a.v5),
          "r"(p.v0), "r"(p.v1), "r"(p.v2), "r"(p.v3), "r"(p.v4), "r"(p.v5)
    );
    u32 bw_lo = __shfl_xor_sync(0xFFFFFFFFu, bw_loc & 1u, 1);
    u32 bw_in = hi ? bw_lo : 0u;
    u32 bw_prop;
    asm(
        "sub.cc.u32  %0, %0, %7;\n\t"
        "subc.cc.u32 %1, %1, 0;\n\t"
        "subc.cc.u32 %2, %2, 0;\n\t"
        "subc.cc.u32 %3, %3, 0;\n\t"
        "subc.cc.u32 %4, %4, 0;\n\t"
        "subc.cc.u32 %5, %5, 0;\n\t"
        "subc.u32    %6, 0,  0;\n\t"
        : "+&r"(t0), "+&r"(t1), "+&r"(t2), "+&r"(t3), "+&r"(t4), "+&r"(t5), "=&r"(bw_prop)
        : "r"(bw_in)
    );
    u32 bw_hi = bw_loc | bw_prop;
    u32 bw_peer = __shfl_xor_sync(0xFFFFFFFFu, bw_hi, 1);
    u32 bw = hi ? bw_hi : bw_peer;
    return fe381_half{
        (a.v0 & bw) | (t0 & ~bw), (a.v1 & bw) | (t1 & ~bw),
        (a.v2 & bw) | (t2 & ~bw), (a.v3 & bw) | (t3 & ~bw),
        (a.v4 & bw) | (t4 & ~bw), (a.v5 & bw) | (t5 & ~bw)
    };
}

__device__ __forceinline__ fe381_half fe_bls381_2t_add(fe381_half a, fe381_half b, u32 hi) {
    u32 s0, s1, s2, s3, s4, s5, c_loc;
    asm(
        "add.cc.u32  %0, %7,  %13;\n\t"
        "addc.cc.u32 %1, %8,  %14;\n\t"
        "addc.cc.u32 %2, %9,  %15;\n\t"
        "addc.cc.u32 %3, %10, %16;\n\t"
        "addc.cc.u32 %4, %11, %17;\n\t"
        "addc.cc.u32 %5, %12, %18;\n\t"
        "addc.u32    %6, 0,   0;\n\t"
        : "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3), "=&r"(s4), "=&r"(s5), "=&r"(c_loc)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3), "r"(a.v4), "r"(a.v5),
          "r"(b.v0), "r"(b.v1), "r"(b.v2), "r"(b.v3), "r"(b.v4), "r"(b.v5)
    );
    u32 c_lo = __shfl_xor_sync(0xFFFFFFFFu, c_loc, 1);
    u32 c_in = hi ? c_lo : 0u;
    asm(
        "add.cc.u32  %0, %0, %6;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"
        "addc.u32    %5, %5, 0;\n\t"
        : "+&r"(s0), "+&r"(s1), "+&r"(s2), "+&r"(s3), "+&r"(s4), "+&r"(s5)
        : "r"(c_in)
    );
    return fe_bls381_2t_csub_p(fe381_half{s0, s1, s2, s3, s4, s5}, hi);
}

__device__ __forceinline__ fe381_half fe_bls381_2t_sub(fe381_half a, fe381_half b, u32 hi) {
    u32 d0, d1, d2, d3, d4, d5, bw_loc;
    asm(
        "sub.cc.u32  %0, %7,  %13;\n\t"
        "subc.cc.u32 %1, %8,  %14;\n\t"
        "subc.cc.u32 %2, %9,  %15;\n\t"
        "subc.cc.u32 %3, %10, %16;\n\t"
        "subc.cc.u32 %4, %11, %17;\n\t"
        "subc.cc.u32 %5, %12, %18;\n\t"
        "subc.u32    %6, 0,   0;\n\t"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3), "=&r"(d4), "=&r"(d5), "=&r"(bw_loc)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3), "r"(a.v4), "r"(a.v5),
          "r"(b.v0), "r"(b.v1), "r"(b.v2), "r"(b.v3), "r"(b.v4), "r"(b.v5)
    );
    u32 bw_lo = __shfl_xor_sync(0xFFFFFFFFu, bw_loc & 1u, 1);
    u32 bw_in = hi ? bw_lo : 0u;
    u32 bw_prop;
    asm(
        "sub.cc.u32  %0, %0, %7;\n\t"
        "subc.cc.u32 %1, %1, 0;\n\t"
        "subc.cc.u32 %2, %2, 0;\n\t"
        "subc.cc.u32 %3, %3, 0;\n\t"
        "subc.cc.u32 %4, %4, 0;\n\t"
        "subc.cc.u32 %5, %5, 0;\n\t"
        "subc.u32    %6, 0,  0;\n\t"
        : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3), "+&r"(d4), "+&r"(d5), "=&r"(bw_prop)
        : "r"(bw_in)
    );
    u32 bw_hi = bw_loc | bw_prop;
    u32 bw_peer = __shfl_xor_sync(0xFFFFFFFFu, bw_hi, 1);
    u32 bw = hi ? bw_hi : bw_peer;

    fe381_half p = bls381_2t_p_half_(hi);
    u32 c_add;
    asm(
        "add.cc.u32  %0, %0, %7;\n\t"
        "addc.cc.u32 %1, %1, %8;\n\t"
        "addc.cc.u32 %2, %2, %9;\n\t"
        "addc.cc.u32 %3, %3, %10;\n\t"
        "addc.cc.u32 %4, %4, %11;\n\t"
        "addc.cc.u32 %5, %5, %12;\n\t"
        "addc.u32    %6, 0,  0;\n\t"
        : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3), "+&r"(d4), "+&r"(d5), "=&r"(c_add)
        : "r"(p.v0 & bw), "r"(p.v1 & bw), "r"(p.v2 & bw),
          "r"(p.v3 & bw), "r"(p.v4 & bw), "r"(p.v5 & bw)
    );
    u32 c_lo = __shfl_xor_sync(0xFFFFFFFFu, c_add, 1);
    u32 c_in = hi ? c_lo : 0u;
    asm(
        "add.cc.u32  %0, %0, %6;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"
        "addc.u32    %5, %5, 0;\n\t"
        : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3), "+&r"(d4), "+&r"(d5)
        : "r"(c_in)
    );
    return fe381_half{d0, d1, d2, d3, d4, d5};
}

// Convergent 6-limb MAC helper: t[0..5] += x[0..5] * k -> carry c_out (32-bit)
__device__ __forceinline__ void bls381_mac6_ptx_(
        u32& t0, u32& t1, u32& t2, u32& t3, u32& t4, u32& t5, u32& c_out,
        fe381_half x, u32 k) {
    asm(
        "mad.lo.cc.u32  %0, %7, %8,  %0;\n\t"
        "madc.lo.cc.u32 %1, %7, %9,  %1;\n\t"
        "madc.lo.cc.u32 %2, %7, %10, %2;\n\t"
        "madc.lo.cc.u32 %3, %7, %11, %3;\n\t"
        "madc.lo.cc.u32 %4, %7, %12, %4;\n\t"
        "madc.lo.cc.u32 %5, %7, %13, %5;\n\t"
        "addc.u32       %6, 0,  0;\n\t"
        "mad.hi.cc.u32  %1, %7, %8,  %1;\n\t"
        "madc.hi.cc.u32 %2, %7, %9,  %2;\n\t"
        "madc.hi.cc.u32 %3, %7, %10, %3;\n\t"
        "madc.hi.cc.u32 %4, %7, %11, %4;\n\t"
        "madc.hi.cc.u32 %5, %7, %12, %5;\n\t"
        "madc.hi.u32    %6, %7, %13, %6;\n\t"
        : "+&r"(t0), "+&r"(t1), "+&r"(t2), "+&r"(t3), "+&r"(t4), "+&r"(t5), "=&r"(c_out)
        : "r"(k), "r"(x.v0), "r"(x.v1), "r"(x.v2), "r"(x.v3), "r"(x.v4), "r"(x.v5)
    );
}

// Single P5-2T 100% convergent CIOS round (6 + 6 MACs, 5 shuffles, 0 divergence in MACs!)
__device__ __forceinline__ void bls381_2t_cios_round_(
        u32& t0, u32& t1, u32& t2, u32& t3, u32& t4, u32& t5,
        fe381_half a, u32 b_elem, u32 src_hi, fe381_half p, u32 hi) {
    u32 lane_lo = (threadIdx.x & 31u) & ~1u;
    u32 bi = __shfl_sync(0xFFFFFFFFu, b_elem, lane_lo | src_hi);

    u32 c_mac;
    bls381_mac6_ptx_(t0, t1, t2, t3, t4, t5, c_mac, a, bi);

    u32 c_mac_lo = __shfl_xor_sync(0xFFFFFFFFu, c_mac, 1);
    u32 t_top = 0u;
    if (hi) {
        u32 cp;
        asm(
            "add.cc.u32  %0, %0, %7;\n\t"
            "addc.cc.u32 %1, %1, 0;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.cc.u32 %5, %5, 0;\n\t"
            "addc.u32    %6, 0,  0;\n\t"
            : "+&r"(t0), "+&r"(t1), "+&r"(t2), "+&r"(t3), "+&r"(t4), "+&r"(t5), "=&r"(cp)
            : "r"(c_mac_lo)
        );
        t_top = c_mac + cp;
    }

    u32 m_lo = t0 * BLS_N0;
    u32 m = __shfl_sync(0xFFFFFFFFu, m_lo, lane_lo);

    u32 c_red;
    bls381_mac6_ptx_(t0, t1, t2, t3, t4, t5, c_red, p, m);

    u32 c_red_lo = __shfl_xor_sync(0xFFFFFFFFu, c_red, 1);
    if (hi) {
        u32 cp;
        asm(
            "add.cc.u32  %0, %0, %7;\n\t"
            "addc.cc.u32 %1, %1, 0;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.cc.u32 %5, %5, 0;\n\t"
            "addc.u32    %6, 0,  0;\n\t"
            : "+&r"(t0), "+&r"(t1), "+&r"(t2), "+&r"(t3), "+&r"(t4), "+&r"(t5), "=&r"(cp)
            : "r"(c_red_lo)
        );
        t_top = t_top + c_red + cp;
    }

    // Shift right 1 limb across the 2 threads: hi=1 sends t0 to hi=0!
    u32 u0 = __shfl_xor_sync(0xFFFFFFFFu, t0, 1);
    t0 = t1; t1 = t2; t2 = t3; t3 = t4; t4 = t5;
    t5 = hi ? t_top : u0;
}

__device__ __forceinline__ fe381_half fe_bls381_2t_mul(fe381_half a, fe381_half b, u32 hi) {
    fe381_half p = bls381_2t_p_half_(hi);
    u32 t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u, t4 = 0u, t5 = 0u;
    bls381_2t_cios_round_(t0, t1, t2, t3, t4, t5, a, b.v0, 0u, p, hi);
    bls381_2t_cios_round_(t0, t1, t2, t3, t4, t5, a, b.v1, 0u, p, hi);
    bls381_2t_cios_round_(t0, t1, t2, t3, t4, t5, a, b.v2, 0u, p, hi);
    bls381_2t_cios_round_(t0, t1, t2, t3, t4, t5, a, b.v3, 0u, p, hi);
    bls381_2t_cios_round_(t0, t1, t2, t3, t4, t5, a, b.v4, 0u, p, hi);
    bls381_2t_cios_round_(t0, t1, t2, t3, t4, t5, a, b.v5, 0u, p, hi);
    bls381_2t_cios_round_(t0, t1, t2, t3, t4, t5, a, b.v0, 1u, p, hi);
    bls381_2t_cios_round_(t0, t1, t2, t3, t4, t5, a, b.v1, 1u, p, hi);
    bls381_2t_cios_round_(t0, t1, t2, t3, t4, t5, a, b.v2, 1u, p, hi);
    bls381_2t_cios_round_(t0, t1, t2, t3, t4, t5, a, b.v3, 1u, p, hi);
    bls381_2t_cios_round_(t0, t1, t2, t3, t4, t5, a, b.v4, 1u, p, hi);
    bls381_2t_cios_round_(t0, t1, t2, t3, t4, t5, a, b.v5, 1u, p, hi);
    return fe_bls381_2t_csub_p(fe381_half{t0, t1, t2, t3, t4, t5}, hi);
}

// Streaming P5-2T SOS reduction round (6 warp-MACs + 3 shuffles -> 111 warp-products for sqr!)
__device__ __forceinline__ void bls381_2t_sos_round_(
        u32& t0, u32& t1, u32& t2, u32& t3, u32& t4, u32& t5,
        u32& carry_top, u32 next_u, fe381_half p, u32 hi) {
    u32 lane_lo = (threadIdx.x & 31u) & ~1u;
    u32 m_lo = t0 * BLS_N0;
    u32 m = __shfl_sync(0xFFFFFFFFu, m_lo, lane_lo);

    u32 c_red;
    bls381_mac6_ptx_(t0, t1, t2, t3, t4, t5, c_red, p, m);

    u32 c_red_lo = __shfl_xor_sync(0xFFFFFFFFu, c_red, 1);
    u32 t_new5 = 0u;
    if (hi) {
        u32 cp;
        asm(
            "add.cc.u32  %0, %0, %7;\n\t"
            "addc.cc.u32 %1, %1, 0;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.cc.u32 %5, %5, 0;\n\t"
            "addc.u32    %6, 0,  0;\n\t"
            : "+&r"(t0), "+&r"(t1), "+&r"(t2), "+&r"(t3), "+&r"(t4), "+&r"(t5), "=&r"(cp)
            : "r"(c_red_lo)
        );
        // sum12 = next_u + carry_top + c_red + cp  (strictly < 2^33 -> new carry_top in {0, 1})
        u32 c2;
        asm(
            "{\n\t"
            ".reg .u32 c1;\n\t"
            "add.cc.u32 %0, %2, %3;\n\t"
            "addc.u32   c1, 0,  0;\n\t"
            "add.cc.u32 %0, %0, %4;\n\t"
            "addc.u32   c1, c1, 0;\n\t"
            "add.cc.u32 %0, %0, %5;\n\t"
            "addc.u32   %1, c1, 0;\n\t"
            "}\n\t"
            : "=&r"(t_new5), "=&r"(c2)
            : "r"(next_u), "r"(carry_top), "r"(c_red), "r"(cp)
        );
        carry_top = c2;
    }
    u32 u0 = __shfl_xor_sync(0xFFFFFFFFu, t0, 1);
    t0 = t1; t1 = t2; t2 = t3; t3 = t4; t4 = t5;
    t5 = hi ? t_new5 : u0;
}

#define BLS_MUL6_ROW_ADD_(r0, r1, r2, r3, r4, r5, r6, ai, b) \
    asm( \
        "mad.lo.cc.u32  %0, %7, %8,  %0;\n\t" \
        "madc.lo.cc.u32 %1, %7, %9,  %1;\n\t" \
        "madc.lo.cc.u32 %2, %7, %10, %2;\n\t" \
        "madc.lo.cc.u32 %3, %7, %11, %3;\n\t" \
        "madc.lo.cc.u32 %4, %7, %12, %4;\n\t" \
        "madc.lo.cc.u32 %5, %7, %13, %5;\n\t" \
        "addc.u32       %6, 0,  0;\n\t" \
        "mad.hi.cc.u32  %1, %7, %8,  %1;\n\t" \
        "madc.hi.cc.u32 %2, %7, %9,  %2;\n\t" \
        "madc.hi.cc.u32 %3, %7, %10, %3;\n\t" \
        "madc.hi.cc.u32 %4, %7, %11, %4;\n\t" \
        "madc.hi.cc.u32 %5, %7, %12, %5;\n\t" \
        "madc.hi.u32    %6, %7, %13, %6;\n\t" \
        : "+&r"(r0), "+&r"(r1), "+&r"(r2), "+&r"(r3), "+&r"(r4), "+&r"(r5), "=&r"(r6) \
        : "r"(ai), "r"(b.v0), "r"(b.v1), "r"(b.v2), "r"(b.v3), "r"(b.v4), "r"(b.v5) \
    )

// P5-2T dedicated 111-warp-product squaring (39-product sqr768 + 72-product streaming SOS!)
__device__ __forceinline__ fe381_half fe_bls381_2t_sqr(fe381_half a, u32 hi) {
    // 1. Diagonal 6x6 squares (21 products, 100% convergent)
    u32 d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11;
    asm(
        "mul.lo.u32     %1,  %12, %13;\n\t"
        "mul.hi.u32     %2,  %12, %13;\n\t"
        "mul.hi.u32     %3,  %12, %14;\n\t"
        "mul.hi.u32     %4,  %12, %15;\n\t"
        "mul.hi.u32     %5,  %12, %16;\n\t"
        "mul.hi.u32     %6,  %12, %17;\n\t"
        "mad.lo.cc.u32  %2,  %12, %14, %2;\n\t"
        "madc.lo.cc.u32 %3,  %12, %15, %3;\n\t"
        "madc.lo.cc.u32 %4,  %12, %16, %4;\n\t"
        "madc.lo.cc.u32 %5,  %12, %17, %5;\n\t"
        "addc.u32       %6,  %6,  0;\n\t"
        "mad.lo.cc.u32  %3,  %13, %14, %3;\n\t"
        "madc.lo.cc.u32 %4,  %13, %15, %4;\n\t"
        "madc.lo.cc.u32 %5,  %13, %16, %5;\n\t"
        "madc.lo.cc.u32 %6,  %13, %17, %6;\n\t"
        "addc.u32       %7,  0,   0;\n\t"
        "mad.hi.cc.u32  %4,  %13, %14, %4;\n\t"
        "madc.hi.cc.u32 %5,  %13, %15, %5;\n\t"
        "madc.hi.cc.u32 %6,  %13, %16, %6;\n\t"
        "madc.hi.u32    %7,  %13, %17, %7;\n\t"
        "mad.lo.cc.u32  %5,  %14, %15, %5;\n\t"
        "madc.lo.cc.u32 %6,  %14, %16, %6;\n\t"
        "madc.lo.cc.u32 %7,  %14, %17, %7;\n\t"
        "addc.u32       %8,  0,   0;\n\t"
        "mad.hi.cc.u32  %6,  %14, %15, %6;\n\t"
        "madc.hi.cc.u32 %7,  %14, %16, %7;\n\t"
        "madc.hi.u32    %8,  %14, %17, %8;\n\t"
        "mad.lo.cc.u32  %7,  %15, %16, %7;\n\t"
        "madc.lo.cc.u32 %8,  %15, %17, %8;\n\t"
        "addc.u32       %9,  0,   0;\n\t"
        "mad.hi.cc.u32  %8,  %15, %16, %8;\n\t"
        "madc.hi.u32    %9,  %15, %17, %9;\n\t"
        "mad.lo.cc.u32  %9,  %16, %17, %9;\n\t"
        "madc.hi.u32    %10, %16, %17, 0;\n\t"
        "add.cc.u32     %1,  %1,  %1;\n\t"
        "addc.cc.u32    %2,  %2,  %2;\n\t"
        "addc.cc.u32    %3,  %3,  %3;\n\t"
        "addc.cc.u32    %4,  %4,  %4;\n\t"
        "addc.cc.u32    %5,  %5,  %5;\n\t"
        "addc.cc.u32    %6,  %6,  %6;\n\t"
        "addc.cc.u32    %7,  %7,  %7;\n\t"
        "addc.cc.u32    %8,  %8,  %8;\n\t"
        "addc.cc.u32    %9,  %9,  %9;\n\t"
        "addc.cc.u32    %10, %10, %10;\n\t"
        "addc.u32       %11, 0,   0;\n\t"
        "mul.lo.u32     %0,  %12, %12;\n\t"
        "mad.hi.cc.u32  %1,  %12, %12, %1;\n\t"
        "madc.lo.cc.u32 %2,  %13, %13, %2;\n\t"
        "madc.hi.cc.u32 %3,  %13, %13, %3;\n\t"
        "madc.lo.cc.u32 %4,  %14, %14, %4;\n\t"
        "madc.hi.cc.u32 %5,  %14, %14, %5;\n\t"
        "madc.lo.cc.u32 %6,  %15, %15, %6;\n\t"
        "madc.hi.cc.u32 %7,  %15, %15, %7;\n\t"
        "madc.lo.cc.u32 %8,  %16, %16, %8;\n\t"
        "madc.hi.cc.u32 %9,  %16, %16, %9;\n\t"
        "madc.lo.cc.u32 %10, %17, %17, %10;\n\t"
        "madc.hi.u32    %11, %17, %17, %11;\n\t"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3), "=&r"(d4), "=&r"(d5),
          "=&r"(d6), "=&r"(d7), "=&r"(d8), "=&r"(d9), "=&r"(d10), "=&r"(d11)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3), "r"(a.v4), "r"(a.v5)
    );

    // 2. Convergent 3x6 split of a_lo * a_hi (18 products/thread)
    fe381_half ap{
        __shfl_xor_sync(0xFFFFFFFFu, a.v0, 1), __shfl_xor_sync(0xFFFFFFFFu, a.v1, 1),
        __shfl_xor_sync(0xFFFFFFFFu, a.v2, 1), __shfl_xor_sync(0xFFFFFFFFu, a.v3, 1),
        __shfl_xor_sync(0xFFFFFFFFu, a.v4, 1), __shfl_xor_sync(0xFFFFFFFFu, a.v5, 1)
    };
    u32 u0 = hi ? ap.v3 : a.v0, u1 = hi ? ap.v4 : a.v1, u2 = hi ? ap.v5 : a.v2;
    fe381_half bv = hi ? a : ap;
    u32 q0, q1, q2, q3, q4, q5, q6, q7, q8;
    asm(
        "mul.lo.u32     %0, %7, %8;\n\t"
        "mul.hi.u32     %1, %7, %8;\n\t"
        "mul.hi.u32     %2, %7, %9;\n\t"
        "mul.hi.u32     %3, %7, %10;\n\t"
        "mul.hi.u32     %4, %7, %11;\n\t"
        "mul.hi.u32     %5, %7, %12;\n\t"
        "mul.hi.u32     %6, %7, %13;\n\t"
        "mad.lo.cc.u32  %1, %7, %9,  %1;\n\t"
        "madc.lo.cc.u32 %2, %7, %10, %2;\n\t"
        "madc.lo.cc.u32 %3, %7, %11, %3;\n\t"
        "madc.lo.cc.u32 %4, %7, %12, %4;\n\t"
        "madc.lo.cc.u32 %5, %7, %13, %5;\n\t"
        "addc.u32       %6, %6, 0;\n\t"
        : "=&r"(q0), "=&r"(q1), "=&r"(q2), "=&r"(q3), "=&r"(q4), "=&r"(q5), "=&r"(q6)
        : "r"(u0), "r"(bv.v0), "r"(bv.v1), "r"(bv.v2), "r"(bv.v3), "r"(bv.v4), "r"(bv.v5)
    );
    BLS_MUL6_ROW_ADD_(q1, q2, q3, q4, q5, q6, q7, u1, bv);
    BLS_MUL6_ROW_ADD_(q2, q3, q4, q5, q6, q7, q8, u2, bv);

    u32 r0 = __shfl_xor_sync(0xFFFFFFFFu, hi ? q0 : q6, 1);
    u32 r1 = __shfl_xor_sync(0xFFFFFFFFu, hi ? q1 : q7, 1);
    u32 r2 = __shfl_xor_sync(0xFFFFFFFFu, hi ? q2 : q8, 1);
    u32 c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u, c4 = 0u, c5 = 0u, cq = 0u;
    if (!hi) {
        c0 = q0; c1 = q1; c2 = q2;
        asm(
            "add.cc.u32  %0, %4, %7;\n\t"
            "addc.cc.u32 %1, %5, %8;\n\t"
            "addc.cc.u32 %2, %6, %9;\n\t"
            "addc.u32    %3, 0,  0;\n\t"
            : "=&r"(c3), "=&r"(c4), "=&r"(c5), "=&r"(cq)
            : "r"(q3), "r"(q4), "r"(q5), "r"(r0), "r"(r1), "r"(r2)
        );
    }
    u32 cq_hi = __shfl_xor_sync(0xFFFFFFFFu, cq, 1);
    if (hi) {
        asm(
            "add.cc.u32  %0, %6,  %12;\n\t"
            "addc.cc.u32 %1, %7,  %13;\n\t"
            "addc.cc.u32 %2, %8,  %14;\n\t"
            "addc.cc.u32 %3, %9,  0;\n\t"
            "addc.cc.u32 %4, %10, 0;\n\t"
            "addc.u32    %5, %11, 0;\n\t"
            "add.cc.u32  %0, %0,  %15;\n\t"
            "addc.cc.u32 %1, %1,  0;\n\t"
            "addc.cc.u32 %2, %2,  0;\n\t"
            "addc.cc.u32 %3, %3,  0;\n\t"
            "addc.cc.u32 %4, %4,  0;\n\t"
            "addc.u32    %5, %5,  0;\n\t"
            : "=&r"(c0), "=&r"(c1), "=&r"(c2), "=&r"(c3), "=&r"(c4), "=&r"(c5)
            : "r"(q3), "r"(q4), "r"(q5), "r"(q6), "r"(q7), "r"(q8),
              "r"(r0), "r"(r1), "r"(r2), "r"(cq_hi)
        );
    }
    u32 bit_top = c5 >> 31;
    u32 bit_lo = __shfl_xor_sync(0xFFFFFFFFu, bit_top, 1);
    u32 dbl_in = hi ? bit_lo : 0u;
    u32 c_dbl_hi = hi ? bit_top : 0u;
    c5 = (c5 << 1) | (c4 >> 31); c4 = (c4 << 1) | (c3 >> 31);
    c3 = (c3 << 1) | (c2 >> 31); c2 = (c2 << 1) | (c1 >> 31);
    c1 = (c1 << 1) | (c0 >> 31); c0 = (c0 << 1) | dbl_in;

    u32 c_mid_lo = 0u;
    if (!hi) {
        asm(
            "add.cc.u32  %0, %0, %7;\n\t"
            "addc.cc.u32 %1, %1, %8;\n\t"
            "addc.cc.u32 %2, %2, %9;\n\t"
            "addc.cc.u32 %3, %3, %10;\n\t"
            "addc.cc.u32 %4, %4, %11;\n\t"
            "addc.cc.u32 %5, %5, %12;\n\t"
            "addc.u32    %6, 0,  0;\n\t"
            : "+&r"(d6), "+&r"(d7), "+&r"(d8), "+&r"(d9), "+&r"(d10), "+&r"(d11), "=&r"(c_mid_lo)
            : "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(c5)
        );
    }
    u32 c_mid = __shfl_xor_sync(0xFFFFFFFFu, c_mid_lo, 1);
    if (hi) {
        u32 ca;
        asm(
            "add.cc.u32  %0, %0, %7;\n\t"
            "addc.cc.u32 %1, %1, %8;\n\t"
            "addc.cc.u32 %2, %2, %9;\n\t"
            "addc.cc.u32 %3, %3, %10;\n\t"
            "addc.cc.u32 %4, %4, %11;\n\t"
            "addc.cc.u32 %5, %5, %12;\n\t"
            "addc.u32    %6, 0,  0;\n\t"
            "add.cc.u32  %0, %0, %13;\n\t"
            "addc.cc.u32 %1, %1, 0;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.cc.u32 %5, %5, 0;\n\t"
            "addc.u32    %6, %6, 0;\n\t"
            : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3), "+&r"(d4), "+&r"(d5), "=&r"(ca)
            : "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(c5), "r"(c_mid)
        );
        u32 c_hi = c_dbl_hi + ca;
        asm(
            "add.cc.u32  %0, %0, %6;\n\t"
            "addc.cc.u32 %1, %1, 0;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.u32    %5, %5, 0;\n\t"
            : "+&r"(d6), "+&r"(d7), "+&r"(d8), "+&r"(d9), "+&r"(d10), "+&r"(d11)
            : "r"(c_hi)
        );
    }

    // 3. Re-partition T[0..23] for streaming SOS:
    //    Currently hi=0 has T[0..11] (d0..d11), hi=1 has T[12..23] (d0..d11).
    //    We need: hi=0 holds active T[0..5], hi=1 holds active T[6..11] + upper stream T[12..23]!
    //    Send T[6..11] from hi=0 to hi=1 (6 shuffles); hi=1 saves T[12..17] in u0..u5, T[18..23] in d6..d11!
    u32 u0_s = d0, u1_s = d1, u2_s = d2, u3_s = d3, u4_s = d4, u5_s = d5;
    u32 t_hi0 = __shfl_xor_sync(0xFFFFFFFFu, d6,  1);
    u32 t_hi1 = __shfl_xor_sync(0xFFFFFFFFu, d7,  1);
    u32 t_hi2 = __shfl_xor_sync(0xFFFFFFFFu, d8,  1);
    u32 t_hi3 = __shfl_xor_sync(0xFFFFFFFFu, d9,  1);
    u32 t_hi4 = __shfl_xor_sync(0xFFFFFFFFu, d10, 1);
    u32 t_hi5 = __shfl_xor_sync(0xFFFFFFFFu, d11, 1);

    u32 t0 = hi ? t_hi0 : d0, t1 = hi ? t_hi1 : d1, t2 = hi ? t_hi2 : d2;
    u32 t3 = hi ? t_hi3 : d3, t4 = hi ? t_hi4 : d4, t5 = hi ? t_hi5 : d5;

    fe381_half p = bls381_2t_p_half_(hi);
    u32 carry_top = 0u;
    bls381_2t_sos_round_(t0, t1, t2, t3, t4, t5, carry_top, u0_s, p, hi);
    bls381_2t_sos_round_(t0, t1, t2, t3, t4, t5, carry_top, u1_s, p, hi);
    bls381_2t_sos_round_(t0, t1, t2, t3, t4, t5, carry_top, u2_s, p, hi);
    bls381_2t_sos_round_(t0, t1, t2, t3, t4, t5, carry_top, u3_s, p, hi);
    bls381_2t_sos_round_(t0, t1, t2, t3, t4, t5, carry_top, u4_s, p, hi);
    bls381_2t_sos_round_(t0, t1, t2, t3, t4, t5, carry_top, u5_s, p, hi);
    bls381_2t_sos_round_(t0, t1, t2, t3, t4, t5, carry_top, d6,   p, hi);
    bls381_2t_sos_round_(t0, t1, t2, t3, t4, t5, carry_top, d7,   p, hi);
    bls381_2t_sos_round_(t0, t1, t2, t3, t4, t5, carry_top, d8,   p, hi);
    bls381_2t_sos_round_(t0, t1, t2, t3, t4, t5, carry_top, d9,   p, hi);
    bls381_2t_sos_round_(t0, t1, t2, t3, t4, t5, carry_top, d10,  p, hi);
    bls381_2t_sos_round_(t0, t1, t2, t3, t4, t5, carry_top, d11,  p, hi);
    return fe_bls381_2t_csub_p(fe381_half{t0, t1, t2, t3, t4, t5}, hi);
}

__device__ __forceinline__ fe381_half fe_bls381_2t_mul_beta(fe381_half a, u32 hi) {
    fe381_half beta_m = hi ? fe381_half{BLS_BETA_M6, BLS_BETA_M7, BLS_BETA_M8, BLS_BETA_M9, BLS_BETA_M10, BLS_BETA_M11}
                           : fe381_half{BLS_BETA_M0, BLS_BETA_M1, BLS_BETA_M2, BLS_BETA_M3, BLS_BETA_M4,  BLS_BETA_M5};
    return fe_bls381_2t_mul(a, beta_m, hi);
}

// Conflict-free SoA shared memory helpers for P5-2T windowed inversion (6 limbs/thread!)
// Each thread stores its own 6 limbs at slot = threadIdx.x, stride = blockDim.x -> 0 bank conflicts!
__device__ __forceinline__ void bls381_smem_store_2t_(
        u32* __restrict__ smem, int entry, int slot, int stride, fe381_half a) {
    int base = (entry * 6) * stride + slot;
    smem[base + 0 * stride] = a.v0; smem[base + 1 * stride] = a.v1;
    smem[base + 2 * stride] = a.v2; smem[base + 3 * stride] = a.v3;
    smem[base + 4 * stride] = a.v4; smem[base + 5 * stride] = a.v5;
}

__device__ __forceinline__ fe381_half bls381_smem_load_2t_(
        const u32* __restrict__ smem, int entry, int slot, int stride) {
    int base = (entry * 6) * stride + slot;
    return fe381_half{
        smem[base + 0 * stride], smem[base + 1 * stride],
        smem[base + 2 * stride], smem[base + 3 * stride],
        smem[base + 4 * stride], smem[base + 5 * stride]
    };
}

// P5-2T Windowed Fermat inversion in SMEM (W=4 -> 192 B/thr; W=5 -> 384 B/thr -> 50% SMEM of 1T!)
template <int W>
__device__ __forceinline__ fe381_half fe_bls381_2t_inv_smem(
        fe381_half a, u32* __restrict__ smem, int slot, int stride, u32 hi) {
    static_assert(W == 4 || W == 5, "Supported BLS12-381 Fermat window widths: W=4 or W=5");
    constexpr int N_ODD = (W == 4) ? 8 : 16;
    constexpr int N_STEPS = (W == 4) ? 78 : 67;

    fe381_half a2 = fe_bls381_2t_sqr(a, hi);
    fe381_half cur = a;
    bls381_smem_store_2t_(smem, 0, slot, stride, cur);
    #pragma unroll 1
    for (int k = 1; k < N_ODD; ++k) {
        cur = fe_bls381_2t_mul(cur, a2, hi);
        bls381_smem_store_2t_(smem, k, slot, stride, cur);
    }

    fe381_half res = bls381_smem_load_2t_(smem, 6, slot, stride);
    #pragma unroll 1
    for (int i = 0; i < N_STEPS; ++i) {
        BlsWinStep st = (W == 4) ? kBlsW4Sched[i] : kBlsW5Sched[i];
        #pragma unroll 1
        for (int s = 0; s < static_cast<int>(st.sqrs); ++s) {
            res = fe_bls381_2t_sqr(res, hi);
        }
        fe381_half mult = bls381_smem_load_2t_(smem, st.odd_idx, slot, stride);
        res = fe_bls381_2t_mul(res, mult, hi);
    }
    return fe_bls381_2t_csub_p(res, hi);
}

// ============================================================================
// Phase 2 EC Walk Helpers (1T & P5-2T: R_MONT, is_zero, eq, lt, neg_canon, cmov)
// ============================================================================

__device__ __forceinline__ fe381 fe_bls381_one_mont() {
    return fe381{
        0x0002fffdu, 0x76090000u, 0xc40c0002u, 0xebf4000bu,
        0x53c758bau, 0x5f489857u, 0x70525745u, 0x77ce5853u,
        0xa256ec6du, 0x5c071a97u, 0xfa80e493u, 0x15f65ec3u
    };
}

__device__ __forceinline__ fe381_half fe_bls381_2t_one_mont(u32 hi) {
    return hi
        ? fe381_half{0x70525745u, 0x77ce5853u, 0xa256ec6du, 0x5c071a97u, 0xfa80e493u, 0x15f65ec3u}
        : fe381_half{0x0002fffdu, 0x76090000u, 0xc40c0002u, 0xebf4000bu, 0x53c758bau, 0x5f489857u};
}

__device__ __forceinline__ u32 fe_bls381_is_zero(fe381 a) {
    u32 acc = a.v0 | a.v1 | a.v2 | a.v3 | a.v4 | a.v5 |
              a.v6 | a.v7 | a.v8 | a.v9 | a.v10 | a.v11;
    return (acc == 0u) ? 1u : 0u;
}

__device__ __forceinline__ u32 fe_bls381_eq(fe381 a, fe381 b) {
    u32 acc = (a.v0 ^ b.v0) | (a.v1 ^ b.v1) | (a.v2 ^ b.v2) | (a.v3 ^ b.v3) |
              (a.v4 ^ b.v4) | (a.v5 ^ b.v5) | (a.v6 ^ b.v6) | (a.v7 ^ b.v7) |
              (a.v8 ^ b.v8) | (a.v9 ^ b.v9) | (a.v10 ^ b.v10) | (a.v11 ^ b.v11);
    return (acc == 0u) ? 1u : 0u;
}

// Unsigned 384-bit strict less-than: returns 1 iff a < b
__device__ __forceinline__ u32 fe_bls381_lt(fe381 a, fe381 b) {
    u32 t, bw;
    asm(
        "sub.cc.u32  %0, %2,  %14;\n\t"
        "subc.cc.u32 %0, %3,  %15;\n\t"
        "subc.cc.u32 %0, %4,  %16;\n\t"
        "subc.cc.u32 %0, %5,  %17;\n\t"
        "subc.cc.u32 %0, %6,  %18;\n\t"
        "subc.cc.u32 %0, %7,  %19;\n\t"
        "subc.cc.u32 %0, %8,  %20;\n\t"
        "subc.cc.u32 %0, %9,  %21;\n\t"
        "subc.cc.u32 %0, %10, %22;\n\t"
        "subc.cc.u32 %0, %11, %23;\n\t"
        "subc.cc.u32 %0, %12, %24;\n\t"
        "subc.cc.u32 %0, %13, %25;\n\t"
        "subc.u32    %1, 0,   0;\n\t"
        : "=&r"(t), "=&r"(bw)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3),
          "r"(a.v4), "r"(a.v5), "r"(a.v6), "r"(a.v7),
          "r"(a.v8), "r"(a.v9), "r"(a.v10), "r"(a.v11),
          "r"(b.v0), "r"(b.v1), "r"(b.v2), "r"(b.v3),
          "r"(b.v4), "r"(b.v5), "r"(b.v6), "r"(b.v7),
          "r"(b.v8), "r"(b.v9), "r"(b.v10), "r"(b.v11)
    );
    return (bw & 1u) | (t & 0u);
}

__device__ __forceinline__ fe381 fe_bls381_neg_canon(fe381 a) {
    u32 zmask = 0u - fe_bls381_is_zero(a);
    u32 d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11;
    asm(
        "sub.cc.u32  %0,  0xFFFFAAAB, %12;\n\t"
        "subc.cc.u32 %1,  0xB9FEFFFF, %13;\n\t"
        "subc.cc.u32 %2,  0xB153FFFF, %14;\n\t"
        "subc.cc.u32 %3,  0x1EABFFFE, %15;\n\t"
        "subc.cc.u32 %4,  0xF6B0F624, %16;\n\t"
        "subc.cc.u32 %5,  0x6730D2A0, %17;\n\t"
        "subc.cc.u32 %6,  0xF38512BF, %18;\n\t"
        "subc.cc.u32 %7,  0x64774B84, %19;\n\t"
        "subc.cc.u32 %8,  0x434BACD7, %20;\n\t"
        "subc.cc.u32 %9,  0x4B1BA7B6, %21;\n\t"
        "subc.cc.u32 %10, 0x397FE69A, %22;\n\t"
        "subc.u32    %11, 0x1A0111EA, %23;\n\t"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3),
          "=&r"(d4), "=&r"(d5), "=&r"(d6), "=&r"(d7),
          "=&r"(d8), "=&r"(d9), "=&r"(d10), "=&r"(d11)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3),
          "r"(a.v4), "r"(a.v5), "r"(a.v6), "r"(a.v7),
          "r"(a.v8), "r"(a.v9), "r"(a.v10), "r"(a.v11)
    );
    u32 keep = ~zmask;
    return fe381{
        d0 & keep, d1 & keep, d2 & keep, d3 & keep,
        d4 & keep, d5 & keep, d6 & keep, d7 & keep,
        d8 & keep, d9 & keep, d10 & keep, d11 & keep
    };
}

__device__ __forceinline__ fe381 fe_bls381_cmov(fe381 a, fe381 b, u32 cond) {
    u32 m = 0u - (cond & 1u);
    u32 nm = ~m;
    return fe381{
        (a.v0 & nm) | (b.v0 & m), (a.v1 & nm) | (b.v1 & m),
        (a.v2 & nm) | (b.v2 & m), (a.v3 & nm) | (b.v3 & m),
        (a.v4 & nm) | (b.v4 & m), (a.v5 & nm) | (b.v5 & m),
        (a.v6 & nm) | (b.v6 & m), (a.v7 & nm) | (b.v7 & m),
        (a.v8 & nm) | (b.v8 & m), (a.v9 & nm) | (b.v9 & m),
        (a.v10 & nm) | (b.v10 & m), (a.v11 & nm) | (b.v11 & m)
    };
}

__device__ __forceinline__ u32 fe_bls381_2t_is_zero(fe381_half a) {
    u32 loc = a.v0 | a.v1 | a.v2 | a.v3 | a.v4 | a.v5;
    u32 peer = __shfl_xor_sync(0xFFFFFFFFu, loc, 1);
    return ((loc | peer) == 0u) ? 1u : 0u;
}

__device__ __forceinline__ u32 fe_bls381_2t_eq(fe381_half a, fe381_half b) {
    u32 loc = (a.v0 ^ b.v0) | (a.v1 ^ b.v1) | (a.v2 ^ b.v2) |
              (a.v3 ^ b.v3) | (a.v4 ^ b.v4) | (a.v5 ^ b.v5);
    u32 peer = __shfl_xor_sync(0xFFFFFFFFu, loc, 1);
    return ((loc | peer) == 0u) ? 1u : 0u;
}

__device__ __forceinline__ u32 fe_bls381_2t_lt(fe381_half a, fe381_half b, u32 hi) {
    u32 d0, d1, d2, d3, d4, d5, bw_loc;
    asm(
        "sub.cc.u32  %0, %7,  %13;\n\t"
        "subc.cc.u32 %1, %8,  %14;\n\t"
        "subc.cc.u32 %2, %9,  %15;\n\t"
        "subc.cc.u32 %3, %10, %16;\n\t"
        "subc.cc.u32 %4, %11, %17;\n\t"
        "subc.cc.u32 %5, %12, %18;\n\t"
        "subc.u32    %6, 0,   0;\n\t"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3), "=&r"(d4), "=&r"(d5), "=&r"(bw_loc)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3), "r"(a.v4), "r"(a.v5),
          "r"(b.v0), "r"(b.v1), "r"(b.v2), "r"(b.v3), "r"(b.v4), "r"(b.v5)
    );
    u32 bw_lo = __shfl_xor_sync(0xFFFFFFFFu, bw_loc & 1u, 1);
    u32 bw_in = hi ? bw_lo : 0u;
    u32 bw_prop;
    asm(
        "sub.cc.u32  %0, %0, %7;\n\t"
        "subc.cc.u32 %1, %1, 0;\n\t"
        "subc.cc.u32 %2, %2, 0;\n\t"
        "subc.cc.u32 %3, %3, 0;\n\t"
        "subc.cc.u32 %4, %4, 0;\n\t"
        "subc.cc.u32 %5, %5, 0;\n\t"
        "subc.u32    %6, 0,  0;\n\t"
        : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3), "+&r"(d4), "+&r"(d5), "=&r"(bw_prop)
        : "r"(bw_in)
    );
    u32 bw_hi = (bw_loc | bw_prop) & 1u;
    u32 bw_peer = __shfl_xor_sync(0xFFFFFFFFu, bw_hi, 1);
    return hi ? bw_hi : bw_peer;
}

__device__ __forceinline__ fe381_half fe_bls381_2t_neg_canon(fe381_half a, u32 hi) {
    u32 zmask = 0u - fe_bls381_2t_is_zero(a);
    fe381_half p = bls381_2t_p_half_(hi);
    u32 d0, d1, d2, d3, d4, d5, bw_loc;
    asm(
        "sub.cc.u32  %0, %7,  %13;\n\t"
        "subc.cc.u32 %1, %8,  %14;\n\t"
        "subc.cc.u32 %2, %9,  %15;\n\t"
        "subc.cc.u32 %3, %10, %16;\n\t"
        "subc.cc.u32 %4, %11, %17;\n\t"
        "subc.cc.u32 %5, %12, %18;\n\t"
        "subc.u32    %6, 0,   0;\n\t"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3), "=&r"(d4), "=&r"(d5), "=&r"(bw_loc)
        : "r"(p.v0), "r"(p.v1), "r"(p.v2), "r"(p.v3), "r"(p.v4), "r"(p.v5),
          "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3), "r"(a.v4), "r"(a.v5)
    );
    u32 bw_lo = __shfl_xor_sync(0xFFFFFFFFu, bw_loc & 1u, 1);
    u32 bw_in = hi ? bw_lo : 0u;
    asm(
        "sub.cc.u32  %0, %0, %6;\n\t"
        "subc.cc.u32 %1, %1, 0;\n\t"
        "subc.cc.u32 %2, %2, 0;\n\t"
        "subc.cc.u32 %3, %3, 0;\n\t"
        "subc.cc.u32 %4, %4, 0;\n\t"
        "subc.u32    %5, %5, 0;\n\t"
        : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3), "+&r"(d4), "+&r"(d5)
        : "r"(bw_in)
    );
    u32 keep = ~zmask;
    return fe381_half{d0 & keep, d1 & keep, d2 & keep, d3 & keep, d4 & keep, d5 & keep};
}

__device__ __forceinline__ fe381_half fe_bls381_2t_cmov(fe381_half a, fe381_half b, u32 cond) {
    u32 m = 0u - (cond & 1u);
    u32 nm = ~m;
    return fe381_half{
        (a.v0 & nm) | (b.v0 & m), (a.v1 & nm) | (b.v1 & m),
        (a.v2 & nm) | (b.v2 & m), (a.v3 & nm) | (b.v3 & m),
        (a.v4 & nm) | (b.v4 & m), (a.v5 & nm) | (b.v5 & m)
    };
}

#undef BLS_MUL6_ROW_ADD_

#endif // __CUDACC__

} // namespace bls381_field
