#pragma once

// NIST P-384 (secp384r1) CUDA/PTX field engines (12x u32 little-endian limbs):
//   - 1T Radix-2^128 Block Montgomery (`128-128-128`, 0 IMAD in reduction pass)
//   - 1T Controlled FIPS 186-4 Solinas
//   - 1T Controlled Generic 12x u32 CIOS Montgomery (via __constant__ modulus)
//   - P5-2T 2-thread sub-warp cooperative 128-128-128 Montgomery (6 + 6 limbs/thread)
//   - Verified short 383S + 14M Fermat inversion chain (0 B local table)
//
// Invariants:
//   - Sloppy arithmetic operates in [0, 2^384) mod p_384.
//   - Explicit branchless 1-pass `csub_p` canonicalizes [0, 2^384) -> bit-exact [0, p_384).

#include <cstdint>
#include <cuda_runtime.h>

namespace p384_field {

using u32 = uint32_t;
using u64 = uint64_t;

struct fe384 {
    u32 v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11;
};

struct fe384_half {
    u32 v0, v1, v2, v3, v4, v5;
};

inline constexpr u32 P384_P0  = 0xFFFFFFFFu;
inline constexpr u32 P384_P1  = 0x00000000u;
inline constexpr u32 P384_P2  = 0x00000000u;
inline constexpr u32 P384_P3  = 0xFFFFFFFFu;
inline constexpr u32 P384_P4  = 0xFFFFFFFEu;
inline constexpr u32 P384_P5  = 0xFFFFFFFFu;

// R mod p = 2^384 - p = 2^128 + 2^96 - 2^32 + 1
inline constexpr u32 P384_R0  = 0x00000001u;
inline constexpr u32 P384_R1  = 0xFFFFFFFFu;
inline constexpr u32 P384_R2  = 0xFFFFFFFFu;
inline constexpr u32 P384_R3  = 0x00000000u;
inline constexpr u32 P384_R4  = 0x00000001u;

// R^2 mod p = 2^768 mod p
inline constexpr u32 P384_R2_0 = 0x00000001u;
inline constexpr u32 P384_R2_1 = 0xFFFFFFFEu;
inline constexpr u32 P384_R2_2 = 0x00000000u;
inline constexpr u32 P384_R2_3 = 0x00000002u;
inline constexpr u32 P384_R2_4 = 0x00000000u;
inline constexpr u32 P384_R2_5 = 0xFFFFFFFEu;
inline constexpr u32 P384_R2_6 = 0x00000000u;
inline constexpr u32 P384_R2_7 = 0x00000002u;
inline constexpr u32 P384_R2_8 = 0x00000001u;

#ifdef __CUDACC__

// Constant-memory modulus for authentic generic 12x u32 CIOS control (prevents constant-folding p limbs)
__device__ __constant__ static const u32 kP384GenericMod[12] = {
    0xFFFFFFFFu, 0x00000000u, 0x00000000u, 0xFFFFFFFFu,
    0xFFFFFFFEu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu,
    0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu
};

__device__ __constant__ static const u32 kP384GenericN0 = 0x00000001u;

// ============================================================================
// 1T Basic P-384 Field Operations (csub_p, add, sub)
// ============================================================================

// Branchless 1-pass canonicalization: [0, 2^384) -> bit-exact [0, p_384)
__device__ __forceinline__ fe384 fe_p384_csub_p(fe384 a) {
    u32 t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, bw;
    asm(
        "sub.cc.u32  %0,  %13, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %1,  %14, 0;\n\t"
        "subc.cc.u32 %2,  %15, 0;\n\t"
        "subc.cc.u32 %3,  %16, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %4,  %17, 0xFFFFFFFE;\n\t"
        "subc.cc.u32 %5,  %18, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %6,  %19, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %7,  %20, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %8,  %21, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %9,  %22, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %10, %23, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %11, %24, 0xFFFFFFFF;\n\t"
        "subc.u32    %12, 0,   0;\n\t"
        : "=&r"(t0), "=&r"(t1), "=&r"(t2), "=&r"(t3),
          "=&r"(t4), "=&r"(t5), "=&r"(t6), "=&r"(t7),
          "=&r"(t8), "=&r"(t9), "=&r"(t10), "=&r"(t11), "=&r"(bw)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3),
          "r"(a.v4), "r"(a.v5), "r"(a.v6), "r"(a.v7),
          "r"(a.v8), "r"(a.v9), "r"(a.v10), "r"(a.v11)
    );
    return fe384{
        (a.v0  & bw) | (t0  & ~bw), (a.v1  & bw) | (t1  & ~bw),
        (a.v2  & bw) | (t2  & ~bw), (a.v3  & bw) | (t3  & ~bw),
        (a.v4  & bw) | (t4  & ~bw), (a.v5  & bw) | (t5  & ~bw),
        (a.v6  & bw) | (t6  & ~bw), (a.v7  & bw) | (t7  & ~bw),
        (a.v8  & bw) | (t8  & ~bw), (a.v9  & bw) | (t9  & ~bw),
        (a.v10 & bw) | (t10 & ~bw), (a.v11 & bw) | (t11 & ~bw)
    };
}

// Sloppy addition: [0, 2^384) + [0, 2^384) -> [0, 2^384)
__device__ __forceinline__ fe384 fe_p384_add(fe384 a, fe384 b) {
    u32 s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, c;
    asm(
        "add.cc.u32  %0,  %13, %25;\n\t"
        "addc.cc.u32 %1,  %14, %26;\n\t"
        "addc.cc.u32 %2,  %15, %27;\n\t"
        "addc.cc.u32 %3,  %16, %28;\n\t"
        "addc.cc.u32 %4,  %17, %29;\n\t"
        "addc.cc.u32 %5,  %18, %30;\n\t"
        "addc.cc.u32 %6,  %19, %31;\n\t"
        "addc.cc.u32 %7,  %20, %32;\n\t"
        "addc.cc.u32 %8,  %21, %33;\n\t"
        "addc.cc.u32 %9,  %22, %34;\n\t"
        "addc.cc.u32 %10, %23, %35;\n\t"
        "addc.cc.u32 %11, %24, %36;\n\t"
        "addc.u32    %12, 0,   0;\n\t"
        : "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3),
          "=&r"(s4), "=&r"(s5), "=&r"(s6), "=&r"(s7),
          "=&r"(s8), "=&r"(s9), "=&r"(s10), "=&r"(s11), "=&r"(c)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3),
          "r"(a.v4), "r"(a.v5), "r"(a.v6), "r"(a.v7),
          "r"(a.v8), "r"(a.v9), "r"(a.v10), "r"(a.v11),
          "r"(b.v0), "r"(b.v1), "r"(b.v2), "r"(b.v3),
          "r"(b.v4), "r"(b.v5), "r"(b.v6), "r"(b.v7),
          "r"(b.v8), "r"(b.v9), "r"(b.v10), "r"(b.v11)
    );
    asm(
        "{\n\t"
        ".reg .u32 m, c2;\n\t"
        "sub.u32     m,   0,   %12;\n\t"
        "add.cc.u32  %0,  %0,  %12;\n\t"
        "addc.cc.u32 %1,  %1,  m;\n\t"
        "addc.cc.u32 %2,  %2,  m;\n\t"
        "addc.cc.u32 %3,  %3,  0;\n\t"
        "addc.cc.u32 %4,  %4,  %12;\n\t"
        "addc.cc.u32 %5,  %5,  0;\n\t"
        "addc.cc.u32 %6,  %6,  0;\n\t"
        "addc.cc.u32 %7,  %7,  0;\n\t"
        "addc.cc.u32 %8,  %8,  0;\n\t"
        "addc.cc.u32 %9,  %9,  0;\n\t"
        "addc.cc.u32 %10, %10, 0;\n\t"
        "addc.cc.u32 %11, %11, 0;\n\t"
        "addc.u32    c2,  0,   0;\n\t"
        "sub.u32     m,   0,   c2;\n\t"
        "add.cc.u32  %0,  %0,  c2;\n\t"
        "addc.cc.u32 %1,  %1,  m;\n\t"
        "addc.cc.u32 %2,  %2,  m;\n\t"
        "addc.cc.u32 %3,  %3,  0;\n\t"
        "addc.cc.u32 %4,  %4,  c2;\n\t"
        "addc.u32    %5,  %5,  0;\n\t"
        "}\n\t"
        : "+&r"(s0), "+&r"(s1), "+&r"(s2), "+&r"(s3),
          "+&r"(s4), "+&r"(s5), "+&r"(s6), "+&r"(s7),
          "+&r"(s8), "+&r"(s9), "+&r"(s10), "+&r"(s11)
        : "r"(c)
    );
    return fe384{s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11};
}

// Sloppy subtraction: [0, 2^384) - [0, 2^384) -> [0, 2^384)
__device__ __forceinline__ fe384 fe_p384_sub(fe384 a, fe384 b) {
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
        "{\n\t"
        ".reg .u32 c0, bw2;\n\t"
        "and.b32     c0,  %12, 1;\n\t"
        "sub.cc.u32  %0,  %0,  c0;\n\t"
        "subc.cc.u32 %1,  %1,  %12;\n\t"
        "subc.cc.u32 %2,  %2,  %12;\n\t"
        "subc.cc.u32 %3,  %3,  0;\n\t"
        "subc.cc.u32 %4,  %4,  c0;\n\t"
        "subc.cc.u32 %5,  %5,  0;\n\t"
        "subc.cc.u32 %6,  %6,  0;\n\t"
        "subc.cc.u32 %7,  %7,  0;\n\t"
        "subc.cc.u32 %8,  %8,  0;\n\t"
        "subc.cc.u32 %9,  %9,  0;\n\t"
        "subc.cc.u32 %10, %10, 0;\n\t"
        "subc.cc.u32 %11, %11, 0;\n\t"
        "subc.u32    bw2, 0,   0;\n\t"
        "and.b32     c0,  bw2, 1;\n\t"
        "sub.cc.u32  %0,  %0,  c0;\n\t"
        "subc.cc.u32 %1,  %1,  bw2;\n\t"
        "subc.cc.u32 %2,  %2,  bw2;\n\t"
        "subc.cc.u32 %3,  %3,  0;\n\t"
        "subc.cc.u32 %4,  %4,  c0;\n\t"
        "subc.cc.u32 %5,  %5,  0;\n\t"
        "subc.cc.u32 %6,  %6,  0;\n\t"
        "subc.cc.u32 %7,  %7,  0;\n\t"
        "subc.cc.u32 %8,  %8,  0;\n\t"
        "subc.cc.u32 %9,  %9,  0;\n\t"
        "subc.cc.u32 %10, %10, 0;\n\t"
        "subc.u32    %11, %11, 0;\n\t"
        "}\n\t"
        : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3),
          "+&r"(d4), "+&r"(d5), "+&r"(d6), "+&r"(d7),
          "+&r"(d8), "+&r"(d9), "+&r"(d10), "+&r"(d11)
        : "r"(bw)
    );
    return fe384{d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11};
}

// ============================================================================
// Shared 12x12 -> 24-limb (768-bit) PTX Multiply and 78-product Squaring
// ============================================================================

#define P384_MUL12_ROW_ADD_(r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, ai, b) \
    asm( \
        "mad.lo.cc.u32  %0,  %13, %14, %0;\n\t" \
        "madc.lo.cc.u32 %1,  %13, %15, %1;\n\t" \
        "madc.lo.cc.u32 %2,  %13, %16, %2;\n\t" \
        "madc.lo.cc.u32 %3,  %13, %17, %3;\n\t" \
        "madc.lo.cc.u32 %4,  %13, %18, %4;\n\t" \
        "madc.lo.cc.u32 %5,  %13, %19, %5;\n\t" \
        "madc.lo.cc.u32 %6,  %13, %20, %6;\n\t" \
        "madc.lo.cc.u32 %7,  %13, %21, %7;\n\t" \
        "madc.lo.cc.u32 %8,  %13, %22, %8;\n\t" \
        "madc.lo.cc.u32 %9,  %13, %23, %9;\n\t" \
        "madc.lo.cc.u32 %10, %13, %24, %10;\n\t" \
        "madc.lo.cc.u32 %11, %13, %25, %11;\n\t" \
        "addc.u32       %12, 0,   0;\n\t" \
        "mad.hi.cc.u32  %1,  %13, %14, %1;\n\t" \
        "madc.hi.cc.u32 %2,  %13, %15, %2;\n\t" \
        "madc.hi.cc.u32 %3,  %13, %16, %3;\n\t" \
        "madc.hi.cc.u32 %4,  %13, %17, %4;\n\t" \
        "madc.hi.cc.u32 %5,  %13, %18, %5;\n\t" \
        "madc.hi.cc.u32 %6,  %13, %19, %6;\n\t" \
        "madc.hi.cc.u32 %7,  %13, %20, %7;\n\t" \
        "madc.hi.cc.u32 %8,  %13, %21, %8;\n\t" \
        "madc.hi.cc.u32 %9,  %13, %22, %9;\n\t" \
        "madc.hi.cc.u32 %10, %13, %23, %10;\n\t" \
        "madc.hi.cc.u32 %11, %13, %24, %11;\n\t" \
        "madc.hi.u32    %12, %13, %25, %12;\n\t" \
        : "+&r"(r0), "+&r"(r1), "+&r"(r2), "+&r"(r3), \
          "+&r"(r4), "+&r"(r5), "+&r"(r6), "+&r"(r7), \
          "+&r"(r8), "+&r"(r9), "+&r"(r10), "+&r"(r11), "=&r"(r12) \
        : "r"(ai), \
          "r"(b.v0), "r"(b.v1), "r"(b.v2), "r"(b.v3), \
          "r"(b.v4), "r"(b.v5), "r"(b.v6), "r"(b.v7), \
          "r"(b.v8), "r"(b.v9), "r"(b.v10), "r"(b.v11) \
    )

// Accumulate ai * b[0..11] into existing (r0..r12) returning carry out c_out
#define P384_MUL12_ROW_ACC_(r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, c_out, ai, b) \
    asm( \
        "{\n\t" \
        ".reg .u32 tmp_c;\n\t" \
        "mad.lo.cc.u32  %0,  %14, %15, %0;\n\t" \
        "madc.lo.cc.u32 %1,  %14, %16, %1;\n\t" \
        "madc.lo.cc.u32 %2,  %14, %17, %2;\n\t" \
        "madc.lo.cc.u32 %3,  %14, %18, %3;\n\t" \
        "madc.lo.cc.u32 %4,  %14, %19, %4;\n\t" \
        "madc.lo.cc.u32 %5,  %14, %20, %5;\n\t" \
        "madc.lo.cc.u32 %6,  %14, %21, %6;\n\t" \
        "madc.lo.cc.u32 %7,  %14, %22, %7;\n\t" \
        "madc.lo.cc.u32 %8,  %14, %23, %8;\n\t" \
        "madc.lo.cc.u32 %9,  %14, %24, %9;\n\t" \
        "madc.lo.cc.u32 %10, %14, %25, %10;\n\t" \
        "madc.lo.cc.u32 %11, %14, %26, %11;\n\t" \
        "addc.cc.u32    %12, %12, 0;\n\t" \
        "addc.u32       tmp_c, 0, 0;\n\t" \
        "mad.hi.cc.u32  %1,  %14, %15, %1;\n\t" \
        "madc.hi.cc.u32 %2,  %14, %16, %2;\n\t" \
        "madc.hi.cc.u32 %3,  %14, %17, %3;\n\t" \
        "madc.hi.cc.u32 %4,  %14, %18, %4;\n\t" \
        "madc.hi.cc.u32 %5,  %14, %19, %5;\n\t" \
        "madc.hi.cc.u32 %6,  %14, %20, %6;\n\t" \
        "madc.hi.cc.u32 %7,  %14, %21, %7;\n\t" \
        "madc.hi.cc.u32 %8,  %14, %22, %8;\n\t" \
        "madc.hi.cc.u32 %9,  %14, %23, %9;\n\t" \
        "madc.hi.cc.u32 %10, %14, %24, %10;\n\t" \
        "madc.hi.cc.u32 %11, %14, %25, %11;\n\t" \
        "madc.hi.cc.u32 %12, %14, %26, %12;\n\t" \
        "addc.u32       %13, tmp_c, 0;\n\t" \
        "}\n\t" \
        : "+&r"(r0), "+&r"(r1), "+&r"(r2), "+&r"(r3), \
          "+&r"(r4), "+&r"(r5), "+&r"(r6), "+&r"(r7), \
          "+&r"(r8), "+&r"(r9), "+&r"(r10), "+&r"(r11), \
          "+&r"(r12), "=&r"(c_out) \
        : "r"(ai), \
          "r"(b.v0), "r"(b.v1), "r"(b.v2), "r"(b.v3), \
          "r"(b.v4), "r"(b.v5), "r"(b.v6), "r"(b.v7), \
          "r"(b.v8), "r"(b.v9), "r"(b.v10), "r"(b.v11) \
    )

__device__ __forceinline__ void fe_p384_mul768_ptx(
        fe384 a, fe384 b,
        u32& t0,  u32& t1,  u32& t2,  u32& t3,  u32& t4,  u32& t5,
        u32& t6,  u32& t7,  u32& t8,  u32& t9,  u32& t10, u32& t11,
        u32& t12, u32& t13, u32& t14, u32& t15, u32& t16, u32& t17,
        u32& t18, u32& t19, u32& t20, u32& t21, u32& t22, u32& t23) {
    // Row 0: a.v0 * b[0..11] -> t[0..12]
    asm(
        "mul.lo.u32     %0,  %13, %14;\n\t"
        "mul.hi.u32     %1,  %13, %14;\n\t"
        "mul.hi.u32     %2,  %13, %15;\n\t"
        "mul.hi.u32     %3,  %13, %16;\n\t"
        "mul.hi.u32     %4,  %13, %17;\n\t"
        "mul.hi.u32     %5,  %13, %18;\n\t"
        "mul.hi.u32     %6,  %13, %19;\n\t"
        "mul.hi.u32     %7,  %13, %20;\n\t"
        "mul.hi.u32     %8,  %13, %21;\n\t"
        "mul.hi.u32     %9,  %13, %22;\n\t"
        "mul.hi.u32     %10, %13, %23;\n\t"
        "mul.hi.u32     %11, %13, %24;\n\t"
        "mul.hi.u32     %12, %13, %25;\n\t"
        "mad.lo.cc.u32  %1,  %13, %15, %1;\n\t"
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
        : "=&r"(t0), "=&r"(t1), "=&r"(t2), "=&r"(t3),
          "=&r"(t4), "=&r"(t5), "=&r"(t6), "=&r"(t7),
          "=&r"(t8), "=&r"(t9), "=&r"(t10), "=&r"(t11), "=&r"(t12)
        : "r"(a.v0),
          "r"(b.v0), "r"(b.v1), "r"(b.v2), "r"(b.v3),
          "r"(b.v4), "r"(b.v5), "r"(b.v6), "r"(b.v7),
          "r"(b.v8), "r"(b.v9), "r"(b.v10), "r"(b.v11)
    );
    P384_MUL12_ROW_ADD_(t1,  t2,  t3,  t4,  t5,  t6,  t7,  t8,  t9,  t10, t11, t12, t13, a.v1,  b);
    P384_MUL12_ROW_ADD_(t2,  t3,  t4,  t5,  t6,  t7,  t8,  t9,  t10, t11, t12, t13, t14, a.v2,  b);
    P384_MUL12_ROW_ADD_(t3,  t4,  t5,  t6,  t7,  t8,  t9,  t10, t11, t12, t13, t14, t15, a.v3,  b);
    P384_MUL12_ROW_ADD_(t4,  t5,  t6,  t7,  t8,  t9,  t10, t11, t12, t13, t14, t15, t16, a.v4,  b);
    P384_MUL12_ROW_ADD_(t5,  t6,  t7,  t8,  t9,  t10, t11, t12, t13, t14, t15, t16, t17, a.v5,  b);
    P384_MUL12_ROW_ADD_(t6,  t7,  t8,  t9,  t10, t11, t12, t13, t14, t15, t16, t17, t18, a.v6,  b);
    P384_MUL12_ROW_ADD_(t7,  t8,  t9,  t10, t11, t12, t13, t14, t15, t16, t17, t18, t19, a.v7,  b);
    P384_MUL12_ROW_ADD_(t8,  t9,  t10, t11, t12, t13, t14, t15, t16, t17, t18, t19, t20, a.v8,  b);
    P384_MUL12_ROW_ADD_(t9,  t10, t11, t12, t13, t14, t15, t16, t17, t18, t19, t20, t21, a.v9,  b);
    P384_MUL12_ROW_ADD_(t10, t11, t12, t13, t14, t15, t16, t17, t18, t19, t20, t21, t22, a.v10, b);
    P384_MUL12_ROW_ADD_(t11, t12, t13, t14, t15, t16, t17, t18, t19, t20, t21, t22, t23, a.v11, b);
}

// Dedicated 78-product (66 cross + 12 diag) 12x32 squaring -> 24x u32 (768-bit)
__device__ __forceinline__ void fe_p384_sqr768_ptx(
        fe384 a,
        u32& t0,  u32& t1,  u32& t2,  u32& t3,  u32& t4,  u32& t5,
        u32& t6,  u32& t7,  u32& t8,  u32& t9,  u32& t10, u32& t11,
        u32& t12, u32& t13, u32& t14, u32& t15, u32& t16, u32& t17,
        u32& t18, u32& t19, u32& t20, u32& t21, u32& t22, u32& t23) {
    // Row 0: a0 * a[1..11] -> t[1..12]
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
    // Row 1: a1 * a[2..11] -> t[3..13]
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
    // Row 2: a2 * a[3..11] -> t[5..14]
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
    // Row 3: a3 * a[4..11] -> t[7..15]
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
    // Row 4: a4 * a[5..11] -> t[9..16]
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
    // Rows 5..10: a[5..10] * a[i+1..11] -> t[11..22]
    asm(
        // Row 5: a5 * a[6..11] -> t[11..17]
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
        // Row 6: a6 * a[7..11] -> t[13..18]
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
        // Row 7: a7 * a[8..11] -> t[15..19]
        "mad.lo.cc.u32  %4,  %14, %15, %4;\n\t"
        "madc.lo.cc.u32 %5,  %14, %16, %5;\n\t"
        "madc.lo.cc.u32 %6,  %14, %17, %6;\n\t"
        "madc.lo.cc.u32 %7,  %14, %18, %7;\n\t"
        "addc.u32       %8,  0,   0;\n\t"
        "mad.hi.cc.u32  %5,  %14, %15, %5;\n\t"
        "madc.hi.cc.u32 %6,  %14, %16, %6;\n\t"
        "madc.hi.cc.u32 %7,  %14, %17, %7;\n\t"
        "madc.hi.u32    %8,  %14, %18, %8;\n\t"
        // Row 8: a8 * a[9..11] -> t[17..20]
        "mad.lo.cc.u32  %6,  %15, %16, %6;\n\t"
        "madc.lo.cc.u32 %7,  %15, %17, %7;\n\t"
        "madc.lo.cc.u32 %8,  %15, %18, %8;\n\t"
        "addc.u32       %9,  0,   0;\n\t"
        "mad.hi.cc.u32  %7,  %15, %16, %7;\n\t"
        "madc.hi.cc.u32 %8,  %15, %17, %8;\n\t"
        "madc.hi.u32    %9,  %15, %18, %9;\n\t"
        // Row 9: a9 * a[10..11] -> t[19..21]
        "mad.lo.cc.u32  %8,  %16, %17, %8;\n\t"
        "madc.lo.cc.u32 %9,  %16, %18, %9;\n\t"
        "addc.u32       %10, 0,   0;\n\t"
        "mad.hi.cc.u32  %9,  %16, %17, %9;\n\t"
        "madc.hi.u32    %10, %16, %18, %10;\n\t"
        // Row 10: a10 * a11 -> t[21..22]
        "mad.lo.cc.u32  %10, %17, %18, %10;\n\t"
        "madc.hi.u32    %11, %17, %18, 0;\n\t"
        : "+&r"(t11), "+&r"(t12), "+&r"(t13), "+&r"(t14), "+&r"(t15), "+&r"(t16),
          "=&r"(t17), "=&r"(t18), "=&r"(t19), "=&r"(t20), "=&r"(t21), "=&r"(t22)
        : "r"(a.v5), "r"(a.v6), "r"(a.v7), "r"(a.v8), "r"(a.v9), "r"(a.v10), "r"(a.v11)
    );
    // Double cross products t[1..22] -> t[1..23]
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
    // Add diagonal squares a[0..5]^2 into t[0..11], carry c_mid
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
    // Propagate c_mid into t[12..23], then add diagonal squares a[6..11]^2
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

// ============================================================================
// Engine 1: 1T Radix-2^128 Zero-IMAD-Reduction Montgomery (`128-128-128`)
// Exploits -p_384^{-1} === 1 + 2^32 + 2^64 (mod 2^128).
// ============================================================================

// Compute S[0..11] = (Q * p_384 + T_lo) >> 128 where S[5..7] == fill (0 IMAD, 29 PTX)
__device__ __forceinline__ void p384_red128_block_ptx(
        u32 t0, u32 t1, u32 t2, u32 t3,
        u32& s0, u32& s1, u32& s2, u32& s3, u32& s4,
        u32& fill, u32& s8, u32& s9, u32& s10, u32& s11) {
    asm(
        "{\n\t"
        ".reg .u32 q1, u2, u3, q2, q3, tmp, cp, cn, p0, p1, r0, r1, r2, r3, r4;\n\t"
        // Step A: Q = T_lo * (1 + 2^32 + 2^64) mod 2^128 (q0 = t0)
        "add.cc.u32  q1,  %11, %10;\n\t"
        "addc.cc.u32 u2,  %12, %11;\n\t"
        "addc.u32    u3,  %13, %12;\n\t"
        "add.cc.u32  q2,  u2,  %10;\n\t"
        "addc.u32    q3,  u3,  %11;\n\t"
        // Step B: 128-bit boundary carries cp and cn
        "add.cc.u32  tmp, %11, %10;\n\t"
        "addc.cc.u32 tmp, %12, q1;\n\t"
        "addc.cc.u32 tmp, %13, q2;\n\t"
        "addc.u32    cp,  0,   0;\n\t"
        "add.cc.u32  tmp, q3,  %10;\n\t"
        "addc.u32    cn,  0,   0;\n\t"
        // Step C: (p0, p1) = q3 - cn + cp (borrow-free)
        "sub.u32     p0,  q3,  cn;\n\t"
        "add.cc.u32  p0,  p0,  cp;\n\t"
        "addc.u32    p1,  0,   0;\n\t"
        // Step D: R[0..4] = Q + (Q >> 32)
        "add.cc.u32  r0,  %10, q1;\n\t"
        "addc.cc.u32 r1,  q1,  q2;\n\t"
        "addc.cc.u32 r2,  q2,  q3;\n\t"
        "addc.cc.u32 r3,  q3,  0;\n\t"
        "addc.u32    r4,  0,   0;\n\t"
        // Step E: S = (Q*p_384 + T_lo) >> 128 (0 IMAD; S[5..7] == fill)
        "sub.cc.u32  %0,  p0,  r0;\n\t"
        "subc.cc.u32 %1,  p1,  r1;\n\t"
        "subc.cc.u32 %2,  0,   r2;\n\t"
        "subc.cc.u32 %3,  0,   r3;\n\t"
        "subc.cc.u32 %4,  0,   r4;\n\t"
        "subc.cc.u32 %5,  0,   0;\n\t"
        "subc.cc.u32 %6,  %10, 0;\n\t"
        "subc.cc.u32 %7,  q1,  0;\n\t"
        "subc.cc.u32 %8,  q2,  0;\n\t"
        "subc.u32    %9,  q3,  0;\n\t"
        "}\n\t"
        : "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3), "=&r"(s4),
          "=&r"(fill), "=&r"(s8), "=&r"(s9), "=&r"(s10), "=&r"(s11)
        : "r"(t0), "r"(t1), "r"(t2), "r"(t3)
    );
}

// Branchless fold of top carry ct in {0, 1}: res += ct * (2^384 - p_384)
__device__ __forceinline__ fe384 p384_fold_ct_ptx(
        u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5,
        u32 r6, u32 r7, u32 r8, u32 r9, u32 r10, u32 r11, u32 ct) {
    asm(
        "{\n\t"
        ".reg .u32 m;\n\t"
        "sub.u32     m,   0,   %12;\n\t"
        "add.cc.u32  %0,  %0,  %12;\n\t"
        "addc.cc.u32 %1,  %1,  m;\n\t"
        "addc.cc.u32 %2,  %2,  m;\n\t"
        "addc.cc.u32 %3,  %3,  0;\n\t"
        "addc.cc.u32 %4,  %4,  %12;\n\t"
        "addc.cc.u32 %5,  %5,  0;\n\t"
        "addc.cc.u32 %6,  %6,  0;\n\t"
        "addc.cc.u32 %7,  %7,  0;\n\t"
        "addc.cc.u32 %8,  %8,  0;\n\t"
        "addc.cc.u32 %9,  %9,  0;\n\t"
        "addc.cc.u32 %10, %10, 0;\n\t"
        "addc.u32    %11, %11, 0;\n\t"
        "}\n\t"
        : "+&r"(r0), "+&r"(r1), "+&r"(r2), "+&r"(r3),
          "+&r"(r4), "+&r"(r5), "+&r"(r6), "+&r"(r7),
          "+&r"(r8), "+&r"(r9), "+&r"(r10), "+&r"(r11)
        : "r"(ct)
    );
    return fe384{r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11};
}

// Standalone 768 -> 384 zero-IMAD 128-128-128 reducer (used by sqr768 and from_mont)
__device__ __forceinline__ fe384 fe_p384_mont_red768(
        u32 t0,  u32 t1,  u32 t2,  u32 t3,  u32 t4,  u32 t5,
        u32 t6,  u32 t7,  u32 t8,  u32 t9,  u32 t10, u32 t11,
        u32 t12, u32 t13, u32 t14, u32 t15, u32 t16, u32 t17,
        u32 t18, u32 t19, u32 t20, u32 t21, u32 t22, u32 t23) {
    u32 s0, s1, s2, s3, s4, fill, s8, s9, s10, s11, ct = 0u;
    // Round 0: reduce t[0..3] -> add S[0..11] into t[4..15], propagate to t[16..23], ct
    p384_red128_block_ptx(t0, t1, t2, t3, s0, s1, s2, s3, s4, fill, s8, s9, s10, s11);
    u32 c_mid;
    asm(
        "add.cc.u32  %0,  %0,  %13;\n\t"
        "addc.cc.u32 %1,  %1,  %14;\n\t"
        "addc.cc.u32 %2,  %2,  %15;\n\t"
        "addc.cc.u32 %3,  %3,  %16;\n\t"
        "addc.cc.u32 %4,  %4,  %17;\n\t"
        "addc.cc.u32 %5,  %5,  %18;\n\t"
        "addc.cc.u32 %6,  %6,  %18;\n\t"
        "addc.cc.u32 %7,  %7,  %18;\n\t"
        "addc.cc.u32 %8,  %8,  %19;\n\t"
        "addc.cc.u32 %9,  %9,  %20;\n\t"
        "addc.cc.u32 %10, %10, %21;\n\t"
        "addc.cc.u32 %11, %11, %22;\n\t"
        "addc.u32    %12, 0,   0;\n\t"
        : "+&r"(t4), "+&r"(t5), "+&r"(t6), "+&r"(t7),
          "+&r"(t8), "+&r"(t9), "+&r"(t10), "+&r"(t11),
          "+&r"(t12), "+&r"(t13), "+&r"(t14), "+&r"(t15), "=&r"(c_mid)
        : "r"(s0), "r"(s1), "r"(s2), "r"(s3), "r"(s4),
          "r"(fill), "r"(s8), "r"(s9), "r"(s10), "r"(s11)
    );
    asm(
        "add.cc.u32  %0, %0, %9;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"
        "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.cc.u32 %6, %6, 0;\n\t"
        "addc.cc.u32 %7, %7, 0;\n\t"
        "addc.u32    %8, %8, 0;\n\t"
        : "+&r"(t16), "+&r"(t17), "+&r"(t18), "+&r"(t19),
          "+&r"(t20), "+&r"(t21), "+&r"(t22), "+&r"(t23), "+&r"(ct)
        : "r"(c_mid)
    );

    // Round 1: reduce t[4..7] -> add S[0..11] into t[8..19], propagate to t[20..23], ct
    p384_red128_block_ptx(t4, t5, t6, t7, s0, s1, s2, s3, s4, fill, s8, s9, s10, s11);
    asm(
        "add.cc.u32  %0,  %0,  %13;\n\t"
        "addc.cc.u32 %1,  %1,  %14;\n\t"
        "addc.cc.u32 %2,  %2,  %15;\n\t"
        "addc.cc.u32 %3,  %3,  %16;\n\t"
        "addc.cc.u32 %4,  %4,  %17;\n\t"
        "addc.cc.u32 %5,  %5,  %18;\n\t"
        "addc.cc.u32 %6,  %6,  %18;\n\t"
        "addc.cc.u32 %7,  %7,  %18;\n\t"
        "addc.cc.u32 %8,  %8,  %19;\n\t"
        "addc.cc.u32 %9,  %9,  %20;\n\t"
        "addc.cc.u32 %10, %10, %21;\n\t"
        "addc.cc.u32 %11, %11, %22;\n\t"
        "addc.u32    %12, 0,   0;\n\t"
        : "+&r"(t8), "+&r"(t9), "+&r"(t10), "+&r"(t11),
          "+&r"(t12), "+&r"(t13), "+&r"(t14), "+&r"(t15),
          "+&r"(t16), "+&r"(t17), "+&r"(t18), "+&r"(t19), "=&r"(c_mid)
        : "r"(s0), "r"(s1), "r"(s2), "r"(s3), "r"(s4),
          "r"(fill), "r"(s8), "r"(s9), "r"(s10), "r"(s11)
    );
    asm(
        "add.cc.u32  %0, %0, %5;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.u32    %4, %4, 0;\n\t"
        : "+&r"(t20), "+&r"(t21), "+&r"(t22), "+&r"(t23), "+&r"(ct)
        : "r"(c_mid)
    );

    // Round 2: reduce t[8..11] -> add S[0..11] into t[12..23], ct
    p384_red128_block_ptx(t8, t9, t10, t11, s0, s1, s2, s3, s4, fill, s8, s9, s10, s11);
    asm(
        "add.cc.u32  %0,  %0,  %13;\n\t"
        "addc.cc.u32 %1,  %1,  %14;\n\t"
        "addc.cc.u32 %2,  %2,  %15;\n\t"
        "addc.cc.u32 %3,  %3,  %16;\n\t"
        "addc.cc.u32 %4,  %4,  %17;\n\t"
        "addc.cc.u32 %5,  %5,  %18;\n\t"
        "addc.cc.u32 %6,  %6,  %18;\n\t"
        "addc.cc.u32 %7,  %7,  %18;\n\t"
        "addc.cc.u32 %8,  %8,  %19;\n\t"
        "addc.cc.u32 %9,  %9,  %20;\n\t"
        "addc.cc.u32 %10, %10, %21;\n\t"
        "addc.cc.u32 %11, %11, %22;\n\t"
        "addc.u32    %12, %12, 0;\n\t"
        : "+&r"(t12), "+&r"(t13), "+&r"(t14), "+&r"(t15),
          "+&r"(t16), "+&r"(t17), "+&r"(t18), "+&r"(t19),
          "+&r"(t20), "+&r"(t21), "+&r"(t22), "+&r"(t23), "+&r"(ct)
        : "r"(s0), "r"(s1), "r"(s2), "r"(s3), "r"(s4),
          "r"(fill), "r"(s8), "r"(s9), "r"(s10), "r"(s11)
    );

    return p384_fold_ct_ptx(t12, t13, t14, t15, t16, t17, t18, t19, t20, t21, t22, t23, ct);
}

// Helper: interleaved 4-row multiply-accumulate + 128-bit zero-IMAD reduction
__device__ __forceinline__ void p384_block_cios_round_(
        u32& w0, u32& w1, u32& w2, u32& w3, u32& w4, u32& w5,
        u32& w6, u32& w7, u32& w8, u32& w9, u32& w10, u32& w11, u32& w12,
        u32 a0, u32 a1, u32 a2, u32 a3, fe384 b) {
    u32 w13, w14, w15, w16;
    P384_MUL12_ROW_ACC_(w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, a0, b);
    P384_MUL12_ROW_ACC_(w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, a1, b);
    P384_MUL12_ROW_ACC_(w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15, a2, b);
    P384_MUL12_ROW_ACC_(w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15, w16, a3, b);

    u32 s0, s1, s2, s3, s4, fill, s8, s9, s10, s11;
    p384_red128_block_ptx(w0, w1, w2, w3, s0, s1, s2, s3, s4, fill, s8, s9, s10, s11);
    asm(
        "add.cc.u32  %0,  %13, %25;\n\t"
        "addc.cc.u32 %1,  %14, %26;\n\t"
        "addc.cc.u32 %2,  %15, %27;\n\t"
        "addc.cc.u32 %3,  %16, %28;\n\t"
        "addc.cc.u32 %4,  %17, %29;\n\t"
        "addc.cc.u32 %5,  %18, %30;\n\t"
        "addc.cc.u32 %6,  %19, %30;\n\t"
        "addc.cc.u32 %7,  %20, %30;\n\t"
        "addc.cc.u32 %8,  %21, %31;\n\t"
        "addc.cc.u32 %9,  %22, %32;\n\t"
        "addc.cc.u32 %10, %23, %33;\n\t"
        "addc.cc.u32 %11, %24, %34;\n\t"
        "addc.u32    %12, %35, 0;\n\t"
        : "=&r"(w0), "=&r"(w1), "=&r"(w2), "=&r"(w3),
          "=&r"(w4), "=&r"(w5), "=&r"(w6), "=&r"(w7),
          "=&r"(w8), "=&r"(w9), "=&r"(w10), "=&r"(w11), "=&r"(w12)
        : "r"(w4),  "r"(w5),  "r"(w6),  "r"(w7),
          "r"(w8),  "r"(w9),  "r"(w10), "r"(w11),
          "r"(w12), "r"(w13), "r"(w14), "r"(w15),
          "r"(s0), "r"(s1), "r"(s2), "r"(s3), "r"(s4),
          "r"(fill), "r"(s8), "r"(s9), "r"(s10), "r"(s11), "r"(w16)
    );
}

// 1T Interleaved Radix-2^128 Block-Montgomery multiply (17 acc regs, 0 IMAD in reduction!)
__device__ __forceinline__ fe384 fe_p384_mul_mont128(fe384 a, fe384 b) {
    u32 w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15;
    // Round 0: w[0..15] = a[0..3] * b[0..11]
    asm(
        "mul.lo.u32     %0,  %13, %14;\n\t"
        "mul.hi.u32     %1,  %13, %14;\n\t"
        "mul.hi.u32     %2,  %13, %15;\n\t"
        "mul.hi.u32     %3,  %13, %16;\n\t"
        "mul.hi.u32     %4,  %13, %17;\n\t"
        "mul.hi.u32     %5,  %13, %18;\n\t"
        "mul.hi.u32     %6,  %13, %19;\n\t"
        "mul.hi.u32     %7,  %13, %20;\n\t"
        "mul.hi.u32     %8,  %13, %21;\n\t"
        "mul.hi.u32     %9,  %13, %22;\n\t"
        "mul.hi.u32     %10, %13, %23;\n\t"
        "mul.hi.u32     %11, %13, %24;\n\t"
        "mul.hi.u32     %12, %13, %25;\n\t"
        "mad.lo.cc.u32  %1,  %13, %15, %1;\n\t"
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
        : "=&r"(w0), "=&r"(w1), "=&r"(w2), "=&r"(w3),
          "=&r"(w4), "=&r"(w5), "=&r"(w6), "=&r"(w7),
          "=&r"(w8), "=&r"(w9), "=&r"(w10), "=&r"(w11), "=&r"(w12)
        : "r"(a.v0),
          "r"(b.v0), "r"(b.v1), "r"(b.v2), "r"(b.v3),
          "r"(b.v4), "r"(b.v5), "r"(b.v6), "r"(b.v7),
          "r"(b.v8), "r"(b.v9), "r"(b.v10), "r"(b.v11)
    );
    P384_MUL12_ROW_ADD_(w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, a.v1, b);
    P384_MUL12_ROW_ADD_(w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, a.v2, b);
    P384_MUL12_ROW_ADD_(w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15, a.v3, b);

    u32 s0, s1, s2, s3, s4, fill, s8, s9, s10, s11;
    p384_red128_block_ptx(w0, w1, w2, w3, s0, s1, s2, s3, s4, fill, s8, s9, s10, s11);
    asm(
        "add.cc.u32  %0,  %13, %25;\n\t"
        "addc.cc.u32 %1,  %14, %26;\n\t"
        "addc.cc.u32 %2,  %15, %27;\n\t"
        "addc.cc.u32 %3,  %16, %28;\n\t"
        "addc.cc.u32 %4,  %17, %29;\n\t"
        "addc.cc.u32 %5,  %18, %30;\n\t"
        "addc.cc.u32 %6,  %19, %30;\n\t"
        "addc.cc.u32 %7,  %20, %30;\n\t"
        "addc.cc.u32 %8,  %21, %31;\n\t"
        "addc.cc.u32 %9,  %22, %32;\n\t"
        "addc.cc.u32 %10, %23, %33;\n\t"
        "addc.cc.u32 %11, %24, %34;\n\t"
        "addc.u32    %12, 0,   0;\n\t"
        : "=&r"(w0), "=&r"(w1), "=&r"(w2), "=&r"(w3),
          "=&r"(w4), "=&r"(w5), "=&r"(w6), "=&r"(w7),
          "=&r"(w8), "=&r"(w9), "=&r"(w10), "=&r"(w11), "=&r"(w12)
        : "r"(w4),  "r"(w5),  "r"(w6),  "r"(w7),
          "r"(w8),  "r"(w9),  "r"(w10), "r"(w11),
          "r"(w12), "r"(w13), "r"(w14), "r"(w15),
          "r"(s0), "r"(s1), "r"(s2), "r"(s3), "r"(s4),
          "r"(fill), "r"(s8), "r"(s9), "r"(s10), "r"(s11)
    );

    // Round 1 & Round 2
    p384_block_cios_round_(w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12,
                           a.v4, a.v5, a.v6, a.v7, b);
    p384_block_cios_round_(w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12,
                           a.v8, a.v9, a.v10, a.v11, b);
    return p384_fold_ct_ptx(w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12);
}

// 1T Dedicated 78-product squaring + 128-128-128 zero-IMAD reduction
__device__ __forceinline__ fe384 fe_p384_sqr_mont128(fe384 a) {
    u32 t0,  t1,  t2,  t3,  t4,  t5,  t6,  t7,  t8,  t9,  t10, t11;
    u32 t12, t13, t14, t15, t16, t17, t18, t19, t20, t21, t22, t23;
    fe_p384_sqr768_ptx(a, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11,
                       t12, t13, t14, t15, t16, t17, t18, t19, t20, t21, t22, t23);
    return fe_p384_mont_red768(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11,
                               t12, t13, t14, t15, t16, t17, t18, t19, t20, t21, t22, t23);
}

__device__ __forceinline__ fe384 fe_p384_sqr_n_mont128(fe384 a, int n) {
    #pragma unroll 1
    for (int i = 0; i < n; ++i) a = fe_p384_sqr_mont128(a);
    return a;
}

// Verified short 383S + 14M Fermat inversion chain directly in Montgomery domain
__device__ __forceinline__ fe384 fe_p384_inv_mont128(fe384 a) {
    fe384 x2  = fe_p384_mul_mont128(fe_p384_sqr_mont128(a), a);
    fe384 x3  = fe_p384_mul_mont128(fe_p384_sqr_mont128(x2), a);
    fe384 t   = fe_p384_mul_mont128(fe_p384_sqr_n_mont128(x3, 3), x3);    // x6
    t         = fe_p384_mul_mont128(fe_p384_sqr_n_mont128(t, 6), t);      // x12
    fe384 x15 = fe_p384_mul_mont128(fe_p384_sqr_n_mont128(t, 3), x3);     // x15
    fe384 x30 = fe_p384_mul_mont128(fe_p384_sqr_n_mont128(x15, 15), x15); // x30
    t         = fe_p384_mul_mont128(fe_p384_sqr_n_mont128(x30, 30), x30); // x60
    t         = fe_p384_mul_mont128(fe_p384_sqr_n_mont128(t, 60), t);     // x120
    t         = fe_p384_mul_mont128(fe_p384_sqr_n_mont128(t, 120), t);    // x240
    t         = fe_p384_mul_mont128(fe_p384_sqr_n_mont128(t, 15), x15);   // x255
    t         = fe_p384_mul_mont128(fe_p384_sqr_n_mont128(t, 31), x30);   // t1
    t         = fe_p384_mul_mont128(fe_p384_sqr_n_mont128(t, 2), x2);     // t2
    t         = fe_p384_mul_mont128(fe_p384_sqr_n_mont128(t, 94), x30);   // t3
    t         = fe_p384_mul_mont128(fe_p384_sqr_n_mont128(t, 2), a);      // p - 2
    return t;
}

// ============================================================================
// Engine 2: 1T Controlled FIPS 186-4 Solinas Reducer (12x u32 PTX)
// R = s1 + 2*s2 + s3 + s4 + s5 + s6 + s7 + 3*p_384 - s8 - s9 - s10
// ============================================================================

__device__ __forceinline__ fe384 fe_p384_solinas_red768(
        u32 c0,  u32 c1,  u32 c2,  u32 c3,  u32 c4,  u32 c5,
        u32 c6,  u32 c7,  u32 c8,  u32 c9,  u32 c10, u32 c11,
        u32 c12, u32 c13, u32 c14, u32 c15, u32 c16, u32 c17,
        u32 c18, u32 c19, u32 c20, u32 c21, u32 c22, u32 c23) {
    u32 r0 = c0, r1 = c1, r2 = c2, r3 = c3, r4 = c4, r5 = c5;
    u32 r6 = c6, r7 = c7, r8 = c8, r9 = c9, r10 = c10, r11 = c11;
    u32 k = 2u; // top limb of 3*p_384

    // + 3*p_384 bias (makes total sum strictly >= 0)
    asm(
        "add.cc.u32  %0,  %0,  0xFFFFFFFD;\n\t"
        "addc.cc.u32 %1,  %1,  2;\n\t"
        "addc.cc.u32 %2,  %2,  0;\n\t"
        "addc.cc.u32 %3,  %3,  0xFFFFFFFD;\n\t"
        "addc.cc.u32 %4,  %4,  0xFFFFFFFC;\n\t"
        "addc.cc.u32 %5,  %5,  0xFFFFFFFF;\n\t"
        "addc.cc.u32 %6,  %6,  0xFFFFFFFF;\n\t"
        "addc.cc.u32 %7,  %7,  0xFFFFFFFF;\n\t"
        "addc.cc.u32 %8,  %8,  0xFFFFFFFF;\n\t"
        "addc.cc.u32 %9,  %9,  0xFFFFFFFF;\n\t"
        "addc.cc.u32 %10, %10, 0xFFFFFFFF;\n\t"
        "addc.cc.u32 %11, %11, 0xFFFFFFFF;\n\t"
        "addc.u32    %12, %12, 0;\n\t"
        : "+&r"(r0), "+&r"(r1), "+&r"(r2), "+&r"(r3),
          "+&r"(r4), "+&r"(r5), "+&r"(r6), "+&r"(r7),
          "+&r"(r8), "+&r"(r9), "+&r"(r10), "+&r"(r11), "+&r"(k)
    );
    // + s3 = (c12..c23)
    asm(
        "add.cc.u32  %0,  %0,  %13;\n\t"
        "addc.cc.u32 %1,  %1,  %14;\n\t"
        "addc.cc.u32 %2,  %2,  %15;\n\t"
        "addc.cc.u32 %3,  %3,  %16;\n\t"
        "addc.cc.u32 %4,  %4,  %17;\n\t"
        "addc.cc.u32 %5,  %5,  %18;\n\t"
        "addc.cc.u32 %6,  %6,  %19;\n\t"
        "addc.cc.u32 %7,  %7,  %20;\n\t"
        "addc.cc.u32 %8,  %8,  %21;\n\t"
        "addc.cc.u32 %9,  %9,  %22;\n\t"
        "addc.cc.u32 %10, %10, %23;\n\t"
        "addc.cc.u32 %11, %11, %24;\n\t"
        "addc.u32    %12, %12, 0;\n\t"
        : "+&r"(r0), "+&r"(r1), "+&r"(r2), "+&r"(r3),
          "+&r"(r4), "+&r"(r5), "+&r"(r6), "+&r"(r7),
          "+&r"(r8), "+&r"(r9), "+&r"(r10), "+&r"(r11), "+&r"(k)
        : "r"(c12), "r"(c13), "r"(c14), "r"(c15),
          "r"(c16), "r"(c17), "r"(c18), "r"(c19),
          "r"(c20), "r"(c21), "r"(c22), "r"(c23)
    );
    // + s4 = (c21, c22, c23, c12..c20)
    asm(
        "add.cc.u32  %0,  %0,  %22;\n\t"
        "addc.cc.u32 %1,  %1,  %23;\n\t"
        "addc.cc.u32 %2,  %2,  %24;\n\t"
        "addc.cc.u32 %3,  %3,  %13;\n\t"
        "addc.cc.u32 %4,  %4,  %14;\n\t"
        "addc.cc.u32 %5,  %5,  %15;\n\t"
        "addc.cc.u32 %6,  %6,  %16;\n\t"
        "addc.cc.u32 %7,  %7,  %17;\n\t"
        "addc.cc.u32 %8,  %8,  %18;\n\t"
        "addc.cc.u32 %9,  %9,  %19;\n\t"
        "addc.cc.u32 %10, %10, %20;\n\t"
        "addc.cc.u32 %11, %11, %21;\n\t"
        "addc.u32    %12, %12, 0;\n\t"
        : "+&r"(r0), "+&r"(r1), "+&r"(r2), "+&r"(r3),
          "+&r"(r4), "+&r"(r5), "+&r"(r6), "+&r"(r7),
          "+&r"(r8), "+&r"(r9), "+&r"(r10), "+&r"(r11), "+&r"(k)
        : "r"(c12), "r"(c13), "r"(c14), "r"(c15),
          "r"(c16), "r"(c17), "r"(c18), "r"(c19),
          "r"(c20), "r"(c21), "r"(c22), "r"(c23)
    );
    // + s5 = (0, c23, 0, c20, c12..c19)
    asm(
        "add.cc.u32  %1,  %1,  %24;\n\t"
        "addc.cc.u32 %2,  %2,  0;\n\t"
        "addc.cc.u32 %3,  %3,  %21;\n\t"
        "addc.cc.u32 %4,  %4,  %13;\n\t"
        "addc.cc.u32 %5,  %5,  %14;\n\t"
        "addc.cc.u32 %6,  %6,  %15;\n\t"
        "addc.cc.u32 %7,  %7,  %16;\n\t"
        "addc.cc.u32 %8,  %8,  %17;\n\t"
        "addc.cc.u32 %9,  %9,  %18;\n\t"
        "addc.cc.u32 %10, %10, %19;\n\t"
        "addc.cc.u32 %11, %11, %20;\n\t"
        "addc.u32    %12, %12, 0;\n\t"
        : "+&r"(r0), "+&r"(r1), "+&r"(r2), "+&r"(r3),
          "+&r"(r4), "+&r"(r5), "+&r"(r6), "+&r"(r7),
          "+&r"(r8), "+&r"(r9), "+&r"(r10), "+&r"(r11), "+&r"(k)
        : "r"(c12), "r"(c13), "r"(c14), "r"(c15),
          "r"(c16), "r"(c17), "r"(c18), "r"(c19),
          "r"(c20), "r"(c21), "r"(c22), "r"(c23)
    );
    // + 2*s2 + s6 + s7 (compactly touching limbs 0..11)
    asm(
        // + s2 twice: (0,0,0,0, c21, c22, c23, 0..)
        "add.cc.u32  %4,  %4,  %14;\n\t"
        "addc.cc.u32 %5,  %5,  %15;\n\t"
        "addc.cc.u32 %6,  %6,  %16;\n\t"
        "addc.cc.u32 %7,  %7,  0;\n\t"
        "addc.cc.u32 %8,  %8,  0;\n\t"
        "addc.cc.u32 %9,  %9,  0;\n\t"
        "addc.cc.u32 %10, %10, 0;\n\t"
        "addc.cc.u32 %11, %11, 0;\n\t"
        "addc.u32    %12, %12, 0;\n\t"
        "add.cc.u32  %4,  %4,  %14;\n\t"
        "addc.cc.u32 %5,  %5,  %15;\n\t"
        "addc.cc.u32 %6,  %6,  %16;\n\t"
        "addc.cc.u32 %7,  %7,  0;\n\t"
        "addc.cc.u32 %8,  %8,  0;\n\t"
        "addc.cc.u32 %9,  %9,  0;\n\t"
        "addc.cc.u32 %10, %10, 0;\n\t"
        "addc.cc.u32 %11, %11, 0;\n\t"
        "addc.u32    %12, %12, 0;\n\t"
        // + s6: (0,0,0,0, c20, c21, c22, c23, 0..)
        "add.cc.u32  %4,  %4,  %13;\n\t"
        "addc.cc.u32 %5,  %5,  %14;\n\t"
        "addc.cc.u32 %6,  %6,  %15;\n\t"
        "addc.cc.u32 %7,  %7,  %16;\n\t"
        "addc.cc.u32 %8,  %8,  0;\n\t"
        "addc.cc.u32 %9,  %9,  0;\n\t"
        "addc.cc.u32 %10, %10, 0;\n\t"
        "addc.cc.u32 %11, %11, 0;\n\t"
        "addc.u32    %12, %12, 0;\n\t"
        // + s7: (c20, 0, 0, c21, c22, c23, 0..)
        "add.cc.u32  %0,  %0,  %13;\n\t"
        "addc.cc.u32 %1,  %1,  0;\n\t"
        "addc.cc.u32 %2,  %2,  0;\n\t"
        "addc.cc.u32 %3,  %3,  %14;\n\t"
        "addc.cc.u32 %4,  %4,  %15;\n\t"
        "addc.cc.u32 %5,  %5,  %16;\n\t"
        "addc.cc.u32 %6,  %6,  0;\n\t"
        "addc.cc.u32 %7,  %7,  0;\n\t"
        "addc.cc.u32 %8,  %8,  0;\n\t"
        "addc.cc.u32 %9,  %9,  0;\n\t"
        "addc.cc.u32 %10, %10, 0;\n\t"
        "addc.cc.u32 %11, %11, 0;\n\t"
        "addc.u32    %12, %12, 0;\n\t"
        : "+&r"(r0), "+&r"(r1), "+&r"(r2), "+&r"(r3),
          "+&r"(r4), "+&r"(r5), "+&r"(r6), "+&r"(r7),
          "+&r"(r8), "+&r"(r9), "+&r"(r10), "+&r"(r11), "+&r"(k)
        : "r"(c20), "r"(c21), "r"(c22), "r"(c23)
    );
    // - s8 = (c23, c12..c22)
    asm(
        "sub.cc.u32  %0,  %0,  %24;\n\t"
        "subc.cc.u32 %1,  %1,  %13;\n\t"
        "subc.cc.u32 %2,  %2,  %14;\n\t"
        "subc.cc.u32 %3,  %3,  %15;\n\t"
        "subc.cc.u32 %4,  %4,  %16;\n\t"
        "subc.cc.u32 %5,  %5,  %17;\n\t"
        "subc.cc.u32 %6,  %6,  %18;\n\t"
        "subc.cc.u32 %7,  %7,  %19;\n\t"
        "subc.cc.u32 %8,  %8,  %20;\n\t"
        "subc.cc.u32 %9,  %9,  %21;\n\t"
        "subc.cc.u32 %10, %10, %22;\n\t"
        "subc.cc.u32 %11, %11, %23;\n\t"
        "subc.u32    %12, %12, 0;\n\t"
        : "+&r"(r0), "+&r"(r1), "+&r"(r2), "+&r"(r3),
          "+&r"(r4), "+&r"(r5), "+&r"(r6), "+&r"(r7),
          "+&r"(r8), "+&r"(r9), "+&r"(r10), "+&r"(r11), "+&r"(k)
        : "r"(c12), "r"(c13), "r"(c14), "r"(c15),
          "r"(c16), "r"(c17), "r"(c18), "r"(c19),
          "r"(c20), "r"(c21), "r"(c22), "r"(c23)
    );
    // - s9 = (0, c20, c21, c22, c23, 0..) and - s10 = (0, 0, 0, c23, c23, 0..)
    asm(
        "sub.cc.u32  %1,  %1,  %13;\n\t"
        "subc.cc.u32 %2,  %2,  %14;\n\t"
        "subc.cc.u32 %3,  %3,  %15;\n\t"
        "subc.cc.u32 %4,  %4,  %16;\n\t"
        "subc.cc.u32 %5,  %5,  0;\n\t"
        "subc.cc.u32 %6,  %6,  0;\n\t"
        "subc.cc.u32 %7,  %7,  0;\n\t"
        "subc.cc.u32 %8,  %8,  0;\n\t"
        "subc.cc.u32 %9,  %9,  0;\n\t"
        "subc.cc.u32 %10, %10, 0;\n\t"
        "subc.cc.u32 %11, %11, 0;\n\t"
        "subc.u32    %12, %12, 0;\n\t"
        "sub.cc.u32  %3,  %3,  %16;\n\t"
        "subc.cc.u32 %4,  %4,  %16;\n\t"
        "subc.cc.u32 %5,  %5,  0;\n\t"
        "subc.cc.u32 %6,  %6,  0;\n\t"
        "subc.cc.u32 %7,  %7,  0;\n\t"
        "subc.cc.u32 %8,  %8,  0;\n\t"
        "subc.cc.u32 %9,  %9,  0;\n\t"
        "subc.cc.u32 %10, %10, 0;\n\t"
        "subc.cc.u32 %11, %11, 0;\n\t"
        "subc.u32    %12, %12, 0;\n\t"
        : "+&r"(r0), "+&r"(r1), "+&r"(r2), "+&r"(r3),
          "+&r"(r4), "+&r"(r5), "+&r"(r6), "+&r"(r7),
          "+&r"(r8), "+&r"(r9), "+&r"(r10), "+&r"(r11), "+&r"(k)
        : "r"(c20), "r"(c21), "r"(c22), "r"(c23)
    );
    // Fold k in [0, 8]: add k * (2^128 + 2^96 - 2^32 + 1), then fold single carry bit
    u32 m = (k != 0u) ? 1u : 0u;
    u32 mask = 0u - m;
    u32 d1 = 0u - k;
    u32 d3 = k - m;
    u32 carry_fold;
    asm(
        "add.cc.u32  %0,  %0,  %13;\n\t"
        "addc.cc.u32 %1,  %1,  %14;\n\t"
        "addc.cc.u32 %2,  %2,  %15;\n\t"
        "addc.cc.u32 %3,  %3,  %16;\n\t"
        "addc.cc.u32 %4,  %4,  %13;\n\t"
        "addc.cc.u32 %5,  %5,  0;\n\t"
        "addc.cc.u32 %6,  %6,  0;\n\t"
        "addc.cc.u32 %7,  %7,  0;\n\t"
        "addc.cc.u32 %8,  %8,  0;\n\t"
        "addc.cc.u32 %9,  %9,  0;\n\t"
        "addc.cc.u32 %10, %10, 0;\n\t"
        "addc.cc.u32 %11, %11, 0;\n\t"
        "addc.u32    %12, 0,   0;\n\t"
        : "+&r"(r0), "+&r"(r1), "+&r"(r2), "+&r"(r3),
          "+&r"(r4), "+&r"(r5), "+&r"(r6), "+&r"(r7),
          "+&r"(r8), "+&r"(r9), "+&r"(r10), "+&r"(r11), "=&r"(carry_fold)
        : "r"(k), "r"(d1), "r"(mask), "r"(d3)
    );
    return p384_fold_ct_ptx(r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, carry_fold);
}

__device__ __forceinline__ fe384 fe_p384_mul_solinas(fe384 a, fe384 b) {
    u32 t0,  t1,  t2,  t3,  t4,  t5,  t6,  t7,  t8,  t9,  t10, t11;
    u32 t12, t13, t14, t15, t16, t17, t18, t19, t20, t21, t22, t23;
    fe_p384_mul768_ptx(a, b, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11,
                       t12, t13, t14, t15, t16, t17, t18, t19, t20, t21, t22, t23);
    return fe_p384_solinas_red768(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11,
                                  t12, t13, t14, t15, t16, t17, t18, t19, t20, t21, t22, t23);
}

__device__ __forceinline__ fe384 fe_p384_sqr_solinas(fe384 a) {
    u32 t0,  t1,  t2,  t3,  t4,  t5,  t6,  t7,  t8,  t9,  t10, t11;
    u32 t12, t13, t14, t15, t16, t17, t18, t19, t20, t21, t22, t23;
    fe_p384_sqr768_ptx(a, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11,
                       t12, t13, t14, t15, t16, t17, t18, t19, t20, t21, t22, t23);
    return fe_p384_solinas_red768(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11,
                                  t12, t13, t14, t15, t16, t17, t18, t19, t20, t21, t22, t23);
}

__device__ __forceinline__ fe384 fe_p384_sqr_n_solinas(fe384 a, int n) {
    #pragma unroll 1
    for (int i = 0; i < n; ++i) a = fe_p384_sqr_solinas(a);
    return a;
}

__device__ __forceinline__ fe384 fe_p384_inv_solinas(fe384 a) {
    fe384 x2  = fe_p384_mul_solinas(fe_p384_sqr_solinas(a), a);
    fe384 x3  = fe_p384_mul_solinas(fe_p384_sqr_solinas(x2), a);
    fe384 t   = fe_p384_mul_solinas(fe_p384_sqr_n_solinas(x3, 3), x3);
    t         = fe_p384_mul_solinas(fe_p384_sqr_n_solinas(t, 6), t);
    fe384 x15 = fe_p384_mul_solinas(fe_p384_sqr_n_solinas(t, 3), x3);
    fe384 x30 = fe_p384_mul_solinas(fe_p384_sqr_n_solinas(x15, 15), x15);
    t         = fe_p384_mul_solinas(fe_p384_sqr_n_solinas(x30, 30), x30);
    t         = fe_p384_mul_solinas(fe_p384_sqr_n_solinas(t, 60), t);
    t         = fe_p384_mul_solinas(fe_p384_sqr_n_solinas(t, 120), t);
    t         = fe_p384_mul_solinas(fe_p384_sqr_n_solinas(t, 15), x15);
    t         = fe_p384_mul_solinas(fe_p384_sqr_n_solinas(t, 31), x30);
    t         = fe_p384_mul_solinas(fe_p384_sqr_n_solinas(t, 2), x2);
    t         = fe_p384_mul_solinas(fe_p384_sqr_n_solinas(t, 94), x30);
    t         = fe_p384_mul_solinas(fe_p384_sqr_n_solinas(t, 2), a);
    return t;
}

// ============================================================================
// Engine 3: 1T Controlled Generic 12x u32 CIOS Montgomery (for P-384 RQ1 control)
// ============================================================================

__device__ __forceinline__ void p384_cios_step_ptx_(
        u32& t0, u32& t1, u32& t2, u32& t3, u32& t4, u32& t5,
        u32& t6, u32& t7, u32& t8, u32& t9, u32& t10, u32& t11, u32& t12,
        fe384 a, u32 bi, fe384 mp, u32 n0) {
    u32 t13;
    P384_MUL12_ROW_ACC_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, bi, a);
    u32 m = t0 * n0;
    asm(
        "{\n\t"
        ".reg .u32 z0, tc;\n\t"
        "mad.lo.cc.u32  z0,  %13, %14, %0;\n\t"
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
        "addc.cc.u32    %12, %12, 0;\n\t"
        "addc.u32       tc,  0,   0;\n\t"
        "mad.hi.cc.u32  %0,  %13, %14, %1;\n\t"
        "madc.hi.cc.u32 %1,  %13, %15, %2;\n\t"
        "madc.hi.cc.u32 %2,  %13, %16, %3;\n\t"
        "madc.hi.cc.u32 %3,  %13, %17, %4;\n\t"
        "madc.hi.cc.u32 %4,  %13, %18, %5;\n\t"
        "madc.hi.cc.u32 %5,  %13, %19, %6;\n\t"
        "madc.hi.cc.u32 %6,  %13, %20, %7;\n\t"
        "madc.hi.cc.u32 %7,  %13, %21, %8;\n\t"
        "madc.hi.cc.u32 %8,  %13, %22, %9;\n\t"
        "madc.hi.cc.u32 %9,  %13, %23, %10;\n\t"
        "madc.hi.cc.u32 %10, %13, %24, %11;\n\t"
        "madc.hi.cc.u32 %11, %13, %25, %12;\n\t"
        "addc.u32       %12, tc,  %26;\n\t"
        "}\n\t"
        : "+&r"(t0), "+&r"(t1), "+&r"(t2), "+&r"(t3),
          "+&r"(t4), "+&r"(t5), "+&r"(t6), "+&r"(t7),
          "+&r"(t8), "+&r"(t9), "+&r"(t10), "+&r"(t11), "+&r"(t12)
        : "r"(m),
          "r"(mp.v0), "r"(mp.v1), "r"(mp.v2), "r"(mp.v3),
          "r"(mp.v4), "r"(mp.v5), "r"(mp.v6), "r"(mp.v7),
          "r"(mp.v8), "r"(mp.v9), "r"(mp.v10), "r"(mp.v11),
          "r"(t13)
    );
}

__device__ __forceinline__ fe384 fe_p384_mul_cios(fe384 a, fe384 b) {
    // 12-round CIOS Montgomery baseline on NIST P-384 (allows standard compiler constant-folding of p_384).
    fe384 mp{
        kP384GenericMod[0], kP384GenericMod[1], kP384GenericMod[2],  kP384GenericMod[3],
        kP384GenericMod[4], kP384GenericMod[5], kP384GenericMod[6],  kP384GenericMod[7],
        kP384GenericMod[8], kP384GenericMod[9], kP384GenericMod[10], kP384GenericMod[11]
    };
    u32 n0 = kP384GenericN0;
    u32 t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u, t4 = 0u, t5 = 0u;
    u32 t6 = 0u, t7 = 0u, t8 = 0u, t9 = 0u, t10 = 0u, t11 = 0u, t12 = 0u;
    p384_cios_step_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, a, b.v0,  mp, n0);
    p384_cios_step_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, a, b.v1,  mp, n0);
    p384_cios_step_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, a, b.v2,  mp, n0);
    p384_cios_step_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, a, b.v3,  mp, n0);
    p384_cios_step_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, a, b.v4,  mp, n0);
    p384_cios_step_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, a, b.v5,  mp, n0);
    p384_cios_step_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, a, b.v6,  mp, n0);
    p384_cios_step_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, a, b.v7,  mp, n0);
    p384_cios_step_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, a, b.v8,  mp, n0);
    p384_cios_step_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, a, b.v9,  mp, n0);
    p384_cios_step_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, a, b.v10, mp, n0);
    p384_cios_step_ptx_(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, a, b.v11, mp, n0);
    return p384_fold_ct_ptx(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12);
}

__device__ __forceinline__ fe384 fe_p384_sqr_cios(fe384 a) {
    return fe_p384_mul_cios(a, a);
}

__device__ __forceinline__ fe384 fe_p384_sqr_n_cios(fe384 a, int n) {
    #pragma unroll 1
    for (int i = 0; i < n; ++i) a = fe_p384_sqr_cios(a);
    return a;
}

__device__ __forceinline__ fe384 fe_p384_inv_cios(fe384 a) {
    fe384 x2  = fe_p384_mul_cios(fe_p384_sqr_cios(a), a);
    fe384 x3  = fe_p384_mul_cios(fe_p384_sqr_cios(x2), a);
    fe384 t   = fe_p384_mul_cios(fe_p384_sqr_n_cios(x3, 3), x3);
    t         = fe_p384_mul_cios(fe_p384_sqr_n_cios(t, 6), t);
    fe384 x15 = fe_p384_mul_cios(fe_p384_sqr_n_cios(t, 3), x3);
    fe384 x30 = fe_p384_mul_cios(fe_p384_sqr_n_cios(x15, 15), x15);
    t         = fe_p384_mul_cios(fe_p384_sqr_n_cios(x30, 30), x30);
    t         = fe_p384_mul_cios(fe_p384_sqr_n_cios(t, 60), t);
    t         = fe_p384_mul_cios(fe_p384_sqr_n_cios(t, 120), t);
    t         = fe_p384_mul_cios(fe_p384_sqr_n_cios(t, 15), x15);
    t         = fe_p384_mul_cios(fe_p384_sqr_n_cios(t, 31), x30);
    t         = fe_p384_mul_cios(fe_p384_sqr_n_cios(t, 2), x2);
    t         = fe_p384_mul_cios(fe_p384_sqr_n_cios(t, 94), x30);
    t         = fe_p384_mul_cios(fe_p384_sqr_n_cios(t, 2), a);
    return t;
}

// ============================================================================
// Engine 4: P5-2T 2-Thread Sub-Warp Cooperative NIST P-384 (6 + 6 limbs)
// lane & 1 == 0 holds limbs 0..5; lane & 1 == 1 holds limbs 6..11.
// ============================================================================

#define P384_MUL6_ROW_ADD_(r0, r1, r2, r3, r4, r5, r6, ai, b) \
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

__device__ __forceinline__ void mul6x6_ptx_(
        fe384_half a, fe384_half b,
        u32& p0, u32& p1, u32& p2, u32& p3, u32& p4, u32& p5,
        u32& p6, u32& p7, u32& p8, u32& p9, u32& p10, u32& p11) {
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
        : "=&r"(p0), "=&r"(p1), "=&r"(p2), "=&r"(p3), "=&r"(p4), "=&r"(p5), "=&r"(p6)
        : "r"(a.v0), "r"(b.v0), "r"(b.v1), "r"(b.v2), "r"(b.v3), "r"(b.v4), "r"(b.v5)
    );
    P384_MUL6_ROW_ADD_(p1, p2, p3, p4, p5, p6, p7,  a.v1, b);
    P384_MUL6_ROW_ADD_(p2, p3, p4, p5, p6, p7, p8,  a.v2, b);
    P384_MUL6_ROW_ADD_(p3, p4, p5, p6, p7, p8, p9,  a.v3, b);
    P384_MUL6_ROW_ADD_(p4, p5, p6, p7, p8, p9, p10, a.v4, b);
    P384_MUL6_ROW_ADD_(p5, p6, p7, p8, p9, p10, p11, a.v5, b);
}

__device__ __forceinline__ void sqr6x6_ptx_(
        fe384_half a,
        u32& p0, u32& p1, u32& p2, u32& p3, u32& p4, u32& p5,
        u32& p6, u32& p7, u32& p8, u32& p9, u32& p10, u32& p11) {
    asm(
        // Cross row 0: a0 * a[1..5] -> p[1..6]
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
        // Row 1: a1 * a[2..5] -> p[3..7]
        "mad.lo.cc.u32  %3,  %13, %14, %3;\n\t"
        "madc.lo.cc.u32 %4,  %13, %15, %4;\n\t"
        "madc.lo.cc.u32 %5,  %13, %16, %5;\n\t"
        "madc.lo.cc.u32 %6,  %13, %17, %6;\n\t"
        "addc.u32       %7,  0,   0;\n\t"
        "mad.hi.cc.u32  %4,  %13, %14, %4;\n\t"
        "madc.hi.cc.u32 %5,  %13, %15, %5;\n\t"
        "madc.hi.cc.u32 %6,  %13, %16, %6;\n\t"
        "madc.hi.u32    %7,  %13, %17, %7;\n\t"
        // Row 2: a2 * a[3..5] -> p[5..8]
        "mad.lo.cc.u32  %5,  %14, %15, %5;\n\t"
        "madc.lo.cc.u32 %6,  %14, %16, %6;\n\t"
        "madc.lo.cc.u32 %7,  %14, %17, %7;\n\t"
        "addc.u32       %8,  0,   0;\n\t"
        "mad.hi.cc.u32  %6,  %14, %15, %6;\n\t"
        "madc.hi.cc.u32 %7,  %14, %16, %7;\n\t"
        "madc.hi.u32    %8,  %14, %17, %8;\n\t"
        // Row 3: a3 * a[4..5] -> p[7..9]
        "mad.lo.cc.u32  %7,  %15, %16, %7;\n\t"
        "madc.lo.cc.u32 %8,  %15, %17, %8;\n\t"
        "addc.u32       %9,  0,   0;\n\t"
        "mad.hi.cc.u32  %8,  %15, %16, %8;\n\t"
        "madc.hi.u32    %9,  %15, %17, %9;\n\t"
        // Row 4: a4 * a5 -> p[9..10]
        "mad.lo.cc.u32  %9,  %16, %17, %9;\n\t"
        "madc.hi.u32    %10, %16, %17, 0;\n\t"
        // Double cross products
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
        // Diagonal squares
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
        : "=&r"(p0), "=&r"(p1), "=&r"(p2), "=&r"(p3),
          "=&r"(p4), "=&r"(p5), "=&r"(p6), "=&r"(p7),
          "=&r"(p8), "=&r"(p9), "=&r"(p10), "=&r"(p11)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3), "r"(a.v4), "r"(a.v5)
    );
}

// 3x6 -> 9-limb multiply (used in P5-2T convergent 50/50 sqr768)
__device__ __forceinline__ void mul3x6_ptx_(
        u32 a0, u32 a1, u32 a2, fe384_half b,
        u32& p0, u32& p1, u32& p2, u32& p3, u32& p4, u32& p5,
        u32& p6, u32& p7, u32& p8) {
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
        : "=&r"(p0), "=&r"(p1), "=&r"(p2), "=&r"(p3), "=&r"(p4), "=&r"(p5), "=&r"(p6)
        : "r"(a0), "r"(b.v0), "r"(b.v1), "r"(b.v2), "r"(b.v3), "r"(b.v4), "r"(b.v5)
    );
    P384_MUL6_ROW_ADD_(p1, p2, p3, p4, p5, p6, p7, a1, b);
    P384_MUL6_ROW_ADD_(p2, p3, p4, p5, p6, p7, p8, a2, b);
}

// P5-2T branchless csub_p: [0, 2^384) -> bit-exact [0, p_384)
__device__ __forceinline__ fe384_half fe_p384_2t_csub_p(fe384_half a, u32 hi) {
    u32 p0 = hi ? 0xFFFFFFFFu : 0xFFFFFFFFu;
    u32 p1 = hi ? 0xFFFFFFFFu : 0x00000000u;
    u32 p2 = hi ? 0xFFFFFFFFu : 0x00000000u;
    u32 p3 = hi ? 0xFFFFFFFFu : 0xFFFFFFFFu;
    u32 p4 = hi ? 0xFFFFFFFFu : 0xFFFFFFFEu;
    u32 p5 = 0xFFFFFFFFu;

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
          "r"(p0), "r"(p1), "r"(p2), "r"(p3), "r"(p4), "r"(p5)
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
    u32 bw_hi = bw_loc | bw_prop; // 0xFFFFFFFF if borrow on hi half, else 0
    u32 bw_peer = __shfl_xor_sync(0xFFFFFFFFu, bw_hi, 1);
    u32 bw = hi ? bw_hi : bw_peer;
    return fe384_half{
        (a.v0 & bw) | (t0 & ~bw), (a.v1 & bw) | (t1 & ~bw),
        (a.v2 & bw) | (t2 & ~bw), (a.v3 & bw) | (t3 & ~bw),
        (a.v4 & bw) | (t4 & ~bw), (a.v5 & bw) | (t5 & ~bw)
    };
}

// P5-2T sloppy add: [0, 2^384) + [0, 2^384) -> [0, 2^384)
__device__ __forceinline__ fe384_half fe_p384_2t_add(fe384_half a, fe384_half b, u32 hi) {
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
    u32 c_peer = __shfl_xor_sync(0xFFFFFFFFu, c_loc, 1);
    u32 c_in = hi ? c_peer : 0u;
    u32 c_prop;
    asm(
        "add.cc.u32  %0, %0, %7;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"
        "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.u32    %6, 0,  0;\n\t"
        : "+&r"(s0), "+&r"(s1), "+&r"(s2), "+&r"(s3), "+&r"(s4), "+&r"(s5), "=&r"(c_prop)
        : "r"(c_in)
    );
    u32 c_top = c_loc + c_prop; // valid on hi==1 (in {0, 1})
    u32 c_top_peer = __shfl_xor_sync(0xFFFFFFFFu, c_top, 1);
    u32 cf = hi ? 0u : c_top_peer; // Delta lives purely in lo half (limbs 0..4)!
    u32 m = 0u - cf;
    u32 c_mid;
    asm(
        "add.cc.u32  %0, %0, %7;\n\t"
        "addc.cc.u32 %1, %1, %8;\n\t"
        "addc.cc.u32 %2, %2, %8;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, %7;\n\t"
        "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.u32    %6, 0,  0;\n\t"
        : "+&r"(s0), "+&r"(s1), "+&r"(s2), "+&r"(s3), "+&r"(s4), "+&r"(s5), "=&r"(c_mid)
        : "r"(cf), "r"(m)
    );
    u32 c_mid_peer = __shfl_xor_sync(0xFFFFFFFFu, c_mid, 1);
    u32 c_hi_in = hi ? c_mid_peer : 0u;
    u32 c_top2;
    asm(
        "add.cc.u32  %0, %0, %7;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"
        "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.u32    %6, 0,  0;\n\t"
        : "+&r"(s0), "+&r"(s1), "+&r"(s2), "+&r"(s3), "+&r"(s4), "+&r"(s5), "=&r"(c_top2)
        : "r"(c_hi_in)
    );
    // Pass 2 fold on lo half ONLY (guaranteed carry-free out of limb 5!)
    u32 c_top2_peer = __shfl_xor_sync(0xFFFFFFFFu, c_top2, 1);
    u32 cf2 = hi ? 0u : c_top2_peer;
    u32 m2 = 0u - cf2;
    asm(
        "add.cc.u32  %0, %0, %6;\n\t"
        "addc.cc.u32 %1, %1, %7;\n\t"
        "addc.cc.u32 %2, %2, %7;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, %6;\n\t"
        "addc.u32    %5, %5, 0;\n\t"
        : "+&r"(s0), "+&r"(s1), "+&r"(s2), "+&r"(s3), "+&r"(s4), "+&r"(s5)
        : "r"(cf2), "r"(m2)
    );
    return fe384_half{s0, s1, s2, s3, s4, s5};
}

// P5-2T sloppy sub: [0, 2^384) - [0, 2^384) -> [0, 2^384)
__device__ __forceinline__ fe384_half fe_p384_2t_sub(fe384_half a, fe384_half b, u32 hi) {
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
    u32 bw_peer = __shfl_xor_sync(0xFFFFFFFFu, bw_loc & 1u, 1);
    u32 bw_in = hi ? bw_peer : 0u;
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
    u32 bw_top = (bw_loc | bw_prop) & 1u;
    u32 bw_top_peer = __shfl_xor_sync(0xFFFFFFFFu, bw_top, 1);
    u32 bf = hi ? 0u : bw_top_peer;
    u32 bm = 0u - bf;
    u32 bw_mid;
    asm(
        "sub.cc.u32  %0, %0, %7;\n\t"
        "subc.cc.u32 %1, %1, %8;\n\t"
        "subc.cc.u32 %2, %2, %8;\n\t"
        "subc.cc.u32 %3, %3, 0;\n\t"
        "subc.cc.u32 %4, %4, %7;\n\t"
        "subc.cc.u32 %5, %5, 0;\n\t"
        "subc.u32    %6, 0,  0;\n\t"
        : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3), "+&r"(d4), "+&r"(d5), "=&r"(bw_mid)
        : "r"(bf), "r"(bm)
    );
    u32 bw_mid_peer = __shfl_xor_sync(0xFFFFFFFFu, bw_mid & 1u, 1);
    u32 bw_mid_hi = hi ? bw_mid_peer : 0u;
    u32 bw_top2;
    asm(
        "sub.cc.u32  %0, %0, %7;\n\t"
        "subc.cc.u32 %1, %1, 0;\n\t"
        "subc.cc.u32 %2, %2, 0;\n\t"
        "subc.cc.u32 %3, %3, 0;\n\t"
        "subc.cc.u32 %4, %4, 0;\n\t"
        "subc.cc.u32 %5, %5, 0;\n\t"
        "subc.u32    %6, 0,  0;\n\t"
        : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3), "+&r"(d4), "+&r"(d5), "=&r"(bw_top2)
        : "r"(bw_mid_hi)
    );
    // Pass 2 subtract Delta if bw_top2 == 0xFFFFFFFF (could borrow from hi half when d_lo < Delta)
    u32 bw_top2_peer = __shfl_xor_sync(0xFFFFFFFFu, bw_top2, 1) & 1u;
    u32 bf2 = hi ? 0u : bw_top2_peer;
    u32 bm2 = 0u - bf2;
    u32 bw_mid2;
    asm(
        "sub.cc.u32  %0, %0, %7;\n\t"
        "subc.cc.u32 %1, %1, %8;\n\t"
        "subc.cc.u32 %2, %2, %8;\n\t"
        "subc.cc.u32 %3, %3, 0;\n\t"
        "subc.cc.u32 %4, %4, %7;\n\t"
        "subc.cc.u32 %5, %5, 0;\n\t"
        "subc.u32    %6, 0,  0;\n\t"
        : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3), "+&r"(d4), "+&r"(d5), "=&r"(bw_mid2)
        : "r"(bf2), "r"(bm2)
    );
    u32 bw_mid2_peer = __shfl_xor_sync(0xFFFFFFFFu, bw_mid2 & 1u, 1);
    u32 bw_mid2_hi = hi ? bw_mid2_peer : 0u;
    asm(
        "sub.cc.u32  %0, %0, %6;\n\t"
        "subc.cc.u32 %1, %1, 0;\n\t"
        "subc.cc.u32 %2, %2, 0;\n\t"
        "subc.cc.u32 %3, %3, 0;\n\t"
        "subc.cc.u32 %4, %4, 0;\n\t"
        "subc.u32    %5, %5, 0;\n\t"
        : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3), "+&r"(d4), "+&r"(d5)
        : "r"(bw_mid2_hi)
    );
    return fe384_half{d0, d1, d2, d3, d4, d5};
}

// P5-2T 128-128-128 zero-IMAD reducer on T split 12+12 (T[0..11] in hi=0, T[12..23] in hi=1)
__device__ __forceinline__ fe384_half fe_p384_2t_red768_(
        u32 t0, u32 t1, u32 t2, u32 t3, u32 t4, u32 t5,
        u32 t6, u32 t7, u32 t8, u32 t9, u32 t10, u32 t11, u32 hi) {
    u32 lane_lo = (threadIdx.x & 31u) & ~1u;
    u32 s0, s1, s2, s3, s4, fill, s8, s9, s10, s11;
    u32 ct = 0u;

    // --- Round 0: reduce T[0..3] (broadcast from hi=0 -> both compute S0 in lockstep) ---
    u32 b0 = __shfl_sync(0xFFFFFFFFu, t0, lane_lo);
    u32 b1 = __shfl_sync(0xFFFFFFFFu, t1, lane_lo);
    u32 b2 = __shfl_sync(0xFFFFFFFFu, t2, lane_lo);
    u32 b3 = __shfl_sync(0xFFFFFFFFu, t3, lane_lo);
    p384_red128_block_ptx(b0, b1, b2, b3, s0, s1, s2, s3, s4, fill, s8, s9, s10, s11);

    // hi=0 adds S0[0..7] into t[4..11] (8 limbs); hi=1 adds S0[8..11] + c0 into t[0..11] (=T[12..23])
    u32 c0 = 0u;
    if (!hi) {
        asm(
            "add.cc.u32  %0, %0, %9;\n\t"
            "addc.cc.u32 %1, %1, %10;\n\t"
            "addc.cc.u32 %2, %2, %11;\n\t"
            "addc.cc.u32 %3, %3, %12;\n\t"
            "addc.cc.u32 %4, %4, %13;\n\t"
            "addc.cc.u32 %5, %5, %14;\n\t"
            "addc.cc.u32 %6, %6, %14;\n\t"
            "addc.cc.u32 %7, %7, %14;\n\t"
            "addc.u32    %8, 0,  0;\n\t"
            : "+&r"(t4), "+&r"(t5), "+&r"(t6), "+&r"(t7),
              "+&r"(t8), "+&r"(t9), "+&r"(t10), "+&r"(t11), "=&r"(c0)
            : "r"(s0), "r"(s1), "r"(s2), "r"(s3), "r"(s4), "r"(fill)
        );
    }
    u32 c0_hi = __shfl_sync(0xFFFFFFFFu, c0, lane_lo);
    if (hi) {
        asm(
            "add.cc.u32  %0,  %0,  %13;\n\t"
            "addc.cc.u32 %1,  %1,  0;\n\t"
            "addc.cc.u32 %2,  %2,  0;\n\t"
            "addc.cc.u32 %3,  %3,  0;\n\t"
            "addc.cc.u32 %4,  %4,  0;\n\t"
            "addc.cc.u32 %5,  %5,  0;\n\t"
            "addc.cc.u32 %6,  %6,  0;\n\t"
            "addc.cc.u32 %7,  %7,  0;\n\t"
            "addc.cc.u32 %8,  %8,  0;\n\t"
            "addc.cc.u32 %9,  %9,  0;\n\t"
            "addc.cc.u32 %10, %10, 0;\n\t"
            "addc.cc.u32 %11, %11, 0;\n\t"
            "addc.u32    %12, %12, 0;\n\t"
            "add.cc.u32  %0,  %0,  %14;\n\t"
            "addc.cc.u32 %1,  %1,  %15;\n\t"
            "addc.cc.u32 %2,  %2,  %16;\n\t"
            "addc.cc.u32 %3,  %3,  %17;\n\t"
            "addc.cc.u32 %4,  %4,  0;\n\t"
            "addc.cc.u32 %5,  %5,  0;\n\t"
            "addc.cc.u32 %6,  %6,  0;\n\t"
            "addc.cc.u32 %7,  %7,  0;\n\t"
            "addc.cc.u32 %8,  %8,  0;\n\t"
            "addc.cc.u32 %9,  %9,  0;\n\t"
            "addc.cc.u32 %10, %10, 0;\n\t"
            "addc.cc.u32 %11, %11, 0;\n\t"
            "addc.u32    %12, %12, 0;\n\t"
            : "+&r"(t0), "+&r"(t1), "+&r"(t2), "+&r"(t3),
              "+&r"(t4), "+&r"(t5), "+&r"(t6), "+&r"(t7),
              "+&r"(t8), "+&r"(t9), "+&r"(t10), "+&r"(t11), "+&r"(ct)
            : "r"(c0_hi), "r"(s8), "r"(s9), "r"(s10), "r"(s11)
        );
    }

    // --- Round 1: reduce T[4..7] ---
    b0 = __shfl_sync(0xFFFFFFFFu, t4, lane_lo);
    b1 = __shfl_sync(0xFFFFFFFFu, t5, lane_lo);
    b2 = __shfl_sync(0xFFFFFFFFu, t6, lane_lo);
    b3 = __shfl_sync(0xFFFFFFFFu, t7, lane_lo);
    p384_red128_block_ptx(b0, b1, b2, b3, s0, s1, s2, s3, s4, fill, s8, s9, s10, s11);

    u32 c1 = 0u;
    if (!hi) {
        asm(
            "add.cc.u32  %0, %0, %5;\n\t"
            "addc.cc.u32 %1, %1, %6;\n\t"
            "addc.cc.u32 %2, %2, %7;\n\t"
            "addc.cc.u32 %3, %3, %8;\n\t"
            "addc.u32    %4, 0,  0;\n\t"
            : "+&r"(t8), "+&r"(t9), "+&r"(t10), "+&r"(t11), "=&r"(c1)
            : "r"(s0), "r"(s1), "r"(s2), "r"(s3)
        );
    }
    u32 c1_hi = __shfl_sync(0xFFFFFFFFu, c1, lane_lo);
    if (hi) {
        asm(
            "add.cc.u32  %0,  %0,  %13;\n\t"
            "addc.cc.u32 %1,  %1,  0;\n\t"
            "addc.cc.u32 %2,  %2,  0;\n\t"
            "addc.cc.u32 %3,  %3,  0;\n\t"
            "addc.cc.u32 %4,  %4,  0;\n\t"
            "addc.cc.u32 %5,  %5,  0;\n\t"
            "addc.cc.u32 %6,  %6,  0;\n\t"
            "addc.cc.u32 %7,  %7,  0;\n\t"
            "addc.cc.u32 %8,  %8,  0;\n\t"
            "addc.cc.u32 %9,  %9,  0;\n\t"
            "addc.cc.u32 %10, %10, 0;\n\t"
            "addc.cc.u32 %11, %11, 0;\n\t"
            "addc.u32    %12, %12, 0;\n\t"
            "add.cc.u32  %0,  %0,  %14;\n\t"
            "addc.cc.u32 %1,  %1,  %15;\n\t"
            "addc.cc.u32 %2,  %2,  %15;\n\t"
            "addc.cc.u32 %3,  %3,  %15;\n\t"
            "addc.cc.u32 %4,  %4,  %16;\n\t"
            "addc.cc.u32 %5,  %5,  %17;\n\t"
            "addc.cc.u32 %6,  %6,  %18;\n\t"
            "addc.cc.u32 %7,  %7,  %19;\n\t"
            "addc.cc.u32 %8,  %8,  0;\n\t"
            "addc.cc.u32 %9,  %9,  0;\n\t"
            "addc.cc.u32 %10, %10, 0;\n\t"
            "addc.cc.u32 %11, %11, 0;\n\t"
            "addc.u32    %12, %12, 0;\n\t"
            : "+&r"(t0), "+&r"(t1), "+&r"(t2), "+&r"(t3),
              "+&r"(t4), "+&r"(t5), "+&r"(t6), "+&r"(t7),
              "+&r"(t8), "+&r"(t9), "+&r"(t10), "+&r"(t11), "+&r"(ct)
            : "r"(c1_hi), "r"(s4), "r"(fill), "r"(s8), "r"(s9), "r"(s10), "r"(s11)
        );
    }

    // --- Round 2: reduce T[8..11] -> hi=1 adds full S2[0..11], folds ct*Delta ---
    b0 = __shfl_sync(0xFFFFFFFFu, t8,  lane_lo);
    b1 = __shfl_sync(0xFFFFFFFFu, t9,  lane_lo);
    b2 = __shfl_sync(0xFFFFFFFFu, t10, lane_lo);
    b3 = __shfl_sync(0xFFFFFFFFu, t11, lane_lo);
    p384_red128_block_ptx(b0, b1, b2, b3, s0, s1, s2, s3, s4, fill, s8, s9, s10, s11);

    if (hi) {
        asm(
            "add.cc.u32  %0,  %0,  %13;\n\t"
            "addc.cc.u32 %1,  %1,  %14;\n\t"
            "addc.cc.u32 %2,  %2,  %15;\n\t"
            "addc.cc.u32 %3,  %3,  %16;\n\t"
            "addc.cc.u32 %4,  %4,  %17;\n\t"
            "addc.cc.u32 %5,  %5,  %18;\n\t"
            "addc.cc.u32 %6,  %6,  %18;\n\t"
            "addc.cc.u32 %7,  %7,  %18;\n\t"
            "addc.cc.u32 %8,  %8,  %19;\n\t"
            "addc.cc.u32 %9,  %9,  %20;\n\t"
            "addc.cc.u32 %10, %10, %21;\n\t"
            "addc.cc.u32 %11, %11, %22;\n\t"
            "addc.u32    %12, %12, 0;\n\t"
            : "+&r"(t0), "+&r"(t1), "+&r"(t2), "+&r"(t3),
              "+&r"(t4), "+&r"(t5), "+&r"(t6), "+&r"(t7),
              "+&r"(t8), "+&r"(t9), "+&r"(t10), "+&r"(t11), "+&r"(ct)
            : "r"(s0), "r"(s1), "r"(s2), "r"(s3), "r"(s4),
              "r"(fill), "r"(s8), "r"(s9), "r"(s10), "r"(s11)
        );
        fe384 folded = p384_fold_ct_ptx(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, ct);
        t0 = folded.v0; t1 = folded.v1; t2 = folded.v2; t3 = folded.v3;
        t4 = folded.v4; t5 = folded.v5; t6 = folded.v6; t7 = folded.v7;
        t8 = folded.v8; t9 = folded.v9; t10 = folded.v10; t11 = folded.v11;
    }

    // Send lower 6 limbs t0..t5 from hi=1 back to hi=0 (6 shuffles)
    u32 r0 = __shfl_xor_sync(0xFFFFFFFFu, t0, 1);
    u32 r1 = __shfl_xor_sync(0xFFFFFFFFu, t1, 1);
    u32 r2 = __shfl_xor_sync(0xFFFFFFFFu, t2, 1);
    u32 r3 = __shfl_xor_sync(0xFFFFFFFFu, t3, 1);
    u32 r4 = __shfl_xor_sync(0xFFFFFFFFu, t4, 1);
    u32 r5 = __shfl_xor_sync(0xFFFFFFFFu, t5, 1);
    return hi ? fe384_half{t6, t7, t8, t9, t10, t11}
              : fe384_half{r0, r1, r2, r3, r4, r5};
}

// P5-2T P-384 128-128-128 Montgomery multiply (72 products/thread, 100% convergent mul768)
__device__ __forceinline__ fe384_half fe_p384_2t_mul_mont128(fe384_half a, fe384_half b, u32 hi) {
    u32 d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11;
    mul6x6_ptx_(a, b, d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11);

    fe384_half b_peer{
        __shfl_xor_sync(0xFFFFFFFFu, b.v0, 1), __shfl_xor_sync(0xFFFFFFFFu, b.v1, 1),
        __shfl_xor_sync(0xFFFFFFFFu, b.v2, 1), __shfl_xor_sync(0xFFFFFFFFu, b.v3, 1),
        __shfl_xor_sync(0xFFFFFFFFu, b.v4, 1), __shfl_xor_sync(0xFFFFFFFFu, b.v5, 1)
    };
    u32 x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11;
    mul6x6_ptx_(a, b_peer, x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11);

    // Bidirectional cross-half exchange: hi=0 sends x6..x11, hi=1 sends x0..x5
    u32 r0 = __shfl_xor_sync(0xFFFFFFFFu, hi ? x0 : x6,  1);
    u32 r1 = __shfl_xor_sync(0xFFFFFFFFu, hi ? x1 : x7,  1);
    u32 r2 = __shfl_xor_sync(0xFFFFFFFFu, hi ? x2 : x8,  1);
    u32 r3 = __shfl_xor_sync(0xFFFFFFFFu, hi ? x3 : x9,  1);
    u32 r4 = __shfl_xor_sync(0xFFFFFFFFu, hi ? x4 : x10, 1);
    u32 r5 = __shfl_xor_sync(0xFFFFFFFFu, hi ? x5 : x11, 1);

    u32 q0 = hi ? x6  : x0, q1 = hi ? x7  : x1, q2 = hi ? x8  : x2;
    u32 q3 = hi ? x9  : x3, q4 = hi ? x10 : x4, q5 = hi ? x11 : x5;

    // Convergent sum of cross halves: q + r -> (s[0..5], c_cr)
    u32 s0, s1, s2, s3, s4, s5, c_cr;
    asm(
        "add.cc.u32  %0, %7,  %13;\n\t"
        "addc.cc.u32 %1, %8,  %14;\n\t"
        "addc.cc.u32 %2, %9,  %15;\n\t"
        "addc.cc.u32 %3, %10, %16;\n\t"
        "addc.cc.u32 %4, %11, %17;\n\t"
        "addc.cc.u32 %5, %12, %18;\n\t"
        "addc.u32    %6, 0,   0;\n\t"
        : "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3), "=&r"(s4), "=&r"(s5), "=&r"(c_cr)
        : "r"(q0), "r"(q1), "r"(q2), "r"(q3), "r"(q4), "r"(q5),
          "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(r4), "r"(r5)
    );

    u32 c_mid_lo = 0u;
    if (!hi) {
        u32 c_add;
        asm(
            "add.cc.u32  %0, %0, %7;\n\t"
            "addc.cc.u32 %1, %1, %8;\n\t"
            "addc.cc.u32 %2, %2, %9;\n\t"
            "addc.cc.u32 %3, %3, %10;\n\t"
            "addc.cc.u32 %4, %4, %11;\n\t"
            "addc.cc.u32 %5, %5, %12;\n\t"
            "addc.u32    %6, 0,  0;\n\t"
            : "+&r"(d6), "+&r"(d7), "+&r"(d8), "+&r"(d9), "+&r"(d10), "+&r"(d11), "=&r"(c_add)
            : "r"(s0), "r"(s1), "r"(s2), "r"(s3), "r"(s4), "r"(s5)
        );
        c_mid_lo = c_cr + c_add;
    }
    u32 c_mid = __shfl_xor_sync(0xFFFFFFFFu, c_mid_lo, 1);
    if (hi) {
        u32 c_a, c_b;
        asm(
            "add.cc.u32  %0, %0, %7;\n\t"
            "addc.cc.u32 %1, %1, %8;\n\t"
            "addc.cc.u32 %2, %2, %9;\n\t"
            "addc.cc.u32 %3, %3, %10;\n\t"
            "addc.cc.u32 %4, %4, %11;\n\t"
            "addc.cc.u32 %5, %5, %12;\n\t"
            "addc.u32    %6, 0,  0;\n\t"
            : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3), "+&r"(d4), "+&r"(d5), "=&r"(c_a)
            : "r"(s0), "r"(s1), "r"(s2), "r"(s3), "r"(s4), "r"(s5)
        );
        asm(
            "add.cc.u32  %0, %0, %7;\n\t"
            "addc.cc.u32 %1, %1, 0;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.cc.u32 %5, %5, 0;\n\t"
            "addc.u32    %6, 0,  0;\n\t"
            : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3), "+&r"(d4), "+&r"(d5), "=&r"(c_b)
            : "r"(c_mid)
        );
        u32 c_hi = c_cr + c_a + c_b;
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
    return fe_p384_2t_red768_(d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, hi);
}

// P5-2T P-384 128-128-128 squaring (39 warp-products = exact 50/50 split of 78!)
__device__ __forceinline__ fe384_half fe_p384_2t_sqr_mont128(fe384_half a, u32 hi) {
    u32 d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11;
    sqr6x6_ptx_(a, d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11);

    fe384_half a_peer{
        __shfl_xor_sync(0xFFFFFFFFu, a.v0, 1), __shfl_xor_sync(0xFFFFFFFFu, a.v1, 1),
        __shfl_xor_sync(0xFFFFFFFFu, a.v2, 1), __shfl_xor_sync(0xFFFFFFFFu, a.v3, 1),
        __shfl_xor_sync(0xFFFFFFFFu, a.v4, 1), __shfl_xor_sync(0xFFFFFFFFu, a.v5, 1)
    };
    // Convergent 3x6 split of a_lo * a_hi:
    // hi=0 computes a_lo[0..2] * a_hi[0..5] (offset 0..8)
    // hi=1 computes a_lo[3..5] * a_hi[0..5] (offset 3..11)
    u32 u0 = hi ? a_peer.v3 : a.v0;
    u32 u1 = hi ? a_peer.v4 : a.v1;
    u32 u2 = hi ? a_peer.v5 : a.v2;
    fe384_half v = hi ? a : a_peer;
    u32 q0, q1, q2, q3, q4, q5, q6, q7, q8;
    mul3x6_ptx_(u0, u1, u2, v, q0, q1, q2, q3, q4, q5, q6, q7, q8);

    // Exchange overlapping 3 limbs: hi=0 sends q6..q8, hi=1 sends q0..q2
    u32 r0 = __shfl_xor_sync(0xFFFFFFFFu, hi ? q0 : q6, 1);
    u32 r1 = __shfl_xor_sync(0xFFFFFFFFu, hi ? q1 : q7, 1);
    u32 r2 = __shfl_xor_sync(0xFFFFFFFFu, hi ? q2 : q8, 1);

    u32 c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u, c4 = 0u, c5 = 0u;
    u32 cq = 0u;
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
            : "=&r"(c0), "=&r"(c1), "=&r"(c2), "=&r"(c3), "=&r"(c4), "=&r"(c5)
            : "r"(q3), "r"(q4), "r"(q5), "r"(q6), "r"(q7), "r"(q8),
              "r"(r0), "r"(r1), "r"(r2)
        );
        asm(
            "add.cc.u32  %0, %0, %6;\n\t"
            "addc.cc.u32 %1, %1, 0;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.u32    %5, %5, 0;\n\t"
            : "+&r"(c0), "+&r"(c1), "+&r"(c2), "+&r"(c3), "+&r"(c4), "+&r"(c5)
            : "r"(cq_hi)
        );
    }

    // Double C[0..11] across the 2 threads
    u32 bit_top = c5 >> 31;
    u32 bit_lo = __shfl_xor_sync(0xFFFFFFFFu, bit_top, 1);
    u32 dbl_in = hi ? bit_lo : 0u;
    u32 c_dbl_hi = hi ? bit_top : 0u;
    c5 = (c5 << 1) | (c4 >> 31);
    c4 = (c4 << 1) | (c3 >> 31);
    c3 = (c3 << 1) | (c2 >> 31);
    c2 = (c2 << 1) | (c1 >> 31);
    c1 = (c1 << 1) | (c0 >> 31);
    c0 = (c0 << 1) | dbl_in;

    // Add 2*C into D (P00 / P11)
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
        u32 ca, cb;
        asm(
            "add.cc.u32  %0, %0, %7;\n\t"
            "addc.cc.u32 %1, %1, %8;\n\t"
            "addc.cc.u32 %2, %2, %9;\n\t"
            "addc.cc.u32 %3, %3, %10;\n\t"
            "addc.cc.u32 %4, %4, %11;\n\t"
            "addc.cc.u32 %5, %5, %12;\n\t"
            "addc.u32    %6, 0,  0;\n\t"
            : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3), "+&r"(d4), "+&r"(d5), "=&r"(ca)
            : "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(c5)
        );
        asm(
            "add.cc.u32  %0, %0, %7;\n\t"
            "addc.cc.u32 %1, %1, 0;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.cc.u32 %5, %5, 0;\n\t"
            "addc.u32    %6, 0,  0;\n\t"
            : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3), "+&r"(d4), "+&r"(d5), "=&r"(cb)
            : "r"(c_mid)
        );
        u32 c_hi = c_dbl_hi + ca + cb;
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
    return fe_p384_2t_red768_(d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, hi);
}

__device__ __forceinline__ fe384_half fe_p384_2t_sqr_n_mont128(fe384_half a, int n, u32 hi) {
    #pragma unroll 1
    for (int i = 0; i < n; ++i) a = fe_p384_2t_sqr_mont128(a, hi);
    return a;
}

__device__ __forceinline__ fe384_half fe_p384_2t_inv_mont128(fe384_half a, u32 hi) {
    fe384_half x2  = fe_p384_2t_mul_mont128(fe_p384_2t_sqr_mont128(a, hi), a, hi);
    fe384_half x3  = fe_p384_2t_mul_mont128(fe_p384_2t_sqr_mont128(x2, hi), a, hi);
    fe384_half t   = fe_p384_2t_mul_mont128(fe_p384_2t_sqr_n_mont128(x3, 3, hi), x3, hi);
    t              = fe_p384_2t_mul_mont128(fe_p384_2t_sqr_n_mont128(t, 6, hi), t, hi);
    fe384_half x15 = fe_p384_2t_mul_mont128(fe_p384_2t_sqr_n_mont128(t, 3, hi), x3, hi);
    fe384_half x30 = fe_p384_2t_mul_mont128(fe_p384_2t_sqr_n_mont128(x15, 15, hi), x15, hi);
    t              = fe_p384_2t_mul_mont128(fe_p384_2t_sqr_n_mont128(x30, 30, hi), x30, hi);
    t              = fe_p384_2t_mul_mont128(fe_p384_2t_sqr_n_mont128(t, 60, hi), t, hi);
    t              = fe_p384_2t_mul_mont128(fe_p384_2t_sqr_n_mont128(t, 120, hi), t, hi);
    t              = fe_p384_2t_mul_mont128(fe_p384_2t_sqr_n_mont128(t, 15, hi), x15, hi);
    t              = fe_p384_2t_mul_mont128(fe_p384_2t_sqr_n_mont128(t, 31, hi), x30, hi);
    t              = fe_p384_2t_mul_mont128(fe_p384_2t_sqr_n_mont128(t, 2, hi), x2, hi);
    t              = fe_p384_2t_mul_mont128(fe_p384_2t_sqr_n_mont128(t, 94, hi), x30, hi);
    t              = fe_p384_2t_mul_mont128(fe_p384_2t_sqr_n_mont128(t, 2, hi), a, hi);
    return t;
}

// ============================================================================
// Engine 5: P5-2T 2-Thread Sub-Warp FIPS 186-4 Solinas (6 + 6 limbs)
// hi=1 reduces T[12..23] locally via zero-IMAD Solinas -> 6 bidirectional shuffles + 2T add!
// ============================================================================

__device__ __forceinline__ fe384_half fe_p384_2t_solinas_red768_(
        u32 d0, u32 d1, u32 d2, u32 d3, u32 d4, u32 d5,
        u32 d6, u32 d7, u32 d8, u32 d9, u32 d10, u32 d11, u32 hi) {
    fe384 u{};
    if (hi) {
        u = fe_p384_solinas_red768(
            0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
            d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11);
    }
    u32 x0 = __shfl_xor_sync(0xFFFFFFFFu, hi ? u.v0 : d6,  1);
    u32 x1 = __shfl_xor_sync(0xFFFFFFFFu, hi ? u.v1 : d7,  1);
    u32 x2 = __shfl_xor_sync(0xFFFFFFFFu, hi ? u.v2 : d8,  1);
    u32 x3 = __shfl_xor_sync(0xFFFFFFFFu, hi ? u.v3 : d9,  1);
    u32 x4 = __shfl_xor_sync(0xFFFFFFFFu, hi ? u.v4 : d10, 1);
    u32 x5 = __shfl_xor_sync(0xFFFFFFFFu, hi ? u.v5 : d11, 1);

    fe384_half c_half = hi ? fe384_half{x0, x1, x2, x3, x4, x5}
                           : fe384_half{d0, d1, d2, d3, d4, d5};
    fe384_half u_half = hi ? fe384_half{u.v6, u.v7, u.v8, u.v9, u.v10, u.v11}
                           : fe384_half{x0, x1, x2, x3, x4, x5};
    return fe_p384_2t_add(c_half, u_half, hi);
}

__device__ __forceinline__ fe384_half fe_p384_2t_mul_solinas(fe384_half a, fe384_half b, u32 hi) {
    u32 d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11;
    mul6x6_ptx_(a, b, d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11);

    fe384_half b_peer{
        __shfl_xor_sync(0xFFFFFFFFu, b.v0, 1), __shfl_xor_sync(0xFFFFFFFFu, b.v1, 1),
        __shfl_xor_sync(0xFFFFFFFFu, b.v2, 1), __shfl_xor_sync(0xFFFFFFFFu, b.v3, 1),
        __shfl_xor_sync(0xFFFFFFFFu, b.v4, 1), __shfl_xor_sync(0xFFFFFFFFu, b.v5, 1)
    };
    u32 x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11;
    mul6x6_ptx_(a, b_peer, x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11);

    u32 r0 = __shfl_xor_sync(0xFFFFFFFFu, hi ? x0 : x6,  1);
    u32 r1 = __shfl_xor_sync(0xFFFFFFFFu, hi ? x1 : x7,  1);
    u32 r2 = __shfl_xor_sync(0xFFFFFFFFu, hi ? x2 : x8,  1);
    u32 r3 = __shfl_xor_sync(0xFFFFFFFFu, hi ? x3 : x9,  1);
    u32 r4 = __shfl_xor_sync(0xFFFFFFFFu, hi ? x4 : x10, 1);
    u32 r5 = __shfl_xor_sync(0xFFFFFFFFu, hi ? x5 : x11, 1);

    u32 q0 = hi ? x6  : x0, q1 = hi ? x7  : x1, q2 = hi ? x8  : x2;
    u32 q3 = hi ? x9  : x3, q4 = hi ? x10 : x4, q5 = hi ? x11 : x5;

    u32 s0, s1, s2, s3, s4, s5, c_cr;
    asm(
        "add.cc.u32  %0, %7,  %13;\n\t"
        "addc.cc.u32 %1, %8,  %14;\n\t"
        "addc.cc.u32 %2, %9,  %15;\n\t"
        "addc.cc.u32 %3, %10, %16;\n\t"
        "addc.cc.u32 %4, %11, %17;\n\t"
        "addc.cc.u32 %5, %12, %18;\n\t"
        "addc.u32    %6, 0,   0;\n\t"
        : "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3), "=&r"(s4), "=&r"(s5), "=&r"(c_cr)
        : "r"(q0), "r"(q1), "r"(q2), "r"(q3), "r"(q4), "r"(q5),
          "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(r4), "r"(r5)
    );

    u32 c_mid_lo = 0u;
    if (!hi) {
        u32 c_add;
        asm(
            "add.cc.u32  %0, %0, %7;\n\t"
            "addc.cc.u32 %1, %1, %8;\n\t"
            "addc.cc.u32 %2, %2, %9;\n\t"
            "addc.cc.u32 %3, %3, %10;\n\t"
            "addc.cc.u32 %4, %4, %11;\n\t"
            "addc.cc.u32 %5, %5, %12;\n\t"
            "addc.u32    %6, 0,  0;\n\t"
            : "+&r"(d6), "+&r"(d7), "+&r"(d8), "+&r"(d9), "+&r"(d10), "+&r"(d11), "=&r"(c_add)
            : "r"(s0), "r"(s1), "r"(s2), "r"(s3), "r"(s4), "r"(s5)
        );
        c_mid_lo = c_cr + c_add;
    }
    u32 c_mid = __shfl_xor_sync(0xFFFFFFFFu, c_mid_lo, 1);
    if (hi) {
        u32 c_a, c_b;
        asm(
            "add.cc.u32  %0, %0, %7;\n\t"
            "addc.cc.u32 %1, %1, %8;\n\t"
            "addc.cc.u32 %2, %2, %9;\n\t"
            "addc.cc.u32 %3, %3, %10;\n\t"
            "addc.cc.u32 %4, %4, %11;\n\t"
            "addc.cc.u32 %5, %5, %12;\n\t"
            "addc.u32    %6, 0,  0;\n\t"
            : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3), "+&r"(d4), "+&r"(d5), "=&r"(c_a)
            : "r"(s0), "r"(s1), "r"(s2), "r"(s3), "r"(s4), "r"(s5)
        );
        asm(
            "add.cc.u32  %0, %0, %7;\n\t"
            "addc.cc.u32 %1, %1, 0;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.cc.u32 %5, %5, 0;\n\t"
            "addc.u32    %6, 0,  0;\n\t"
            : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3), "+&r"(d4), "+&r"(d5), "=&r"(c_b)
            : "r"(c_mid)
        );
        u32 c_hi = c_cr + c_a + c_b;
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
    return fe_p384_2t_solinas_red768_(d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, hi);
}

__device__ __forceinline__ fe384_half fe_p384_2t_sqr_solinas(fe384_half a, u32 hi) {
    u32 d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11;
    sqr6x6_ptx_(a, d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11);

    fe384_half a_peer{
        __shfl_xor_sync(0xFFFFFFFFu, a.v0, 1), __shfl_xor_sync(0xFFFFFFFFu, a.v1, 1),
        __shfl_xor_sync(0xFFFFFFFFu, a.v2, 1), __shfl_xor_sync(0xFFFFFFFFu, a.v3, 1),
        __shfl_xor_sync(0xFFFFFFFFu, a.v4, 1), __shfl_xor_sync(0xFFFFFFFFu, a.v5, 1)
    };
    u32 u0 = hi ? a_peer.v3 : a.v0;
    u32 u1 = hi ? a_peer.v4 : a.v1;
    u32 u2 = hi ? a_peer.v5 : a.v2;
    fe384_half v = hi ? a : a_peer;
    u32 q0, q1, q2, q3, q4, q5, q6, q7, q8;
    mul3x6_ptx_(u0, u1, u2, v, q0, q1, q2, q3, q4, q5, q6, q7, q8);

    u32 r0 = __shfl_xor_sync(0xFFFFFFFFu, hi ? q0 : q6, 1);
    u32 r1 = __shfl_xor_sync(0xFFFFFFFFu, hi ? q1 : q7, 1);
    u32 r2 = __shfl_xor_sync(0xFFFFFFFFu, hi ? q2 : q8, 1);

    u32 c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u, c4 = 0u, c5 = 0u;
    u32 cq = 0u;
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
            : "=&r"(c0), "=&r"(c1), "=&r"(c2), "=&r"(c3), "=&r"(c4), "=&r"(c5)
            : "r"(q3), "r"(q4), "r"(q5), "r"(q6), "r"(q7), "r"(q8),
              "r"(r0), "r"(r1), "r"(r2)
        );
        asm(
            "add.cc.u32  %0, %0, %6;\n\t"
            "addc.cc.u32 %1, %1, 0;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.u32    %5, %5, 0;\n\t"
            : "+&r"(c0), "+&r"(c1), "+&r"(c2), "+&r"(c3), "+&r"(c4), "+&r"(c5)
            : "r"(cq_hi)
        );
    }

    u32 bit_top = c5 >> 31;
    u32 bit_lo = __shfl_xor_sync(0xFFFFFFFFu, bit_top, 1);
    u32 dbl_in = hi ? bit_lo : 0u;
    u32 c_dbl_hi = hi ? bit_top : 0u;
    c5 = (c5 << 1) | (c4 >> 31);
    c4 = (c4 << 1) | (c3 >> 31);
    c3 = (c3 << 1) | (c2 >> 31);
    c2 = (c2 << 1) | (c1 >> 31);
    c1 = (c1 << 1) | (c0 >> 31);
    c0 = (c0 << 1) | dbl_in;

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
        u32 ca, cb;
        asm(
            "add.cc.u32  %0, %0, %7;\n\t"
            "addc.cc.u32 %1, %1, %8;\n\t"
            "addc.cc.u32 %2, %2, %9;\n\t"
            "addc.cc.u32 %3, %3, %10;\n\t"
            "addc.cc.u32 %4, %4, %11;\n\t"
            "addc.cc.u32 %5, %5, %12;\n\t"
            "addc.u32    %6, 0,  0;\n\t"
            : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3), "+&r"(d4), "+&r"(d5), "=&r"(ca)
            : "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(c5)
        );
        asm(
            "add.cc.u32  %0, %0, %7;\n\t"
            "addc.cc.u32 %1, %1, 0;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.cc.u32 %5, %5, 0;\n\t"
            "addc.u32    %6, 0,  0;\n\t"
            : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3), "+&r"(d4), "+&r"(d5), "=&r"(cb)
            : "r"(c_mid)
        );
        u32 c_hi = c_dbl_hi + ca + cb;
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
    return fe_p384_2t_solinas_red768_(d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, hi);
}

__device__ __forceinline__ fe384_half fe_p384_2t_sqr_n_solinas(fe384_half a, int n, u32 hi) {
    #pragma unroll 1
    for (int i = 0; i < n; ++i) a = fe_p384_2t_sqr_solinas(a, hi);
    return a;
}

__device__ __forceinline__ fe384_half fe_p384_2t_inv_solinas(fe384_half a, u32 hi) {
    fe384_half x2  = fe_p384_2t_mul_solinas(fe_p384_2t_sqr_solinas(a, hi), a, hi);
    fe384_half x3  = fe_p384_2t_mul_solinas(fe_p384_2t_sqr_solinas(x2, hi), a, hi);
    fe384_half t   = fe_p384_2t_mul_solinas(fe_p384_2t_sqr_n_solinas(x3, 3, hi), x3, hi);
    t              = fe_p384_2t_mul_solinas(fe_p384_2t_sqr_n_solinas(t, 6, hi), t, hi);
    fe384_half x15 = fe_p384_2t_mul_solinas(fe_p384_2t_sqr_n_solinas(t, 3, hi), x3, hi);
    fe384_half x30 = fe_p384_2t_mul_solinas(fe_p384_2t_sqr_n_solinas(x15, 15, hi), x15, hi);
    t              = fe_p384_2t_mul_solinas(fe_p384_2t_sqr_n_solinas(x30, 30, hi), x30, hi);
    t              = fe_p384_2t_mul_solinas(fe_p384_2t_sqr_n_solinas(t, 60, hi), t, hi);
    t              = fe_p384_2t_mul_solinas(fe_p384_2t_sqr_n_solinas(t, 120, hi), t, hi);
    t              = fe_p384_2t_mul_solinas(fe_p384_2t_sqr_n_solinas(t, 15, hi), x15, hi);
    t              = fe_p384_2t_mul_solinas(fe_p384_2t_sqr_n_solinas(t, 31, hi), x30, hi);
    t              = fe_p384_2t_mul_solinas(fe_p384_2t_sqr_n_solinas(t, 2, hi), x2, hi);
    t              = fe_p384_2t_mul_solinas(fe_p384_2t_sqr_n_solinas(t, 94, hi), x30, hi);
    t              = fe_p384_2t_mul_solinas(fe_p384_2t_sqr_n_solinas(t, 2, hi), a, hi);
    return t;
}

// ============================================================================
// Phase 2 EC Walk Helpers (1T & P5-2T: is_zero, eq, neg_canon, cmov)
// ============================================================================

__device__ __forceinline__ u32 fe_p384_is_zero(fe384 a) {
    u32 acc = a.v0 | a.v1 | a.v2 | a.v3 | a.v4 | a.v5 |
              a.v6 | a.v7 | a.v8 | a.v9 | a.v10 | a.v11;
    return (acc == 0u) ? 1u : 0u;
}

__device__ __forceinline__ u32 fe_p384_eq(fe384 a, fe384 b) {
    u32 acc = (a.v0 ^ b.v0) | (a.v1 ^ b.v1) | (a.v2 ^ b.v2) | (a.v3 ^ b.v3) |
              (a.v4 ^ b.v4) | (a.v5 ^ b.v5) | (a.v6 ^ b.v6) | (a.v7 ^ b.v7) |
              (a.v8 ^ b.v8) | (a.v9 ^ b.v9) | (a.v10 ^ b.v10) | (a.v11 ^ b.v11);
    return (acc == 0u) ? 1u : 0u;
}

// Canonical negation: for a in [0, p_384), returns (a == 0) ? 0 : (p_384 - a)
__device__ __forceinline__ fe384 fe_p384_neg_canon(fe384 a) {
    u32 zmask = 0u - fe_p384_is_zero(a);
    u32 d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11;
    asm(
        "sub.cc.u32  %0,  0xFFFFFFFF, %12;\n\t"
        "subc.cc.u32 %1,  0,          %13;\n\t"
        "subc.cc.u32 %2,  0,          %14;\n\t"
        "subc.cc.u32 %3,  0xFFFFFFFF, %15;\n\t"
        "subc.cc.u32 %4,  0xFFFFFFFE, %16;\n\t"
        "subc.cc.u32 %5,  0xFFFFFFFF, %17;\n\t"
        "subc.cc.u32 %6,  0xFFFFFFFF, %18;\n\t"
        "subc.cc.u32 %7,  0xFFFFFFFF, %19;\n\t"
        "subc.cc.u32 %8,  0xFFFFFFFF, %20;\n\t"
        "subc.cc.u32 %9,  0xFFFFFFFF, %21;\n\t"
        "subc.cc.u32 %10, 0xFFFFFFFF, %22;\n\t"
        "subc.u32    %11, 0xFFFFFFFF, %23;\n\t"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3),
          "=&r"(d4), "=&r"(d5), "=&r"(d6), "=&r"(d7),
          "=&r"(d8), "=&r"(d9), "=&r"(d10), "=&r"(d11)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3),
          "r"(a.v4), "r"(a.v5), "r"(a.v6), "r"(a.v7),
          "r"(a.v8), "r"(a.v9), "r"(a.v10), "r"(a.v11)
    );
    u32 keep = ~zmask;
    return fe384{
        d0 & keep, d1 & keep, d2 & keep, d3 & keep,
        d4 & keep, d5 & keep, d6 & keep, d7 & keep,
        d8 & keep, d9 & keep, d10 & keep, d11 & keep
    };
}

__device__ __forceinline__ fe384 fe_p384_cmov(fe384 a, fe384 b, u32 cond) {
    u32 m = 0u - (cond & 1u);
    u32 nm = ~m;
    return fe384{
        (a.v0 & nm) | (b.v0 & m), (a.v1 & nm) | (b.v1 & m),
        (a.v2 & nm) | (b.v2 & m), (a.v3 & nm) | (b.v3 & m),
        (a.v4 & nm) | (b.v4 & m), (a.v5 & nm) | (b.v5 & m),
        (a.v6 & nm) | (b.v6 & m), (a.v7 & nm) | (b.v7 & m),
        (a.v8 & nm) | (b.v8 & m), (a.v9 & nm) | (b.v9 & m),
        (a.v10 & nm) | (b.v10 & m), (a.v11 & nm) | (b.v11 & m)
    };
}

__device__ __forceinline__ u32 fe_p384_2t_is_zero(fe384_half a) {
    u32 loc = a.v0 | a.v1 | a.v2 | a.v3 | a.v4 | a.v5;
    u32 peer = __shfl_xor_sync(0xFFFFFFFFu, loc, 1);
    return ((loc | peer) == 0u) ? 1u : 0u;
}

__device__ __forceinline__ u32 fe_p384_2t_eq(fe384_half a, fe384_half b) {
    u32 loc = (a.v0 ^ b.v0) | (a.v1 ^ b.v1) | (a.v2 ^ b.v2) |
              (a.v3 ^ b.v3) | (a.v4 ^ b.v4) | (a.v5 ^ b.v5);
    u32 peer = __shfl_xor_sync(0xFFFFFFFFu, loc, 1);
    return ((loc | peer) == 0u) ? 1u : 0u;
}

__device__ __forceinline__ fe384_half fe_p384_2t_neg_canon(fe384_half a, u32 hi) {
    u32 zmask = 0u - fe_p384_2t_is_zero(a);
    u32 p0 = 0xFFFFFFFFu;
    u32 p1 = hi ? 0xFFFFFFFFu : 0x00000000u;
    u32 p2 = hi ? 0xFFFFFFFFu : 0x00000000u;
    u32 p3 = 0xFFFFFFFFu;
    u32 p4 = hi ? 0xFFFFFFFFu : 0xFFFFFFFEu;
    u32 p5 = 0xFFFFFFFFu;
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
        : "r"(p0), "r"(p1), "r"(p2), "r"(p3), "r"(p4), "r"(p5),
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
    return fe384_half{d0 & keep, d1 & keep, d2 & keep, d3 & keep, d4 & keep, d5 & keep};
}

__device__ __forceinline__ fe384_half fe_p384_2t_cmov(fe384_half a, fe384_half b, u32 cond) {
    u32 m = 0u - (cond & 1u);
    u32 nm = ~m;
    return fe384_half{
        (a.v0 & nm) | (b.v0 & m), (a.v1 & nm) | (b.v1 & m),
        (a.v2 & nm) | (b.v2 & m), (a.v3 & nm) | (b.v3 & m),
        (a.v4 & nm) | (b.v4 & m), (a.v5 & nm) | (b.v5 & m)
    };
}

#undef P384_MUL12_ROW_ADD_
#undef P384_MUL12_ROW_ACC_
#undef P384_MUL6_ROW_ADD_

#endif // __CUDACC__

} // namespace p384_field
