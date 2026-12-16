#pragma once

// Ed448 Goldilocks (p_448 = 2^448 - 2^224 - 1) CUDA/PTX field engines (14x u32 limbs):
//   - 1T Radix-2^224 Block Montgomery (`224-224`, 0 IMAD in reduction pass)
//   - 1T Golden-Ratio Karatsuba (147 products mul / 84 products sqr) + Golden Solinas control
//   - P5-2T 2-thread sub-warp Golden-Ratio Karatsuba (7 + 7 limbs = exact 1:1 phi = 2^224 alignment!)
//   - P5-2T 2-thread sub-warp `224-224` Montgomery (RQ2 algebraic-alignment control)
//   - Verified short 447S + 13M Fermat inversion chain (0 B local table)
//
// Invariants:
//   - Sloppy arithmetic operates in [0, 2^448) mod p_448.
//   - Branchless 1-pass `csub_p` canonicalizes [0, 2^448) -> bit-exact [0, p_448).

#include <cstdint>
#include <cuda_runtime.h>

namespace ed448_field {

using u32 = uint32_t;
using u64 = uint64_t;

struct fe448 {
    u32 v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13;
};

struct fe448_half {
    u32 v0, v1, v2, v3, v4, v5, v6;
};

#ifdef __CUDACC__

// ============================================================================
// 1T Basic Ed448 Operations (csub_p, add, sub)
// ============================================================================

__device__ __forceinline__ fe448 fe_ed448_csub_p(fe448 a) {
    u32 t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, bw;
    asm(
        "sub.cc.u32  %0,  %15, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %1,  %16, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %2,  %17, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %3,  %18, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %4,  %19, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %5,  %20, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %6,  %21, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %7,  %22, 0xFFFFFFFE;\n\t"
        "subc.cc.u32 %8,  %23, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %9,  %24, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %10, %25, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %11, %26, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %12, %27, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %13, %28, 0xFFFFFFFF;\n\t"
        "subc.u32    %14, 0,   0;\n\t"
        : "=&r"(t0), "=&r"(t1), "=&r"(t2), "=&r"(t3), "=&r"(t4), "=&r"(t5), "=&r"(t6),
          "=&r"(t7), "=&r"(t8), "=&r"(t9), "=&r"(t10), "=&r"(t11), "=&r"(t12), "=&r"(t13), "=&r"(bw)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3), "r"(a.v4), "r"(a.v5), "r"(a.v6),
          "r"(a.v7), "r"(a.v8), "r"(a.v9), "r"(a.v10), "r"(a.v11), "r"(a.v12), "r"(a.v13)
    );
    return fe448{
        (a.v0  & bw) | (t0  & ~bw), (a.v1  & bw) | (t1  & ~bw),
        (a.v2  & bw) | (t2  & ~bw), (a.v3  & bw) | (t3  & ~bw),
        (a.v4  & bw) | (t4  & ~bw), (a.v5  & bw) | (t5  & ~bw),
        (a.v6  & bw) | (t6  & ~bw), (a.v7  & bw) | (t7  & ~bw),
        (a.v8  & bw) | (t8  & ~bw), (a.v9  & bw) | (t9  & ~bw),
        (a.v10 & bw) | (t10 & ~bw), (a.v11 & bw) | (t11 & ~bw),
        (a.v12 & bw) | (t12 & ~bw), (a.v13 & bw) | (t13 & ~bw)
    };
}

__device__ __forceinline__ fe448 fe_ed448_fold_ct_(
        u32 s0, u32 s1, u32 s2, u32 s3, u32 s4, u32 s5, u32 s6,
        u32 s7, u32 s8, u32 s9, u32 s10, u32 s11, u32 s12, u32 s13, u32 ct) {
    asm(
        "add.cc.u32  %0,  %0,  %14;\n\t"
        "addc.cc.u32 %1,  %1,  0;\n\t"
        "addc.cc.u32 %2,  %2,  0;\n\t"
        "addc.cc.u32 %3,  %3,  0;\n\t"
        "addc.cc.u32 %4,  %4,  0;\n\t"
        "addc.cc.u32 %5,  %5,  0;\n\t"
        "addc.cc.u32 %6,  %6,  0;\n\t"
        "addc.cc.u32 %7,  %7,  %14;\n\t"
        "addc.cc.u32 %8,  %8,  0;\n\t"
        "addc.cc.u32 %9,  %9,  0;\n\t"
        "addc.cc.u32 %10, %10, 0;\n\t"
        "addc.cc.u32 %11, %11, 0;\n\t"
        "addc.cc.u32 %12, %12, 0;\n\t"
        "addc.u32    %13, %13, 0;\n\t"
        : "+&r"(s0), "+&r"(s1), "+&r"(s2), "+&r"(s3), "+&r"(s4), "+&r"(s5), "+&r"(s6),
          "+&r"(s7), "+&r"(s8), "+&r"(s9), "+&r"(s10), "+&r"(s11), "+&r"(s12), "+&r"(s13)
        : "r"(ct)
    );
    return fe448{s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13};
}

__device__ __forceinline__ fe448 fe_ed448_add(fe448 a, fe448 b) {
    u32 s0, s1, s2, s3, s4, s5, s6, c_mid;
    asm(
        "add.cc.u32  %0, %8,  %15;\n\t"
        "addc.cc.u32 %1, %9,  %16;\n\t"
        "addc.cc.u32 %2, %10, %17;\n\t"
        "addc.cc.u32 %3, %11, %18;\n\t"
        "addc.cc.u32 %4, %12, %19;\n\t"
        "addc.cc.u32 %5, %13, %20;\n\t"
        "addc.cc.u32 %6, %14, %21;\n\t"
        "addc.u32    %7, 0,   0;\n\t"
        : "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3), "=&r"(s4), "=&r"(s5), "=&r"(s6), "=&r"(c_mid)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3), "r"(a.v4), "r"(a.v5), "r"(a.v6),
          "r"(b.v0), "r"(b.v1), "r"(b.v2), "r"(b.v3), "r"(b.v4), "r"(b.v5), "r"(b.v6)
    );
    u32 s7, s8, s9, s10, s11, s12, s13, c;
    asm(
        "add.cc.u32  %0, %8,  %15;\n\t"
        "addc.cc.u32 %1, %9,  %16;\n\t"
        "addc.cc.u32 %2, %10, %17;\n\t"
        "addc.cc.u32 %3, %11, %18;\n\t"
        "addc.cc.u32 %4, %12, %19;\n\t"
        "addc.cc.u32 %5, %13, %20;\n\t"
        "addc.cc.u32 %6, %14, %21;\n\t"
        "addc.u32    %7, 0,   0;\n\t"
        "add.cc.u32  %0, %0,  %22;\n\t"
        "addc.cc.u32 %1, %1,  0;\n\t"
        "addc.cc.u32 %2, %2,  0;\n\t"
        "addc.cc.u32 %3, %3,  0;\n\t"
        "addc.cc.u32 %4, %4,  0;\n\t"
        "addc.cc.u32 %5, %5,  0;\n\t"
        "addc.cc.u32 %6, %6,  0;\n\t"
        "addc.u32    %7, %7,  0;\n\t"
        : "=&r"(s7), "=&r"(s8), "=&r"(s9), "=&r"(s10), "=&r"(s11), "=&r"(s12), "=&r"(s13), "=&r"(c)
        : "r"(a.v7), "r"(a.v8), "r"(a.v9), "r"(a.v10), "r"(a.v11), "r"(a.v12), "r"(a.v13),
          "r"(b.v7), "r"(b.v8), "r"(b.v9), "r"(b.v10), "r"(b.v11), "r"(b.v12), "r"(b.v13),
          "r"(c_mid)
    );
    u32 c2;
    asm(
        "add.cc.u32  %0,  %0,  %15;\n\t"
        "addc.cc.u32 %1,  %1,  0;\n\t"
        "addc.cc.u32 %2,  %2,  0;\n\t"
        "addc.cc.u32 %3,  %3,  0;\n\t"
        "addc.cc.u32 %4,  %4,  0;\n\t"
        "addc.cc.u32 %5,  %5,  0;\n\t"
        "addc.cc.u32 %6,  %6,  0;\n\t"
        "addc.cc.u32 %7,  %7,  %15;\n\t"
        "addc.cc.u32 %8,  %8,  0;\n\t"
        "addc.cc.u32 %9,  %9,  0;\n\t"
        "addc.cc.u32 %10, %10, 0;\n\t"
        "addc.cc.u32 %11, %11, 0;\n\t"
        "addc.cc.u32 %12, %12, 0;\n\t"
        "addc.cc.u32 %13, %13, 0;\n\t"
        "addc.u32    %14, 0,   0;\n\t"
        : "+&r"(s0), "+&r"(s1), "+&r"(s2), "+&r"(s3), "+&r"(s4), "+&r"(s5), "+&r"(s6),
          "+&r"(s7), "+&r"(s8), "+&r"(s9), "+&r"(s10), "+&r"(s11), "+&r"(s12), "+&r"(s13), "=&r"(c2)
        : "r"(c)
    );
    return fe_ed448_fold_ct_(s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, c2);
}

__device__ __forceinline__ fe448 fe_ed448_sub(fe448 a, fe448 b) {
    u32 d0, d1, d2, d3, d4, d5, d6, bw_mid;
    asm(
        "sub.cc.u32  %0, %8,  %15;\n\t"
        "subc.cc.u32 %1, %9,  %16;\n\t"
        "subc.cc.u32 %2, %10, %17;\n\t"
        "subc.cc.u32 %3, %11, %18;\n\t"
        "subc.cc.u32 %4, %12, %19;\n\t"
        "subc.cc.u32 %5, %13, %20;\n\t"
        "subc.cc.u32 %6, %14, %21;\n\t"
        "subc.u32    %7, 0,   0;\n\t"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3), "=&r"(d4), "=&r"(d5), "=&r"(d6), "=&r"(bw_mid)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3), "r"(a.v4), "r"(a.v5), "r"(a.v6),
          "r"(b.v0), "r"(b.v1), "r"(b.v2), "r"(b.v3), "r"(b.v4), "r"(b.v5), "r"(b.v6)
    );
    u32 d7, d8, d9, d10, d11, d12, d13, bw;
    u32 bw_bit = bw_mid & 1u;
    asm(
        "sub.cc.u32  %0, %8,  %15;\n\t"
        "subc.cc.u32 %1, %9,  %16;\n\t"
        "subc.cc.u32 %2, %10, %17;\n\t"
        "subc.cc.u32 %3, %11, %18;\n\t"
        "subc.cc.u32 %4, %12, %19;\n\t"
        "subc.cc.u32 %5, %13, %20;\n\t"
        "subc.cc.u32 %6, %14, %21;\n\t"
        "subc.u32    %7, 0,   0;\n\t"
        "sub.cc.u32  %0, %0,  %22;\n\t"
        "subc.cc.u32 %1, %1,  0;\n\t"
        "subc.cc.u32 %2, %2,  0;\n\t"
        "subc.cc.u32 %3, %3,  0;\n\t"
        "subc.cc.u32 %4, %4,  0;\n\t"
        "subc.cc.u32 %5, %5,  0;\n\t"
        "subc.cc.u32 %6, %6,  0;\n\t"
        "subc.u32    %7, %7,  0;\n\t"
        : "=&r"(d7), "=&r"(d8), "=&r"(d9), "=&r"(d10), "=&r"(d11), "=&r"(d12), "=&r"(d13), "=&r"(bw)
        : "r"(a.v7), "r"(a.v8), "r"(a.v9), "r"(a.v10), "r"(a.v11), "r"(a.v12), "r"(a.v13),
          "r"(b.v7), "r"(b.v8), "r"(b.v9), "r"(b.v10), "r"(b.v11), "r"(b.v12), "r"(b.v13),
          "r"(bw_bit)
    );
    u32 bf = (bw != 0u) ? 1u : 0u;
    u32 bw2;
    asm(
        "sub.cc.u32  %0,  %0,  %15;\n\t"
        "subc.cc.u32 %1,  %1,  0;\n\t"
        "subc.cc.u32 %2,  %2,  0;\n\t"
        "subc.cc.u32 %3,  %3,  0;\n\t"
        "subc.cc.u32 %4,  %4,  0;\n\t"
        "subc.cc.u32 %5,  %5,  0;\n\t"
        "subc.cc.u32 %6,  %6,  0;\n\t"
        "subc.cc.u32 %7,  %7,  %15;\n\t"
        "subc.cc.u32 %8,  %8,  0;\n\t"
        "subc.cc.u32 %9,  %9,  0;\n\t"
        "subc.cc.u32 %10, %10, 0;\n\t"
        "subc.cc.u32 %11, %11, 0;\n\t"
        "subc.cc.u32 %12, %12, 0;\n\t"
        "subc.cc.u32 %13, %13, 0;\n\t"
        "subc.u32    %14, 0,   0;\n\t"
        : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3), "+&r"(d4), "+&r"(d5), "+&r"(d6),
          "+&r"(d7), "+&r"(d8), "+&r"(d9), "+&r"(d10), "+&r"(d11), "+&r"(d12), "+&r"(d13), "=&r"(bw2)
        : "r"(bf)
    );
    u32 bf2 = bw2 & 1u;
    asm(
        "sub.cc.u32  %0,  %0,  %14;\n\t"
        "subc.cc.u32 %1,  %1,  0;\n\t"
        "subc.cc.u32 %2,  %2,  0;\n\t"
        "subc.cc.u32 %3,  %3,  0;\n\t"
        "subc.cc.u32 %4,  %4,  0;\n\t"
        "subc.cc.u32 %5,  %5,  0;\n\t"
        "subc.cc.u32 %6,  %6,  0;\n\t"
        "subc.cc.u32 %7,  %7,  %14;\n\t"
        "subc.cc.u32 %8,  %8,  0;\n\t"
        "subc.cc.u32 %9,  %9,  0;\n\t"
        "subc.cc.u32 %10, %10, 0;\n\t"
        "subc.cc.u32 %11, %11, 0;\n\t"
        "subc.cc.u32 %12, %12, 0;\n\t"
        "subc.u32    %13, %13, 0;\n\t"
        : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3), "+&r"(d4), "+&r"(d5), "+&r"(d6),
          "+&r"(d7), "+&r"(d8), "+&r"(d9), "+&r"(d10), "+&r"(d11), "+&r"(d12), "+&r"(d13)
        : "r"(bf2)
    );
    return fe448{d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13};
}

// ============================================================================
// Shared 7x7 (224-bit half) & 4x7 PTX Building Blocks
// ============================================================================

#define ED448_MUL7_ROW_ADD_(r0, r1, r2, r3, r4, r5, r6, r7, ai, b) \
    asm( \
        "mad.lo.cc.u32  %0, %8, %9,  %0;\n\t" \
        "madc.lo.cc.u32 %1, %8, %10, %1;\n\t" \
        "madc.lo.cc.u32 %2, %8, %11, %2;\n\t" \
        "madc.lo.cc.u32 %3, %8, %12, %3;\n\t" \
        "madc.lo.cc.u32 %4, %8, %13, %4;\n\t" \
        "madc.lo.cc.u32 %5, %8, %14, %5;\n\t" \
        "madc.lo.cc.u32 %6, %8, %15, %6;\n\t" \
        "addc.u32       %7, 0,  0;\n\t" \
        "mad.hi.cc.u32  %1, %8, %9,  %1;\n\t" \
        "madc.hi.cc.u32 %2, %8, %10, %2;\n\t" \
        "madc.hi.cc.u32 %3, %8, %11, %3;\n\t" \
        "madc.hi.cc.u32 %4, %8, %12, %4;\n\t" \
        "madc.hi.cc.u32 %5, %8, %13, %5;\n\t" \
        "madc.hi.cc.u32 %6, %8, %14, %6;\n\t" \
        "madc.hi.u32    %7, %8, %15, %7;\n\t" \
        : "+&r"(r0), "+&r"(r1), "+&r"(r2), "+&r"(r3), "+&r"(r4), "+&r"(r5), "+&r"(r6), "=&r"(r7) \
        : "r"(ai), "r"(b.v0), "r"(b.v1), "r"(b.v2), "r"(b.v3), "r"(b.v4), "r"(b.v5), "r"(b.v6) \
    )

__device__ __forceinline__ void mul7x7_ptx_(
        fe448_half a, fe448_half b,
        u32& p0, u32& p1, u32& p2, u32& p3, u32& p4, u32& p5, u32& p6,
        u32& p7, u32& p8, u32& p9, u32& p10, u32& p11, u32& p12, u32& p13) {
    asm(
        "mul.lo.u32     %0, %8, %9;\n\t"
        "mul.hi.u32     %1, %8, %9;\n\t"
        "mul.hi.u32     %2, %8, %10;\n\t"
        "mul.hi.u32     %3, %8, %11;\n\t"
        "mul.hi.u32     %4, %8, %12;\n\t"
        "mul.hi.u32     %5, %8, %13;\n\t"
        "mul.hi.u32     %6, %8, %14;\n\t"
        "mul.hi.u32     %7, %8, %15;\n\t"
        "mad.lo.cc.u32  %1, %8, %10, %1;\n\t"
        "madc.lo.cc.u32 %2, %8, %11, %2;\n\t"
        "madc.lo.cc.u32 %3, %8, %12, %3;\n\t"
        "madc.lo.cc.u32 %4, %8, %13, %4;\n\t"
        "madc.lo.cc.u32 %5, %8, %14, %5;\n\t"
        "madc.lo.cc.u32 %6, %8, %15, %6;\n\t"
        "addc.u32       %7, %7, 0;\n\t"
        : "=&r"(p0), "=&r"(p1), "=&r"(p2), "=&r"(p3), "=&r"(p4), "=&r"(p5), "=&r"(p6), "=&r"(p7)
        : "r"(a.v0), "r"(b.v0), "r"(b.v1), "r"(b.v2), "r"(b.v3), "r"(b.v4), "r"(b.v5), "r"(b.v6)
    );
    ED448_MUL7_ROW_ADD_(p1, p2, p3, p4, p5, p6, p7, p8,  a.v1, b);
    ED448_MUL7_ROW_ADD_(p2, p3, p4, p5, p6, p7, p8, p9,  a.v2, b);
    ED448_MUL7_ROW_ADD_(p3, p4, p5, p6, p7, p8, p9, p10, a.v3, b);
    ED448_MUL7_ROW_ADD_(p4, p5, p6, p7, p8, p9, p10, p11, a.v4, b);
    ED448_MUL7_ROW_ADD_(p5, p6, p7, p8, p9, p10, p11, p12, a.v5, b);
    ED448_MUL7_ROW_ADD_(p6, p7, p8, p9, p10, p11, p12, p13, a.v6, b);
}

// 4x7 -> 11-limb multiply (used in P5-2T convergent Karatsuba and 224-224 sqr)
__device__ __forceinline__ void mul4x7_ptx_(
        u32 a0, u32 a1, u32 a2, u32 a3, fe448_half b,
        u32& q0, u32& q1, u32& q2, u32& q3, u32& q4, u32& q5,
        u32& q6, u32& q7, u32& q8, u32& q9, u32& q10) {
    asm(
        "mul.lo.u32     %0, %8, %9;\n\t"
        "mul.hi.u32     %1, %8, %9;\n\t"
        "mul.hi.u32     %2, %8, %10;\n\t"
        "mul.hi.u32     %3, %8, %11;\n\t"
        "mul.hi.u32     %4, %8, %12;\n\t"
        "mul.hi.u32     %5, %8, %13;\n\t"
        "mul.hi.u32     %6, %8, %14;\n\t"
        "mul.hi.u32     %7, %8, %15;\n\t"
        "mad.lo.cc.u32  %1, %8, %10, %1;\n\t"
        "madc.lo.cc.u32 %2, %8, %11, %2;\n\t"
        "madc.lo.cc.u32 %3, %8, %12, %3;\n\t"
        "madc.lo.cc.u32 %4, %8, %13, %4;\n\t"
        "madc.lo.cc.u32 %5, %8, %14, %5;\n\t"
        "madc.lo.cc.u32 %6, %8, %15, %6;\n\t"
        "addc.u32       %7, %7, 0;\n\t"
        : "=&r"(q0), "=&r"(q1), "=&r"(q2), "=&r"(q3), "=&r"(q4), "=&r"(q5), "=&r"(q6), "=&r"(q7)
        : "r"(a0), "r"(b.v0), "r"(b.v1), "r"(b.v2), "r"(b.v3), "r"(b.v4), "r"(b.v5), "r"(b.v6)
    );
    ED448_MUL7_ROW_ADD_(q1, q2, q3, q4, q5, q6, q7, q8,  a1, b);
    ED448_MUL7_ROW_ADD_(q2, q3, q4, q5, q6, q7, q8, q9,  a2, b);
    ED448_MUL7_ROW_ADD_(q3, q4, q5, q6, q7, q8, q9, q10, a3, b);
}

// Dedicated 28-product (21 cross + 7 diag) 7x32 squaring -> 14x u32
__device__ __forceinline__ void sqr7x7_ptx_(
        fe448_half a,
        u32& p0, u32& p1, u32& p2, u32& p3, u32& p4, u32& p5, u32& p6,
        u32& p7, u32& p8, u32& p9, u32& p10, u32& p11, u32& p12, u32& p13) {
    asm(
        // Row 0: a0 * a[1..6] -> p[1..7]
        "mul.lo.u32     %1,  %14, %15;\n\t"
        "mul.hi.u32     %2,  %14, %15;\n\t"
        "mul.hi.u32     %3,  %14, %16;\n\t"
        "mul.hi.u32     %4,  %14, %17;\n\t"
        "mul.hi.u32     %5,  %14, %18;\n\t"
        "mul.hi.u32     %6,  %14, %19;\n\t"
        "mul.hi.u32     %7,  %14, %20;\n\t"
        "mad.lo.cc.u32  %2,  %14, %16, %2;\n\t"
        "madc.lo.cc.u32 %3,  %14, %17, %3;\n\t"
        "madc.lo.cc.u32 %4,  %14, %18, %4;\n\t"
        "madc.lo.cc.u32 %5,  %14, %19, %5;\n\t"
        "madc.lo.cc.u32 %6,  %14, %20, %6;\n\t"
        "addc.u32       %7,  %7,  0;\n\t"
        // Row 1: a1 * a[2..6] -> p[3..8]
        "mad.lo.cc.u32  %3,  %15, %16, %3;\n\t"
        "madc.lo.cc.u32 %4,  %15, %17, %4;\n\t"
        "madc.lo.cc.u32 %5,  %15, %18, %5;\n\t"
        "madc.lo.cc.u32 %6,  %15, %19, %6;\n\t"
        "madc.lo.cc.u32 %7,  %15, %20, %7;\n\t"
        "addc.u32       %8,  0,   0;\n\t"
        "mad.hi.cc.u32  %4,  %15, %16, %4;\n\t"
        "madc.hi.cc.u32 %5,  %15, %17, %5;\n\t"
        "madc.hi.cc.u32 %6,  %15, %18, %6;\n\t"
        "madc.hi.cc.u32 %7,  %15, %19, %7;\n\t"
        "madc.hi.u32    %8,  %15, %20, %8;\n\t"
        // Row 2: a2 * a[3..6] -> p[5..9]
        "mad.lo.cc.u32  %5,  %16, %17, %5;\n\t"
        "madc.lo.cc.u32 %6,  %16, %18, %6;\n\t"
        "madc.lo.cc.u32 %7,  %16, %19, %7;\n\t"
        "madc.lo.cc.u32 %8,  %16, %20, %8;\n\t"
        "addc.u32       %9,  0,   0;\n\t"
        "mad.hi.cc.u32  %6,  %16, %17, %6;\n\t"
        "madc.hi.cc.u32 %7,  %16, %18, %7;\n\t"
        "madc.hi.cc.u32 %8,  %16, %19, %8;\n\t"
        "madc.hi.u32    %9,  %16, %20, %9;\n\t"
        // Row 3: a3 * a[4..6] -> p[7..10]
        "mad.lo.cc.u32  %7,  %17, %18, %7;\n\t"
        "madc.lo.cc.u32 %8,  %17, %19, %8;\n\t"
        "madc.lo.cc.u32 %9,  %17, %20, %9;\n\t"
        "addc.u32       %10, 0,   0;\n\t"
        "mad.hi.cc.u32  %8,  %17, %18, %8;\n\t"
        "madc.hi.cc.u32 %9,  %17, %19, %9;\n\t"
        "madc.hi.u32    %10, %17, %20, %10;\n\t"
        // Row 4: a4 * a[5..6] -> p[9..11]
        "mad.lo.cc.u32  %9,  %18, %19, %9;\n\t"
        "madc.lo.cc.u32 %10, %18, %20, %10;\n\t"
        "addc.u32       %11, 0,   0;\n\t"
        "mad.hi.cc.u32  %10, %18, %19, %10;\n\t"
        "madc.hi.u32    %11, %18, %20, %11;\n\t"
        // Row 5: a5 * a6 -> p[11..12]
        "mad.lo.cc.u32  %11, %19, %20, %11;\n\t"
        "madc.hi.u32    %12, %19, %20, 0;\n\t"
        // Double cross products p[1..12] -> p[1..13]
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
        "addc.cc.u32    %11, %11, %11;\n\t"
        "addc.cc.u32    %12, %12, %12;\n\t"
        "addc.u32       %13, 0,   0;\n\t"
        // Add diagonal squares
        "mul.lo.u32     %0,  %14, %14;\n\t"
        "mad.hi.cc.u32  %1,  %14, %14, %1;\n\t"
        "madc.lo.cc.u32 %2,  %15, %15, %2;\n\t"
        "madc.hi.cc.u32 %3,  %15, %15, %3;\n\t"
        "madc.lo.cc.u32 %4,  %16, %16, %4;\n\t"
        "madc.hi.cc.u32 %5,  %16, %16, %5;\n\t"
        "madc.lo.cc.u32 %6,  %17, %17, %6;\n\t"
        "madc.hi.cc.u32 %7,  %17, %17, %7;\n\t"
        "madc.lo.cc.u32 %8,  %18, %18, %8;\n\t"
        "madc.hi.cc.u32 %9,  %18, %18, %9;\n\t"
        "madc.lo.cc.u32 %10, %19, %19, %10;\n\t"
        "madc.hi.cc.u32 %11, %19, %19, %11;\n\t"
        "madc.lo.cc.u32 %12, %20, %20, %12;\n\t"
        "madc.hi.u32    %13, %20, %20, %13;\n\t"
        : "=&r"(p0), "=&r"(p1), "=&r"(p2), "=&r"(p3), "=&r"(p4), "=&r"(p5), "=&r"(p6),
          "=&r"(p7), "=&r"(p8), "=&r"(p9), "=&r"(p10), "=&r"(p11), "=&r"(p12), "=&r"(p13)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3), "r"(a.v4), "r"(a.v5), "r"(a.v6)
    );
}

// ============================================================================
// Engine 1: 1T Radix-2^224 Zero-IMAD-Reduction Montgomery (`224-224`)
// Exploits -p_448^{-1} === 1 (mod 2^224) => Q = T_lo, S = (Q << 224) - Q.
// ============================================================================

// Single 224-bit block zero-IMAD reduction: given q[0..6], compute s[0..13] = (q<<224) - q
__device__ __forceinline__ void ed448_red224_s_ptx_(
        u32 q0, u32 q1, u32 q2, u32 q3, u32 q4, u32 q5, u32 q6,
        u32& s0, u32& s1, u32& s2, u32& s3, u32& s4, u32& s5, u32& s6,
        u32& s7, u32& s8, u32& s9, u32& s10, u32& s11, u32& s12, u32& s13) {
    asm(
        "sub.cc.u32  %0,  0,   %14;\n\t"
        "subc.cc.u32 %1,  0,   %15;\n\t"
        "subc.cc.u32 %2,  0,   %16;\n\t"
        "subc.cc.u32 %3,  0,   %17;\n\t"
        "subc.cc.u32 %4,  0,   %18;\n\t"
        "subc.cc.u32 %5,  0,   %19;\n\t"
        "subc.cc.u32 %6,  0,   %20;\n\t"
        "subc.cc.u32 %7,  %14, 0;\n\t"
        "subc.cc.u32 %8,  %15, 0;\n\t"
        "subc.cc.u32 %9,  %16, 0;\n\t"
        "subc.cc.u32 %10, %17, 0;\n\t"
        "subc.cc.u32 %11, %18, 0;\n\t"
        "subc.cc.u32 %12, %19, 0;\n\t"
        "subc.u32    %13, %20, 0;\n\t"
        : "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3), "=&r"(s4), "=&r"(s5), "=&r"(s6),
          "=&r"(s7), "=&r"(s8), "=&r"(s9), "=&r"(s10), "=&r"(s11), "=&r"(s12), "=&r"(s13)
        : "r"(q0), "r"(q1), "r"(q2), "r"(q3), "r"(q4), "r"(q5), "r"(q6)
    );
}

// 14x14 -> 28-limb multiply decomposed via 4x (7x7) schoolbook blocks (keeps asm operands small)
__device__ __forceinline__ void fe_ed448_mul896_ptx(
        fe448 a, fe448 b,
        u32 t[28]) {
    fe448_half a0{a.v0, a.v1, a.v2, a.v3, a.v4, a.v5, a.v6};
    fe448_half a1{a.v7, a.v8, a.v9, a.v10, a.v11, a.v12, a.v13};
    fe448_half b0{b.v0, b.v1, b.v2, b.v3, b.v4, b.v5, b.v6};
    fe448_half b1{b.v7, b.v8, b.v9, b.v10, b.v11, b.v12, b.v13};
    u32 p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13;
    u32 q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13;
    u32 r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13;
    u32 x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13;
    mul7x7_ptx_(a0, b0, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13);
    mul7x7_ptx_(a1, b1, q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13);
    mul7x7_ptx_(a0, b1, r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13);
    mul7x7_ptx_(a1, b0, x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13);

    // Combine r + x -> (r[0..13], cr)
    u32 cr_lo, cr;
    asm(
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, %9;\n\t"
        "addc.cc.u32 %2, %2, %10;\n\t"
        "addc.cc.u32 %3, %3, %11;\n\t"
        "addc.cc.u32 %4, %4, %12;\n\t"
        "addc.cc.u32 %5, %5, %13;\n\t"
        "addc.cc.u32 %6, %6, %14;\n\t"
        "addc.u32    %7, 0,  0;\n\t"
        : "+&r"(r0), "+&r"(r1), "+&r"(r2), "+&r"(r3), "+&r"(r4), "+&r"(r5), "+&r"(r6), "=&r"(cr_lo)
        : "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(x4), "r"(x5), "r"(x6)
    );
    asm(
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, %9;\n\t"
        "addc.cc.u32 %2, %2, %10;\n\t"
        "addc.cc.u32 %3, %3, %11;\n\t"
        "addc.cc.u32 %4, %4, %12;\n\t"
        "addc.cc.u32 %5, %5, %13;\n\t"
        "addc.cc.u32 %6, %6, %14;\n\t"
        "addc.u32    %7, 0,  0;\n\t"
        "add.cc.u32  %0, %0, %15;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"
        "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.cc.u32 %6, %6, 0;\n\t"
        "addc.u32    %7, %7, 0;\n\t"
        : "+&r"(r7), "+&r"(r8), "+&r"(r9), "+&r"(r10), "+&r"(r11), "+&r"(r12), "+&r"(r13), "=&r"(cr)
        : "r"(x7), "r"(x8), "r"(x9), "r"(x10), "r"(x11), "r"(x12), "r"(x13), "r"(cr_lo)
    );
    // Add r[0..6] to p[7..13], r[7..13] + carry to q[0..6], cr + carry to q[7..13]
    u32 c1, c2;
    asm(
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, %9;\n\t"
        "addc.cc.u32 %2, %2, %10;\n\t"
        "addc.cc.u32 %3, %3, %11;\n\t"
        "addc.cc.u32 %4, %4, %12;\n\t"
        "addc.cc.u32 %5, %5, %13;\n\t"
        "addc.cc.u32 %6, %6, %14;\n\t"
        "addc.u32    %7, 0,  0;\n\t"
        : "+&r"(p7), "+&r"(p8), "+&r"(p9), "+&r"(p10), "+&r"(p11), "+&r"(p12), "+&r"(p13), "=&r"(c1)
        : "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(r4), "r"(r5), "r"(r6)
    );
    asm(
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, %9;\n\t"
        "addc.cc.u32 %2, %2, %10;\n\t"
        "addc.cc.u32 %3, %3, %11;\n\t"
        "addc.cc.u32 %4, %4, %12;\n\t"
        "addc.cc.u32 %5, %5, %13;\n\t"
        "addc.cc.u32 %6, %6, %14;\n\t"
        "addc.u32    %7, 0,  0;\n\t"
        "add.cc.u32  %0, %0, %15;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"
        "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.cc.u32 %6, %6, 0;\n\t"
        "addc.u32    %7, %7, 0;\n\t"
        : "+&r"(q0), "+&r"(q1), "+&r"(q2), "+&r"(q3), "+&r"(q4), "+&r"(q5), "+&r"(q6), "=&r"(c2)
        : "r"(r7), "r"(r8), "r"(r9), "r"(r10), "r"(r11), "r"(r12), "r"(r13), "r"(c1)
    );
    u32 c_hi = cr + c2;
    asm(
        "add.cc.u32  %0, %0, %7;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"
        "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.u32    %6, %6, 0;\n\t"
        : "+&r"(q7), "+&r"(q8), "+&r"(q9), "+&r"(q10), "+&r"(q11), "+&r"(q12), "+&r"(q13)
        : "r"(c_hi)
    );
    t[0]=p0;  t[1]=p1;  t[2]=p2;  t[3]=p3;  t[4]=p4;  t[5]=p5;  t[6]=p6;
    t[7]=p7;  t[8]=p8;  t[9]=p9;  t[10]=p10; t[11]=p11; t[12]=p12; t[13]=p13;
    t[14]=q0; t[15]=q1; t[16]=q2; t[17]=q3; t[18]=q4; t[19]=q5; t[20]=q6;
    t[21]=q7; t[22]=q8; t[23]=q9; t[24]=q10; t[25]=q11; t[26]=q12; t[27]=q13;
}

// 105-product 14x32 squaring via 2x sqr7x7 (56) + 1x mul7x7 (49) = 105 products!
__device__ __forceinline__ void fe_ed448_sqr896_ptx(fe448 a, u32 t[28]) {
    fe448_half a0{a.v0, a.v1, a.v2, a.v3, a.v4, a.v5, a.v6};
    fe448_half a1{a.v7, a.v8, a.v9, a.v10, a.v11, a.v12, a.v13};
    u32 p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13;
    u32 q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13;
    u32 r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13;
    sqr7x7_ptx_(a0, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13);
    sqr7x7_ptx_(a1, q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13);
    mul7x7_ptx_(a0, a1, r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13);

    // Double r[0..13] -> (r[0..13], cr)
    u32 cr;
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
        "addc.u32    %14, 0,   0;\n\t"
        : "+&r"(r0), "+&r"(r1), "+&r"(r2), "+&r"(r3), "+&r"(r4), "+&r"(r5), "+&r"(r6),
          "+&r"(r7), "+&r"(r8), "+&r"(r9), "+&r"(r10), "+&r"(r11), "+&r"(r12), "+&r"(r13), "=&r"(cr)
    );
    u32 c1, c2;
    asm(
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, %9;\n\t"
        "addc.cc.u32 %2, %2, %10;\n\t"
        "addc.cc.u32 %3, %3, %11;\n\t"
        "addc.cc.u32 %4, %4, %12;\n\t"
        "addc.cc.u32 %5, %5, %13;\n\t"
        "addc.cc.u32 %6, %6, %14;\n\t"
        "addc.u32    %7, 0,  0;\n\t"
        : "+&r"(p7), "+&r"(p8), "+&r"(p9), "+&r"(p10), "+&r"(p11), "+&r"(p12), "+&r"(p13), "=&r"(c1)
        : "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(r4), "r"(r5), "r"(r6)
    );
    asm(
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, %9;\n\t"
        "addc.cc.u32 %2, %2, %10;\n\t"
        "addc.cc.u32 %3, %3, %11;\n\t"
        "addc.cc.u32 %4, %4, %12;\n\t"
        "addc.cc.u32 %5, %5, %13;\n\t"
        "addc.cc.u32 %6, %6, %14;\n\t"
        "addc.u32    %7, 0,  0;\n\t"
        "add.cc.u32  %0, %0, %15;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"
        "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.cc.u32 %6, %6, 0;\n\t"
        "addc.u32    %7, %7, 0;\n\t"
        : "+&r"(q0), "+&r"(q1), "+&r"(q2), "+&r"(q3), "+&r"(q4), "+&r"(q5), "+&r"(q6), "=&r"(c2)
        : "r"(r7), "r"(r8), "r"(r9), "r"(r10), "r"(r11), "r"(r12), "r"(r13), "r"(c1)
    );
    u32 c_hi = cr + c2;
    asm(
        "add.cc.u32  %0, %0, %7;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"
        "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.u32    %6, %6, 0;\n\t"
        : "+&r"(q7), "+&r"(q8), "+&r"(q9), "+&r"(q10), "+&r"(q11), "+&r"(q12), "+&r"(q13)
        : "r"(c_hi)
    );
    t[0]=p0;  t[1]=p1;  t[2]=p2;  t[3]=p3;  t[4]=p4;  t[5]=p5;  t[6]=p6;
    t[7]=p7;  t[8]=p8;  t[9]=p9;  t[10]=p10; t[11]=p11; t[12]=p12; t[13]=p13;
    t[14]=q0; t[15]=q1; t[16]=q2; t[17]=q3; t[18]=q4; t[19]=q5; t[20]=q6;
    t[21]=q7; t[22]=q8; t[23]=q9; t[24]=q10; t[25]=q11; t[26]=q12; t[27]=q13;
}

// 1T 2-block radix-2^224 (`224-224`) zero-IMAD Montgomery reducer (79 PTX, 0 IMAD!)
__device__ __forceinline__ fe448 fe_ed448_mont_red896(u32 t[28]) {
    u32 s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13;
    u32 ct = 0u;
    // Round 0: reduce t[0..6] -> add S[0..13] into t[7..20], propagate into t[21..27], ct
    ed448_red224_s_ptx_(t[0], t[1], t[2], t[3], t[4], t[5], t[6],
                        s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13);
    u32 c_mid;
    asm(
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, %9;\n\t"
        "addc.cc.u32 %2, %2, %10;\n\t"
        "addc.cc.u32 %3, %3, %11;\n\t"
        "addc.cc.u32 %4, %4, %12;\n\t"
        "addc.cc.u32 %5, %5, %13;\n\t"
        "addc.cc.u32 %6, %6, %14;\n\t"
        "addc.u32    %7, 0,  0;\n\t"
        : "+&r"(t[7]), "+&r"(t[8]), "+&r"(t[9]), "+&r"(t[10]), "+&r"(t[11]), "+&r"(t[12]), "+&r"(t[13]), "=&r"(c_mid)
        : "r"(s0), "r"(s1), "r"(s2), "r"(s3), "r"(s4), "r"(s5), "r"(s6)
    );
    u32 c_r0;
    asm(
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, %9;\n\t"
        "addc.cc.u32 %2, %2, %10;\n\t"
        "addc.cc.u32 %3, %3, %11;\n\t"
        "addc.cc.u32 %4, %4, %12;\n\t"
        "addc.cc.u32 %5, %5, %13;\n\t"
        "addc.cc.u32 %6, %6, %14;\n\t"
        "addc.u32    %7, 0,  0;\n\t"
        "add.cc.u32  %0, %0, %15;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"
        "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.cc.u32 %6, %6, 0;\n\t"
        "addc.u32    %7, %7, 0;\n\t"
        : "+&r"(t[14]), "+&r"(t[15]), "+&r"(t[16]), "+&r"(t[17]), "+&r"(t[18]), "+&r"(t[19]), "+&r"(t[20]), "=&r"(c_r0)
        : "r"(s7), "r"(s8), "r"(s9), "r"(s10), "r"(s11), "r"(s12), "r"(s13), "r"(c_mid)
    );
    asm(
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"
        "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.cc.u32 %6, %6, 0;\n\t"
        "addc.u32    %7, %7, 0;\n\t"
        : "+&r"(t[21]), "+&r"(t[22]), "+&r"(t[23]), "+&r"(t[24]), "+&r"(t[25]), "+&r"(t[26]), "+&r"(t[27]), "+&r"(ct)
        : "r"(c_r0)
    );

    // Round 1: reduce t[7..13] -> add S[0..13] into t[14..27], ct
    ed448_red224_s_ptx_(t[7], t[8], t[9], t[10], t[11], t[12], t[13],
                        s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13);
    asm(
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, %9;\n\t"
        "addc.cc.u32 %2, %2, %10;\n\t"
        "addc.cc.u32 %3, %3, %11;\n\t"
        "addc.cc.u32 %4, %4, %12;\n\t"
        "addc.cc.u32 %5, %5, %13;\n\t"
        "addc.cc.u32 %6, %6, %14;\n\t"
        "addc.u32    %7, 0,  0;\n\t"
        : "+&r"(t[14]), "+&r"(t[15]), "+&r"(t[16]), "+&r"(t[17]), "+&r"(t[18]), "+&r"(t[19]), "+&r"(t[20]), "=&r"(c_mid)
        : "r"(s0), "r"(s1), "r"(s2), "r"(s3), "r"(s4), "r"(s5), "r"(s6)
    );
    asm(
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, %9;\n\t"
        "addc.cc.u32 %2, %2, %10;\n\t"
        "addc.cc.u32 %3, %3, %11;\n\t"
        "addc.cc.u32 %4, %4, %12;\n\t"
        "addc.cc.u32 %5, %5, %13;\n\t"
        "addc.cc.u32 %6, %6, %14;\n\t"
        "addc.u32    %7, %7, 0;\n\t"
        "add.cc.u32  %0, %0, %15;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"
        "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.cc.u32 %6, %6, 0;\n\t"
        "addc.u32    %7, %7, 0;\n\t"
        : "+&r"(t[21]), "+&r"(t[22]), "+&r"(t[23]), "+&r"(t[24]), "+&r"(t[25]), "+&r"(t[26]), "+&r"(t[27]), "+&r"(ct)
        : "r"(s7), "r"(s8), "r"(s9), "r"(s10), "r"(s11), "r"(s12), "r"(s13), "r"(c_mid)
    );
    return fe_ed448_fold_ct_(t[14], t[15], t[16], t[17], t[18], t[19], t[20],
                             t[21], t[22], t[23], t[24], t[25], t[26], t[27], ct);
}

__device__ __forceinline__ fe448 fe_ed448_mul_mont224(fe448 a, fe448 b) {
    u32 t[28];
    fe_ed448_mul896_ptx(a, b, t);
    return fe_ed448_mont_red896(t);
}

__device__ __forceinline__ fe448 fe_ed448_sqr_mont224(fe448 a) {
    u32 t[28];
    fe_ed448_sqr896_ptx(a, t);
    return fe_ed448_mont_red896(t);
}

__device__ __forceinline__ fe448 fe_ed448_sqr_n_mont224(fe448 a, int n) {
    #pragma unroll 1
    for (int i = 0; i < n; ++i) a = fe_ed448_sqr_mont224(a);
    return a;
}

__device__ __forceinline__ fe448 fe_ed448_inv_mont224(fe448 a) {
    fe448 x2   = fe_ed448_mul_mont224(fe_ed448_sqr_mont224(a), a);
    fe448 x3   = fe_ed448_mul_mont224(fe_ed448_sqr_mont224(x2), a);
    fe448 t    = fe_ed448_mul_mont224(fe_ed448_sqr_n_mont224(x3, 3), x3);
    fe448 x9   = fe_ed448_mul_mont224(fe_ed448_sqr_n_mont224(t, 3), x3);
    t          = fe_ed448_mul_mont224(fe_ed448_sqr_n_mont224(x9, 9), x9);
    t          = fe_ed448_mul_mont224(fe_ed448_sqr_n_mont224(t, 18), t);
    fe448 x37  = fe_ed448_mul_mont224(fe_ed448_sqr_mont224(t), a);
    t          = fe_ed448_mul_mont224(fe_ed448_sqr_n_mont224(x37, 37), x37);
    t          = fe_ed448_mul_mont224(fe_ed448_sqr_n_mont224(t, 37), x37);
    fe448 x222 = fe_ed448_mul_mont224(fe_ed448_sqr_n_mont224(t, 111), t);
    t          = fe_ed448_mul_mont224(fe_ed448_sqr_mont224(x222), a);
    t          = fe_ed448_mul_mont224(fe_ed448_sqr_n_mont224(t, 223), x222);
    t          = fe_ed448_mul_mont224(fe_ed448_sqr_n_mont224(t, 2), a);
    return t;
}

// ============================================================================
// Engine 2: 1T Golden-Ratio Karatsuba (147 mul / 84 sqr) & Golden Solinas
// ============================================================================

__device__ __forceinline__ fe448 fe_ed448_golden_fold_uv_(
        u32 u0, u32 u1, u32 u2, u32 u3, u32 u4, u32 u5, u32 u6,
        u32 u7, u32 u8, u32 u9, u32 u10, u32 u11, u32 u12, u32 u13, u32 u2_c,
        u32 v0, u32 v1, u32 v2, u32 v3, u32 v4, u32 v5, u32 v6,
        u32 v7, u32 v8, u32 v9, u32 v10, u32 v11, u32 v12, u32 v13, u32 v2_c) {
    // Low = u[0..6] + v[7..13] + u2_c + v2_c
    u32 l0, l1, l2, l3, l4, l5, l6, c_l;
    u32 c_init_l = u2_c + v2_c;
    asm(
        "add.cc.u32  %0, %8,  %15;\n\t"
        "addc.cc.u32 %1, %9,  %16;\n\t"
        "addc.cc.u32 %2, %10, %17;\n\t"
        "addc.cc.u32 %3, %11, %18;\n\t"
        "addc.cc.u32 %4, %12, %19;\n\t"
        "addc.cc.u32 %5, %13, %20;\n\t"
        "addc.cc.u32 %6, %14, %21;\n\t"
        "addc.u32    %7, 0,   0;\n\t"
        "add.cc.u32  %0, %0,  %22;\n\t"
        "addc.cc.u32 %1, %1,  0;\n\t"
        "addc.cc.u32 %2, %2,  0;\n\t"
        "addc.cc.u32 %3, %3,  0;\n\t"
        "addc.cc.u32 %4, %4,  0;\n\t"
        "addc.cc.u32 %5, %5,  0;\n\t"
        "addc.cc.u32 %6, %6,  0;\n\t"
        "addc.u32    %7, %7,  0;\n\t"
        : "=&r"(l0), "=&r"(l1), "=&r"(l2), "=&r"(l3), "=&r"(l4), "=&r"(l5), "=&r"(l6), "=&r"(c_l)
        : "r"(u0), "r"(u1), "r"(u2), "r"(u3), "r"(u4), "r"(u5), "r"(u6),
          "r"(v7), "r"(v8), "r"(v9), "r"(v10), "r"(v11), "r"(v12), "r"(v13),
          "r"(c_init_l)
    );
    // High = u[7..13] + v[0..6] + v[7..13] + u2_c + 2*v2_c + c_l
    u32 h0, h1, h2, h3, h4, h5, h6, c_h;
    u32 c_init_h = u2_c + (v2_c << 1) + c_l;
    asm(
        "add.cc.u32  %0, %8,  %15;\n\t"
        "addc.cc.u32 %1, %9,  %16;\n\t"
        "addc.cc.u32 %2, %10, %17;\n\t"
        "addc.cc.u32 %3, %11, %18;\n\t"
        "addc.cc.u32 %4, %12, %19;\n\t"
        "addc.cc.u32 %5, %13, %20;\n\t"
        "addc.cc.u32 %6, %14, %21;\n\t"
        "addc.u32    %7, 0,   0;\n\t"
        : "=&r"(h0), "=&r"(h1), "=&r"(h2), "=&r"(h3), "=&r"(h4), "=&r"(h5), "=&r"(h6), "=&r"(c_h)
        : "r"(u7), "r"(u8), "r"(u9), "r"(u10), "r"(u11), "r"(u12), "r"(u13),
          "r"(v0), "r"(v1), "r"(v2), "r"(v3), "r"(v4), "r"(v5), "r"(v6)
    );
    asm(
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, %9;\n\t"
        "addc.cc.u32 %2, %2, %10;\n\t"
        "addc.cc.u32 %3, %3, %11;\n\t"
        "addc.cc.u32 %4, %4, %12;\n\t"
        "addc.cc.u32 %5, %5, %13;\n\t"
        "addc.cc.u32 %6, %6, %14;\n\t"
        "addc.u32    %7, %7, 0;\n\t"
        "add.cc.u32  %0, %0, %15;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"
        "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.cc.u32 %6, %6, 0;\n\t"
        "addc.u32    %7, %7, 0;\n\t"
        : "+&r"(h0), "+&r"(h1), "+&r"(h2), "+&r"(h3), "+&r"(h4), "+&r"(h5), "+&r"(h6), "+&r"(c_h)
        : "r"(v7), "r"(v8), "r"(v9), "r"(v10), "r"(v11), "r"(v12), "r"(v13), "r"(c_init_h)
    );
    // Fold c_h * (phi + 1), then second carry-free fold c_f * (phi + 1)
    u32 c_f;
    asm(
        "add.cc.u32  %0,  %0,  %15;\n\t"
        "addc.cc.u32 %1,  %1,  0;\n\t"
        "addc.cc.u32 %2,  %2,  0;\n\t"
        "addc.cc.u32 %3,  %3,  0;\n\t"
        "addc.cc.u32 %4,  %4,  0;\n\t"
        "addc.cc.u32 %5,  %5,  0;\n\t"
        "addc.cc.u32 %6,  %6,  0;\n\t"
        "addc.cc.u32 %7,  %7,  %15;\n\t"
        "addc.cc.u32 %8,  %8,  0;\n\t"
        "addc.cc.u32 %9,  %9,  0;\n\t"
        "addc.cc.u32 %10, %10, 0;\n\t"
        "addc.cc.u32 %11, %11, 0;\n\t"
        "addc.cc.u32 %12, %12, 0;\n\t"
        "addc.cc.u32 %13, %13, 0;\n\t"
        "addc.u32    %14, 0,   0;\n\t"
        : "+&r"(l0), "+&r"(l1), "+&r"(l2), "+&r"(l3), "+&r"(l4), "+&r"(l5), "+&r"(l6),
          "+&r"(h0), "+&r"(h1), "+&r"(h2), "+&r"(h3), "+&r"(h4), "+&r"(h5), "+&r"(h6), "=&r"(c_f)
        : "r"(c_h)
    );
    return fe_ed448_fold_ct_(l0, l1, l2, l3, l4, l5, l6, h0, h1, h2, h3, h4, h5, h6, c_f);
}

__device__ __forceinline__ fe448 fe_ed448_mul_karatsuba(fe448 a, fe448 b) {
    fe448_half a0{a.v0, a.v1, a.v2, a.v3, a.v4, a.v5, a.v6};
    fe448_half a1{a.v7, a.v8, a.v9, a.v10, a.v11, a.v12, a.v13};
    fe448_half b0{b.v0, b.v1, b.v2, b.v3, b.v4, b.v5, b.v6};
    fe448_half b1{b.v7, b.v8, b.v9, b.v10, b.v11, b.v12, b.v13};

    u32 p0_0, p0_1, p0_2, p0_3, p0_4, p0_5, p0_6, p0_7, p0_8, p0_9, p0_10, p0_11, p0_12, p0_13;
    u32 p1_0, p1_1, p1_2, p1_3, p1_4, p1_5, p1_6, p1_7, p1_8, p1_9, p1_10, p1_11, p1_12, p1_13;
    mul7x7_ptx_(a0, b0, p0_0, p0_1, p0_2, p0_3, p0_4, p0_5, p0_6, p0_7, p0_8, p0_9, p0_10, p0_11, p0_12, p0_13);
    mul7x7_ptx_(a1, b1, p1_0, p1_1, p1_2, p1_3, p1_4, p1_5, p1_6, p1_7, p1_8, p1_9, p1_10, p1_11, p1_12, p1_13);

    fe448_half sa, sb;
    u32 ca, cb;
    asm(
        "add.cc.u32  %0, %8,  %15;\n\t"
        "addc.cc.u32 %1, %9,  %16;\n\t"
        "addc.cc.u32 %2, %10, %17;\n\t"
        "addc.cc.u32 %3, %11, %18;\n\t"
        "addc.cc.u32 %4, %12, %19;\n\t"
        "addc.cc.u32 %5, %13, %20;\n\t"
        "addc.cc.u32 %6, %14, %21;\n\t"
        "addc.u32    %7, 0,   0;\n\t"
        : "=&r"(sa.v0), "=&r"(sa.v1), "=&r"(sa.v2), "=&r"(sa.v3), "=&r"(sa.v4), "=&r"(sa.v5), "=&r"(sa.v6), "=&r"(ca)
        : "r"(a0.v0), "r"(a0.v1), "r"(a0.v2), "r"(a0.v3), "r"(a0.v4), "r"(a0.v5), "r"(a0.v6),
          "r"(a1.v0), "r"(a1.v1), "r"(a1.v2), "r"(a1.v3), "r"(a1.v4), "r"(a1.v5), "r"(a1.v6)
    );
    asm(
        "add.cc.u32  %0, %8,  %15;\n\t"
        "addc.cc.u32 %1, %9,  %16;\n\t"
        "addc.cc.u32 %2, %10, %17;\n\t"
        "addc.cc.u32 %3, %11, %18;\n\t"
        "addc.cc.u32 %4, %12, %19;\n\t"
        "addc.cc.u32 %5, %13, %20;\n\t"
        "addc.cc.u32 %6, %14, %21;\n\t"
        "addc.u32    %7, 0,   0;\n\t"
        : "=&r"(sb.v0), "=&r"(sb.v1), "=&r"(sb.v2), "=&r"(sb.v3), "=&r"(sb.v4), "=&r"(sb.v5), "=&r"(sb.v6), "=&r"(cb)
        : "r"(b0.v0), "r"(b0.v1), "r"(b0.v2), "r"(b0.v3), "r"(b0.v4), "r"(b0.v5), "r"(b0.v6),
          "r"(b1.v0), "r"(b1.v1), "r"(b1.v2), "r"(b1.v3), "r"(b1.v4), "r"(b1.v5), "r"(b1.v6)
    );

    u32 p2_0, p2_1, p2_2, p2_3, p2_4, p2_5, p2_6, p2_7, p2_8, p2_9, p2_10, p2_11, p2_12, p2_13;
    mul7x7_ptx_(sa, sb, p2_0, p2_1, p2_2, p2_3, p2_4, p2_5, p2_6, p2_7, p2_8, p2_9, p2_10, p2_11, p2_12, p2_13);

    u32 ma = 0u - ca, mb = 0u - cb;
    u32 p2_top = ca & cb;
    asm(
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, %9;\n\t"
        "addc.cc.u32 %2, %2, %10;\n\t"
        "addc.cc.u32 %3, %3, %11;\n\t"
        "addc.cc.u32 %4, %4, %12;\n\t"
        "addc.cc.u32 %5, %5, %13;\n\t"
        "addc.cc.u32 %6, %6, %14;\n\t"
        "addc.u32    %7, %7, 0;\n\t"
        : "+&r"(p2_7), "+&r"(p2_8), "+&r"(p2_9), "+&r"(p2_10), "+&r"(p2_11), "+&r"(p2_12), "+&r"(p2_13), "+&r"(p2_top)
        : "r"(sb.v0 & ma), "r"(sb.v1 & ma), "r"(sb.v2 & ma), "r"(sb.v3 & ma),
          "r"(sb.v4 & ma), "r"(sb.v5 & ma), "r"(sb.v6 & ma)
    );
    asm(
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, %9;\n\t"
        "addc.cc.u32 %2, %2, %10;\n\t"
        "addc.cc.u32 %3, %3, %11;\n\t"
        "addc.cc.u32 %4, %4, %12;\n\t"
        "addc.cc.u32 %5, %5, %13;\n\t"
        "addc.cc.u32 %6, %6, %14;\n\t"
        "addc.u32    %7, %7, 0;\n\t"
        : "+&r"(p2_7), "+&r"(p2_8), "+&r"(p2_9), "+&r"(p2_10), "+&r"(p2_11), "+&r"(p2_12), "+&r"(p2_13), "+&r"(p2_top)
        : "r"(sa.v0 & mb), "r"(sa.v1 & mb), "r"(sa.v2 & mb), "r"(sa.v3 & mb),
          "r"(sa.v4 & mb), "r"(sa.v5 & mb), "r"(sa.v6 & mb)
    );

    // u = p0 + p1 (overwrite p1 with u)
    u32 u_mid, u2_c;
    asm(
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, %9;\n\t"
        "addc.cc.u32 %2, %2, %10;\n\t"
        "addc.cc.u32 %3, %3, %11;\n\t"
        "addc.cc.u32 %4, %4, %12;\n\t"
        "addc.cc.u32 %5, %5, %13;\n\t"
        "addc.cc.u32 %6, %6, %14;\n\t"
        "addc.u32    %7, 0,  0;\n\t"
        : "+&r"(p1_0), "+&r"(p1_1), "+&r"(p1_2), "+&r"(p1_3), "+&r"(p1_4), "+&r"(p1_5), "+&r"(p1_6), "=&r"(u_mid)
        : "r"(p0_0), "r"(p0_1), "r"(p0_2), "r"(p0_3), "r"(p0_4), "r"(p0_5), "r"(p0_6)
    );
    asm(
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, %9;\n\t"
        "addc.cc.u32 %2, %2, %10;\n\t"
        "addc.cc.u32 %3, %3, %11;\n\t"
        "addc.cc.u32 %4, %4, %12;\n\t"
        "addc.cc.u32 %5, %5, %13;\n\t"
        "addc.cc.u32 %6, %6, %14;\n\t"
        "addc.u32    %7, 0,  0;\n\t"
        "add.cc.u32  %0, %0, %15;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"
        "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.cc.u32 %6, %6, 0;\n\t"
        "addc.u32    %7, %7, 0;\n\t"
        : "+&r"(p1_7), "+&r"(p1_8), "+&r"(p1_9), "+&r"(p1_10), "+&r"(p1_11), "+&r"(p1_12), "+&r"(p1_13), "=&r"(u2_c)
        : "r"(p0_7), "r"(p0_8), "r"(p0_9), "r"(p0_10), "r"(p0_11), "r"(p0_12), "r"(p0_13), "r"(u_mid)
    );

    // v = p2 - p0 (overwrite p2 with v; guaranteed v >= 0)
    u32 bw_mid, bw_hi;
    asm(
        "sub.cc.u32  %0, %0, %8;\n\t"
        "subc.cc.u32 %1, %1, %9;\n\t"
        "subc.cc.u32 %2, %2, %10;\n\t"
        "subc.cc.u32 %3, %3, %11;\n\t"
        "subc.cc.u32 %4, %4, %12;\n\t"
        "subc.cc.u32 %5, %5, %13;\n\t"
        "subc.cc.u32 %6, %6, %14;\n\t"
        "subc.u32    %7, 0,  0;\n\t"
        : "+&r"(p2_0), "+&r"(p2_1), "+&r"(p2_2), "+&r"(p2_3), "+&r"(p2_4), "+&r"(p2_5), "+&r"(p2_6), "=&r"(bw_mid)
        : "r"(p0_0), "r"(p0_1), "r"(p0_2), "r"(p0_3), "r"(p0_4), "r"(p0_5), "r"(p0_6)
    );
    u32 bw_bit = bw_mid & 1u;
    asm(
        "sub.cc.u32  %0, %0, %8;\n\t"
        "subc.cc.u32 %1, %1, %9;\n\t"
        "subc.cc.u32 %2, %2, %10;\n\t"
        "subc.cc.u32 %3, %3, %11;\n\t"
        "subc.cc.u32 %4, %4, %12;\n\t"
        "subc.cc.u32 %5, %5, %13;\n\t"
        "subc.cc.u32 %6, %6, %14;\n\t"
        "subc.u32    %7, 0,  0;\n\t"
        "sub.cc.u32  %0, %0, %15;\n\t"
        "subc.cc.u32 %1, %1, 0;\n\t"
        "subc.cc.u32 %2, %2, 0;\n\t"
        "subc.cc.u32 %3, %3, 0;\n\t"
        "subc.cc.u32 %4, %4, 0;\n\t"
        "subc.cc.u32 %5, %5, 0;\n\t"
        "subc.cc.u32 %6, %6, 0;\n\t"
        "subc.u32    %7, %7, 0;\n\t"
        : "+&r"(p2_7), "+&r"(p2_8), "+&r"(p2_9), "+&r"(p2_10), "+&r"(p2_11), "+&r"(p2_12), "+&r"(p2_13), "=&r"(bw_hi)
        : "r"(p0_7), "r"(p0_8), "r"(p0_9), "r"(p0_10), "r"(p0_11), "r"(p0_12), "r"(p0_13), "r"(bw_bit)
    );
    u32 v2_c = p2_top - ((bw_hi != 0u) ? 1u : 0u);
    return fe_ed448_golden_fold_uv_(
        p1_0, p1_1, p1_2, p1_3, p1_4, p1_5, p1_6, p1_7, p1_8, p1_9, p1_10, p1_11, p1_12, p1_13, u2_c,
        p2_0, p2_1, p2_2, p2_3, p2_4, p2_5, p2_6, p2_7, p2_8, p2_9, p2_10, p2_11, p2_12, p2_13, v2_c);
}

// 1T Golden-Ratio Karatsuba squaring (3 * 28 = 84 products vs 105!)
__device__ __forceinline__ fe448 fe_ed448_sqr_karatsuba(fe448 a) {
    fe448_half a0{a.v0, a.v1, a.v2, a.v3, a.v4, a.v5, a.v6};
    fe448_half a1{a.v7, a.v8, a.v9, a.v10, a.v11, a.v12, a.v13};

    u32 p0_0, p0_1, p0_2, p0_3, p0_4, p0_5, p0_6, p0_7, p0_8, p0_9, p0_10, p0_11, p0_12, p0_13;
    u32 p1_0, p1_1, p1_2, p1_3, p1_4, p1_5, p1_6, p1_7, p1_8, p1_9, p1_10, p1_11, p1_12, p1_13;
    sqr7x7_ptx_(a0, p0_0, p0_1, p0_2, p0_3, p0_4, p0_5, p0_6, p0_7, p0_8, p0_9, p0_10, p0_11, p0_12, p0_13);
    sqr7x7_ptx_(a1, p1_0, p1_1, p1_2, p1_3, p1_4, p1_5, p1_6, p1_7, p1_8, p1_9, p1_10, p1_11, p1_12, p1_13);

    fe448_half sa;
    u32 ca;
    asm(
        "add.cc.u32  %0, %8,  %15;\n\t"
        "addc.cc.u32 %1, %9,  %16;\n\t"
        "addc.cc.u32 %2, %10, %17;\n\t"
        "addc.cc.u32 %3, %11, %18;\n\t"
        "addc.cc.u32 %4, %12, %19;\n\t"
        "addc.cc.u32 %5, %13, %20;\n\t"
        "addc.cc.u32 %6, %14, %21;\n\t"
        "addc.u32    %7, 0,   0;\n\t"
        : "=&r"(sa.v0), "=&r"(sa.v1), "=&r"(sa.v2), "=&r"(sa.v3), "=&r"(sa.v4), "=&r"(sa.v5), "=&r"(sa.v6), "=&r"(ca)
        : "r"(a0.v0), "r"(a0.v1), "r"(a0.v2), "r"(a0.v3), "r"(a0.v4), "r"(a0.v5), "r"(a0.v6),
          "r"(a1.v0), "r"(a1.v1), "r"(a1.v2), "r"(a1.v3), "r"(a1.v4), "r"(a1.v5), "r"(a1.v6)
    );

    u32 p2_0, p2_1, p2_2, p2_3, p2_4, p2_5, p2_6, p2_7, p2_8, p2_9, p2_10, p2_11, p2_12, p2_13;
    sqr7x7_ptx_(sa, p2_0, p2_1, p2_2, p2_3, p2_4, p2_5, p2_6, p2_7, p2_8, p2_9, p2_10, p2_11, p2_12, p2_13);

    u32 ma = 0u - ca;
    u32 p2_top = ca;
    // Add 2 * ca * sa into p2[7..13]
    for (int rep = 0; rep < 2; ++rep) {
        asm(
            "add.cc.u32  %0, %0, %8;\n\t"
            "addc.cc.u32 %1, %1, %9;\n\t"
            "addc.cc.u32 %2, %2, %10;\n\t"
            "addc.cc.u32 %3, %3, %11;\n\t"
            "addc.cc.u32 %4, %4, %12;\n\t"
            "addc.cc.u32 %5, %5, %13;\n\t"
            "addc.cc.u32 %6, %6, %14;\n\t"
            "addc.u32    %7, %7, 0;\n\t"
            : "+&r"(p2_7), "+&r"(p2_8), "+&r"(p2_9), "+&r"(p2_10), "+&r"(p2_11), "+&r"(p2_12), "+&r"(p2_13), "+&r"(p2_top)
            : "r"(sa.v0 & ma), "r"(sa.v1 & ma), "r"(sa.v2 & ma), "r"(sa.v3 & ma),
              "r"(sa.v4 & ma), "r"(sa.v5 & ma), "r"(sa.v6 & ma)
        );
    }

    u32 u_mid, u2_c;
    asm(
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, %9;\n\t"
        "addc.cc.u32 %2, %2, %10;\n\t"
        "addc.cc.u32 %3, %3, %11;\n\t"
        "addc.cc.u32 %4, %4, %12;\n\t"
        "addc.cc.u32 %5, %5, %13;\n\t"
        "addc.cc.u32 %6, %6, %14;\n\t"
        "addc.u32    %7, 0,  0;\n\t"
        : "+&r"(p1_0), "+&r"(p1_1), "+&r"(p1_2), "+&r"(p1_3), "+&r"(p1_4), "+&r"(p1_5), "+&r"(p1_6), "=&r"(u_mid)
        : "r"(p0_0), "r"(p0_1), "r"(p0_2), "r"(p0_3), "r"(p0_4), "r"(p0_5), "r"(p0_6)
    );
    asm(
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, %9;\n\t"
        "addc.cc.u32 %2, %2, %10;\n\t"
        "addc.cc.u32 %3, %3, %11;\n\t"
        "addc.cc.u32 %4, %4, %12;\n\t"
        "addc.cc.u32 %5, %5, %13;\n\t"
        "addc.cc.u32 %6, %6, %14;\n\t"
        "addc.u32    %7, 0,  0;\n\t"
        "add.cc.u32  %0, %0, %15;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"
        "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.cc.u32 %6, %6, 0;\n\t"
        "addc.u32    %7, %7, 0;\n\t"
        : "+&r"(p1_7), "+&r"(p1_8), "+&r"(p1_9), "+&r"(p1_10), "+&r"(p1_11), "+&r"(p1_12), "+&r"(p1_13), "=&r"(u2_c)
        : "r"(p0_7), "r"(p0_8), "r"(p0_9), "r"(p0_10), "r"(p0_11), "r"(p0_12), "r"(p0_13), "r"(u_mid)
    );

    u32 bw_mid, bw_hi;
    asm(
        "sub.cc.u32  %0, %0, %8;\n\t"
        "subc.cc.u32 %1, %1, %9;\n\t"
        "subc.cc.u32 %2, %2, %10;\n\t"
        "subc.cc.u32 %3, %3, %11;\n\t"
        "subc.cc.u32 %4, %4, %12;\n\t"
        "subc.cc.u32 %5, %5, %13;\n\t"
        "subc.cc.u32 %6, %6, %14;\n\t"
        "subc.u32    %7, 0,  0;\n\t"
        : "+&r"(p2_0), "+&r"(p2_1), "+&r"(p2_2), "+&r"(p2_3), "+&r"(p2_4), "+&r"(p2_5), "+&r"(p2_6), "=&r"(bw_mid)
        : "r"(p0_0), "r"(p0_1), "r"(p0_2), "r"(p0_3), "r"(p0_4), "r"(p0_5), "r"(p0_6)
    );
    u32 bw_bit = bw_mid & 1u;
    asm(
        "sub.cc.u32  %0, %0, %8;\n\t"
        "subc.cc.u32 %1, %1, %9;\n\t"
        "subc.cc.u32 %2, %2, %10;\n\t"
        "subc.cc.u32 %3, %3, %11;\n\t"
        "subc.cc.u32 %4, %4, %12;\n\t"
        "subc.cc.u32 %5, %5, %13;\n\t"
        "subc.cc.u32 %6, %6, %14;\n\t"
        "subc.u32    %7, 0,  0;\n\t"
        "sub.cc.u32  %0, %0, %15;\n\t"
        "subc.cc.u32 %1, %1, 0;\n\t"
        "subc.cc.u32 %2, %2, 0;\n\t"
        "subc.cc.u32 %3, %3, 0;\n\t"
        "subc.cc.u32 %4, %4, 0;\n\t"
        "subc.cc.u32 %5, %5, 0;\n\t"
        "subc.cc.u32 %6, %6, 0;\n\t"
        "subc.u32    %7, %7, 0;\n\t"
        : "+&r"(p2_7), "+&r"(p2_8), "+&r"(p2_9), "+&r"(p2_10), "+&r"(p2_11), "+&r"(p2_12), "+&r"(p2_13), "=&r"(bw_hi)
        : "r"(p0_7), "r"(p0_8), "r"(p0_9), "r"(p0_10), "r"(p0_11), "r"(p0_12), "r"(p0_13), "r"(bw_bit)
    );
    u32 v2_c = p2_top - ((bw_hi != 0u) ? 1u : 0u);
    return fe_ed448_golden_fold_uv_(
        p1_0, p1_1, p1_2, p1_3, p1_4, p1_5, p1_6, p1_7, p1_8, p1_9, p1_10, p1_11, p1_12, p1_13, u2_c,
        p2_0, p2_1, p2_2, p2_3, p2_4, p2_5, p2_6, p2_7, p2_8, p2_9, p2_10, p2_11, p2_12, p2_13, v2_c);
}

__device__ __forceinline__ fe448 fe_ed448_sqr_n_karatsuba(fe448 a, int n) {
    #pragma unroll 1
    for (int i = 0; i < n; ++i) a = fe_ed448_sqr_karatsuba(a);
    return a;
}

__device__ __forceinline__ fe448 fe_ed448_inv_karatsuba(fe448 a) {
    fe448 x2   = fe_ed448_mul_karatsuba(fe_ed448_sqr_karatsuba(a), a);
    fe448 x3   = fe_ed448_mul_karatsuba(fe_ed448_sqr_karatsuba(x2), a);
    fe448 t    = fe_ed448_mul_karatsuba(fe_ed448_sqr_n_karatsuba(x3, 3), x3);
    fe448 x9   = fe_ed448_mul_karatsuba(fe_ed448_sqr_n_karatsuba(t, 3), x3);
    t          = fe_ed448_mul_karatsuba(fe_ed448_sqr_n_karatsuba(x9, 9), x9);
    t          = fe_ed448_mul_karatsuba(fe_ed448_sqr_n_karatsuba(t, 18), t);
    fe448 x37  = fe_ed448_mul_karatsuba(fe_ed448_sqr_karatsuba(t), a);
    t          = fe_ed448_mul_karatsuba(fe_ed448_sqr_n_karatsuba(x37, 37), x37);
    t          = fe_ed448_mul_karatsuba(fe_ed448_sqr_n_karatsuba(t, 37), x37);
    fe448 x222 = fe_ed448_mul_karatsuba(fe_ed448_sqr_n_karatsuba(t, 111), t);
    t          = fe_ed448_mul_karatsuba(fe_ed448_sqr_karatsuba(x222), a);
    t          = fe_ed448_mul_karatsuba(fe_ed448_sqr_n_karatsuba(t, 223), x222);
    t          = fe_ed448_mul_karatsuba(fe_ed448_sqr_n_karatsuba(t, 2), a);
    return t;
}

// 1T Golden Solinas control (196 mul / 105 sqr + Golden Solinas fold)
__device__ __forceinline__ fe448 fe_ed448_solinas_red896(u32 t[28]) {
    u32 l0 = t[0], l1 = t[1], l2 = t[2], l3 = t[3], l4 = t[4], l5 = t[5], l6 = t[6];
    u32 h0 = t[7], h1 = t[8], h2 = t[9], h3 = t[10], h4 = t[11], h5 = t[12], h6 = t[13];
    u32 c_l = 0u, c_h = 0u;
    asm(
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, %9;\n\t"
        "addc.cc.u32 %2, %2, %10;\n\t"
        "addc.cc.u32 %3, %3, %11;\n\t"
        "addc.cc.u32 %4, %4, %12;\n\t"
        "addc.cc.u32 %5, %5, %13;\n\t"
        "addc.cc.u32 %6, %6, %14;\n\t"
        "addc.u32    %7, %7, 0;\n\t"
        "add.cc.u32  %0, %0, %15;\n\t"
        "addc.cc.u32 %1, %1, %16;\n\t"
        "addc.cc.u32 %2, %2, %17;\n\t"
        "addc.cc.u32 %3, %3, %18;\n\t"
        "addc.cc.u32 %4, %4, %19;\n\t"
        "addc.cc.u32 %5, %5, %20;\n\t"
        "addc.cc.u32 %6, %6, %21;\n\t"
        "addc.u32    %7, %7, 0;\n\t"
        : "+&r"(l0), "+&r"(l1), "+&r"(l2), "+&r"(l3), "+&r"(l4), "+&r"(l5), "+&r"(l6), "+&r"(c_l)
        : "r"(t[14]), "r"(t[15]), "r"(t[16]), "r"(t[17]), "r"(t[18]), "r"(t[19]), "r"(t[20]),
          "r"(t[21]), "r"(t[22]), "r"(t[23]), "r"(t[24]), "r"(t[25]), "r"(t[26]), "r"(t[27])
    );
    asm(
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, %9;\n\t"
        "addc.cc.u32 %2, %2, %10;\n\t"
        "addc.cc.u32 %3, %3, %11;\n\t"
        "addc.cc.u32 %4, %4, %12;\n\t"
        "addc.cc.u32 %5, %5, %13;\n\t"
        "addc.cc.u32 %6, %6, %14;\n\t"
        "addc.u32    %7, %7, 0;\n\t"
        "add.cc.u32  %0, %0, %15;\n\t"
        "addc.cc.u32 %1, %1, %16;\n\t"
        "addc.cc.u32 %2, %2, %17;\n\t"
        "addc.cc.u32 %3, %3, %18;\n\t"
        "addc.cc.u32 %4, %4, %19;\n\t"
        "addc.cc.u32 %5, %5, %20;\n\t"
        "addc.cc.u32 %6, %6, %21;\n\t"
        "addc.u32    %7, %7, 0;\n\t"
        "add.cc.u32  %0, %0, %15;\n\t"
        "addc.cc.u32 %1, %1, %16;\n\t"
        "addc.cc.u32 %2, %2, %17;\n\t"
        "addc.cc.u32 %3, %3, %18;\n\t"
        "addc.cc.u32 %4, %4, %19;\n\t"
        "addc.cc.u32 %5, %5, %20;\n\t"
        "addc.cc.u32 %6, %6, %21;\n\t"
        "addc.u32    %7, %7, 0;\n\t"
        "add.cc.u32  %0, %0, %22;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"
        "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.cc.u32 %6, %6, 0;\n\t"
        "addc.u32    %7, %7, 0;\n\t"
        : "+&r"(h0), "+&r"(h1), "+&r"(h2), "+&r"(h3), "+&r"(h4), "+&r"(h5), "+&r"(h6), "+&r"(c_h)
        : "r"(t[14]), "r"(t[15]), "r"(t[16]), "r"(t[17]), "r"(t[18]), "r"(t[19]), "r"(t[20]),
          "r"(t[21]), "r"(t[22]), "r"(t[23]), "r"(t[24]), "r"(t[25]), "r"(t[26]), "r"(t[27]),
          "r"(c_l)
    );
    u32 c_f;
    asm(
        "add.cc.u32  %0,  %0,  %15;\n\t"
        "addc.cc.u32 %1,  %1,  0;\n\t"
        "addc.cc.u32 %2,  %2,  0;\n\t"
        "addc.cc.u32 %3,  %3,  0;\n\t"
        "addc.cc.u32 %4,  %4,  0;\n\t"
        "addc.cc.u32 %5,  %5,  0;\n\t"
        "addc.cc.u32 %6,  %6,  0;\n\t"
        "addc.cc.u32 %7,  %7,  %15;\n\t"
        "addc.cc.u32 %8,  %8,  0;\n\t"
        "addc.cc.u32 %9,  %9,  0;\n\t"
        "addc.cc.u32 %10, %10, 0;\n\t"
        "addc.cc.u32 %11, %11, 0;\n\t"
        "addc.cc.u32 %12, %12, 0;\n\t"
        "addc.cc.u32 %13, %13, 0;\n\t"
        "addc.u32    %14, 0,   0;\n\t"
        : "+&r"(l0), "+&r"(l1), "+&r"(l2), "+&r"(l3), "+&r"(l4), "+&r"(l5), "+&r"(l6),
          "+&r"(h0), "+&r"(h1), "+&r"(h2), "+&r"(h3), "+&r"(h4), "+&r"(h5), "+&r"(h6), "=&r"(c_f)
        : "r"(c_h)
    );
    return fe_ed448_fold_ct_(l0, l1, l2, l3, l4, l5, l6, h0, h1, h2, h3, h4, h5, h6, c_f);
}

__device__ __forceinline__ fe448 fe_ed448_mul_solinas(fe448 a, fe448 b) {
    u32 t[28];
    fe_ed448_mul896_ptx(a, b, t);
    return fe_ed448_solinas_red896(t);
}

__device__ __forceinline__ fe448 fe_ed448_sqr_solinas(fe448 a) {
    u32 t[28];
    fe_ed448_sqr896_ptx(a, t);
    return fe_ed448_solinas_red896(t);
}

// ============================================================================
// P5-2T 2-Thread Sub-Warp Ed448 Primitives (7 + 7 limbs = exact 1:1 with phi!)
// ============================================================================

__device__ __forceinline__ fe448_half fe_ed448_2t_csub_p(fe448_half a, u32 hi) {
    u32 p0 = hi ? 0xFFFFFFFEu : 0xFFFFFFFFu;
    u32 t0, t1, t2, t3, t4, t5, t6, bw_loc;
    asm(
        "sub.cc.u32  %0, %8,  %15;\n\t"
        "subc.cc.u32 %1, %9,  0xFFFFFFFF;\n\t"
        "subc.cc.u32 %2, %10, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %3, %11, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %4, %12, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %5, %13, 0xFFFFFFFF;\n\t"
        "subc.cc.u32 %6, %14, 0xFFFFFFFF;\n\t"
        "subc.u32    %7, 0,   0;\n\t"
        : "=&r"(t0), "=&r"(t1), "=&r"(t2), "=&r"(t3), "=&r"(t4), "=&r"(t5), "=&r"(t6), "=&r"(bw_loc)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3), "r"(a.v4), "r"(a.v5), "r"(a.v6), "r"(p0)
    );
    u32 bw_lo = __shfl_xor_sync(0xFFFFFFFFu, bw_loc & 1u, 1);
    u32 bw_in = hi ? bw_lo : 0u;
    u32 bw_prop;
    asm(
        "sub.cc.u32  %0, %0, %8;\n\t"
        "subc.cc.u32 %1, %1, 0;\n\t"
        "subc.cc.u32 %2, %2, 0;\n\t"
        "subc.cc.u32 %3, %3, 0;\n\t"
        "subc.cc.u32 %4, %4, 0;\n\t"
        "subc.cc.u32 %5, %5, 0;\n\t"
        "subc.cc.u32 %6, %6, 0;\n\t"
        "subc.u32    %7, 0,  0;\n\t"
        : "+&r"(t0), "+&r"(t1), "+&r"(t2), "+&r"(t3), "+&r"(t4), "+&r"(t5), "+&r"(t6), "=&r"(bw_prop)
        : "r"(bw_in)
    );
    u32 bw_hi = bw_loc | bw_prop;
    u32 bw_peer = __shfl_xor_sync(0xFFFFFFFFu, bw_hi, 1);
    u32 bw = hi ? bw_hi : bw_peer;
    return fe448_half{
        (a.v0 & bw) | (t0 & ~bw), (a.v1 & bw) | (t1 & ~bw),
        (a.v2 & bw) | (t2 & ~bw), (a.v3 & bw) | (t3 & ~bw),
        (a.v4 & bw) | (t4 & ~bw), (a.v5 & bw) | (t5 & ~bw),
        (a.v6 & bw) | (t6 & ~bw)
    };
}

// Helper: fold c_in * (phi + 1) across 2 threads (convergent!), returning carry c_out in hi=1
__device__ __forceinline__ fe448_half fe_ed448_2t_fold_once_(fe448_half a, u32 c_h, u32 hi, u32& c_out) {
    // Both threads add c_h into their half (hi=0 gets c_h; hi=1 gets c_h + carry_from_lo)
    u32 s0 = a.v0, s1 = a.v1, s2 = a.v2, s3 = a.v3, s4 = a.v4, s5 = a.v5, s6 = a.v6;
    u32 c_loc;
    asm(
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"
        "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.cc.u32 %6, %6, 0;\n\t"
        "addc.u32    %7, 0,  0;\n\t"
        : "+&r"(s0), "+&r"(s1), "+&r"(s2), "+&r"(s3), "+&r"(s4), "+&r"(s5), "+&r"(s6), "=&r"(c_loc)
        : "r"(c_h)
    );
    u32 c_lo = __shfl_xor_sync(0xFFFFFFFFu, c_loc, 1);
    u32 c_in = hi ? c_lo : 0u;
    u32 c_prop;
    asm(
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"
        "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.cc.u32 %6, %6, 0;\n\t"
        "addc.u32    %7, 0,  0;\n\t"
        : "+&r"(s0), "+&r"(s1), "+&r"(s2), "+&r"(s3), "+&r"(s4), "+&r"(s5), "+&r"(s6), "=&r"(c_prop)
        : "r"(c_in)
    );
    u32 c_top = c_loc + c_prop;
    u32 c_top_peer = __shfl_xor_sync(0xFFFFFFFFu, c_top, 1);
    c_out = hi ? c_top : c_top_peer;
    return fe448_half{s0, s1, s2, s3, s4, s5, s6};
}

__device__ __forceinline__ fe448_half fe_ed448_2t_add(fe448_half a, fe448_half b, u32 hi) {
    u32 s0, s1, s2, s3, s4, s5, s6, c_loc;
    asm(
        "add.cc.u32  %0, %8,  %15;\n\t"
        "addc.cc.u32 %1, %9,  %16;\n\t"
        "addc.cc.u32 %2, %10, %17;\n\t"
        "addc.cc.u32 %3, %11, %18;\n\t"
        "addc.cc.u32 %4, %12, %19;\n\t"
        "addc.cc.u32 %5, %13, %20;\n\t"
        "addc.cc.u32 %6, %14, %21;\n\t"
        "addc.u32    %7, 0,   0;\n\t"
        : "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3), "=&r"(s4), "=&r"(s5), "=&r"(s6), "=&r"(c_loc)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3), "r"(a.v4), "r"(a.v5), "r"(a.v6),
          "r"(b.v0), "r"(b.v1), "r"(b.v2), "r"(b.v3), "r"(b.v4), "r"(b.v5), "r"(b.v6)
    );
    u32 c_lo = __shfl_xor_sync(0xFFFFFFFFu, c_loc, 1);
    u32 c_in = hi ? c_lo : 0u;
    u32 c_prop;
    asm(
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"
        "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.cc.u32 %6, %6, 0;\n\t"
        "addc.u32    %7, 0,  0;\n\t"
        : "+&r"(s0), "+&r"(s1), "+&r"(s2), "+&r"(s3), "+&r"(s4), "+&r"(s5), "+&r"(s6), "=&r"(c_prop)
        : "r"(c_in)
    );
    u32 c_top = c_loc + c_prop;
    u32 c_top_peer = __shfl_xor_sync(0xFFFFFFFFu, c_top, 1);
    u32 c1 = hi ? c_top : c_top_peer;
    u32 c2 = 0u, dummy = 0u;
    fe448_half r = fe_ed448_2t_fold_once_(fe448_half{s0, s1, s2, s3, s4, s5, s6}, c1, hi, c2);
    return fe_ed448_2t_fold_once_(r, c2, hi, dummy);
}

__device__ __forceinline__ fe448_half fe_ed448_2t_sub_fold_once_(fe448_half a, u32 b_h, u32 hi, u32& b_out) {
    u32 d0 = a.v0, d1 = a.v1, d2 = a.v2, d3 = a.v3, d4 = a.v4, d5 = a.v5, d6 = a.v6;
    u32 bw_loc;
    asm(
        "sub.cc.u32  %0, %0, %8;\n\t"
        "subc.cc.u32 %1, %1, 0;\n\t"
        "subc.cc.u32 %2, %2, 0;\n\t"
        "subc.cc.u32 %3, %3, 0;\n\t"
        "subc.cc.u32 %4, %4, 0;\n\t"
        "subc.cc.u32 %5, %5, 0;\n\t"
        "subc.cc.u32 %6, %6, 0;\n\t"
        "subc.u32    %7, 0,  0;\n\t"
        : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3), "+&r"(d4), "+&r"(d5), "+&r"(d6), "=&r"(bw_loc)
        : "r"(b_h)
    );
    u32 bw_lo = __shfl_xor_sync(0xFFFFFFFFu, bw_loc & 1u, 1);
    u32 bw_in = hi ? bw_lo : 0u;
    u32 bw_prop;
    asm(
        "sub.cc.u32  %0, %0, %8;\n\t"
        "subc.cc.u32 %1, %1, 0;\n\t"
        "subc.cc.u32 %2, %2, 0;\n\t"
        "subc.cc.u32 %3, %3, 0;\n\t"
        "subc.cc.u32 %4, %4, 0;\n\t"
        "subc.cc.u32 %5, %5, 0;\n\t"
        "subc.cc.u32 %6, %6, 0;\n\t"
        "subc.u32    %7, 0,  0;\n\t"
        : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3), "+&r"(d4), "+&r"(d5), "+&r"(d6), "=&r"(bw_prop)
        : "r"(bw_in)
    );
    u32 bw_top = (bw_loc | bw_prop) & 1u;
    u32 bw_peer = __shfl_xor_sync(0xFFFFFFFFu, bw_top, 1);
    b_out = hi ? bw_top : bw_peer;
    return fe448_half{d0, d1, d2, d3, d4, d5, d6};
}

__device__ __forceinline__ fe448_half fe_ed448_2t_sub(fe448_half a, fe448_half b, u32 hi) {
    u32 d0, d1, d2, d3, d4, d5, d6, bw_loc;
    asm(
        "sub.cc.u32  %0, %8,  %15;\n\t"
        "subc.cc.u32 %1, %9,  %16;\n\t"
        "subc.cc.u32 %2, %10, %17;\n\t"
        "subc.cc.u32 %3, %11, %18;\n\t"
        "subc.cc.u32 %4, %12, %19;\n\t"
        "subc.cc.u32 %5, %13, %20;\n\t"
        "subc.cc.u32 %6, %14, %21;\n\t"
        "subc.u32    %7, 0,   0;\n\t"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3), "=&r"(d4), "=&r"(d5), "=&r"(d6), "=&r"(bw_loc)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3), "r"(a.v4), "r"(a.v5), "r"(a.v6),
          "r"(b.v0), "r"(b.v1), "r"(b.v2), "r"(b.v3), "r"(b.v4), "r"(b.v5), "r"(b.v6)
    );
    u32 bw_lo = __shfl_xor_sync(0xFFFFFFFFu, bw_loc & 1u, 1);
    u32 bw_in = hi ? bw_lo : 0u;
    u32 bw_prop;
    asm(
        "sub.cc.u32  %0, %0, %8;\n\t"
        "subc.cc.u32 %1, %1, 0;\n\t"
        "subc.cc.u32 %2, %2, 0;\n\t"
        "subc.cc.u32 %3, %3, 0;\n\t"
        "subc.cc.u32 %4, %4, 0;\n\t"
        "subc.cc.u32 %5, %5, 0;\n\t"
        "subc.cc.u32 %6, %6, 0;\n\t"
        "subc.u32    %7, 0,  0;\n\t"
        : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3), "+&r"(d4), "+&r"(d5), "+&r"(d6), "=&r"(bw_prop)
        : "r"(bw_in)
    );
    u32 bw_top = (bw_loc | bw_prop) & 1u;
    u32 bw_peer = __shfl_xor_sync(0xFFFFFFFFu, bw_top, 1);
    u32 b1 = hi ? bw_top : bw_peer;
    u32 b2 = 0u, dummy = 0u;
    fe448_half r = fe_ed448_2t_sub_fold_once_(fe448_half{d0, d1, d2, d3, d4, d5, d6}, b1, hi, b2);
    return fe_ed448_2t_sub_fold_once_(r, b2, hi, dummy);
}

// ============================================================================
// Engine 3: P5-2T 2-Thread Parallel Golden-Ratio Karatsuba (7 + 7 limbs)
//   - mul: 49 + 28 = 77 warp-products (100% convergent multiply!)
//   - sqr: 28 + 17 = 45 warp-products (100% convergent 13-step cross + 4 diag!)
// ============================================================================

// Shared P5-2T Karatsuba finish given:
//   hi=0 holds p0[0..6] (in p_lo), p0[7..13] (already sent to hi=1), p2[0..6] (in v_own), u0 = (p0+p1)[0..6]
//   hi=1 holds p1[7..13], p0[7..13] (received), p2[7..13] (in v_own), p2_top, u1 = (p0+p1)[7..13], u2
__device__ __forceinline__ fe448_half fe_ed448_2t_kar_finish_(
        fe448_half u_own, u32 u2_hi,
        fe448_half p0_half, fe448_half p2_half, u32 p2_top_hi, u32 hi) {
    // v = p2 - p0 (100% convergent 7-limb sub across both threads; v >= 0 guaranteed)
    u32 v0, v1, v2, v3, v4, v5, v6, bw_loc;
    asm(
        "sub.cc.u32  %0, %8,  %15;\n\t"
        "subc.cc.u32 %1, %9,  %16;\n\t"
        "subc.cc.u32 %2, %10, %17;\n\t"
        "subc.cc.u32 %3, %11, %18;\n\t"
        "subc.cc.u32 %4, %12, %19;\n\t"
        "subc.cc.u32 %5, %13, %20;\n\t"
        "subc.cc.u32 %6, %14, %21;\n\t"
        "subc.u32    %7, 0,   0;\n\t"
        : "=&r"(v0), "=&r"(v1), "=&r"(v2), "=&r"(v3), "=&r"(v4), "=&r"(v5), "=&r"(v6), "=&r"(bw_loc)
        : "r"(p2_half.v0), "r"(p2_half.v1), "r"(p2_half.v2), "r"(p2_half.v3), "r"(p2_half.v4), "r"(p2_half.v5), "r"(p2_half.v6),
          "r"(p0_half.v0), "r"(p0_half.v1), "r"(p0_half.v2), "r"(p0_half.v3), "r"(p0_half.v4), "r"(p0_half.v5), "r"(p0_half.v6)
    );
    u32 bw_lo = __shfl_xor_sync(0xFFFFFFFFu, bw_loc & 1u, 1);
    u32 bw_in = hi ? bw_lo : 0u;
    u32 bw_prop;
    asm(
        "sub.cc.u32  %0, %0, %8;\n\t"
        "subc.cc.u32 %1, %1, 0;\n\t"
        "subc.cc.u32 %2, %2, 0;\n\t"
        "subc.cc.u32 %3, %3, 0;\n\t"
        "subc.cc.u32 %4, %4, 0;\n\t"
        "subc.cc.u32 %5, %5, 0;\n\t"
        "subc.cc.u32 %6, %6, 0;\n\t"
        "subc.u32    %7, 0,  0;\n\t"
        : "+&r"(v0), "+&r"(v1), "+&r"(v2), "+&r"(v3), "+&r"(v4), "+&r"(v5), "+&r"(v6), "=&r"(bw_prop)
        : "r"(bw_in)
    );
    u32 v2_hi = p2_top_hi - ((bw_loc | bw_prop) & 1u); // valid on hi==1

    // Exchange v0 <-> v1 (7 shuffles) and broadcast u2, v2 from hi=1 -> hi=0 (2 shuffles)
    u32 vp0 = __shfl_xor_sync(0xFFFFFFFFu, v0, 1);
    u32 vp1 = __shfl_xor_sync(0xFFFFFFFFu, v1, 1);
    u32 vp2 = __shfl_xor_sync(0xFFFFFFFFu, v2, 1);
    u32 vp3 = __shfl_xor_sync(0xFFFFFFFFu, v3, 1);
    u32 vp4 = __shfl_xor_sync(0xFFFFFFFFu, v4, 1);
    u32 vp5 = __shfl_xor_sync(0xFFFFFFFFu, v5, 1);
    u32 vp6 = __shfl_xor_sync(0xFFFFFFFFu, v6, 1);
    u32 u2_lo = __shfl_xor_sync(0xFFFFFFFFu, u2_hi, 1);
    u32 v2_lo = __shfl_xor_sync(0xFFFFFFFFu, v2_hi, 1);

    // Convergent Golden sum:
    //   hi=0 computes L = u0 + v1 (=vp) + (u2 + v2) -> carry c_l
    //   hi=1 computes H = u1 + v0 (=vp) + v1 (=v) + (u2 + 2*v2) + c_l -> carry c_h
    u32 s0, s1, s2, s3, s4, s5, s6, c_s;
    u32 c_init = hi ? (u2_hi + (v2_hi << 1)) : (u2_lo + v2_lo);
    asm(
        "add.cc.u32  %0, %8,  %15;\n\t"
        "addc.cc.u32 %1, %9,  %16;\n\t"
        "addc.cc.u32 %2, %10, %17;\n\t"
        "addc.cc.u32 %3, %11, %18;\n\t"
        "addc.cc.u32 %4, %12, %19;\n\t"
        "addc.cc.u32 %5, %13, %20;\n\t"
        "addc.cc.u32 %6, %14, %21;\n\t"
        "addc.u32    %7, 0,   0;\n\t"
        "add.cc.u32  %0, %0,  %22;\n\t"
        "addc.cc.u32 %1, %1,  0;\n\t"
        "addc.cc.u32 %2, %2,  0;\n\t"
        "addc.cc.u32 %3, %3,  0;\n\t"
        "addc.cc.u32 %4, %4,  0;\n\t"
        "addc.cc.u32 %5, %5,  0;\n\t"
        "addc.cc.u32 %6, %6,  0;\n\t"
        "addc.u32    %7, %7,  0;\n\t"
        : "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3), "=&r"(s4), "=&r"(s5), "=&r"(s6), "=&r"(c_s)
        : "r"(u_own.v0), "r"(u_own.v1), "r"(u_own.v2), "r"(u_own.v3), "r"(u_own.v4), "r"(u_own.v5), "r"(u_own.v6),
          "r"(vp0), "r"(vp1), "r"(vp2), "r"(vp3), "r"(vp4), "r"(vp5), "r"(vp6),
          "r"(c_init)
    );
    u32 c_l = __shfl_xor_sync(0xFFFFFFFFu, c_s, 1);
    if (hi) {
        asm(
            "add.cc.u32  %0, %0, %8;\n\t"
            "addc.cc.u32 %1, %1, %9;\n\t"
            "addc.cc.u32 %2, %2, %10;\n\t"
            "addc.cc.u32 %3, %3, %11;\n\t"
            "addc.cc.u32 %4, %4, %12;\n\t"
            "addc.cc.u32 %5, %5, %13;\n\t"
            "addc.cc.u32 %6, %6, %14;\n\t"
            "addc.u32    %7, %7, 0;\n\t"
            "add.cc.u32  %0, %0, %15;\n\t"
            "addc.cc.u32 %1, %1, 0;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.cc.u32 %5, %5, 0;\n\t"
            "addc.cc.u32 %6, %6, 0;\n\t"
            "addc.u32    %7, %7, 0;\n\t"
            : "+&r"(s0), "+&r"(s1), "+&r"(s2), "+&r"(s3), "+&r"(s4), "+&r"(s5), "+&r"(s6), "+&r"(c_s)
            : "r"(v0), "r"(v1), "r"(v2), "r"(v3), "r"(v4), "r"(v5), "r"(v6), "r"(c_l)
        );
    }
    u32 c_h_peer = __shfl_xor_sync(0xFFFFFFFFu, c_s, 1);
    u32 c_h = hi ? c_s : c_h_peer;
    u32 c_f = 0u, dummy = 0u;
    fe448_half r1 = fe_ed448_2t_fold_once_(fe448_half{s0, s1, s2, s3, s4, s5, s6}, c_h, hi, c_f);
    return fe_ed448_2t_fold_once_(r1, c_f, hi, dummy);
}

__device__ __forceinline__ fe448_half fe_ed448_2t_mul_kar(fe448_half a, fe448_half b, u32 hi) {
    // Step 1: 100% parallel p0 = a0*b0 (hi=0) || p1 = a1*b1 (hi=1)
    u32 p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13;
    mul7x7_ptx_(a, b, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13);

    // Step 2: Exchange a & b halves -> both compute (sa, ca) and (sb, cb) in lockstep
    fe448_half ap{
        __shfl_xor_sync(0xFFFFFFFFu, a.v0, 1), __shfl_xor_sync(0xFFFFFFFFu, a.v1, 1),
        __shfl_xor_sync(0xFFFFFFFFu, a.v2, 1), __shfl_xor_sync(0xFFFFFFFFu, a.v3, 1),
        __shfl_xor_sync(0xFFFFFFFFu, a.v4, 1), __shfl_xor_sync(0xFFFFFFFFu, a.v5, 1),
        __shfl_xor_sync(0xFFFFFFFFu, a.v6, 1)
    };
    fe448_half bp{
        __shfl_xor_sync(0xFFFFFFFFu, b.v0, 1), __shfl_xor_sync(0xFFFFFFFFu, b.v1, 1),
        __shfl_xor_sync(0xFFFFFFFFu, b.v2, 1), __shfl_xor_sync(0xFFFFFFFFu, b.v3, 1),
        __shfl_xor_sync(0xFFFFFFFFu, b.v4, 1), __shfl_xor_sync(0xFFFFFFFFu, b.v5, 1),
        __shfl_xor_sync(0xFFFFFFFFu, b.v6, 1)
    };
    fe448_half sa, sb;
    u32 ca, cb;
    asm(
        "add.cc.u32  %0, %8,  %15;\n\t"
        "addc.cc.u32 %1, %9,  %16;\n\t"
        "addc.cc.u32 %2, %10, %17;\n\t"
        "addc.cc.u32 %3, %11, %18;\n\t"
        "addc.cc.u32 %4, %12, %19;\n\t"
        "addc.cc.u32 %5, %13, %20;\n\t"
        "addc.cc.u32 %6, %14, %21;\n\t"
        "addc.u32    %7, 0,   0;\n\t"
        : "=&r"(sa.v0), "=&r"(sa.v1), "=&r"(sa.v2), "=&r"(sa.v3), "=&r"(sa.v4), "=&r"(sa.v5), "=&r"(sa.v6), "=&r"(ca)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3), "r"(a.v4), "r"(a.v5), "r"(a.v6),
          "r"(ap.v0), "r"(ap.v1), "r"(ap.v2), "r"(ap.v3), "r"(ap.v4), "r"(ap.v5), "r"(ap.v6)
    );
    asm(
        "add.cc.u32  %0, %8,  %15;\n\t"
        "addc.cc.u32 %1, %9,  %16;\n\t"
        "addc.cc.u32 %2, %10, %17;\n\t"
        "addc.cc.u32 %3, %11, %18;\n\t"
        "addc.cc.u32 %4, %12, %19;\n\t"
        "addc.cc.u32 %5, %13, %20;\n\t"
        "addc.cc.u32 %6, %14, %21;\n\t"
        "addc.u32    %7, 0,   0;\n\t"
        : "=&r"(sb.v0), "=&r"(sb.v1), "=&r"(sb.v2), "=&r"(sb.v3), "=&r"(sb.v4), "=&r"(sb.v5), "=&r"(sb.v6), "=&r"(cb)
        : "r"(b.v0), "r"(b.v1), "r"(b.v2), "r"(b.v3), "r"(b.v4), "r"(b.v5), "r"(b.v6),
          "r"(bp.v0), "r"(bp.v1), "r"(bp.v2), "r"(bp.v3), "r"(bp.v4), "r"(bp.v5), "r"(bp.v6)
    );

    // Step 3: 100% convergent 4x7 split of p2 = (sa + ca*2^224)*(sb + cb*2^224)
    // hi=0: sa[0..3]*sb -> q[0..10] at offset 0..10
    // hi=1: (sa[4..6], ca)*sb -> q[0..10] at offset 4..14 (folds ca*sb << 224 for free!)
    u32 r0 = hi ? sa.v4 : sa.v0;
    u32 r1 = hi ? sa.v5 : sa.v1;
    u32 r2 = hi ? sa.v6 : sa.v2;
    u32 r3 = hi ? ca    : sa.v3;
    u32 q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10;
    mul4x7_ptx_(r0, r1, r2, r3, sb, q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10);

    // Exchange p0[7..13] <-> p1[0..6] (7 bidirectional shuffles) -> compute u = p0 + p1
    u32 xp0 = __shfl_xor_sync(0xFFFFFFFFu, hi ? p0 : p7,  1);
    u32 xp1 = __shfl_xor_sync(0xFFFFFFFFu, hi ? p1 : p8,  1);
    u32 xp2 = __shfl_xor_sync(0xFFFFFFFFu, hi ? p2 : p9,  1);
    u32 xp3 = __shfl_xor_sync(0xFFFFFFFFu, hi ? p3 : p10, 1);
    u32 xp4 = __shfl_xor_sync(0xFFFFFFFFu, hi ? p4 : p11, 1);
    u32 xp5 = __shfl_xor_sync(0xFFFFFFFFu, hi ? p5 : p12, 1);
    u32 xp6 = __shfl_xor_sync(0xFFFFFFFFu, hi ? p6 : p13, 1);

    // Note: on hi=0, p0_half = p0[0..6]; on hi=1, p0_half = xp[0..6] (= p0[7..13])!
    fe448_half p0_half = hi ? fe448_half{xp0, xp1, xp2, xp3, xp4, xp5, xp6}
                            : fe448_half{p0,  p1,  p2,  p3,  p4,  p5,  p6};
    fe448_half u_base  = hi ? fe448_half{p7,  p8,  p9,  p10, p11, p12, p13}
                            : fe448_half{p0,  p1,  p2,  p3,  p4,  p5,  p6};
    u32 u0, u1, u2, u3, u4, u5, u6, cu_loc;
    asm(
        "add.cc.u32  %0, %8,  %15;\n\t"
        "addc.cc.u32 %1, %9,  %16;\n\t"
        "addc.cc.u32 %2, %10, %17;\n\t"
        "addc.cc.u32 %3, %11, %18;\n\t"
        "addc.cc.u32 %4, %12, %19;\n\t"
        "addc.cc.u32 %5, %13, %20;\n\t"
        "addc.cc.u32 %6, %14, %21;\n\t"
        "addc.u32    %7, 0,   0;\n\t"
        : "=&r"(u0), "=&r"(u1), "=&r"(u2), "=&r"(u3), "=&r"(u4), "=&r"(u5), "=&r"(u6), "=&r"(cu_loc)
        : "r"(u_base.v0), "r"(u_base.v1), "r"(u_base.v2), "r"(u_base.v3), "r"(u_base.v4), "r"(u_base.v5), "r"(u_base.v6),
          "r"(xp0), "r"(xp1), "r"(xp2), "r"(xp3), "r"(xp4), "r"(xp5), "r"(xp6)
    );
    u32 cu_lo = __shfl_xor_sync(0xFFFFFFFFu, cu_loc, 1);
    u32 cu_in = hi ? cu_lo : 0u;
    u32 cu_prop;
    asm(
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"
        "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.cc.u32 %6, %6, 0;\n\t"
        "addc.u32    %7, 0,  0;\n\t"
        : "+&r"(u0), "+&r"(u1), "+&r"(u2), "+&r"(u3), "+&r"(u4), "+&r"(u5), "+&r"(u6), "=&r"(cu_prop)
        : "r"(cu_in)
    );
    u32 u2_hi = cu_loc + cu_prop;

    // Merge p2 halves: exchange q_t0[7..10] <-> q_t1[0..2] (4 shuffles)
    u32 rq0 = __shfl_xor_sync(0xFFFFFFFFu, hi ? q0 : q7,  1);
    u32 rq1 = __shfl_xor_sync(0xFFFFFFFFu, hi ? q1 : q8,  1);
    u32 rq2 = __shfl_xor_sync(0xFFFFFFFFu, hi ? q2 : q9,  1);
    u32 rq3 = __shfl_xor_sync(0xFFFFFFFFu, hi ? 0u : q10, 1);

    fe448_half p2_half{};
    u32 cp2_lo = 0u, p2_top_hi = 0u;
    if (!hi) {
        p2_half.v0 = q0; p2_half.v1 = q1; p2_half.v2 = q2; p2_half.v3 = q3;
        asm(
            "add.cc.u32  %0, %4, %7;\n\t"
            "addc.cc.u32 %1, %5, %8;\n\t"
            "addc.cc.u32 %2, %6, %9;\n\t"
            "addc.u32    %3, 0,  0;\n\t"
            : "=&r"(p2_half.v4), "=&r"(p2_half.v5), "=&r"(p2_half.v6), "=&r"(cp2_lo)
            : "r"(q4), "r"(q5), "r"(q6), "r"(rq0), "r"(rq1), "r"(rq2)
        );
    }
    u32 cp2_in = __shfl_xor_sync(0xFFFFFFFFu, cp2_lo, 1);
    if (hi) {
        p2_top_hi = q10 + (ca & cb);
        u32 mb = 0u - cb;
        asm(
            "add.cc.u32  %0, %8,  %15;\n\t"
            "addc.cc.u32 %1, %9,  %16;\n\t"
            "addc.cc.u32 %2, %10, %17;\n\t"
            "addc.cc.u32 %3, %11, %18;\n\t"
            "addc.cc.u32 %4, %12, 0;\n\t"
            "addc.cc.u32 %5, %13, 0;\n\t"
            "addc.cc.u32 %6, %14, 0;\n\t"
            "addc.u32    %7, %7,  0;\n\t"
            "add.cc.u32  %0, %0,  %19;\n\t"
            "addc.cc.u32 %1, %1,  0;\n\t"
            "addc.cc.u32 %2, %2,  0;\n\t"
            "addc.cc.u32 %3, %3,  0;\n\t"
            "addc.cc.u32 %4, %4,  0;\n\t"
            "addc.cc.u32 %5, %5,  0;\n\t"
            "addc.cc.u32 %6, %6,  0;\n\t"
            "addc.u32    %7, %7,  0;\n\t"
            : "=&r"(p2_half.v0), "=&r"(p2_half.v1), "=&r"(p2_half.v2), "=&r"(p2_half.v3),
              "=&r"(p2_half.v4), "=&r"(p2_half.v5), "=&r"(p2_half.v6), "+&r"(p2_top_hi)
            : "r"(q3), "r"(q4), "r"(q5), "r"(q6), "r"(q7), "r"(q8), "r"(q9),
              "r"(rq0), "r"(rq1), "r"(rq2), "r"(rq3), "r"(cp2_in)
        );
        // Add cb * sa into p2_half[0..6] (limbs 7..13)
        asm(
            "add.cc.u32  %0, %0, %8;\n\t"
            "addc.cc.u32 %1, %1, %9;\n\t"
            "addc.cc.u32 %2, %2, %10;\n\t"
            "addc.cc.u32 %3, %3, %11;\n\t"
            "addc.cc.u32 %4, %4, %12;\n\t"
            "addc.cc.u32 %5, %5, %13;\n\t"
            "addc.cc.u32 %6, %6, %14;\n\t"
            "addc.u32    %7, %7, 0;\n\t"
            : "+&r"(p2_half.v0), "+&r"(p2_half.v1), "+&r"(p2_half.v2), "+&r"(p2_half.v3),
              "+&r"(p2_half.v4), "+&r"(p2_half.v5), "+&r"(p2_half.v6), "+&r"(p2_top_hi)
            : "r"(sa.v0 & mb), "r"(sa.v1 & mb), "r"(sa.v2 & mb), "r"(sa.v3 & mb),
              "r"(sa.v4 & mb), "r"(sa.v5 & mb), "r"(sa.v6 & mb)
        );
    }

    return fe_ed448_2t_kar_finish_(fe448_half{u0, u1, u2, u3, u4, u5, u6}, u2_hi,
                                   p0_half, p2_half, p2_top_hi, hi);
}

// Helper: accumulate x * y into 8-limb buffer q[slot..7] (in-place, branchless)
#define ED448_ACC_PAIR_(q0, q1, q2, q3, q4, q5, q6, q7, x, y) \
    asm( \
        "mad.lo.cc.u32  %0, %8, %9, %0;\n\t" \
        "madc.hi.cc.u32 %1, %8, %9, %1;\n\t" \
        "addc.cc.u32    %2, %2, 0;\n\t" \
        "addc.cc.u32    %3, %3, 0;\n\t" \
        "addc.cc.u32    %4, %4, 0;\n\t" \
        "addc.cc.u32    %5, %5, 0;\n\t" \
        "addc.cc.u32    %6, %6, 0;\n\t" \
        "addc.u32       %7, %7, 0;\n\t" \
        : "+&r"(q0), "+&r"(q1), "+&r"(q2), "+&r"(q3), "+&r"(q4), "+&r"(q5), "+&r"(q6), "+&r"(q7) \
        : "r"(x), "r"(y) \
    )

#define ED448_ACC_PAIR7_(q0, q1, q2, q3, q4, q5, q6, x, y) \
    asm( \
        "mad.lo.cc.u32  %0, %7, %8, %0;\n\t" \
        "madc.hi.cc.u32 %1, %7, %8, %1;\n\t" \
        "addc.cc.u32    %2, %2, 0;\n\t" \
        "addc.cc.u32    %3, %3, 0;\n\t" \
        "addc.cc.u32    %4, %4, 0;\n\t" \
        "addc.cc.u32    %5, %5, 0;\n\t" \
        "addc.u32       %6, %6, 0;\n\t" \
        : "+&r"(q0), "+&r"(q1), "+&r"(q2), "+&r"(q3), "+&r"(q4), "+&r"(q5), "+&r"(q6) \
        : "r"(x), "r"(y) \
    )

#define ED448_ACC_PAIR6_(q0, q1, q2, q3, q4, q5, x, y) \
    asm( \
        "mad.lo.cc.u32  %0, %6, %7, %0;\n\t" \
        "madc.hi.cc.u32 %1, %6, %7, %1;\n\t" \
        "addc.cc.u32    %2, %2, 0;\n\t" \
        "addc.cc.u32    %3, %3, 0;\n\t" \
        "addc.cc.u32    %4, %4, 0;\n\t" \
        "addc.u32       %5, %5, 0;\n\t" \
        : "+&r"(q0), "+&r"(q1), "+&r"(q2), "+&r"(q3), "+&r"(q4), "+&r"(q5) \
        : "r"(x), "r"(y) \
    )

#define ED448_ACC_PAIR5_(q0, q1, q2, q3, q4, x, y) \
    asm( \
        "mad.lo.cc.u32  %0, %5, %6, %0;\n\t" \
        "madc.hi.cc.u32 %1, %5, %6, %1;\n\t" \
        "addc.cc.u32    %2, %2, 0;\n\t" \
        "addc.cc.u32    %3, %3, 0;\n\t" \
        "addc.u32       %4, %4, 0;\n\t" \
        : "+&r"(q0), "+&r"(q1), "+&r"(q2), "+&r"(q3), "+&r"(q4) \
        : "r"(x), "r"(y) \
    )

#define ED448_ACC_PAIR4_(q0, q1, q2, q3, x, y) \
    asm( \
        "mad.lo.cc.u32  %0, %4, %5, %0;\n\t" \
        "madc.hi.cc.u32 %1, %4, %5, %1;\n\t" \
        "addc.cc.u32    %2, %2, 0;\n\t" \
        "addc.u32       %3, %3, 0;\n\t" \
        : "+&r"(q0), "+&r"(q1), "+&r"(q2), "+&r"(q3) \
        : "r"(x), "r"(y) \
    )

#define ED448_ACC_PAIR3_(q0, q1, q2, x, y) \
    asm( \
        "mad.lo.cc.u32  %0, %3, %4, %0;\n\t" \
        "madc.hi.cc.u32 %1, %3, %4, %1;\n\t" \
        "addc.u32       %2, %2, 0;\n\t" \
        : "+&r"(q0), "+&r"(q1), "+&r"(q2) \
        : "r"(x), "r"(y) \
    )

// P5-2T 2-thread Golden-Ratio Karatsuba squaring (28 + 17 = 45 warp-products!)
__device__ __forceinline__ fe448_half fe_ed448_2t_sqr_kar(fe448_half a, u32 hi) {
    // Step 1: 100% parallel p0 = a0^2 (hi=0) || p1 = a1^2 (hi=1) (28 warp-products!)
    u32 p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13;
    sqr7x7_ptx_(a, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13);

    // Step 2: Exchange a halves (7 shuffles) -> compute (sa, ca) = a0 + a1
    fe448_half ap{
        __shfl_xor_sync(0xFFFFFFFFu, a.v0, 1), __shfl_xor_sync(0xFFFFFFFFu, a.v1, 1),
        __shfl_xor_sync(0xFFFFFFFFu, a.v2, 1), __shfl_xor_sync(0xFFFFFFFFu, a.v3, 1),
        __shfl_xor_sync(0xFFFFFFFFu, a.v4, 1), __shfl_xor_sync(0xFFFFFFFFu, a.v5, 1),
        __shfl_xor_sync(0xFFFFFFFFu, a.v6, 1)
    };
    fe448_half sa;
    u32 ca;
    asm(
        "add.cc.u32  %0, %8,  %15;\n\t"
        "addc.cc.u32 %1, %9,  %16;\n\t"
        "addc.cc.u32 %2, %10, %17;\n\t"
        "addc.cc.u32 %3, %11, %18;\n\t"
        "addc.cc.u32 %4, %12, %19;\n\t"
        "addc.cc.u32 %5, %13, %20;\n\t"
        "addc.cc.u32 %6, %14, %21;\n\t"
        "addc.u32    %7, 0,   0;\n\t"
        : "=&r"(sa.v0), "=&r"(sa.v1), "=&r"(sa.v2), "=&r"(sa.v3), "=&r"(sa.v4), "=&r"(sa.v5), "=&r"(sa.v6), "=&r"(ca)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3), "r"(a.v4), "r"(a.v5), "r"(a.v6),
          "r"(ap.v0), "r"(ap.v1), "r"(ap.v2), "r"(ap.v3), "r"(ap.v4), "r"(ap.v5), "r"(ap.v6)
    );

    // Step 3: 13-step 100% convergent cross-product split of sa^2
    // hi=0: q[0..7] at limbs 1..8; hi=1: q[0..7] at limbs 6..13
    u32 q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u, q4 = 0u, q5 = 0u, q6 = 0u, q7 = 0u;
    ED448_ACC_PAIR_(q0, q1, q2, q3, q4, q5, q6, q7, hi ? sa.v2 : sa.v0, hi ? sa.v4 : sa.v1);
    ED448_ACC_PAIR7_(q1, q2, q3, q4, q5, q6, q7,    hi ? sa.v1 : sa.v0, hi ? sa.v6 : sa.v2);
    ED448_ACC_PAIR7_(q1, q2, q3, q4, q5, q6, q7,    hi ? sa.v2 : 0u,    hi ? sa.v5 : 0u);
    ED448_ACC_PAIR7_(q1, q2, q3, q4, q5, q6, q7,    hi ? sa.v3 : 0u,    hi ? sa.v4 : 0u);
    ED448_ACC_PAIR6_(q2, q3, q4, q5, q6, q7,        hi ? sa.v2 : sa.v0, hi ? sa.v6 : sa.v3);
    ED448_ACC_PAIR6_(q2, q3, q4, q5, q6, q7,        hi ? sa.v3 : sa.v1, hi ? sa.v5 : sa.v2);
    ED448_ACC_PAIR5_(q3, q4, q5, q6, q7,            hi ? sa.v3 : sa.v0, hi ? sa.v6 : sa.v4);
    ED448_ACC_PAIR5_(q3, q4, q5, q6, q7,            hi ? sa.v4 : sa.v1, hi ? sa.v5 : sa.v3);
    ED448_ACC_PAIR4_(q4, q5, q6, q7,                hi ? sa.v4 : sa.v0, hi ? sa.v6 : sa.v5);
    ED448_ACC_PAIR4_(q4, q5, q6, q7,                hi ? 0u    : sa.v1, hi ? 0u    : sa.v4);
    ED448_ACC_PAIR4_(q4, q5, q6, q7,                hi ? 0u    : sa.v2, hi ? 0u    : sa.v3);
    ED448_ACC_PAIR3_(q5, q6, q7,                    hi ? sa.v5 : sa.v0, hi ? sa.v6 : sa.v6);
    ED448_ACC_PAIR3_(q5, q6, q7,                    hi ? 0u    : sa.v1, hi ? 0u    : sa.v5);

    // Exchange p0[7..13] <-> p1[0..6] -> u = p0 + p1
    u32 xp0 = __shfl_xor_sync(0xFFFFFFFFu, hi ? p0 : p7,  1);
    u32 xp1 = __shfl_xor_sync(0xFFFFFFFFu, hi ? p1 : p8,  1);
    u32 xp2 = __shfl_xor_sync(0xFFFFFFFFu, hi ? p2 : p9,  1);
    u32 xp3 = __shfl_xor_sync(0xFFFFFFFFu, hi ? p3 : p10, 1);
    u32 xp4 = __shfl_xor_sync(0xFFFFFFFFu, hi ? p4 : p11, 1);
    u32 xp5 = __shfl_xor_sync(0xFFFFFFFFu, hi ? p5 : p12, 1);
    u32 xp6 = __shfl_xor_sync(0xFFFFFFFFu, hi ? p6 : p13, 1);

    fe448_half p0_half = hi ? fe448_half{xp0, xp1, xp2, xp3, xp4, xp5, xp6}
                            : fe448_half{p0,  p1,  p2,  p3,  p4,  p5,  p6};
    fe448_half u_base  = hi ? fe448_half{p7,  p8,  p9,  p10, p11, p12, p13}
                            : fe448_half{p0,  p1,  p2,  p3,  p4,  p5,  p6};
    u32 u0, u1, u2, u3, u4, u5, u6, cu_loc;
    asm(
        "add.cc.u32  %0, %8,  %15;\n\t"
        "addc.cc.u32 %1, %9,  %16;\n\t"
        "addc.cc.u32 %2, %10, %17;\n\t"
        "addc.cc.u32 %3, %11, %18;\n\t"
        "addc.cc.u32 %4, %12, %19;\n\t"
        "addc.cc.u32 %5, %13, %20;\n\t"
        "addc.cc.u32 %6, %14, %21;\n\t"
        "addc.u32    %7, 0,   0;\n\t"
        : "=&r"(u0), "=&r"(u1), "=&r"(u2), "=&r"(u3), "=&r"(u4), "=&r"(u5), "=&r"(u6), "=&r"(cu_loc)
        : "r"(u_base.v0), "r"(u_base.v1), "r"(u_base.v2), "r"(u_base.v3), "r"(u_base.v4), "r"(u_base.v5), "r"(u_base.v6),
          "r"(xp0), "r"(xp1), "r"(xp2), "r"(xp3), "r"(xp4), "r"(xp5), "r"(xp6)
    );
    u32 cu_lo = __shfl_xor_sync(0xFFFFFFFFu, cu_loc, 1);
    u32 cu_in = hi ? cu_lo : 0u;
    u32 cu_prop;
    asm(
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"
        "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.cc.u32 %6, %6, 0;\n\t"
        "addc.u32    %7, 0,  0;\n\t"
        : "+&r"(u0), "+&r"(u1), "+&r"(u2), "+&r"(u3), "+&r"(u4), "+&r"(u5), "+&r"(u6), "=&r"(cu_prop)
        : "r"(cu_in)
    );
    u32 u2_hi = cu_loc + cu_prop;

    // Merge cross halves: hi=0 sends q6, q7 -> hi=1; hi=1 sends q0 -> hi=0 (2 bidirectional shuffles)
    u32 rq_a = __shfl_xor_sync(0xFFFFFFFFu, hi ? q0 : q6, 1);
    u32 rq_b = __shfl_xor_sync(0xFFFFFFFFu, hi ? 0u : q7, 1);

    // hi=0 has cross limbs 1..6 (q0..q4, q5+rq_a) + carry cq into limb 7
    u32 cq_lo = 0u, b_dbl_lo = 0u, cd_lo = 0u;
    fe448_half p2_half{};
    u32 p2_top_hi = 0u;

    if (!hi) {
        u32 c6;
        asm(
            "add.cc.u32 %0, %2, %3;\n\t"
            "addc.u32   %1, 0,  0;\n\t"
            : "=&r"(c6), "=&r"(cq_lo)
            : "r"(q5), "r"(rq_a)
        );
        // Double cross limbs 1..6
        b_dbl_lo = c6 >> 31;
        c6 = (c6 << 1) | (q4 >> 31);
        q4 = (q4 << 1) | (q3 >> 31);
        q3 = (q3 << 1) | (q2 >> 31);
        q2 = (q2 << 1) | (q1 >> 31);
        q1 = (q1 << 1) | (q0 >> 31);
        q0 = (q0 << 1);
        // Add diagonal squares sa[0..2]^2 and lo(sa[3]^2) into p2_half[0..6] -> carry cd_lo into limb 7
        asm(
            "mul.lo.u32     %0, %8,  %8;\n\t"
            "mad.hi.cc.u32  %1, %8,  %8,  %12;\n\t"
            "madc.lo.cc.u32 %2, %9,  %9,  %13;\n\t"
            "madc.hi.cc.u32 %3, %9,  %9,  %14;\n\t"
            "madc.lo.cc.u32 %4, %10, %10, %15;\n\t"
            "madc.hi.cc.u32 %5, %10, %10, %16;\n\t"
            "madc.lo.cc.u32 %6, %11, %11, %17;\n\t"
            "addc.u32       %7, 0,   0;\n\t"
            : "=&r"(p2_half.v0), "=&r"(p2_half.v1), "=&r"(p2_half.v2), "=&r"(p2_half.v3),
              "=&r"(p2_half.v4), "=&r"(p2_half.v5), "=&r"(p2_half.v6), "=&r"(cd_lo)
            : "r"(sa.v0), "r"(sa.v1), "r"(sa.v2), "r"(sa.v3),
              "r"(q0), "r"(q1), "r"(q2), "r"(q3), "r"(q4), "r"(c6)
        );
    }
    u32 cq_hi    = __shfl_xor_sync(0xFFFFFFFFu, cq_lo,    1);
    u32 b_dbl_hi = __shfl_xor_sync(0xFFFFFFFFu, b_dbl_lo, 1);
    u32 cd_hi    = __shfl_xor_sync(0xFFFFFFFFu, cd_lo,    1);

    if (hi) {
        // Cross limbs 7..13: q[1..7] + (rq_a, rq_b) + cq_hi
        u32 c7 = q1, c8 = q2, c9 = q3, c10 = q4, c11 = q5, c12 = q6, c13 = q7;
        asm(
            "add.cc.u32  %0, %0, %7;\n\t"
            "addc.cc.u32 %1, %1, %8;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.cc.u32 %5, %5, 0;\n\t"
            "addc.u32    %6, %6, 0;\n\t"
            "add.cc.u32  %0, %0, %9;\n\t"
            "addc.cc.u32 %1, %1, 0;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.cc.u32 %5, %5, 0;\n\t"
            "addc.u32    %6, %6, 0;\n\t"
            : "+&r"(c7), "+&r"(c8), "+&r"(c9), "+&r"(c10), "+&r"(c11), "+&r"(c12), "+&r"(c13)
            : "r"(rq_a), "r"(rq_b), "r"(cq_hi)
        );
        // Double c[7..13] with b_dbl_hi
        c13 = (c13 << 1) | (c12 >> 31);
        c12 = (c12 << 1) | (c11 >> 31);
        c11 = (c11 << 1) | (c10 >> 31);
        c10 = (c10 << 1) | (c9  >> 31);
        c9  = (c9  << 1) | (c8  >> 31);
        c8  = (c8  << 1) | (c7  >> 31);
        c7  = (c7  << 1) | b_dbl_hi;
        // Add hi(sa[3]^2), sa[4..6]^2, and cd_hi into c[7..13]
        asm(
            "mad.hi.cc.u32  %0, %7,  %7,  %0;\n\t"
            "madc.lo.cc.u32 %1, %8,  %8,  %1;\n\t"
            "madc.hi.cc.u32 %2, %8,  %8,  %2;\n\t"
            "madc.lo.cc.u32 %3, %9,  %9,  %3;\n\t"
            "madc.hi.cc.u32 %4, %9,  %9,  %4;\n\t"
            "madc.lo.cc.u32 %5, %10, %10, %5;\n\t"
            "madc.hi.u32    %6, %10, %10, %6;\n\t"
            "add.cc.u32     %0, %0,  %11;\n\t"
            "addc.cc.u32    %1, %1,  0;\n\t"
            "addc.cc.u32    %2, %2,  0;\n\t"
            "addc.cc.u32    %3, %3,  0;\n\t"
            "addc.cc.u32    %4, %4,  0;\n\t"
            "addc.cc.u32    %5, %5,  0;\n\t"
            "addc.u32       %6, %6,  0;\n\t"
            : "+&r"(c7), "+&r"(c8), "+&r"(c9), "+&r"(c10), "+&r"(c11), "+&r"(c12), "+&r"(c13)
            : "r"(sa.v3), "r"(sa.v4), "r"(sa.v5), "r"(sa.v6), "r"(cd_hi)
        );
        // Add 2 * ca * sa into p2[7..13], plus ca into p2_top_hi
        p2_top_hi = ca;
        u32 ma = 0u - ca;
        for (int rep = 0; rep < 2; ++rep) {
            asm(
                "add.cc.u32  %0, %0, %8;\n\t"
                "addc.cc.u32 %1, %1, %9;\n\t"
                "addc.cc.u32 %2, %2, %10;\n\t"
                "addc.cc.u32 %3, %3, %11;\n\t"
                "addc.cc.u32 %4, %4, %12;\n\t"
                "addc.cc.u32 %5, %5, %13;\n\t"
                "addc.cc.u32 %6, %6, %14;\n\t"
                "addc.u32    %7, %7, 0;\n\t"
                : "+&r"(c7), "+&r"(c8), "+&r"(c9), "+&r"(c10), "+&r"(c11), "+&r"(c12), "+&r"(c13), "+&r"(p2_top_hi)
                : "r"(sa.v0 & ma), "r"(sa.v1 & ma), "r"(sa.v2 & ma), "r"(sa.v3 & ma),
                  "r"(sa.v4 & ma), "r"(sa.v5 & ma), "r"(sa.v6 & ma)
            );
        }
        p2_half = fe448_half{c7, c8, c9, c10, c11, c12, c13};
    }

    return fe_ed448_2t_kar_finish_(fe448_half{u0, u1, u2, u3, u4, u5, u6}, u2_hi,
                                   p0_half, p2_half, p2_top_hi, hi);
}

__device__ __forceinline__ fe448_half fe_ed448_2t_sqr_n_kar(fe448_half a, int n, u32 hi) {
    #pragma unroll 1
    for (int i = 0; i < n; ++i) a = fe_ed448_2t_sqr_kar(a, hi);
    return a;
}

__device__ __forceinline__ fe448_half fe_ed448_2t_inv_kar(fe448_half a, u32 hi) {
    fe448_half x2   = fe_ed448_2t_mul_kar(fe_ed448_2t_sqr_kar(a, hi), a, hi);
    fe448_half x3   = fe_ed448_2t_mul_kar(fe_ed448_2t_sqr_kar(x2, hi), a, hi);
    fe448_half t    = fe_ed448_2t_mul_kar(fe_ed448_2t_sqr_n_kar(x3, 3, hi), x3, hi);
    fe448_half x9   = fe_ed448_2t_mul_kar(fe_ed448_2t_sqr_n_kar(t, 3, hi), x3, hi);
    t               = fe_ed448_2t_mul_kar(fe_ed448_2t_sqr_n_kar(x9, 9, hi), x9, hi);
    t               = fe_ed448_2t_mul_kar(fe_ed448_2t_sqr_n_kar(t, 18, hi), t, hi);
    fe448_half x37  = fe_ed448_2t_mul_kar(fe_ed448_2t_sqr_kar(t, hi), a, hi);
    t               = fe_ed448_2t_mul_kar(fe_ed448_2t_sqr_n_kar(x37, 37, hi), x37, hi);
    t               = fe_ed448_2t_mul_kar(fe_ed448_2t_sqr_n_kar(t, 37, hi), x37, hi);
    fe448_half x222 = fe_ed448_2t_mul_kar(fe_ed448_2t_sqr_n_kar(t, 111, hi), t, hi);
    t               = fe_ed448_2t_mul_kar(fe_ed448_2t_sqr_kar(x222, hi), a, hi);
    t               = fe_ed448_2t_mul_kar(fe_ed448_2t_sqr_n_kar(t, 223, hi), x222, hi);
    t               = fe_ed448_2t_mul_kar(fe_ed448_2t_sqr_n_kar(t, 2, hi), a, hi);
    return t;
}

// ============================================================================
// Engine 4: P5-2T 2-Thread `224-224` Zero-IMAD Montgomery (RQ2 control!)
// ============================================================================

__device__ __forceinline__ fe448_half fe_ed448_2t_red896_(
        u32 t0, u32 t1, u32 t2, u32 t3, u32 t4, u32 t5, u32 t6,
        u32 t7, u32 t8, u32 t9, u32 t10, u32 t11, u32 t12, u32 t13, u32 hi) {
    u32 lane_lo = (threadIdx.x & 31u) & ~1u;
    u32 s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13;
    u32 ct = 0u;

    // Round 0: reduce T[0..6] (in hi=0)
    u32 q0 = __shfl_sync(0xFFFFFFFFu, t0, lane_lo);
    u32 q1 = __shfl_sync(0xFFFFFFFFu, t1, lane_lo);
    u32 q2 = __shfl_sync(0xFFFFFFFFu, t2, lane_lo);
    u32 q3 = __shfl_sync(0xFFFFFFFFu, t3, lane_lo);
    u32 q4 = __shfl_sync(0xFFFFFFFFu, t4, lane_lo);
    u32 q5 = __shfl_sync(0xFFFFFFFFu, t5, lane_lo);
    u32 q6 = __shfl_sync(0xFFFFFFFFu, t6, lane_lo);
    ed448_red224_s_ptx_(q0, q1, q2, q3, q4, q5, q6,
                        s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13);

    u32 c0 = 0u;
    if (!hi) {
        asm(
            "add.cc.u32  %0, %0, %8;\n\t"
            "addc.cc.u32 %1, %1, %9;\n\t"
            "addc.cc.u32 %2, %2, %10;\n\t"
            "addc.cc.u32 %3, %3, %11;\n\t"
            "addc.cc.u32 %4, %4, %12;\n\t"
            "addc.cc.u32 %5, %5, %13;\n\t"
            "addc.cc.u32 %6, %6, %14;\n\t"
            "addc.u32    %7, 0,  0;\n\t"
            : "+&r"(t7), "+&r"(t8), "+&r"(t9), "+&r"(t10), "+&r"(t11), "+&r"(t12), "+&r"(t13), "=&r"(c0)
            : "r"(s0), "r"(s1), "r"(s2), "r"(s3), "r"(s4), "r"(s5), "r"(s6)
        );
    }
    u32 c0_hi = __shfl_sync(0xFFFFFFFFu, c0, lane_lo);
    if (hi) {
        u32 cm;
        asm(
            "add.cc.u32  %0, %0, %8;\n\t"
            "addc.cc.u32 %1, %1, %9;\n\t"
            "addc.cc.u32 %2, %2, %10;\n\t"
            "addc.cc.u32 %3, %3, %11;\n\t"
            "addc.cc.u32 %4, %4, %12;\n\t"
            "addc.cc.u32 %5, %5, %13;\n\t"
            "addc.cc.u32 %6, %6, %14;\n\t"
            "addc.u32    %7, 0,  0;\n\t"
            "add.cc.u32  %0, %0, %15;\n\t"
            "addc.cc.u32 %1, %1, 0;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.cc.u32 %5, %5, 0;\n\t"
            "addc.cc.u32 %6, %6, 0;\n\t"
            "addc.u32    %7, %7, 0;\n\t"
            : "+&r"(t0), "+&r"(t1), "+&r"(t2), "+&r"(t3), "+&r"(t4), "+&r"(t5), "+&r"(t6), "=&r"(cm)
            : "r"(s7), "r"(s8), "r"(s9), "r"(s10), "r"(s11), "r"(s12), "r"(s13), "r"(c0_hi)
        );
        asm(
            "add.cc.u32  %0, %0, %8;\n\t"
            "addc.cc.u32 %1, %1, 0;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.cc.u32 %5, %5, 0;\n\t"
            "addc.cc.u32 %6, %6, 0;\n\t"
            "addc.u32    %7, %7, 0;\n\t"
            : "+&r"(t7), "+&r"(t8), "+&r"(t9), "+&r"(t10), "+&r"(t11), "+&r"(t12), "+&r"(t13), "+&r"(ct)
            : "r"(cm)
        );
    }

    // Round 1: reduce T[7..13] (in hi=0) -> hi=1 adds S1[0..13] to T[14..27] and folds ct*(2^224+1)
    q0 = __shfl_sync(0xFFFFFFFFu, t7,  lane_lo);
    q1 = __shfl_sync(0xFFFFFFFFu, t8,  lane_lo);
    q2 = __shfl_sync(0xFFFFFFFFu, t9,  lane_lo);
    q3 = __shfl_sync(0xFFFFFFFFu, t10, lane_lo);
    q4 = __shfl_sync(0xFFFFFFFFu, t11, lane_lo);
    q5 = __shfl_sync(0xFFFFFFFFu, t12, lane_lo);
    q6 = __shfl_sync(0xFFFFFFFFu, t13, lane_lo);
    ed448_red224_s_ptx_(q0, q1, q2, q3, q4, q5, q6,
                        s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13);

    if (hi) {
        u32 cm;
        asm(
            "add.cc.u32  %0, %0, %8;\n\t"
            "addc.cc.u32 %1, %1, %9;\n\t"
            "addc.cc.u32 %2, %2, %10;\n\t"
            "addc.cc.u32 %3, %3, %11;\n\t"
            "addc.cc.u32 %4, %4, %12;\n\t"
            "addc.cc.u32 %5, %5, %13;\n\t"
            "addc.cc.u32 %6, %6, %14;\n\t"
            "addc.u32    %7, 0,  0;\n\t"
            : "+&r"(t0), "+&r"(t1), "+&r"(t2), "+&r"(t3), "+&r"(t4), "+&r"(t5), "+&r"(t6), "=&r"(cm)
            : "r"(s0), "r"(s1), "r"(s2), "r"(s3), "r"(s4), "r"(s5), "r"(s6)
        );
        asm(
            "add.cc.u32  %0, %0, %8;\n\t"
            "addc.cc.u32 %1, %1, %9;\n\t"
            "addc.cc.u32 %2, %2, %10;\n\t"
            "addc.cc.u32 %3, %3, %11;\n\t"
            "addc.cc.u32 %4, %4, %12;\n\t"
            "addc.cc.u32 %5, %5, %13;\n\t"
            "addc.cc.u32 %6, %6, %14;\n\t"
            "addc.u32    %7, %7, 0;\n\t"
            "add.cc.u32  %0, %0, %15;\n\t"
            "addc.cc.u32 %1, %1, 0;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.cc.u32 %5, %5, 0;\n\t"
            "addc.cc.u32 %6, %6, 0;\n\t"
            "addc.u32    %7, %7, 0;\n\t"
            : "+&r"(t7), "+&r"(t8), "+&r"(t9), "+&r"(t10), "+&r"(t11), "+&r"(t12), "+&r"(t13), "+&r"(ct)
            : "r"(s7), "r"(s8), "r"(s9), "r"(s10), "r"(s11), "r"(s12), "r"(s13), "r"(cm)
        );
        fe448 folded = fe_ed448_fold_ct_(t0, t1, t2, t3, t4, t5, t6,
                                         t7, t8, t9, t10, t11, t12, t13, ct);
        t0=folded.v0; t1=folded.v1; t2=folded.v2; t3=folded.v3; t4=folded.v4; t5=folded.v5; t6=folded.v6;
        t7=folded.v7; t8=folded.v8; t9=folded.v9; t10=folded.v10; t11=folded.v11; t12=folded.v12; t13=folded.v13;
    }

    u32 r0 = __shfl_xor_sync(0xFFFFFFFFu, t0, 1);
    u32 r1 = __shfl_xor_sync(0xFFFFFFFFu, t1, 1);
    u32 r2 = __shfl_xor_sync(0xFFFFFFFFu, t2, 1);
    u32 r3 = __shfl_xor_sync(0xFFFFFFFFu, t3, 1);
    u32 r4 = __shfl_xor_sync(0xFFFFFFFFu, t4, 1);
    u32 r5 = __shfl_xor_sync(0xFFFFFFFFu, t5, 1);
    u32 r6 = __shfl_xor_sync(0xFFFFFFFFu, t6, 1);
    return hi ? fe448_half{t7, t8, t9, t10, t11, t12, t13}
              : fe448_half{r0, r1, r2, r3, r4, r5, r6};
}

__device__ __forceinline__ fe448_half fe_ed448_2t_mul_mont224(fe448_half a, fe448_half b, u32 hi) {
    u32 d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13;
    mul7x7_ptx_(a, b, d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13);

    fe448_half bp{
        __shfl_xor_sync(0xFFFFFFFFu, b.v0, 1), __shfl_xor_sync(0xFFFFFFFFu, b.v1, 1),
        __shfl_xor_sync(0xFFFFFFFFu, b.v2, 1), __shfl_xor_sync(0xFFFFFFFFu, b.v3, 1),
        __shfl_xor_sync(0xFFFFFFFFu, b.v4, 1), __shfl_xor_sync(0xFFFFFFFFu, b.v5, 1),
        __shfl_xor_sync(0xFFFFFFFFu, b.v6, 1)
    };
    u32 x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13;
    mul7x7_ptx_(a, bp, x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13);

    u32 r0 = __shfl_xor_sync(0xFFFFFFFFu, hi ? x0 : x7,  1);
    u32 r1 = __shfl_xor_sync(0xFFFFFFFFu, hi ? x1 : x8,  1);
    u32 r2 = __shfl_xor_sync(0xFFFFFFFFu, hi ? x2 : x9,  1);
    u32 r3 = __shfl_xor_sync(0xFFFFFFFFu, hi ? x3 : x10, 1);
    u32 r4 = __shfl_xor_sync(0xFFFFFFFFu, hi ? x4 : x11, 1);
    u32 r5 = __shfl_xor_sync(0xFFFFFFFFu, hi ? x5 : x12, 1);
    u32 r6 = __shfl_xor_sync(0xFFFFFFFFu, hi ? x6 : x13, 1);

    u32 q0 = hi ? x7  : x0, q1 = hi ? x8  : x1, q2 = hi ? x9  : x2, q3 = hi ? x10 : x3;
    u32 q4 = hi ? x11 : x4, q5 = hi ? x12 : x5, q6 = hi ? x13 : x6;

    u32 s0, s1, s2, s3, s4, s5, s6, c_cr;
    asm(
        "add.cc.u32  %0, %8,  %15;\n\t"
        "addc.cc.u32 %1, %9,  %16;\n\t"
        "addc.cc.u32 %2, %10, %17;\n\t"
        "addc.cc.u32 %3, %11, %18;\n\t"
        "addc.cc.u32 %4, %12, %19;\n\t"
        "addc.cc.u32 %5, %13, %20;\n\t"
        "addc.cc.u32 %6, %14, %21;\n\t"
        "addc.u32    %7, 0,   0;\n\t"
        : "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3), "=&r"(s4), "=&r"(s5), "=&r"(s6), "=&r"(c_cr)
        : "r"(q0), "r"(q1), "r"(q2), "r"(q3), "r"(q4), "r"(q5), "r"(q6),
          "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(r4), "r"(r5), "r"(r6)
    );

    u32 c_mid_lo = 0u;
    if (!hi) {
        u32 c_add;
        asm(
            "add.cc.u32  %0, %0, %8;\n\t"
            "addc.cc.u32 %1, %1, %9;\n\t"
            "addc.cc.u32 %2, %2, %10;\n\t"
            "addc.cc.u32 %3, %3, %11;\n\t"
            "addc.cc.u32 %4, %4, %12;\n\t"
            "addc.cc.u32 %5, %5, %13;\n\t"
            "addc.cc.u32 %6, %6, %14;\n\t"
            "addc.u32    %7, 0,  0;\n\t"
            : "+&r"(d7), "+&r"(d8), "+&r"(d9), "+&r"(d10), "+&r"(d11), "+&r"(d12), "+&r"(d13), "=&r"(c_add)
            : "r"(s0), "r"(s1), "r"(s2), "r"(s3), "r"(s4), "r"(s5), "r"(s6)
        );
        c_mid_lo = c_cr + c_add;
    }
    u32 c_mid = __shfl_xor_sync(0xFFFFFFFFu, c_mid_lo, 1);
    if (hi) {
        u32 ca;
        asm(
            "add.cc.u32  %0, %0, %8;\n\t"
            "addc.cc.u32 %1, %1, %9;\n\t"
            "addc.cc.u32 %2, %2, %10;\n\t"
            "addc.cc.u32 %3, %3, %11;\n\t"
            "addc.cc.u32 %4, %4, %12;\n\t"
            "addc.cc.u32 %5, %5, %13;\n\t"
            "addc.cc.u32 %6, %6, %14;\n\t"
            "addc.u32    %7, 0,  0;\n\t"
            "add.cc.u32  %0, %0, %15;\n\t"
            "addc.cc.u32 %1, %1, 0;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.cc.u32 %5, %5, 0;\n\t"
            "addc.cc.u32 %6, %6, 0;\n\t"
            "addc.u32    %7, %7, 0;\n\t"
            : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3), "+&r"(d4), "+&r"(d5), "+&r"(d6), "=&r"(ca)
            : "r"(s0), "r"(s1), "r"(s2), "r"(s3), "r"(s4), "r"(s5), "r"(s6), "r"(c_mid)
        );
        u32 c_hi = c_cr + ca;
        asm(
            "add.cc.u32  %0, %0, %7;\n\t"
            "addc.cc.u32 %1, %1, 0;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.cc.u32 %5, %5, 0;\n\t"
            "addc.u32    %6, %6, 0;\n\t"
            : "+&r"(d7), "+&r"(d8), "+&r"(d9), "+&r"(d10), "+&r"(d11), "+&r"(d12), "+&r"(d13)
            : "r"(c_hi)
        );
    }
    return fe_ed448_2t_red896_(d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, hi);
}

__device__ __forceinline__ fe448_half fe_ed448_2t_sqr_mont224(fe448_half a, u32 hi) {
    u32 d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13;
    sqr7x7_ptx_(a, d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13);

    fe448_half ap{
        __shfl_xor_sync(0xFFFFFFFFu, a.v0, 1), __shfl_xor_sync(0xFFFFFFFFu, a.v1, 1),
        __shfl_xor_sync(0xFFFFFFFFu, a.v2, 1), __shfl_xor_sync(0xFFFFFFFFu, a.v3, 1),
        __shfl_xor_sync(0xFFFFFFFFu, a.v4, 1), __shfl_xor_sync(0xFFFFFFFFu, a.v5, 1),
        __shfl_xor_sync(0xFFFFFFFFu, a.v6, 1)
    };
    // Convergent 4x7 split of a_lo * a_hi:
    // hi=0: a_lo[0..3] * a_hi[0..6] (offset 0..10)
    // hi=1: (a_lo[4..6], 0) * a_hi[0..6] (offset 4..13)
    u32 u0 = hi ? ap.v4 : a.v0;
    u32 u1 = hi ? ap.v5 : a.v1;
    u32 u2 = hi ? ap.v6 : a.v2;
    u32 u3 = hi ? 0u    : a.v3;
    fe448_half v = hi ? a : ap;
    u32 q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10;
    mul4x7_ptx_(u0, u1, u2, u3, v, q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10);

    u32 rq0 = __shfl_xor_sync(0xFFFFFFFFu, hi ? q0 : q7,  1);
    u32 rq1 = __shfl_xor_sync(0xFFFFFFFFu, hi ? q1 : q8,  1);
    u32 rq2 = __shfl_xor_sync(0xFFFFFFFFu, hi ? q2 : q9,  1);
    u32 rq3 = __shfl_xor_sync(0xFFFFFFFFu, hi ? 0u : q10, 1);

    u32 c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u, c4 = 0u, c5 = 0u, c6 = 0u;
    u32 cq = 0u;
    if (!hi) {
        c0 = q0; c1 = q1; c2 = q2; c3 = q3;
        asm(
            "add.cc.u32  %0, %4, %7;\n\t"
            "addc.cc.u32 %1, %5, %8;\n\t"
            "addc.cc.u32 %2, %6, %9;\n\t"
            "addc.u32    %3, 0,  0;\n\t"
            : "=&r"(c4), "=&r"(c5), "=&r"(c6), "=&r"(cq)
            : "r"(q4), "r"(q5), "r"(q6), "r"(rq0), "r"(rq1), "r"(rq2)
        );
    }
    u32 cq_hi = __shfl_xor_sync(0xFFFFFFFFu, cq, 1);
    if (hi) {
        asm(
            "add.cc.u32  %0, %7,  %14;\n\t"
            "addc.cc.u32 %1, %8,  %15;\n\t"
            "addc.cc.u32 %2, %9,  %16;\n\t"
            "addc.cc.u32 %3, %10, %17;\n\t"
            "addc.cc.u32 %4, %11, 0;\n\t"
            "addc.cc.u32 %5, %12, 0;\n\t"
            "addc.u32    %6, %13, 0;\n\t"
            "add.cc.u32  %0, %0,  %18;\n\t"
            "addc.cc.u32 %1, %1,  0;\n\t"
            "addc.cc.u32 %2, %2,  0;\n\t"
            "addc.cc.u32 %3, %3,  0;\n\t"
            "addc.cc.u32 %4, %4,  0;\n\t"
            "addc.cc.u32 %5, %5,  0;\n\t"
            "addc.u32    %6, %6,  0;\n\t"
            : "=&r"(c0), "=&r"(c1), "=&r"(c2), "=&r"(c3), "=&r"(c4), "=&r"(c5), "=&r"(c6)
            : "r"(q3), "r"(q4), "r"(q5), "r"(q6), "r"(q7), "r"(q8), "r"(q9),
              "r"(rq0), "r"(rq1), "r"(rq2), "r"(rq3), "r"(cq_hi)
        );
    }

    // Double C across 2 threads
    u32 bit_top = c6 >> 31;
    u32 bit_lo = __shfl_xor_sync(0xFFFFFFFFu, bit_top, 1);
    u32 dbl_in = hi ? bit_lo : 0u;
    u32 c_dbl_hi = hi ? bit_top : 0u;
    c6 = (c6 << 1) | (c5 >> 31);
    c5 = (c5 << 1) | (c4 >> 31);
    c4 = (c4 << 1) | (c3 >> 31);
    c3 = (c3 << 1) | (c2 >> 31);
    c2 = (c2 << 1) | (c1 >> 31);
    c1 = (c1 << 1) | (c0 >> 31);
    c0 = (c0 << 1) | dbl_in;

    u32 c_mid_lo = 0u;
    if (!hi) {
        asm(
            "add.cc.u32  %0, %0, %8;\n\t"
            "addc.cc.u32 %1, %1, %9;\n\t"
            "addc.cc.u32 %2, %2, %10;\n\t"
            "addc.cc.u32 %3, %3, %11;\n\t"
            "addc.cc.u32 %4, %4, %12;\n\t"
            "addc.cc.u32 %5, %5, %13;\n\t"
            "addc.cc.u32 %6, %6, %14;\n\t"
            "addc.u32    %7, 0,  0;\n\t"
            : "+&r"(d7), "+&r"(d8), "+&r"(d9), "+&r"(d10), "+&r"(d11), "+&r"(d12), "+&r"(d13), "=&r"(c_mid_lo)
            : "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(c5), "r"(c6)
        );
    }
    u32 c_mid = __shfl_xor_sync(0xFFFFFFFFu, c_mid_lo, 1);
    if (hi) {
        u32 ca;
        asm(
            "add.cc.u32  %0, %0, %8;\n\t"
            "addc.cc.u32 %1, %1, %9;\n\t"
            "addc.cc.u32 %2, %2, %10;\n\t"
            "addc.cc.u32 %3, %3, %11;\n\t"
            "addc.cc.u32 %4, %4, %12;\n\t"
            "addc.cc.u32 %5, %5, %13;\n\t"
            "addc.cc.u32 %6, %6, %14;\n\t"
            "addc.u32    %7, 0,  0;\n\t"
            "add.cc.u32  %0, %0, %15;\n\t"
            "addc.cc.u32 %1, %1, 0;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.cc.u32 %5, %5, 0;\n\t"
            "addc.cc.u32 %6, %6, 0;\n\t"
            "addc.u32    %7, %7, 0;\n\t"
            : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3), "+&r"(d4), "+&r"(d5), "+&r"(d6), "=&r"(ca)
            : "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(c5), "r"(c6), "r"(c_mid)
        );
        u32 c_hi = c_dbl_hi + ca;
        asm(
            "add.cc.u32  %0, %0, %7;\n\t"
            "addc.cc.u32 %1, %1, 0;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.cc.u32 %5, %5, 0;\n\t"
            "addc.u32    %6, %6, 0;\n\t"
            : "+&r"(d7), "+&r"(d8), "+&r"(d9), "+&r"(d10), "+&r"(d11), "+&r"(d12), "+&r"(d13)
            : "r"(c_hi)
        );
    }
    return fe_ed448_2t_red896_(d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, hi);
}

__device__ __forceinline__ fe448_half fe_ed448_2t_sqr_n_mont224(fe448_half a, int n, u32 hi) {
    #pragma unroll 1
    for (int i = 0; i < n; ++i) a = fe_ed448_2t_sqr_mont224(a, hi);
    return a;
}

__device__ __forceinline__ fe448_half fe_ed448_2t_inv_mont224(fe448_half a, u32 hi) {
    fe448_half x2   = fe_ed448_2t_mul_mont224(fe_ed448_2t_sqr_mont224(a, hi), a, hi);
    fe448_half x3   = fe_ed448_2t_mul_mont224(fe_ed448_2t_sqr_mont224(x2, hi), a, hi);
    fe448_half t    = fe_ed448_2t_mul_mont224(fe_ed448_2t_sqr_n_mont224(x3, 3, hi), x3, hi);
    fe448_half x9   = fe_ed448_2t_mul_mont224(fe_ed448_2t_sqr_n_mont224(t, 3, hi), x3, hi);
    t               = fe_ed448_2t_mul_mont224(fe_ed448_2t_sqr_n_mont224(x9, 9, hi), x9, hi);
    t               = fe_ed448_2t_mul_mont224(fe_ed448_2t_sqr_n_mont224(t, 18, hi), t, hi);
    fe448_half x37  = fe_ed448_2t_mul_mont224(fe_ed448_2t_sqr_mont224(t, hi), a, hi);
    t               = fe_ed448_2t_mul_mont224(fe_ed448_2t_sqr_n_mont224(x37, 37, hi), x37, hi);
    t               = fe_ed448_2t_mul_mont224(fe_ed448_2t_sqr_n_mont224(t, 37, hi), x37, hi);
    fe448_half x222 = fe_ed448_2t_mul_mont224(fe_ed448_2t_sqr_n_mont224(t, 111, hi), t, hi);
    t               = fe_ed448_2t_mul_mont224(fe_ed448_2t_sqr_mont224(x222, hi), a, hi);
    t               = fe_ed448_2t_mul_mont224(fe_ed448_2t_sqr_n_mont224(t, 223, hi), x222, hi);
    t               = fe_ed448_2t_mul_mont224(fe_ed448_2t_sqr_n_mont224(t, 2, hi), a, hi);
    return t;
}

// ============================================================================
// Phase 2 EC Walk Helpers (1T & P5-2T: is_zero, eq, neg_canon, cmov, A_SW)
// ============================================================================

__device__ __forceinline__ fe448 fe_ed448_asw_std() {
    return fe448{
        0xfe1aa688u, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xbfffffffu,
        0xaaaaaaa9u, 0xaaaaaaaau, 0xaaaaaaaau, 0xaaaaaaaau, 0xaaaaaaaau, 0xaaaaaaaau, 0xeaaaaaaau
    };
}

__device__ __forceinline__ fe448 fe_ed448_asw_mont() {
    return fe448{
        0xa8c55133u, 0xaaaaaaaau, 0xaaaaaaaau, 0xaaaaaaaau, 0xaaaaaaaau, 0xaaaaaaaau, 0xaaaaaaaau,
        0x536ffbddu, 0x55555555u, 0x55555555u, 0x55555555u, 0x55555555u, 0x55555555u, 0x95555555u
    };
}

__device__ __forceinline__ fe448_half fe_ed448_2t_asw_std(u32 hi) {
    return hi
        ? fe448_half{0xaaaaaaa9u, 0xaaaaaaaau, 0xaaaaaaaau, 0xaaaaaaaau, 0xaaaaaaaau, 0xaaaaaaaau, 0xeaaaaaaau}
        : fe448_half{0xfe1aa688u, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xbfffffffu};
}

__device__ __forceinline__ fe448_half fe_ed448_2t_asw_mont(u32 hi) {
    return hi
        ? fe448_half{0x536ffbddu, 0x55555555u, 0x55555555u, 0x55555555u, 0x55555555u, 0x55555555u, 0x95555555u}
        : fe448_half{0xa8c55133u, 0xaaaaaaaau, 0xaaaaaaaau, 0xaaaaaaaau, 0xaaaaaaaau, 0xaaaaaaaau, 0xaaaaaaaau};
}

__device__ __forceinline__ u32 fe_ed448_is_zero(fe448 a) {
    u32 acc = a.v0 | a.v1 | a.v2 | a.v3 | a.v4 | a.v5 | a.v6 |
              a.v7 | a.v8 | a.v9 | a.v10 | a.v11 | a.v12 | a.v13;
    return (acc == 0u) ? 1u : 0u;
}

__device__ __forceinline__ u32 fe_ed448_eq(fe448 a, fe448 b) {
    u32 acc = (a.v0 ^ b.v0) | (a.v1 ^ b.v1) | (a.v2 ^ b.v2) | (a.v3 ^ b.v3) |
              (a.v4 ^ b.v4) | (a.v5 ^ b.v5) | (a.v6 ^ b.v6) |
              (a.v7 ^ b.v7) | (a.v8 ^ b.v8) | (a.v9 ^ b.v9) | (a.v10 ^ b.v10) |
              (a.v11 ^ b.v11) | (a.v12 ^ b.v12) | (a.v13 ^ b.v13);
    return (acc == 0u) ? 1u : 0u;
}

__device__ __forceinline__ fe448 fe_ed448_neg_canon(fe448 a) {
    u32 zmask = 0u - fe_ed448_is_zero(a);
    u32 d0, d1, d2, d3, d4, d5, d6, bw_mid;
    asm(
        "sub.cc.u32  %0, 0xFFFFFFFF, %8;\n\t"
        "subc.cc.u32 %1, 0xFFFFFFFF, %9;\n\t"
        "subc.cc.u32 %2, 0xFFFFFFFF, %10;\n\t"
        "subc.cc.u32 %3, 0xFFFFFFFF, %11;\n\t"
        "subc.cc.u32 %4, 0xFFFFFFFF, %12;\n\t"
        "subc.cc.u32 %5, 0xFFFFFFFF, %13;\n\t"
        "subc.cc.u32 %6, 0xFFFFFFFF, %14;\n\t"
        "subc.u32    %7, 0,          0;\n\t"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3), "=&r"(d4), "=&r"(d5), "=&r"(d6), "=&r"(bw_mid)
        : "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3), "r"(a.v4), "r"(a.v5), "r"(a.v6)
    );
    u32 bw_bit = bw_mid & 1u;
    u32 d7, d8, d9, d10, d11, d12, d13;
    asm(
        "sub.cc.u32  %0, 0xFFFFFFFE, %7;\n\t"
        "subc.cc.u32 %1, 0xFFFFFFFF, %8;\n\t"
        "subc.cc.u32 %2, 0xFFFFFFFF, %9;\n\t"
        "subc.cc.u32 %3, 0xFFFFFFFF, %10;\n\t"
        "subc.cc.u32 %4, 0xFFFFFFFF, %11;\n\t"
        "subc.cc.u32 %5, 0xFFFFFFFF, %12;\n\t"
        "subc.u32    %6, 0xFFFFFFFF, %13;\n\t"
        "sub.cc.u32  %0, %0,         %14;\n\t"
        "subc.cc.u32 %1, %1,         0;\n\t"
        "subc.cc.u32 %2, %2,         0;\n\t"
        "subc.cc.u32 %3, %3,         0;\n\t"
        "subc.cc.u32 %4, %4,         0;\n\t"
        "subc.cc.u32 %5, %5,         0;\n\t"
        "subc.u32    %6, %6,         0;\n\t"
        : "=&r"(d7), "=&r"(d8), "=&r"(d9), "=&r"(d10), "=&r"(d11), "=&r"(d12), "=&r"(d13)
        : "r"(a.v7), "r"(a.v8), "r"(a.v9), "r"(a.v10), "r"(a.v11), "r"(a.v12), "r"(a.v13), "r"(bw_bit)
    );
    u32 keep = ~zmask;
    return fe448{
        d0 & keep, d1 & keep, d2 & keep, d3 & keep, d4 & keep, d5 & keep, d6 & keep,
        d7 & keep, d8 & keep, d9 & keep, d10 & keep, d11 & keep, d12 & keep, d13 & keep
    };
}

__device__ __forceinline__ fe448 fe_ed448_cmov(fe448 a, fe448 b, u32 cond) {
    u32 m = 0u - (cond & 1u);
    u32 nm = ~m;
    return fe448{
        (a.v0 & nm) | (b.v0 & m), (a.v1 & nm) | (b.v1 & m),
        (a.v2 & nm) | (b.v2 & m), (a.v3 & nm) | (b.v3 & m),
        (a.v4 & nm) | (b.v4 & m), (a.v5 & nm) | (b.v5 & m),
        (a.v6 & nm) | (b.v6 & m), (a.v7 & nm) | (b.v7 & m),
        (a.v8 & nm) | (b.v8 & m), (a.v9 & nm) | (b.v9 & m),
        (a.v10 & nm) | (b.v10 & m), (a.v11 & nm) | (b.v11 & m),
        (a.v12 & nm) | (b.v12 & m), (a.v13 & nm) | (b.v13 & m)
    };
}

__device__ __forceinline__ u32 fe_ed448_2t_is_zero(fe448_half a) {
    u32 loc = a.v0 | a.v1 | a.v2 | a.v3 | a.v4 | a.v5 | a.v6;
    u32 peer = __shfl_xor_sync(0xFFFFFFFFu, loc, 1);
    return ((loc | peer) == 0u) ? 1u : 0u;
}

__device__ __forceinline__ u32 fe_ed448_2t_eq(fe448_half a, fe448_half b) {
    u32 loc = (a.v0 ^ b.v0) | (a.v1 ^ b.v1) | (a.v2 ^ b.v2) | (a.v3 ^ b.v3) |
              (a.v4 ^ b.v4) | (a.v5 ^ b.v5) | (a.v6 ^ b.v6);
    u32 peer = __shfl_xor_sync(0xFFFFFFFFu, loc, 1);
    return ((loc | peer) == 0u) ? 1u : 0u;
}

__device__ __forceinline__ fe448_half fe_ed448_2t_neg_canon(fe448_half a, u32 hi) {
    u32 zmask = 0u - fe_ed448_2t_is_zero(a);
    u32 p0 = hi ? 0xFFFFFFFEu : 0xFFFFFFFFu;
    u32 d0, d1, d2, d3, d4, d5, d6, bw_loc;
    asm(
        "sub.cc.u32  %0, %8,         %9;\n\t"
        "subc.cc.u32 %1, 0xFFFFFFFF, %10;\n\t"
        "subc.cc.u32 %2, 0xFFFFFFFF, %11;\n\t"
        "subc.cc.u32 %3, 0xFFFFFFFF, %12;\n\t"
        "subc.cc.u32 %4, 0xFFFFFFFF, %13;\n\t"
        "subc.cc.u32 %5, 0xFFFFFFFF, %14;\n\t"
        "subc.cc.u32 %6, 0xFFFFFFFF, %15;\n\t"
        "subc.u32    %7, 0,          0;\n\t"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3), "=&r"(d4), "=&r"(d5), "=&r"(d6), "=&r"(bw_loc)
        : "r"(p0), "r"(a.v0), "r"(a.v1), "r"(a.v2), "r"(a.v3), "r"(a.v4), "r"(a.v5), "r"(a.v6)
    );
    u32 bw_lo = __shfl_xor_sync(0xFFFFFFFFu, bw_loc & 1u, 1);
    u32 bw_in = hi ? bw_lo : 0u;
    asm(
        "sub.cc.u32  %0, %0, %7;\n\t"
        "subc.cc.u32 %1, %1, 0;\n\t"
        "subc.cc.u32 %2, %2, 0;\n\t"
        "subc.cc.u32 %3, %3, 0;\n\t"
        "subc.cc.u32 %4, %4, 0;\n\t"
        "subc.cc.u32 %5, %5, 0;\n\t"
        "subc.u32    %6, %6, 0;\n\t"
        : "+&r"(d0), "+&r"(d1), "+&r"(d2), "+&r"(d3), "+&r"(d4), "+&r"(d5), "+&r"(d6)
        : "r"(bw_in)
    );
    u32 keep = ~zmask;
    return fe448_half{d0 & keep, d1 & keep, d2 & keep, d3 & keep, d4 & keep, d5 & keep, d6 & keep};
}

__device__ __forceinline__ fe448_half fe_ed448_2t_cmov(fe448_half a, fe448_half b, u32 cond) {
    u32 m = 0u - (cond & 1u);
    u32 nm = ~m;
    return fe448_half{
        (a.v0 & nm) | (b.v0 & m), (a.v1 & nm) | (b.v1 & m),
        (a.v2 & nm) | (b.v2 & m), (a.v3 & nm) | (b.v3 & m),
        (a.v4 & nm) | (b.v4 & m), (a.v5 & nm) | (b.v5 & m),
        (a.v6 & nm) | (b.v6 & m)
    };
}

#undef ED448_MUL7_ROW_ADD_
#undef ED448_ACC_PAIR_
#undef ED448_ACC_PAIR7_
#undef ED448_ACC_PAIR6_
#undef ED448_ACC_PAIR5_
#undef ED448_ACC_PAIR4_
#undef ED448_ACC_PAIR3_

#endif // __CUDACC__

} // namespace ed448_field
