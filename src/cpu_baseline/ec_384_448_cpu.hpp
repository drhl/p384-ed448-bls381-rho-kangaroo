#pragma once

// Bit-exact C++20 CPU Elliptic Curve & Pollard rho / Kangaroo reference engines
// for Paper #3 (`p384-ed448-subwarp-rho`):
//   - NIST P-384 (secp384r1): Short Weierstrass a = -3, b, G, n
//   - Ed448 Goldilocks: Untwisted Edwards448 (x^2+y^2 = 1+d*x^2*y^2) + Short Weierstrass image
//   - BLS12-381 G1: y^2 = x^3 + 4, j = 0, Z/6 GLV beta & lambda, G1, r
//
// Provides:
//   - Exact affine EC add / dbl / scalar_mul / is_on_curve (standard & Edwards448)
//   - Bit-exact CPU single-step Pollard rho transition matching GPU kernels
//     (in both standard domain and Montgomery domain!) for Gate 2 verification
//     and independent 32-byte `std::memcmp` DP replay!

#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "cpu_baseline/fe_384_448_cpu.hpp"
#include "kernels/walk_types.cuh"

namespace p384_ec_cpu {

using u32 = uint32_t;
using u64 = uint64_t;
using p384_cpu::Fe384;
using p384_cpu::Fe448;

template <typename Fe>
struct AffinePt {
    Fe x{};
    Fe y{};
    bool inf = true;
};

using Pt384 = AffinePt<Fe384>;
using Pt448 = AffinePt<Fe448>;

// Unsigned lexicographic comparison a < b for canonical limbs
template <size_t N>
inline bool fe_lt(const p384_cpu::FeU32<N>& a, const p384_cpu::FeU32<N>& b) {
    for (size_t i = N; i-- > 0;) {
        if (a.v[i] != b.v[i]) return a.v[i] < b.v[i];
    }
    return false;
}

template <size_t N>
inline std::string fe_to_hex_noprefix(const p384_cpu::FeU32<N>& a) {
    std::string s;
    s.reserve(N * 8);
    char buf[9];
    for (size_t i = N; i-- > 0;) {
        std::snprintf(buf, sizeof(buf), "%08x", a.v[i]);
        s += buf;
    }
    return s;
}

// ============================================================================
// 1. NIST P-384 Curve Arithmetic (Standard Domain & Montgomery Domain)
// ============================================================================

namespace p384 {

inline constexpr Fe384 B_STD = {{
    0xd3ec2aefu, 0x2a85c8edu, 0x8a2ed19du, 0xc656398du,
    0x5013875au, 0x0314088fu, 0xfe814112u, 0x181d9c6eu,
    0xe3f82d19u, 0x988e056bu, 0xe23ee7e4u, 0xb3312fa7u
}};

inline constexpr Fe384 A_STD = {{
    0xfffffffcu, 0x00000000u, 0x00000000u, 0xffffffffu,
    0xfffffffeu, 0xffffffffu, 0xffffffffu, 0xffffffffu,
    0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu
}};

inline constexpr Fe384 A_MONT = {{
    0xfffffffcu, 0x00000003u, 0x00000000u, 0xfffffffcu,
    0xfffffffbu, 0xffffffffu, 0xffffffffu, 0xffffffffu,
    0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu
}};

inline constexpr Fe384 GX_STD = {{
    0x72760ab7u, 0x3a545e38u, 0xbf55296cu, 0x5502f25du,
    0x82542a38u, 0x59f741e0u, 0x8ba79b98u, 0x6e1d3b62u,
    0xf320ad74u, 0x8eb1c71eu, 0xbe8b0537u, 0xaa87ca22u
}};

inline constexpr Fe384 GY_STD = {{
    0x90ea0e5fu, 0x7a431d7cu, 0x1d7e819du, 0x0a60b1ceu,
    0xb5f0b8c0u, 0xe9da3113u, 0x289a147cu, 0xf8f41dbdu,
    0x9292dc29u, 0x5d9e98bfu, 0x96262c6fu, 0x3617de4au
}};

inline constexpr Fe384 N_ORDER = {{
    0xccc52973u, 0xecec196au, 0x48b0a77au, 0x581a0db2u,
    0xf4372ddfu, 0xc7634d81u, 0xffffffffu, 0xffffffffu,
    0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu
}};

inline Pt384 generator() { return Pt384{GX_STD, GY_STD, false}; }

inline bool is_on_curve(const Pt384& P) {
    if (P.inf) return true;
    using namespace p384_cpu::p384;
    if (csub(P.x) != P.x || csub(P.y) != P.y) return false;
    Fe384 y2 = sqr_solinas(P.y);
    Fe384 x2 = sqr_solinas(P.x);
    Fe384 x3 = mul_solinas(x2, P.x);
    Fe384 ax = mul_solinas(A_STD, P.x);
    Fe384 rhs = add(add(x3, ax), B_STD);
    return y2 == rhs;
}

inline Pt384 pt_add_std(const Pt384& P, const Pt384& Q) {
    using namespace p384_cpu::p384;
    if (P.inf) return Q;
    if (Q.inf) return P;
    if (P.x == Q.x) {
        if (P.y == neg(Q.y)) return Pt384{{}, {}, true};
        if (p384_cpu::is_zero(P.y)) return Pt384{{}, {}, true};
        // Double: lam = (3*x^2 + a) / (2*y)
        Fe384 x2 = sqr_solinas(P.x);
        Fe384 num = add(add(add(x2, x2), x2), A_STD);
        Fe384 den = add(P.y, P.y);
        Fe384 lam = mul_solinas(num, inv_std(den));
        Fe384 x3 = sub(sub(sqr_solinas(lam), P.x), P.x);
        Fe384 y3 = sub(mul_solinas(lam, sub(P.x, x3)), P.y);
        return Pt384{x3, y3, false};
    }
    Fe384 lam = mul_solinas(sub(Q.y, P.y), inv_std(sub(Q.x, P.x)));
    Fe384 x3 = sub(sub(sqr_solinas(lam), P.x), Q.x);
    Fe384 y3 = sub(mul_solinas(lam, sub(P.x, x3)), P.y);
    return Pt384{x3, y3, false};
}

inline Pt384 pt_add_mont(const Pt384& P, const Pt384& Q) {
    using namespace p384_cpu::p384;
    if (P.inf) return Q;
    if (Q.inf) return P;
    if (P.x == Q.x) {
        if (P.y == neg(Q.y)) return Pt384{{}, {}, true};
        if (p384_cpu::is_zero(P.y)) return Pt384{{}, {}, true};
        Fe384 x2 = sqr_mont128(P.x);
        Fe384 num = add(add(add(x2, x2), x2), A_MONT);
        Fe384 den = add(P.y, P.y);
        Fe384 lam = mul_mont128(num, inv_mont(den));
        Fe384 x3 = sub(sub(sqr_mont128(lam), P.x), P.x);
        Fe384 y3 = sub(mul_mont128(lam, sub(P.x, x3)), P.y);
        return Pt384{x3, y3, false};
    }
    Fe384 lam = mul_mont128(sub(Q.y, P.y), inv_mont(sub(Q.x, P.x)));
    Fe384 x3 = sub(sub(sqr_mont128(lam), P.x), Q.x);
    Fe384 y3 = sub(mul_mont128(lam, sub(P.x, x3)), P.y);
    return Pt384{x3, y3, false};
}

inline Pt384 scalar_mul_u64(u64 k, const Pt384& base) {
    Pt384 res{{}, {}, true};
    Pt384 acc = base;
    while (k != 0ull) {
        if (k & 1ull) res = pt_add_std(res, acc);
        acc = pt_add_std(acc, acc);
        k >>= 1;
    }
    return res;
}

inline Pt384 to_mont_pt(const Pt384& P) {
    if (P.inf) return P;
    return Pt384{p384_cpu::p384::to_mont(P.x), p384_cpu::p384::to_mont(P.y), false};
}

inline Pt384 from_mont_pt(const Pt384& P) {
    if (P.inf) return P;
    return Pt384{p384_cpu::p384::from_mont(P.x), p384_cpu::p384::from_mont(P.y), false};
}

} // namespace p384

// ============================================================================
// 2. Ed448 Goldilocks (Native Edwards448 + Short Weierstrass Birational Image)
// ============================================================================

namespace ed448 {

inline constexpr Fe448 D_ED = {{
    0xffff6756u, 0xffffffffu, 0xffffffffu, 0xffffffffu,
    0xffffffffu, 0xffffffffu, 0xffffffffu, 0xfffffffeu,
    0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu,
    0xffffffffu, 0xffffffffu
}}; // -39081 mod p_448

inline constexpr Fe448 A_SW_STD = {{
    0xfe1aa688u, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xbfffffffu,
    0xaaaaaaa9u, 0xaaaaaaaau, 0xaaaaaaaau, 0xaaaaaaaau, 0xaaaaaaaau, 0xaaaaaaaau, 0xeaaaaaaau
}};

inline constexpr Fe448 A_SW_MONT = {{
    0xa8c55133u, 0xaaaaaaaau, 0xaaaaaaaau, 0xaaaaaaaau, 0xaaaaaaaau, 0xaaaaaaaau, 0xaaaaaaaau,
    0x536ffbddu, 0x55555555u, 0x55555555u, 0x55555555u, 0x55555555u, 0x55555555u, 0x95555555u
}};

inline constexpr Fe448 B_SW_STD = {{
    0x8b0970fcu, 0x1c71c72cu, 0xc71c71c7u, 0x71c71c71u, 0x1c71c71cu, 0xc71c71c7u, 0x71c71c71u,
    0xb425ed09u, 0x425ed097u, 0x25ed097bu, 0x5ed097b4u, 0xed097b42u, 0xd097b425u, 0x097b425eu
}};

inline constexpr Fe448 BX_SW_STD = {{
    0x02593021u, 0xbd0ec78fu, 0x11ee05c1u, 0x35166649u, 0x5fc19929u, 0x52a5c676u, 0x1cb08ec1u,
    0x0ad9e717u, 0xaed1312au, 0x8b704610u, 0xe21c86d9u, 0xa96a736eu, 0x12cf8458u, 0xa705a92au
}};

inline constexpr Fe448 BY_SW_STD = {{
    0xf35b1355u, 0xd6232e4eu, 0xbdf4ce3fu, 0x5f984d8fu, 0x26de9e41u, 0xbf11d14du, 0x3b8a7d7cu,
    0xee8c7fbdu, 0x29eba8aeu, 0x5e5c6e46u, 0x9dabc1aau, 0xdd113da9u, 0xa3e39a2du, 0x06406e6bu
}};

inline Pt448 generator_sw() { return Pt448{BX_SW_STD, BY_SW_STD, false}; }

inline p384_cpu::ed448::Point448 generator_ed() {
    return p384_cpu::ed448::Point448{
        p384_cpu::from_u64(p384_cpu::ed448::BX_U64),
        p384_cpu::from_u64(p384_cpu::ed448::BY_U64),
        false
    };
}

inline bool is_on_edwards(const p384_cpu::ed448::Point448& P) {
    using namespace p384_cpu::ed448;
    if (csub(P.x) != P.x || csub(P.y) != P.y) return false;
    Fe448 x2 = sqr_karatsuba(P.x);
    Fe448 y2 = sqr_karatsuba(P.y);
    Fe448 lhs = add(x2, y2);
    Fe448 rhs = add(ONE_STD, mul_karatsuba(D_ED, mul_karatsuba(x2, y2)));
    return lhs == rhs;
}

inline p384_cpu::ed448::Point448 ed_add(
        const p384_cpu::ed448::Point448& P,
        const p384_cpu::ed448::Point448& Q) {
    using namespace p384_cpu::ed448;
    Fe448 x1y2 = mul_karatsuba(P.x, Q.y);
    Fe448 y1x2 = mul_karatsuba(P.y, Q.x);
    Fe448 y1y2 = mul_karatsuba(P.y, Q.y);
    Fe448 x1x2 = mul_karatsuba(P.x, Q.x);
    Fe448 t = mul_karatsuba(D_ED, mul_karatsuba(x1x2, y1y2));
    Fe448 x3 = mul_karatsuba(add(x1y2, y1x2), inv_std(add(ONE_STD, t)));
    Fe448 y3 = mul_karatsuba(sub(y1y2, x1x2), inv_std(sub(ONE_STD, t)));
    return p384_cpu::ed448::Point448{x3, y3, false};
}

inline p384_cpu::ed448::Point448 ed_scalar_mul_u64(u64 k, const p384_cpu::ed448::Point448& base) {
    p384_cpu::ed448::Point448 res{{}, p384_cpu::ed448::ONE_STD, false};
    p384_cpu::ed448::Point448 acc = base;
    while (k != 0ull) {
        if (k & 1ull) res = ed_add(res, acc);
        acc = ed_add(acc, acc);
        k >>= 1;
    }
    return res;
}

inline bool is_on_sw(const Pt448& P) {
    if (P.inf) return true;
    using namespace p384_cpu::ed448;
    if (csub(P.x) != P.x || csub(P.y) != P.y) return false;
    Fe448 y2 = sqr_karatsuba(P.y);
    Fe448 x2 = sqr_karatsuba(P.x);
    Fe448 x3 = mul_karatsuba(x2, P.x);
    Fe448 ax = mul_karatsuba(A_SW_STD, P.x);
    Fe448 rhs = add(add(x3, ax), B_SW_STD);
    return y2 == rhs;
}

inline Pt448 pt_add_std(const Pt448& P, const Pt448& Q) {
    using namespace p384_cpu::ed448;
    if (P.inf) return Q;
    if (Q.inf) return P;
    if (P.x == Q.x) {
        if (P.y == neg(Q.y)) return Pt448{{}, {}, true};
        if (p384_cpu::is_zero(P.y)) return Pt448{{}, {}, true};
        Fe448 x2 = sqr_karatsuba(P.x);
        Fe448 num = add(add(add(x2, x2), x2), A_SW_STD);
        Fe448 den = add(P.y, P.y);
        Fe448 lam = mul_karatsuba(num, inv_std(den));
        Fe448 x3 = sub(sub(sqr_karatsuba(lam), P.x), P.x);
        Fe448 y3 = sub(mul_karatsuba(lam, sub(P.x, x3)), P.y);
        return Pt448{x3, y3, false};
    }
    Fe448 lam = mul_karatsuba(sub(Q.y, P.y), inv_std(sub(Q.x, P.x)));
    Fe448 x3 = sub(sub(sqr_karatsuba(lam), P.x), Q.x);
    Fe448 y3 = sub(mul_karatsuba(lam, sub(P.x, x3)), P.y);
    return Pt448{x3, y3, false};
}

inline Pt448 pt_add_mont(const Pt448& P, const Pt448& Q) {
    using namespace p384_cpu::ed448;
    if (P.inf) return Q;
    if (Q.inf) return P;
    if (P.x == Q.x) {
        if (P.y == neg(Q.y)) return Pt448{{}, {}, true};
        if (p384_cpu::is_zero(P.y)) return Pt448{{}, {}, true};
        Fe448 x2 = sqr_mont224(P.x);
        Fe448 num = add(add(add(x2, x2), x2), A_SW_MONT);
        Fe448 den = add(P.y, P.y);
        Fe448 lam = mul_mont224(num, inv_mont(den));
        Fe448 x3 = sub(sub(sqr_mont224(lam), P.x), P.x);
        Fe448 y3 = sub(mul_mont224(lam, sub(P.x, x3)), P.y);
        return Pt448{x3, y3, false};
    }
    Fe448 lam = mul_mont224(sub(Q.y, P.y), inv_mont(sub(Q.x, P.x)));
    Fe448 x3 = sub(sub(sqr_mont224(lam), P.x), Q.x);
    Fe448 y3 = sub(mul_mont224(lam, sub(P.x, x3)), P.y);
    return Pt448{x3, y3, false};
}

inline Pt448 scalar_mul_u64_sw(u64 k, const Pt448& base) {
    Pt448 res{{}, {}, true};
    Pt448 acc = base;
    while (k != 0ull) {
        if (k & 1ull) res = pt_add_std(res, acc);
        acc = pt_add_std(acc, acc);
        k >>= 1;
    }
    return res;
}

inline Pt448 to_mont_pt(const Pt448& P) {
    if (P.inf) return P;
    return Pt448{p384_cpu::ed448::to_mont(P.x), p384_cpu::ed448::to_mont(P.y), false};
}

inline Pt448 from_mont_pt(const Pt448& P) {
    if (P.inf) return P;
    return Pt448{p384_cpu::ed448::from_mont(P.x), p384_cpu::ed448::from_mont(P.y), false};
}

} // namespace ed448

// ============================================================================
// 3. BLS12-381 G1 Curve Arithmetic (y^2 = x^3 + 4, Z/6 GLV)
// ============================================================================

namespace bls381 {

inline constexpr Fe384 B_STD = {{4u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}};

inline constexpr Fe384 G1X_STD = {{
    0xdb22c6bbu, 0xfb3af00au, 0xf97a1aefu, 0x6c55e83fu,
    0x171bac58u, 0xa14e3a3fu, 0x9774b905u, 0xc3688c4fu,
    0x4fa9ac0fu, 0x2695638cu, 0x3197d794u, 0x17f1d3a7u
}};

inline constexpr Fe384 G1Y_STD = {{
    0x46c5e7e1u, 0x0caa2329u, 0xa2888ae4u, 0xd03cc744u,
    0x2c04b3edu, 0x00db18cbu, 0xd5d00af6u, 0xfcf5e095u,
    0x741d8ae4u, 0xa09e30edu, 0xe3aaa0f1u, 0x08b3f481u
}};

inline Pt384 generator() { return Pt384{G1X_STD, G1Y_STD, false}; }

inline Pt384 to_mont_pt(const Pt384& P) {
    if (P.inf) return P;
    return Pt384{p384_cpu::bls381::to_mont(P.x), p384_cpu::bls381::to_mont(P.y), false};
}

inline Pt384 from_mont_pt(const Pt384& P) {
    if (P.inf) return P;
    return Pt384{p384_cpu::bls381::from_mont(P.x), p384_cpu::bls381::from_mont(P.y), false};
}

inline bool is_on_curve_std(const Pt384& P) {
    if (P.inf) return true;
    using namespace p384_cpu::bls381;
    if (csub(P.x) != P.x || csub(P.y) != P.y) return false;
    Fe384 xm = to_mont(P.x);
    Fe384 ym = to_mont(P.y);
    Fe384 y2 = from_mont(sqr_cios(ym));
    Fe384 x3 = from_mont(mul_cios(sqr_cios(xm), xm));
    Fe384 rhs = add(x3, B_STD);
    return y2 == rhs;
}

inline Pt384 pt_add_mont(const Pt384& P, const Pt384& Q) {
    using namespace p384_cpu::bls381;
    if (P.inf) return Q;
    if (Q.inf) return P;
    if (P.x == Q.x) {
        if (P.y == neg(Q.y)) return Pt384{{}, {}, true};
        if (p384_cpu::is_zero(P.y)) return Pt384{{}, {}, true};
        // a = 0: lam = (3*x^2) / (2*y)
        Fe384 x2 = sqr_cios(P.x);
        Fe384 num = add(add(x2, x2), x2);
        Fe384 den = add(P.y, P.y);
        Fe384 lam = mul_cios(num, inv_mont(den));
        Fe384 x3 = sub(sub(sqr_cios(lam), P.x), P.x);
        Fe384 y3 = sub(mul_cios(lam, sub(P.x, x3)), P.y);
        return Pt384{x3, y3, false};
    }
    Fe384 lam = mul_cios(sub(Q.y, P.y), inv_mont(sub(Q.x, P.x)));
    Fe384 x3 = sub(sub(sqr_cios(lam), P.x), Q.x);
    Fe384 y3 = sub(mul_cios(lam, sub(P.x, x3)), P.y);
    return Pt384{x3, y3, false};
}

inline Pt384 pt_add_std(const Pt384& P, const Pt384& Q) {
    return from_mont_pt(pt_add_mont(to_mont_pt(P), to_mont_pt(Q)));
}

inline Pt384 scalar_mul_u64_std(u64 k, const Pt384& base) {
    Pt384 res{{}, {}, true};
    Pt384 acc = to_mont_pt(base);
    while (k != 0ull) {
        if (k & 1ull) res = pt_add_mont(res, acc);
        acc = pt_add_mont(acc, acc);
        k >>= 1;
    }
    return from_mont_pt(res);
}

// 1-mulmod Z/6 canonicalization in Montgomery domain:
//   x_c = min(x, beta*x, -(x + beta*x)), y_c = (y.v0 & 1) ? -y : y
// Returns sigma_nonid = 1 iff x or y was modified (i.e. sigma != +1 in Z/6).
inline u32 canon_z6_mont(Pt384& P) {
    if (P.inf) return 0u;
    using namespace p384_cpu::bls381;
    Fe384 xb  = mul_beta_mont(P.x);
    Fe384 xb2 = neg(add(P.x, xb));
    u32 changed = 0u;
    Fe384 best = P.x;
    if (fe_lt(xb, best))  { best = xb;  changed = 1u; }
    if (fe_lt(xb2, best)) { best = xb2; changed = 1u; }
    P.x = best;
    if ((P.y.v[0] & 1u) != 0u) {
        P.y = neg(P.y);
        changed = 1u;
    }
    return changed;
}

} // namespace bls381

// ============================================================================
// Bit-Exact CPU Reference Walk Stepper (matches GPU kernels identically!)
// ============================================================================

struct CpuStepResult {
    bool emitted_dp = false;
    p384_walk::DpRecord dp{};
    bool corner_dbl = false;
    bool corner_inv = false;
    bool corner_inf = false;
    bool escaped = false;
    bool suspect = false;
};

// Generic CPU walk step for P-384 (use_mont=false -> Solinas; use_mont=true -> Mont128/CIOS)
inline CpuStepResult cpu_step_p384(
        Pt384& pt, u32& meta, u32 walker_id, u32 step_num,
        const std::vector<Pt384>& jump_tbl, u32 k_mask,
        u32 dp_mask, bool use_mont, bool is_kangaroo,
        bool enable_brent, u32 brent_snap_period,
        u64* kang_dist = nullptr, const std::vector<u64>* kang_steps = nullptr) {
    using namespace p384_walk;
    CpuStepResult res{};
    u32 raw_idx = pt.inf ? 0u : walk_jump_idx_raw(pt.x.v[0], pt.x.v[1], pt.x.v[2], pt.x.v[3], k_mask);
    u32 esc_in = (!is_kangaroo && ((meta & META_ESC_BIT) != 0u)) ? 1u : 0u;
    u32 s = (raw_idx + esc_in) & k_mask;
    const Pt384& R = jump_tbl[s];

    if (pt.inf) {
        res.corner_inf = true;
    } else if (pt.x == R.x) {
        if (pt.y == p384_cpu::p384::neg(R.y) || p384_cpu::is_zero(pt.y)) {
            res.corner_inv = true;
        } else {
            res.corner_dbl = true;
        }
    }

    pt = use_mont ? p384::pt_add_mont(pt, R) : p384::pt_add_std(pt, R);
    if (is_kangaroo && kang_dist && kang_steps) {
        *kang_dist += (*kang_steps)[s];
    }

    u32 sig_nonid = 0u;
    if (!pt.inf && !is_kangaroo) {
        if ((pt.y.v[0] & 1u) != 0u) {
            pt.y = p384_cpu::p384::neg(pt.y);
            sig_nonid = 1u;
        }
    }

    // Update metadata: inf flag, deferred 2-cycle escape, sticky trap, 22-bit Brent
    u32 trap = (meta & META_TRAP_BIT);
    u32 esc_cnt = (meta >> META_ESC_SHIFT) & META_ESC_MASK_5B;
    u32 brent_snap = (meta & META_BRENT_MASK);
    u32 suspect_bit = (meta & META_SUSPECT_BIT);
    u32 queued_bit = (meta & META_QUEUED_BIT);
    u32 next_esc = 0u;

    if (!pt.inf && !is_kangaroo) {
        u32 next_s_raw = walk_jump_idx_raw(pt.x.v[0], pt.x.v[1], pt.x.v[2], pt.x.v[3], k_mask);
        if (sig_nonid && (next_s_raw == s)) {
            next_esc = META_ESC_BIT;
            trap = META_TRAP_BIT;
            esc_cnt = (esc_cnt + 1u) & META_ESC_MASK_5B;
            res.escaped = true;
        }
        if (enable_brent) {
            u32 h22 = walk_brent_hash22(pt.x.v[0], pt.x.v[1], pt.x.v[2], pt.x.v[3]);
            if ((step_num & (brent_snap_period - 1u)) == 1u) {
                brent_snap = h22;
            } else if (h22 == brent_snap) {
                if (!suspect_bit) {
                    suspect_bit = META_SUSPECT_BIT;
                } else if (!queued_bit) {
                    queued_bit = META_QUEUED_BIT;
                    trap = META_TRAP_BIT;
                    res.suspect = true;
                }
            }
        }
    }

    meta = brent_snap | next_esc | trap | (pt.inf ? META_INF_BIT : 0u) | suspect_bit |
           (esc_cnt << META_ESC_SHIFT) | queued_bit;

    if (!pt.inf && ((pt.x.v[0] & dp_mask) == 0u)) {
        res.emitted_dp = true;
        u32 hi16 = walk_xhi_hash16_384(pt.x.v[4], pt.x.v[5], pt.x.v[6], pt.x.v[7],
                                       pt.x.v[8], pt.x.v[9], pt.x.v[10], pt.x.v[11]);
        u32 flags = (pt.y.v[0] & 1u)
                  | ((trap != 0u) ? DP_FLAG_TRAP : 0u)
                  | ((esc_cnt & 0xFFFu) << 4)
                  | (hi16 << 16);
        res.dp = DpRecord{
            pt.x.v[0], pt.x.v[1], pt.x.v[2], pt.x.v[3],
            walker_id, step_num, pt.y.v[0], flags
        };
    }
    return res;
}

// Generic CPU walk step for Ed448-SW (use_mont=false -> Karatsuba; use_mont=true -> Mont224)
inline CpuStepResult cpu_step_ed448(
        Pt448& pt, u32& meta, u32 walker_id, u32 step_num,
        const std::vector<Pt448>& jump_tbl, u32 k_mask,
        u32 dp_mask, bool use_mont, bool is_kangaroo,
        bool enable_brent, u32 brent_snap_period) {
    using namespace p384_walk;
    CpuStepResult res{};
    u32 raw_idx = pt.inf ? 0u : walk_jump_idx_raw(pt.x.v[0], pt.x.v[1], pt.x.v[2], pt.x.v[3], k_mask);
    u32 esc_in = (!is_kangaroo && ((meta & META_ESC_BIT) != 0u)) ? 1u : 0u;
    u32 s = (raw_idx + esc_in) & k_mask;
    const Pt448& R = jump_tbl[s];

    if (pt.inf) {
        res.corner_inf = true;
    } else if (pt.x == R.x) {
        if (pt.y == p384_cpu::ed448::neg(R.y) || p384_cpu::is_zero(pt.y)) {
            res.corner_inv = true;
        } else {
            res.corner_dbl = true;
        }
    }

    pt = use_mont ? ed448::pt_add_mont(pt, R) : ed448::pt_add_std(pt, R);

    u32 sig_nonid = 0u;
    if (!pt.inf && !is_kangaroo) {
        if ((pt.y.v[0] & 1u) != 0u) {
            pt.y = p384_cpu::ed448::neg(pt.y);
            sig_nonid = 1u;
        }
    }

    u32 trap = (meta & META_TRAP_BIT);
    u32 esc_cnt = (meta >> META_ESC_SHIFT) & META_ESC_MASK_5B;
    u32 brent_snap = (meta & META_BRENT_MASK);
    u32 suspect_bit = (meta & META_SUSPECT_BIT);
    u32 queued_bit = (meta & META_QUEUED_BIT);
    u32 next_esc = 0u;

    if (!pt.inf && !is_kangaroo) {
        u32 next_s_raw = walk_jump_idx_raw(pt.x.v[0], pt.x.v[1], pt.x.v[2], pt.x.v[3], k_mask);
        if (sig_nonid && (next_s_raw == s)) {
            next_esc = META_ESC_BIT;
            trap = META_TRAP_BIT;
            esc_cnt = (esc_cnt + 1u) & META_ESC_MASK_5B;
            res.escaped = true;
        }
        if (enable_brent) {
            u32 h22 = walk_brent_hash22(pt.x.v[0], pt.x.v[1], pt.x.v[2], pt.x.v[3]);
            if ((step_num & (brent_snap_period - 1u)) == 1u) {
                brent_snap = h22;
            } else if (h22 == brent_snap) {
                if (!suspect_bit) {
                    suspect_bit = META_SUSPECT_BIT;
                } else if (!queued_bit) {
                    queued_bit = META_QUEUED_BIT;
                    trap = META_TRAP_BIT;
                    res.suspect = true;
                }
            }
        }
    }

    meta = brent_snap | next_esc | trap | (pt.inf ? META_INF_BIT : 0u) | suspect_bit |
           (esc_cnt << META_ESC_SHIFT) | queued_bit;

    if (!pt.inf && ((pt.x.v[0] & dp_mask) == 0u)) {
        res.emitted_dp = true;
        u32 hi16 = walk_xhi_hash16_448(pt.x.v[4], pt.x.v[5], pt.x.v[6],
                                       pt.x.v[7], pt.x.v[8], pt.x.v[9], pt.x.v[10],
                                       pt.x.v[11], pt.x.v[12], pt.x.v[13]);
        u32 flags = (pt.y.v[0] & 1u)
                  | ((trap != 0u) ? DP_FLAG_TRAP : 0u)
                  | ((esc_cnt & 0xFFFu) << 4)
                  | (hi16 << 16);
        res.dp = DpRecord{
            pt.x.v[0], pt.x.v[1], pt.x.v[2], pt.x.v[3],
            walker_id, step_num, pt.y.v[0], flags
        };
    }
    return res;
}

// Generic CPU walk step for BLS12-381 G1 (Montgomery domain + Z/6 GLV canonicalization)
inline CpuStepResult cpu_step_bls381(
        Pt384& pt, u32& meta, u32 walker_id, u32 step_num,
        const std::vector<Pt384>& jump_tbl, u32 k_mask,
        u32 dp_mask, bool is_kangaroo,
        bool enable_brent, u32 brent_snap_period) {
    using namespace p384_walk;
    CpuStepResult res{};
    u32 raw_idx = pt.inf ? 0u : walk_jump_idx_raw(pt.x.v[0], pt.x.v[1], pt.x.v[2], pt.x.v[3], k_mask);
    u32 esc_in = (!is_kangaroo && ((meta & META_ESC_BIT) != 0u)) ? 1u : 0u;
    u32 s = (raw_idx + esc_in) & k_mask;
    const Pt384& R = jump_tbl[s];

    if (pt.inf) {
        res.corner_inf = true;
    } else if (pt.x == R.x) {
        if (pt.y == p384_cpu::bls381::neg(R.y) || p384_cpu::is_zero(pt.y)) {
            res.corner_inv = true;
        } else {
            res.corner_dbl = true;
        }
    }

    pt = bls381::pt_add_mont(pt, R);

    u32 sig_nonid = 0u;
    if (!pt.inf && !is_kangaroo) {
        sig_nonid = bls381::canon_z6_mont(pt);
    }

    u32 trap = (meta & META_TRAP_BIT);
    u32 esc_cnt = (meta >> META_ESC_SHIFT) & META_ESC_MASK_5B;
    u32 brent_snap = (meta & META_BRENT_MASK);
    u32 suspect_bit = (meta & META_SUSPECT_BIT);
    u32 queued_bit = (meta & META_QUEUED_BIT);
    u32 next_esc = 0u;

    if (!pt.inf && !is_kangaroo) {
        u32 next_s_raw = walk_jump_idx_raw(pt.x.v[0], pt.x.v[1], pt.x.v[2], pt.x.v[3], k_mask);
        if (sig_nonid && (next_s_raw == s)) {
            next_esc = META_ESC_BIT;
            trap = META_TRAP_BIT;
            esc_cnt = (esc_cnt + 1u) & META_ESC_MASK_5B;
            res.escaped = true;
        }
        if (enable_brent) {
            u32 h22 = walk_brent_hash22(pt.x.v[0], pt.x.v[1], pt.x.v[2], pt.x.v[3]);
            if ((step_num & (brent_snap_period - 1u)) == 1u) {
                brent_snap = h22;
            } else if (h22 == brent_snap) {
                if (!suspect_bit) {
                    suspect_bit = META_SUSPECT_BIT;
                } else if (!queued_bit) {
                    queued_bit = META_QUEUED_BIT;
                    trap = META_TRAP_BIT;
                    res.suspect = true;
                }
            }
        }
    }

    meta = brent_snap | next_esc | trap | (pt.inf ? META_INF_BIT : 0u) | suspect_bit |
           (esc_cnt << META_ESC_SHIFT) | queued_bit;

    if (!pt.inf && ((pt.x.v[0] & dp_mask) == 0u)) {
        res.emitted_dp = true;
        u32 hi16 = walk_xhi_hash16_384(pt.x.v[4], pt.x.v[5], pt.x.v[6], pt.x.v[7],
                                       pt.x.v[8], pt.x.v[9], pt.x.v[10], pt.x.v[11]);
        u32 flags = (pt.y.v[0] & 1u)
                  | ((trap != 0u) ? DP_FLAG_TRAP : 0u)
                  | ((esc_cnt & 0xFFFu) << 4)
                  | (hi16 << 16);
        res.dp = DpRecord{
            pt.x.v[0], pt.x.v[1], pt.x.v[2], pt.x.v[3],
            walker_id, step_num, pt.y.v[0], flags
        };
    }
    return res;
}

} // namespace p384_ec_cpu
