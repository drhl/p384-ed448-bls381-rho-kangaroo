#pragma once

// Bit-exact C++20 CPU reference field engines for Paper #3 (`p384-ed448-subwarp-rho`):
//   1. NIST P-384 (12x u32 / 6x u64): 128-128-128 Mont, FIPS 186-4 Solinas, generic CIOS, 383S+14M Fermat inv
//   2. Ed448 Goldilocks (14x u32 / 7x u64): 224-224 Mont, Golden-Ratio Karatsuba, Golden Solinas, 447S+13M Fermat inv, birational map
//   3. BLS12-381 G1 (12x u32 / 6x u64): 12x32 & 6x64 CIOS Mont, 378S+82M (w=5) Fermat inv, Z/6 GLV beta-mul
//
// Explicit sloppy [0, 2^k) vs canonical bit-exact [0, p) via branchless 1-pass `csub_p`.

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace p384_cpu {

using u32 = uint32_t;
using i32 = int32_t;
using u64 = uint64_t;
using i64 = int64_t;

#if defined(__SIZEOF_INT128__)
using u128 = unsigned __int128;
#endif

// ============================================================================
// Common limb helpers (little-endian u32 and u64 views)
// ============================================================================

template <size_t N>
struct FeU32 {
    std::array<u32, N> v{};

    bool operator==(const FeU32& o) const { return v == o.v; }
    bool operator!=(const FeU32& o) const { return v != o.v; }
};

template <size_t N64>
struct FeU64 {
    std::array<u64, N64> v{};

    bool operator==(const FeU64& o) const { return v == o.v; }
    bool operator!=(const FeU64& o) const { return v != o.v; }
};

using Fe384 = FeU32<12>;
using Fe448 = FeU32<14>;
using Fe384U64 = FeU64<6>;
using Fe448U64 = FeU64<7>;

template <size_t N>
inline FeU64<N / 2> to_u64(const FeU32<N>& a) {
    FeU64<N / 2> out{};
    for (size_t i = 0; i < N / 2; ++i) {
        out.v[i] = static_cast<u64>(a.v[2 * i]) | (static_cast<u64>(a.v[2 * i + 1]) << 32);
    }
    return out;
}

template <size_t N64>
inline FeU32<N64 * 2> from_u64(const FeU64<N64>& a) {
    FeU32<N64 * 2> out{};
    for (size_t i = 0; i < N64; ++i) {
        out.v[2 * i] = static_cast<u32>(a.v[i] & 0xFFFFFFFFu);
        out.v[2 * i + 1] = static_cast<u32>(a.v[i] >> 32);
    }
    return out;
}

template <size_t N>
inline bool is_zero(const FeU32<N>& a) {
    u32 acc = 0u;
    for (size_t i = 0; i < N; ++i) acc |= a.v[i];
    return acc == 0u;
}

template <size_t N>
inline std::string to_hex(const FeU32<N>& a) {
    std::string s = "0x";
    char buf[9];
    for (size_t i = N; i-- > 0;) {
        std::snprintf(buf, sizeof(buf), "%08x", a.v[i]);
        s += buf;
    }
    return s;
}

inline u32 add32(u32 a, u32 b, u32 c_in, u32& c_out) {
    u64 s = static_cast<u64>(a) + static_cast<u64>(b) + static_cast<u64>(c_in);
    c_out = static_cast<u32>(s >> 32);
    return static_cast<u32>(s);
}

inline u32 sub32(u32 a, u32 b, u32 b_in, u32& b_out) {
    u64 d = static_cast<u64>(a) - static_cast<u64>(b) - static_cast<u64>(b_in);
    b_out = static_cast<u32>((d >> 63) & 1ull);
    return static_cast<u32>(d);
}

template <size_t N>
inline FeU32<N> csub_p(const FeU32<N>& u, const std::array<u32, N>& p) {
    FeU32<N> diff{};
    u32 bw = 0u;
    for (size_t i = 0; i < N; ++i) {
        diff.v[i] = sub32(u.v[i], p[i], bw, bw);
    }
    const u32 mask = (bw == 0u) ? 0xFFFFFFFFu : 0u;
    FeU32<N> out{};
    for (size_t i = 0; i < N; ++i) {
        out.v[i] = (u.v[i] & ~mask) | (diff.v[i] & mask);
    }
    return out;
}

template <size_t N>
inline std::array<u32, 2 * N> schoolbook_mul_u32(const FeU32<N>& a, const FeU32<N>& b) {
    std::array<u32, 2 * N> out{};
    for (size_t i = 0; i < N; ++i) {
        u64 carry = 0ull;
        const u64 ai = a.v[i];
        for (size_t j = 0; j < N; ++j) {
            u64 prod = static_cast<u64>(out[i + j]) + ai * static_cast<u64>(b.v[j]) + carry;
            out[i + j] = static_cast<u32>(prod);
            carry = prod >> 32;
        }
        size_t k = i + N;
        while (carry != 0ull && k < 2 * N) {
            u64 s = static_cast<u64>(out[k]) + carry;
            out[k] = static_cast<u32>(s);
            carry = s >> 32;
            ++k;
        }
    }
    return out;
}

// ============================================================================
// 1. NIST P-384 (secp384r1): p = 2^384 - 2^128 - 2^96 + 2^32 - 1 (12x u32)
// ============================================================================

namespace p384 {

inline constexpr std::array<u32, 12> P = {
    0xffffffffu, 0x00000000u, 0x00000000u, 0xffffffffu,
    0xfffffffeu, 0xffffffffu, 0xffffffffu, 0xffffffffu,
    0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu
};

// Delta = 2^384 - p = R mod p
inline constexpr std::array<u32, 12> DELTA = {
    0x00000001u, 0xffffffffu, 0xffffffffu, 0x00000000u,
    0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u
};

inline constexpr Fe384 R_MONT = {DELTA};

inline constexpr Fe384 R2_MONT = {{
    0x00000001u, 0xfffffffeu, 0x00000000u, 0x00000002u,
    0x00000000u, 0xfffffffeu, 0x00000000u, 0x00000002u,
    0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u
}};

inline constexpr Fe384 ONE_STD = {{1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}};

inline Fe384 csub(const Fe384& a) { return csub_p(a, P); }

// Sloppy [0, 2^384) -> [0, 2^384)
inline Fe384 add_sloppy(const Fe384& a, const Fe384& b) {
    Fe384 s{};
    u32 c = 0u;
    for (size_t i = 0; i < 12; ++i) s.v[i] = add32(a.v[i], b.v[i], c, c);
    for (int pass = 0; pass < 2; ++pass) {
        const u32 mask = 0u - c;
        u32 cf = 0u;
        for (size_t i = 0; i < 12; ++i) s.v[i] = add32(s.v[i], DELTA[i] & mask, cf, cf);
        c = cf;
    }
    return s;
}

inline Fe384 add(const Fe384& a, const Fe384& b) { return csub(add_sloppy(a, b)); }

// Sloppy [0, 2^384) -> [0, 2^384)
inline Fe384 sub_sloppy(const Fe384& a, const Fe384& b) {
    Fe384 d{};
    u32 bw = 0u;
    for (size_t i = 0; i < 12; ++i) d.v[i] = sub32(a.v[i], b.v[i], bw, bw);
    for (int pass = 0; pass < 2; ++pass) {
        const u32 mask = 0u - bw;
        u32 bf = 0u;
        for (size_t i = 0; i < 12; ++i) d.v[i] = sub32(d.v[i], DELTA[i] & mask, bf, bf);
        bw = bf;
    }
    return d;
}

inline Fe384 sub(const Fe384& a, const Fe384& b) { return csub(sub_sloppy(a, b)); }

inline Fe384 neg(const Fe384& a) {
    Fe384 ac = csub(a);
    if (is_zero(ac)) return ac;
    Fe384 out{};
    u32 bw = 0u;
    for (size_t i = 0; i < 12; ++i) out.v[i] = sub32(P[i], ac.v[i], bw, bw);
    return out;
}

// 128-128-128 zero-multiply-reduction Montgomery reducer: 24x u32 -> sloppy [0, 2^384)
inline Fe384 mont_red768_sloppy(const std::array<u32, 24>& t) {
    std::array<u32, 24> w = t;
    u32 w_top = 0u;
    for (size_t r = 0; r < 3; ++r) {
        const size_t off = 4 * r;
        const u32 t0 = w[off + 0];
        const u32 t1 = w[off + 1];
        const u32 t2 = w[off + 2];
        const u32 t3 = w[off + 3];

        // Q = T_lo * (1 + 2^32 + 2^64) mod 2^128
        u32 c1 = 0u, c2 = 0u, d2 = 0u, tmp = 0u;
        const u32 q0 = t0;
        const u32 q1 = add32(t1, t0, 0u, c1);
        const u32 u2 = add32(t2, t1, c1, c2);
        const u32 u3 = add32(t3, t2, c2, tmp);
        const u32 q2 = add32(u2, t0, 0u, d2);
        const u32 q3 = add32(u3, t1, d2, tmp);

        // Boundary carries cp and cn
        u32 k1 = 0u, k2 = 0u, cp = 0u, cn = 0u;
        (void)add32(t1, q0, 0u, k1);
        (void)add32(t2, q1, k1, k2);
        (void)add32(t3, q2, k2, cp);
        (void)add32(q3, q0, 0u, cn);

        // (p0, p1) = q3 - cn + cp (borrow-free)
        u32 p1 = 0u;
        const u32 p0 = add32(q3 - cn, cp, 0u, p1);

        // R[0..4] = Q + (Q >> 32)
        u32 rc = 0u;
        const u32 r0 = add32(q0, q1, 0u, rc);
        const u32 r1 = add32(q1, q2, rc, rc);
        const u32 r2 = add32(q2, q3, rc, rc);
        const u32 r3 = add32(q3, 0u, rc, rc);
        const u32 r4 = rc;

        // S[0..11] = (Q * p_384 + T_lo) >> 128
        std::array<u32, 12> s{};
        u32 bw = 0u;
        s[0] = sub32(p0, r0, 0u, bw);
        s[1] = sub32(p1, r1, bw, bw);
        s[2] = sub32(0u, r2, bw, bw);
        s[3] = sub32(0u, r3, bw, bw);
        s[4] = sub32(0u, r4, bw, bw);
        const u32 fill = 0u - bw;
        s[5] = fill;
        s[6] = fill;
        s[7] = fill;
        s[8] = sub32(q0, 0u, bw, bw);
        s[9] = sub32(q1, 0u, bw, bw);
        s[10] = sub32(q2, 0u, bw, bw);
        s[11] = sub32(q3, 0u, bw, bw);

        // Accumulate S[0..11] into w[off+4 .. off+15] and propagate to w[23], w_top
        u32 carry = 0u;
        for (size_t i = 0; i < 12; ++i) {
            w[off + 4 + i] = add32(w[off + 4 + i], s[i], carry, carry);
        }
        for (size_t idx = off + 16; idx < 24 && carry != 0u; ++idx) {
            w[idx] = add32(w[idx], 0u, carry, carry);
        }
        w_top += carry;
    }

    Fe384 res{};
    const u32 mask = 0u - w_top;
    u32 carry = 0u;
    for (size_t i = 0; i < 12; ++i) {
        res.v[i] = add32(w[12 + i], DELTA[i] & mask, carry, carry);
    }
    return res;
}

inline Fe384 mul_mont128_sloppy(const Fe384& a, const Fe384& b) {
    return mont_red768_sloppy(schoolbook_mul_u32(a, b));
}

inline Fe384 mul_mont128(const Fe384& a, const Fe384& b) {
    return csub(mul_mont128_sloppy(a, b));
}

inline Fe384 sqr_mont128_sloppy(const Fe384& a) {
    return mont_red768_sloppy(schoolbook_mul_u32(a, a));
}

inline Fe384 sqr_mont128(const Fe384& a) {
    return csub(sqr_mont128_sloppy(a));
}

// Controlled FIPS 186-4 Solinas reducer: 24x u32 -> canonical [0, p_384)
inline Fe384 solinas_red768_sloppy(const std::array<u32, 24>& c) {
    // 3 * p_384 bias ensures non-negative signed sum k in [0, 7]
    static constexpr u32 BIAS[13] = {
        0xfffffffdu, 0x00000002u, 0x00000000u, 0xfffffffdu,
        0xfffffffcu, 0xffffffffu, 0xffffffffu, 0xffffffffu,
        0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0x00000002u
    };
    const u32 s2[12]  = {0u, 0u, 0u, 0u, c[21], c[22], c[23], 0u, 0u, 0u, 0u, 0u};
    const u32 s4[12]  = {c[21], c[22], c[23], c[12], c[13], c[14], c[15], c[16], c[17], c[18], c[19], c[20]};
    const u32 s5[12]  = {0u, c[23], 0u, c[20], c[12], c[13], c[14], c[15], c[16], c[17], c[18], c[19]};
    const u32 s6[12]  = {0u, 0u, 0u, 0u, c[20], c[21], c[22], c[23], 0u, 0u, 0u, 0u};
    const u32 s7[12]  = {c[20], 0u, 0u, c[21], c[22], c[23], 0u, 0u, 0u, 0u, 0u, 0u};
    const u32 s8[12]  = {c[23], c[12], c[13], c[14], c[15], c[16], c[17], c[18], c[19], c[20], c[21], c[22]};
    const u32 s9[12]  = {0u, c[20], c[21], c[22], c[23], 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    const u32 s10[12] = {0u, 0u, 0u, c[23], c[23], 0u, 0u, 0u, 0u, 0u, 0u, 0u};

    Fe384 out{};
    i64 acc = 0;
    for (size_t i = 0; i < 12; ++i) {
        acc += static_cast<i64>(BIAS[i])
             + static_cast<i64>(c[i])
             + 2 * static_cast<i64>(s2[i])
             + static_cast<i64>(c[12 + i])
             + static_cast<i64>(s4[i])
             + static_cast<i64>(s5[i])
             + static_cast<i64>(s6[i])
             + static_cast<i64>(s7[i])
             - static_cast<i64>(s8[i])
             - static_cast<i64>(s9[i])
             - static_cast<i64>(s10[i]);
        out.v[i] = static_cast<u32>(acc & 0xFFFFFFFFll);
        acc >>= 32;
    }
    const u32 k = static_cast<u32>(acc + static_cast<i64>(BIAS[12]));
    const u32 m = (k != 0u) ? 1u : 0u;
    const u32 mask = 0u - m;
    const u32 d[5] = {k, 0u - k, mask, k - m, k};
    u32 carry = 0u;
    for (size_t i = 0; i < 12; ++i) {
        out.v[i] = add32(out.v[i], (i < 5) ? d[i] : 0u, carry, carry);
    }
    const u32 mask2 = 0u - carry;
    u32 c2 = 0u;
    for (size_t i = 0; i < 12; ++i) {
        out.v[i] = add32(out.v[i], DELTA[i] & mask2, c2, c2);
    }
    return out;
}

inline Fe384 mul_solinas(const Fe384& a, const Fe384& b) {
    return csub(solinas_red768_sloppy(schoolbook_mul_u32(a, b)));
}

inline Fe384 sqr_solinas(const Fe384& a) {
    return csub(solinas_red768_sloppy(schoolbook_mul_u32(a, a)));
}

// Controlled generic 12x u32 CIOS Montgomery multiplication (n0 = 1)
inline Fe384 mul_cios(const Fe384& a, const Fe384& b) {
    std::array<u32, 14> t{};
    for (size_t i = 0; i < 12; ++i) {
        u64 c = 0ull;
        const u64 bi = b.v[i];
        for (size_t j = 0; j < 12; ++j) {
            u64 prod = static_cast<u64>(t[j]) + static_cast<u64>(a.v[j]) * bi + c;
            t[j] = static_cast<u32>(prod);
            c = prod >> 32;
        }
        u64 s = static_cast<u64>(t[12]) + c;
        t[12] = static_cast<u32>(s);
        t[13] = static_cast<u32>(s >> 32);

        const u64 m = t[0]; // -p^{-1} mod 2^32 == 1
        u64 p0 = static_cast<u64>(t[0]) + m * static_cast<u64>(P[0]);
        c = p0 >> 32;
        for (size_t j = 1; j < 12; ++j) {
            u64 prod = static_cast<u64>(t[j]) + m * static_cast<u64>(P[j]) + c;
            t[j - 1] = static_cast<u32>(prod);
            c = prod >> 32;
        }
        s = static_cast<u64>(t[12]) + c;
        t[11] = static_cast<u32>(s);
        t[12] = t[13] + static_cast<u32>(s >> 32);
        t[13] = 0u;
    }
    Fe384 out{};
    const u32 mask = 0u - t[12];
    u32 carry = 0u;
    for (size_t i = 0; i < 12; ++i) {
        out.v[i] = add32(t[i], DELTA[i] & mask, carry, carry);
    }
    return csub(out);
}

inline Fe384 sqr_cios(const Fe384& a) { return mul_cios(a, a); }

inline Fe384 to_mont(const Fe384& a) { return mul_mont128(a, R2_MONT); }

inline Fe384 from_mont(const Fe384& a) {
    std::array<u32, 24> t{};
    for (size_t i = 0; i < 12; ++i) t[i] = a.v[i];
    return csub(mont_red768_sloppy(t));
}

// Verified short 383S + 14M Fermat inversion chain for p_384 - 2 (in Montgomery domain)
inline Fe384 inv_mont(const Fe384& a) {
    auto sqrn = [](Fe384 x, int n) {
        for (int i = 0; i < n; ++i) x = sqr_mont128_sloppy(x);
        return x;
    };
    Fe384 x1   = a;
    Fe384 x2   = mul_mont128_sloppy(sqrn(x1, 1), x1);
    Fe384 x3   = mul_mont128_sloppy(sqrn(x2, 1), x1);
    Fe384 x6   = mul_mont128_sloppy(sqrn(x3, 3), x3);
    Fe384 x12  = mul_mont128_sloppy(sqrn(x6, 6), x6);
    Fe384 x15  = mul_mont128_sloppy(sqrn(x12, 3), x3);
    Fe384 x30  = mul_mont128_sloppy(sqrn(x15, 15), x15);
    Fe384 x60  = mul_mont128_sloppy(sqrn(x30, 30), x30);
    Fe384 x120 = mul_mont128_sloppy(sqrn(x60, 60), x60);
    Fe384 x240 = mul_mont128_sloppy(sqrn(x120, 120), x120);
    Fe384 x255 = mul_mont128_sloppy(sqrn(x240, 15), x15);
    Fe384 t1   = mul_mont128_sloppy(sqrn(x255, 31), x30);
    Fe384 t2   = mul_mont128_sloppy(sqrn(t1, 2), x2);
    Fe384 t3   = mul_mont128_sloppy(sqrn(t2, 94), x30);
    Fe384 out  = mul_mont128_sloppy(sqrn(t3, 2), x1);
    return csub(out);
}

inline Fe384 inv_std(const Fe384& a) {
    return from_mont(inv_mont(to_mont(a)));
}

} // namespace p384

// ============================================================================
// 2. Ed448 Goldilocks: p = 2^448 - 2^224 - 1 (14x u32 / 7x u64)
// ============================================================================

namespace ed448 {

inline constexpr std::array<u32, 14> P = {
    0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu,
    0xffffffffu, 0xffffffffu, 0xffffffffu, 0xfffffffeu,
    0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu,
    0xffffffffu, 0xffffffffu
};

// Delta = 2^448 - p = 2^224 + 1 = R mod p
inline constexpr std::array<u32, 14> DELTA = {
    0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u
};

inline constexpr Fe448 R_MONT = {DELTA};

// R^2 mod p = 3 * 2^224 + 2
inline constexpr Fe448 R2_MONT = {{
    0x00000002u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000003u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u
}};

inline constexpr Fe448 ONE_STD = {{1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}};

inline constexpr Fe448U64 B_MONT_U64 = {{
    0x7b22132735d4a306ull, 0x904a69686ce48725ull, 0x3a4fa0353db79b12ull,
    0x9f330038b669e129ull, 0xa26c072ddd8b9668ull, 0xce12c94e03b1c34aull,
    0x4d30682d2bcba656ull
}};
inline constexpr Fe448U64 INV_B_MONT_U64 = {{
    0x000000000000262aull, 0x0000000000000000ull, 0x0000000000000000ull,
    0xffffffff80000000ull, 0xffffffffffffffffull, 0xffffffffffffffffull,
    0x7fffffffffffffffull
}};
inline constexpr Fe448U64 SHIFT_U64 = {{
    0xffffffffffffe68eull, 0xffffffffffffffffull, 0xffffffffffffffffull,
    0xaaaaaaa9ffffffffull, 0xaaaaaaaaaaaaaaaaull, 0xaaaaaaaaaaaaaaaaull,
    0xaaaaaaaaaaaaaaaaull
}};
inline constexpr Fe448U64 SHIFT_MONT_U64 = {{
    0x290b5bb7bc9c3656ull, 0x856e2322cef6d7b7ull, 0xbe1a8abc69e7de5bull,
    0x8a66556792234b0dull, 0x8b7957b9f483dccdull, 0x44b0edc4abe5ebc3ull,
    0xc465780f0e993772ull
}};
inline constexpr Fe448U64 A_SW_U64 = {{
    0xfffffffffe1aa688ull, 0xffffffffffffffffull, 0xffffffffffffffffull,
    0xaaaaaaa9bfffffffull, 0xaaaaaaaaaaaaaaaaull, 0xaaaaaaaaaaaaaaaaull,
    0xeaaaaaaaaaaaaaaaull
}};
inline constexpr Fe448U64 B_SW_U64 = {{
    0x1c71c72c8b0970fcull, 0x71c71c71c71c71c7ull, 0xc71c71c71c71c71cull,
    0xb425ed0971c71c71ull, 0x25ed097b425ed097ull, 0xed097b425ed097b4ull,
    0x097b425ed097b425ull
}};
inline constexpr Fe448U64 BX_U64 = {{
    0x2626a82bc70cc05eull, 0x433b80e18b00938eull, 0x12ae1af72ab66511ull,
    0xea6de324a3d3a464ull, 0x9e146570470f1767ull, 0x221d15a622bf36daull,
    0x4f1970c66bed0dedull
}};
inline constexpr Fe448U64 BY_U64 = {{
    0x9808795bf230fa14ull, 0xfdbd132c4ed7c8adull, 0x3ad3ff1ce67c39c4ull,
    0x87789c1e05a0c2d7ull, 0x4bea73736ca39840ull, 0x8876203756c9c762ull,
    0x693f46716eb6bc24ull
}};

inline Fe448 csub(const Fe448& a) { return csub_p(a, P); }

inline Fe448 add_sloppy(const Fe448& a, const Fe448& b) {
    Fe448 s{};
    u32 c = 0u;
    for (size_t i = 0; i < 14; ++i) s.v[i] = add32(a.v[i], b.v[i], c, c);
    for (int pass = 0; pass < 2; ++pass) {
        u32 cf = c;
        for (size_t i = 0; i < 7; ++i) s.v[i] = add32(s.v[i], 0u, cf, cf);
        u32 ch = c + cf;
        for (size_t i = 7; i < 14; ++i) {
            u64 sum = static_cast<u64>(s.v[i]) + ch;
            s.v[i] = static_cast<u32>(sum);
            ch = static_cast<u32>(sum >> 32);
        }
        c = ch;
    }
    return s;
}

inline Fe448 add(const Fe448& a, const Fe448& b) { return csub(add_sloppy(a, b)); }

inline Fe448 sub_sloppy(const Fe448& a, const Fe448& b) {
    Fe448 d{};
    u32 bw = 0u;
    for (size_t i = 0; i < 14; ++i) d.v[i] = sub32(a.v[i], b.v[i], bw, bw);
    for (int pass = 0; pass < 2; ++pass) {
        u32 bf = bw;
        for (size_t i = 0; i < 7; ++i) d.v[i] = sub32(d.v[i], 0u, bf, bf);
        u32 bh = bw + bf;
        for (size_t i = 7; i < 14; ++i) {
            u64 diff = static_cast<u64>(d.v[i]) - bh;
            d.v[i] = static_cast<u32>(diff);
            bh = static_cast<u32>((diff >> 63) & 1ull);
        }
        bw = bh;
    }
    return d;
}

inline Fe448 sub(const Fe448& a, const Fe448& b) { return csub(sub_sloppy(a, b)); }

inline Fe448 neg(const Fe448& a) {
    Fe448 ac = csub(a);
    if (is_zero(ac)) return ac;
    Fe448 out{};
    u32 bw = 0u;
    for (size_t i = 0; i < 14; ++i) out.v[i] = sub32(P[i], ac.v[i], bw, bw);
    return out;
}

// 2-block radix-2^224 (`224-224`) zero-multiply-reduction Montgomery reducer
inline Fe448 mont_red896_sloppy(const std::array<u32, 28>& t) {
    std::array<u32, 28> w = t;
    u32 w_top = 0u;
    for (size_t r = 0; r < 2; ++r) {
        const size_t off = 7 * r;
        std::array<u32, 14> s{};
        u32 bw = 0u;
        for (size_t i = 0; i < 7; ++i) s[i] = sub32(0u, w[off + i], bw, bw);
        for (size_t i = 0; i < 7; ++i) s[7 + i] = sub32(w[off + i], 0u, bw, bw);

        u32 carry = 0u;
        for (size_t i = 0; i < 14; ++i) {
            w[off + 7 + i] = add32(w[off + 7 + i], s[i], carry, carry);
        }
        for (size_t idx = off + 21; idx < 28 && carry != 0u; ++idx) {
            w[idx] = add32(w[idx], 0u, carry, carry);
        }
        w_top += carry;
    }
    Fe448 res{};
    u32 c = w_top;
    for (size_t i = 0; i < 7; ++i) res.v[i] = add32(w[14 + i], 0u, c, c);
    u32 ch = w_top + c;
    for (size_t i = 7; i < 14; ++i) {
        u64 sum = static_cast<u64>(w[14 + i]) + ch;
        res.v[i] = static_cast<u32>(sum);
        ch = static_cast<u32>(sum >> 32);
    }
    return res;
}

inline Fe448 mul_mont224_sloppy(const Fe448& a, const Fe448& b) {
    return mont_red896_sloppy(schoolbook_mul_u32(a, b));
}

inline Fe448 mul_mont224(const Fe448& a, const Fe448& b) {
    return csub(mul_mont224_sloppy(a, b));
}

inline Fe448 sqr_mont224_sloppy(const Fe448& a) {
    return mont_red896_sloppy(schoolbook_mul_u32(a, a));
}

inline Fe448 sqr_mont224(const Fe448& a) {
    return csub(sqr_mont224_sloppy(a));
}

// 2-half Golden-Ratio Karatsuba multiplication mod p_448 (14x u32 = 7 + 7 limbs)
inline Fe448 mul_karatsuba_sloppy(const Fe448& a, const Fe448& b) {
    FeU32<7> a0{}, a1{}, b0{}, b1{}, sa{}, sb{};
    for (size_t i = 0; i < 7; ++i) {
        a0.v[i] = a.v[i];
        a1.v[i] = a.v[7 + i];
        b0.v[i] = b.v[i];
        b1.v[i] = b.v[7 + i];
    }
    auto p0 = schoolbook_mul_u32(a0, b0);
    auto p1 = schoolbook_mul_u32(a1, b1);

    u32 ca = 0u, cb = 0u;
    for (size_t i = 0; i < 7; ++i) sa.v[i] = add32(a0.v[i], a1.v[i], ca, ca);
    for (size_t i = 0; i < 7; ++i) sb.v[i] = add32(b0.v[i], b1.v[i], cb, cb);

    auto p2 = schoolbook_mul_u32(sa, sb);
    u32 p2_top = 0u;
    if (ca) {
        u32 c = 0u;
        for (size_t i = 0; i < 7; ++i) p2[7 + i] = add32(p2[7 + i], sb.v[i], c, c);
        p2_top += c;
    }
    if (cb) {
        u32 c = 0u;
        for (size_t i = 0; i < 7; ++i) p2[7 + i] = add32(p2[7 + i], sa.v[i], c, c);
        p2_top += c;
    }
    if (ca && cb) p2_top += 1u;

    std::array<u32, 14> u_all{};
    u32 u2 = 0u;
    for (size_t i = 0; i < 14; ++i) u_all[i] = add32(p0[i], p1[i], u2, u2);

    std::array<u32, 14> v_all{};
    u32 bw = 0u;
    for (size_t i = 0; i < 14; ++i) v_all[i] = sub32(p2[i], p0[i], bw, bw);
    const u32 v2 = p2_top - bw;

    Fe448 out{};
    u64 c = static_cast<u64>(u2) + static_cast<u64>(v2);
    for (size_t i = 0; i < 7; ++i) {
        u64 s = static_cast<u64>(u_all[i]) + static_cast<u64>(v_all[7 + i]) + c;
        out.v[i] = static_cast<u32>(s);
        c = s >> 32;
    }
    c += static_cast<u64>(u2) + 2ull * static_cast<u64>(v2);
    for (size_t i = 0; i < 7; ++i) {
        u64 s = static_cast<u64>(u_all[7 + i]) + static_cast<u64>(v_all[i])
              + static_cast<u64>(v_all[7 + i]) + c;
        out.v[7 + i] = static_cast<u32>(s);
        c = s >> 32;
    }
    const u32 c_h = static_cast<u32>(c);

    // Fold c_h * (phi + 1)
    u64 cf = c_h;
    for (size_t i = 0; i < 7; ++i) {
        u64 s = static_cast<u64>(out.v[i]) + cf;
        out.v[i] = static_cast<u32>(s);
        cf = s >> 32;
    }
    cf += c_h;
    for (size_t i = 7; i < 14; ++i) {
        u64 s = static_cast<u64>(out.v[i]) + cf;
        out.v[i] = static_cast<u32>(s);
        cf = s >> 32;
    }
    const u32 c_f = static_cast<u32>(cf);

    // Second fold c_f * (phi + 1), guaranteed carry-free
    cf = c_f;
    for (size_t i = 0; i < 7; ++i) {
        u64 s = static_cast<u64>(out.v[i]) + cf;
        out.v[i] = static_cast<u32>(s);
        cf = s >> 32;
    }
    cf += c_f;
    for (size_t i = 7; i < 14; ++i) {
        u64 s = static_cast<u64>(out.v[i]) + cf;
        out.v[i] = static_cast<u32>(s);
        cf = s >> 32;
    }
    return out;
}

inline Fe448 mul_karatsuba(const Fe448& a, const Fe448& b) { return csub(mul_karatsuba_sloppy(a, b)); }
inline Fe448 sqr_karatsuba(const Fe448& a) { return csub(mul_karatsuba_sloppy(a, a)); }

// Golden Solinas reducer: 28x u32 -> sloppy [0, 2^448)
inline Fe448 solinas_red896_sloppy(const std::array<u32, 28>& c) {
    Fe448 out{};
    u64 carry = 0ull;
    for (size_t i = 0; i < 7; ++i) {
        u64 s = static_cast<u64>(c[i]) + static_cast<u64>(c[14 + i]) + static_cast<u64>(c[21 + i]) + carry;
        out.v[i] = static_cast<u32>(s);
        carry = s >> 32;
    }
    for (size_t i = 0; i < 7; ++i) {
        u64 s = static_cast<u64>(c[7 + i]) + static_cast<u64>(c[14 + i])
              + 2ull * static_cast<u64>(c[21 + i]) + carry;
        out.v[7 + i] = static_cast<u32>(s);
        carry = s >> 32;
    }
    u32 ch = static_cast<u32>(carry);
    for (int pass = 0; pass < 2; ++pass) {
        u64 cf = ch;
        for (size_t i = 0; i < 7; ++i) {
            u64 s = static_cast<u64>(out.v[i]) + cf;
            out.v[i] = static_cast<u32>(s);
            cf = s >> 32;
        }
        cf += ch;
        for (size_t i = 7; i < 14; ++i) {
            u64 s = static_cast<u64>(out.v[i]) + cf;
            out.v[i] = static_cast<u32>(s);
            cf = s >> 32;
        }
        ch = static_cast<u32>(cf);
    }
    return out;
}

inline Fe448 mul_solinas(const Fe448& a, const Fe448& b) {
    return csub(solinas_red896_sloppy(schoolbook_mul_u32(a, b)));
}

inline Fe448 sqr_solinas(const Fe448& a) {
    return csub(solinas_red896_sloppy(schoolbook_mul_u32(a, a)));
}

inline Fe448 to_mont(const Fe448& a) { return mul_mont224(a, R2_MONT); }

inline Fe448 from_mont(const Fe448& a) {
    std::array<u32, 28> t{};
    for (size_t i = 0; i < 14; ++i) t[i] = a.v[i];
    return csub(mont_red896_sloppy(t));
}

// Verified short 447S + 13M Fermat inversion chain for p_448 - 2 (standard domain)
inline Fe448 inv_std(const Fe448& a) {
    auto sqrn = [](Fe448 x, int n) {
        for (int i = 0; i < n; ++i) x = mul_karatsuba_sloppy(x, x);
        return x;
    };
    Fe448 x1   = a;
    Fe448 x2   = mul_karatsuba_sloppy(sqrn(x1, 1), x1);
    Fe448 x3   = mul_karatsuba_sloppy(sqrn(x2, 1), x1);
    Fe448 x6   = mul_karatsuba_sloppy(sqrn(x3, 3), x3);
    Fe448 x9   = mul_karatsuba_sloppy(sqrn(x6, 3), x3);
    Fe448 x18  = mul_karatsuba_sloppy(sqrn(x9, 9), x9);
    Fe448 x36  = mul_karatsuba_sloppy(sqrn(x18, 18), x18);
    Fe448 x37  = mul_karatsuba_sloppy(sqrn(x36, 1), x1);
    Fe448 x74  = mul_karatsuba_sloppy(sqrn(x37, 37), x37);
    Fe448 x111 = mul_karatsuba_sloppy(sqrn(x74, 37), x37);
    Fe448 x222 = mul_karatsuba_sloppy(sqrn(x111, 111), x111);
    Fe448 x223 = mul_karatsuba_sloppy(sqrn(x222, 1), x1);
    Fe448 t    = mul_karatsuba_sloppy(sqrn(x223, 223), x222);
    Fe448 out  = mul_karatsuba_sloppy(sqrn(t, 2), x1);
    return csub(out);
}

inline Fe448 inv_mont(const Fe448& a) {
    auto sqrn = [](Fe448 x, int n) {
        for (int i = 0; i < n; ++i) x = sqr_mont224_sloppy(x);
        return x;
    };
    Fe448 x1   = a;
    Fe448 x2   = mul_mont224_sloppy(sqrn(x1, 1), x1);
    Fe448 x3   = mul_mont224_sloppy(sqrn(x2, 1), x1);
    Fe448 x6   = mul_mont224_sloppy(sqrn(x3, 3), x3);
    Fe448 x9   = mul_mont224_sloppy(sqrn(x6, 3), x3);
    Fe448 x18  = mul_mont224_sloppy(sqrn(x9, 9), x9);
    Fe448 x36  = mul_mont224_sloppy(sqrn(x18, 18), x18);
    Fe448 x37  = mul_mont224_sloppy(sqrn(x36, 1), x1);
    Fe448 x74  = mul_mont224_sloppy(sqrn(x37, 37), x37);
    Fe448 x111 = mul_mont224_sloppy(sqrn(x74, 37), x37);
    Fe448 x222 = mul_mont224_sloppy(sqrn(x111, 111), x111);
    Fe448 x223 = mul_mont224_sloppy(sqrn(x222, 1), x1);
    Fe448 t    = mul_mont224_sloppy(sqrn(x223, 223), x222);
    Fe448 out  = mul_mont224_sloppy(sqrn(t, 2), x1);
    return csub(out);
}

// Zero-sqrt birational map: Untwisted Edwards448 <-> Short Weierstrass
struct Point448 {
    Fe448 x{};
    Fe448 y{};
    bool inf = false;
};

inline Point448 ed448_to_sw(const Point448& pt) {
    if (is_zero(pt.x) && pt.y == ONE_STD) return Point448{{}, {}, true};
    const Fe448 inv_b_mont = from_u64(INV_B_MONT_U64);
    const Fe448 shift = from_u64(SHIFT_U64);
    Fe448 num = add(ONE_STD, pt.y);
    Fe448 den = sub(ONE_STD, pt.y);
    Fe448 u = mul_karatsuba(num, inv_std(den));
    Fe448 v = mul_karatsuba(u, inv_std(pt.x));
    Fe448 x_sw = add(mul_karatsuba(u, inv_b_mont), shift);
    Fe448 y_sw = mul_karatsuba(v, inv_b_mont);
    return Point448{x_sw, y_sw, false};
}

inline Point448 sw_to_ed448(const Point448& pt) {
    if (pt.inf) return Point448{{}, ONE_STD, false};
    const Fe448 b_mont = from_u64(B_MONT_U64);
    const Fe448 shift_mont = from_u64(SHIFT_MONT_U64);
    Fe448 u = sub(mul_karatsuba(b_mont, pt.x), shift_mont);
    Fe448 v = mul_karatsuba(b_mont, pt.y);
    Fe448 x = mul_karatsuba(u, inv_std(v));
    Fe448 y = mul_karatsuba(sub(u, ONE_STD), inv_std(add(u, ONE_STD)));
    return Point448{x, y, false};
}

} // namespace ed448

// ============================================================================
// 3. BLS12-381 G1: 381-bit prime (12x u32 / 6x u64), Z/6 GLV
// ============================================================================

namespace bls381 {

inline constexpr std::array<u32, 12> P = {
    0xffffaaabu, 0xb9feffffu, 0xb153ffffu, 0x1eabfffeu,
    0xf6b0f624u, 0x6730d2a0u, 0xf38512bfu, 0x64774b84u,
    0x434bacd7u, 0x4b1ba7b6u, 0x397fe69au, 0x1a0111eau
};

inline constexpr std::array<u64, 6> P_U64 = {
    0xb9feffffffffaaabull, 0x1eabfffeb153ffffull, 0x6730d2a0f6b0f624ull,
    0x64774b84f38512bfull, 0x4b1ba7b6434bacd7ull, 0x1a0111ea397fe69aull
};

inline constexpr u32 N0_U32 = 0xfffcfffdu;
inline constexpr u64 N0_U64 = 0x89f3fffcfffcfffdull;

inline constexpr Fe384 R_MONT = {{
    0x0002fffdu, 0x76090000u, 0xc40c0002u, 0xebf4000bu,
    0x53c758bau, 0x5f489857u, 0x70525745u, 0x77ce5853u,
    0xa256ec6du, 0x5c071a97u, 0xfa80e493u, 0x15f65ec3u
}};

inline constexpr Fe384 R2_MONT = {{
    0x1c341746u, 0xf4df1f34u, 0x09d104f1u, 0x0a76e6a6u,
    0x4c95b6d5u, 0x8de5476cu, 0x939d83c0u, 0x67eb88a9u,
    0xb519952du, 0x9a793e85u, 0x92cae3aau, 0x11988fe5u
}};

inline constexpr Fe384 BETA_STD = {{
    0x0000aaacu, 0x8bfd0000u, 0x4f49fffdu, 0x409427ebu,
    0x0fb85f9bu, 0x897d2965u, 0x89759ad4u, 0xaa0d857du,
    0x63d4de85u, 0xec024086u, 0x397fe699u, 0x1a0111eau
}};

inline constexpr Fe384 BETA_MONT = {{
    0x8671f071u, 0xcd03c9e4u, 0x1fcda5d2u, 0x5dab2246u,
    0xd3851b95u, 0x587042afu, 0x01bacb9eu, 0x8eb60ebeu,
    0x83d050d2u, 0x03f97d6eu, 0x54638741u, 0x18f02065u
}};

inline Fe384 csub(const Fe384& a) { return csub_p(a, P); }

// Inputs in [0, p): sum < 2p < 2^382, so 1-pass csub is exact!
inline Fe384 add(const Fe384& a, const Fe384& b) {
    Fe384 s{};
    u32 c = 0u;
    for (size_t i = 0; i < 12; ++i) s.v[i] = add32(a.v[i], b.v[i], c, c);
    return csub(s);
}

// Inputs in [0, p): on borrow, add p once -> canonical [0, p)
inline Fe384 sub(const Fe384& a, const Fe384& b) {
    Fe384 d{};
    u32 bw = 0u;
    for (size_t i = 0; i < 12; ++i) d.v[i] = sub32(a.v[i], b.v[i], bw, bw);
    const u32 mask = 0u - bw;
    u32 c = 0u;
    for (size_t i = 0; i < 12; ++i) d.v[i] = add32(d.v[i], P[i] & mask, c, c);
    return d;
}

inline Fe384 neg(const Fe384& a) {
    Fe384 ac = csub(a);
    if (is_zero(ac)) return ac;
    Fe384 out{};
    u32 bw = 0u;
    for (size_t i = 0; i < 12; ++i) out.v[i] = sub32(P[i], ac.v[i], bw, bw);
    return out;
}

// 12x u32 CIOS Montgomery multiplication -> canonical [0, p_381)
inline Fe384 mul_cios(const Fe384& a, const Fe384& b) {
    std::array<u32, 13> t{};
    for (size_t i = 0; i < 12; ++i) {
        u64 c = 0ull;
        const u64 bi = b.v[i];
        for (size_t j = 0; j < 12; ++j) {
            u64 prod = static_cast<u64>(t[j]) + static_cast<u64>(a.v[j]) * bi + c;
            t[j] = static_cast<u32>(prod);
            c = prod >> 32;
        }
        t[12] = static_cast<u32>(static_cast<u64>(t[12]) + c);

        const u64 m = static_cast<u32>(t[0] * N0_U32);
        u64 p0 = static_cast<u64>(t[0]) + m * static_cast<u64>(P[0]);
        c = p0 >> 32;
        for (size_t j = 1; j < 12; ++j) {
            u64 prod = static_cast<u64>(t[j]) + m * static_cast<u64>(P[j]) + c;
            t[j - 1] = static_cast<u32>(prod);
            c = prod >> 32;
        }
        u64 s = static_cast<u64>(t[12]) + c;
        t[11] = static_cast<u32>(s);
        t[12] = static_cast<u32>(s >> 32);
    }
    Fe384 out{};
    for (size_t i = 0; i < 12; ++i) out.v[i] = t[i];
    return csub(out);
}

inline Fe384 sqr_cios(const Fe384& a) { return mul_cios(a, a); }

#if defined(__SIZEOF_INT128__)
// 6x u64 CIOS Montgomery multiplication (leverages x86-64 BMI2/ADX mulx/adcx/adox)
inline Fe384U64 mul_cios_u64(const Fe384U64& a, const Fe384U64& b) {
    std::array<u64, 7> t{};
    for (size_t i = 0; i < 6; ++i) {
        u128 c = 0;
        const u128 bi = b.v[i];
        for (size_t j = 0; j < 6; ++j) {
            u128 prod = static_cast<u128>(t[j]) + static_cast<u128>(a.v[j]) * bi + c;
            t[j] = static_cast<u64>(prod);
            c = prod >> 64;
        }
        t[6] += static_cast<u64>(c);

        const u128 m = static_cast<u64>(t[0] * N0_U64);
        u128 p0 = static_cast<u128>(t[0]) + m * static_cast<u128>(P_U64[0]);
        c = p0 >> 64;
        for (size_t j = 1; j < 6; ++j) {
            u128 prod = static_cast<u128>(t[j]) + m * static_cast<u128>(P_U64[j]) + c;
            t[j - 1] = static_cast<u64>(prod);
            c = prod >> 64;
        }
        u128 s = static_cast<u128>(t[6]) + c;
        t[5] = static_cast<u64>(s);
        t[6] = static_cast<u64>(s >> 64);
    }
    Fe384U64 out{};
    for (size_t i = 0; i < 6; ++i) out.v[i] = t[i];
    return to_u64(csub(from_u64(out)));
}
#endif

inline Fe384 to_mont(const Fe384& a) { return mul_cios(a, R2_MONT); }

inline Fe384 from_mont(const Fe384& a) {
    Fe384 one = {{1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}};
    return mul_cios(a, one);
}

inline Fe384 mul_beta_mont(const Fe384& a) { return mul_cios(a, BETA_MONT); }

// Sliding-window w=5 (378S + 82M, 16 odd powers) Fermat inversion in Montgomery domain
inline Fe384 inv_mont(const Fe384& a) {
    // 67-step schedule for p_381 - 2 after initial window 13 (odd index 6)
    struct Step { uint8_t sqrs; uint8_t odd_idx; };
    static constexpr Step SCHED[67] = {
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
    Fe384 odd[16];
    Fe384 a2 = sqr_cios(a);
    odd[0] = a;
    for (int k = 1; k < 16; ++k) {
        odd[k] = mul_cios(odd[k - 1], a2);
    }
    Fe384 res = odd[6]; // INIT 13 = 2*6 + 1
    for (const auto& st : SCHED) {
        for (int s = 0; s < st.sqrs; ++s) res = sqr_cios(res);
        res = mul_cios(res, odd[st.odd_idx]);
    }
    return csub(res);
}

inline Fe384 inv_std(const Fe384& a) {
    return from_mont(inv_mont(to_mont(a)));
}

} // namespace bls381

} // namespace p384_cpu
