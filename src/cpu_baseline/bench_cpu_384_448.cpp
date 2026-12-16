// Paper #3 Symmetric CPU Baseline (`p384-ed448-subwarp-rho`):
//   High-performance 6x u64 / 7x u64 x86-64 BMI2/ADX (mulx/adcx/adox) with clean
//   portable __int128/u64 fallback field & Montgomery batch-inversion (M=64)
//   Pollard-rho walk engines for:
//     - NIST P-384 (6x u64): Solinas vs 128-128-128 Montgomery vs generic CIOS (Z/2 + DP)
//     - Ed448 Goldilocks (7x u64): Golden-Ratio Karatsuba vs 224-224 Mont (Z/2 SW + DP)
//     - BLS12-381 G1 (6x u64): Spare-MSB CIOS mul / SOS sqr Mont + Z/6 GLV 1-mulmod + DP
//
// Modes:
//   --self-test           Verify 10,000 canonical inputs per primitive (mul, sqr, add, sub, inv)
//                         AND 1,000 walk steps (M=64 batch inv + injected corner cases + 32B DP
//                         memcmp) per engine bit-exact against fe_384_448_cpu.hpp & ec_384_448_cpu.hpp.
//                         Exits 0 on pass, 1 on fail.
//   --bench               Run thread scaling (1, 6, 12, 24, ... up to omp_get_max_threads())
//                         and balanced 2x6=12 paired field & walk showdowns at peak threads.
//   --out <path.json>     Write full structured JSON benchmark report (strict LF line endings).
//   --threads <csv>       Optional comma-separated thread counts (default: auto up to max_threads).
//   --warmup-ms <N>       Warmup duration in ms (default: 6000).
//   --trial-ms <N>        Target duration per trial in ms (default: 400).
//   --quick               Quick smoke-test mode (80 ms trials, 500 ms warmup).

#include <algorithm>
#include <array>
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
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__x86_64__) && defined(__BMI2__) && defined(__ADX__)
#include <x86intrin.h>
#define P384_HAS_BMI2_ADX 1
#else
#define P384_HAS_BMI2_ADX 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define P384_ALWAYS_INLINE __attribute__((always_inline)) inline
#define P384_NOINLINE      __attribute__((noinline))
#define P384_UNROLL(n)     _Pragma(#n)
#else
#define P384_ALWAYS_INLINE inline
#define P384_NOINLINE
#define P384_UNROLL(n)
#endif

#include "cpu_baseline/fe_384_448_cpu.hpp"
#include "cpu_baseline/ec_384_448_cpu.hpp"

namespace {

using u32 = uint32_t;
using u64 = uint64_t;
#if defined(__SIZEOF_INT128__)
using u128 = unsigned __int128;
#endif

constexpr u32 BATCH_M = 64u;
constexpr u32 JUMP_K = 16384u;
constexpr u32 JUMP_K_MASK = JUMP_K - 1u;
constexpr u32 BENCH_DP_MASK = (1u << 16) - 1u;
constexpr u32 BRENT_SNAP_PERIOD = 64u;

// ============================================================================
// Portable BMI2/ADX 64-bit Arithmetic Primitives
// ============================================================================

static P384_ALWAYS_INLINE u64 mul64_hi(u64 a, u64 b, u64& hi) {
#if P384_HAS_BMI2_ADX
    unsigned long long h = 0;
    unsigned long long lo = _mulx_u64(static_cast<unsigned long long>(a),
                                      static_cast<unsigned long long>(b), &h);
    hi = static_cast<u64>(h);
    return static_cast<u64>(lo);
#elif defined(__SIZEOF_INT128__)
    u128 p = static_cast<u128>(a) * static_cast<u128>(b);
    hi = static_cast<u64>(p >> 64);
    return static_cast<u64>(p);
#else
    u64 a0 = a & 0xFFFFFFFFULL, a1 = a >> 32;
    u64 b0 = b & 0xFFFFFFFFULL, b1 = b >> 32;
    u64 p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    u64 mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    return (p00 & 0xFFFFFFFFULL) | (mid << 32);
#endif
}

static P384_ALWAYS_INLINE unsigned char adc64(unsigned char c_in, u64 a, u64 b, u64& out) {
#if P384_HAS_BMI2_ADX
    unsigned long long res = 0;
    unsigned char c = _addcarryx_u64(c_in, static_cast<unsigned long long>(a),
                                     static_cast<unsigned long long>(b), &res);
    out = static_cast<u64>(res);
    return c;
#elif defined(__SIZEOF_INT128__)
    u128 s = static_cast<u128>(a) + static_cast<u128>(b) + c_in;
    out = static_cast<u64>(s);
    return static_cast<unsigned char>(s >> 64);
#else
    u64 s1 = a + b;
    unsigned char c1 = (s1 < a) ? 1u : 0u;
    u64 s2 = s1 + c_in;
    unsigned char c2 = (s2 < s1) ? 1u : 0u;
    out = s2;
    return static_cast<unsigned char>(c1 + c2);
#endif
}

static P384_ALWAYS_INLINE unsigned char sbb64(unsigned char b_in, u64 a, u64 b, u64& out) {
#if P384_HAS_BMI2_ADX
    unsigned long long res = 0;
    unsigned char bw = _subborrow_u64(b_in, static_cast<unsigned long long>(a),
                                      static_cast<unsigned long long>(b), &res);
    out = static_cast<u64>(res);
    return bw;
#elif defined(__SIZEOF_INT128__)
    u128 d = static_cast<u128>(a) - static_cast<u128>(b) - b_in;
    out = static_cast<u64>(d);
    return static_cast<unsigned char>((d >> 127) & 1u);
#else
    u64 d1 = a - b;
    unsigned char b1 = (a < b) ? 1u : 0u;
    u64 d2 = d1 - b_in;
    unsigned char b2 = (d1 < b_in) ? 1u : 0u;
    out = d2;
    return static_cast<unsigned char>(b1 + b2);
#endif
}

template <size_t N>
struct Limb {
    u64 v[N];

    bool operator==(const Limb& o) const {
        u64 diff = 0;
        for (size_t i = 0; i < N; ++i) diff |= (v[i] ^ o.v[i]);
        return diff == 0;
    }
    bool operator!=(const Limb& o) const { return !(*this == o); }
};

using U384 = Limb<6>;
using U448 = Limb<7>;

template <size_t N>
static P384_ALWAYS_INLINE bool limb_is_zero(const Limb<N>& a) {
    u64 acc = 0;
    for (size_t i = 0; i < N; ++i) acc |= a.v[i];
    return acc == 0;
}

template <size_t N>
static P384_ALWAYS_INLINE bool limb_lt(const Limb<N>& a, const Limb<N>& b) {
    for (size_t i = N; i-- > 0;) {
        if (a.v[i] != b.v[i]) return a.v[i] < b.v[i];
    }
    return false;
}

static inline U384 fe384_to_u64(const p384_cpu::Fe384& a) {
    U384 r{};
    for (size_t i = 0; i < 6; ++i) {
        r.v[i] = static_cast<u64>(a.v[2 * i]) | (static_cast<u64>(a.v[2 * i + 1]) << 32);
    }
    return r;
}

static inline p384_cpu::Fe384 u64_to_fe384(const U384& a) {
    p384_cpu::Fe384 r{};
    for (size_t i = 0; i < 6; ++i) {
        r.v[2 * i] = static_cast<u32>(a.v[i] & 0xFFFFFFFFULL);
        r.v[2 * i + 1] = static_cast<u32>(a.v[i] >> 32);
    }
    return r;
}

static inline U448 fe448_to_u64(const p384_cpu::Fe448& a) {
    U448 r{};
    for (size_t i = 0; i < 7; ++i) {
        r.v[i] = static_cast<u64>(a.v[2 * i]) | (static_cast<u64>(a.v[2 * i + 1]) << 32);
    }
    return r;
}

static inline p384_cpu::Fe448 u64_to_fe448(const U448& a) {
    p384_cpu::Fe448 r{};
    for (size_t i = 0; i < 7; ++i) {
        r.v[2 * i] = static_cast<u32>(a.v[i] & 0xFFFFFFFFULL);
        r.v[2 * i + 1] = static_cast<u32>(a.v[i] >> 32);
    }
    return r;
}

// Branchless canonicalization [0, 2^(64N)) -> [0, p)
template <size_t N>
static P384_ALWAYS_INLINE Limb<N> limb_csub(const Limb<N>& u, const u64 (&p)[N]) {
    Limb<N> d{};
    unsigned char bw = 0;
    for (size_t i = 0; i < N; ++i) bw = sbb64(bw, u.v[i], p[i], d.v[i]);
    const u64 mask = static_cast<u64>(bw) - 1ULL;
    Limb<N> out{};
    for (size_t i = 0; i < N; ++i) out.v[i] = (u.v[i] & ~mask) | (d.v[i] & mask);
    return out;
}

// Exact canonical modular addition for a, b in [0, p)
template <size_t N>
static P384_ALWAYS_INLINE Limb<N> limb_add_mod(const Limb<N>& a, const Limb<N>& b, const u64 (&p)[N]) {
    Limb<N> s{}, d{};
    unsigned char c = 0;
    for (size_t i = 0; i < N; ++i) c = adc64(c, a.v[i], b.v[i], s.v[i]);
    unsigned char bw = 0;
    for (size_t i = 0; i < N; ++i) bw = sbb64(bw, s.v[i], p[i], d.v[i]);
    const u64 use_d = 0ULL - static_cast<u64>((c | (bw ^ 1u)) & 1u);
    Limb<N> out{};
    for (size_t i = 0; i < N; ++i) out.v[i] = (s.v[i] & ~use_d) | (d.v[i] & use_d);
    return out;
}

// Exact canonical modular subtraction for a, b in [0, p)
template <size_t N>
static P384_ALWAYS_INLINE Limb<N> limb_sub_mod(const Limb<N>& a, const Limb<N>& b, const u64 (&p)[N]) {
    Limb<N> d{};
    unsigned char bw = 0;
    for (size_t i = 0; i < N; ++i) bw = sbb64(bw, a.v[i], b.v[i], d.v[i]);
    const u64 mask = 0ULL - static_cast<u64>(bw);
    unsigned char c = 0;
    for (size_t i = 0; i < N; ++i) c = adc64(c, d.v[i], p[i] & mask, d.v[i]);
    return d;
}

template <size_t N>
static P384_ALWAYS_INLINE Limb<N> limb_neg_mod(const Limb<N>& a, const u64 (&p)[N]) {
    if (limb_is_zero(a)) return a;
    Limb<N> out{};
    unsigned char bw = 0;
    for (size_t i = 0; i < N; ++i) bw = sbb64(bw, p[i], a.v[i], out.v[i]);
    return out;
}

// ============================================================================
// Register-Resident Unrolled 6x6 / 6-sqr / 7x7 / 7-sqr BMI2/ADX Kernels
// ============================================================================

static P384_ALWAYS_INLINE void mul6x6_reg(const U384& a, const U384& b, u64 (&t)[12]) {
    u64 r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0;
    const u64 a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3], a4 = a.v[4], a5 = a.v[5];
    P384_UNROLL(GCC unroll 6)
    for (int i = 0; i < 6; ++i) {
        const u64 bi = b.v[i];
        u64 h0, h1, h2, h3, h4, h5;
        u64 l0 = mul64_hi(a0, bi, h0);
        u64 l1 = mul64_hi(a1, bi, h1);
        u64 l2 = mul64_hi(a2, bi, h2);
        u64 l3 = mul64_hi(a3, bi, h3);
        u64 l4 = mul64_hi(a4, bi, h4);
        u64 l5 = mul64_hi(a5, bi, h5);
        unsigned char c1 = 0, c2 = 0;
        u64 s;
        c1 = adc64(c1, r0, l0, t[i]);
        c1 = adc64(c1, r1, l1, s); c2 = adc64(c2, s, h0, r0);
        c1 = adc64(c1, r2, l2, s); c2 = adc64(c2, s, h1, r1);
        c1 = adc64(c1, r3, l3, s); c2 = adc64(c2, s, h2, r2);
        c1 = adc64(c1, r4, l4, s); c2 = adc64(c2, s, h3, r3);
        c1 = adc64(c1, r5, l5, s); c2 = adc64(c2, s, h4, r4);
        r5 = h5 + c1 + c2;
    }
    t[6] = r0; t[7] = r1; t[8] = r2; t[9] = r3; t[10] = r4; t[11] = r5;
}

static P384_ALWAYS_INLINE void sqr6_reg(const U384& a, u64 (&w)[12]) {
    const u64 a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3], a4 = a.v[4], a5 = a.v[5];
    u64 h, lo, s;
    unsigned char c1, c2;

    w[1] = mul64_hi(a0, a1, h);
    u64 r2, r3, r4, r5, r6, r7, r8, r9;
    c1 = 0;
    lo = mul64_hi(a0, a2, s); c1 = adc64(c1, lo, h, r2); h = s;
    lo = mul64_hi(a0, a3, s); c1 = adc64(c1, lo, h, r3); h = s;
    lo = mul64_hi(a0, a4, s); c1 = adc64(c1, lo, h, r4); h = s;
    lo = mul64_hi(a0, a5, s); c1 = adc64(c1, lo, h, r5); h = s;
    r6 = h + c1;
    w[2] = r2;

    c1 = 0; c2 = 0; h = 0;
    lo = mul64_hi(a1, a2, s); c1 = adc64(c1, r3, lo, w[3]); h = s;
    lo = mul64_hi(a1, a3, s); c1 = adc64(c1, r4, lo, lo); c2 = adc64(c2, lo, h, r4); h = s;
    lo = mul64_hi(a1, a4, s); c1 = adc64(c1, r5, lo, lo); c2 = adc64(c2, lo, h, r5); h = s;
    lo = mul64_hi(a1, a5, s); c1 = adc64(c1, r6, lo, lo); c2 = adc64(c2, lo, h, r6); h = s;
    r7 = h + c1 + c2;
    w[4] = r4;

    c1 = 0; c2 = 0; h = 0;
    lo = mul64_hi(a2, a3, s); c1 = adc64(c1, r5, lo, w[5]); h = s;
    lo = mul64_hi(a2, a4, s); c1 = adc64(c1, r6, lo, lo); c2 = adc64(c2, lo, h, r6); h = s;
    lo = mul64_hi(a2, a5, s); c1 = adc64(c1, r7, lo, lo); c2 = adc64(c2, lo, h, r7); h = s;
    r8 = h + c1 + c2;
    w[6] = r6;

    c1 = 0; c2 = 0; h = 0;
    lo = mul64_hi(a3, a4, s); c1 = adc64(c1, r7, lo, w[7]); h = s;
    lo = mul64_hi(a3, a5, s); c1 = adc64(c1, r8, lo, lo); c2 = adc64(c2, lo, h, r8); h = s;
    r9 = h + c1 + c2;
    w[8] = r8;

    lo = mul64_hi(a4, a5, h);
    c1 = adc64(0, r9, lo, w[9]);
    w[10] = h + c1;

    w[11] = w[10] >> 63;
    w[10] = (w[10] << 1) | (w[9] >> 63);
    w[9]  = (w[9]  << 1) | (w[8] >> 63);
    w[8]  = (w[8]  << 1) | (w[7] >> 63);
    w[7]  = (w[7]  << 1) | (w[6] >> 63);
    w[6]  = (w[6]  << 1) | (w[5] >> 63);
    w[5]  = (w[5]  << 1) | (w[4] >> 63);
    w[4]  = (w[4]  << 1) | (w[3] >> 63);
    w[3]  = (w[3]  << 1) | (w[2] >> 63);
    w[2]  = (w[2]  << 1) | (w[1] >> 63);
    w[1]  = (w[1]  << 1);

    c1 = 0;
    w[0] = mul64_hi(a0, a0, h);
    c1 = adc64(c1, w[1], h, w[1]);
    lo = mul64_hi(a1, a1, h); c1 = adc64(c1, w[2], lo, w[2]); c1 = adc64(c1, w[3], h, w[3]);
    lo = mul64_hi(a2, a2, h); c1 = adc64(c1, w[4], lo, w[4]); c1 = adc64(c1, w[5], h, w[5]);
    lo = mul64_hi(a3, a3, h); c1 = adc64(c1, w[6], lo, w[6]); c1 = adc64(c1, w[7], h, w[7]);
    lo = mul64_hi(a4, a4, h); c1 = adc64(c1, w[8], lo, w[8]); c1 = adc64(c1, w[9], h, w[9]);
    lo = mul64_hi(a5, a5, h); c1 = adc64(c1, w[10], lo, w[10]); (void)adc64(c1, w[11], h, w[11]);
}

static P384_ALWAYS_INLINE void mul7x7_reg(const U448& a, const U448& b, u64 (&t)[14]) {
    u64 r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0;
    const u64 a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3], a4 = a.v[4], a5 = a.v[5], a6 = a.v[6];
    P384_UNROLL(GCC unroll 7)
    for (int i = 0; i < 7; ++i) {
        const u64 bi = b.v[i];
        u64 h0, h1, h2, h3, h4, h5, h6;
        u64 l0 = mul64_hi(a0, bi, h0);
        u64 l1 = mul64_hi(a1, bi, h1);
        u64 l2 = mul64_hi(a2, bi, h2);
        u64 l3 = mul64_hi(a3, bi, h3);
        u64 l4 = mul64_hi(a4, bi, h4);
        u64 l5 = mul64_hi(a5, bi, h5);
        u64 l6 = mul64_hi(a6, bi, h6);
        unsigned char c1 = 0, c2 = 0;
        u64 s;
        c1 = adc64(c1, r0, l0, t[i]);
        c1 = adc64(c1, r1, l1, s); c2 = adc64(c2, s, h0, r0);
        c1 = adc64(c1, r2, l2, s); c2 = adc64(c2, s, h1, r1);
        c1 = adc64(c1, r3, l3, s); c2 = adc64(c2, s, h2, r2);
        c1 = adc64(c1, r4, l4, s); c2 = adc64(c2, s, h3, r3);
        c1 = adc64(c1, r5, l5, s); c2 = adc64(c2, s, h4, r4);
        c1 = adc64(c1, r6, l6, s); c2 = adc64(c2, s, h5, r5);
        r6 = h6 + c1 + c2;
    }
    t[7] = r0; t[8] = r1; t[9] = r2; t[10] = r3; t[11] = r4; t[12] = r5; t[13] = r6;
}

static P384_ALWAYS_INLINE void sqr7_reg(const U448& a, u64 (&w)[14]) {
    const u64 a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3], a4 = a.v[4], a5 = a.v[5], a6 = a.v[6];
    u64 h, lo, s;
    unsigned char c1, c2;

    w[1] = mul64_hi(a0, a1, h);
    u64 r2, r3, r4, r5, r6, r7, r8, r9, r10, r11;
    c1 = 0;
    lo = mul64_hi(a0, a2, s); c1 = adc64(c1, lo, h, r2); h = s;
    lo = mul64_hi(a0, a3, s); c1 = adc64(c1, lo, h, r3); h = s;
    lo = mul64_hi(a0, a4, s); c1 = adc64(c1, lo, h, r4); h = s;
    lo = mul64_hi(a0, a5, s); c1 = adc64(c1, lo, h, r5); h = s;
    lo = mul64_hi(a0, a6, s); c1 = adc64(c1, lo, h, r6); h = s;
    r7 = h + c1;
    w[2] = r2;

    c1 = 0; c2 = 0; h = 0;
    lo = mul64_hi(a1, a2, s); c1 = adc64(c1, r3, lo, w[3]); h = s;
    lo = mul64_hi(a1, a3, s); c1 = adc64(c1, r4, lo, lo); c2 = adc64(c2, lo, h, r4); h = s;
    lo = mul64_hi(a1, a4, s); c1 = adc64(c1, r5, lo, lo); c2 = adc64(c2, lo, h, r5); h = s;
    lo = mul64_hi(a1, a5, s); c1 = adc64(c1, r6, lo, lo); c2 = adc64(c2, lo, h, r6); h = s;
    lo = mul64_hi(a1, a6, s); c1 = adc64(c1, r7, lo, lo); c2 = adc64(c2, lo, h, r7); h = s;
    r8 = h + c1 + c2;
    w[4] = r4;

    c1 = 0; c2 = 0; h = 0;
    lo = mul64_hi(a2, a3, s); c1 = adc64(c1, r5, lo, w[5]); h = s;
    lo = mul64_hi(a2, a4, s); c1 = adc64(c1, r6, lo, lo); c2 = adc64(c2, lo, h, r6); h = s;
    lo = mul64_hi(a2, a5, s); c1 = adc64(c1, r7, lo, lo); c2 = adc64(c2, lo, h, r7); h = s;
    lo = mul64_hi(a2, a6, s); c1 = adc64(c1, r8, lo, lo); c2 = adc64(c2, lo, h, r8); h = s;
    r9 = h + c1 + c2;
    w[6] = r6;

    c1 = 0; c2 = 0; h = 0;
    lo = mul64_hi(a3, a4, s); c1 = adc64(c1, r7, lo, w[7]); h = s;
    lo = mul64_hi(a3, a5, s); c1 = adc64(c1, r8, lo, lo); c2 = adc64(c2, lo, h, r8); h = s;
    lo = mul64_hi(a3, a6, s); c1 = adc64(c1, r9, lo, lo); c2 = adc64(c2, lo, h, r9); h = s;
    r10 = h + c1 + c2;
    w[8] = r8;

    c1 = 0; c2 = 0; h = 0;
    lo = mul64_hi(a4, a5, s); c1 = adc64(c1, r9,  lo, w[9]); h = s;
    lo = mul64_hi(a4, a6, s); c1 = adc64(c1, r10, lo, lo); c2 = adc64(c2, lo, h, r10); h = s;
    r11 = h + c1 + c2;
    w[10] = r10;

    lo = mul64_hi(a5, a6, h);
    c1 = adc64(0, r11, lo, w[11]);
    w[12] = h + c1;

    w[13] = w[12] >> 63;
    w[12] = (w[12] << 1) | (w[11] >> 63);
    w[11] = (w[11] << 1) | (w[10] >> 63);
    w[10] = (w[10] << 1) | (w[9] >> 63);
    w[9]  = (w[9]  << 1) | (w[8] >> 63);
    w[8]  = (w[8]  << 1) | (w[7] >> 63);
    w[7]  = (w[7]  << 1) | (w[6] >> 63);
    w[6]  = (w[6]  << 1) | (w[5] >> 63);
    w[5]  = (w[5]  << 1) | (w[4] >> 63);
    w[4]  = (w[4]  << 1) | (w[3] >> 63);
    w[3]  = (w[3]  << 1) | (w[2] >> 63);
    w[2]  = (w[2]  << 1) | (w[1] >> 63);
    w[1]  = (w[1]  << 1);

    c1 = 0;
    w[0] = mul64_hi(a0, a0, h);
    c1 = adc64(c1, w[1], h, w[1]);
    lo = mul64_hi(a1, a1, h); c1 = adc64(c1, w[2], lo, w[2]); c1 = adc64(c1, w[3], h, w[3]);
    lo = mul64_hi(a2, a2, h); c1 = adc64(c1, w[4], lo, w[4]); c1 = adc64(c1, w[5], h, w[5]);
    lo = mul64_hi(a3, a3, h); c1 = adc64(c1, w[6], lo, w[6]); c1 = adc64(c1, w[7], h, w[7]);
    lo = mul64_hi(a4, a4, h); c1 = adc64(c1, w[8], lo, w[8]); c1 = adc64(c1, w[9], h, w[9]);
    lo = mul64_hi(a5, a5, h); c1 = adc64(c1, w[10], lo, w[10]); c1 = adc64(c1, w[11], h, w[11]);
    lo = mul64_hi(a6, a6, h); c1 = adc64(c1, w[12], lo, w[12]); (void)adc64(c1, w[13], h, w[13]);
}

// ============================================================================
// 1. NIST P-384 (6x u64): Solinas vs 128-128-128 Mont vs Generic CIOS
// ============================================================================

namespace fast_p384 {

static constexpr u64 P[6] = {
    0x00000000ffffffffULL, 0xffffffff00000000ULL, 0xfffffffffffffffeULL,
    0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL
};

static constexpr u64 DELTA[6] = {
    0xffffffff00000001ULL, 0x00000000ffffffffULL, 0x0000000000000001ULL,
    0ULL, 0ULL, 0ULL
};

static constexpr u64 N0_U64 = 0x0000000100000001ULL;

static constexpr U384 ONE_STD = {{1ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL}};
static constexpr U384 R_MONT  = {{0xffffffff00000001ULL, 0x00000000ffffffffULL, 0x0000000000000001ULL, 0ULL, 0ULL, 0ULL}};
static constexpr U384 A_STD   = {{0x00000000fffffffcULL, 0xffffffff00000000ULL, 0xfffffffffffffffeULL,
                                  0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL}};
static constexpr U384 A_MONT  = {{0x00000003fffffffcULL, 0xfffffffc00000000ULL, 0xfffffffffffffffbULL,
                                  0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL}};

static P384_ALWAYS_INLINE U384 csub(const U384& a) { return limb_csub(a, P); }
static P384_ALWAYS_INLINE U384 add(const U384& a, const U384& b) { return limb_add_mod(a, b, P); }
static P384_ALWAYS_INLINE U384 sub(const U384& a, const U384& b) { return limb_sub_mod(a, b, P); }
static P384_ALWAYS_INLINE U384 neg(const U384& a) { return limb_neg_mod(a, P); }

// --- 1A. P-384 64-bit Solinas Reducer (zero multiplications in reduction pass!) ---
static P384_ALWAYS_INLINE U384 solinas_red768(const u64 (&t)[12]) {
    const u64 h0 = t[6], h1 = t[7], h2 = t[8], h3 = t[9], h4 = t[10], h5 = t[11];

    const u64 hs0 = h0 << 32;
    const u64 hs1 = (h1 << 32) | (h0 >> 32);
    const u64 hs2 = (h2 << 32) | (h1 >> 32);
    const u64 hs3 = (h3 << 32) | (h2 >> 32);
    const u64 hs4 = (h4 << 32) | (h3 >> 32);
    const u64 hs5 = (h5 << 32) | (h4 >> 32);
    const u64 hs6 = h5 >> 32;

    u64 u0, u1, u2, u3, u4, u5, u6, u7, u8;
    unsigned char c = 0;
    c = adc64(c, t[0], h0, u0);
    c = adc64(c, t[1], h1, u1);
    c = adc64(c, t[2], h2, u2);
    c = adc64(c, t[3], h3, u3);
    c = adc64(c, t[4], h4, u4);
    c = adc64(c, t[5], h5, u5);
    u6 = c;

    c = 0;
    c = adc64(c, u2, h0, u2);
    c = adc64(c, u3, h1, u3);
    c = adc64(c, u4, h2, u4);
    c = adc64(c, u5, h3, u5);
    c = adc64(c, u6, h4, u6);
    c = adc64(c, h5, 0ULL, u7);
    u8 = c;

    c = 0;
    c = adc64(c, u1, hs0, u1);
    c = adc64(c, u2, hs1, u2);
    c = adc64(c, u3, hs2, u3);
    c = adc64(c, u4, hs3, u4);
    c = adc64(c, u5, hs4, u5);
    c = adc64(c, u6, hs5, u6);
    c = adc64(c, u7, hs6, u7);
    u8 += c;

    unsigned char bw = 0;
    bw = sbb64(bw, u0, hs0, u0);
    bw = sbb64(bw, u1, hs1, u1);
    bw = sbb64(bw, u2, hs2, u2);
    bw = sbb64(bw, u3, hs3, u3);
    bw = sbb64(bw, u4, hs4, u4);
    bw = sbb64(bw, u5, hs5, u5);
    bw = sbb64(bw, u6, hs6, u6);
    bw = sbb64(bw, u7, 0ULL, u7);
    u8 -= bw;

    const u64 v0 = u6, v1 = u7, v2 = u8;
    const u64 vs0 = v0 << 32;
    const u64 vs1 = (v1 << 32) | (v0 >> 32);
    const u64 vs2 = (v2 << 32) | (v1 >> 32);

    u64 f0 = v0, f1, f2, f3, f4;
    c = adc64(0, v1, vs0, f1);
    c = adc64(c, v2, vs1, f2);
    c = adc64(c, 0ULL, vs2, f3);
    f4 = c;

    c = 0;
    c = adc64(c, f2, v0, f2);
    c = adc64(c, f3, v1, f3);
    f4 += v2 + c;

    bw = 0;
    bw = sbb64(bw, f0, vs0, f0);
    bw = sbb64(bw, f1, vs1, f1);
    bw = sbb64(bw, f2, vs2, f2);
    bw = sbb64(bw, f3, 0ULL, f3);
    f4 -= bw;

    U384 r{};
    c = 0;
    c = adc64(c, u0, f0, r.v[0]);
    c = adc64(c, u1, f1, r.v[1]);
    c = adc64(c, u2, f2, r.v[2]);
    c = adc64(c, u3, f3, r.v[3]);
    c = adc64(c, u4, f4, r.v[4]);
    c = adc64(c, u5, 0ULL, r.v[5]);

    const u64 mask = 0ULL - static_cast<u64>(c);
    unsigned char cf = 0;
    cf = adc64(cf, r.v[0], DELTA[0] & mask, r.v[0]);
    cf = adc64(cf, r.v[1], DELTA[1] & mask, r.v[1]);
    cf = adc64(cf, r.v[2], DELTA[2] & mask, r.v[2]);
    cf = adc64(cf, r.v[3], 0ULL, r.v[3]);
    cf = adc64(cf, r.v[4], 0ULL, r.v[4]);
    (void)adc64(cf, r.v[5], 0ULL, r.v[5]);

    return csub(r);
}

static P384_NOINLINE U384 mul_solinas(const U384& a, const U384& b) {
    u64 t[12];
    mul6x6_reg(a, b, t);
    return solinas_red768(t);
}

static P384_NOINLINE U384 sqr_solinas(const U384& a) {
    u64 t[12];
    sqr6_reg(a, t);
    return solinas_red768(t);
}

// --- 1B. P-384 128-128-128 Zero-Multiply-Reduction Montgomery (6x u64, unrolled!) ---
static P384_ALWAYS_INLINE U384 mont128_red768(u64 (&w)[12]) {
    u64 w_top = 0;
    P384_UNROLL(GCC unroll 3)
    for (int r = 0; r < 3; ++r) {
        const int off = 2 * r;
        const u64 t0 = w[off];
        const u64 t1 = w[off + 1];

        u64 u0, u1, q0, q1;
        unsigned char c = adc64(0, t0, t0 << 32, u0);
        (void)adc64(c, t1, (t1 << 32) | (t0 >> 32), u1);
        q0 = u0;
        q1 = u1 + t0;

        u64 tmp;
        unsigned char cp = adc64(0, t0, q0 << 32, tmp);
        cp = adc64(cp, t1, (q1 << 32) | (q0 >> 32), tmp);

        const u64 q3 = q1 >> 32;
        const u64 cn = (q3 + (q0 & 0xFFFFFFFFULL)) >> 32;
        const u64 p0 = (q3 - cn) + static_cast<u64>(cp);

        u64 r0, r1;
        unsigned char rc = adc64(0, q0, (q0 >> 32) | (q1 << 32), r0);
        rc = adc64(rc, q1, q1 >> 32, r1);
        const u64 r2 = rc;

        u64 s0, s1, s2, s3, s4, s5;
        unsigned char bw = 0;
        bw = sbb64(bw, p0,   r0,   s0);
        bw = sbb64(bw, 0ULL, r1,   s1);
        bw = sbb64(bw, 0ULL, r2,   s2);
        s3 = 0ULL - static_cast<u64>(bw);
        bw = sbb64(bw, q0,   0ULL, s4);
        (void)sbb64(bw, q1,  0ULL, s5);

        unsigned char ca = 0;
        ca = adc64(ca, w[off + 2], s0, w[off + 2]);
        ca = adc64(ca, w[off + 3], s1, w[off + 3]);
        ca = adc64(ca, w[off + 4], s2, w[off + 4]);
        ca = adc64(ca, w[off + 5], s3, w[off + 5]);
        ca = adc64(ca, w[off + 6], s4, w[off + 6]);
        ca = adc64(ca, w[off + 7], s5, w[off + 7]);
        for (int idx = off + 8; idx < 12; ++idx) {
            ca = adc64(ca, w[idx], 0ULL, w[idx]);
        }
        w_top += ca;
    }

    U384 res{};
    const u64 mask = 0ULL - w_top;
    unsigned char cf = 0;
    cf = adc64(cf, w[6],  DELTA[0] & mask, res.v[0]);
    cf = adc64(cf, w[7],  DELTA[1] & mask, res.v[1]);
    cf = adc64(cf, w[8],  DELTA[2] & mask, res.v[2]);
    cf = adc64(cf, w[9],  0ULL,            res.v[3]);
    cf = adc64(cf, w[10], 0ULL,            res.v[4]);
    (void)adc64(cf, w[11], 0ULL,           res.v[5]);
    return csub(res);
}

static P384_NOINLINE U384 mul_mont128(const U384& a, const U384& b) {
    u64 w[12];
    mul6x6_reg(a, b, w);
    return mont128_red768(w);
}

static P384_NOINLINE U384 sqr_mont128(const U384& a) {
    u64 w[12];
    sqr6_reg(a, w);
    return mont128_red768(w);
}

// --- 1C. P-384 Generic 6x u64 CIOS Montgomery Control (unrolled in registers!) ---
static P384_NOINLINE U384 mul_cios(const U384& a, const U384& b) {
    u64 t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0, t5 = 0, t6 = 0;
    const u64 a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3], a4 = a.v[4], a5 = a.v[5];
    P384_UNROLL(GCC unroll 6)
    for (int i = 0; i < 6; ++i) {
        const u64 bi = b.v[i];
        u64 h0, h1, h2, h3, h4, h5;
        u64 l0 = mul64_hi(a0, bi, h0);
        u64 l1 = mul64_hi(a1, bi, h1);
        u64 l2 = mul64_hi(a2, bi, h2);
        u64 l3 = mul64_hi(a3, bi, h3);
        u64 l4 = mul64_hi(a4, bi, h4);
        u64 l5 = mul64_hi(a5, bi, h5);
        unsigned char c1 = 0, c2 = 0;
        u64 s;
        c1 = adc64(c1, t0, l0, t0);
        c1 = adc64(c1, t1, l1, s); c2 = adc64(c2, s, h0, t1);
        c1 = adc64(c1, t2, l2, s); c2 = adc64(c2, s, h1, t2);
        c1 = adc64(c1, t3, l3, s); c2 = adc64(c2, s, h2, t3);
        c1 = adc64(c1, t4, l4, s); c2 = adc64(c2, s, h3, t4);
        c1 = adc64(c1, t5, l5, s); c2 = adc64(c2, s, h4, t5);
        unsigned char k1 = adc64(c1, t6, h5, s);
        unsigned char k2 = adc64(c2, s, 0ULL, t6);
        u64 t7 = static_cast<u64>(k1 + k2);

        const u64 m = t0 * N0_U64;
        u64 p0 = mul64_hi(m, P[0], h0);
        u64 p1 = mul64_hi(m, P[1], h1);
        u64 p2 = mul64_hi(m, P[2], h2);
        u64 p3 = mul64_hi(m, P[3], h3);
        u64 p4 = mul64_hi(m, P[4], h4);
        u64 p5 = mul64_hi(m, P[5], h5);
        u64 disc;
        c1 = adc64(0, t0, p0, disc);
        c2 = 0;
        c1 = adc64(c1, t1, p1, s); c2 = adc64(c2, s, h0, t0);
        c1 = adc64(c1, t2, p2, s); c2 = adc64(c2, s, h1, t1);
        c1 = adc64(c1, t3, p3, s); c2 = adc64(c2, s, h2, t2);
        c1 = adc64(c1, t4, p4, s); c2 = adc64(c2, s, h3, t3);
        c1 = adc64(c1, t5, p5, s); c2 = adc64(c2, s, h4, t4);
        unsigned char r1 = adc64(c1, t6, h5, s);
        unsigned char r2 = adc64(c2, s, 0ULL, t5);
        t6 = t7 + static_cast<u64>(r1 + r2);
    }
    U384 out{};
    const u64 mask = 0ULL - t6;
    unsigned char cf = 0;
    cf = adc64(cf, t0, DELTA[0] & mask, out.v[0]);
    cf = adc64(cf, t1, DELTA[1] & mask, out.v[1]);
    cf = adc64(cf, t2, DELTA[2] & mask, out.v[2]);
    cf = adc64(cf, t3, 0ULL,            out.v[3]);
    cf = adc64(cf, t4, 0ULL,            out.v[4]);
    (void)adc64(cf, t5, 0ULL,           out.v[5]);
    return csub(out);
}

static P384_NOINLINE U384 sqr_cios(const U384& a) { return mul_cios(a, a); }

// Verified short 383S + 14M Fermat inversion template
template <U384 (*MulFn)(const U384&, const U384&), U384 (*SqrFn)(const U384&)>
static P384_NOINLINE U384 inv_fermat(const U384& a) {
    auto sqrn = [](U384 x, int n) {
        for (int i = 0; i < n; ++i) x = SqrFn(x);
        return x;
    };
    U384 x1   = a;
    U384 x2   = MulFn(sqrn(x1, 1), x1);
    U384 x3   = MulFn(sqrn(x2, 1), x1);
    U384 x6   = MulFn(sqrn(x3, 3), x3);
    U384 x12  = MulFn(sqrn(x6, 6), x6);
    U384 x15  = MulFn(sqrn(x12, 3), x3);
    U384 x30  = MulFn(sqrn(x15, 15), x15);
    U384 x60  = MulFn(sqrn(x30, 30), x30);
    U384 x120 = MulFn(sqrn(x60, 60), x60);
    U384 x240 = MulFn(sqrn(x120, 120), x120);
    U384 x255 = MulFn(sqrn(x240, 15), x15);
    U384 t1   = MulFn(sqrn(x255, 31), x30);
    U384 t2   = MulFn(sqrn(t1, 2), x2);
    U384 t3   = MulFn(sqrn(t2, 94), x30);
    return MulFn(sqrn(t3, 2), x1);
}

static inline U384 inv_solinas(const U384& a) { return inv_fermat<mul_solinas, sqr_solinas>(a); }
static inline U384 inv_mont128(const U384& a) { return inv_fermat<mul_mont128, sqr_mont128>(a); }
static inline U384 inv_cios(const U384& a)    { return inv_fermat<mul_cios, sqr_cios>(a); }

} // namespace fast_p384

// ============================================================================
// 2. Ed448 Goldilocks (7x u64): Golden-Ratio Karatsuba vs 224-224 Mont
// ============================================================================

namespace fast_ed448 {

static constexpr u64 P[7] = {
    0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
    0xfffffffeffffffffULL,
    0xffffffffffffffffULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL
};

static constexpr U448 ONE_STD = {{1ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL}};
static constexpr U448 R_MONT  = {{1ULL, 0ULL, 0ULL, 0x0000000100000000ULL, 0ULL, 0ULL, 0ULL}};
static constexpr U448 A_SW_STD = {{
    0xfffffffffe1aa688ULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL,
    0xaaaaaaa9bfffffffULL, 0xaaaaaaaaaaaaaaaaULL, 0xaaaaaaaaaaaaaaaaULL,
    0xeaaaaaaaaaaaaaaaULL
}};
static constexpr U448 A_SW_MONT = {{
    0xaaaaaaaaa8c55133ULL, 0xaaaaaaaaaaaaaaaaULL, 0xaaaaaaaaaaaaaaaaULL,
    0x536ffbddaaaaaaaaULL,
    0x5555555555555555ULL, 0x5555555555555555ULL, 0x9555555555555555ULL
}};

static P384_ALWAYS_INLINE U448 csub(const U448& a) { return limb_csub(a, P); }
static P384_ALWAYS_INLINE U448 add(const U448& a, const U448& b) { return limb_add_mod(a, b, P); }
static P384_ALWAYS_INLINE U448 sub(const U448& a, const U448& b) { return limb_sub_mod(a, b, P); }
static P384_ALWAYS_INLINE U448 neg(const U448& a) { return limb_neg_mod(a, P); }

// --- 2A. Register-Resident Golden-Ratio Karatsuba (4x u64 half-blocks, zero calls!) ---
static P384_ALWAYS_INLINE void mul225_sb4(const u64 (&a)[4], const u64 (&b)[4], u64 (&t)[8]) {
    u64 r0 = 0, r1 = 0, r2 = 0, r3 = 0;
    const u64 a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
    P384_UNROLL(GCC unroll 4)
    for (int i = 0; i < 4; ++i) {
        const u64 bi = b[i];
        u64 h0, h1, h2, h3;
        u64 l0 = mul64_hi(a0, bi, h0);
        u64 l1 = mul64_hi(a1, bi, h1);
        u64 l2 = mul64_hi(a2, bi, h2);
        u64 l3 = mul64_hi(a3, bi, h3);
        unsigned char c1 = 0, c2 = 0;
        u64 s;
        c1 = adc64(c1, r0, l0, t[i]);
        c1 = adc64(c1, r1, l1, s); c2 = adc64(c2, s, h0, r0);
        c1 = adc64(c1, r2, l2, s); c2 = adc64(c2, s, h1, r1);
        c1 = adc64(c1, r3, l3, s); c2 = adc64(c2, s, h2, r2);
        r3 = h3 + c1 + c2;
    }
    t[4] = r0; t[5] = r1; t[6] = r2; t[7] = r3;
}

static P384_ALWAYS_INLINE void sqr225_sb4(const u64 (&a)[4], u64 (&t)[8]) {
    const u64 a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
    u64 h, lo, s;
    unsigned char c1, c2;
    t[1] = mul64_hi(a0, a1, h);
    u64 r2, r3, r4, r5;
    c1 = 0;
    lo = mul64_hi(a0, a2, s); c1 = adc64(c1, lo, h, r2); h = s;
    lo = mul64_hi(a0, a3, s); c1 = adc64(c1, lo, h, r3); h = s;
    r4 = h + c1;
    t[2] = r2;

    c1 = 0; c2 = 0; h = 0;
    lo = mul64_hi(a1, a2, s); c1 = adc64(c1, r3, lo, t[3]); h = s;
    lo = mul64_hi(a1, a3, s); c1 = adc64(c1, r4, lo, lo); c2 = adc64(c2, lo, h, r4); h = s;
    r5 = h + c1 + c2;
    t[4] = r4;

    lo = mul64_hi(a2, a3, h);
    c1 = adc64(0, r5, lo, t[5]);
    t[6] = h + c1;

    t[7] = t[6] >> 63;
    t[6] = (t[6] << 1) | (t[5] >> 63);
    t[5] = (t[5] << 1) | (t[4] >> 63);
    t[4] = (t[4] << 1) | (t[3] >> 63);
    t[3] = (t[3] << 1) | (t[2] >> 63);
    t[2] = (t[2] << 1) | (t[1] >> 63);
    t[1] <<= 1;

    c1 = 0;
    t[0] = mul64_hi(a0, a0, h);
    c1 = adc64(c1, t[1], h, t[1]);
    lo = mul64_hi(a1, a1, h); c1 = adc64(c1, t[2], lo, t[2]); c1 = adc64(c1, t[3], h, t[3]);
    lo = mul64_hi(a2, a2, h); c1 = adc64(c1, t[4], lo, t[4]); c1 = adc64(c1, t[5], h, t[5]);
    lo = mul64_hi(a3, a3, h); c1 = adc64(c1, t[6], lo, t[6]); (void)adc64(c1, t[7], h, t[7]);
}

static P384_ALWAYS_INLINE U448 golden_fold(const u64 (&p0)[8], const u64 (&p1)[8], const u64 (&p2)[8]) {
    u64 u[7], v[7];
    unsigned char cu = 0, bw = 0;
    P384_UNROLL(GCC unroll 7)
    for (int i = 0; i < 7; ++i) cu = adc64(cu, p0[i], p1[i], u[i]);
    const u64 u2 = cu;
    P384_UNROLL(GCC unroll 7)
    for (int i = 0; i < 7; ++i) bw = sbb64(bw, p2[i], p0[i], v[i]);
    const u64 v2 = p2[7] - bw;

    const u64 u0_0 = u[0], u0_1 = u[1], u0_2 = u[2], u0_3 = u[3] & 0xFFFFFFFFULL;
    const u64 u1_0 = (u[3] >> 32) | (u[4] << 32);
    const u64 u1_1 = (u[4] >> 32) | (u[5] << 32);
    const u64 u1_2 = (u[5] >> 32) | (u[6] << 32);
    const u64 u1_3 = u[6] >> 32;

    const u64 v0_0 = v[0], v0_1 = v[1], v0_2 = v[2], v0_3 = v[3] & 0xFFFFFFFFULL;
    const u64 v1_0 = (v[3] >> 32) | (v[4] << 32);
    const u64 v1_1 = (v[4] >> 32) | (v[5] << 32);
    const u64 v1_2 = (v[5] >> 32) | (v[6] << 32);
    const u64 v1_3 = v[6] >> 32;

    u64 l0, l1, l2, l3;
    unsigned char cl = adc64(0, u0_0, v1_0, l0);
    cl = adc64(cl, u0_1, v1_1, l1);
    cl = adc64(cl, u0_2, v1_2, l2);
    l3 = u0_3 + v1_3 + cl;
    unsigned char cl2 = adc64(0, l0, u2 + v2, l0);
    cl2 = adc64(cl2, l1, 0ULL, l1);
    cl2 = adc64(cl2, l2, 0ULL, l2);
    l3 += cl2;
    const u64 c_l = l3 >> 32;
    l3 &= 0xFFFFFFFFULL;

    u64 h0, h1, h2, h3;
    unsigned char ch1 = adc64(0, u1_0, v0_0, h0);
    ch1 = adc64(ch1, u1_1, v0_1, h1);
    ch1 = adc64(ch1, u1_2, v0_2, h2);
    h3 = u1_3 + v0_3 + ch1;

    unsigned char ch2 = adc64(0, h0, v1_0, h0);
    ch2 = adc64(ch2, h1, v1_1, h1);
    ch2 = adc64(ch2, h2, v1_2, h2);
    h3 += v1_3 + ch2;

    unsigned char ch3 = adc64(0, h0, u2 + 2ULL * v2 + c_l, h0);
    ch3 = adc64(ch3, h1, 0ULL, h1);
    ch3 = adc64(ch3, h2, 0ULL, h2);
    h3 += ch3;
    const u64 c_h = h3 >> 32;
    h3 &= 0xFFFFFFFFULL;

    U448 out{};
    out.v[0] = l0;
    out.v[1] = l1;
    out.v[2] = l2;
    out.v[3] = l3 | (h0 << 32);
    out.v[4] = (h0 >> 32) | (h1 << 32);
    out.v[5] = (h1 >> 32) | (h2 << 32);
    out.v[6] = (h2 >> 32) | (h3 << 32);

    u64 cf = c_h;
    P384_UNROLL(GCC unroll 2)
    for (int pass = 0; pass < 2; ++pass) {
        unsigned char c = 0;
        c = adc64(c, out.v[0], cf,        out.v[0]);
        c = adc64(c, out.v[1], 0ULL,      out.v[1]);
        c = adc64(c, out.v[2], 0ULL,      out.v[2]);
        c = adc64(c, out.v[3], cf << 32,  out.v[3]);
        c = adc64(c, out.v[4], 0ULL,      out.v[4]);
        c = adc64(c, out.v[5], 0ULL,      out.v[5]);
        c = adc64(c, out.v[6], 0ULL,      out.v[6]);
        cf = c;
    }
    return csub(out);
}

static P384_NOINLINE U448 mul_karatsuba(const U448& a, const U448& b) {
    const u64 a0[4] = {a.v[0], a.v[1], a.v[2], a.v[3] & 0xFFFFFFFFULL};
    const u64 a1[4] = {(a.v[3] >> 32) | (a.v[4] << 32), (a.v[4] >> 32) | (a.v[5] << 32),
                       (a.v[5] >> 32) | (a.v[6] << 32), a.v[6] >> 32};
    const u64 b0[4] = {b.v[0], b.v[1], b.v[2], b.v[3] & 0xFFFFFFFFULL};
    const u64 b1[4] = {(b.v[3] >> 32) | (b.v[4] << 32), (b.v[4] >> 32) | (b.v[5] << 32),
                       (b.v[5] >> 32) | (b.v[6] << 32), b.v[6] >> 32};

    u64 sa[4], sb[4];
    unsigned char ca = 0, cb = 0;
    ca = adc64(ca, a0[0], a1[0], sa[0]);
    ca = adc64(ca, a0[1], a1[1], sa[1]);
    ca = adc64(ca, a0[2], a1[2], sa[2]);
    sa[3] = a0[3] + a1[3] + ca;

    cb = adc64(cb, b0[0], b1[0], sb[0]);
    cb = adc64(cb, b0[1], b1[1], sb[1]);
    cb = adc64(cb, b0[2], b1[2], sb[2]);
    sb[3] = b0[3] + b1[3] + cb;

    u64 p0[8], p1[8], p2[8];
    mul225_sb4(a0, b0, p0);
    mul225_sb4(a1, b1, p1);
    mul225_sb4(sa, sb, p2);
    return golden_fold(p0, p1, p2);
}

static P384_NOINLINE U448 sqr_karatsuba(const U448& a) {
    const u64 a0[4] = {a.v[0], a.v[1], a.v[2], a.v[3] & 0xFFFFFFFFULL};
    const u64 a1[4] = {(a.v[3] >> 32) | (a.v[4] << 32), (a.v[4] >> 32) | (a.v[5] << 32),
                       (a.v[5] >> 32) | (a.v[6] << 32), a.v[6] >> 32};

    u64 sa[4];
    unsigned char ca = 0;
    ca = adc64(ca, a0[0], a1[0], sa[0]);
    ca = adc64(ca, a0[1], a1[1], sa[1]);
    ca = adc64(ca, a0[2], a1[2], sa[2]);
    sa[3] = a0[3] + a1[3] + ca;

    u64 p0[8], p1[8], p2[8];
    sqr225_sb4(a0, p0);
    sqr225_sb4(a1, p1);
    sqr225_sb4(sa, p2);
    return golden_fold(p0, p1, p2);
}

// --- 2B. Ed448 224-224 Zero-Multiply-Reduction Montgomery (7x u64) ---
static P384_ALWAYS_INLINE U448 mont224_red896(const u64 (&t)[14]) {
    const u64 a0_0 = t[0], a0_1 = t[1], a0_2 = t[2], a0_3 = t[3] & 0xFFFFFFFFULL;
    const u64 a1_0 = (t[3] >> 32) | (t[4] << 32);
    const u64 a1_1 = (t[4] >> 32) | (t[5] << 32);
    const u64 a1_2 = (t[5] >> 32) | (t[6] << 32);
    const u64 a1_3 = t[6] >> 32;
    const u64 a2_0 = t[7], a2_1 = t[8], a2_2 = t[9], a2_3 = t[10] & 0xFFFFFFFFULL;
    const u64 a3_0 = (t[10] >> 32) | (t[11] << 32);
    const u64 a3_1 = (t[11] >> 32) | (t[12] << 32);
    const u64 a3_2 = (t[12] >> 32) | (t[13] << 32);
    const u64 a3_3 = t[13] >> 32;

    u64 b0_0, b0_1, b0_2, b0_3;
    unsigned char bw1 = sbb64(0, a1_0, a0_0, b0_0);
    bw1 = sbb64(bw1, a1_1, a0_1, b0_1);
    bw1 = sbb64(bw1, a1_2, a0_2, b0_2);
    u64 b0_3_s = a1_3 - a0_3 - static_cast<u64>(bw1);
    const u64 bw1_224 = (b0_3_s >> 63) & 1ULL;
    b0_3 = b0_3_s & 0xFFFFFFFFULL;

    u64 b1_0, b1_1, b1_2, b1_3;
    unsigned char c1 = adc64(0, a2_0, a0_0, b1_0);
    c1 = adc64(c1, a2_1, a0_1, b1_1);
    c1 = adc64(c1, a2_2, a0_2, b1_2);
    u64 b1_3_s = a2_3 + a0_3 + static_cast<u64>(c1);
    unsigned char sub1 = sbb64(0, b1_0, bw1_224, b1_0);
    sub1 = sbb64(sub1, b1_1, 0ULL, b1_1);
    sub1 = sbb64(sub1, b1_2, 0ULL, b1_2);
    b1_3_s -= sub1;
    const u64 c1_224 = b1_3_s >> 32;
    b1_3 = b1_3_s & 0xFFFFFFFFULL;

    u64 b2_0, b2_1, b2_2, b2_3;
    unsigned char cb2 = adc64(0, a3_0, c1_224, b2_0);
    cb2 = adc64(cb2, a3_1, 0ULL, b2_1);
    cb2 = adc64(cb2, a3_2, 0ULL, b2_2);
    u64 b2_3_s = a3_3 + cb2;
    const u64 c2_224 = b2_3_s >> 32;
    b2_3 = b2_3_s & 0xFFFFFFFFULL;

    u64 r0_0, r0_1, r0_2, r0_3;
    unsigned char bw2 = sbb64(0, b1_0, b0_0, r0_0);
    bw2 = sbb64(bw2, b1_1, b0_1, r0_1);
    bw2 = sbb64(bw2, b1_2, b0_2, r0_2);
    u64 r0_3_s = b1_3 - b0_3 - static_cast<u64>(bw2);
    const u64 bw2_224 = (r0_3_s >> 63) & 1ULL;
    r0_3 = r0_3_s & 0xFFFFFFFFULL;

    u64 r1_0, r1_1, r1_2, r1_3;
    unsigned char c2 = adc64(0, b2_0, b0_0, r1_0);
    c2 = adc64(c2, b2_1, b0_1, r1_1);
    c2 = adc64(c2, b2_2, b0_2, r1_2);
    u64 r1_3_s = b2_3 + b0_3 + static_cast<u64>(c2);
    unsigned char sub2 = sbb64(0, r1_0, bw2_224, r1_0);
    sub2 = sbb64(sub2, r1_1, 0ULL, r1_1);
    sub2 = sbb64(sub2, r1_2, 0ULL, r1_2);
    r1_3_s -= sub2;
    const u64 ct = (r1_3_s >> 32) + c2_224;
    r1_3 = r1_3_s & 0xFFFFFFFFULL;

    U448 out{};
    out.v[0] = r0_0;
    out.v[1] = r0_1;
    out.v[2] = r0_2;
    out.v[3] = r0_3 | (r1_0 << 32);
    out.v[4] = (r1_0 >> 32) | (r1_1 << 32);
    out.v[5] = (r1_1 >> 32) | (r1_2 << 32);
    out.v[6] = (r1_2 >> 32) | (r1_3 << 32);

    u64 cf = ct;
    P384_UNROLL(GCC unroll 2)
    for (int pass = 0; pass < 2; ++pass) {
        unsigned char c = 0;
        c = adc64(c, out.v[0], cf,       out.v[0]);
        c = adc64(c, out.v[1], 0ULL,     out.v[1]);
        c = adc64(c, out.v[2], 0ULL,     out.v[2]);
        c = adc64(c, out.v[3], cf << 32, out.v[3]);
        c = adc64(c, out.v[4], 0ULL,     out.v[4]);
        c = adc64(c, out.v[5], 0ULL,     out.v[5]);
        c = adc64(c, out.v[6], 0ULL,     out.v[6]);
        cf = c;
    }
    return csub(out);
}

static P384_NOINLINE U448 mul_mont224(const U448& a, const U448& b) {
    u64 t[14];
    mul7x7_reg(a, b, t);
    return mont224_red896(t);
}

static P384_NOINLINE U448 sqr_mont224(const U448& a) {
    u64 t[14];
    sqr7_reg(a, t);
    return mont224_red896(t);
}

// Verified short 447S + 13M Fermat inversion template
template <U448 (*MulFn)(const U448&, const U448&), U448 (*SqrFn)(const U448&)>
static P384_NOINLINE U448 inv_fermat(const U448& a) {
    auto sqrn = [](U448 x, int n) {
        for (int i = 0; i < n; ++i) x = SqrFn(x);
        return x;
    };
    U448 x1   = a;
    U448 x2   = MulFn(sqrn(x1, 1), x1);
    U448 x3   = MulFn(sqrn(x2, 1), x1);
    U448 x6   = MulFn(sqrn(x3, 3), x3);
    U448 x9   = MulFn(sqrn(x6, 3), x3);
    U448 x18  = MulFn(sqrn(x9, 9), x9);
    U448 x36  = MulFn(sqrn(x18, 18), x18);
    U448 x37  = MulFn(sqrn(x36, 1), x1);
    U448 x74  = MulFn(sqrn(x37, 37), x37);
    U448 x111 = MulFn(sqrn(x74, 37), x37);
    U448 x222 = MulFn(sqrn(x111, 111), x111);
    U448 x223 = MulFn(sqrn(x222, 1), x1);
    U448 t    = MulFn(sqrn(x223, 223), x222);
    return MulFn(sqrn(t, 2), x1);
}

static inline U448 inv_karatsuba(const U448& a) { return inv_fermat<mul_karatsuba, sqr_karatsuba>(a); }
static inline U448 inv_mont224(const U448& a)   { return inv_fermat<mul_mont224, sqr_mont224>(a); }

} // namespace fast_ed448

// ============================================================================
// 3. BLS12-381 G1 (6x u64): Spare-MSB CIOS mul + SOS sqr + Z/6 GLV
// ============================================================================

namespace fast_bls381 {

static constexpr u64 P[6] = {
    0xb9feffffffffaaabULL, 0x1eabfffeb153ffffULL, 0x6730d2a0f6b0f624ULL,
    0x64774b84f38512bfULL, 0x4b1ba7b6434bacd7ULL, 0x1a0111ea397fe69aULL
};

static constexpr u64 N0_U64 = 0x89f3fffcfffcfffdULL;

static constexpr U384 R_MONT = {{
    0x760900000002fffdULL, 0xebf4000bc40c0002ULL, 0x5f48985753c758baULL,
    0x77ce585370525745ULL, 0x5c071a97a256ec6dULL, 0x15f65ec3fa80e493ULL
}};

static constexpr U384 BETA_MONT = {{
    0xcd03c9e48671f071ULL, 0x5dab22461fcda5d2ULL, 0x587042afd3851b95ULL,
    0x8eb60ebe01bacb9eULL, 0x03f97d6e83d050d2ULL, 0x18f0206554638741ULL
}};

static P384_ALWAYS_INLINE U384 csub(const U384& a) { return limb_csub(a, P); }
static P384_ALWAYS_INLINE U384 add(const U384& a, const U384& b) { return limb_add_mod(a, b, P); }
static P384_ALWAYS_INLINE U384 sub(const U384& a, const U384& b) { return limb_sub_mod(a, b, P); }
static P384_ALWAYS_INLINE U384 neg(const U384& a) { return limb_neg_mod(a, P); }

// Register-resident unrolled Spare-MSB 6x u64 CIOS Montgomery multiplication (72 mulx)
static P384_NOINLINE U384 mul_cios(const U384& a, const U384& b) {
    u64 t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0, t5 = 0, t6 = 0;
    const u64 a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3], a4 = a.v[4], a5 = a.v[5];
    P384_UNROLL(GCC unroll 6)
    for (int i = 0; i < 6; ++i) {
        const u64 bi = b.v[i];
        u64 h0, h1, h2, h3, h4, h5;
        u64 l0 = mul64_hi(a0, bi, h0);
        u64 l1 = mul64_hi(a1, bi, h1);
        u64 l2 = mul64_hi(a2, bi, h2);
        u64 l3 = mul64_hi(a3, bi, h3);
        u64 l4 = mul64_hi(a4, bi, h4);
        u64 l5 = mul64_hi(a5, bi, h5);
        unsigned char c1 = 0, c2 = 0;
        u64 s;
        c1 = adc64(c1, t0, l0, t0);
        c1 = adc64(c1, t1, l1, s); c2 = adc64(c2, s, h0, t1);
        c1 = adc64(c1, t2, l2, s); c2 = adc64(c2, s, h1, t2);
        c1 = adc64(c1, t3, l3, s); c2 = adc64(c2, s, h2, t3);
        c1 = adc64(c1, t4, l4, s); c2 = adc64(c2, s, h3, t4);
        c1 = adc64(c1, t5, l5, s); c2 = adc64(c2, s, h4, t5);
        t6 = h5 + c1 + c2;

        const u64 m = t0 * N0_U64;
        u64 p0 = mul64_hi(m, P[0], h0);
        u64 p1 = mul64_hi(m, P[1], h1);
        u64 p2 = mul64_hi(m, P[2], h2);
        u64 p3 = mul64_hi(m, P[3], h3);
        u64 p4 = mul64_hi(m, P[4], h4);
        u64 p5 = mul64_hi(m, P[5], h5);
        u64 disc;
        c1 = adc64(0, t0, p0, disc);
        c2 = 0;
        c1 = adc64(c1, t1, p1, s); c2 = adc64(c2, s, h0, t0);
        c1 = adc64(c1, t2, p2, s); c2 = adc64(c2, s, h1, t1);
        c1 = adc64(c1, t3, p3, s); c2 = adc64(c2, s, h2, t2);
        c1 = adc64(c1, t4, p4, s); c2 = adc64(c2, s, h3, t3);
        c1 = adc64(c1, t5, p5, s); c2 = adc64(c2, s, h4, t4);
        c1 = adc64(c1, t6, 0ULL, s);
        (void)adc64(c2, s, h5, t5);
    }
    U384 out = {{t0, t1, t2, t3, t4, t5}};
    return csub(out);
}

// Register-resident unrolled Spare-MSB 6x u64 SOS Montgomery squaring (21 + 36 = 57 mulx)
static P384_NOINLINE U384 sqr_sos(const U384& a) {
    u64 w[12];
    sqr6_reg(a, w);
    u64 t0 = w[0], t1 = w[1], t2 = w[2], t3 = w[3], t4 = w[4], t5 = w[5];
    u64 carry_hi = 0;
    P384_UNROLL(GCC unroll 6)
    for (int i = 0; i < 6; ++i) {
        const u64 m = t0 * N0_U64;
        u64 h0, h1, h2, h3, h4, h5;
        u64 p0 = mul64_hi(m, P[0], h0);
        u64 p1 = mul64_hi(m, P[1], h1);
        u64 p2 = mul64_hi(m, P[2], h2);
        u64 p3 = mul64_hi(m, P[3], h3);
        u64 p4 = mul64_hi(m, P[4], h4);
        u64 p5 = mul64_hi(m, P[5], h5);
        u64 disc, s;
        unsigned char c1 = adc64(0, t0, p0, disc);
        unsigned char c2 = 0;
        c1 = adc64(c1, t1, p1, s); c2 = adc64(c2, s, h0, t0);
        c1 = adc64(c1, t2, p2, s); c2 = adc64(c2, s, h1, t1);
        c1 = adc64(c1, t3, p3, s); c2 = adc64(c2, s, h2, t2);
        c1 = adc64(c1, t4, p4, s); c2 = adc64(c2, s, h3, t3);
        c1 = adc64(c1, t5, p5, s); c2 = adc64(c2, s, h4, t4);
        u64 hi_sum = h5 + c1 + c2 + carry_hi;
        carry_hi = adc64(0, w[6 + i], hi_sum, t5);
    }
    U384 out = {{t0, t1, t2, t3, t4, t5}};
    return csub(out);
}

static inline U384 mul_beta_mont(const U384& a) { return mul_cios(a, BETA_MONT); }

// Sliding-window w=5 (378S + 82M) Fermat inversion in Montgomery domain
static P384_NOINLINE U384 inv_mont(const U384& a) {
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
    U384 odd[16];
    U384 a2 = sqr_sos(a);
    odd[0] = a;
    for (int k = 1; k < 16; ++k) odd[k] = mul_cios(odd[k - 1], a2);
    U384 res = odd[6];
    for (const auto& st : SCHED) {
        for (int s = 0; s < st.sqrs; ++s) res = sqr_sos(res);
        res = mul_cios(res, odd[st.odd_idx]);
    }
    return res;
}

} // namespace fast_bls381

// ============================================================================
// Unified Curve Traits & Montgomery Batch-Inversion (M=64) Pollard-rho Engine
// ============================================================================

template <typename FeT>
struct FastPt {
    FeT x{};
    FeT y{};
    bool inf = true;
};

struct TraitsP384Solinas {
    using Fe = U384;
    static constexpr size_t NLIMBS = 6;
    static constexpr bool IS_Z6 = false;
    static constexpr bool HAS_A = true;
    static constexpr const char* ID = "p384_solinas";
    static inline Fe one_domain() { return fast_p384::ONE_STD; }
    static inline Fe curve_a()    { return fast_p384::A_STD; }
    static inline Fe add(const Fe& a, const Fe& b) { return fast_p384::add(a, b); }
    static inline Fe sub(const Fe& a, const Fe& b) { return fast_p384::sub(a, b); }
    static inline Fe neg(const Fe& a)              { return fast_p384::neg(a); }
    static inline Fe mul(const Fe& a, const Fe& b) { return fast_p384::mul_solinas(a, b); }
    static inline Fe sqr(const Fe& a)              { return fast_p384::sqr_solinas(a); }
    static inline Fe inv(const Fe& a)              { return fast_p384::inv_solinas(a); }
    static inline u32 xhi_hash16(const Fe& x) {
        return p384_walk::walk_xhi_hash16_384(
            static_cast<u32>(x.v[2]), static_cast<u32>(x.v[2] >> 32),
            static_cast<u32>(x.v[3]), static_cast<u32>(x.v[3] >> 32),
            static_cast<u32>(x.v[4]), static_cast<u32>(x.v[4] >> 32),
            static_cast<u32>(x.v[5]), static_cast<u32>(x.v[5] >> 32));
    }
};

struct TraitsP384Mont128 {
    using Fe = U384;
    static constexpr size_t NLIMBS = 6;
    static constexpr bool IS_Z6 = false;
    static constexpr bool HAS_A = true;
    static constexpr const char* ID = "p384_mont128";
    static inline Fe one_domain() { return fast_p384::R_MONT; }
    static inline Fe curve_a()    { return fast_p384::A_MONT; }
    static inline Fe add(const Fe& a, const Fe& b) { return fast_p384::add(a, b); }
    static inline Fe sub(const Fe& a, const Fe& b) { return fast_p384::sub(a, b); }
    static inline Fe neg(const Fe& a)              { return fast_p384::neg(a); }
    static inline Fe mul(const Fe& a, const Fe& b) { return fast_p384::mul_mont128(a, b); }
    static inline Fe sqr(const Fe& a)              { return fast_p384::sqr_mont128(a); }
    static inline Fe inv(const Fe& a)              { return fast_p384::inv_mont128(a); }
    static inline u32 xhi_hash16(const Fe& x) { return TraitsP384Solinas::xhi_hash16(x); }
};

struct TraitsP384Cios {
    using Fe = U384;
    static constexpr size_t NLIMBS = 6;
    static constexpr bool IS_Z6 = false;
    static constexpr bool HAS_A = true;
    static constexpr const char* ID = "p384_cios";
    static inline Fe one_domain() { return fast_p384::R_MONT; }
    static inline Fe curve_a()    { return fast_p384::A_MONT; }
    static inline Fe add(const Fe& a, const Fe& b) { return fast_p384::add(a, b); }
    static inline Fe sub(const Fe& a, const Fe& b) { return fast_p384::sub(a, b); }
    static inline Fe neg(const Fe& a)              { return fast_p384::neg(a); }
    static inline Fe mul(const Fe& a, const Fe& b) { return fast_p384::mul_cios(a, b); }
    static inline Fe sqr(const Fe& a)              { return fast_p384::sqr_cios(a); }
    static inline Fe inv(const Fe& a)              { return fast_p384::inv_cios(a); }
    static inline u32 xhi_hash16(const Fe& x) { return TraitsP384Solinas::xhi_hash16(x); }
};

struct TraitsEd448Kar {
    using Fe = U448;
    static constexpr size_t NLIMBS = 7;
    static constexpr bool IS_Z6 = false;
    static constexpr bool HAS_A = true;
    static constexpr const char* ID = "ed448_karatsuba";
    static inline Fe one_domain() { return fast_ed448::ONE_STD; }
    static inline Fe curve_a()    { return fast_ed448::A_SW_STD; }
    static inline Fe add(const Fe& a, const Fe& b) { return fast_ed448::add(a, b); }
    static inline Fe sub(const Fe& a, const Fe& b) { return fast_ed448::sub(a, b); }
    static inline Fe neg(const Fe& a)              { return fast_ed448::neg(a); }
    static inline Fe mul(const Fe& a, const Fe& b) { return fast_ed448::mul_karatsuba(a, b); }
    static inline Fe sqr(const Fe& a)              { return fast_ed448::sqr_karatsuba(a); }
    static inline Fe inv(const Fe& a)              { return fast_ed448::inv_karatsuba(a); }
    static inline u32 xhi_hash16(const Fe& x) {
        return p384_walk::walk_xhi_hash16_448(
            static_cast<u32>(x.v[2]), static_cast<u32>(x.v[2] >> 32),
            static_cast<u32>(x.v[3]), static_cast<u32>(x.v[3] >> 32),
            static_cast<u32>(x.v[4]), static_cast<u32>(x.v[4] >> 32),
            static_cast<u32>(x.v[5]), static_cast<u32>(x.v[5] >> 32),
            static_cast<u32>(x.v[6]), static_cast<u32>(x.v[6] >> 32));
    }
};

struct TraitsEd448Mont224 {
    using Fe = U448;
    static constexpr size_t NLIMBS = 7;
    static constexpr bool IS_Z6 = false;
    static constexpr bool HAS_A = true;
    static constexpr const char* ID = "ed448_mont224";
    static inline Fe one_domain() { return fast_ed448::R_MONT; }
    static inline Fe curve_a()    { return fast_ed448::A_SW_MONT; }
    static inline Fe add(const Fe& a, const Fe& b) { return fast_ed448::add(a, b); }
    static inline Fe sub(const Fe& a, const Fe& b) { return fast_ed448::sub(a, b); }
    static inline Fe neg(const Fe& a)              { return fast_ed448::neg(a); }
    static inline Fe mul(const Fe& a, const Fe& b) { return fast_ed448::mul_mont224(a, b); }
    static inline Fe sqr(const Fe& a)              { return fast_ed448::sqr_mont224(a); }
    static inline Fe inv(const Fe& a)              { return fast_ed448::inv_mont224(a); }
    static inline u32 xhi_hash16(const Fe& x) { return TraitsEd448Kar::xhi_hash16(x); }
};

struct TraitsBls381Cios {
    using Fe = U384;
    static constexpr size_t NLIMBS = 6;
    static constexpr bool IS_Z6 = true;
    static constexpr bool HAS_A = false;
    static constexpr const char* ID = "bls381_cios";
    static inline Fe one_domain() { return fast_bls381::R_MONT; }
    static inline Fe curve_a()    { return U384{{0, 0, 0, 0, 0, 0}}; }
    static inline Fe add(const Fe& a, const Fe& b) { return fast_bls381::add(a, b); }
    static inline Fe sub(const Fe& a, const Fe& b) { return fast_bls381::sub(a, b); }
    static inline Fe neg(const Fe& a)              { return fast_bls381::neg(a); }
    static inline Fe mul(const Fe& a, const Fe& b) { return fast_bls381::mul_cios(a, b); }
    static inline Fe sqr(const Fe& a)              { return fast_bls381::sqr_sos(a); }
    static inline Fe inv(const Fe& a)              { return fast_bls381::inv_mont(a); }
    static inline u32 xhi_hash16(const Fe& x) { return TraitsP384Solinas::xhi_hash16(x); }
};

// Perform ONE full Pollard-rho step across M=64 walkers with Montgomery batch inversion!
// Matches p384_ec_cpu::cpu_step_* bit-for-bit (including corner cases, deferred escape,
// 2-hit 22-bit Brent filter, sticky trap bit, and 32-byte DpRecord emission).
template <typename Traits, bool RECORD_DPS>
static P384_NOINLINE void batch_walk_step_m64(
        FastPt<typename Traits::Fe> (&pts)[BATCH_M],
        u32 (&meta)[BATCH_M],
        u32 base_walker_id,
        u32 step_num,
        const std::vector<FastPt<typename Traits::Fe>>& jump_tbl,
        u32 k_mask,
        u32 dp_mask,
        bool enable_brent,
        u32 brent_snap_period,
        u64& dp_counter,
        std::vector<p384_walk::DpRecord>* dp_out = nullptr) {
    using Fe = typename Traits::Fe;
    using namespace p384_walk;

    enum Mode : uint8_t { M_ADD = 0, M_DBL = 1, M_INF = 2, M_INV = 3 };

    u32 jump_s[BATCH_M];
    Mode modes[BATCH_M];
    Fe den[BATCH_M];
    Fe pref[BATCH_M];

    Fe prod = Traits::one_domain();
    bool any_batch = false;

    for (u32 w = 0; w < BATCH_M; ++w) {
        const auto& pt = pts[w];
        u32 raw_idx = 0u;
        if (!pt.inf) {
            const u32 x0 = static_cast<u32>(pt.x.v[0]);
            const u32 x1 = static_cast<u32>(pt.x.v[0] >> 32);
            const u32 x2 = static_cast<u32>(pt.x.v[1]);
            const u32 x3 = static_cast<u32>(pt.x.v[1] >> 32);
            raw_idx = walk_jump_idx_raw(x0, x1, x2, x3, k_mask);
        }
        const u32 esc_in = ((meta[w] & META_ESC_BIT) != 0u) ? 1u : 0u;
        const u32 s = (raw_idx + esc_in) & k_mask;
        jump_s[w] = s;
        const auto& R = jump_tbl[s];

        if (__builtin_expect(pt.inf, 0)) {
            modes[w] = M_INF;
        } else if (__builtin_expect(pt.x == R.x, 0)) {
            if (pt.y == Traits::neg(R.y) || limb_is_zero(pt.y)) {
                modes[w] = M_INV;
            } else {
                modes[w] = M_DBL;
                den[w] = Traits::add(pt.y, pt.y);
                pref[w] = prod;
                prod = Traits::mul(prod, den[w]);
                any_batch = true;
            }
        } else {
            modes[w] = M_ADD;
            den[w] = Traits::sub(R.x, pt.x);
            pref[w] = prod;
            prod = Traits::mul(prod, den[w]);
            any_batch = true;
        }
    }

    Fe inv_prod = any_batch ? Traits::inv(prod) : Traits::one_domain();

    for (u32 w = BATCH_M; w-- > 0u;) {
        auto& pt = pts[w];
        const u32 s = jump_s[w];
        const auto& R = jump_tbl[s];
        const Mode m = modes[w];

        if (__builtin_expect(m == M_ADD, 1)) {
            const Fe inv_d = Traits::mul(inv_prod, pref[w]);
            inv_prod = Traits::mul(inv_prod, den[w]);
            const Fe lam = Traits::mul(Traits::sub(R.y, pt.y), inv_d);
            const Fe x3  = Traits::sub(Traits::sub(Traits::sqr(lam), pt.x), R.x);
            const Fe y3  = Traits::sub(Traits::mul(lam, Traits::sub(pt.x, x3)), pt.y);
            pt.x = x3;
            pt.y = y3;
            pt.inf = false;
        } else if (m == M_DBL) {
            const Fe inv_d = Traits::mul(inv_prod, pref[w]);
            inv_prod = Traits::mul(inv_prod, den[w]);
            const Fe x2 = Traits::sqr(pt.x);
            Fe num = Traits::add(Traits::add(x2, x2), x2);
            if constexpr (Traits::HAS_A) {
                num = Traits::add(num, Traits::curve_a());
            }
            const Fe lam = Traits::mul(num, inv_d);
            const Fe x3  = Traits::sub(Traits::sub(Traits::sqr(lam), pt.x), pt.x);
            const Fe y3  = Traits::sub(Traits::mul(lam, Traits::sub(pt.x, x3)), pt.y);
            pt.x = x3;
            pt.y = y3;
            pt.inf = false;
        } else if (m == M_INF) {
            pt = R;
        } else {
            pt.x = Fe{};
            pt.y = Fe{};
            pt.inf = true;
        }

        u32 sig_nonid = 0u;
        if (__builtin_expect(!pt.inf, 1)) {
            if constexpr (Traits::IS_Z6) {
                const Fe xb  = fast_bls381::mul_beta_mont(pt.x);
                const Fe xb2 = Traits::neg(Traits::add(pt.x, xb));
                Fe best = pt.x;
                if (limb_lt(xb, best))  { best = xb;  sig_nonid = 1u; }
                if (limb_lt(xb2, best)) { best = xb2; sig_nonid = 1u; }
                pt.x = best;
                if ((pt.y.v[0] & 1ULL) != 0ULL) {
                    pt.y = Traits::neg(pt.y);
                    sig_nonid = 1u;
                }
            } else {
                if ((pt.y.v[0] & 1ULL) != 0ULL) {
                    pt.y = Traits::neg(pt.y);
                    sig_nonid = 1u;
                }
            }
        }

        u32 mw = meta[w];
        u32 trap = (mw & META_TRAP_BIT);
        u32 esc_cnt = (mw >> META_ESC_SHIFT) & META_ESC_MASK_5B;
        u32 brent_snap = (mw & META_BRENT_MASK);
        u32 suspect_bit = (mw & META_SUSPECT_BIT);
        u32 queued_bit = (mw & META_QUEUED_BIT);
        u32 next_esc = 0u;

        if (__builtin_expect(!pt.inf, 1)) {
            const u32 x0 = static_cast<u32>(pt.x.v[0]);
            const u32 x1 = static_cast<u32>(pt.x.v[0] >> 32);
            const u32 x2 = static_cast<u32>(pt.x.v[1]);
            const u32 x3 = static_cast<u32>(pt.x.v[1] >> 32);
            const u32 next_s_raw = walk_jump_idx_raw(x0, x1, x2, x3, k_mask);
            if (__builtin_expect(sig_nonid && (next_s_raw == s), 0)) {
                next_esc = META_ESC_BIT;
                trap = META_TRAP_BIT;
                esc_cnt = (esc_cnt + 1u) & META_ESC_MASK_5B;
            }
            if (enable_brent) {
                const u32 h22 = walk_brent_hash22(x0, x1, x2, x3);
                if ((step_num & (brent_snap_period - 1u)) == 1u) {
                    brent_snap = h22;
                } else if (__builtin_expect(h22 == brent_snap, 0)) {
                    if (!suspect_bit) {
                        suspect_bit = META_SUSPECT_BIT;
                    } else if (!queued_bit) {
                        queued_bit = META_QUEUED_BIT;
                        trap = META_TRAP_BIT;
                    }
                }
            }

            if (__builtin_expect((x0 & dp_mask) == 0u, 0)) {
                ++dp_counter;
                if constexpr (RECORD_DPS) {
                    if (dp_out) {
                        const u32 hi16 = Traits::xhi_hash16(pt.x);
                        const u32 y0 = static_cast<u32>(pt.y.v[0]);
                        const u32 flags = (y0 & 1u)
                                        | ((trap != 0u) ? DP_FLAG_TRAP : 0u)
                                        | ((esc_cnt & 0xFFFu) << 4)
                                        | (hi16 << 16);
                        dp_out->push_back(DpRecord{
                            x0, x1, x2, x3,
                            base_walker_id + w, step_num, y0, flags
                        });
                    }
                }
            }
        }

        meta[w] = brent_snap | next_esc | trap | (pt.inf ? META_INF_BIT : 0u) | suspect_bit
                | (esc_cnt << META_ESC_SHIFT) | queued_bit;
    }
}

// ============================================================================
// Deterministic 128-bit SplitMix64 Seeding & Fast Comb Jump-Table Builders
// ============================================================================

static inline u64 splitmix64_next(u64& state) {
    u64 z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline void seed_scalar128(u64 seed_base, u32 idx, u64& lo, u64& hi) {
    u64 st = (seed_base * 0xbf58476d1ce4e5b9ULL) ^
             (static_cast<u64>(idx) * 0x9e3779b97f4a7c15ULL + 0x243f6a8885a308d3ULL);
    lo = splitmix64_next(st);
    hi = splitmix64_next(st);
    if ((lo | hi) == 0ULL) lo = 1ULL;
}

template <typename Traits>
static inline FastPt<typename Traits::Fe> fast_pt_add(
        const FastPt<typename Traits::Fe>& P,
        const FastPt<typename Traits::Fe>& Q) {
    using Fe = typename Traits::Fe;
    if (P.inf) return Q;
    if (Q.inf) return P;
    if (P.x == Q.x) {
        if (P.y == Traits::neg(Q.y) || limb_is_zero(P.y)) return FastPt<Fe>{{}, {}, true};
        Fe x2 = Traits::sqr(P.x);
        Fe num = Traits::add(Traits::add(x2, x2), x2);
        if constexpr (Traits::HAS_A) num = Traits::add(num, Traits::curve_a());
        Fe lam = Traits::mul(num, Traits::inv(Traits::add(P.y, P.y)));
        Fe x3 = Traits::sub(Traits::sub(Traits::sqr(lam), P.x), P.x);
        Fe y3 = Traits::sub(Traits::mul(lam, Traits::sub(P.x, x3)), P.y);
        return FastPt<Fe>{x3, y3, false};
    }
    Fe lam = Traits::mul(Traits::sub(Q.y, P.y), Traits::inv(Traits::sub(Q.x, P.x)));
    Fe x3 = Traits::sub(Traits::sub(Traits::sqr(lam), P.x), Q.x);
    Fe y3 = Traits::sub(Traits::mul(lam, Traits::sub(P.x, x3)), P.y);
    return FastPt<Fe>{x3, y3, false};
}

template <typename Traits>
static std::vector<FastPt<typename Traits::Fe>> build_fast_points(
        u32 count, u64 seed_base, const FastPt<typename Traits::Fe>& gen) {
    using Fe = typename Traits::Fe;
    using Pt = FastPt<Fe>;
    std::vector<Pt> out(count);
    if (count == 0u) return out;

    std::vector<Pt> bases(16);
    bases[0] = gen;
    for (int w = 1; w < 16; ++w) {
        Pt cur = bases[w - 1];
        for (int d = 0; d < 8; ++d) cur = fast_pt_add<Traits>(cur, cur);
        bases[w] = cur;
    }

    std::vector<std::vector<Pt>> comb(16, std::vector<Pt>(256));
    #pragma omp parallel for schedule(static)
    for (int w = 0; w < 16; ++w) {
        comb[w][0] = Pt{{}, {}, true};
        comb[w][1] = bases[w];
        for (int v = 2; v < 256; ++v) {
            comb[w][v] = fast_pt_add<Traits>(comb[w][v - 1], bases[w]);
        }
    }

    constexpr u32 B = 128u;
    const u32 n_batches = (count + B - 1u) / B;
    #pragma omp parallel for schedule(static)
    for (int bi = 0; bi < static_cast<int>(n_batches); ++bi) {
        const u32 start = static_cast<u32>(bi) * B;
        const u32 end = (start + B < count) ? (start + B) : count;
        const u32 len = end - start;
        std::vector<u64> slo(len), shi(len);
        std::vector<Pt> acc(len, Pt{{}, {}, true});
        for (u32 j = 0; j < len; ++j) seed_scalar128(seed_base, start + j, slo[j], shi[j]);

        std::vector<Fe> dx(len), pref(len);
        std::vector<uint8_t> mode(len), byte_v(len);

        for (int win = 0; win < 16; ++win) {
            Fe prod = Traits::one_domain();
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
                    dx[j] = Traits::sub(comb[win][b].x, acc[j].x);
                    pref[j] = prod;
                    prod = Traits::mul(prod, dx[j]);
                    any_batch = true;
                }
            }
            Fe inv_prod = any_batch ? Traits::inv(prod) : Traits::one_domain();
            for (u32 j = len; j-- > 0u;) {
                if (mode[j] == 1u) {
                    const Pt& Q = comb[win][byte_v[j]];
                    const Fe inv_d = Traits::mul(inv_prod, pref[j]);
                    inv_prod = Traits::mul(inv_prod, dx[j]);
                    const Fe lam = Traits::mul(Traits::sub(Q.y, acc[j].y), inv_d);
                    const Fe x3  = Traits::sub(Traits::sub(Traits::sqr(lam), acc[j].x), Q.x);
                    const Fe y3  = Traits::sub(Traits::mul(lam, Traits::sub(acc[j].x, x3)), acc[j].y);
                    acc[j] = Pt{x3, y3, false};
                } else if (mode[j] == 2u) {
                    acc[j] = fast_pt_add<Traits>(acc[j], comb[win][byte_v[j]]);
                }
            }
        }
        for (u32 j = 0; j < len; ++j) out[start + j] = acc[j];
    }
    return out;
}

static inline FastPt<U384> p384_gen_std() {
    auto g = p384_ec_cpu::p384::generator();
    return FastPt<U384>{fe384_to_u64(g.x), fe384_to_u64(g.y), false};
}
static inline FastPt<U384> p384_gen_mont() {
    auto g = p384_ec_cpu::p384::to_mont_pt(p384_ec_cpu::p384::generator());
    return FastPt<U384>{fe384_to_u64(g.x), fe384_to_u64(g.y), false};
}
static inline FastPt<U448> ed448_gen_std() {
    auto g = p384_ec_cpu::ed448::generator_sw();
    return FastPt<U448>{fe448_to_u64(g.x), fe448_to_u64(g.y), false};
}
static inline FastPt<U448> ed448_gen_mont() {
    auto g = p384_ec_cpu::ed448::to_mont_pt(p384_ec_cpu::ed448::generator_sw());
    return FastPt<U448>{fe448_to_u64(g.x), fe448_to_u64(g.y), false};
}
static inline FastPt<U384> bls381_gen_mont() {
    auto g = p384_ec_cpu::bls381::to_mont_pt(p384_ec_cpu::bls381::generator());
    return FastPt<U384>{fe384_to_u64(g.x), fe384_to_u64(g.y), false};
}

// ============================================================================
// Random Canonical Element Generation
// ============================================================================

static inline U384 rand_canon_384(u64& rng, const u64 (&p)[6]) {
    for (;;) {
        U384 x{};
        for (size_t i = 0; i < 6; ++i) x.v[i] = splitmix64_next(rng);
        if (p[5] < (1ULL << 61)) x.v[5] &= 0x1FFFFFFFFFFFFFFFULL;
        U384 c = limb_csub(x, p);
        if (c == x) return x;
    }
}

static inline U448 rand_canon_448(u64& rng, const u64 (&p)[7]) {
    for (;;) {
        U448 x{};
        for (size_t i = 0; i < 7; ++i) x.v[i] = splitmix64_next(rng);
        U448 c = limb_csub(x, p);
        if (c == x) return x;
    }
}

// ============================================================================
// Self-Test Suite (10,000 canonical inputs/primitive + 1,000 walk steps/engine)
// ============================================================================

struct SelfTestReport {
    bool all_passed = true;
    u64 total_field_checks = 0;
    u64 total_walk_steps_verified = 0;
    u64 total_dp_memcmp_verified = 0;
    u64 total_mismatches = 0;
};

static u64 test_p384_fields(int n_inputs) {
    std::vector<U384> a_vec(n_inputs), b_vec(n_inputs);
    a_vec[0] = {{0, 0, 0, 0, 0, 0}};
    b_vec[0] = {{0, 0, 0, 0, 0, 0}};
    a_vec[1] = {{1, 0, 0, 0, 0, 0}};
    b_vec[1] = {{1, 0, 0, 0, 0, 0}};
    a_vec[2] = {{fast_p384::P[0] - 1, fast_p384::P[1], fast_p384::P[2], fast_p384::P[3], fast_p384::P[4], fast_p384::P[5]}};
    b_vec[2] = a_vec[2];
    a_vec[3] = a_vec[2];
    b_vec[3] = {{1, 0, 0, 0, 0, 0}};
    a_vec[4] = {{0xFFFFFFFFFFFFFFFFULL, 0, 0, 0, 0, 0}};
    b_vec[4] = {{0, 0xFFFFFFFFFFFFFFFFULL, 0, 0, 0, 0}};
    a_vec[5] = fast_p384::R_MONT;
    b_vec[5] = fast_p384::R_MONT;
    u64 rng = 0x1111222233334444ULL;
    for (int i = 6; i < n_inputs; ++i) {
        a_vec[i] = rand_canon_384(rng, fast_p384::P);
        b_vec[i] = rand_canon_384(rng, fast_p384::P);
    }

    std::atomic<u64> err{0};
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n_inputs; ++i) {
        const U384 a = a_vec[i], b = b_vec[i];
        const auto ra = u64_to_fe384(a), rb = u64_to_fe384(b);

        if (u64_to_fe384(fast_p384::add(a, b)) != p384_cpu::p384::add(ra, rb)) ++err;
        if (u64_to_fe384(fast_p384::sub(a, b)) != p384_cpu::p384::sub(ra, rb)) ++err;

        if (u64_to_fe384(fast_p384::mul_solinas(a, b)) != p384_cpu::p384::mul_solinas(ra, rb)) ++err;
        if (u64_to_fe384(fast_p384::sqr_solinas(a))    != p384_cpu::p384::sqr_solinas(ra)) ++err;
        if (u64_to_fe384(fast_p384::inv_solinas(a))    != p384_cpu::p384::inv_std(ra)) ++err;

        const auto ref_m_mul = p384_cpu::p384::mul_mont128(ra, rb);
        const auto ref_m_sqr = p384_cpu::p384::sqr_mont128(ra);
        const auto ref_m_inv = p384_cpu::p384::inv_mont(ra);
        if (u64_to_fe384(fast_p384::mul_mont128(a, b)) != ref_m_mul) ++err;
        if (u64_to_fe384(fast_p384::sqr_mont128(a))    != ref_m_sqr) ++err;
        if (u64_to_fe384(fast_p384::inv_mont128(a))    != ref_m_inv) ++err;

        if (u64_to_fe384(fast_p384::mul_cios(a, b))    != ref_m_mul) ++err;
        if (u64_to_fe384(fast_p384::sqr_cios(a))       != ref_m_sqr) ++err;
        if (u64_to_fe384(fast_p384::inv_cios(a))       != ref_m_inv) ++err;
    }
    return err.load();
}

static u64 test_ed448_fields(int n_inputs) {
    std::vector<U448> a_vec(n_inputs), b_vec(n_inputs);
    a_vec[0] = {{0, 0, 0, 0, 0, 0, 0}};
    b_vec[0] = {{0, 0, 0, 0, 0, 0, 0}};
    a_vec[1] = {{1, 0, 0, 0, 0, 0, 0}};
    b_vec[1] = {{1, 0, 0, 0, 0, 0, 0}};
    a_vec[2] = {{fast_ed448::P[0] - 1, fast_ed448::P[1], fast_ed448::P[2], fast_ed448::P[3],
                 fast_ed448::P[4], fast_ed448::P[5], fast_ed448::P[6]}};
    b_vec[2] = a_vec[2];
    a_vec[3] = {{0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0x00000000FFFFFFFFULL, 0, 0, 0}};
    b_vec[3] = a_vec[3];
    a_vec[4] = {{0, 0, 0, 0x0000000100000000ULL, 0, 0, 0}};
    b_vec[4] = a_vec[2];
    a_vec[5] = fast_ed448::R_MONT;
    b_vec[5] = fast_ed448::R_MONT;
    u64 rng = 0x5555666677778888ULL;
    for (int i = 6; i < n_inputs; ++i) {
        a_vec[i] = rand_canon_448(rng, fast_ed448::P);
        b_vec[i] = rand_canon_448(rng, fast_ed448::P);
    }

    std::atomic<u64> err{0};
    if (u64_to_fe448(fast_ed448::A_SW_MONT) != p384_ec_cpu::ed448::A_SW_MONT) ++err;
    if (u64_to_fe448(fast_ed448::A_SW_STD)  != p384_ec_cpu::ed448::A_SW_STD) ++err;

    auto g_ed = p384_ec_cpu::ed448::generator_ed();
    auto g_sw = p384_cpu::ed448::ed448_to_sw(g_ed);
    auto g_rt = p384_cpu::ed448::sw_to_ed448(g_sw);
    if (g_sw.x != p384_ec_cpu::ed448::BX_SW_STD || g_sw.y != p384_ec_cpu::ed448::BY_SW_STD) ++err;
    if (g_rt.x != g_ed.x || g_rt.y != g_ed.y || g_rt.inf) ++err;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n_inputs; ++i) {
        const U448 a = a_vec[i], b = b_vec[i];
        const auto ra = u64_to_fe448(a), rb = u64_to_fe448(b);

        if (u64_to_fe448(fast_ed448::add(a, b)) != p384_cpu::ed448::add(ra, rb)) ++err;
        if (u64_to_fe448(fast_ed448::sub(a, b)) != p384_cpu::ed448::sub(ra, rb)) ++err;

        if (u64_to_fe448(fast_ed448::mul_karatsuba(a, b)) != p384_cpu::ed448::mul_karatsuba(ra, rb)) ++err;
        if (u64_to_fe448(fast_ed448::sqr_karatsuba(a))    != p384_cpu::ed448::sqr_karatsuba(ra)) ++err;
        if (u64_to_fe448(fast_ed448::inv_karatsuba(a))    != p384_cpu::ed448::inv_std(ra)) ++err;

        if (u64_to_fe448(fast_ed448::mul_mont224(a, b))   != p384_cpu::ed448::mul_mont224(ra, rb)) ++err;
        if (u64_to_fe448(fast_ed448::sqr_mont224(a))      != p384_cpu::ed448::sqr_mont224(ra)) ++err;
        if (u64_to_fe448(fast_ed448::inv_mont224(a))      != p384_cpu::ed448::inv_mont(ra)) ++err;
    }
    return err.load();
}

static u64 test_bls381_fields(int n_inputs) {
    std::vector<U384> a_vec(n_inputs), b_vec(n_inputs);
    a_vec[0] = {{0, 0, 0, 0, 0, 0}};
    b_vec[0] = {{0, 0, 0, 0, 0, 0}};
    a_vec[1] = {{1, 0, 0, 0, 0, 0}};
    b_vec[1] = {{1, 0, 0, 0, 0, 0}};
    a_vec[2] = {{fast_bls381::P[0] - 1, fast_bls381::P[1], fast_bls381::P[2], fast_bls381::P[3], fast_bls381::P[4], fast_bls381::P[5]}};
    b_vec[2] = a_vec[2];
    a_vec[3] = fast_bls381::R_MONT;
    b_vec[3] = fast_bls381::BETA_MONT;
    u64 rng = 0x9999AAAABBBBCCCCULL;
    for (int i = 4; i < n_inputs; ++i) {
        a_vec[i] = rand_canon_384(rng, fast_bls381::P);
        b_vec[i] = rand_canon_384(rng, fast_bls381::P);
    }

    std::atomic<u64> err{0};
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n_inputs; ++i) {
        const U384 a = a_vec[i], b = b_vec[i];
        const auto ra = u64_to_fe384(a), rb = u64_to_fe384(b);

        if (u64_to_fe384(fast_bls381::add(a, b))       != p384_cpu::bls381::add(ra, rb)) ++err;
        if (u64_to_fe384(fast_bls381::sub(a, b))       != p384_cpu::bls381::sub(ra, rb)) ++err;
        if (u64_to_fe384(fast_bls381::mul_cios(a, b))  != p384_cpu::bls381::mul_cios(ra, rb)) ++err;
        if (u64_to_fe384(fast_bls381::sqr_sos(a))      != p384_cpu::bls381::sqr_cios(ra)) ++err;
        if (u64_to_fe384(fast_bls381::inv_mont(a))     != p384_cpu::bls381::inv_mont(ra)) ++err;
        if (u64_to_fe384(fast_bls381::mul_beta_mont(a))!= p384_cpu::bls381::mul_beta_mont(ra)) ++err;
    }
    return err.load();
}

template <typename Traits, typename RefPt, typename RefStepFn>
static u64 test_walk_engine(
        const FastPt<typename Traits::Fe>& gen,
        u64 seed_jump, u64 seed_walk,
        RefStepFn ref_step_fn,
        u64& steps_verified_out,
        u64& dp_memcmp_out) {
    constexpr u32 TEST_K = 256u;
    constexpr u32 TEST_K_MASK = TEST_K - 1u;
    constexpr u32 TEST_DP_MASK = 0x3Fu;
    constexpr u32 N_STEPS = 1000u;

    auto fast_jump = build_fast_points<Traits>(TEST_K, seed_jump, gen);
    auto fast_init = build_fast_points<Traits>(BATCH_M, seed_walk, gen);

    fast_init[0] = FastPt<typename Traits::Fe>{{}, {}, true};
    {
        const auto& target1 = fast_jump[17];
        const u32 s1 = p384_walk::walk_jump_idx_raw(
            static_cast<u32>(target1.x.v[0]), static_cast<u32>(target1.x.v[0] >> 32),
            static_cast<u32>(target1.x.v[1]), static_cast<u32>(target1.x.v[1] >> 32), TEST_K_MASK);
        fast_jump[s1] = target1;
        fast_init[1] = target1;

        const auto& target2 = fast_jump[29];
        const u32 s2 = p384_walk::walk_jump_idx_raw(
            static_cast<u32>(target2.x.v[0]), static_cast<u32>(target2.x.v[0] >> 32),
            static_cast<u32>(target2.x.v[1]), static_cast<u32>(target2.x.v[1] >> 32), TEST_K_MASK);
        if (s2 != s1) {
            fast_jump[s2] = target2;
            fast_init[2] = FastPt<typename Traits::Fe>{target2.x, Traits::neg(target2.y), false};
        }
    }

    auto to_ref_pt = [](const FastPt<typename Traits::Fe>& p) -> RefPt {
        if constexpr (Traits::NLIMBS == 6) {
            return RefPt{u64_to_fe384(p.x), u64_to_fe384(p.y), p.inf};
        } else {
            return RefPt{u64_to_fe448(p.x), u64_to_fe448(p.y), p.inf};
        }
    };

    std::vector<RefPt> ref_jump(TEST_K);
    for (u32 i = 0; i < TEST_K; ++i) ref_jump[i] = to_ref_pt(fast_jump[i]);

    FastPt<typename Traits::Fe> f_pts[BATCH_M];
    u32 f_meta[BATCH_M];
    std::vector<RefPt> r_pts(BATCH_M);
    std::vector<u32> r_meta(BATCH_M);
    for (u32 w = 0; w < BATCH_M; ++w) {
        f_pts[w] = fast_init[w];
        f_meta[w] = f_pts[w].inf ? p384_walk::META_INF_BIT : 0u;
        r_pts[w] = to_ref_pt(fast_init[w]);
        r_meta[w] = f_meta[w];
    }

    u64 fast_dp_cnt = 0;
    std::vector<std::vector<p384_walk::DpRecord>> fast_dps_by_w(BATCH_M);
    std::vector<p384_walk::DpRecord> step_dps;
    step_dps.reserve(64);
    for (u32 step = 1; step <= N_STEPS; ++step) {
        step_dps.clear();
        batch_walk_step_m64<Traits, true>(
            f_pts, f_meta, 0u, step, fast_jump, TEST_K_MASK, TEST_DP_MASK,
            true, BRENT_SNAP_PERIOD, fast_dp_cnt, &step_dps);
        for (const auto& rec : step_dps) {
            fast_dps_by_w[rec.walker_id].push_back(rec);
        }
    }

    std::atomic<u64> err{0};
    std::atomic<u64> dbl_hits{0}, inv_hits{0}, inf_hits{0}, dp_checked{0};
    #pragma omp parallel for schedule(static)
    for (int wi = 0; wi < static_cast<int>(BATCH_M); ++wi) {
        const u32 w = static_cast<u32>(wi);
        RefPt rp = r_pts[w];
        u32 rm = r_meta[w];
        std::vector<p384_walk::DpRecord> ref_dps;
        ref_dps.reserve(32);

        for (u32 step = 1; step <= N_STEPS; ++step) {
            auto sr = ref_step_fn(rp, rm, w, step, ref_jump, TEST_K_MASK, TEST_DP_MASK);
            if (sr.corner_dbl) ++dbl_hits;
            if (sr.corner_inv) ++inv_hits;
            if (sr.corner_inf) ++inf_hits;
            if (sr.emitted_dp) ref_dps.push_back(sr.dp);
        }

        RefPt fp_end = to_ref_pt(f_pts[w]);
        if (fp_end.inf != rp.inf || f_meta[w] != rm) {
            ++err;
        } else if (!rp.inf && (fp_end.x != rp.x || fp_end.y != rp.y)) {
            ++err;
        }

        const auto& fd = fast_dps_by_w[w];
        if (fd.size() != ref_dps.size()) {
            ++err;
        } else {
            for (size_t k = 0; k < fd.size(); ++k) {
                if (std::memcmp(&fd[k], &ref_dps[k], sizeof(p384_walk::DpRecord)) != 0) {
                    ++err;
                } else {
                    ++dp_checked;
                }
            }
        }
    }

    if (dbl_hits.load() == 0 || inv_hits.load() == 0 || inf_hits.load() == 0) ++err;
    if (dp_checked.load() == 0) ++err;

    steps_verified_out += static_cast<u64>(N_STEPS) * BATCH_M;
    dp_memcmp_out += dp_checked.load();
    return err.load();
}

static SelfTestReport run_self_test() {
    SelfTestReport rep{};
    constexpr int N_FIELD = 10000;
    auto t0 = std::chrono::steady_clock::now();

    std::printf("=== Paper #3 Symmetric CPU Baseline Self-Test ===\n");
    std::printf("Mode: %s | OpenMP max_threads=%d\n",
                P384_HAS_BMI2_ADX ? "x86-64 BMI2+ADX (mulx/adcx/adox)" : "Portable fallback",
#if defined(_OPENMP)
                omp_get_max_threads()
#else
                1
#endif
    );

    u64 e_p384 = test_p384_fields(N_FIELD);
    rep.total_field_checks += static_cast<u64>(N_FIELD) * 11ULL;
    rep.total_mismatches += e_p384;
    std::printf("  [Field] NIST P-384 (Solinas, Mont128, CIOS: add/sub/mul/sqr/inv x %d): %s (mismatches=%llu)\n",
                N_FIELD, e_p384 == 0 ? "PASS" : "FAIL", static_cast<unsigned long long>(e_p384));

    u64 e_ed448 = test_ed448_fields(N_FIELD);
    rep.total_field_checks += static_cast<u64>(N_FIELD) * 8ULL;
    rep.total_mismatches += e_ed448;
    std::printf("  [Field] Ed448 Goldilocks (Karatsuba, Mont224 + birational map: add/sub/mul/sqr/inv x %d): %s (mismatches=%llu)\n",
                N_FIELD, e_ed448 == 0 ? "PASS" : "FAIL", static_cast<unsigned long long>(e_ed448));

    u64 e_bls = test_bls381_fields(N_FIELD);
    rep.total_field_checks += static_cast<u64>(N_FIELD) * 6ULL;
    rep.total_mismatches += e_bls;
    std::printf("  [Field] BLS12-381 G1 (CIOS mul, SOS sqr, add/sub/inv/beta x %d): %s (mismatches=%llu)\n",
                N_FIELD, e_bls == 0 ? "PASS" : "FAIL", static_cast<unsigned long long>(e_bls));

    auto run_walk_check = [&](const char* label, u64 err_cnt) {
        rep.total_mismatches += err_cnt;
        std::printf("  [Walk ] %-28s (1,000 steps x M=64, dbl/inv/inf + 32B DP memcmp): %s (mismatches=%llu)\n",
                    label, err_cnt == 0 ? "PASS" : "FAIL", static_cast<unsigned long long>(err_cnt));
    };

    run_walk_check("p384_solinas (Z/2)",
        test_walk_engine<TraitsP384Solinas, p384_ec_cpu::Pt384>(
            p384_gen_std(), 0xA101ULL, 0xB101ULL,
            [](p384_ec_cpu::Pt384& p, u32& m, u32 wid, u32 st, const std::vector<p384_ec_cpu::Pt384>& jt, u32 km, u32 dm) {
                return p384_ec_cpu::cpu_step_p384(p, m, wid, st, jt, km, dm, false, false, true, BRENT_SNAP_PERIOD);
            }, rep.total_walk_steps_verified, rep.total_dp_memcmp_verified));

    run_walk_check("p384_mont128 (Z/2)",
        test_walk_engine<TraitsP384Mont128, p384_ec_cpu::Pt384>(
            p384_gen_mont(), 0xA102ULL, 0xB102ULL,
            [](p384_ec_cpu::Pt384& p, u32& m, u32 wid, u32 st, const std::vector<p384_ec_cpu::Pt384>& jt, u32 km, u32 dm) {
                return p384_ec_cpu::cpu_step_p384(p, m, wid, st, jt, km, dm, true, false, true, BRENT_SNAP_PERIOD);
            }, rep.total_walk_steps_verified, rep.total_dp_memcmp_verified));

    run_walk_check("p384_cios (Z/2)",
        test_walk_engine<TraitsP384Cios, p384_ec_cpu::Pt384>(
            p384_gen_mont(), 0xA103ULL, 0xB103ULL,
            [](p384_ec_cpu::Pt384& p, u32& m, u32 wid, u32 st, const std::vector<p384_ec_cpu::Pt384>& jt, u32 km, u32 dm) {
                return p384_ec_cpu::cpu_step_p384(p, m, wid, st, jt, km, dm, true, false, true, BRENT_SNAP_PERIOD);
            }, rep.total_walk_steps_verified, rep.total_dp_memcmp_verified));

    run_walk_check("ed448_karatsuba (Z/2 SW)",
        test_walk_engine<TraitsEd448Kar, p384_ec_cpu::Pt448>(
            ed448_gen_std(), 0xA201ULL, 0xB201ULL,
            [](p384_ec_cpu::Pt448& p, u32& m, u32 wid, u32 st, const std::vector<p384_ec_cpu::Pt448>& jt, u32 km, u32 dm) {
                return p384_ec_cpu::cpu_step_ed448(p, m, wid, st, jt, km, dm, false, false, true, BRENT_SNAP_PERIOD);
            }, rep.total_walk_steps_verified, rep.total_dp_memcmp_verified));

    run_walk_check("ed448_mont224 (Z/2 SW)",
        test_walk_engine<TraitsEd448Mont224, p384_ec_cpu::Pt448>(
            ed448_gen_mont(), 0xA202ULL, 0xB202ULL,
            [](p384_ec_cpu::Pt448& p, u32& m, u32 wid, u32 st, const std::vector<p384_ec_cpu::Pt448>& jt, u32 km, u32 dm) {
                return p384_ec_cpu::cpu_step_ed448(p, m, wid, st, jt, km, dm, true, false, true, BRENT_SNAP_PERIOD);
            }, rep.total_walk_steps_verified, rep.total_dp_memcmp_verified));

    run_walk_check("bls381_cios (Z/6 GLV)",
        test_walk_engine<TraitsBls381Cios, p384_ec_cpu::Pt384>(
            bls381_gen_mont(), 0xA301ULL, 0xB301ULL,
            [](p384_ec_cpu::Pt384& p, u32& m, u32 wid, u32 st, const std::vector<p384_ec_cpu::Pt384>& jt, u32 km, u32 dm) {
                return p384_ec_cpu::cpu_step_bls381(p, m, wid, st, jt, km, dm, false, true, BRENT_SNAP_PERIOD);
            }, rep.total_walk_steps_verified, rep.total_dp_memcmp_verified));

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    rep.all_passed = (rep.total_mismatches == 0);
    std::printf("Self-Test Summary: %s | field_checks=%llu | walk_steps=%llu | dp_memcmp=%llu | mismatches=%llu | %.2f s\n",
                rep.all_passed ? "ALL PASSED" : "FAILED",
                static_cast<unsigned long long>(rep.total_field_checks),
                static_cast<unsigned long long>(rep.total_walk_steps_verified),
                static_cast<unsigned long long>(rep.total_dp_memcmp_verified),
                static_cast<unsigned long long>(rep.total_mismatches), dt);
    return rep;
}

// ============================================================================
// Statistics Helpers: Summary, Exact Two-Sided Sign Test, Exact Wilcoxon,
// 95% & 99% Bootstrap CI
// ============================================================================

struct SummaryStats {
    double median = 0.0;
    double mean = 0.0;
    double iqr = 0.0;
    double cv_pct = 0.0;
    double ci95_lo = 0.0;
    double ci95_hi = 0.0;
    double min_v = 0.0;
    double max_v = 0.0;
};

static double quantile_sorted(const std::vector<double>& s, double q) {
    if (s.empty()) return 0.0;
    double idx = q * static_cast<double>(s.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = static_cast<size_t>(std::ceil(idx));
    if (lo == hi) return s[lo];
    double f = idx - static_cast<double>(lo);
    return s[lo] * (1.0 - f) + s[hi] * f;
}

static SummaryStats compute_stats(const std::vector<double>& vals, u64 seed = 0x51A75EEDULL) {
    SummaryStats st{};
    if (vals.empty()) return st;
    std::vector<double> s = vals;
    std::sort(s.begin(), s.end());
    st.min_v  = s.front();
    st.max_v  = s.back();
    st.median = quantile_sorted(s, 0.50);
    st.iqr    = quantile_sorted(s, 0.75) - quantile_sorted(s, 0.25);
    double sum = std::accumulate(s.begin(), s.end(), 0.0);
    st.mean = sum / static_cast<double>(s.size());
    double var = 0.0;
    for (double v : s) var += (v - st.mean) * (v - st.mean);
    if (s.size() > 1) var /= static_cast<double>(s.size() - 1);
    st.cv_pct = (st.mean > 0.0) ? (100.0 * std::sqrt(var) / st.mean) : 0.0;

    constexpr int B = 10000;
    std::vector<double> boots(B);
    std::vector<double> sample(vals.size());
    u64 rng = seed;
    for (int b = 0; b < B; ++b) {
        for (size_t i = 0; i < vals.size(); ++i) {
            sample[i] = vals[static_cast<size_t>(splitmix64_next(rng) % vals.size())];
        }
        std::sort(sample.begin(), sample.end());
        boots[b] = quantile_sorted(sample, 0.50);
    }
    std::sort(boots.begin(), boots.end());
    st.ci95_lo = quantile_sorted(boots, 0.025);
    st.ci95_hi = quantile_sorted(boots, 0.975);
    return st;
}

static double binom_choose(int n, int k) {
    if (k < 0 || k > n) return 0.0;
    double r = 1.0;
    for (int i = 1; i <= k; ++i) r = r * static_cast<double>(n - k + i) / static_cast<double>(i);
    return r;
}

static double exact_two_sided_sign_p(int wins, int n) {
    if (n <= 0) return 1.0;
    int k = std::min(wins, n - wins);
    double tail = 0.0;
    for (int i = 0; i <= k; ++i) tail += binom_choose(n, i);
    return std::min(1.0, 2.0 * tail / std::ldexp(1.0, n));
}

static void exact_wilcoxon_signed_rank(const std::vector<double>& diffs, double& w_plus_out, double& p_out) {
    std::vector<std::pair<double, int>> nz;
    for (double d : diffs) {
        if (std::fabs(d) > 1e-15) nz.push_back({std::fabs(d), d > 0.0 ? 1 : -1});
    }
    int m = static_cast<int>(nz.size());
    if (m == 0) { w_plus_out = 0.0; p_out = 1.0; return; }
    std::sort(nz.begin(), nz.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<double> ranks(m);
    for (int i = 0; i < m;) {
        int j = i + 1;
        while (j < m && std::fabs(nz[j].first - nz[i].first) <= 1e-15) ++j;
        double avg_r = 0.5 * static_cast<double>(i + 1 + j);
        for (int t = i; t < j; ++t) ranks[t] = avg_r;
        i = j;
    }
    double total_r = 0.0, w_plus = 0.0;
    for (int i = 0; i < m; ++i) {
        total_r += ranks[i];
        if (nz[i].second > 0) w_plus += ranks[i];
    }
    w_plus_out = w_plus;
    double obs_dist = std::fabs(w_plus - 0.5 * total_r);
    u32 total_masks = 1u << m;
    u32 ge = 0u;
    for (u32 mask = 0u; mask < total_masks; ++mask) {
        double wp = 0.0;
        for (int i = 0; i < m; ++i) {
            if ((mask >> i) & 1u) wp += ranks[i];
        }
        if (std::fabs(wp - 0.5 * total_r) + 1e-12 >= obs_dist) ++ge;
    }
    p_out = static_cast<double>(ge) / static_cast<double>(total_masks);
}

struct PairedComparison {
    std::string name;
    std::string category;
    std::string proposal;
    std::string control;
    double median_delta_pct = 0.0;
    double mean_delta_pct = 0.0;
    double ci95_lo_pct = 0.0;
    double ci95_hi_pct = 0.0;
    double ci99_lo_pct = 0.0;
    double ci99_hi_pct = 0.0;
    int sign_S = 0;
    int sign_n = 0;
    double sign_p = 1.0;
    double wilcoxon_W = 0.0;
    double wilcoxon_p = 1.0;
};

static PairedComparison compute_paired(
        const std::string& name, const std::string& category,
        const std::string& prop_id, const std::string& ctrl_id,
        const std::vector<double>& prop_rates, const std::vector<double>& ctrl_rates) {
    PairedComparison pc{};
    pc.name = name;
    pc.category = category;
    pc.proposal = prop_id;
    pc.control = ctrl_id;
    const size_t n = std::min(prop_rates.size(), ctrl_rates.size());
    pc.sign_n = static_cast<int>(n);
    std::vector<double> rel_pct(n), diffs(n);
    int wins = 0;
    for (size_t i = 0; i < n; ++i) {
        double d = prop_rates[i] - ctrl_rates[i];
        diffs[i] = d;
        if (d > 0.0) ++wins;
        rel_pct[i] = (ctrl_rates[i] > 0.0) ? (100.0 * d / ctrl_rates[i]) : 0.0;
    }
    pc.sign_S = wins;
    pc.sign_p = exact_two_sided_sign_p(wins, static_cast<int>(n));
    exact_wilcoxon_signed_rank(diffs, pc.wilcoxon_W, pc.wilcoxon_p);

    std::vector<double> s = rel_pct;
    std::sort(s.begin(), s.end());
    pc.median_delta_pct = quantile_sorted(s, 0.50);
    pc.mean_delta_pct = std::accumulate(s.begin(), s.end(), 0.0) / static_cast<double>(n);

    constexpr int B = 20000;
    std::vector<double> boots(B);
    std::vector<double> sample(n);
    u64 rng = 0xB00757A9ULL ^ static_cast<u64>(n);
    for (int b = 0; b < B; ++b) {
        for (size_t i = 0; i < n; ++i) {
            sample[i] = rel_pct[static_cast<size_t>(splitmix64_next(rng) % n)];
        }
        std::sort(sample.begin(), sample.end());
        boots[b] = quantile_sorted(sample, 0.50);
    }
    std::sort(boots.begin(), boots.end());
    pc.ci95_lo_pct = quantile_sorted(boots, 0.025);
    pc.ci95_hi_pct = quantile_sorted(boots, 0.975);
    pc.ci99_lo_pct = quantile_sorted(boots, 0.005);
    pc.ci99_hi_pct = quantile_sorted(boots, 0.995);
    return pc;
}

// ============================================================================
// CPU Metadata Reader (/proc/cpuinfo)
// ============================================================================

struct CpuMetadata {
    std::string model_name = "Unknown CPU";
    int logical_cpus = 1;
    int physical_cores = 1;
    bool has_bmi2_runtime = false;
    bool has_adx_runtime = false;
    bool has_avx2_runtime = false;
    bool has_avx512f_runtime = false;
    bool has_avx512ifma_runtime = false;
    std::string bmi2_adx_flags;
    std::string compiler_version;
    std::string compiler_flags;
    int max_threads = 1;
};

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out += c;
    }
    return out;
}

static CpuMetadata read_cpu_metadata() {
    CpuMetadata meta{};
    meta.logical_cpus = static_cast<int>(std::thread::hardware_concurrency());
#if defined(_OPENMP)
    meta.max_threads = omp_get_max_threads();
#else
    meta.max_threads = 1;
#endif
#if defined(__VERSION__)
    meta.compiler_version = std::string("g++ ") + __VERSION__;
#else
    meta.compiler_version = "unknown";
#endif
    std::string fl = "-O3 -std=c++20 -Wall -Wextra -Werror";
#if defined(__BMI2__)
    fl += " -mbmi2";
#endif
#if defined(__ADX__)
    fl += " -madx";
#endif
#if defined(_OPENMP)
    fl += " -fopenmp";
#endif
    meta.compiler_flags = fl;

    std::ifstream ifs("/proc/cpuinfo");
    if (ifs) {
        std::string line;
        int proc_cnt = 0;
        int parsed_cores = 0;
        std::string flags_line;
        while (std::getline(ifs, line)) {
            if (line.rfind("processor", 0) == 0) {
                ++proc_cnt;
            } else if (line.rfind("model name", 0) == 0 && meta.model_name == "Unknown CPU") {
                auto pos = line.find(':');
                if (pos != std::string::npos) {
                    std::string val = line.substr(pos + 1);
                    while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) val.erase(val.begin());
                    while (!val.empty() && (val.back() == '\r' || val.back() == ' ')) val.pop_back();
                    meta.model_name = val;
                }
            } else if (line.rfind("cpu cores", 0) == 0 && parsed_cores == 0) {
                auto pos = line.find(':');
                if (pos != std::string::npos) parsed_cores = std::atoi(line.substr(pos + 1).c_str());
            } else if (line.rfind("flags", 0) == 0 && flags_line.empty()) {
                auto pos = line.find(':');
                if (pos != std::string::npos) flags_line = " " + line.substr(pos + 1) + " ";
            }
        }
        if (proc_cnt > 0) meta.logical_cpus = proc_cnt;
        meta.physical_cores = (parsed_cores > 0) ? parsed_cores : std::max(1, meta.logical_cpus / 2);
        meta.has_bmi2_runtime = (flags_line.find(" bmi2 ") != std::string::npos);
        meta.has_adx_runtime  = (flags_line.find(" adx ") != std::string::npos);
        meta.has_avx2_runtime = (flags_line.find(" avx2 ") != std::string::npos);
        meta.has_avx512f_runtime = (flags_line.find(" avx512f ") != std::string::npos);
        meta.has_avx512ifma_runtime = (flags_line.find(" avx512ifma ") != std::string::npos);
    } else {
        meta.physical_cores = std::max(1, meta.logical_cpus / 2);
    }

    std::vector<std::string> toks;
    if (meta.has_bmi2_runtime) toks.push_back("bmi2");
    if (meta.has_adx_runtime) toks.push_back("adx");
    if (meta.has_avx2_runtime) toks.push_back("avx2");
    if (meta.has_avx512f_runtime) toks.push_back("avx512f");
    if (meta.has_avx512ifma_runtime) toks.push_back("avx512ifma");
    for (size_t i = 0; i < toks.size(); ++i) {
        if (i) meta.bmi2_adx_flags += " ";
        meta.bmi2_adx_flags += toks[i];
    }
    return meta;
}

// ============================================================================
// Dynamic-Work-Queue OpenMP Benchmark Runners
// ============================================================================

static volatile u64 g_bench_sink = 0;

template <typename Fe, Fe (*OpFn)(const Fe&, const Fe&)>
static double run_field_mul_trial(
        int n_threads, u64 total_chunks, u64 ops_per_chunk,
        const Fe& seed_a, const Fe& seed_b, double& elapsed_ms_out) {
    std::atomic<u64> next_chunk{0};
    std::atomic<u64> sink_acc{0};

    auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel num_threads(n_threads)
    {
        int tid = 0;
#if defined(_OPENMP)
        tid = omp_get_thread_num();
#endif
        Fe a = seed_a;
        Fe b = seed_b;
        a.v[0] ^= static_cast<u64>(tid + 1) * 0x9e3779b97f4a7c15ULL;
        b.v[0] ^= static_cast<u64>(tid + 7) * 0xbf58476d1ce4e5b9ULL;
        a.v[sizeof(Fe) / 8 - 1] &= 0x0FFFFFFFFFFFFFFFULL;
        b.v[sizeof(Fe) / 8 - 1] &= 0x0FFFFFFFFFFFFFFFULL;

        while (true) {
            u64 ch = next_chunk.fetch_add(1ULL, std::memory_order_relaxed);
            if (ch >= total_chunks) break;
            Fe x0 = a, x1 = b, x2 = a, x3 = b;
            x2.v[0] ^= ch;
            x3.v[0] ^= (ch * 3ULL + 1ULL);
            const u64 iters = ops_per_chunk / 4ULL;
            for (u64 k = 0; k < iters; ++k) {
                x0 = OpFn(x0, b);
                x1 = OpFn(x1, a);
                x2 = OpFn(x2, x0);
                x3 = OpFn(x3, x1);
            }
            a = x2;
            b = x3;
        }
        sink_acc.fetch_xor(a.v[0] ^ b.v[0], std::memory_order_relaxed);
    }
    auto t1 = std::chrono::steady_clock::now();
    g_bench_sink ^= sink_acc.load(std::memory_order_relaxed);

    double sec = std::chrono::duration<double>(t1 - t0).count();
    elapsed_ms_out = sec * 1000.0;
    const double total_ops = static_cast<double>(total_chunks) * static_cast<double>(ops_per_chunk);
    return (total_ops / sec) * 1e-6;
}

template <typename Fe, Fe (*SqrFn)(const Fe&)>
static double run_field_sqr_trial(
        int n_threads, u64 total_chunks, u64 ops_per_chunk,
        const Fe& seed_a, double& elapsed_ms_out) {
    std::atomic<u64> next_chunk{0};
    std::atomic<u64> sink_acc{0};

    auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel num_threads(n_threads)
    {
        int tid = 0;
#if defined(_OPENMP)
        tid = omp_get_thread_num();
#endif
        Fe x0 = seed_a, x1 = seed_a, x2 = seed_a, x3 = seed_a;
        x0.v[0] ^= static_cast<u64>(tid * 4 + 1) * 0x9e3779b97f4a7c15ULL;
        x1.v[0] ^= static_cast<u64>(tid * 4 + 2) * 0xbf58476d1ce4e5b9ULL;
        x2.v[0] ^= static_cast<u64>(tid * 4 + 3) * 0x94d049bb133111ebULL;
        x3.v[0] ^= static_cast<u64>(tid * 4 + 4) * 0x243f6a8885a308d3ULL;
        x0.v[sizeof(Fe) / 8 - 1] &= 0x0FFFFFFFFFFFFFFFULL;
        x1.v[sizeof(Fe) / 8 - 1] &= 0x0FFFFFFFFFFFFFFFULL;
        x2.v[sizeof(Fe) / 8 - 1] &= 0x0FFFFFFFFFFFFFFFULL;
        x3.v[sizeof(Fe) / 8 - 1] &= 0x0FFFFFFFFFFFFFFFULL;

        while (true) {
            u64 ch = next_chunk.fetch_add(1ULL, std::memory_order_relaxed);
            if (ch >= total_chunks) break;
            const u64 iters = ops_per_chunk / 4ULL;
            for (u64 k = 0; k < iters; ++k) {
                x0 = SqrFn(x0);
                x1 = SqrFn(x1);
                x2 = SqrFn(x2);
                x3 = SqrFn(x3);
            }
        }
        sink_acc.fetch_xor(x0.v[0] ^ x1.v[0] ^ x2.v[0] ^ x3.v[0], std::memory_order_relaxed);
    }
    auto t1 = std::chrono::steady_clock::now();
    g_bench_sink ^= sink_acc.load(std::memory_order_relaxed);

    double sec = std::chrono::duration<double>(t1 - t0).count();
    elapsed_ms_out = sec * 1000.0;
    const double total_ops = static_cast<double>(total_chunks) * static_cast<double>(ops_per_chunk);
    return (total_ops / sec) * 1e-6;
}

template <typename Fe>
struct alignas(64) ThreadWalkState {
    FastPt<Fe> pts[BATCH_M];
    u32 meta[BATCH_M];
    u32 step_num = 0;
};

template <typename Traits>
static double run_walk_trial(
        int n_threads, u64 total_chunks, u32 steps_per_chunk,
        const std::vector<FastPt<typename Traits::Fe>>& jump_tbl,
        std::vector<ThreadWalkState<typename Traits::Fe>>& thread_states,
        double& elapsed_ms_out, u64& dp_total_out) {
    std::atomic<u64> next_chunk{0};
    std::atomic<u64> dp_total{0};
    std::atomic<u64> sink_acc{0};

    auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel num_threads(n_threads)
    {
        int tid = 0;
#if defined(_OPENMP)
        tid = omp_get_thread_num();
#endif
        auto& st = thread_states[static_cast<size_t>(tid)];
        u64 local_dps = 0;
        const u32 base_wid = static_cast<u32>(tid) * BATCH_M;

        while (true) {
            u64 ch = next_chunk.fetch_add(1ULL, std::memory_order_relaxed);
            if (ch >= total_chunks) break;
            for (u32 s = 0; s < steps_per_chunk; ++s) {
                ++st.step_num;
                batch_walk_step_m64<Traits, false>(
                    st.pts, st.meta, base_wid, st.step_num, jump_tbl,
                    JUMP_K_MASK, BENCH_DP_MASK, true, BRENT_SNAP_PERIOD, local_dps);
            }
        }
        dp_total.fetch_add(local_dps, std::memory_order_relaxed);
        sink_acc.fetch_xor(st.pts[0].x.v[0] ^ st.pts[BATCH_M - 1].y.v[0], std::memory_order_relaxed);
    }
    auto t1 = std::chrono::steady_clock::now();
    g_bench_sink ^= sink_acc.load(std::memory_order_relaxed);

    double sec = std::chrono::duration<double>(t1 - t0).count();
    elapsed_ms_out = sec * 1000.0;
    dp_total_out = dp_total.load(std::memory_order_relaxed);
    const double total_iters = static_cast<double>(total_chunks)
                             * static_cast<double>(steps_per_chunk)
                             * static_cast<double>(BATCH_M);
    return (total_iters / sec) * 1e-6;
}

// ============================================================================
// Calibration & Benchmark Orchestration
// ============================================================================

struct TrialPoint {
    int trial = 0;
    int order_pos = 0;
    double elapsed_ms = 0.0;
    double rate = 0.0;
    u64 dp_emitted = 0;
};

struct VariantResult {
    std::string id;
    std::string curve;
    std::string engine;
    std::string category;
    std::string unit;
    int threads = 1;
    SummaryStats stats{};
    std::vector<TrialPoint> trials;
};

template <typename Fe, Fe (*OpFn)(const Fe&, const Fe&)>
static u64 calibrate_field_mul_chunks(int n_threads, u64 ops_per_chunk, double target_ms, const Fe& sa, const Fe& sb) {
    double ms = 0.0;
    u64 probe = static_cast<u64>(std::max(16, n_threads * 8));
    (void)run_field_mul_trial<Fe, OpFn>(n_threads, probe, ops_per_chunk, sa, sb, ms);
    if (ms < 1.0) ms = 1.0;
    u64 scaled = static_cast<u64>(std::llround(static_cast<double>(probe) * (target_ms / ms)));
    return std::max<u64>(static_cast<u64>(n_threads * 16), scaled);
}

template <typename Fe, Fe (*SqrFn)(const Fe&)>
static u64 calibrate_field_sqr_chunks(int n_threads, u64 ops_per_chunk, double target_ms, const Fe& sa) {
    double ms = 0.0;
    u64 probe = static_cast<u64>(std::max(16, n_threads * 8));
    (void)run_field_sqr_trial<Fe, SqrFn>(n_threads, probe, ops_per_chunk, sa, ms);
    if (ms < 1.0) ms = 1.0;
    u64 scaled = static_cast<u64>(std::llround(static_cast<double>(probe) * (target_ms / ms)));
    return std::max<u64>(static_cast<u64>(n_threads * 16), scaled);
}

template <typename Traits>
static u64 calibrate_walk_chunks(
        int n_threads, u32 steps_per_chunk, double target_ms,
        const std::vector<FastPt<typename Traits::Fe>>& jt,
        std::vector<ThreadWalkState<typename Traits::Fe>>& states) {
    double ms = 0.0;
    u64 dp = 0;
    u64 probe = static_cast<u64>(std::max(16, n_threads * 4));
    (void)run_walk_trial<Traits>(n_threads, probe, steps_per_chunk, jt, states, ms, dp);
    if (ms < 1.0) ms = 1.0;
    u64 scaled = static_cast<u64>(std::llround(static_cast<double>(probe) * (target_ms / ms)));
    return std::max<u64>(static_cast<u64>(n_threads * 12), scaled);
}

static std::vector<int> default_thread_schedule(int max_t) {
    static constexpr int CANDS[] = {1, 6, 12, 24, 48, 64, 96, 128};
    std::vector<int> out;
    for (int c : CANDS) {
        if (c <= max_t) out.push_back(c);
    }
    if (out.empty() || out.back() != max_t) out.push_back(max_t);
    return out;
}

static std::vector<int> parse_thread_csv(const std::string& s, int max_t) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        int v = std::atoi(tok.c_str());
        if (v >= 1 && v <= max_t) out.push_back(v);
    }
    if (out.empty()) return default_thread_schedule(max_t);
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// ============================================================================
// JSON Writer (Strict LF Line Endings!)
// ============================================================================

static void write_variant_json(std::ostream& os, const VariantResult& vr, const std::string& indent) {
    os << indent << "{\n";
    os << indent << "  \"id\": \"" << vr.id << "\",\n";
    os << indent << "  \"curve\": \"" << vr.curve << "\",\n";
    os << indent << "  \"engine\": \"" << vr.engine << "\",\n";
    os << indent << "  \"category\": \"" << vr.category << "\",\n";
    os << indent << "  \"unit\": \"" << vr.unit << "\",\n";
    os << indent << "  \"threads\": " << vr.threads << ",\n";
    os << indent << "  \"n_trials\": " << vr.trials.size() << ",\n";
    os << indent << std::fixed << std::setprecision(4);
    os << indent << "  \"median\": " << vr.stats.median << ",\n";
    os << indent << "  \"mean\": " << vr.stats.mean << ",\n";
    os << indent << "  \"iqr\": " << vr.stats.iqr << ",\n";
    os << indent << "  \"cv_pct\": " << vr.stats.cv_pct << ",\n";
    os << indent << "  \"ci95_lo\": " << vr.stats.ci95_lo << ",\n";
    os << indent << "  \"ci95_hi\": " << vr.stats.ci95_hi << ",\n";
    os << indent << "  \"min\": " << vr.stats.min_v << ",\n";
    os << indent << "  \"max\": " << vr.stats.max_v << ",\n";
    os << indent << "  \"trials\": [\n";
    for (size_t i = 0; i < vr.trials.size(); ++i) {
        const auto& tr = vr.trials[i];
        os << indent << "    {\"trial\": " << tr.trial
           << ", \"order_pos\": " << tr.order_pos
           << ", \"elapsed_ms\": " << std::fixed << std::setprecision(3) << tr.elapsed_ms
           << ", \"rate\": " << std::fixed << std::setprecision(4) << tr.rate
           << ", \"dp_emitted\": " << tr.dp_emitted << "}"
           << (i + 1 < vr.trials.size() ? "," : "") << "\n";
    }
    os << indent << "  ]\n";
    os << indent << "}";
}

static bool write_json_report(
        const std::string& path,
        const CpuMetadata& cpu,
        const SelfTestReport* selftest,
        const std::vector<int>& thread_counts,
        int peak_threads,
        const std::vector<VariantResult>& scaling_results,
        const std::vector<VariantResult>& showdown_results,
        const std::vector<PairedComparison>& paired) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::fprintf(stderr, "ERROR: Failed to open output JSON path: %s\n", path.c_str());
        return false;
    }

    ofs << "{\n";
    ofs << "  \"schema_version\": \"phase2_cpu_baseline_v1\",\n";
    ofs << "  \"protocol\": \"2x6_12_balanced_counterbalanced_paired\",\n";
    ofs << "  \"sign_test_rule\": \"exact_two_sided_binomial_S_ge_11_p_0.006348\",\n";
    ofs << "  \"batch_inversion_M\": " << BATCH_M << ",\n";
    ofs << "  \"jump_table_K\": " << JUMP_K << ",\n";
    ofs << "  \"dp_bits\": 16,\n";
    ofs << "  \"peak_threads\": " << peak_threads << ",\n";
    ofs << "  \"thread_counts\": [";
    for (size_t i = 0; i < thread_counts.size(); ++i) {
        if (i) ofs << ", ";
        ofs << thread_counts[i];
    }
    ofs << "],\n";

    ofs << "  \"cpu\": {\n";
    ofs << "    \"model_name\": \"" << json_escape(cpu.model_name) << "\",\n";
    ofs << "    \"logical_cpus\": " << cpu.logical_cpus << ",\n";
    ofs << "    \"physical_cores\": " << cpu.physical_cores << ",\n";
    ofs << "    \"bmi2_adx_flags\": \"" << json_escape(cpu.bmi2_adx_flags) << "\",\n";
    ofs << "    \"compiled_with_bmi2_adx\": " << (P384_HAS_BMI2_ADX ? "true" : "false") << ",\n";
    ofs << "    \"compiler_version\": \"" << json_escape(cpu.compiler_version) << "\",\n";
    ofs << "    \"compiler_flags\": \"" << json_escape(cpu.compiler_flags) << "\",\n";
    ofs << "    \"max_threads\": " << cpu.max_threads << "\n";
    ofs << "  },\n";

    if (selftest) {
        ofs << "  \"self_test\": {\n";
        ofs << "    \"all_passed\": " << (selftest->all_passed ? "true" : "false") << ",\n";
        ofs << "    \"inputs_per_primitive\": 10000,\n";
        ofs << "    \"walk_steps_per_engine\": 1000,\n";
        ofs << "    \"total_field_checks\": " << selftest->total_field_checks << ",\n";
        ofs << "    \"total_walk_steps_verified\": " << selftest->total_walk_steps_verified << ",\n";
        ofs << "    \"total_dp_memcmp_verified\": " << selftest->total_dp_memcmp_verified << ",\n";
        ofs << "    \"total_mismatches\": " << selftest->total_mismatches << "\n";
        ofs << "  },\n";
    }

    ofs << "  \"thread_scaling\": [\n";
    for (size_t i = 0; i < scaling_results.size(); ++i) {
        write_variant_json(ofs, scaling_results[i], "    ");
        ofs << (i + 1 < scaling_results.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n";

    ofs << "  \"peak_showdown_variants\": [\n";
    for (size_t i = 0; i < showdown_results.size(); ++i) {
        write_variant_json(ofs, showdown_results[i], "    ");
        ofs << (i + 1 < showdown_results.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n";

    ofs << "  \"paired_comparisons\": [\n";
    for (size_t i = 0; i < paired.size(); ++i) {
        const auto& pc = paired[i];
        ofs << "    {\n";
        ofs << "      \"name\": \"" << pc.name << "\",\n";
        ofs << "      \"category\": \"" << pc.category << "\",\n";
        ofs << "      \"proposal\": \"" << pc.proposal << "\",\n";
        ofs << "      \"control\": \"" << pc.control << "\",\n";
        ofs << std::fixed << std::setprecision(4);
        ofs << "      \"median_delta_pct\": " << pc.median_delta_pct << ",\n";
        ofs << "      \"mean_delta_pct\": " << pc.mean_delta_pct << ",\n";
        ofs << "      \"ci95_lo_pct\": " << pc.ci95_lo_pct << ",\n";
        ofs << "      \"ci95_hi_pct\": " << pc.ci95_hi_pct << ",\n";
        ofs << "      \"ci99_lo_pct\": " << pc.ci99_lo_pct << ",\n";
        ofs << "      \"ci99_hi_pct\": " << pc.ci99_hi_pct << ",\n";
        ofs << "      \"sign_test_S\": " << pc.sign_S << ",\n";
        ofs << "      \"sign_test_n\": " << pc.sign_n << ",\n";
        ofs << std::fixed << std::setprecision(6);
        ofs << "      \"sign_test_p_two_sided\": " << pc.sign_p << ",\n";
        ofs << std::fixed << std::setprecision(2);
        ofs << "      \"wilcoxon_W_plus\": " << pc.wilcoxon_W << ",\n";
        ofs << std::fixed << std::setprecision(6);
        ofs << "      \"wilcoxon_p_two_sided\": " << pc.wilcoxon_p << "\n";
        ofs << "    }" << (i + 1 < paired.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
    return ofs.good();
}

} // namespace

// ============================================================================
// Main Entry Point
// ============================================================================

int main(int argc, char** argv) {
    bool do_selftest = false;
    bool do_bench = false;
    bool quick_mode = false;
    std::string out_path;
    std::string threads_csv;
    int warmup_ms = 6000;
    double trial_ms = 400.0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--self-test") {
            do_selftest = true;
        } else if (arg == "--bench") {
            do_bench = true;
        } else if (arg == "--quick") {
            quick_mode = true;
            warmup_ms = 500;
            trial_ms = 80.0;
        } else if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (arg == "--threads" && i + 1 < argc) {
            threads_csv = argv[++i];
        } else if (arg == "--warmup-ms" && i + 1 < argc) {
            warmup_ms = std::atoi(argv[++i]);
        } else if (arg == "--trial-ms" && i + 1 < argc) {
            trial_ms = std::atof(argv[++i]);
        } else if (arg == "--help" || arg == "-h") {
            std::printf("Usage: %s [--self-test] [--bench] [--out path.json] [--threads 1,6,12,24] [--warmup-ms N] [--trial-ms N] [--quick]\n", argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            return 2;
        }
    }

    if (!do_selftest && !do_bench) {
        do_bench = true;
    }

    SelfTestReport st_rep{};
    bool has_selftest = false;
    if (do_selftest) {
        st_rep = run_self_test();
        has_selftest = true;
        if (!st_rep.all_passed) return 1;
        if (!do_bench) return 0;
    }

    const CpuMetadata cpu = read_cpu_metadata();
    const std::vector<int> thread_counts = threads_csv.empty()
        ? default_thread_schedule(cpu.max_threads)
        : parse_thread_csv(threads_csv, cpu.max_threads);
    const int peak_threads = thread_counts.back();

    std::printf("\n=== Paper #3 Symmetric CPU Baseline Benchmark ===\n");
    std::printf("CPU       : %s (%d physical / %d logical, max_threads=%d)\n",
                cpu.model_name.c_str(), cpu.physical_cores, cpu.logical_cpus, cpu.max_threads);
    std::printf("Compiler  : %s | %s\n", cpu.compiler_version.c_str(), cpu.compiler_flags.c_str());
    std::printf("ISA flags : %s (compiled BMI2+ADX=%s)\n",
                cpu.bmi2_adx_flags.c_str(), P384_HAS_BMI2_ADX ? "ON" : "OFF");
    std::printf("Threads   :");
    for (int t : thread_counts) std::printf(" %d", t);
    std::printf(" (peak=%dT, batch M=%u, K=%u, target=%.0f ms/trial%s)\n",
                peak_threads, BATCH_M, JUMP_K, trial_ms, quick_mode ? ", QUICK" : "");

    std::printf("Building K=%u independent curve jump tables and walker batches...\n", JUMP_K);
    auto t_build0 = std::chrono::steady_clock::now();
    auto jt_p384_std   = build_fast_points<TraitsP384Solinas>(JUMP_K, 0x384001ULL, p384_gen_std());
    auto jt_p384_mont  = build_fast_points<TraitsP384Mont128>(JUMP_K, 0x384001ULL, p384_gen_mont());
    auto jt_ed448_std  = build_fast_points<TraitsEd448Kar>(JUMP_K, 0x448001ULL, ed448_gen_std());
    auto jt_ed448_mont = build_fast_points<TraitsEd448Mont224>(JUMP_K, 0x448001ULL, ed448_gen_mont());
    auto jt_bls_mont   = build_fast_points<TraitsBls381Cios>(JUMP_K, 0x381001ULL, bls381_gen_mont());

    const u32 n_init_pts = static_cast<u32>(peak_threads) * BATCH_M;
    auto init_p384_std   = build_fast_points<TraitsP384Solinas>(n_init_pts, 0x384999ULL, p384_gen_std());
    auto init_p384_mont  = build_fast_points<TraitsP384Mont128>(n_init_pts, 0x384999ULL, p384_gen_mont());
    auto init_ed448_std  = build_fast_points<TraitsEd448Kar>(n_init_pts, 0x448999ULL, ed448_gen_std());
    auto init_ed448_mont = build_fast_points<TraitsEd448Mont224>(n_init_pts, 0x448999ULL, ed448_gen_mont());
    auto init_bls_mont   = build_fast_points<TraitsBls381Cios>(n_init_pts, 0x381999ULL, bls381_gen_mont());

    auto make_states = [&](const auto& init_pts) {
        using FeT = decltype(init_pts[0].x);
        std::vector<ThreadWalkState<FeT>> st(static_cast<size_t>(peak_threads));
        for (int t = 0; t < peak_threads; ++t) {
            st[t].step_num = 0;
            for (u32 w = 0; w < BATCH_M; ++w) {
                st[t].pts[w] = init_pts[static_cast<size_t>(t) * BATCH_M + w];
                st[t].meta[w] = 0u;
            }
        }
        return st;
    };

    auto st_p384_sol  = make_states(init_p384_std);
    auto st_p384_m128 = make_states(init_p384_mont);
    auto st_p384_cios = make_states(init_p384_mont);
    auto st_ed448_kar = make_states(init_ed448_std);
    auto st_ed448_m224= make_states(init_ed448_mont);
    auto st_bls_cios  = make_states(init_bls_mont);

    double build_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_build0).count();
    std::printf("Tables ready in %.2f s.\n", build_s);

    u64 seed_rng = 0xCAFEBABE12345678ULL;
    const U384 p384_sa = rand_canon_384(seed_rng, fast_p384::P);
    const U384 p384_sb = rand_canon_384(seed_rng, fast_p384::P);
    const U448 ed448_sa = rand_canon_448(seed_rng, fast_ed448::P);
    const U448 ed448_sb = rand_canon_448(seed_rng, fast_ed448::P);
    const U384 bls_sa = rand_canon_384(seed_rng, fast_bls381::P);
    const U384 bls_sb = rand_canon_384(seed_rng, fast_bls381::P);

    std::printf("Warming up CPU at %dT for %d ms (thermal steady-state stabilization)...\n", peak_threads, warmup_ms);
    {
        auto tw0 = std::chrono::steady_clock::now();
        double dummy_ms = 0.0;
        u64 dummy_dp = 0;
        while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count() < warmup_ms) {
            (void)run_walk_trial<TraitsP384Solinas>(peak_threads, static_cast<u64>(peak_threads * 4), 8u,
                                                    jt_p384_std, st_p384_sol, dummy_ms, dummy_dp);
        }
    }

    constexpr u64 FIELD_OPS_PER_CHUNK = 4096ULL;
    constexpr u32 WALK_STEPS_PER_CHUNK = 8u;

    struct EngineHandle {
        std::string id;
        std::string curve;
        std::string engine;
        std::function<u64(int, double)> cal_mul;
        std::function<double(int, u64, double&)> run_mul;
        std::function<u64(int, double)> cal_sqr;
        std::function<double(int, u64, double&)> run_sqr;
        std::function<u64(int, double)> cal_walk;
        std::function<double(int, u64, double&, u64&)> run_walk;
    };

    std::vector<EngineHandle> engines = {
        {
            "p384_solinas", "nist_p384", "solinas",
            [&](int t, double ms) { return calibrate_field_mul_chunks<U384, fast_p384::mul_solinas>(t, FIELD_OPS_PER_CHUNK, ms, p384_sa, p384_sb); },
            [&](int t, u64 ch, double& ms) { return run_field_mul_trial<U384, fast_p384::mul_solinas>(t, ch, FIELD_OPS_PER_CHUNK, p384_sa, p384_sb, ms); },
            [&](int t, double ms) { return calibrate_field_sqr_chunks<U384, fast_p384::sqr_solinas>(t, FIELD_OPS_PER_CHUNK, ms, p384_sa); },
            [&](int t, u64 ch, double& ms) { return run_field_sqr_trial<U384, fast_p384::sqr_solinas>(t, ch, FIELD_OPS_PER_CHUNK, p384_sa, ms); },
            [&](int t, double ms) { return calibrate_walk_chunks<TraitsP384Solinas>(t, WALK_STEPS_PER_CHUNK, ms, jt_p384_std, st_p384_sol); },
            [&](int t, u64 ch, double& ms, u64& dp) { return run_walk_trial<TraitsP384Solinas>(t, ch, WALK_STEPS_PER_CHUNK, jt_p384_std, st_p384_sol, ms, dp); }
        },
        {
            "p384_mont128", "nist_p384", "mont128",
            [&](int t, double ms) { return calibrate_field_mul_chunks<U384, fast_p384::mul_mont128>(t, FIELD_OPS_PER_CHUNK, ms, p384_sa, p384_sb); },
            [&](int t, u64 ch, double& ms) { return run_field_mul_trial<U384, fast_p384::mul_mont128>(t, ch, FIELD_OPS_PER_CHUNK, p384_sa, p384_sb, ms); },
            [&](int t, double ms) { return calibrate_field_sqr_chunks<U384, fast_p384::sqr_mont128>(t, FIELD_OPS_PER_CHUNK, ms, p384_sa); },
            [&](int t, u64 ch, double& ms) { return run_field_sqr_trial<U384, fast_p384::sqr_mont128>(t, ch, FIELD_OPS_PER_CHUNK, p384_sa, ms); },
            [&](int t, double ms) { return calibrate_walk_chunks<TraitsP384Mont128>(t, WALK_STEPS_PER_CHUNK, ms, jt_p384_mont, st_p384_m128); },
            [&](int t, u64 ch, double& ms, u64& dp) { return run_walk_trial<TraitsP384Mont128>(t, ch, WALK_STEPS_PER_CHUNK, jt_p384_mont, st_p384_m128, ms, dp); }
        },
        {
            "p384_cios", "nist_p384", "cios",
            [&](int t, double ms) { return calibrate_field_mul_chunks<U384, fast_p384::mul_cios>(t, FIELD_OPS_PER_CHUNK, ms, p384_sa, p384_sb); },
            [&](int t, u64 ch, double& ms) { return run_field_mul_trial<U384, fast_p384::mul_cios>(t, ch, FIELD_OPS_PER_CHUNK, p384_sa, p384_sb, ms); },
            [&](int t, double ms) { return calibrate_field_sqr_chunks<U384, fast_p384::sqr_cios>(t, FIELD_OPS_PER_CHUNK, ms, p384_sa); },
            [&](int t, u64 ch, double& ms) { return run_field_sqr_trial<U384, fast_p384::sqr_cios>(t, ch, FIELD_OPS_PER_CHUNK, p384_sa, ms); },
            [&](int t, double ms) { return calibrate_walk_chunks<TraitsP384Cios>(t, WALK_STEPS_PER_CHUNK, ms, jt_p384_mont, st_p384_cios); },
            [&](int t, u64 ch, double& ms, u64& dp) { return run_walk_trial<TraitsP384Cios>(t, ch, WALK_STEPS_PER_CHUNK, jt_p384_mont, st_p384_cios, ms, dp); }
        },
        {
            "ed448_karatsuba", "ed448", "golden_karatsuba",
            [&](int t, double ms) { return calibrate_field_mul_chunks<U448, fast_ed448::mul_karatsuba>(t, FIELD_OPS_PER_CHUNK, ms, ed448_sa, ed448_sb); },
            [&](int t, u64 ch, double& ms) { return run_field_mul_trial<U448, fast_ed448::mul_karatsuba>(t, ch, FIELD_OPS_PER_CHUNK, ed448_sa, ed448_sb, ms); },
            [&](int t, double ms) { return calibrate_field_sqr_chunks<U448, fast_ed448::sqr_karatsuba>(t, FIELD_OPS_PER_CHUNK, ms, ed448_sa); },
            [&](int t, u64 ch, double& ms) { return run_field_sqr_trial<U448, fast_ed448::sqr_karatsuba>(t, ch, FIELD_OPS_PER_CHUNK, ed448_sa, ms); },
            [&](int t, double ms) { return calibrate_walk_chunks<TraitsEd448Kar>(t, WALK_STEPS_PER_CHUNK, ms, jt_ed448_std, st_ed448_kar); },
            [&](int t, u64 ch, double& ms, u64& dp) { return run_walk_trial<TraitsEd448Kar>(t, ch, WALK_STEPS_PER_CHUNK, jt_ed448_std, st_ed448_kar, ms, dp); }
        },
        {
            "ed448_mont224", "ed448", "mont224",
            [&](int t, double ms) { return calibrate_field_mul_chunks<U448, fast_ed448::mul_mont224>(t, FIELD_OPS_PER_CHUNK, ms, ed448_sa, ed448_sb); },
            [&](int t, u64 ch, double& ms) { return run_field_mul_trial<U448, fast_ed448::mul_mont224>(t, ch, FIELD_OPS_PER_CHUNK, ed448_sa, ed448_sb, ms); },
            [&](int t, double ms) { return calibrate_field_sqr_chunks<U448, fast_ed448::sqr_mont224>(t, FIELD_OPS_PER_CHUNK, ms, ed448_sa); },
            [&](int t, u64 ch, double& ms) { return run_field_sqr_trial<U448, fast_ed448::sqr_mont224>(t, ch, FIELD_OPS_PER_CHUNK, ed448_sa, ms); },
            [&](int t, double ms) { return calibrate_walk_chunks<TraitsEd448Mont224>(t, WALK_STEPS_PER_CHUNK, ms, jt_ed448_mont, st_ed448_m224); },
            [&](int t, u64 ch, double& ms, u64& dp) { return run_walk_trial<TraitsEd448Mont224>(t, ch, WALK_STEPS_PER_CHUNK, jt_ed448_mont, st_ed448_m224, ms, dp); }
        },
        {
            "bls381_cios", "bls12_381_g1", "cios_z6",
            [&](int t, double ms) { return calibrate_field_mul_chunks<U384, fast_bls381::mul_cios>(t, FIELD_OPS_PER_CHUNK, ms, bls_sa, bls_sb); },
            [&](int t, u64 ch, double& ms) { return run_field_mul_trial<U384, fast_bls381::mul_cios>(t, ch, FIELD_OPS_PER_CHUNK, bls_sa, bls_sb, ms); },
            [&](int t, double ms) { return calibrate_field_sqr_chunks<U384, fast_bls381::sqr_sos>(t, FIELD_OPS_PER_CHUNK, ms, bls_sa); },
            [&](int t, u64 ch, double& ms) { return run_field_sqr_trial<U384, fast_bls381::sqr_sos>(t, ch, FIELD_OPS_PER_CHUNK, bls_sa, ms); },
            [&](int t, double ms) { return calibrate_walk_chunks<TraitsBls381Cios>(t, WALK_STEPS_PER_CHUNK, ms, jt_bls_mont, st_bls_cios); },
            [&](int t, u64 ch, double& ms, u64& dp) { return run_walk_trial<TraitsBls381Cios>(t, ch, WALK_STEPS_PER_CHUNK, jt_bls_mont, st_bls_cios, ms, dp); }
        }
    };

    std::vector<VariantResult> scaling_results;
    std::vector<VariantResult> showdown_results;
    std::vector<PairedComparison> paired_results;

    std::printf("\n--- Phase A: Balanced 2x6=12 Paired Showdowns at Peak Threads (%dT) ---\n", peak_threads);

    static constexpr int PERMS_3[12][3] = {
        {0, 1, 2}, {1, 2, 0}, {2, 0, 1}, {0, 2, 1}, {1, 0, 2}, {2, 1, 0},
        {0, 1, 2}, {1, 2, 0}, {2, 0, 1}, {0, 2, 1}, {1, 0, 2}, {2, 1, 0}
    };
    static constexpr int PERMS_2[12][2] = {
        {0, 1}, {1, 0}, {0, 1}, {1, 0}, {0, 1}, {1, 0},
        {0, 1}, {1, 0}, {0, 1}, {1, 0}, {0, 1}, {1, 0}
    };

    auto run_p384_3way = [&](const std::string& cat, const std::string& unit, int mode_kind) {
        u64 chunks[3];
        for (int e = 0; e < 3; ++e) {
            if (mode_kind == 0) chunks[e] = engines[e].cal_mul(peak_threads, trial_ms);
            else if (mode_kind == 1) chunks[e] = engines[e].cal_sqr(peak_threads, trial_ms);
            else chunks[e] = engines[e].cal_walk(peak_threads, trial_ms);
        }
        VariantResult vrs[3];
        std::vector<double> rates[3];
        for (int e = 0; e < 3; ++e) {
            vrs[e].id = engines[e].id + "_" + cat;
            vrs[e].curve = engines[e].curve;
            vrs[e].engine = engines[e].engine;
            vrs[e].category = cat;
            vrs[e].unit = unit;
            vrs[e].threads = peak_threads;
            vrs[e].trials.resize(12);
            rates[e].resize(12);
        }
        for (int tr = 0; tr < 12; ++tr) {
            for (int pos = 0; pos < 3; ++pos) {
                int e = PERMS_3[tr][pos];
                double ms = 0.0;
                u64 dp = 0;
                double r = 0.0;
                if (mode_kind == 0) r = engines[e].run_mul(peak_threads, chunks[e], ms);
                else if (mode_kind == 1) r = engines[e].run_sqr(peak_threads, chunks[e], ms);
                else r = engines[e].run_walk(peak_threads, chunks[e], ms, dp);
                vrs[e].trials[tr] = TrialPoint{tr, pos, ms, r, dp};
                rates[e][tr] = r;
            }
        }
        for (int e = 0; e < 3; ++e) {
            vrs[e].stats = compute_stats(rates[e], 0x3840ULL + static_cast<u64>(mode_kind * 10 + e));
            std::printf("  [%-24s] %2dT: median=%8.4f %s (mean=%8.4f, CV=%5.2f%%, 95%%CI=[%.4f, %.4f])\n",
                        vrs[e].id.c_str(), peak_threads, vrs[e].stats.median, unit.c_str(),
                        vrs[e].stats.mean, vrs[e].stats.cv_pct, vrs[e].stats.ci95_lo, vrs[e].stats.ci95_hi);
            showdown_results.push_back(vrs[e]);
            scaling_results.push_back(vrs[e]);
        }
        auto add_cmp = [&](int p_idx, int c_idx) {
            auto pc = compute_paired(
                engines[p_idx].id + "_vs_" + engines[c_idx].id + "_" + cat,
                cat, vrs[p_idx].id, vrs[c_idx].id, rates[p_idx], rates[c_idx]);
            std::printf("    -> %-36s: %+7.2f%% (mean %+7.2f%%, 95%%CI=[%+.2f%%,%+.2f%%], S=%2d/12 p=%.6f)\n",
                        pc.name.c_str(), pc.median_delta_pct, pc.mean_delta_pct,
                        pc.ci95_lo_pct, pc.ci95_hi_pct, pc.sign_S, pc.sign_p);
            paired_results.push_back(pc);
        };
        add_cmp(0, 1);
        add_cmp(0, 2);
        add_cmp(1, 2);
    };

    run_p384_3way("field_mul", "M op/s", 0);
    run_p384_3way("field_sqr", "M op/s", 1);
    run_p384_3way("walk_rho",  "M it/s", 2);

    auto run_ed448_2way = [&](const std::string& cat, const std::string& unit, int mode_kind) {
        constexpr int IDX[2] = {3, 4};
        u64 chunks[2];
        for (int k = 0; k < 2; ++k) {
            int e = IDX[k];
            if (mode_kind == 0) chunks[k] = engines[e].cal_mul(peak_threads, trial_ms);
            else if (mode_kind == 1) chunks[k] = engines[e].cal_sqr(peak_threads, trial_ms);
            else chunks[k] = engines[e].cal_walk(peak_threads, trial_ms);
        }
        VariantResult vrs[2];
        std::vector<double> rates[2];
        for (int k = 0; k < 2; ++k) {
            int e = IDX[k];
            vrs[k].id = engines[e].id + "_" + cat;
            vrs[k].curve = engines[e].curve;
            vrs[k].engine = engines[e].engine;
            vrs[k].category = cat;
            vrs[k].unit = unit;
            vrs[k].threads = peak_threads;
            vrs[k].trials.resize(12);
            rates[k].resize(12);
        }
        for (int tr = 0; tr < 12; ++tr) {
            for (int pos = 0; pos < 2; ++pos) {
                int k = PERMS_2[tr][pos];
                int e = IDX[k];
                double ms = 0.0;
                u64 dp = 0;
                double r = 0.0;
                if (mode_kind == 0) r = engines[e].run_mul(peak_threads, chunks[k], ms);
                else if (mode_kind == 1) r = engines[e].run_sqr(peak_threads, chunks[k], ms);
                else r = engines[e].run_walk(peak_threads, chunks[k], ms, dp);
                vrs[k].trials[tr] = TrialPoint{tr, pos, ms, r, dp};
                rates[k][tr] = r;
            }
        }
        for (int k = 0; k < 2; ++k) {
            vrs[k].stats = compute_stats(rates[k], 0x4480ULL + static_cast<u64>(mode_kind * 10 + k));
            std::printf("  [%-24s] %2dT: median=%8.4f %s (mean=%8.4f, CV=%5.2f%%, 95%%CI=[%.4f, %.4f])\n",
                        vrs[k].id.c_str(), peak_threads, vrs[k].stats.median, unit.c_str(),
                        vrs[k].stats.mean, vrs[k].stats.cv_pct, vrs[k].stats.ci95_lo, vrs[k].stats.ci95_hi);
            showdown_results.push_back(vrs[k]);
            scaling_results.push_back(vrs[k]);
        }
        auto pc = compute_paired(
            "ed448_karatsuba_vs_ed448_mont224_" + cat,
            cat, vrs[0].id, vrs[1].id, rates[0], rates[1]);
        std::printf("    -> %-36s: %+7.2f%% (mean %+7.2f%%, 95%%CI=[%+.2f%%,%+.2f%%], S=%2d/12 p=%.6f)\n",
                    pc.name.c_str(), pc.median_delta_pct, pc.mean_delta_pct,
                    pc.ci95_lo_pct, pc.ci95_hi_pct, pc.sign_S, pc.sign_p);
        paired_results.push_back(pc);
    };

    run_ed448_2way("field_mul", "M op/s", 0);
    run_ed448_2way("field_sqr", "M op/s", 1);
    run_ed448_2way("walk_rho",  "M it/s", 2);

    auto run_bls_peak = [&](const std::string& cat, const std::string& unit, int mode_kind) {
        const int e = 5;
        u64 ch = (mode_kind == 0) ? engines[e].cal_mul(peak_threads, trial_ms)
               : (mode_kind == 1) ? engines[e].cal_sqr(peak_threads, trial_ms)
                                  : engines[e].cal_walk(peak_threads, trial_ms);
        VariantResult vr{};
        vr.id = engines[e].id + "_" + cat;
        vr.curve = engines[e].curve;
        vr.engine = engines[e].engine;
        vr.category = cat;
        vr.unit = unit;
        vr.threads = peak_threads;
        vr.trials.resize(12);
        std::vector<double> rates(12);
        for (int tr = 0; tr < 12; ++tr) {
            double ms = 0.0;
            u64 dp = 0;
            double r = (mode_kind == 0) ? engines[e].run_mul(peak_threads, ch, ms)
                     : (mode_kind == 1) ? engines[e].run_sqr(peak_threads, ch, ms)
                                        : engines[e].run_walk(peak_threads, ch, ms, dp);
            vr.trials[tr] = TrialPoint{tr, 0, ms, r, dp};
            rates[tr] = r;
        }
        vr.stats = compute_stats(rates, 0x3810ULL + static_cast<u64>(mode_kind));
        std::printf("  [%-24s] %2dT: median=%8.4f %s (mean=%8.4f, CV=%5.2f%%, 95%%CI=[%.4f, %.4f])\n",
                    vr.id.c_str(), peak_threads, vr.stats.median, unit.c_str(),
                    vr.stats.mean, vr.stats.cv_pct, vr.stats.ci95_lo, vr.stats.ci95_hi);
        showdown_results.push_back(vr);
        scaling_results.push_back(vr);
    };

    run_bls_peak("field_mul", "M op/s", 0);
    run_bls_peak("field_sqr", "M op/s", 1);
    run_bls_peak("walk_rho",  "M it/s", 2);

    std::printf("\n--- Phase B: Thread Scaling Sweep (7 trials per engine at non-peak threads) ---\n");
    constexpr int SCALE_TRIALS = 7;
    for (int t : thread_counts) {
        if (t == peak_threads) continue;
        // Brief per-thread-count thermal & frequency stabilization before sweep
        if (!quick_mode) {
            auto ts0 = std::chrono::steady_clock::now();
            double dms = 0.0;
            u64 ddp = 0;
            while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count() < 1500.0) {
                (void)run_walk_trial<TraitsP384Solinas>(t, static_cast<u64>(std::max(16, t * 4)), 4u,
                                                        jt_p384_std, st_p384_sol, dms, ddp);
            }
        }
        std::printf("  [Threads = %dT]\n", t);
        for (size_t e = 0; e < engines.size(); ++e) {
            for (int mode_kind = 0; mode_kind < 3; ++mode_kind) {
                const std::string cat  = (mode_kind == 0) ? "field_mul" : (mode_kind == 1) ? "field_sqr" : "walk_rho";
                const std::string unit = (mode_kind == 2) ? "M it/s" : "M op/s";
                const double sub_ms = std::max(120.0, trial_ms * 0.70);
                u64 ch = (mode_kind == 0) ? engines[e].cal_mul(t, sub_ms)
                       : (mode_kind == 1) ? engines[e].cal_sqr(t, sub_ms)
                                          : engines[e].cal_walk(t, sub_ms);
                VariantResult vr{};
                vr.id = engines[e].id + "_" + cat;
                vr.curve = engines[e].curve;
                vr.engine = engines[e].engine;
                vr.category = cat;
                vr.unit = unit;
                vr.threads = t;
                vr.trials.resize(SCALE_TRIALS);
                std::vector<double> rates(SCALE_TRIALS);
                for (int tr = 0; tr < SCALE_TRIALS; ++tr) {
                    double ms = 0.0;
                    u64 dp = 0;
                    double r = (mode_kind == 0) ? engines[e].run_mul(t, ch, ms)
                             : (mode_kind == 1) ? engines[e].run_sqr(t, ch, ms)
                                                : engines[e].run_walk(t, ch, ms, dp);
                    vr.trials[tr] = TrialPoint{tr, 0, ms, r, dp};
                    rates[tr] = r;
                }
                vr.stats = compute_stats(rates, static_cast<u64>(t * 1000 + e * 10 + mode_kind));
                std::printf("    %-26s %2dT: median=%8.4f %s (CV=%5.2f%%)\n",
                            vr.id.c_str(), t, vr.stats.median, unit.c_str(), vr.stats.cv_pct);
                scaling_results.push_back(vr);
            }
        }
    }

    if (!out_path.empty()) {
        if (!write_json_report(out_path, cpu, has_selftest ? &st_rep : nullptr,
                               thread_counts, peak_threads, scaling_results,
                               showdown_results, paired_results)) {
            return 1;
        }
        std::printf("\nWrote JSON report -> %s (sink=0x%016llx)\n",
                    out_path.c_str(), static_cast<unsigned long long>(g_bench_sink));
    } else {
        std::printf("\nBenchmark complete (sink=0x%016llx).\n",
                    static_cast<unsigned long long>(g_bench_sink));
    }
    return 0;
}
