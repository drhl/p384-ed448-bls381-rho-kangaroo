#pragma once

// Unified L2-Resident Cooperative Pollard rho & Pollard Kangaroo Walk Kernels
// for Paper #3 (`p384-ed448-subwarp-rho`):
//   - 1T-P4 (1 thread = 1 walker lane, M walkers/thread, K_INV cooperative SMSP inversion warps)
//   - P5-2T (2 threads = 1 virtual walker lane via __shfl_xor_sync, M walkers/pair, K_INV warps)
//
// Curves & Field Engines covered:
//   1. NIST P-384 (12x u32, a=-3, Z/2):
//        1T-P4: Solinas, Mont 128-128-128, CIOS
//        P5-2T: Solinas, Mont 128-128-128
//   2. Ed448 Goldilocks SW image (14x u32, a=A_SW, Z/2):
//        1T-P4: Golden-Ratio Karatsuba, Mont 224-224
//        P5-2T: 2T Golden-Ratio Karatsuba, 2T Mont 224-224
//   3. BLS12-381 G1 (12x u32, a=0, j=0, Z/6 1-mulmod canonicalization):
//        1T-P4: CIOS + w=4 SMEM inv
//        P5-2T: 2T CIOS + w=4 SMEM inv (50% less SMEM/thread)
//
// Features:
//   - Vectorized split-SoA (uint4 / uint2) global L2-resident walker state
//   - Exact corner-case handling (P == Q doubling, P == -Q inverse -> O, P == O identity)
//   - Stateless deferred 2-cycle & 3-cycle escape (sigma != +1 && next_s == s)
//   - 22-bit Brent trap filter + active off-critical-path `k_confirm_cycles`
//   - Coalesced 32-byte (2 x uint4) DP ring-buffer writes with `dp_overflow` tracking
//   - Bounded-interval Pollard Kangaroo mode (additive forward steps + uint64_t dist tracking)

#include <cstdint>
#include <cuda_runtime.h>

#include "field/fe_bls381.cuh"
#include "field/fe_ed448.cuh"
#include "field/fe_p384.cuh"
#include "kernels/walk_types.cuh"

namespace p384_walk {

using u32 = uint32_t;
using u64 = uint64_t;

// ============================================================================
// Split-SoA Device Buffer Descriptors
// ============================================================================

// 12-limb 1T split-SoA: 3 planes of uint4 (xa[p * n_walkers + w])
struct Soa12_1T {
    uint4* xa;
    uint4* ya;
    uint4* pref;
    u32* meta;
    u64* dist; // non-null in Kangaroo mode
};

// 14-limb 1T split-SoA: 3 planes of uint4 + 1 plane of uint2
struct Soa14_1T {
    uint4* xa_q;
    uint2* xa_t;
    uint4* ya_q;
    uint2* ya_t;
    uint4* pref_q;
    uint2* pref_t;
    u32* meta;
    u64* dist;
};

// 12-limb P5-2T split-SoA: slot = (w << 1) | hi; uint4 (v0..v3) + uint2 (v4..v5)
struct Soa12_2T {
    uint4* xa_q;
    uint2* xa_t;
    uint4* ya_q;
    uint2* ya_t;
    uint4* pref_q;
    uint2* pref_t;
    u32* meta; // length n_walkers (indexed by w)
    u64* dist; // length n_walkers (indexed by w, non-null in Kangaroo mode)
};

// 14-limb P5-2T split-SoA: slot = (w << 1) | hi; uint4 (v0..v3) + uint2 (v4..v5) + u32 (v6)
struct Soa14_2T {
    uint4* xa_q;
    uint2* xa_t;
    u32*   xa_r;
    uint4* ya_q;
    uint2* ya_t;
    u32*   ya_r;
    uint4* pref_q;
    uint2* pref_t;
    u32*   pref_r;
    u32* meta;
    u64* dist;
};

// Jump table descriptors (read-only __ldg)
struct Jump12_1T {
    const uint4* rx; // 3 * K (AoS: [3*s + 0..2])
    const uint4* ry; // 3 * K
    const u64*   steps; // Kangaroo step sizes (length K, nullable for Rho)
};

struct Jump14_1T {
    const uint4* rx_q; // 3 * K (AoS: [3*s + 0..2])
    const uint2* rx_t; // K
    const uint4* ry_q; // 3 * K
    const uint2* ry_t; // K
    const u64*   steps;
};

struct Jump12_2T {
    const uint4* rx_q; // 2 * K (indexed by (s << 1) | hi)
    const uint2* rx_t; // 2 * K
    const uint4* ry_q; // 2 * K
    const uint2* ry_t; // 2 * K
    const u64*   steps;
};

struct Jump14_2T {
    const uint4* rx_q; // 2 * K (indexed by (s << 1) | hi)
    const uint2* rx_t; // 2 * K
    const u32*   rx_r; // 2 * K
    const uint4* ry_q; // 2 * K
    const uint2* ry_t; // 2 * K
    const u32*   ry_r; // 2 * K
    const u64*   steps;
};

// Runtime walk parameters passed by value to every kernel
struct WalkParams {
    u32 n_walkers;
    u32 k_mask;
    u32 dp_mask;
    u32 dp_cap;
    u32 suspect_cap;
    u32 step_base;
    u32 n_steps;
    u32 brent_snap_period; // power of 2 (e.g. 32 or 64)
    u32 dp_bits_tag;       // stored in Kangaroo DP flags
    u32 wild_start_id;     // walker_id >= wild_start_id -> wild kangaroo
    DpRecord* dp_buf;
    u32* suspect_buf;
    WalkCounters* counters;
    u32 m_batch;           // used when template M == 0 (runtime batch depth)
};

#ifdef __CUDACC__

// ============================================================================
// Coalesced Global + SMEM Load/Store Helpers
// ============================================================================

__device__ __forceinline__ p384_field::fe384 load_12_1t(const uint4* __restrict__ p, u32 w, u32 stride) {
    uint4 a = p[w];
    uint4 b = p[stride + w];
    uint4 c = p[2u * stride + w];
    return p384_field::fe384{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y, c.z, c.w};
}

__device__ __forceinline__ void store_12_1t(uint4* __restrict__ p, u32 w, u32 stride, p384_field::fe384 v) {
    p[w]                = make_uint4(v.v0, v.v1, v.v2, v.v3);
    p[stride + w]       = make_uint4(v.v4, v.v5, v.v6, v.v7);
    p[2u * stride + w]  = make_uint4(v.v8, v.v9, v.v10, v.v11);
}

__device__ __forceinline__ p384_field::fe384 ldg_jump12_1t(const uint4* __restrict__ p, u32 s) {
    u32 idx = s * 3u;
    uint4 a = __ldg(p + idx);
    uint4 b = __ldg(p + idx + 1u);
    uint4 c = __ldg(p + idx + 2u);
    return p384_field::fe384{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y, c.z, c.w};
}

__device__ __forceinline__ bls381_field::fe381 load_bls_1t(const uint4* __restrict__ p, u32 w, u32 stride) {
    uint4 a = p[w];
    uint4 b = p[stride + w];
    uint4 c = p[2u * stride + w];
    return bls381_field::fe381{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y, c.z, c.w};
}

__device__ __forceinline__ void store_bls_1t(uint4* __restrict__ p, u32 w, u32 stride, bls381_field::fe381 v) {
    p[w]                = make_uint4(v.v0, v.v1, v.v2, v.v3);
    p[stride + w]       = make_uint4(v.v4, v.v5, v.v6, v.v7);
    p[2u * stride + w]  = make_uint4(v.v8, v.v9, v.v10, v.v11);
}

__device__ __forceinline__ bls381_field::fe381 ldg_jump_bls_1t(const uint4* __restrict__ p, u32 s) {
    u32 idx = s * 3u;
    uint4 a = __ldg(p + idx);
    uint4 b = __ldg(p + idx + 1u);
    uint4 c = __ldg(p + idx + 2u);
    return bls381_field::fe381{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y, c.z, c.w};
}

__device__ __forceinline__ ed448_field::fe448 load_14_1t(
        const uint4* __restrict__ q, const uint2* __restrict__ t, u32 w, u32 stride) {
    uint4 a = q[w];
    uint4 b = q[stride + w];
    uint4 c = q[2u * stride + w];
    uint2 d = t[w];
    return ed448_field::fe448{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y, c.z, c.w, d.x, d.y};
}

__device__ __forceinline__ void store_14_1t(
        uint4* __restrict__ q, uint2* __restrict__ t, u32 w, u32 stride, ed448_field::fe448 v) {
    q[w]                = make_uint4(v.v0, v.v1, v.v2, v.v3);
    q[stride + w]       = make_uint4(v.v4, v.v5, v.v6, v.v7);
    q[2u * stride + w]  = make_uint4(v.v8, v.v9, v.v10, v.v11);
    t[w]                = make_uint2(v.v12, v.v13);
}

__device__ __forceinline__ ed448_field::fe448 ldg_jump14_1t(
        const uint4* __restrict__ q, const uint2* __restrict__ t, u32 s) {
    u32 idx = s * 3u;
    uint4 a = __ldg(q + idx);
    uint4 b = __ldg(q + idx + 1u);
    uint4 c = __ldg(q + idx + 2u);
    uint2 d = __ldg(t + s);
    return ed448_field::fe448{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y, c.z, c.w, d.x, d.y};
}

// P5-2T 6-limb load/store (slot = (w << 1) | hi)
__device__ __forceinline__ p384_field::fe384_half load_12_2t(
        const uint4* __restrict__ q, const uint2* __restrict__ t, u32 slot) {
    uint4 a = q[slot];
    uint2 b = t[slot];
    return p384_field::fe384_half{a.x, a.y, a.z, a.w, b.x, b.y};
}

__device__ __forceinline__ void store_12_2t(
        uint4* __restrict__ q, uint2* __restrict__ t, u32 slot, p384_field::fe384_half v) {
    q[slot] = make_uint4(v.v0, v.v1, v.v2, v.v3);
    t[slot] = make_uint2(v.v4, v.v5);
}

__device__ __forceinline__ p384_field::fe384_half ldg_jump12_2t(
        const uint4* __restrict__ q, const uint2* __restrict__ t, u32 s, u32 hi) {
    u32 idx = (s << 1) | hi;
    uint4 a = __ldg(q + idx);
    uint2 b = __ldg(t + idx);
    return p384_field::fe384_half{a.x, a.y, a.z, a.w, b.x, b.y};
}

__device__ __forceinline__ bls381_field::fe381_half load_bls_2t(
        const uint4* __restrict__ q, const uint2* __restrict__ t, u32 slot) {
    uint4 a = q[slot];
    uint2 b = t[slot];
    return bls381_field::fe381_half{a.x, a.y, a.z, a.w, b.x, b.y};
}

__device__ __forceinline__ void store_bls_2t(
        uint4* __restrict__ q, uint2* __restrict__ t, u32 slot, bls381_field::fe381_half v) {
    q[slot] = make_uint4(v.v0, v.v1, v.v2, v.v3);
    t[slot] = make_uint2(v.v4, v.v5);
}

__device__ __forceinline__ bls381_field::fe381_half ldg_jump_bls_2t(
        const uint4* __restrict__ q, const uint2* __restrict__ t, u32 s, u32 hi) {
    u32 idx = (s << 1) | hi;
    uint4 a = __ldg(q + idx);
    uint2 b = __ldg(t + idx);
    return bls381_field::fe381_half{a.x, a.y, a.z, a.w, b.x, b.y};
}

// P5-2T 7-limb load/store (slot = (w << 1) | hi)
__device__ __forceinline__ ed448_field::fe448_half load_14_2t(
        const uint4* __restrict__ q, const uint2* __restrict__ t, const u32* __restrict__ r, u32 slot) {
    uint4 a = q[slot];
    uint2 b = t[slot];
    u32 c = r[slot];
    return ed448_field::fe448_half{a.x, a.y, a.z, a.w, b.x, b.y, c};
}

__device__ __forceinline__ void store_14_2t(
        uint4* __restrict__ q, uint2* __restrict__ t, u32* __restrict__ r, u32 slot, ed448_field::fe448_half v) {
    q[slot] = make_uint4(v.v0, v.v1, v.v2, v.v3);
    t[slot] = make_uint2(v.v4, v.v5);
    r[slot] = v.v6;
}

__device__ __forceinline__ ed448_field::fe448_half ldg_jump14_2t(
        const uint4* __restrict__ q, const uint2* __restrict__ t, const u32* __restrict__ r, u32 s, u32 hi) {
    u32 idx = (s << 1) | hi;
    uint4 a = __ldg(q + idx);
    uint2 b = __ldg(t + idx);
    u32 c = __ldg(r + idx);
    return ed448_field::fe448_half{a.x, a.y, a.z, a.w, b.x, b.y, c};
}

// Conflict-free lane-striped SMEM store/load for cooperative batch inversion
// Layout: smem[((slot_id * N_LIMBS) + limb) * 32 + lane] -> 0 bank conflicts!
template <typename Fe>
__device__ __forceinline__ void smem_store_fe12(u32* __restrict__ smem, u32 slot_id, u32 lane, Fe v) {
    u32 base = (slot_id * 12u) * 32u + lane;
    smem[base + 0u * 32u] = v.v0;  smem[base + 1u * 32u] = v.v1;
    smem[base + 2u * 32u] = v.v2;  smem[base + 3u * 32u] = v.v3;
    smem[base + 4u * 32u] = v.v4;  smem[base + 5u * 32u] = v.v5;
    smem[base + 6u * 32u] = v.v6;  smem[base + 7u * 32u] = v.v7;
    smem[base + 8u * 32u] = v.v8;  smem[base + 9u * 32u] = v.v9;
    smem[base + 10u * 32u] = v.v10; smem[base + 11u * 32u] = v.v11;
}

template <typename Fe>
__device__ __forceinline__ Fe smem_load_fe12(const u32* __restrict__ smem, u32 slot_id, u32 lane) {
    u32 base = (slot_id * 12u) * 32u + lane;
    return Fe{
        smem[base + 0u * 32u],  smem[base + 1u * 32u],
        smem[base + 2u * 32u],  smem[base + 3u * 32u],
        smem[base + 4u * 32u],  smem[base + 5u * 32u],
        smem[base + 6u * 32u],  smem[base + 7u * 32u],
        smem[base + 8u * 32u],  smem[base + 9u * 32u],
        smem[base + 10u * 32u], smem[base + 11u * 32u]
    };
}

__device__ __forceinline__ void smem_store_fe14(u32* __restrict__ smem, u32 slot_id, u32 lane, ed448_field::fe448 v) {
    u32 base = (slot_id * 14u) * 32u + lane;
    smem[base + 0u * 32u] = v.v0;  smem[base + 1u * 32u] = v.v1;
    smem[base + 2u * 32u] = v.v2;  smem[base + 3u * 32u] = v.v3;
    smem[base + 4u * 32u] = v.v4;  smem[base + 5u * 32u] = v.v5;
    smem[base + 6u * 32u] = v.v6;  smem[base + 7u * 32u] = v.v7;
    smem[base + 8u * 32u] = v.v8;  smem[base + 9u * 32u] = v.v9;
    smem[base + 10u * 32u] = v.v10; smem[base + 11u * 32u] = v.v11;
    smem[base + 12u * 32u] = v.v12; smem[base + 13u * 32u] = v.v13;
}

__device__ __forceinline__ ed448_field::fe448 smem_load_fe14(const u32* __restrict__ smem, u32 slot_id, u32 lane) {
    u32 base = (slot_id * 14u) * 32u + lane;
    return ed448_field::fe448{
        smem[base + 0u * 32u],  smem[base + 1u * 32u],
        smem[base + 2u * 32u],  smem[base + 3u * 32u],
        smem[base + 4u * 32u],  smem[base + 5u * 32u],
        smem[base + 6u * 32u],  smem[base + 7u * 32u],
        smem[base + 8u * 32u],  smem[base + 9u * 32u],
        smem[base + 10u * 32u], smem[base + 11u * 32u],
        smem[base + 12u * 32u], smem[base + 13u * 32u]
    };
}

template <typename FeHalf>
__device__ __forceinline__ void smem_store_fe6(u32* __restrict__ smem, u32 slot_id, u32 lane, FeHalf v) {
    u32 base = (slot_id * 6u) * 32u + lane;
    smem[base + 0u * 32u] = v.v0; smem[base + 1u * 32u] = v.v1;
    smem[base + 2u * 32u] = v.v2; smem[base + 3u * 32u] = v.v3;
    smem[base + 4u * 32u] = v.v4; smem[base + 5u * 32u] = v.v5;
}

template <typename FeHalf>
__device__ __forceinline__ FeHalf smem_load_fe6(const u32* __restrict__ smem, u32 slot_id, u32 lane) {
    u32 base = (slot_id * 6u) * 32u + lane;
    return FeHalf{
        smem[base + 0u * 32u], smem[base + 1u * 32u],
        smem[base + 2u * 32u], smem[base + 3u * 32u],
        smem[base + 4u * 32u], smem[base + 5u * 32u]
    };
}

__device__ __forceinline__ void smem_store_fe7(u32* __restrict__ smem, u32 slot_id, u32 lane, ed448_field::fe448_half v) {
    u32 base = (slot_id * 7u) * 32u + lane;
    smem[base + 0u * 32u] = v.v0; smem[base + 1u * 32u] = v.v1;
    smem[base + 2u * 32u] = v.v2; smem[base + 3u * 32u] = v.v3;
    smem[base + 4u * 32u] = v.v4; smem[base + 5u * 32u] = v.v5;
    smem[base + 6u * 32u] = v.v6;
}

__device__ __forceinline__ ed448_field::fe448_half smem_load_fe7(const u32* __restrict__ smem, u32 slot_id, u32 lane) {
    u32 base = (slot_id * 7u) * 32u + lane;
    return ed448_field::fe448_half{
        smem[base + 0u * 32u], smem[base + 1u * 32u],
        smem[base + 2u * 32u], smem[base + 3u * 32u],
        smem[base + 4u * 32u], smem[base + 5u * 32u],
        smem[base + 6u * 32u]
    };
}

// ============================================================================
// 1T-P4 Field & Curve Traits (6 Engines across P-384, Ed448, BLS12-381)
// ============================================================================

struct P384Solinas1T {
    using Fe = p384_field::fe384;
    using Soa = Soa12_1T;
    using Jump = Jump12_1T;
    static constexpr int LIMBS_THR = 12;
    static constexpr bool NEEDS_INV_SMEM = false;
    static constexpr bool IS_Z6 = false;

    __device__ __forceinline__ static Fe zero() { return Fe{0,0,0,0,0,0,0,0,0,0,0,0}; }
    __device__ __forceinline__ static Fe one()  { return Fe{1,0,0,0,0,0,0,0,0,0,0,0}; }
    __device__ __forceinline__ static Fe a_curve() {
        return Fe{0xfffffffcu, 0u, 0u, 0xffffffffu, 0xfffffffeu, 0xffffffffu,
                  0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
    }
    __device__ __forceinline__ static Fe add(Fe a, Fe b) { return p384_field::fe_p384_add(a, b); }
    __device__ __forceinline__ static Fe sub(Fe a, Fe b) { return p384_field::fe_p384_sub(a, b); }
    __device__ __forceinline__ static Fe mul(Fe a, Fe b) { return p384_field::fe_p384_mul_solinas(a, b); }
    __device__ __forceinline__ static Fe sqr(Fe a)       { return p384_field::fe_p384_sqr_solinas(a); }
    __device__ __forceinline__ static Fe csub(Fe a)      { return p384_field::fe_p384_csub_p(a); }
    __device__ __forceinline__ static Fe neg_canon(Fe a) { return p384_field::fe_p384_neg_canon(a); }
    __device__ __forceinline__ static u32 is_zero(Fe a)  { return p384_field::fe_p384_is_zero(a); }
    __device__ __forceinline__ static u32 eq(Fe a, Fe b) { return p384_field::fe_p384_eq(a, b); }
    __device__ __forceinline__ static Fe cmov(Fe a, Fe b, u32 c) { return p384_field::fe_p384_cmov(a, b, c); }
    __device__ __forceinline__ static Fe inv(Fe a, u32*, int, int) { return p384_field::fe_p384_inv_solinas(a); }
    __device__ __forceinline__ static u32 xhi16(Fe x) {
        return walk_xhi_hash16_384(x.v4, x.v5, x.v6, x.v7, x.v8, x.v9, x.v10, x.v11);
    }
    __device__ __forceinline__ static Fe load_x(const Soa& s, u32 w, u32 n) { return load_12_1t(s.xa, w, n); }
    __device__ __forceinline__ static Fe load_y(const Soa& s, u32 w, u32 n) { return load_12_1t(s.ya, w, n); }
    __device__ __forceinline__ static Fe load_pref(const Soa& s, u32 w, u32 n) { return load_12_1t(s.pref, w, n); }
    __device__ __forceinline__ static void store_x(const Soa& s, u32 w, u32 n, Fe v) { store_12_1t(s.xa, w, n, v); }
    __device__ __forceinline__ static void store_y(const Soa& s, u32 w, u32 n, Fe v) { store_12_1t(s.ya, w, n, v); }
    __device__ __forceinline__ static void store_pref(const Soa& s, u32 w, u32 n, Fe v) { store_12_1t(s.pref, w, n, v); }
    __device__ __forceinline__ static Fe load_rx(const Jump& j, u32 idx) { return ldg_jump12_1t(j.rx, idx); }
    __device__ __forceinline__ static Fe load_ry(const Jump& j, u32 idx) { return ldg_jump12_1t(j.ry, idx); }
    __device__ __forceinline__ static void smem_store(u32* sm, u32 slot, u32 lane, Fe v) { smem_store_fe12(sm, slot, lane, v); }
    __device__ __forceinline__ static Fe smem_load(const u32* sm, u32 slot, u32 lane) { return smem_load_fe12<Fe>(sm, slot, lane); }
    __device__ __forceinline__ static u32 canon_sym(Fe&, Fe& y) {
        u32 par = y.v0 & 1u;
        Fe ny = neg_canon(y);
        y = cmov(y, ny, par);
        return par;
    }
};

struct P384Mont1281T : P384Solinas1T {
    __device__ __forceinline__ static Fe one() {
        return Fe{p384_field::P384_R0, p384_field::P384_R1, p384_field::P384_R2,
                  p384_field::P384_R3, p384_field::P384_R4, 0,0,0,0,0,0,0};
    }
    __device__ __forceinline__ static Fe a_curve() {
        return Fe{0xfffffffcu, 0x00000003u, 0x00000000u, 0xfffffffcu, 0xfffffffbu, 0xffffffffu,
                  0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
    }
    __device__ __forceinline__ static Fe mul(Fe a, Fe b) { return p384_field::fe_p384_mul_mont128(a, b); }
    __device__ __forceinline__ static Fe sqr(Fe a)       { return p384_field::fe_p384_sqr_mont128(a); }
    __device__ __forceinline__ static Fe inv(Fe a, u32*, int, int) { return p384_field::fe_p384_inv_mont128(a); }
};

struct P384Cios1T : P384Mont1281T {
    __device__ __forceinline__ static Fe mul(Fe a, Fe b) { return p384_field::fe_p384_mul_cios(a, b); }
    __device__ __forceinline__ static Fe sqr(Fe a)       { return p384_field::fe_p384_sqr_cios(a); }
    __device__ __forceinline__ static Fe inv(Fe a, u32*, int, int) { return p384_field::fe_p384_inv_cios(a); }
};

struct Ed448Kar1T {
    using Fe = ed448_field::fe448;
    using Soa = Soa14_1T;
    using Jump = Jump14_1T;
    static constexpr int LIMBS_THR = 14;
    static constexpr bool NEEDS_INV_SMEM = false;
    static constexpr bool IS_Z6 = false;

    __device__ __forceinline__ static Fe zero() { return Fe{0,0,0,0,0,0,0,0,0,0,0,0,0,0}; }
    __device__ __forceinline__ static Fe one()  { return Fe{1,0,0,0,0,0,0,0,0,0,0,0,0,0}; }
    __device__ __forceinline__ static Fe a_curve() { return ed448_field::fe_ed448_asw_std(); }
    __device__ __forceinline__ static Fe add(Fe a, Fe b) { return ed448_field::fe_ed448_add(a, b); }
    __device__ __forceinline__ static Fe sub(Fe a, Fe b) { return ed448_field::fe_ed448_sub(a, b); }
    __device__ __forceinline__ static Fe mul(Fe a, Fe b) { return ed448_field::fe_ed448_mul_karatsuba(a, b); }
    __device__ __forceinline__ static Fe sqr(Fe a)       { return ed448_field::fe_ed448_sqr_karatsuba(a); }
    __device__ __forceinline__ static Fe csub(Fe a)      { return ed448_field::fe_ed448_csub_p(a); }
    __device__ __forceinline__ static Fe neg_canon(Fe a) { return ed448_field::fe_ed448_neg_canon(a); }
    __device__ __forceinline__ static u32 is_zero(Fe a)  { return ed448_field::fe_ed448_is_zero(a); }
    __device__ __forceinline__ static u32 eq(Fe a, Fe b) { return ed448_field::fe_ed448_eq(a, b); }
    __device__ __forceinline__ static Fe cmov(Fe a, Fe b, u32 c) { return ed448_field::fe_ed448_cmov(a, b, c); }
    __device__ __forceinline__ static Fe inv(Fe a, u32*, int, int) { return ed448_field::fe_ed448_inv_karatsuba(a); }
    __device__ __forceinline__ static u32 xhi16(Fe x) {
        return walk_xhi_hash16_448(x.v4, x.v5, x.v6, x.v7, x.v8, x.v9, x.v10, x.v11, x.v12, x.v13);
    }
    __device__ __forceinline__ static Fe load_x(const Soa& s, u32 w, u32 n) { return load_14_1t(s.xa_q, s.xa_t, w, n); }
    __device__ __forceinline__ static Fe load_y(const Soa& s, u32 w, u32 n) { return load_14_1t(s.ya_q, s.ya_t, w, n); }
    __device__ __forceinline__ static Fe load_pref(const Soa& s, u32 w, u32 n) { return load_14_1t(s.pref_q, s.pref_t, w, n); }
    __device__ __forceinline__ static void store_x(const Soa& s, u32 w, u32 n, Fe v) { store_14_1t(s.xa_q, s.xa_t, w, n, v); }
    __device__ __forceinline__ static void store_y(const Soa& s, u32 w, u32 n, Fe v) { store_14_1t(s.ya_q, s.ya_t, w, n, v); }
    __device__ __forceinline__ static void store_pref(const Soa& s, u32 w, u32 n, Fe v) { store_14_1t(s.pref_q, s.pref_t, w, n, v); }
    __device__ __forceinline__ static Fe load_rx(const Jump& j, u32 idx) { return ldg_jump14_1t(j.rx_q, j.rx_t, idx); }
    __device__ __forceinline__ static Fe load_ry(const Jump& j, u32 idx) { return ldg_jump14_1t(j.ry_q, j.ry_t, idx); }
    __device__ __forceinline__ static void smem_store(u32* sm, u32 slot, u32 lane, Fe v) { smem_store_fe14(sm, slot, lane, v); }
    __device__ __forceinline__ static Fe smem_load(const u32* sm, u32 slot, u32 lane) { return smem_load_fe14(sm, slot, lane); }
    __device__ __forceinline__ static u32 canon_sym(Fe&, Fe& y) {
        u32 par = y.v0 & 1u;
        Fe ny = neg_canon(y);
        y = cmov(y, ny, par);
        return par;
    }
};

struct Ed448Mont2241T : Ed448Kar1T {
    __device__ __forceinline__ static Fe one() { return Fe{1,0,0,0,0,0,0, 1,0,0,0,0,0,0}; }
    __device__ __forceinline__ static Fe a_curve() { return ed448_field::fe_ed448_asw_mont(); }
    __device__ __forceinline__ static Fe mul(Fe a, Fe b) { return ed448_field::fe_ed448_mul_mont224(a, b); }
    __device__ __forceinline__ static Fe sqr(Fe a)       { return ed448_field::fe_ed448_sqr_mont224(a); }
    __device__ __forceinline__ static Fe inv(Fe a, u32*, int, int) { return ed448_field::fe_ed448_inv_mont224(a); }
};

struct Bls381Cios1T {
    using Fe = bls381_field::fe381;
    using Soa = Soa12_1T;
    using Jump = Jump12_1T;
    static constexpr int LIMBS_THR = 12;
    static constexpr bool NEEDS_INV_SMEM = true;
    static constexpr bool IS_Z6 = true;

    __device__ __forceinline__ static Fe zero()    { return Fe{0,0,0,0,0,0,0,0,0,0,0,0}; }
    __device__ __forceinline__ static Fe one()     { return bls381_field::fe_bls381_one_mont(); }
    __device__ __forceinline__ static Fe a_curve() { return zero(); }
    __device__ __forceinline__ static Fe add(Fe a, Fe b) { return bls381_field::fe_bls381_add(a, b); }
    __device__ __forceinline__ static Fe sub(Fe a, Fe b) { return bls381_field::fe_bls381_sub(a, b); }
    __device__ __forceinline__ static Fe mul(Fe a, Fe b) { return bls381_field::fe_bls381_mul(a, b); }
    __device__ __forceinline__ static Fe sqr(Fe a)       { return bls381_field::fe_bls381_sqr(a); }
    __device__ __forceinline__ static Fe csub(Fe a)      { return bls381_field::fe_bls381_csub_p(a); }
    __device__ __forceinline__ static Fe neg_canon(Fe a) { return bls381_field::fe_bls381_neg_canon(a); }
    __device__ __forceinline__ static u32 is_zero(Fe a)  { return bls381_field::fe_bls381_is_zero(a); }
    __device__ __forceinline__ static u32 eq(Fe a, Fe b) { return bls381_field::fe_bls381_eq(a, b); }
    __device__ __forceinline__ static Fe cmov(Fe a, Fe b, u32 c) { return bls381_field::fe_bls381_cmov(a, b, c); }
    __device__ __forceinline__ static Fe inv(Fe a, u32* inv_smem, int slot, int stride) {
        return bls381_field::fe_bls381_inv_smem<4>(a, inv_smem, slot, stride);
    }
    __device__ __forceinline__ static u32 xhi16(Fe x) {
        return walk_xhi_hash16_384(x.v4, x.v5, x.v6, x.v7, x.v8, x.v9, x.v10, x.v11);
    }
    __device__ __forceinline__ static Fe load_x(const Soa& s, u32 w, u32 n) { return load_bls_1t(s.xa, w, n); }
    __device__ __forceinline__ static Fe load_y(const Soa& s, u32 w, u32 n) { return load_bls_1t(s.ya, w, n); }
    __device__ __forceinline__ static Fe load_pref(const Soa& s, u32 w, u32 n) { return load_bls_1t(s.pref, w, n); }
    __device__ __forceinline__ static void store_x(const Soa& s, u32 w, u32 n, Fe v) { store_bls_1t(s.xa, w, n, v); }
    __device__ __forceinline__ static void store_y(const Soa& s, u32 w, u32 n, Fe v) { store_bls_1t(s.ya, w, n, v); }
    __device__ __forceinline__ static void store_pref(const Soa& s, u32 w, u32 n, Fe v) { store_bls_1t(s.pref, w, n, v); }
    __device__ __forceinline__ static Fe load_rx(const Jump& j, u32 idx) { return ldg_jump_bls_1t(j.rx, idx); }
    __device__ __forceinline__ static Fe load_ry(const Jump& j, u32 idx) { return ldg_jump_bls_1t(j.ry, idx); }
    __device__ __forceinline__ static void smem_store(u32* sm, u32 slot, u32 lane, Fe v) { smem_store_fe12(sm, slot, lane, v); }
    __device__ __forceinline__ static Fe smem_load(const u32* sm, u32 slot, u32 lane) { return smem_load_fe12<Fe>(sm, slot, lane); }
    // Z/6 1-mulmod canonicalization: x_c = min(x, beta*x, -(x + beta*x)), y_c = even(y)
    __device__ __forceinline__ static u32 canon_sym(Fe& x, Fe& y) {
        Fe xb  = bls381_field::fe_bls381_mul_beta(x);
        Fe xb2 = neg_canon(add(x, xb));
        u32 lt1 = bls381_field::fe_bls381_lt(xb, x);
        Fe best = cmov(x, xb, lt1);
        u32 lt2 = bls381_field::fe_bls381_lt(xb2, best);
        x = cmov(best, xb2, lt2);
        u32 par = y.v0 & 1u;
        Fe ny = neg_canon(y);
        y = cmov(y, ny, par);
        return (lt1 | lt2 | par);
    }
};

// ============================================================================
// P5-2T Field & Curve Traits (5 Engines across P-384, Ed448, BLS12-381)
// ============================================================================

struct P384Solinas2T {
    using Fe = p384_field::fe384_half;
    using Traits1T = P384Solinas1T;
    using Soa = Soa12_2T;
    using Jump = Jump12_2T;
    static constexpr int LIMBS_THR = 6;
    static constexpr bool NEEDS_INV_SMEM = false;
    static constexpr bool IS_Z6 = false;

    __device__ __forceinline__ static Fe zero() { return Fe{0,0,0,0,0,0}; }
    __device__ __forceinline__ static Fe one(u32 hi) { return hi ? Fe{0,0,0,0,0,0} : Fe{1,0,0,0,0,0}; }
    __device__ __forceinline__ static Fe a_curve(u32 hi) {
        return hi ? Fe{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu}
                  : Fe{0xfffffffcu, 0x00000000u, 0x00000000u, 0xffffffffu, 0xfffffffeu, 0xffffffffu};
    }
    __device__ __forceinline__ static Fe add(Fe a, Fe b, u32 hi) { return p384_field::fe_p384_2t_add(a, b, hi); }
    __device__ __forceinline__ static Fe sub(Fe a, Fe b, u32 hi) { return p384_field::fe_p384_2t_sub(a, b, hi); }
    __device__ __forceinline__ static Fe mul(Fe a, Fe b, u32 hi) { return p384_field::fe_p384_2t_mul_solinas(a, b, hi); }
    __device__ __forceinline__ static Fe sqr(Fe a, u32 hi)       { return p384_field::fe_p384_2t_sqr_solinas(a, hi); }
    __device__ __forceinline__ static Fe csub(Fe a, u32 hi)      { return p384_field::fe_p384_2t_csub_p(a, hi); }
    __device__ __forceinline__ static Fe neg_canon(Fe a, u32 hi) { return p384_field::fe_p384_2t_neg_canon(a, hi); }
    __device__ __forceinline__ static u32 is_zero(Fe a)          { return p384_field::fe_p384_2t_is_zero(a); }
    __device__ __forceinline__ static u32 eq(Fe a, Fe b)         { return p384_field::fe_p384_2t_eq(a, b); }
    __device__ __forceinline__ static Fe cmov(Fe a, Fe b, u32 c) { return p384_field::fe_p384_2t_cmov(a, b, c); }
    __device__ __forceinline__ static Fe inv(Fe a, u32*, int, int, u32 hi) {
        return p384_field::fe_p384_2t_inv_solinas(a, hi);
    }
    __device__ __forceinline__ static u32 xhi16_convergent(Fe x, u32 hi) {
        u32 loc = hi ? ((x.v0 * 0xc2b2ae3du) ^ (x.v1 * 0x27d4eb2du) ^
                        (x.v2 * 0x165667b1u) ^ (x.v3 * 0x9e3779b9u) ^
                        (x.v4 * 0x7feb352du) ^ (x.v5 * 0x846ca68bu))
                     : ((x.v4 * 0x9e3779b1u) ^ (x.v5 * 0x85ebca77u));
        u32 peer = __shfl_xor_sync(0xFFFFFFFFu, loc, 1);
        return walk_fmix32(loc ^ peer) & 0xFFFFu;
    }
    __device__ __forceinline__ static Fe load_x(const Soa& s, u32 slot) { return load_12_2t(s.xa_q, s.xa_t, slot); }
    __device__ __forceinline__ static Fe load_y(const Soa& s, u32 slot) { return load_12_2t(s.ya_q, s.ya_t, slot); }
    __device__ __forceinline__ static Fe load_pref(const Soa& s, u32 slot) { return load_12_2t(s.pref_q, s.pref_t, slot); }
    __device__ __forceinline__ static void store_x(const Soa& s, u32 slot, Fe v) { store_12_2t(s.xa_q, s.xa_t, slot, v); }
    __device__ __forceinline__ static void store_y(const Soa& s, u32 slot, Fe v) { store_12_2t(s.ya_q, s.ya_t, slot, v); }
    __device__ __forceinline__ static void store_pref(const Soa& s, u32 slot, Fe v) { store_12_2t(s.pref_q, s.pref_t, slot, v); }
    __device__ __forceinline__ static Fe load_rx(const Jump& j, u32 idx, u32 hi) { return ldg_jump12_2t(j.rx_q, j.rx_t, idx, hi); }
    __device__ __forceinline__ static Fe load_ry(const Jump& j, u32 idx, u32 hi) { return ldg_jump12_2t(j.ry_q, j.ry_t, idx, hi); }
    __device__ __forceinline__ static void smem_store(u32* sm, u32 slot, u32 lane, Fe v) { smem_store_fe6(sm, slot, lane, v); }
    __device__ __forceinline__ static Fe smem_load(const u32* sm, u32 slot, u32 lane) { return smem_load_fe6<Fe>(sm, slot, lane); }
    __device__ __forceinline__ static u32 canon_sym(Fe&, Fe& y, u32 hi) {
        u32 lane_lo = (threadIdx.x & 31u) & ~1u;
        u32 par = __shfl_sync(0xFFFFFFFFu, y.v0 & 1u, lane_lo);
        Fe ny = neg_canon(y, hi);
        y = cmov(y, ny, par);
        return par;
    }
};

struct P384Mont1282T : P384Solinas2T {
    using Traits1T = P384Mont1281T;
    __device__ __forceinline__ static Fe one(u32 hi) {
        return hi ? Fe{0,0,0,0,0,0}
                  : Fe{p384_field::P384_R0, p384_field::P384_R1, p384_field::P384_R2,
                       p384_field::P384_R3, p384_field::P384_R4, 0u};
    }
    __device__ __forceinline__ static Fe a_curve(u32 hi) {
        return hi ? Fe{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu}
                  : Fe{0xfffffffcu, 0x00000003u, 0x00000000u, 0xfffffffcu, 0xfffffffbu, 0xffffffffu};
    }
    __device__ __forceinline__ static Fe mul(Fe a, Fe b, u32 hi) { return p384_field::fe_p384_2t_mul_mont128(a, b, hi); }
    __device__ __forceinline__ static Fe sqr(Fe a, u32 hi)       { return p384_field::fe_p384_2t_sqr_mont128(a, hi); }
    __device__ __forceinline__ static Fe inv(Fe a, u32*, int, int, u32 hi) {
        return p384_field::fe_p384_2t_inv_mont128(a, hi);
    }
};

struct Ed448Kar2T {
    using Fe = ed448_field::fe448_half;
    using Traits1T = Ed448Kar1T;
    using Soa = Soa14_2T;
    using Jump = Jump14_2T;
    static constexpr int LIMBS_THR = 7;
    static constexpr bool NEEDS_INV_SMEM = false;
    static constexpr bool IS_Z6 = false;

    __device__ __forceinline__ static Fe zero() { return Fe{0,0,0,0,0,0,0}; }
    __device__ __forceinline__ static Fe one(u32 hi) { return hi ? Fe{0,0,0,0,0,0,0} : Fe{1,0,0,0,0,0,0}; }
    __device__ __forceinline__ static Fe a_curve(u32 hi) { return ed448_field::fe_ed448_2t_asw_std(hi); }
    __device__ __forceinline__ static Fe add(Fe a, Fe b, u32 hi) { return ed448_field::fe_ed448_2t_add(a, b, hi); }
    __device__ __forceinline__ static Fe sub(Fe a, Fe b, u32 hi) { return ed448_field::fe_ed448_2t_sub(a, b, hi); }
    __device__ __forceinline__ static Fe mul(Fe a, Fe b, u32 hi) { return ed448_field::fe_ed448_2t_mul_kar(a, b, hi); }
    __device__ __forceinline__ static Fe sqr(Fe a, u32 hi)       { return ed448_field::fe_ed448_2t_sqr_kar(a, hi); }
    __device__ __forceinline__ static Fe csub(Fe a, u32 hi)      { return ed448_field::fe_ed448_2t_csub_p(a, hi); }
    __device__ __forceinline__ static Fe neg_canon(Fe a, u32 hi) { return ed448_field::fe_ed448_2t_neg_canon(a, hi); }
    __device__ __forceinline__ static u32 is_zero(Fe a)          { return ed448_field::fe_ed448_2t_is_zero(a); }
    __device__ __forceinline__ static u32 eq(Fe a, Fe b)         { return ed448_field::fe_ed448_2t_eq(a, b); }
    __device__ __forceinline__ static Fe cmov(Fe a, Fe b, u32 c) { return ed448_field::fe_ed448_2t_cmov(a, b, c); }
    __device__ __forceinline__ static Fe inv(Fe a, u32*, int, int, u32 hi) {
        return ed448_field::fe_ed448_2t_inv_kar(a, hi);
    }
    __device__ __forceinline__ static u32 xhi16_convergent(Fe x, u32 hi) {
        u32 loc = hi ? ((x.v0 * 0x27d4eb2du) ^ (x.v1 * 0x165667b1u) ^
                        (x.v2 * 0x9e3779b9u) ^ (x.v3 * 0x7feb352du) ^
                        (x.v4 * 0x846ca68bu) ^ (x.v5 * 0x1b873593u) ^ (x.v6 * 0xcc9e2d51u))
                     : ((x.v4 * 0x9e3779b1u) ^ (x.v5 * 0x85ebca77u) ^ (x.v6 * 0xc2b2ae3du));
        u32 peer = __shfl_xor_sync(0xFFFFFFFFu, loc, 1);
        return walk_fmix32(loc ^ peer) & 0xFFFFu;
    }
    __device__ __forceinline__ static Fe load_x(const Soa& s, u32 slot) { return load_14_2t(s.xa_q, s.xa_t, s.xa_r, slot); }
    __device__ __forceinline__ static Fe load_y(const Soa& s, u32 slot) { return load_14_2t(s.ya_q, s.ya_t, s.ya_r, slot); }
    __device__ __forceinline__ static Fe load_pref(const Soa& s, u32 slot) { return load_14_2t(s.pref_q, s.pref_t, s.pref_r, slot); }
    __device__ __forceinline__ static void store_x(const Soa& s, u32 slot, Fe v) { store_14_2t(s.xa_q, s.xa_t, s.xa_r, slot, v); }
    __device__ __forceinline__ static void store_y(const Soa& s, u32 slot, Fe v) { store_14_2t(s.ya_q, s.ya_t, s.ya_r, slot, v); }
    __device__ __forceinline__ static void store_pref(const Soa& s, u32 slot, Fe v) { store_14_2t(s.pref_q, s.pref_t, s.pref_r, slot, v); }
    __device__ __forceinline__ static Fe load_rx(const Jump& j, u32 idx, u32 hi) { return ldg_jump14_2t(j.rx_q, j.rx_t, j.rx_r, idx, hi); }
    __device__ __forceinline__ static Fe load_ry(const Jump& j, u32 idx, u32 hi) { return ldg_jump14_2t(j.ry_q, j.ry_t, j.ry_r, idx, hi); }
    __device__ __forceinline__ static void smem_store(u32* sm, u32 slot, u32 lane, Fe v) { smem_store_fe7(sm, slot, lane, v); }
    __device__ __forceinline__ static Fe smem_load(const u32* sm, u32 slot, u32 lane) { return smem_load_fe7(sm, slot, lane); }
    __device__ __forceinline__ static u32 canon_sym(Fe&, Fe& y, u32 hi) {
        u32 lane_lo = (threadIdx.x & 31u) & ~1u;
        u32 par = __shfl_sync(0xFFFFFFFFu, y.v0 & 1u, lane_lo);
        Fe ny = neg_canon(y, hi);
        y = cmov(y, ny, par);
        return par;
    }
};

struct Ed448Mont2242T : Ed448Kar2T {
    using Traits1T = Ed448Mont2241T;
    __device__ __forceinline__ static Fe one(u32) { return Fe{1,0,0,0,0,0,0}; } // 2^224 + 1 -> limb 0 = 1 in BOTH halves!
    __device__ __forceinline__ static Fe a_curve(u32 hi) { return ed448_field::fe_ed448_2t_asw_mont(hi); }
    __device__ __forceinline__ static Fe mul(Fe a, Fe b, u32 hi) { return ed448_field::fe_ed448_2t_mul_mont224(a, b, hi); }
    __device__ __forceinline__ static Fe sqr(Fe a, u32 hi)       { return ed448_field::fe_ed448_2t_sqr_mont224(a, hi); }
    __device__ __forceinline__ static Fe inv(Fe a, u32*, int, int, u32 hi) {
        return ed448_field::fe_ed448_2t_inv_mont224(a, hi);
    }
};

struct Bls381Cios2T {
    using Fe = bls381_field::fe381_half;
    using Traits1T = Bls381Cios1T;
    using Soa = Soa12_2T;
    using Jump = Jump12_2T;
    static constexpr int LIMBS_THR = 6;
    static constexpr bool NEEDS_INV_SMEM = true;
    static constexpr bool IS_Z6 = true;

    __device__ __forceinline__ static Fe zero()          { return Fe{0,0,0,0,0,0}; }
    __device__ __forceinline__ static Fe one(u32 hi)     { return bls381_field::fe_bls381_2t_one_mont(hi); }
    __device__ __forceinline__ static Fe a_curve(u32)    { return zero(); }
    __device__ __forceinline__ static Fe add(Fe a, Fe b, u32 hi) { return bls381_field::fe_bls381_2t_add(a, b, hi); }
    __device__ __forceinline__ static Fe sub(Fe a, Fe b, u32 hi) { return bls381_field::fe_bls381_2t_sub(a, b, hi); }
    __device__ __forceinline__ static Fe mul(Fe a, Fe b, u32 hi) { return bls381_field::fe_bls381_2t_mul(a, b, hi); }
    __device__ __forceinline__ static Fe sqr(Fe a, u32 hi)       { return bls381_field::fe_bls381_2t_sqr(a, hi); }
    __device__ __forceinline__ static Fe csub(Fe a, u32 hi)      { return bls381_field::fe_bls381_2t_csub_p(a, hi); }
    __device__ __forceinline__ static Fe neg_canon(Fe a, u32 hi) { return bls381_field::fe_bls381_2t_neg_canon(a, hi); }
    __device__ __forceinline__ static u32 is_zero(Fe a)          { return bls381_field::fe_bls381_2t_is_zero(a); }
    __device__ __forceinline__ static u32 eq(Fe a, Fe b)         { return bls381_field::fe_bls381_2t_eq(a, b); }
    __device__ __forceinline__ static Fe cmov(Fe a, Fe b, u32 c) { return bls381_field::fe_bls381_2t_cmov(a, b, c); }
    __device__ __forceinline__ static Fe inv(Fe a, u32* inv_smem, int slot, int stride, u32 hi) {
        return bls381_field::fe_bls381_2t_inv_smem<4>(a, inv_smem, slot, stride, hi);
    }
    __device__ __forceinline__ static u32 xhi16_convergent(Fe x, u32 hi) {
        u32 loc = hi ? ((x.v0 * 0xc2b2ae3du) ^ (x.v1 * 0x27d4eb2du) ^
                        (x.v2 * 0x165667b1u) ^ (x.v3 * 0x9e3779b9u) ^
                        (x.v4 * 0x7feb352du) ^ (x.v5 * 0x846ca68bu))
                     : ((x.v4 * 0x9e3779b1u) ^ (x.v5 * 0x85ebca77u));
        u32 peer = __shfl_xor_sync(0xFFFFFFFFu, loc, 1);
        return walk_fmix32(loc ^ peer) & 0xFFFFu;
    }
    __device__ __forceinline__ static Fe load_x(const Soa& s, u32 slot) { return load_bls_2t(s.xa_q, s.xa_t, slot); }
    __device__ __forceinline__ static Fe load_y(const Soa& s, u32 slot) { return load_bls_2t(s.ya_q, s.ya_t, slot); }
    __device__ __forceinline__ static Fe load_pref(const Soa& s, u32 slot) { return load_bls_2t(s.pref_q, s.pref_t, slot); }
    __device__ __forceinline__ static void store_x(const Soa& s, u32 slot, Fe v) { store_bls_2t(s.xa_q, s.xa_t, slot, v); }
    __device__ __forceinline__ static void store_y(const Soa& s, u32 slot, Fe v) { store_bls_2t(s.ya_q, s.ya_t, slot, v); }
    __device__ __forceinline__ static void store_pref(const Soa& s, u32 slot, Fe v) { store_bls_2t(s.pref_q, s.pref_t, slot, v); }
    __device__ __forceinline__ static Fe load_rx(const Jump& j, u32 idx, u32 hi) { return ldg_jump_bls_2t(j.rx_q, j.rx_t, idx, hi); }
    __device__ __forceinline__ static Fe load_ry(const Jump& j, u32 idx, u32 hi) { return ldg_jump_bls_2t(j.ry_q, j.ry_t, idx, hi); }
    __device__ __forceinline__ static void smem_store(u32* sm, u32 slot, u32 lane, Fe v) { smem_store_fe6(sm, slot, lane, v); }
    __device__ __forceinline__ static Fe smem_load(const u32* sm, u32 slot, u32 lane) { return smem_load_fe6<Fe>(sm, slot, lane); }
    __device__ __forceinline__ static u32 canon_sym(Fe& x, Fe& y, u32 hi) {
        Fe xb  = bls381_field::fe_bls381_2t_mul_beta(x, hi);
        Fe xb2 = neg_canon(add(x, xb, hi), hi);
        u32 lt1 = bls381_field::fe_bls381_2t_lt(xb, x, hi);
        Fe best = cmov(x, xb, lt1);
        u32 lt2 = bls381_field::fe_bls381_2t_lt(xb2, best, hi);
        x = cmov(best, xb2, lt2);
        u32 lane_lo = (threadIdx.x & 31u) & ~1u;
        u32 par = __shfl_sync(0xFFFFFFFFu, y.v0 & 1u, lane_lo);
        Fe ny = neg_canon(y, hi);
        y = cmov(y, ny, par);
        return (lt1 | lt2 | par);
    }
};

// ============================================================================
// Dynamic Shared Memory Byte Calculator (Host + Device)
// ============================================================================

template <typename Traits, int BDIM, int K_INV>
__host__ __device__ constexpr size_t walk_smem_bytes() {
    constexpr int N_WARPS = BDIM / 32;
    constexpr int G = N_WARPS / K_INV;
    // prod slots: N_WARPS; extra prefix slots for G > 2: K_INV * (G - 2)
    constexpr int COOP_SLOTS = (G <= 1) ? 0 : (N_WARPS + (G > 2 ? K_INV * (G - 2) : 0));
    constexpr size_t COOP_BYTES = static_cast<size_t>(COOP_SLOTS) * 32u * Traits::LIMBS_THR * sizeof(u32);
    // BLS12-381 w=4 inversion table ONLY for K_INV active inversion warps (8 odd entries each)
    constexpr size_t INV_BYTES = Traits::NEEDS_INV_SMEM
        ? (static_cast<size_t>(K_INV) * 32u * 8u * Traits::LIMBS_THR * sizeof(u32))
        : 0u;
    return COOP_BYTES + INV_BYTES;
}

// ============================================================================
// 1T-P4 Cooperative L2-Resident Walk Kernel
// ============================================================================

template <typename Traits, int BDIM, int K_INV, int M, int STAGE, int MODE, int MIN_CTA = 1>
__global__ __launch_bounds__(BDIM, MIN_CTA)
void k_walk_1t_p4(typename Traits::Soa soa, typename Traits::Jump jump, WalkParams p) {
    extern __shared__ u32 smem[];
    using Fe = typename Traits::Fe;

    constexpr int N_WARPS = BDIM / 32;
    static_assert(N_WARPS % K_INV == 0, "BDIM/32 must be divisible by K_INV");
    constexpr int G = N_WARPS / K_INV;
    constexpr int COOP_SLOTS = (G <= 1) ? 0 : (N_WARPS + (G > 2 ? K_INV * (G - 2) : 0));
    constexpr bool IS_KANG = (MODE == MODE_KANGAROO);

    u32* inv_smem = smem + static_cast<size_t>(COOP_SLOTS) * 32u * Traits::LIMBS_THR;

    const u32 warp_id  = threadIdx.x >> 5;
    const u32 lane     = threadIdx.x & 31u;
    const u32 group    = warp_id % static_cast<u32>(K_INV);
    const u32 g_member = warp_id / static_cast<u32>(K_INV);
    const u32 n_lanes  = gridDim.x * static_cast<u32>(BDIM);
    const u32 lane_glb = blockIdx.x * static_cast<u32>(BDIM) + threadIdx.x;
    const int m_lim    = (M > 0) ? M : static_cast<int>(p.m_batch);

    #pragma unroll 1
    for (u32 step_i = 0u; step_i < p.n_steps; ++step_i) {
        const u32 step_num = p.step_base + step_i + 1u;

        // ---- Phase 1: Forward pass over M walkers (batch prefix product in L2 SoA) ----
        Fe prod = Traits::one();
        #pragma unroll 1
        for (int m = 0; m < m_lim; ++m) {
            const u32 w = static_cast<u32>(m) * n_lanes + lane_glb;
            const u32 meta = soa.meta[w];
            const u32 is_inf = (meta & META_INF_BIT) ? 1u : 0u;
            Fe x = Traits::load_x(soa, w, p.n_walkers);
            u32 raw_idx = is_inf ? 0u : walk_jump_idx_raw(x.v0, x.v1, x.v2, x.v3, p.k_mask);
            u32 esc_in = (!IS_KANG && (meta & META_ESC_BIT)) ? 1u : 0u;
            u32 s = (raw_idx + esc_in) & p.k_mask;
            Fe rx = Traits::load_rx(jump, s);

            Fe dx = Traits::sub(rx, x);
            u32 same_x = (!is_inf) && Traits::eq(x, rx);
            if (__builtin_expect(is_inf || same_x, 0)) {
                if (is_inf) {
                    dx = Traits::one();
                } else {
                    Fe y  = Traits::load_y(soa, w, p.n_walkers);
                    Fe ry = Traits::load_ry(jump, s);
                    u32 is_dbl = Traits::eq(y, ry) && (!Traits::is_zero(y));
                    dx = is_dbl ? Traits::add(y, y) : Traits::one();
                }
            }

            if (m == 0) {
                prod = dx;
            } else {
                Traits::store_pref(soa, w, p.n_walkers, prod);
                prod = Traits::mul(prod, dx);
            }
        }

        // ---- Phase 2: K_INV-warp (4-SMSP) Cooperative SMEM Batch Inversion ----
        Fe inv_prod;
        if constexpr (G == 1) {
            inv_prod = Traits::inv(prod, inv_smem, static_cast<int>(threadIdx.x), BDIM);
        } else {
            const u32 my_slot = group * static_cast<u32>(G) + g_member;
            Traits::smem_store(smem, my_slot, lane, prod);
            __syncthreads();

            if (g_member == 0u) {
                const u32 base_slot = group * static_cast<u32>(G);
                const u32 pref_base = static_cast<u32>(N_WARPS) + group * static_cast<u32>(G > 2 ? (G - 2) : 0);
                Fe acc = Traits::smem_load(smem, base_slot, lane);
                #pragma unroll 1
                for (int g = 1; g < G; ++g) {
                    if (g >= 2) {
                        Traits::smem_store(smem, pref_base + static_cast<u32>(g - 2), lane, acc);
                    }
                    Fe pg = Traits::smem_load(smem, base_slot + static_cast<u32>(g), lane);
                    acc = Traits::mul(acc, pg);
                }
                Fe inv_acc = Traits::inv(acc, inv_smem, static_cast<int>(group * 32u + lane), K_INV * 32);
                #pragma unroll 1
                for (int g = G - 1; g >= 1; --g) {
                    Fe pg = Traits::smem_load(smem, base_slot + static_cast<u32>(g), lane);
                    Fe prev_p = (g == 1) ? Traits::smem_load(smem, base_slot, lane)
                                         : Traits::smem_load(smem, pref_base + static_cast<u32>(g - 2), lane);
                    Fe inv_g = Traits::mul(inv_acc, prev_p);
                    inv_acc = Traits::mul(inv_acc, pg);
                    Traits::smem_store(smem, base_slot + static_cast<u32>(g), lane, inv_g);
                }
                Traits::smem_store(smem, base_slot, lane, inv_acc);
            }
            __syncthreads();
            inv_prod = Traits::smem_load(smem, my_slot, lane);
            __syncthreads();
        }

        // ---- Phase 3: Backward unwind + EC addition + Z/2 or Z/6 fold + Brent + 32B DP ----
        #pragma unroll 1
        for (int m = m_lim - 1; m >= 0; --m) {
            const u32 w = static_cast<u32>(m) * n_lanes + lane_glb;
            u32 meta = soa.meta[w];
            const u32 is_inf = (meta & META_INF_BIT) ? 1u : 0u;

            Fe x = Traits::load_x(soa, w, p.n_walkers);
            Fe y = Traits::load_y(soa, w, p.n_walkers);
            u32 raw_idx = is_inf ? 0u : walk_jump_idx_raw(x.v0, x.v1, x.v2, x.v3, p.k_mask);
            u32 esc_in = (!IS_KANG && (meta & META_ESC_BIT)) ? 1u : 0u;
            u32 s = (raw_idx + esc_in) & p.k_mask;

            Fe rx = Traits::load_rx(jump, s);
            u32 same_x = (!is_inf) && Traits::eq(x, rx);
            Fe dx = Traits::sub(rx, x);
            u32 is_dbl = 0u;
            if (__builtin_expect(is_inf || same_x, 0)) {
                if (is_inf) {
                    dx = Traits::one();
                } else {
                    Fe ry_c = Traits::load_ry(jump, s);
                    is_dbl = Traits::eq(y, ry_c) && (!Traits::is_zero(y));
                    dx = is_dbl ? Traits::add(y, y) : Traits::one();
                }
            }

            Fe inv_dx = inv_prod;
            if (m > 0) {
                Fe pref_m = Traits::load_pref(soa, w, p.n_walkers);
                inv_dx   = Traits::mul(inv_prod, pref_m);
                inv_prod = Traits::mul(inv_prod, dx);
            }

            Fe ry = Traits::load_ry(jump, s);
            Fe num = Traits::sub(ry, y);
            if (__builtin_expect(is_dbl != 0u, 0)) {
                Fe x2 = Traits::sqr(x);
                num = Traits::add(Traits::add(Traits::add(x2, x2), x2), Traits::a_curve());
            }
            // Unified affine formula (exact for BOTH P != Q AND P == Q since rx == x on dbl!)
            Fe lam = Traits::mul(num, inv_dx);
            Fe x3  = Traits::sub(Traits::sub(Traits::sqr(lam), x), rx);
            Fe y3  = Traits::sub(Traits::mul(lam, Traits::sub(x, x3)), y);
            u32 out_inf = 0u;

            if (__builtin_expect(is_inf || same_x, 0)) {
                if (is_inf) {
                    x3 = rx;
                    y3 = ry;
                    out_inf = 0u;
                    atomicAdd(reinterpret_cast<unsigned long long*>(&p.counters->inf_count), 1ull);
                } else if (is_dbl) {
                    out_inf = 0u;
                    atomicAdd(reinterpret_cast<unsigned long long*>(&p.counters->dbl_count), 1ull);
                } else {
                    x3 = Traits::zero();
                    y3 = Traits::zero();
                    out_inf = 1u;
                    atomicAdd(reinterpret_cast<unsigned long long*>(&p.counters->inv_count), 1ull);
                }
            }

            if (!out_inf) {
                x3 = Traits::csub(x3);
                y3 = Traits::csub(y3);
            }

            if constexpr (IS_KANG) {
                u64 d_new = soa.dist[w] + __ldg(jump.steps + s);
                soa.dist[w] = d_new;
                soa.meta[w] = out_inf ? META_INF_BIT : 0u;
                Traits::store_x(soa, w, p.n_walkers, x3);
                Traits::store_y(soa, w, p.n_walkers, y3);

                if (__builtin_expect(!out_inf && ((x3.v0 & p.dp_mask) == 0u), 0)) {
                    u32 slot = atomicAdd(&p.counters->dp_emitted, 1u);
                    if (slot < p.dp_cap) {
                        u32 hi16 = Traits::xhi16(x3);
                        u32 is_wild = (w >= p.wild_start_id) ? DP_FLAG_IS_WILD : 0u;
                        u32 flags = (y3.v0 & 1u) | is_wild | ((p.dp_bits_tag & 0xFFu) << 4) | (hi16 << 16);
                        uint4* out4 = reinterpret_cast<uint4*>(p.dp_buf + slot);
                        out4[0] = make_uint4(x3.v0, x3.v1, x3.v2, x3.v3);
                        out4[1] = make_uint4(w, static_cast<u32>(d_new), static_cast<u32>(d_new >> 32), flags);
                    } else {
                        atomicAdd(&p.counters->dp_overflow, 1u);
                    }
                }
            } else {
                // Pollard rho mode: Z/2 or Z/6 symmetry canonicalization + escape + Brent + DP
                u32 sig_nonid = 0u;
                if (!out_inf) {
                    sig_nonid = Traits::canon_sym(x3, y3);
                }

                u32 trap = meta & META_TRAP_BIT;
                u32 esc_cnt = (meta >> META_ESC_SHIFT) & META_ESC_MASK_5B;
                u32 brent_snap = meta & META_BRENT_MASK;
                u32 suspect_bit = meta & META_SUSPECT_BIT;
                u32 queued_bit = meta & META_QUEUED_BIT;
                u32 next_esc = 0u;

                if (!out_inf) {
                    u32 next_s_raw = walk_jump_idx_raw(x3.v0, x3.v1, x3.v2, x3.v3, p.k_mask);
                    if (__builtin_expect(sig_nonid && (next_s_raw == s), 0)) {
                        next_esc = META_ESC_BIT;
                        trap = META_TRAP_BIT;
                        esc_cnt = (esc_cnt + 1u) & META_ESC_MASK_5B;
                        if constexpr (STAGE != STAGE_C_BARE_WALK) {
                            atomicAdd(reinterpret_cast<unsigned long long*>(&p.counters->escape_count), 1ull);
                        }
                    }

                    if constexpr (STAGE != STAGE_C_BARE_WALK) {
                        u32 h22 = walk_brent_hash22(x3.v0, x3.v1, x3.v2, x3.v3);
                        if ((step_num & (p.brent_snap_period - 1u)) == 1u) {
                            brent_snap = h22;
                        } else if (__builtin_expect(h22 == brent_snap, 0)) {
                            if (!suspect_bit) {
                                suspect_bit = META_SUSPECT_BIT;
                            } else if (!queued_bit) {
                                queued_bit = META_QUEUED_BIT;
                                trap = META_TRAP_BIT;
                                atomicAdd(reinterpret_cast<unsigned long long*>(&p.counters->brent_suspects), 1ull);
                                u32 qidx = atomicAdd(&p.counters->suspect_count, 1u);
                                if (qidx < p.suspect_cap) {
                                    p.suspect_buf[qidx] = w;
                                } else {
                                    atomicAdd(&p.counters->suspect_overflow, 1u);
                                }
                            }
                        }
                    }
                }

                soa.meta[w] = brent_snap | next_esc | trap | (out_inf ? META_INF_BIT : 0u) |
                              suspect_bit | (esc_cnt << META_ESC_SHIFT) | queued_bit;
                Traits::store_x(soa, w, p.n_walkers, x3);
                Traits::store_y(soa, w, p.n_walkers, y3);

                if constexpr (STAGE == STAGE_A_PROD_DP) {
                    if (__builtin_expect(!out_inf && ((x3.v0 & p.dp_mask) == 0u), 0)) {
                        u32 slot = atomicAdd(&p.counters->dp_emitted, 1u);
                        if (slot < p.dp_cap) {
                            u32 hi16 = Traits::xhi16(x3);
                            u32 flags = (y3.v0 & 1u)
                                      | (trap ? DP_FLAG_TRAP : 0u)
                                      | ((esc_cnt & 0xFFFu) << 4)
                                      | (hi16 << 16);
                            uint4* out4 = reinterpret_cast<uint4*>(p.dp_buf + slot);
                            out4[0] = make_uint4(x3.v0, x3.v1, x3.v2, x3.v3);
                            out4[1] = make_uint4(w, step_num, y3.v0, flags);
                        } else {
                            atomicAdd(&p.counters->dp_overflow, 1u);
                        }
                    }
                } else if constexpr (STAGE == STAGE_B_CNT_CONFIRM) {
                    if (__builtin_expect(!out_inf && ((x3.v0 & p.dp_mask) == 0u), 0)) {
                        atomicAdd(&p.counters->dp_emitted, 1u);
                    }
                }
            }
        }
    }
}

// ============================================================================
// P5-2T Sub-Warp Cooperative Walk Kernel (100% Warp-Convergent Shuffles!)
// ============================================================================

template <typename Traits, int BDIM, int K_INV, int M, int STAGE, int MODE, int MIN_CTA = 1>
__global__ __launch_bounds__(BDIM, MIN_CTA)
void k_walk_2t_p5(typename Traits::Soa soa, typename Traits::Jump jump, WalkParams p) {
    extern __shared__ u32 smem[];
    using Fe = typename Traits::Fe;

    constexpr int N_WARPS = BDIM / 32;
    static_assert(N_WARPS % K_INV == 0, "BDIM/32 must be divisible by K_INV");
    constexpr int G = N_WARPS / K_INV;
    constexpr int COOP_SLOTS = (G <= 1) ? 0 : (N_WARPS + (G > 2 ? K_INV * (G - 2) : 0));
    constexpr bool IS_KANG = (MODE == MODE_KANGAROO);

    u32* inv_smem = smem + static_cast<size_t>(COOP_SLOTS) * 32u * Traits::LIMBS_THR;

    const u32 warp_id  = threadIdx.x >> 5;
    const u32 lane     = threadIdx.x & 31u;
    const u32 lane_lo  = lane & ~1u;
    const u32 hi       = lane & 1u;
    const u32 group    = warp_id % static_cast<u32>(K_INV);
    const u32 g_member = warp_id / static_cast<u32>(K_INV);
    const u32 n_pairs  = gridDim.x * static_cast<u32>(BDIM >> 1);
    const u32 pair_glb = blockIdx.x * static_cast<u32>(BDIM >> 1) + (threadIdx.x >> 1);
    const int m_lim    = (M > 0) ? M : static_cast<int>(p.m_batch);

    #pragma unroll 1
    for (u32 step_i = 0u; step_i < p.n_steps; ++step_i) {
        const u32 step_num = p.step_base + step_i + 1u;

        // ---- Phase 1: Forward pass over M virtual walkers per thread-pair ----
        Fe prod = Traits::one(hi);
        #pragma unroll 1
        for (int m = 0; m < m_lim; ++m) {
            const u32 w = static_cast<u32>(m) * n_pairs + pair_glb;
            const u32 slot = (w << 1) | hi;
            const u32 meta = soa.meta[w];
            const u32 is_inf = (meta & META_INF_BIT) ? 1u : 0u;

            Fe x = Traits::load_x(soa, slot);
            u32 raw_idx_lo = is_inf ? 0u : walk_jump_idx_raw(x.v0, x.v1, x.v2, x.v3, p.k_mask);
            u32 raw_idx = __shfl_sync(0xFFFFFFFFu, raw_idx_lo, lane_lo);
            u32 esc_in = (!IS_KANG && (meta & META_ESC_BIT)) ? 1u : 0u;
            u32 s = (raw_idx + esc_in) & p.k_mask;
            Fe rx = Traits::load_rx(jump, s, hi);

            Fe dx = Traits::sub(rx, x, hi);
            u32 eq_x = Traits::eq(x, rx);
            u32 same_x = (1u - is_inf) & eq_x;
            u32 corner_any = __any_sync(0xFFFFFFFFu, (is_inf | same_x) != 0u);
            if (__builtin_expect(corner_any != 0u, 0)) {
                Fe y  = Traits::load_y(soa, slot);
                Fe ry = Traits::load_ry(jump, s, hi);
                u32 eq_y = Traits::eq(y, ry);
                u32 nz_y = 1u - Traits::is_zero(y);
                u32 is_dbl = same_x & eq_y & nz_y;
                Fe two_y = Traits::add(y, y, hi);
                Fe fallback = Traits::cmov(Traits::one(hi), two_y, is_dbl);
                dx = Traits::cmov(dx, fallback, is_inf | same_x);
            }

            if (m == 0) {
                prod = dx;
            } else {
                Traits::store_pref(soa, slot, prod);
                prod = Traits::mul(prod, dx, hi);
            }
        }

        // ---- Phase 2: K_INV-warp (4-SMSP) Cooperative SMEM Batch Inversion ----
        Fe inv_prod;
        if constexpr (G == 1) {
            inv_prod = Traits::inv(prod, inv_smem, static_cast<int>(threadIdx.x), BDIM, hi);
        } else {
            const u32 my_slot = group * static_cast<u32>(G) + g_member;
            Traits::smem_store(smem, my_slot, lane, prod);
            __syncthreads();

            if (g_member == 0u) {
                const u32 base_slot = group * static_cast<u32>(G);
                const u32 pref_base = static_cast<u32>(N_WARPS) + group * static_cast<u32>(G > 2 ? (G - 2) : 0);
                Fe acc = Traits::smem_load(smem, base_slot, lane);
                #pragma unroll 1
                for (int g = 1; g < G; ++g) {
                    if (g >= 2) {
                        Traits::smem_store(smem, pref_base + static_cast<u32>(g - 2), lane, acc);
                    }
                    Fe pg = Traits::smem_load(smem, base_slot + static_cast<u32>(g), lane);
                    acc = Traits::mul(acc, pg, hi);
                }
                Fe inv_acc = Traits::inv(acc, inv_smem, static_cast<int>(group * 32u + lane), K_INV * 32, hi);
                #pragma unroll 1
                for (int g = G - 1; g >= 1; --g) {
                    Fe pg = Traits::smem_load(smem, base_slot + static_cast<u32>(g), lane);
                    Fe prev_p = (g == 1) ? Traits::smem_load(smem, base_slot, lane)
                                         : Traits::smem_load(smem, pref_base + static_cast<u32>(g - 2), lane);
                    Fe inv_g = Traits::mul(inv_acc, prev_p, hi);
                    inv_acc = Traits::mul(inv_acc, pg, hi);
                    Traits::smem_store(smem, base_slot + static_cast<u32>(g), lane, inv_g);
                }
                Traits::smem_store(smem, base_slot, lane, inv_acc);
            }
            __syncthreads();
            inv_prod = Traits::smem_load(smem, my_slot, lane);
            __syncthreads();
        }

        // ---- Phase 3: Backward unwind + convergent EC addition + Z/2 or Z/6 + Brent + DP ----
        #pragma unroll 1
        for (int m = m_lim - 1; m >= 0; --m) {
            const u32 w = static_cast<u32>(m) * n_pairs + pair_glb;
            const u32 slot = (w << 1) | hi;
            u32 meta = soa.meta[w];
            const u32 is_inf = (meta & META_INF_BIT) ? 1u : 0u;

            Fe x = Traits::load_x(soa, slot);
            Fe y = Traits::load_y(soa, slot);
            u32 raw_idx_lo = is_inf ? 0u : walk_jump_idx_raw(x.v0, x.v1, x.v2, x.v3, p.k_mask);
            u32 raw_idx = __shfl_sync(0xFFFFFFFFu, raw_idx_lo, lane_lo);
            u32 esc_in = (!IS_KANG && (meta & META_ESC_BIT)) ? 1u : 0u;
            u32 s = (raw_idx + esc_in) & p.k_mask;

            Fe rx = Traits::load_rx(jump, s, hi);

            u32 eq_x = Traits::eq(x, rx);
            u32 same_x = (1u - is_inf) & eq_x;
            u32 is_dbl = 0u;
            Fe dx = Traits::sub(rx, x, hi);
            u32 corner_any = __any_sync(0xFFFFFFFFu, (is_inf | same_x) != 0u);
            if (__builtin_expect(corner_any != 0u, 0)) {
                Fe ry_c = Traits::load_ry(jump, s, hi);
                u32 eq_y = Traits::eq(y, ry_c);
                u32 nz_y = 1u - Traits::is_zero(y);
                is_dbl = same_x & eq_y & nz_y;
                Fe two_y = Traits::add(y, y, hi);
                Fe fallback = Traits::cmov(Traits::one(hi), two_y, is_dbl);
                dx = Traits::cmov(dx, fallback, is_inf | same_x);
            }

            Fe inv_dx = inv_prod;
            if (m > 0) {
                Fe pref_m = Traits::load_pref(soa, slot);
                inv_dx   = Traits::mul(inv_prod, pref_m, hi);
                inv_prod = Traits::mul(inv_prod, dx, hi);
            }

            // Unified convergent affine addition & doubling (rx == x when is_dbl == 1!)
            Fe ry  = Traits::load_ry(jump, s, hi);
            Fe num = Traits::sub(ry, y, hi);
            if (__builtin_expect(corner_any != 0u, 0)) {
                Fe x2   = Traits::sqr(x, hi);
                Fe dnum = Traits::add(Traits::add(Traits::add(x2, x2, hi), x2, hi), Traits::a_curve(hi), hi);
                num = Traits::cmov(num, dnum, is_dbl);
            }
            Fe lam = Traits::mul(num, inv_dx, hi);
            Fe x3  = Traits::sub(Traits::sub(Traits::sqr(lam, hi), x, hi), rx, hi);
            Fe y3  = Traits::sub(Traits::mul(lam, Traits::sub(x, x3, hi), hi), y, hi);
            u32 out_inf = 0u;

            if (__builtin_expect(corner_any != 0u, 0)) {
                u32 is_inv = same_x & (1u - is_dbl);
                x3 = Traits::cmov(x3, rx,  is_inf);
                y3 = Traits::cmov(y3, ry,  is_inf);
                x3 = Traits::cmov(x3, Traits::zero(), is_inv);
                y3 = Traits::cmov(y3, Traits::zero(), is_inv);
                out_inf = is_inv;

                if (!hi) {
                    if (is_inf) atomicAdd(reinterpret_cast<unsigned long long*>(&p.counters->inf_count), 1ull);
                    else if (is_dbl) atomicAdd(reinterpret_cast<unsigned long long*>(&p.counters->dbl_count), 1ull);
                    else if (is_inv) atomicAdd(reinterpret_cast<unsigned long long*>(&p.counters->inv_count), 1ull);
                }
            }

            x3 = Traits::csub(x3, hi);
            y3 = Traits::csub(y3, hi);

            if constexpr (IS_KANG) {
                u64 d_new = 0ull;
                if (!hi) {
                    d_new = soa.dist[w] + __ldg(jump.steps + s);
                    soa.dist[w] = d_new;
                    soa.meta[w] = out_inf ? META_INF_BIT : 0u;
                }
                Traits::store_x(soa, slot, x3);
                Traits::store_y(soa, slot, y3);

                u32 is_dp_lo = (!out_inf && ((x3.v0 & p.dp_mask) == 0u)) ? 1u : 0u;
                u32 is_dp = __shfl_sync(0xFFFFFFFFu, is_dp_lo, lane_lo);
                if (__builtin_expect(__any_sync(0xFFFFFFFFu, is_dp != 0u) != 0u, 0)) {
                    u32 hi16 = Traits::xhi16_convergent(x3, hi);
                    if (is_dp && !hi) {
                        u32 dslot = atomicAdd(&p.counters->dp_emitted, 1u);
                        if (dslot < p.dp_cap) {
                            u32 is_wild = (w >= p.wild_start_id) ? DP_FLAG_IS_WILD : 0u;
                            u32 flags = (y3.v0 & 1u) | is_wild | ((p.dp_bits_tag & 0xFFu) << 4) | (hi16 << 16);
                            uint4* out4 = reinterpret_cast<uint4*>(p.dp_buf + dslot);
                            out4[0] = make_uint4(x3.v0, x3.v1, x3.v2, x3.v3);
                            out4[1] = make_uint4(w, static_cast<u32>(d_new), static_cast<u32>(d_new >> 32), flags);
                        } else {
                            atomicAdd(&p.counters->dp_overflow, 1u);
                        }
                    }
                }
            } else {
                // Convergent Z/2 or Z/6 symmetry canonicalization across all 32 lanes
                Fe x3_sym = x3;
                Fe y3_sym = y3;
                u32 sig_nonid = Traits::canon_sym(x3_sym, y3_sym, hi);
                x3 = Traits::cmov(x3_sym, Traits::zero(), out_inf);
                y3 = Traits::cmov(y3_sym, Traits::zero(), out_inf);

                Traits::store_x(soa, slot, x3);
                Traits::store_y(soa, slot, y3);

                u32 trap = meta & META_TRAP_BIT;
                u32 esc_cnt = (meta >> META_ESC_SHIFT) & META_ESC_MASK_5B;
                u32 brent_snap = meta & META_BRENT_MASK;
                u32 suspect_bit = meta & META_SUSPECT_BIT;
                u32 queued_bit = meta & META_QUEUED_BIT;
                u32 next_esc = 0u;

                if (!hi) {
                    if (!out_inf) {
                        u32 next_s_raw = walk_jump_idx_raw(x3.v0, x3.v1, x3.v2, x3.v3, p.k_mask);
                        if (__builtin_expect(sig_nonid && (next_s_raw == s), 0)) {
                            next_esc = META_ESC_BIT;
                            trap = META_TRAP_BIT;
                            esc_cnt = (esc_cnt + 1u) & META_ESC_MASK_5B;
                            if constexpr (STAGE != STAGE_C_BARE_WALK) {
                                atomicAdd(reinterpret_cast<unsigned long long*>(&p.counters->escape_count), 1ull);
                            }
                        }
                        if constexpr (STAGE != STAGE_C_BARE_WALK) {
                            u32 h22 = walk_brent_hash22(x3.v0, x3.v1, x3.v2, x3.v3);
                            if ((step_num & (p.brent_snap_period - 1u)) == 1u) {
                                brent_snap = h22;
                            } else if (__builtin_expect(h22 == brent_snap, 0)) {
                                if (!suspect_bit) {
                                    suspect_bit = META_SUSPECT_BIT;
                                } else if (!queued_bit) {
                                    queued_bit = META_QUEUED_BIT;
                                    trap = META_TRAP_BIT;
                                    atomicAdd(reinterpret_cast<unsigned long long*>(&p.counters->brent_suspects), 1ull);
                                    u32 qidx = atomicAdd(&p.counters->suspect_count, 1u);
                                    if (qidx < p.suspect_cap) {
                                        p.suspect_buf[qidx] = w;
                                    } else {
                                        atomicAdd(&p.counters->suspect_overflow, 1u);
                                    }
                                }
                            }
                        }
                    }
                    soa.meta[w] = brent_snap | next_esc | trap | (out_inf ? META_INF_BIT : 0u) |
                                  suspect_bit | (esc_cnt << META_ESC_SHIFT) | queued_bit;
                }

                if constexpr (STAGE == STAGE_A_PROD_DP) {
                    u32 is_dp_lo = (!out_inf && ((x3.v0 & p.dp_mask) == 0u)) ? 1u : 0u;
                    u32 is_dp = __shfl_sync(0xFFFFFFFFu, is_dp_lo, lane_lo);
                    if (__builtin_expect(__any_sync(0xFFFFFFFFu, is_dp != 0u) != 0u, 0)) {
                        u32 hi16 = Traits::xhi16_convergent(x3, hi);
                        if (is_dp && !hi) {
                            u32 dslot = atomicAdd(&p.counters->dp_emitted, 1u);
                            if (dslot < p.dp_cap) {
                                u32 flags = (y3.v0 & 1u)
                                          | (trap ? DP_FLAG_TRAP : 0u)
                                          | ((esc_cnt & 0xFFFu) << 4)
                                          | (hi16 << 16);
                                uint4* out4 = reinterpret_cast<uint4*>(p.dp_buf + dslot);
                                out4[0] = make_uint4(x3.v0, x3.v1, x3.v2, x3.v3);
                                out4[1] = make_uint4(w, step_num, y3.v0, flags);
                            } else {
                                atomicAdd(&p.counters->dp_overflow, 1u);
                            }
                        }
                    }
                } else if constexpr (STAGE == STAGE_B_CNT_CONFIRM) {
                    if (!hi && __builtin_expect(!out_inf && ((x3.v0 & p.dp_mask) == 0u), 0)) {
                        atomicAdd(&p.counters->dp_emitted, 1u);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Active Off-Critical-Path Exact Cycle Confirmation Kernel (`k_confirm_cycles`)
// Launched with <<<1, 64>>> (zero host sync!) after each walk chunk.
// Confirms exact full 384/448-bit cycles (0 false positives), records len2/3/4/>4,
// and deterministically escapes confirmed cycles so walkers never stay trapped.
// ============================================================================

template <typename Traits1T>
__device__ __forceinline__ void confirm_step_1t_(
        typename Traits1T::Fe& x, typename Traits1T::Fe& y, u32& is_inf, u32& esc_in,
        const typename Traits1T::Jump& jump, u32 k_mask, u32* inv_smem, int slot, int stride) {
    using Fe = typename Traits1T::Fe;
    u32 raw_idx = is_inf ? 0u : walk_jump_idx_raw(x.v0, x.v1, x.v2, x.v3, k_mask);
    u32 s = (raw_idx + esc_in) & k_mask;
    Fe rx = Traits1T::load_rx(jump, s);
    Fe ry = Traits1T::load_ry(jump, s);

    if (is_inf) {
        x = rx; y = ry; is_inf = 0u;
    } else if (Traits1T::eq(x, rx)) {
        if (Traits1T::eq(y, ry) && (!Traits1T::is_zero(y))) {
            Fe x2  = Traits1T::sqr(x);
            Fe num = Traits1T::add(Traits1T::add(Traits1T::add(x2, x2), x2), Traits1T::a_curve());
            Fe den = Traits1T::add(y, y);
            Fe lam = Traits1T::mul(num, Traits1T::inv(den, inv_smem, slot, stride));
            Fe x3  = Traits1T::sub(Traits1T::sub(Traits1T::sqr(lam), x), x);
            Fe y3  = Traits1T::sub(Traits1T::mul(lam, Traits1T::sub(x, x3)), y);
            x = Traits1T::csub(x3);
            y = Traits1T::csub(y3);
        } else {
            x = Traits1T::zero(); y = Traits1T::zero(); is_inf = 1u;
        }
    } else {
        Fe dx  = Traits1T::sub(rx, x);
        Fe dy  = Traits1T::sub(ry, y);
        Fe lam = Traits1T::mul(dy, Traits1T::inv(dx, inv_smem, slot, stride));
        Fe x3  = Traits1T::sub(Traits1T::sub(Traits1T::sqr(lam), x), rx);
        Fe y3  = Traits1T::sub(Traits1T::mul(lam, Traits1T::sub(x, x3)), y);
        x = Traits1T::csub(x3);
        y = Traits1T::csub(y3);
    }

    u32 sig_nonid = 0u;
    if (!is_inf) {
        sig_nonid = Traits1T::canon_sym(x, y);
        u32 next_raw = walk_jump_idx_raw(x.v0, x.v1, x.v2, x.v3, k_mask);
        esc_in = (sig_nonid && (next_raw == s)) ? 1u : 0u;
    } else {
        esc_in = 0u;
    }
}

// Helper to load/store full 1T element from either 1T SoA or 2T SoA for k_confirm_cycles
__device__ __forceinline__ p384_field::fe384 load_full_from_soa(const Soa12_1T& s, u32 w, u32 n, bool is_y) {
    return load_12_1t(is_y ? s.ya : s.xa, w, n);
}
__device__ __forceinline__ void store_full_to_soa(const Soa12_1T& s, u32 w, u32 n, bool is_y, p384_field::fe384 v) {
    store_12_1t(is_y ? s.ya : s.xa, w, n, v);
}
__device__ __forceinline__ bls381_field::fe381 load_full_bls_from_soa(const Soa12_1T& s, u32 w, u32 n, bool is_y) {
    return load_bls_1t(is_y ? s.ya : s.xa, w, n);
}
__device__ __forceinline__ void store_full_bls_to_soa(const Soa12_1T& s, u32 w, u32 n, bool is_y, bls381_field::fe381 v) {
    store_bls_1t(is_y ? s.ya : s.xa, w, n, v);
}
__device__ __forceinline__ ed448_field::fe448 load_full_from_soa(const Soa14_1T& s, u32 w, u32 n, bool is_y) {
    return is_y ? load_14_1t(s.ya_q, s.ya_t, w, n) : load_14_1t(s.xa_q, s.xa_t, w, n);
}
__device__ __forceinline__ void store_full_to_soa(const Soa14_1T& s, u32 w, u32 n, bool is_y, ed448_field::fe448 v) {
    if (is_y) store_14_1t(s.ya_q, s.ya_t, w, n, v);
    else      store_14_1t(s.xa_q, s.xa_t, w, n, v);
}
__device__ __forceinline__ p384_field::fe384 load_full_from_soa(const Soa12_2T& s, u32 w, u32, bool is_y) {
    u32 s0 = w << 1, s1 = s0 | 1u;
    uint4 a0 = (is_y ? s.ya_q : s.xa_q)[s0];
    uint2 b0 = (is_y ? s.ya_t : s.xa_t)[s0];
    uint4 a1 = (is_y ? s.ya_q : s.xa_q)[s1];
    uint2 b1 = (is_y ? s.ya_t : s.xa_t)[s1];
    return p384_field::fe384{a0.x, a0.y, a0.z, a0.w, b0.x, b0.y, a1.x, a1.y, a1.z, a1.w, b1.x, b1.y};
}
__device__ __forceinline__ void store_full_to_soa(const Soa12_2T& s, u32 w, u32, bool is_y, p384_field::fe384 v) {
    u32 s0 = w << 1, s1 = s0 | 1u;
    (is_y ? s.ya_q : s.xa_q)[s0] = make_uint4(v.v0, v.v1, v.v2, v.v3);
    (is_y ? s.ya_t : s.xa_t)[s0] = make_uint2(v.v4, v.v5);
    (is_y ? s.ya_q : s.xa_q)[s1] = make_uint4(v.v6, v.v7, v.v8, v.v9);
    (is_y ? s.ya_t : s.xa_t)[s1] = make_uint2(v.v10, v.v11);
}
__device__ __forceinline__ bls381_field::fe381 load_full_bls_from_soa(const Soa12_2T& s, u32 w, u32, bool is_y) {
    u32 s0 = w << 1, s1 = s0 | 1u;
    uint4 a0 = (is_y ? s.ya_q : s.xa_q)[s0];
    uint2 b0 = (is_y ? s.ya_t : s.xa_t)[s0];
    uint4 a1 = (is_y ? s.ya_q : s.xa_q)[s1];
    uint2 b1 = (is_y ? s.ya_t : s.xa_t)[s1];
    return bls381_field::fe381{a0.x, a0.y, a0.z, a0.w, b0.x, b0.y, a1.x, a1.y, a1.z, a1.w, b1.x, b1.y};
}
__device__ __forceinline__ void store_full_bls_to_soa(const Soa12_2T& s, u32 w, u32, bool is_y, bls381_field::fe381 v) {
    u32 s0 = w << 1, s1 = s0 | 1u;
    (is_y ? s.ya_q : s.xa_q)[s0] = make_uint4(v.v0, v.v1, v.v2, v.v3);
    (is_y ? s.ya_t : s.xa_t)[s0] = make_uint2(v.v4, v.v5);
    (is_y ? s.ya_q : s.xa_q)[s1] = make_uint4(v.v6, v.v7, v.v8, v.v9);
    (is_y ? s.ya_t : s.xa_t)[s1] = make_uint2(v.v10, v.v11);
}
__device__ __forceinline__ ed448_field::fe448 load_full_from_soa(const Soa14_2T& s, u32 w, u32, bool is_y) {
    u32 s0 = w << 1, s1 = s0 | 1u;
    uint4 a0 = (is_y ? s.ya_q : s.xa_q)[s0];
    uint2 b0 = (is_y ? s.ya_t : s.xa_t)[s0];
    u32   c0 = (is_y ? s.ya_r : s.xa_r)[s0];
    uint4 a1 = (is_y ? s.ya_q : s.xa_q)[s1];
    uint2 b1 = (is_y ? s.ya_t : s.xa_t)[s1];
    u32   c1 = (is_y ? s.ya_r : s.xa_r)[s1];
    return ed448_field::fe448{a0.x, a0.y, a0.z, a0.w, b0.x, b0.y, c0, a1.x, a1.y, a1.z, a1.w, b1.x, b1.y, c1};
}
__device__ __forceinline__ void store_full_to_soa(const Soa14_2T& s, u32 w, u32, bool is_y, ed448_field::fe448 v) {
    u32 s0 = w << 1, s1 = s0 | 1u;
    (is_y ? s.ya_q : s.xa_q)[s0] = make_uint4(v.v0, v.v1, v.v2, v.v3);
    (is_y ? s.ya_t : s.xa_t)[s0] = make_uint2(v.v4, v.v5);
    (is_y ? s.ya_r : s.xa_r)[s0] = v.v6;
    (is_y ? s.ya_q : s.xa_q)[s1] = make_uint4(v.v7, v.v8, v.v9, v.v10);
    (is_y ? s.ya_t : s.xa_t)[s1] = make_uint2(v.v11, v.v12);
    (is_y ? s.ya_r : s.xa_r)[s1] = v.v13;
}

template <typename Traits1T, typename SoaAny>
__global__ __launch_bounds__(64, 1)
void k_confirm_cycles(SoaAny soa, typename Traits1T::Jump jump1t, WalkParams p, u32 max_len) {
    extern __shared__ u32 inv_smem[];
    using Fe = typename Traits1T::Fe;

    const u32 n_susp_raw = p.counters->suspect_count;
    if (n_susp_raw == 0u) return;
    const u32 n_susp = (n_susp_raw < p.suspect_cap) ? n_susp_raw : p.suspect_cap;
    for (u32 idx = threadIdx.x; idx < n_susp; idx += blockDim.x) {
        const u32 w = p.suspect_buf[idx];
        const u32 meta = soa.meta[w];
        Fe x0, y0;
        if constexpr (Traits1T::IS_Z6) {
            x0 = load_full_bls_from_soa(soa, w, p.n_walkers, false);
            y0 = load_full_bls_from_soa(soa, w, p.n_walkers, true);
        } else {
            x0 = load_full_from_soa(soa, w, p.n_walkers, false);
            y0 = load_full_from_soa(soa, w, p.n_walkers, true);
        }
        u32 inf0 = (meta & META_INF_BIT) ? 1u : 0u;
        u32 esc0 = (meta & META_ESC_BIT) ? 1u : 0u;

        Fe x = x0, y = y0;
        u32 inf = inf0, esc = esc0;
        u32 found_len = 0u;
        #pragma unroll 1
        for (u32 L = 1u; L <= max_len; ++L) {
            confirm_step_1t_<Traits1T>(x, y, inf, esc, jump1t, p.k_mask, inv_smem,
                                       static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x));
            if (inf == inf0 && esc == esc0 && (inf || (Traits1T::eq(x, x0) && Traits1T::eq(y, y0)))) {
                found_len = L;
                break;
            }
        }

        if (found_len != 0u) {
            if (found_len == 2u) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&p.counters->confirmed_len2), 1ull);
            } else if (found_len == 3u) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&p.counters->confirmed_len3), 1ull);
            } else if (found_len == 4u) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&p.counters->confirmed_len4), 1ull);
            } else {
                atomicAdd(reinterpret_cast<unsigned long long*>(&p.counters->confirmed_len_gt4), 1ull);
            }
            // Deterministically escape the confirmed cycle: add R[(raw + 13 + esc_cnt) & k_mask]
            u32 esc_cnt = ((meta >> META_ESC_SHIFT) & META_ESC_MASK_5B);
            u32 raw0 = inf0 ? 0u : walk_jump_idx_raw(x0.v0, x0.v1, x0.v2, x0.v3, p.k_mask);
            u32 kick_s = (raw0 + 13u + esc_cnt) & p.k_mask;
            Fe rx = Traits1T::load_rx(jump1t, kick_s);
            Fe ry = Traits1T::load_ry(jump1t, kick_s);
            Fe nx = x0, ny = y0;
            u32 ninf = inf0;
            if (ninf) {
                nx = rx; ny = ry; ninf = 0u;
            } else if (Traits1T::eq(nx, rx)) {
                if (Traits1T::eq(ny, ry) && !Traits1T::is_zero(ny)) {
                    Fe x2  = Traits1T::sqr(nx);
                    Fe num = Traits1T::add(Traits1T::add(Traits1T::add(x2, x2), x2), Traits1T::a_curve());
                    Fe lam = Traits1T::mul(num, Traits1T::inv(Traits1T::add(ny, ny), inv_smem,
                                                              static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x)));
                    Fe x3  = Traits1T::sub(Traits1T::sub(Traits1T::sqr(lam), nx), nx);
                    Fe y3  = Traits1T::sub(Traits1T::mul(lam, Traits1T::sub(nx, x3)), ny);
                    nx = Traits1T::csub(x3); ny = Traits1T::csub(y3);
                } else {
                    nx = Traits1T::zero(); ny = Traits1T::zero(); ninf = 1u;
                }
            } else {
                Fe lam = Traits1T::mul(Traits1T::sub(ry, ny),
                                       Traits1T::inv(Traits1T::sub(rx, nx), inv_smem,
                                                     static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x)));
                Fe x3  = Traits1T::sub(Traits1T::sub(Traits1T::sqr(lam), nx), rx);
                Fe y3  = Traits1T::sub(Traits1T::mul(lam, Traits1T::sub(nx, x3)), ny);
                nx = Traits1T::csub(x3); ny = Traits1T::csub(y3);
            }
            if (!ninf) Traits1T::canon_sym(nx, ny);
            if constexpr (Traits1T::IS_Z6) {
                store_full_bls_to_soa(soa, w, p.n_walkers, false, nx);
                store_full_bls_to_soa(soa, w, p.n_walkers, true,  ny);
            } else {
                store_full_to_soa(soa, w, p.n_walkers, false, nx);
                store_full_to_soa(soa, w, p.n_walkers, true,  ny);
            }
            u32 h22 = ninf ? 0u : walk_brent_hash22(nx.v0, nx.v1, nx.v2, nx.v3);
            esc_cnt = (esc_cnt + 1u) & META_ESC_MASK_5B;
            soa.meta[w] = h22 | META_TRAP_BIT | (ninf ? META_INF_BIT : 0u) | (esc_cnt << META_ESC_SHIFT);
        } else {
            atomicAdd(reinterpret_cast<unsigned long long*>(&p.counters->brent_false_positives), 1ull);
            soa.meta[w] = meta & ~(META_SUSPECT_BIT | META_QUEUED_BIT);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        p.counters->suspect_count = 0u;
    }
}

#endif // __CUDACC__

} // namespace p384_walk
