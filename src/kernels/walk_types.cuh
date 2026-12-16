#pragma once

// Shared host+device types, bitfields, hash functions, and 32-byte coalesced DP record
// for Paper #3 (`p384-ed448-subwarp-rho`) Pollard rho & Pollard Kangaroo kernels.

#include <cstdint>

#ifndef __CUDACC__
#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#endif

namespace p384_walk {

// ============================================================================
// Per-walker 32-bit metadata bitfield (4 bytes/walker)
// ============================================================================
//   bits [0..21]  : 22-bit Brent tortoise fingerprint
//   bit  [22]     : deferred 2-cycle / 3-cycle escape flag for next step
//   bit  [23]     : sticky trap flag (set if walker ever hit escape or confirmed/2-hit cycle)
//   bit  [24]     : point-at-infinity flag (1 iff walker is currently at O)
//   bit  [25]     : 1st-hit 22-bit Brent candidate flag
//   bits [26..30] : 5-bit escape counter (mod 32)
//   bit  [31]     : 2nd-hit Brent queued flag (dispatched to k_confirm_cycles; 44-bit effective filter!)
inline constexpr uint32_t META_BRENT_MASK   = 0x003FFFFFu;
inline constexpr uint32_t META_ESC_BIT      = (1u << 22);
inline constexpr uint32_t META_TRAP_BIT     = (1u << 23);
inline constexpr uint32_t META_INF_BIT      = (1u << 24);
inline constexpr uint32_t META_SUSPECT_BIT  = (1u << 25);
inline constexpr uint32_t META_ESC_SHIFT    = 26u;
inline constexpr uint32_t META_ESC_MASK_5B  = 0x1Fu;
inline constexpr uint32_t META_ESC_CNT_MASK = 0x7C000000u;
inline constexpr uint32_t META_QUEUED_BIT   = (1u << 31);

// ============================================================================
// Coalesced 32-byte Distinguished Point Record (2 x uint4 global stores)
// ============================================================================
// Flags layout (uint32_t flags):
//   bit  [0]      : canonical y_parity (y.v0 & 1u; MUST be 0 after Z/2 or Z/6 fold)
//   bit  [1]      : sticky_trap_flag (1 iff walker ever triggered escape/trap)
//   bit  [2]      : is_wild (0 = rho/tame, 1 = kangaroo wild)
//   bit  [3]      : is_inf  (0 on valid affine DP)
//   bits [4..15]  : Rho: escape_cnt (low 12 bits); Kangaroo: dp_bits (low 8 bits)
//   bits [16..31] : 16-bit hash binding upper limbs x[4..N-1] (full 384/448-bit sensitivity)
struct alignas(32) DpRecord {
    uint32_t x0;
    uint32_t x1;
    uint32_t x2;
    uint32_t x3;
    uint32_t walker_id;
    uint32_t step_or_dist_lo;
    uint32_t y0_or_dist_hi;
    uint32_t flags;
};

static_assert(sizeof(DpRecord) == 32, "DpRecord must be exactly 32 bytes (2 x uint4)");

inline constexpr uint32_t DP_FLAG_Y_PARITY = (1u << 0);
inline constexpr uint32_t DP_FLAG_TRAP     = (1u << 1);
inline constexpr uint32_t DP_FLAG_IS_WILD  = (1u << 2);
inline constexpr uint32_t DP_FLAG_IS_INF   = (1u << 3);

// ============================================================================
// Corner-case & Cycle Confirmation Device Counters
// ============================================================================
struct WalkCounters {
    uint64_t dbl_count;            // P == Q (point doubling)
    uint64_t inv_count;            // P == -Q (inverse -> O)
    uint64_t inf_count;            // P == O (identity + R_s -> R_s)
    uint64_t escape_count;         // stateless deferred 2/3-cycle escapes
    uint64_t brent_suspects;       // 22-bit Brent matches pushed to suspect queue
    uint64_t confirmed_len2;       // k_confirm_cycles exact len == 2 (must be 0!)
    uint64_t confirmed_len3;       // k_confirm_cycles exact len == 3 (must be 0!)
    uint64_t confirmed_len4;       // k_confirm_cycles exact len == 4
    uint64_t confirmed_len_gt4;    // k_confirm_cycles exact len > 4
    uint64_t brent_false_positives;// 22-bit matches that were NOT true cycles
    uint32_t dp_emitted;           // total DPs detected (may exceed cap -> dp_overflow)
    uint32_t dp_overflow;          // count of DPs dropped because ring buffer full
    uint32_t suspect_count;        // current chunk suspect queue count
    uint32_t suspect_overflow;     // suspect queue overflow count
};

// ============================================================================
// Shared Deterministic Walk Hash & Fingerprint Functions (Host + Device)
// ============================================================================

__host__ __device__ __forceinline__ uint32_t walk_fmix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

// Jump-table selector using low 128 bits of canonical x (lives 100% in hi==0 under P5-2T!)
__host__ __device__ __forceinline__ uint32_t walk_jump_idx_raw(
        uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3, uint32_t k_mask) {
    uint32_t h = x0 ^ (x1 * 0x9e3779b1u) ^ (x2 * 0x85ebca77u) ^ (x3 * 0xc2b2ae3du);
    return walk_fmix32(h) & k_mask;
}

// 22-bit Brent tortoise fingerprint over low 128 bits of canonical x
__host__ __device__ __forceinline__ uint32_t walk_brent_hash22(
        uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3) {
    uint32_t h = (x0 * 0x27d4eb2du) ^ (x1 * 0x165667b1u) ^ (x2 * 0x9e3779b9u) ^ x3;
    return walk_fmix32(h) & META_BRENT_MASK;
}

// 16-bit binding hash over upper limbs x[4..11] (384-bit) or x[4..13] (448-bit)
__host__ __device__ __forceinline__ uint32_t walk_xhi_hash16_384(
        uint32_t x4, uint32_t x5, uint32_t x6, uint32_t x7,
        uint32_t x8, uint32_t x9, uint32_t x10, uint32_t x11) {
    uint32_t lo = (x4 * 0x9e3779b1u) ^ (x5 * 0x85ebca77u);
    uint32_t hi = (x6 * 0xc2b2ae3du) ^ (x7 * 0x27d4eb2du) ^
                  (x8 * 0x165667b1u) ^ (x9 * 0x9e3779b9u) ^
                  (x10 * 0x7feb352du) ^ (x11 * 0x846ca68bu);
    return walk_fmix32(lo ^ hi) & 0xFFFFu;
}

__host__ __device__ __forceinline__ uint32_t walk_xhi_hash16_448(
        uint32_t x4, uint32_t x5, uint32_t x6,
        uint32_t x7, uint32_t x8, uint32_t x9, uint32_t x10,
        uint32_t x11, uint32_t x12, uint32_t x13) {
    uint32_t lo = (x4 * 0x9e3779b1u) ^ (x5 * 0x85ebca77u) ^ (x6 * 0xc2b2ae3du);
    uint32_t hi = (x7 * 0x27d4eb2du) ^ (x8 * 0x165667b1u) ^
                  (x9 * 0x9e3779b9u) ^ (x10 * 0x7feb352du) ^
                  (x11 * 0x846ca68bu) ^ (x12 * 0x1b873593u) ^ (x13 * 0xcc9e2d51u);
    return walk_fmix32(lo ^ hi) & 0xFFFFu;
}

// Walk production / ablation stage selector (for 12-permutation A/B/C overhead!)
//   STAGE_A_PROD_DP     = 0 : Full 32 B coalesced DP write + Brent filter + k_confirm_cycles
//   STAGE_B_CNT_CONFIRM = 1 : DP atomic counter only (no 32 B write) + Brent filter + k_confirm_cycles
//   STAGE_C_BARE_WALK   = 2 : Bare walk (no DP write, no Brent filter / confirm)
enum WalkStage : int {
    STAGE_A_PROD_DP     = 0,
    STAGE_B_CNT_CONFIRM = 1,
    STAGE_C_BARE_WALK   = 2
};

// Walk mode selector:
//   MODE_RHO_Z2    = 0 : Pollard rho with Z/2 canonical fold (P-384, Ed448)
//   MODE_RHO_Z6    = 1 : Pollard rho with Z/6 GLV canonical fold (BLS12-381 G1)
//   MODE_KANGAROO  = 2 : Bounded-interval Pollard Kangaroo (additive forward jumps, dist tracking)
enum WalkMode : int {
    MODE_RHO_Z2   = 0,
    MODE_RHO_Z6   = 1,
    MODE_KANGAROO = 2
};

} // namespace p384_walk
