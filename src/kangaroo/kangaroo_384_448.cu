// Paper #3 Phase 2 / Pre-Phase-3: End-to-End Bounded-Interval GPU Pollard Kangaroo Solver
// Curves (full H5 3 x 55 = 165-key matrix, each group individually skippable via 0):
//   1. NIST P-384 (12x u32): 50 distinct 56-bit keys + 5 distinct 64-bit keys ([d]G == Q)
//   2. Ed448 Goldilocks (14x u32): 50 distinct 56-bit keys + 5 distinct 64-bit keys via one-time CPU
//      birational map Edwards448 <-> Short Weierstrass, verified directly on NATIVE Edwards448 ([d]B_Ed == Q_Ed)
//   3. BLS12-381 G1 (12x u32): 50 distinct 56-bit keys + 5 distinct 64-bit keys ([d]G1 == Q1)
//
// Features:
//   - Cooperative L2-resident GPU walk kernels (MODE_KANGAROO, real 32 B coalesced DP ring buffer)
//   - Open-addressed generation-stamped host DP collision resolver (145-bit fingerprint key)
//   - Exact van Oorschot-Wiener parallel herd scaling (mean jump = m * sqrt(W) / 4)
//   - Fast batched-inversion CPU herd initializer (< 20 ms per key)
//   - Online exact [d]G == Q verification + full hex coordinates saved for offline Python verification

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "cpu_baseline/ec_384_448_cpu.hpp"
#include "kernels/walk_host_helpers.cuh"

using u32 = uint32_t;
using u64 = uint64_t;
using namespace p384_walk;
using namespace p384_host;

// ============================================================================
// Hex Formatting Helpers (big-endian fixed-width lowercase hex)
// ============================================================================

template <size_t N>
static std::string fe_to_hex(const p384_cpu::FeU32<N>& a) {
    static const char* H = "0123456789abcdef";
    std::string out(N * 8, '0');
    for (size_t i = 0; i < N; ++i) {
        u32 w = a.v[N - 1 - i];
        for (int s = 7; s >= 0; --s) {
            out[i * 8 + (7 - s)] = H[(w >> (s * 4)) & 0xFu];
        }
    }
    return "0x" + out;
}

static std::string u64_to_hex(u64 v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

static std::string json_escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out;
}

// ============================================================================
// Generation-Stamped Open-Addressed Host DP Table (32 B/slot, O(1) reset)
// ============================================================================

struct HostDpSlot {
    u64 k_lo;    // x0 | (x1 << 32)
    u64 k_hi;    // x2 | (x3 << 32)
    u64 dist;    // exact u64 traveled distance (mod 2^64)
    u32 tag;     // bits [0..15]: xhi16, bit 16: y_par, bit 17: is_wild
    u32 gen;     // generation stamp (== active_gen iff occupied)
};

class HostDpTable {
public:
    explicit HostDpTable(u32 log2_slots = 22u) { // 4,194,304 slots = 128 MiB
        mask_ = (1u << log2_slots) - 1u;
        slots_.resize(1ull << log2_slots);
        std::memset(slots_.data(), 0, slots_.size() * sizeof(HostDpSlot));
    }

    void reset() {
        ++gen_;
        if (gen_ == 0u) {
            std::memset(slots_.data(), 0, slots_.size() * sizeof(HostDpSlot));
            gen_ = 1u;
        }
        count_ = 0u;
    }

    // Insert DP; if opposite-type collision on exact 145-bit point fingerprint is found,
    // writes tame_dist & wild_dist and returns true.
    bool insert_or_collide(const DpRecord& dp, u64& tame_dist_out, u64& wild_dist_out) {
        u64 klo = static_cast<u64>(dp.x0) | (static_cast<u64>(dp.x1) << 32);
        u64 khi = static_cast<u64>(dp.x2) | (static_cast<u64>(dp.x3) << 32);
        u64 dist = static_cast<u64>(dp.step_or_dist_lo) | (static_cast<u64>(dp.y0_or_dist_hi) << 32);
        u32 xhi16 = (dp.flags >> 16) & 0xFFFFu;
        u32 ypar  = dp.flags & 1u;
        u32 wild  = (dp.flags & DP_FLAG_IS_WILD) ? 1u : 0u;
        u32 pt_fp = xhi16 | (ypar << 16);
        u32 tag   = pt_fp | (wild << 17);

        u64 h = klo ^ (khi * 0x9e3779b97f4a7c15ull) ^ (static_cast<u64>(pt_fp) * 0xbf58476d1ce4e5b9ull);
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33;
        u32 idx = static_cast<u32>(h) & mask_;

        for (u32 probe = 0u; probe < 1024u; ++probe) {
            HostDpSlot& sl = slots_[idx];
            if (sl.gen != gen_) {
                sl.k_lo = klo;
                sl.k_hi = khi;
                sl.dist = dist;
                sl.tag  = tag;
                sl.gen  = gen_;
                ++count_;
                return false;
            }
            if (sl.k_lo == klo && sl.k_hi == khi && ((sl.tag & 0x1FFFFu) == pt_fp)) {
                u32 prev_wild = (sl.tag >> 17) & 1u;
                if (prev_wild != wild) {
                    if (wild) {
                        tame_dist_out = sl.dist;
                        wild_dist_out = dist;
                    } else {
                        tame_dist_out = dist;
                        wild_dist_out = sl.dist;
                    }
                    return true;
                }
                // Same-herd merger; keep first entry
                return false;
            }
            idx = (idx + 1u) & mask_;
        }
        return false;
    }

    u32 size() const { return count_; }

private:
    std::vector<HostDpSlot> slots_;
    u32 mask_ = 0u;
    u32 gen_ = 1u;
    u32 count_ = 0u;
};

// ============================================================================
// Fast Batched-Inversion CPU Point-Addition Helpers (Q + O_j in ~15 ms)
// ============================================================================

static std::vector<p384_ec_cpu::Pt384> batch_add_const_p384_std(
        const p384_ec_cpu::Pt384& base, const std::vector<p384_ec_cpu::Pt384>& offsets) {
    using namespace p384_cpu::p384;
    const size_t n = offsets.size();
    std::vector<p384_ec_cpu::Pt384> out(n);
    constexpr size_t B = 256;
    const size_t nb = (n + B - 1) / B;

    #pragma omp parallel for schedule(static)
    for (int bi = 0; bi < static_cast<int>(nb); ++bi) {
        size_t s = static_cast<size_t>(bi) * B;
        size_t e = std::min(n, s + B);
        size_t len = e - s;
        std::vector<p384_cpu::Fe384> dx(len), pref(len);
        std::vector<bool> special(len, false);

        p384_cpu::Fe384 acc = ONE_STD;
        for (size_t i = 0; i < len; ++i) {
            const auto& Q = offsets[s + i];
            if (base.inf || Q.inf || base.x == Q.x) {
                special[i] = true;
                dx[i] = ONE_STD;
            } else {
                dx[i] = sub(Q.x, base.x);
            }
            pref[i] = acc;
            acc = mul_solinas(acc, dx[i]);
        }
        p384_cpu::Fe384 inv_acc = inv_std(acc);
        for (size_t i = len; i-- > 0; ) {
            p384_cpu::Fe384 inv_d = mul_solinas(inv_acc, pref[i]);
            inv_acc = mul_solinas(inv_acc, dx[i]);
            const auto& Q = offsets[s + i];
            if (special[i]) {
                out[s + i] = p384_ec_cpu::p384::pt_add_std(base, Q);
            } else {
                p384_cpu::Fe384 lam = mul_solinas(sub(Q.y, base.y), inv_d);
                p384_cpu::Fe384 x3 = sub(sub(sqr_solinas(lam), base.x), Q.x);
                p384_cpu::Fe384 y3 = sub(mul_solinas(lam, sub(base.x, x3)), base.y);
                out[s + i] = p384_ec_cpu::Pt384{x3, y3, false};
            }
        }
    }
    return out;
}

static std::vector<p384_ec_cpu::Pt448> batch_add_const_ed448_sw(
        const p384_ec_cpu::Pt448& base, const std::vector<p384_ec_cpu::Pt448>& offsets) {
    using namespace p384_cpu::ed448;
    const size_t n = offsets.size();
    std::vector<p384_ec_cpu::Pt448> out(n);
    constexpr size_t B = 256;
    const size_t nb = (n + B - 1) / B;

    #pragma omp parallel for schedule(static)
    for (int bi = 0; bi < static_cast<int>(nb); ++bi) {
        size_t s = static_cast<size_t>(bi) * B;
        size_t e = std::min(n, s + B);
        size_t len = e - s;
        std::vector<p384_cpu::Fe448> dx(len), pref(len);
        std::vector<bool> special(len, false);

        p384_cpu::Fe448 acc = ONE_STD;
        for (size_t i = 0; i < len; ++i) {
            const auto& Q = offsets[s + i];
            if (base.inf || Q.inf || base.x == Q.x) {
                special[i] = true;
                dx[i] = ONE_STD;
            } else {
                dx[i] = sub(Q.x, base.x);
            }
            pref[i] = acc;
            acc = mul_karatsuba(acc, dx[i]);
        }
        p384_cpu::Fe448 inv_acc = inv_std(acc);
        for (size_t i = len; i-- > 0; ) {
            p384_cpu::Fe448 inv_d = mul_karatsuba(inv_acc, pref[i]);
            inv_acc = mul_karatsuba(inv_acc, dx[i]);
            const auto& Q = offsets[s + i];
            if (special[i]) {
                out[s + i] = p384_ec_cpu::ed448::pt_add_std(base, Q);
            } else {
                p384_cpu::Fe448 lam = mul_karatsuba(sub(Q.y, base.y), inv_d);
                p384_cpu::Fe448 x3 = sub(sub(mul_karatsuba(lam, lam), base.x), Q.x);
                p384_cpu::Fe448 y3 = sub(mul_karatsuba(lam, sub(base.x, x3)), base.y);
                out[s + i] = p384_ec_cpu::Pt448{x3, y3, false};
            }
        }
    }
    return out;
}

static std::vector<p384_ec_cpu::Pt384> batch_add_const_bls381_mont(
        const p384_ec_cpu::Pt384& base, const std::vector<p384_ec_cpu::Pt384>& offsets) {
    using namespace p384_cpu::bls381;
    const size_t n = offsets.size();
    std::vector<p384_ec_cpu::Pt384> out(n);
    constexpr size_t B = 256;
    const size_t nb = (n + B - 1) / B;

    #pragma omp parallel for schedule(static)
    for (int bi = 0; bi < static_cast<int>(nb); ++bi) {
        size_t s = static_cast<size_t>(bi) * B;
        size_t e = std::min(n, s + B);
        size_t len = e - s;
        std::vector<p384_cpu::Fe384> dx(len), pref(len);
        std::vector<bool> special(len, false);

        p384_cpu::Fe384 acc = R_MONT;
        for (size_t i = 0; i < len; ++i) {
            const auto& Q = offsets[s + i];
            if (base.inf || Q.inf || base.x == Q.x) {
                special[i] = true;
                dx[i] = R_MONT;
            } else {
                dx[i] = sub(Q.x, base.x);
            }
            pref[i] = acc;
            acc = mul_cios(acc, dx[i]);
        }
        p384_cpu::Fe384 inv_acc = inv_mont(acc);
        for (size_t i = len; i-- > 0; ) {
            p384_cpu::Fe384 inv_d = mul_cios(inv_acc, pref[i]);
            inv_acc = mul_cios(inv_acc, dx[i]);
            const auto& Q = offsets[s + i];
            if (special[i]) {
                out[s + i] = p384_ec_cpu::bls381::pt_add_mont(base, Q);
            } else {
                p384_cpu::Fe384 lam = mul_cios(sub(Q.y, base.y), inv_d);
                p384_cpu::Fe384 x3 = sub(sub(sqr_cios(lam), base.x), Q.x);
                p384_cpu::Fe384 y3 = sub(mul_cios(lam, sub(base.x, x3)), base.y);
                out[s + i] = p384_ec_cpu::Pt384{x3, y3, false};
            }
        }
    }
    return out;
}

// ============================================================================
// van Oorschot-Wiener Parallel Jump Table Builder (K = 64, mean = m*sqrt(W)/4)
// ============================================================================

static std::vector<u64> build_vw_jump_sizes(u32 K, u32 n_walkers, int range_bits, u64 seed) {
    // Exact VW mean: s_bar = m * 2^(range_bits/2) / 4
    double sqrt_w = std::ldexp(1.0, range_bits / 2);
    double s_bar_d = (static_cast<double>(n_walkers) * sqrt_w) / 4.0;
    u64 s_bar = std::max<u64>(64ull, static_cast<u64>(std::llround(s_bar_d)));

    std::mt19937_64 rng(seed);
    std::vector<u64> raw(K);
    // Uniform distribution in [1, 2*s_bar - 1], rescaled so empirical mean matches s_bar closely
    u64 hi = std::max<u64>(3ull, s_bar * 2ull - 1ull);
    std::uniform_int_distribution<u64> dist(1ull, hi);
    double sum = 0.0;
    for (u32 i = 0; i < K; ++i) {
        raw[i] = dist(rng);
        sum += static_cast<double>(raw[i]);
    }
    double scale = (static_cast<double>(K) * static_cast<double>(s_bar)) / sum;
    for (u32 i = 0; i < K; ++i) {
        u64 v = std::max<u64>(1ull, static_cast<u64>(std::llround(static_cast<double>(raw[i]) * scale)));
        raw[i] = v;
    }
    // Ensure odd step exists so gcd(steps) == 1
    raw[0] |= 1ull;
    return raw;
}

// ============================================================================
// Trial & Group Result Records
// ============================================================================

struct KangarooTrial {
    int trial_idx = 0;
    int range_bits = 0;
    u64 range_start = 0;
    u64 secret_d = 0;
    u64 recovered_d = 0;
    bool solved = false;
    u32 dp_bits = 0;
    u64 dp_count = 0;
    u32 dp_overflow = 0;
    u64 ops = 0;
    double wall_s = 0.0;
    double gits = 0.0;
    std::string g_x_hex, g_y_hex, q_x_hex, q_y_hex;
    std::string sw_g_x_hex, sw_g_y_hex, sw_q_x_hex, sw_q_y_hex; // Ed448 SW cross-check
};

struct KangarooGroup {
    std::string group_id;
    std::string curve;
    std::string engine;
    int range_bits = 0;
    u32 n_walkers = 0;
    u32 dp_bits = 0;
    u32 jump_K = 64;
    std::vector<KangarooTrial> trials;
};

// ============================================================================
// Templated GPU Kangaroo Launchers (Runtime M via M=0)
// ============================================================================

template <typename Traits1T>
static void launch_kang_1t(u32 grid, int bdim, const typename Traits1T::Soa& soa,
                           const typename Traits1T::Jump& jump, const WalkParams& wp) {
    if (bdim == 256)      launch_walk_1t<Traits1T, 256, 2, 0, STAGE_A_PROD_DP, MODE_KANGAROO, 1>(grid, soa, jump, wp);
    else if (bdim == 384) launch_walk_1t<Traits1T, 384, 4, 0, STAGE_A_PROD_DP, MODE_KANGAROO, 1>(grid, soa, jump, wp);
    else                  launch_walk_1t<Traits1T, 512, 2, 0, STAGE_A_PROD_DP, MODE_KANGAROO, 1>(grid, soa, jump, wp);
}

template <typename Traits2T>
static void launch_kang_2t(u32 grid, int bdim, const typename Traits2T::Soa& soa,
                           const typename Traits2T::Jump& jump, const WalkParams& wp) {
    if (bdim == 256)      launch_walk_2t<Traits2T, 256, 2, 0, STAGE_A_PROD_DP, MODE_KANGAROO, 1>(grid, soa, jump, wp);
    else if (bdim == 384) launch_walk_2t<Traits2T, 384, 4, 0, STAGE_A_PROD_DP, MODE_KANGAROO, 1>(grid, soa, jump, wp);
    else                  launch_walk_2t<Traits2T, 512, 2, 0, STAGE_A_PROD_DP, MODE_KANGAROO, 1>(grid, soa, jump, wp);
}

// ============================================================================
// 1. NIST P-384 Kangaroo Group Runner (56-bit and 64-bit)
// ============================================================================

static KangarooGroup solve_group_p384(
        const std::string& group_id, int range_bits, int n_keys,
        bool use_2t, int bdim, int m_batch, u32 dp_bits, u32 chunk_steps,
        int num_sms, u64 key_seed, HostDpTable& table) {
    using namespace p384_ec_cpu::p384;
    KangarooGroup grp{};
    grp.group_id = group_id;
    grp.curve = "nist_p384";
    grp.engine = use_2t ? "p384_2t_solinas" : "p384_1t_solinas";
    grp.range_bits = range_bits;
    grp.dp_bits = dp_bits;
    grp.jump_K = 64u;

    const u32 grid = static_cast<u32>(num_sms);
    const int tpe = use_2t ? 2 : 1;
    const u32 n_walkers = grid * static_cast<u32>(bdim / tpe) * static_cast<u32>(m_batch);
    const u32 n_half = n_walkers / 2u;
    grp.n_walkers = n_walkers;

    const auto G = generator();
    const std::string gx_hex = fe_to_hex(G.x);
    const std::string gy_hex = fe_to_hex(G.y);

    // Precompute jump table
    auto jump_steps = build_vw_jump_sizes(grp.jump_K, n_walkers, range_bits, key_seed ^ 0xA11CE55ull);
    std::vector<p384_ec_cpu::Pt384> jump_pts(grp.jump_K);
    for (u32 i = 0; i < grp.jump_K; ++i) jump_pts[i] = scalar_mul_u64(jump_steps[i], G);
    DevJump12 dev_jump;
    dev_jump.upload(jump_pts, &jump_steps);

    // Precompute Wild offsets O_j = [j]G (j = 0..n_half-1) and Tame starts T_i = [W/2 + i]G
    const u64 w_half = (range_bits == 64) ? (1ull << 63) : (1ull << (range_bits - 1));
    std::vector<p384_ec_cpu::Pt384> offsets(n_half);
    offsets[0] = p384_ec_cpu::Pt384{{}, {}, true}; // 0*G = O
    {
        const u32 stride = 256u;
        u32 n_chunks = (n_half + stride - 1u) / stride;
        std::vector<p384_ec_cpu::Pt384> cstarts(n_chunks);
        auto big_g = scalar_mul_u64(stride, G);
        cstarts[0] = p384_ec_cpu::Pt384{{}, {}, true};
        for (u32 c = 1; c < n_chunks; ++c) cstarts[c] = pt_add_std(cstarts[c - 1], big_g);
        #pragma omp parallel for schedule(static)
        for (int c = 0; c < static_cast<int>(n_chunks); ++c) {
            u32 s = static_cast<u32>(c) * stride;
            u32 e = std::min(n_half, s + stride);
            auto cur = cstarts[static_cast<size_t>(c)];
            for (u32 j = s; j < e; ++j) {
                offsets[j] = cur;
                cur = pt_add_std(cur, G);
            }
        }
    }
    auto tame_base = scalar_mul_u64(w_half, G);
    auto tame_pts = batch_add_const_p384_std(tame_base, offsets);

    std::vector<p384_ec_cpu::Pt384> init_pts(n_walkers);
    std::vector<u64> init_dist(n_walkers);
    std::vector<u32> init_meta(n_walkers, 0u);
    for (u32 i = 0; i < n_half; ++i) {
        init_pts[i] = tame_pts[i];
        init_dist[i] = w_half + static_cast<u64>(i);
        init_dist[n_half + i] = static_cast<u64>(i);
    }

    DevWalk12_1T w1t;
    DevWalk12_2T w2t;
    if (use_2t) w2t.alloc(n_walkers, true);
    else        w1t.alloc(n_walkers, true);
    DevRuntime rt;
    const u64 exp_chunk_dps = (static_cast<u64>(n_walkers) * static_cast<u64>(chunk_steps)) >> dp_bits;
    const u32 dp_cap = static_cast<u32>(std::max<u64>(262144ull, exp_chunk_dps * 4ull));
    rt.alloc(dp_cap, 1024u);

    std::mt19937_64 rng(key_seed);
    std::set<u64> used_keys;
    const u32 dp_mask = (1u << dp_bits) - 1u;

    std::printf("\n=== Kangaroo Group: %s (%d keys, %d-bit, %s, b%d m%d -> %u kangaroos, dp_bits=%u) ===\n",
                group_id.c_str(), n_keys, range_bits, grp.engine.c_str(), bdim, m_batch, n_walkers, dp_bits);

    for (int ki = 0; ki < n_keys; ++ki) {
        u64 secret_d = 0;
        do {
            u64 r = rng();
            if (range_bits == 64) secret_d = r | (1ull << 63);
            else secret_d = (r & ((1ull << range_bits) - 1ull)) | (1ull << (range_bits - 1));
        } while (used_keys.count(secret_d) > 0);
        used_keys.insert(secret_d);

        auto Q = scalar_mul_u64(secret_d, G);
        auto wild_pts = batch_add_const_p384_std(Q, offsets);
        for (u32 j = 0; j < n_half; ++j) init_pts[n_half + j] = wild_pts[j];

        if (use_2t) w2t.upload(init_pts, init_meta, &init_dist);
        else        w1t.upload(init_pts, init_meta, &init_dist);

        table.reset();
        u64 total_ops = 0;
        u64 total_dps = 0;
        u32 total_ovf = 0;
        bool solved = false;
        u64 rec_d = 0;
        auto t0 = std::chrono::steady_clock::now();

        for (u32 chunk = 0; chunk < 20000u && !solved; ++chunk) {
            rt.reset_counters();
            WalkParams wp{};
            wp.n_walkers = n_walkers;
            wp.k_mask = grp.jump_K - 1u;
            wp.dp_mask = dp_mask;
            wp.dp_cap = rt.dp_cap;
            wp.suspect_cap = rt.suspect_cap;
            wp.step_base = chunk * chunk_steps;
            wp.n_steps = chunk_steps;
            wp.brent_snap_period = 64u;
            wp.dp_bits_tag = dp_bits;
            wp.wild_start_id = n_half;
            wp.dp_buf = rt.d_dp;
            wp.suspect_buf = rt.d_suspect;
            wp.counters = rt.d_cnt;
            wp.m_batch = static_cast<u32>(m_batch);

            if (use_2t) launch_kang_2t<P384Solinas2T>(grid, bdim, w2t.d, dev_jump.view_2t(), wp);
            else        launch_kang_1t<P384Solinas1T>(grid, bdim, w1t.d, dev_jump.view_1t(), wp);
            WALK_CUDA_CHECK(cudaDeviceSynchronize());

            total_ops += static_cast<u64>(n_walkers) * static_cast<u64>(chunk_steps);
            auto cnt = rt.read_counters();
            total_dps += cnt.dp_emitted;
            total_ovf += cnt.dp_overflow;
            if (cnt.dp_overflow != 0u) {
                std::fprintf(stderr, "FATAL: Kangaroo DP ring-buffer overflow (%u)!\n", cnt.dp_overflow);
                std::exit(1);
            }

            auto dps = rt.download_dps(cnt.dp_emitted);
            for (const auto& dp : dps) {
                u64 td = 0, wd = 0;
                if (table.insert_or_collide(dp, td, wd)) {
                    u64 cand = td - wd;
                    if (range_bits < 64) cand &= ((1ull << range_bits) - 1ull);
                    auto check_q = scalar_mul_u64(cand, G);
                    if (!check_q.inf && check_q.x == Q.x && check_q.y == Q.y) {
                        rec_d = cand;
                        solved = true;
                        break;
                    }
                }
            }
        }

        double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double gits = static_cast<double>(total_ops) / (wall_s * 1e9);

        KangarooTrial tr{};
        tr.trial_idx = ki;
        tr.range_bits = range_bits;
        tr.range_start = 0ull;
        tr.secret_d = secret_d;
        tr.recovered_d = rec_d;
        tr.solved = solved && (rec_d == secret_d);
        tr.dp_bits = dp_bits;
        tr.dp_count = total_dps;
        tr.dp_overflow = total_ovf;
        tr.ops = total_ops;
        tr.wall_s = wall_s;
        tr.gits = gits;
        tr.g_x_hex = gx_hex;
        tr.g_y_hex = gy_hex;
        tr.q_x_hex = fe_to_hex(Q.x);
        tr.q_y_hex = fe_to_hex(Q.y);
        grp.trials.push_back(tr);

        if (ki < 5 || ki == n_keys - 1 || !tr.solved || (ki + 1) % 10 == 0) {
            std::printf("  [%2d/%2d] %s d=%s | ops=%.3e | %.2fs (%.3f G it/s) | DPs=%llu ovf=%u\n",
                        ki + 1, n_keys, tr.solved ? "SOLVED" : "FAIL  ",
                        u64_to_hex(rec_d).c_str(), static_cast<double>(total_ops),
                        wall_s, gits, static_cast<unsigned long long>(total_dps), total_ovf);
            std::fflush(stdout);
        }
        if (!tr.solved) {
            std::fprintf(stderr, "FATAL: P-384 Kangaroo failed on trial %d!\n", ki);
            std::exit(1);
        }
    }
    return grp;
}

// ============================================================================
// 2. Ed448 Goldilocks Kangaroo Group Runner (Birational Map + Native Edwards Verify!)
// ============================================================================

static KangarooGroup solve_group_ed448(
        const std::string& group_id, int range_bits, int n_keys,
        bool use_2t, int bdim, int m_batch, u32 dp_bits, u32 chunk_steps,
        int num_sms, u64 key_seed, HostDpTable& table) {
    using namespace p384_ec_cpu::ed448;
    KangarooGroup grp{};
    grp.group_id = group_id;
    grp.curve = "ed448";
    grp.engine = use_2t ? "ed448_2t_karatsuba" : "ed448_1t_karatsuba";
    grp.range_bits = range_bits;
    grp.dp_bits = dp_bits;
    grp.jump_K = 64u;

    const u32 grid = static_cast<u32>(num_sms);
    const int tpe = use_2t ? 2 : 1;
    const u32 n_walkers = grid * static_cast<u32>(bdim / tpe) * static_cast<u32>(m_batch);
    const u32 n_half = n_walkers / 2u;
    grp.n_walkers = n_walkers;

    const auto B_ed = generator_ed();
    const auto B_sw_pt = p384_cpu::ed448::ed448_to_sw(B_ed);
    const p384_ec_cpu::Pt448 G_sw{B_sw_pt.x, B_sw_pt.y, B_sw_pt.inf};

    const std::string gx_ed_hex = fe_to_hex(B_ed.x);
    const std::string gy_ed_hex = fe_to_hex(B_ed.y);
    const std::string gx_sw_hex = fe_to_hex(G_sw.x);
    const std::string gy_sw_hex = fe_to_hex(G_sw.y);

    auto jump_steps = build_vw_jump_sizes(grp.jump_K, n_walkers, range_bits, key_seed ^ 0xED44855ull);
    std::vector<p384_ec_cpu::Pt448> jump_pts(grp.jump_K);
    for (u32 i = 0; i < grp.jump_K; ++i) jump_pts[i] = scalar_mul_u64_sw(jump_steps[i], G_sw);
    DevJump14 dev_jump;
    dev_jump.upload(jump_pts, &jump_steps);

    const u64 w_half = (range_bits == 64) ? (1ull << 63) : (1ull << (range_bits - 1));
    std::vector<p384_ec_cpu::Pt448> offsets(n_half);
    offsets[0] = p384_ec_cpu::Pt448{{}, {}, true};
    {
        const u32 stride = 256u;
        u32 n_chunks = (n_half + stride - 1u) / stride;
        std::vector<p384_ec_cpu::Pt448> cstarts(n_chunks);
        auto big_g = scalar_mul_u64_sw(stride, G_sw);
        cstarts[0] = p384_ec_cpu::Pt448{{}, {}, true};
        for (u32 c = 1; c < n_chunks; ++c) cstarts[c] = pt_add_std(cstarts[c - 1], big_g);
        #pragma omp parallel for schedule(static)
        for (int c = 0; c < static_cast<int>(n_chunks); ++c) {
            u32 s = static_cast<u32>(c) * stride;
            u32 e = std::min(n_half, s + stride);
            auto cur = cstarts[static_cast<size_t>(c)];
            for (u32 j = s; j < e; ++j) {
                offsets[j] = cur;
                cur = pt_add_std(cur, G_sw);
            }
        }
    }
    auto tame_base = scalar_mul_u64_sw(w_half, G_sw);
    auto tame_pts = batch_add_const_ed448_sw(tame_base, offsets);

    std::vector<p384_ec_cpu::Pt448> init_pts(n_walkers);
    std::vector<u64> init_dist(n_walkers);
    std::vector<u32> init_meta(n_walkers, 0u);
    for (u32 i = 0; i < n_half; ++i) {
        init_pts[i] = tame_pts[i];
        init_dist[i] = w_half + static_cast<u64>(i);
        init_dist[n_half + i] = static_cast<u64>(i);
    }

    DevWalk14_1T w1t;
    DevWalk14_2T w2t;
    if (use_2t) w2t.alloc(n_walkers, true);
    else        w1t.alloc(n_walkers, true);
    DevRuntime rt;
    const u64 exp_chunk_dps = (static_cast<u64>(n_walkers) * static_cast<u64>(chunk_steps)) >> dp_bits;
    const u32 dp_cap = static_cast<u32>(std::max<u64>(262144ull, exp_chunk_dps * 4ull));
    rt.alloc(dp_cap, 1024u);

    std::mt19937_64 rng(key_seed);
    std::set<u64> used_keys;
    const u32 dp_mask = (1u << dp_bits) - 1u;

    std::printf("\n=== Kangaroo Group: %s (%d keys, %d-bit, %s, b%d m%d -> %u kangaroos, dp_bits=%u) ===\n",
                group_id.c_str(), n_keys, range_bits, grp.engine.c_str(), bdim, m_batch, n_walkers, dp_bits);

    for (int ki = 0; ki < n_keys; ++ki) {
        u64 secret_d = 0;
        do {
            u64 r = rng();
            if (range_bits == 64) secret_d = r | (1ull << 63);
            else secret_d = (r & ((1ull << range_bits) - 1ull)) | (1ull << (range_bits - 1));
        } while (used_keys.count(secret_d) > 0);
        used_keys.insert(secret_d);

        // Compute target Q_Ed directly on NATIVE Edwards448, then map one-time to SW!
        auto Q_ed = ed_scalar_mul_u64(secret_d, B_ed);
        auto Q_sw_pt = p384_cpu::ed448::ed448_to_sw(Q_ed);
        p384_ec_cpu::Pt448 Q_sw{Q_sw_pt.x, Q_sw_pt.y, Q_sw_pt.inf};

        auto wild_pts = batch_add_const_ed448_sw(Q_sw, offsets);
        for (u32 j = 0; j < n_half; ++j) init_pts[n_half + j] = wild_pts[j];

        if (use_2t) w2t.upload(init_pts, init_meta, &init_dist);
        else        w1t.upload(init_pts, init_meta, &init_dist);

        table.reset();
        u64 total_ops = 0;
        u64 total_dps = 0;
        u32 total_ovf = 0;
        bool solved = false;
        u64 rec_d = 0;
        auto t0 = std::chrono::steady_clock::now();

        for (u32 chunk = 0; chunk < 20000u && !solved; ++chunk) {
            rt.reset_counters();
            WalkParams wp{};
            wp.n_walkers = n_walkers;
            wp.k_mask = grp.jump_K - 1u;
            wp.dp_mask = dp_mask;
            wp.dp_cap = rt.dp_cap;
            wp.suspect_cap = rt.suspect_cap;
            wp.step_base = chunk * chunk_steps;
            wp.n_steps = chunk_steps;
            wp.brent_snap_period = 64u;
            wp.dp_bits_tag = dp_bits;
            wp.wild_start_id = n_half;
            wp.dp_buf = rt.d_dp;
            wp.suspect_buf = rt.d_suspect;
            wp.counters = rt.d_cnt;
            wp.m_batch = static_cast<u32>(m_batch);

            if (use_2t) launch_kang_2t<Ed448Kar2T>(grid, bdim, w2t.d, dev_jump.view_2t(), wp);
            else        launch_kang_1t<Ed448Kar1T>(grid, bdim, w1t.d, dev_jump.view_1t(), wp);
            WALK_CUDA_CHECK(cudaDeviceSynchronize());

            total_ops += static_cast<u64>(n_walkers) * static_cast<u64>(chunk_steps);
            auto cnt = rt.read_counters();
            total_dps += cnt.dp_emitted;
            total_ovf += cnt.dp_overflow;
            if (cnt.dp_overflow != 0u) {
                std::fprintf(stderr, "FATAL: Ed448 Kangaroo DP overflow (%u)!\n", cnt.dp_overflow);
                std::exit(1);
            }

            auto dps = rt.download_dps(cnt.dp_emitted);
            for (const auto& dp : dps) {
                u64 td = 0, wd = 0;
                if (table.insert_or_collide(dp, td, wd)) {
                    u64 cand = td - wd;
                    if (range_bits < 64) cand &= ((1ull << range_bits) - 1ull);
                    // Verify directly on NATIVE Edwards448: [cand]B_Ed == Q_Ed!
                    auto check_ed = ed_scalar_mul_u64(cand, B_ed);
                    if (check_ed.x == Q_ed.x && check_ed.y == Q_ed.y) {
                        rec_d = cand;
                        solved = true;
                        break;
                    }
                }
            }
        }

        double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double gits = static_cast<double>(total_ops) / (wall_s * 1e9);

        KangarooTrial tr{};
        tr.trial_idx = ki;
        tr.range_bits = range_bits;
        tr.range_start = 0ull;
        tr.secret_d = secret_d;
        tr.recovered_d = rec_d;
        tr.solved = solved && (rec_d == secret_d);
        tr.dp_bits = dp_bits;
        tr.dp_count = total_dps;
        tr.dp_overflow = total_ovf;
        tr.ops = total_ops;
        tr.wall_s = wall_s;
        tr.gits = gits;
        tr.g_x_hex = gx_ed_hex;
        tr.g_y_hex = gy_ed_hex;
        tr.q_x_hex = fe_to_hex(Q_ed.x);
        tr.q_y_hex = fe_to_hex(Q_ed.y);
        tr.sw_g_x_hex = gx_sw_hex;
        tr.sw_g_y_hex = gy_sw_hex;
        tr.sw_q_x_hex = fe_to_hex(Q_sw.x);
        tr.sw_q_y_hex = fe_to_hex(Q_sw.y);
        grp.trials.push_back(tr);

        if (n_keys <= 10 || ki < 5 || ki == n_keys - 1 || !tr.solved || (ki + 1) % 5 == 0) {
            std::printf("  [%2d/%2d] %s d=%s (native [d]B_Ed==Q_Ed!) | ops=%.3e | %.2fs (%.3f G it/s) | DPs=%llu ovf=%u\n",
                        ki + 1, n_keys, tr.solved ? "SOLVED" : "FAIL  ",
                        u64_to_hex(rec_d).c_str(), static_cast<double>(total_ops),
                        wall_s, gits, static_cast<unsigned long long>(total_dps), total_ovf);
            std::fflush(stdout);
        }
        if (!tr.solved) {
            std::fprintf(stderr, "FATAL: Ed448 Kangaroo failed on trial %d!\n", ki);
            std::exit(1);
        }
    }
    return grp;
}

// ============================================================================
// 3. BLS12-381 G1 Kangaroo Group Runner (64-bit, Montgomery GPU + Std Verify)
// ============================================================================

static KangarooGroup solve_group_bls381(
        const std::string& group_id, int range_bits, int n_keys,
        bool use_2t, int bdim, int m_batch, u32 dp_bits, u32 chunk_steps,
        int num_sms, u64 key_seed, HostDpTable& table) {
    using namespace p384_ec_cpu::bls381;
    KangarooGroup grp{};
    grp.group_id = group_id;
    grp.curve = "bls12_381";
    grp.engine = use_2t ? "bls381_2t_cios_w4" : "bls381_1t_cios_w4";
    grp.range_bits = range_bits;
    grp.dp_bits = dp_bits;
    grp.jump_K = 64u;

    const u32 grid = static_cast<u32>(num_sms);
    const int tpe = use_2t ? 2 : 1;
    const u32 n_walkers = grid * static_cast<u32>(bdim / tpe) * static_cast<u32>(m_batch);
    const u32 n_half = n_walkers / 2u;
    grp.n_walkers = n_walkers;

    const auto G_std = generator();
    const auto G_mont = to_mont_pt(G_std);
    const std::string gx_hex = fe_to_hex(G_std.x);
    const std::string gy_hex = fe_to_hex(G_std.y);

    auto jump_steps = build_vw_jump_sizes(grp.jump_K, n_walkers, range_bits, key_seed ^ 0xB1538155ull);
    std::vector<p384_ec_cpu::Pt384> jump_pts(grp.jump_K);
    for (u32 i = 0; i < grp.jump_K; ++i) jump_pts[i] = to_mont_pt(scalar_mul_u64_std(jump_steps[i], G_std));
    DevJump12 dev_jump;
    dev_jump.upload(jump_pts, &jump_steps);

    const u64 w_half = (range_bits == 64) ? (1ull << 63) : (1ull << (range_bits - 1));
    std::vector<p384_ec_cpu::Pt384> offsets(n_half);
    offsets[0] = p384_ec_cpu::Pt384{{}, {}, true};
    {
        const u32 stride = 256u;
        u32 n_chunks = (n_half + stride - 1u) / stride;
        std::vector<p384_ec_cpu::Pt384> cstarts(n_chunks);
        auto big_g = to_mont_pt(scalar_mul_u64_std(stride, G_std));
        cstarts[0] = p384_ec_cpu::Pt384{{}, {}, true};
        for (u32 c = 1; c < n_chunks; ++c) cstarts[c] = pt_add_mont(cstarts[c - 1], big_g);
        #pragma omp parallel for schedule(static)
        for (int c = 0; c < static_cast<int>(n_chunks); ++c) {
            u32 s = static_cast<u32>(c) * stride;
            u32 e = std::min(n_half, s + stride);
            auto cur = cstarts[static_cast<size_t>(c)];
            for (u32 j = s; j < e; ++j) {
                offsets[j] = cur;
                cur = pt_add_mont(cur, G_mont);
            }
        }
    }
    auto tame_base = to_mont_pt(scalar_mul_u64_std(w_half, G_std));
    auto tame_pts = batch_add_const_bls381_mont(tame_base, offsets);

    std::vector<p384_ec_cpu::Pt384> init_pts(n_walkers);
    std::vector<u64> init_dist(n_walkers);
    std::vector<u32> init_meta(n_walkers, 0u);
    for (u32 i = 0; i < n_half; ++i) {
        init_pts[i] = tame_pts[i];
        init_dist[i] = w_half + static_cast<u64>(i);
        init_dist[n_half + i] = static_cast<u64>(i);
    }

    DevWalk12_1T w1t;
    DevWalk12_2T w2t;
    if (use_2t) w2t.alloc(n_walkers, true);
    else        w1t.alloc(n_walkers, true);
    DevRuntime rt;
    const u64 exp_chunk_dps = (static_cast<u64>(n_walkers) * static_cast<u64>(chunk_steps)) >> dp_bits;
    const u32 dp_cap = static_cast<u32>(std::max<u64>(262144ull, exp_chunk_dps * 4ull));
    rt.alloc(dp_cap, 1024u);

    std::mt19937_64 rng(key_seed);
    std::set<u64> used_keys;
    const u32 dp_mask = (1u << dp_bits) - 1u;

    std::printf("\n=== Kangaroo Group: %s (%d keys, %d-bit, %s, b%d m%d -> %u kangaroos, dp_bits=%u) ===\n",
                group_id.c_str(), n_keys, range_bits, grp.engine.c_str(), bdim, m_batch, n_walkers, dp_bits);

    for (int ki = 0; ki < n_keys; ++ki) {
        u64 secret_d = 0;
        do {
            u64 r = rng();
            if (range_bits == 64) secret_d = r | (1ull << 63);
            else secret_d = (r & ((1ull << range_bits) - 1ull)) | (1ull << (range_bits - 1));
        } while (used_keys.count(secret_d) > 0);
        used_keys.insert(secret_d);

        auto Q_std = scalar_mul_u64_std(secret_d, G_std);
        auto Q_mont = to_mont_pt(Q_std);
        auto wild_pts = batch_add_const_bls381_mont(Q_mont, offsets);
        for (u32 j = 0; j < n_half; ++j) init_pts[n_half + j] = wild_pts[j];

        if (use_2t) w2t.upload(init_pts, init_meta, &init_dist);
        else        w1t.upload(init_pts, init_meta, &init_dist);

        table.reset();
        u64 total_ops = 0;
        u64 total_dps = 0;
        u32 total_ovf = 0;
        bool solved = false;
        u64 rec_d = 0;
        auto t0 = std::chrono::steady_clock::now();

        for (u32 chunk = 0; chunk < 20000u && !solved; ++chunk) {
            rt.reset_counters();
            WalkParams wp{};
            wp.n_walkers = n_walkers;
            wp.k_mask = grp.jump_K - 1u;
            wp.dp_mask = dp_mask;
            wp.dp_cap = rt.dp_cap;
            wp.suspect_cap = rt.suspect_cap;
            wp.step_base = chunk * chunk_steps;
            wp.n_steps = chunk_steps;
            wp.brent_snap_period = 64u;
            wp.dp_bits_tag = dp_bits;
            wp.wild_start_id = n_half;
            wp.dp_buf = rt.d_dp;
            wp.suspect_buf = rt.d_suspect;
            wp.counters = rt.d_cnt;
            wp.m_batch = static_cast<u32>(m_batch);

            if (use_2t) launch_kang_2t<Bls381Cios2T>(grid, bdim, w2t.d, dev_jump.view_2t(), wp);
            else        launch_kang_1t<Bls381Cios1T>(grid, bdim, w1t.d, dev_jump.view_1t(), wp);
            WALK_CUDA_CHECK(cudaDeviceSynchronize());

            total_ops += static_cast<u64>(n_walkers) * static_cast<u64>(chunk_steps);
            auto cnt = rt.read_counters();
            total_dps += cnt.dp_emitted;
            total_ovf += cnt.dp_overflow;
            if (cnt.dp_overflow != 0u) {
                std::fprintf(stderr, "FATAL: BLS12-381 Kangaroo DP overflow (%u)!\n", cnt.dp_overflow);
                std::exit(1);
            }

            auto dps = rt.download_dps(cnt.dp_emitted);
            for (const auto& dp : dps) {
                u64 td = 0, wd = 0;
                if (table.insert_or_collide(dp, td, wd)) {
                    u64 cand = td - wd;
                    if (range_bits < 64) cand &= ((1ull << range_bits) - 1ull);
                    auto check_q = scalar_mul_u64_std(cand, G_std);
                    if (!check_q.inf && check_q.x == Q_std.x && check_q.y == Q_std.y) {
                        rec_d = cand;
                        solved = true;
                        break;
                    }
                }
            }
        }

        double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double gits = static_cast<double>(total_ops) / (wall_s * 1e9);

        KangarooTrial tr{};
        tr.trial_idx = ki;
        tr.range_bits = range_bits;
        tr.range_start = 0ull;
        tr.secret_d = secret_d;
        tr.recovered_d = rec_d;
        tr.solved = solved && (rec_d == secret_d);
        tr.dp_bits = dp_bits;
        tr.dp_count = total_dps;
        tr.dp_overflow = total_ovf;
        tr.ops = total_ops;
        tr.wall_s = wall_s;
        tr.gits = gits;
        tr.g_x_hex = gx_hex;
        tr.g_y_hex = gy_hex;
        tr.q_x_hex = fe_to_hex(Q_std.x);
        tr.q_y_hex = fe_to_hex(Q_std.y);
        grp.trials.push_back(tr);

        if (n_keys <= 10 || ki < 5 || ki == n_keys - 1 || !tr.solved || (ki + 1) % 5 == 0) {
            std::printf("  [%2d/%2d] %s d=%s | ops=%.3e | %.2fs (%.3f G it/s) | DPs=%llu ovf=%u\n",
                        ki + 1, n_keys, tr.solved ? "SOLVED" : "FAIL  ",
                        u64_to_hex(rec_d).c_str(), static_cast<double>(total_ops),
                        wall_s, gits, static_cast<unsigned long long>(total_dps), total_ovf);
            std::fflush(stdout);
        }
        if (!tr.solved) {
            std::fprintf(stderr, "FATAL: BLS12-381 Kangaroo failed on trial %d!\n", ki);
            std::exit(1);
        }
    }
    return grp;
}

// ============================================================================
// Main CLI Entrypoint
// ============================================================================

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string out_json;
    bool quick_self_test = false;
    bool p384_2t = false, ed448_2t = false, bls_2t = false;
    int p384_bdim = 512, ed448_bdim = 256, bls_bdim = 256;
    int n_p384_56 = 50, n_p384_64 = 5;
    int n_ed448_56 = 50, n_ed448_64 = 5;
    int n_bls_56 = 50, n_bls_64 = 5;
    u64 seed_offset = 0ull;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_json = argv[++i];
        else if (std::strcmp(argv[i], "--quick-self-test") == 0) quick_self_test = true;
        else if (std::strcmp(argv[i], "--p384-2t") == 0) { p384_2t = true; p384_bdim = 512; }
        else if (std::strcmp(argv[i], "--ed448-2t") == 0) { ed448_2t = true; ed448_bdim = 384; }
        else if (std::strcmp(argv[i], "--bls-2t") == 0) { bls_2t = true; bls_bdim = 512; }
        else if (std::strcmp(argv[i], "--p384-bdim") == 0 && i + 1 < argc) p384_bdim = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--ed448-bdim") == 0 && i + 1 < argc) ed448_bdim = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--bls-bdim") == 0 && i + 1 < argc) bls_bdim = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--p384-56") == 0 && i + 1 < argc) n_p384_56 = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--p384-64") == 0 && i + 1 < argc) n_p384_64 = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--ed448-56") == 0 && i + 1 < argc) n_ed448_56 = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--ed448-64") == 0 && i + 1 < argc) n_ed448_64 = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--bls-56") == 0 && i + 1 < argc) n_bls_56 = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--bls-64") == 0 && i + 1 < argc) n_bls_64 = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--seed-offset") == 0 && i + 1 < argc) seed_offset = static_cast<u64>(std::strtoull(argv[++i], nullptr, 0));
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", argv[i]);
            return 2;
        }
    }

    int dev_count = 0;
    WALK_CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (dev_count <= 0) { std::fprintf(stderr, "No CUDA GPU found.\n"); return 1; }
    cudaDeviceProp prop{};
    WALK_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int num_sms = prop.multiProcessorCount;
    int runtime_ver = 0, driver_ver = 0;
    WALK_CUDA_CHECK(cudaRuntimeGetVersion(&runtime_ver));
    WALK_CUDA_CHECK(cudaDriverGetVersion(&driver_ver));

    std::printf("Kangaroo GPU: %s (sm_%d%d, %d SMs, L2=%.1f MiB)\n",
                prop.name, prop.major, prop.minor, num_sms, prop.l2CacheSize / (1024.0 * 1024.0));

    HostDpTable table(23u); // 8,388,608 slots = 256 MiB -> plenty of headroom for 64-bit solves

    std::vector<KangarooGroup> groups;
    if (quick_self_test) {
        groups.push_back(solve_group_p384("nist_p384_44bit_selftest", 44, 1, p384_2t, 256, 2, 6u, 32u, num_sms, 0x1111ull, table));
        groups.push_back(solve_group_ed448("ed448_44bit_selftest",    44, 1, ed448_2t, 256, 2, 6u, 32u, num_sms, 0x2222ull, table));
        groups.push_back(solve_group_bls381("bls381_44bit_selftest",  44, 1, bls_2t, 256, 2, 6u, 32u, num_sms, 0x3333ull, table));
        std::printf("\n[KANGAROO QUICK SELF-TEST] ALL 3 CURVES PASSED!\n");
        return 0;
    }

    // Full H5 3-curve bounded-interval Kangaroo campaign (3 x 55 = 165 keys; 0 skips group cleanly):
    //   50 x 56-bit + 5 x 64-bit on each of NIST P-384, Ed448 (native Edwards), and BLS12-381 G1
    int m_p384_56  = p384_2t  ? 6  : 3;  // 125,952 kangaroos on 82 SM -> 12.0% DP tail at dp_bits=9
    int m_p384_64  = p384_2t  ? 10 : 6;  // ~210k-252k kangaroos -> high M_eff (48) & L2-resident
    int m_ed448_56 = ed448_2t ? 8  : 6;  // 125,952 kangaroos on 82 SM -> 12.0% DP tail at dp_bits=9, M_eff=24
    int m_ed448_64 = ed448_2t ? 10 : 8;  // ~168k kangaroos -> 16% DP tail, M_eff=32
    int m_bls_56   = bls_2t   ? 6  : 6;  // 125,952 kangaroos on 82 SM -> 12.0% DP tail at dp_bits=9, M_eff=24
    int m_bls_64   = bls_2t   ? 10 : 8;  // ~168k kangaroos -> 16% DP tail, M_eff=32

    if (n_p384_56 > 0)
        groups.push_back(solve_group_p384("nist_p384_56bit",  56, n_p384_56,  p384_2t,  p384_bdim,  m_p384_56,  9u,  128u, num_sms, 2026121501ull + seed_offset, table));
    if (n_p384_64 > 0)
        groups.push_back(solve_group_p384("nist_p384_64bit",  64, n_p384_64,  p384_2t,  p384_bdim,  m_p384_64,  13u, 256u, num_sms, 2026121502ull + seed_offset, table));
    if (n_ed448_56 > 0)
        groups.push_back(solve_group_ed448("ed448_56bit",     56, n_ed448_56, ed448_2t, ed448_bdim, m_ed448_56, 9u,  128u, num_sms, 2026121505ull + seed_offset, table));
    if (n_ed448_64 > 0)
        groups.push_back(solve_group_ed448("ed448_64bit",     64, n_ed448_64, ed448_2t, ed448_bdim, m_ed448_64, 13u, 256u, num_sms, 2026121503ull + seed_offset, table));
    if (n_bls_56 > 0)
        groups.push_back(solve_group_bls381("bls12_381_56bit", 56, n_bls_56,  bls_2t,   bls_bdim,   m_bls_56,   9u,  128u, num_sms, 2026121506ull + seed_offset, table));
    if (n_bls_64 > 0)
        groups.push_back(solve_group_bls381("bls12_381_64bit", 64, n_bls_64,  bls_2t,   bls_bdim,   m_bls_64,   13u, 256u, num_sms, 2026121504ull + seed_offset, table));

    if (!out_json.empty()) {
        std::ostringstream oss;
        oss << std::fixed;
        oss << "{\n";
        oss << "  \"schema_version\": \"phase2_kangaroo_v1\",\n";
        if (seed_offset != 0ull) {
            oss << "  \"seed_offset\": " << seed_offset << ",\n";
        }
        oss << "  \"gpu\": {\n";
        oss << "    \"name\": \"" << json_escape(prop.name) << "\",\n";
        oss << "    \"compute_capability\": \"sm_" << prop.major << prop.minor << "\",\n";
        oss << "    \"multiprocessors\": " << num_sms << ",\n";
        oss << "    \"cuda_runtime_version\": " << runtime_ver << ",\n";
        oss << "    \"cuda_driver_version\": " << driver_ver << "\n";
        oss << "  },\n";
        oss << "  \"groups\": [\n";
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            const auto& g = groups[gi];
            double sum_ops = 0.0, sum_wall = 0.0;
            u64 sum_ovf = 0;
            int solved_cnt = 0;
            for (const auto& t : g.trials) {
                sum_ops += static_cast<double>(t.ops);
                sum_wall += t.wall_s;
                sum_ovf += t.dp_overflow;
                if (t.solved) ++solved_cnt;
            }
            double mean_ops = g.trials.empty() ? 0.0 : (sum_ops / g.trials.size());
            double exp_2sqrtw = 2.0 * std::ldexp(1.0, g.range_bits / 2);

            oss << "    {\n";
            oss << "      \"group_id\": \"" << g.group_id << "\",\n";
            oss << "      \"curve\": \"" << g.curve << "\",\n";
            oss << "      \"engine\": \"" << g.engine << "\",\n";
            oss << "      \"range_bits\": " << g.range_bits << ",\n";
            oss << "      \"n_walkers\": " << g.n_walkers << ",\n";
            oss << "      \"dp_bits\": " << g.dp_bits << ",\n";
            oss << "      \"jump_K\": " << g.jump_K << ",\n";
            oss << "      \"solved_count\": " << solved_cnt << ",\n";
            oss << "      \"total_trials\": " << g.trials.size() << ",\n";
            oss << "      \"total_dp_overflow\": " << sum_ovf << ",\n";
            oss << "      \"mean_ops\": " << std::setprecision(1) << mean_ops << ",\n";
            oss << "      \"ratio_to_2sqrtW\": " << std::setprecision(4) << (mean_ops / exp_2sqrtw) << ",\n";
            oss << "      \"total_wall_s\": " << std::setprecision(3) << sum_wall << ",\n";
            oss << "      \"trials\": [\n";
            for (size_t ti = 0; ti < g.trials.size(); ++ti) {
                const auto& t = g.trials[ti];
                oss << "        {\n";
                oss << "          \"trial_idx\": " << t.trial_idx << ",\n";
                oss << "          \"solved\": " << (t.solved ? "true" : "false") << ",\n";
                oss << "          \"range_bits\": " << t.range_bits << ",\n";
                oss << "          \"range_start_hex\": \"" << u64_to_hex(t.range_start) << "\",\n";
                oss << "          \"d_hex\": \"" << u64_to_hex(t.recovered_d) << "\",\n";
                oss << "          \"g_x_hex\": \"" << t.g_x_hex << "\",\n";
                oss << "          \"g_y_hex\": \"" << t.g_y_hex << "\",\n";
                oss << "          \"q_x_hex\": \"" << t.q_x_hex << "\",\n";
                oss << "          \"q_y_hex\": \"" << t.q_y_hex << "\",\n";
                if (!t.sw_g_x_hex.empty()) {
                    oss << "          \"sw_g_x_hex\": \"" << t.sw_g_x_hex << "\",\n";
                    oss << "          \"sw_g_y_hex\": \"" << t.sw_g_y_hex << "\",\n";
                    oss << "          \"sw_q_x_hex\": \"" << t.sw_q_x_hex << "\",\n";
                    oss << "          \"sw_q_y_hex\": \"" << t.sw_q_y_hex << "\",\n";
                }
                oss << "          \"dp_bits\": " << t.dp_bits << ",\n";
                oss << "          \"dp_count\": " << t.dp_count << ",\n";
                oss << "          \"dp_overflow\": " << t.dp_overflow << ",\n";
                oss << "          \"ops\": " << t.ops << ",\n";
                oss << "          \"wall_s\": " << std::setprecision(4) << t.wall_s << ",\n";
                oss << "          \"gits\": " << std::setprecision(5) << t.gits << "\n";
                oss << "        }" << (ti + 1 < g.trials.size() ? "," : "") << "\n";
            }
            oss << "      ]\n";
            oss << "    }" << (gi + 1 < groups.size() ? "," : "") << "\n";
        }
        oss << "  ]\n";
        oss << "}\n";
        std::ofstream ofs(out_json, std::ios::binary);
        ofs << oss.str();
        std::printf("\nSaved Kangaroo JSON archive to: %s\n", out_json.c_str());
    }
    return 0;
}
