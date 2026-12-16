// Reproducible Free-Module Escape-Kick Re-Entry Simulator for Paper #3
// (`p384-ed448-subwarp-rho`, NIST P-384 / Ed448 Z/2 vs. BLS12-381 G1 Z/6).
//
// Faithfully reproduces the exact walk, deferred 2/3-cycle escape, 2-hit 22-bit
// Brent filter (chunk_steps=32, brent_period=16), and `k_confirm_cycles` escape
// kick `R[(raw0 + 13 + esc_cnt) & k_mask]` (clearing `META_ESC_BIT = 0`) from
// `src/kernels/walk_384_448.cuh` (lines 946-994, 1455-1525) over the free
// Z-module (Z/2) and Eisenstein Z[omega]-module (Z/6), comparing:
//   1. `automaton_baseline_random_kick`: non-table fresh-generator escape kick
//      (outside span of {R_0..R_{K-1}}, zero algebraic 0-hop/1-hop re-entry;
//      isolates the continuous-walk -1/(|A|*K) 1-step Markov exclusion).
//   2. `automaton_deterministic_kick_r13`: exact GPU `k_confirm_cycles` rule
//      adding R[(raw0 + 13 + esc_cnt) & k_mask] with `esc_in = 0`, measuring
//      both 0-hop direct re-entry (~1/(|A|*(K-1))) and 1-hop bounce-back
//      (~1/(|A|*K) + 1/(4*|A|*(K-1))) onto the just-escaped 4-cycle.
//
// Compile (zero warnings):
//   g++ -std=c++20 -O3 -Wall -Wextra -Werror -fopenmp
//       src/cpu_baseline/sim_escape_kick.cpp -o /var/tmp/sim_escape_kick
//
// Usage:
//   /var/tmp/sim_escape_kick [--seed 20261216] [--n-walkers 1500000]
//       [--steps 3008] [--out results/phase3_escape_kick_sim.json]
//   /var/tmp/sim_escape_kick --self-test

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using u32 = uint32_t;
using u64 = uint64_t;

constexpr u32 CHUNK_STEPS  = 32u;
constexpr u32 BRENT_PERIOD = 16u;
constexpr u32 MAX_CONFIRM  = 32u;
constexpr u32 BRENT_MASK22 = 0x003FFFFFu;
constexpr u32 ESC_CNT_MASK = 0x1Fu;

inline u64 splitmix64(u64 x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Orbit key in the free Z-module (Z/2: b0=b1=0) or Z[omega]-module (Z/6),
// represented via an exact homomorphism into (Z / 2^64 Z)^4 (128-bit per
// component; collision probability across a 3,008-step trajectory < 10^-31).
struct OrbitKey {
    u64 a0 = 0;
    u64 a1 = 0;
    u64 b0 = 0;
    u64 b1 = 0;

    bool operator==(const OrbitKey& o) const {
        return a0 == o.a0 && a1 == o.a1 && b0 == o.b0 && b1 == o.b1;
    }
};

struct ZTag {
    u64 z0 = 0;
    u64 z1 = 0;
};

struct OracleOut {
    u32 tau = 0;      // canonical orbit unit in {0..|A|-1}
    u32 raw_idx = 0;  // raw jump index in {0..K-1}
    u32 h22 = 0;      // 22-bit Brent tortoise hash
};

template <int GROUP_ORDER>
inline OracleOut eval_oracle(u64 w_salt, const OrbitKey& st, u32 k_mask) {
    u64 s = w_salt ^ st.a0;
    s = splitmix64(s ^ st.a1);
    if constexpr (GROUP_ORDER == 6) {
        s = splitmix64(s ^ st.b0);
        s = splitmix64(s ^ st.b1);
    }
    u64 h1 = splitmix64(s ^ 0xA0761D6478BD642Full);
    u64 h2 = splitmix64(s ^ 0xE7037ED1A0B428DBull);

    OracleOut out{};
    if constexpr (GROUP_ORDER == 2) {
        out.tau = static_cast<u32>(h1 & 1ull);
    } else {
        out.tau = static_cast<u32>((static_cast<unsigned __int128>(h1) * 6u) >> 64);
    }
    out.raw_idx = static_cast<u32>(h2 & k_mask);
    out.h22 = static_cast<u32>((h2 >> 24) & BRENT_MASK22);
    return out;
}

template <int GROUP_ORDER>
inline OrbitKey add_jump_orbit(const OrbitKey& st, u32 tau, const ZTag& z) {
    OrbitKey nxt = st;
    if constexpr (GROUP_ORDER == 2) {
        if (tau == 0u) {
            nxt.a0 += z.z0;
            nxt.a1 += z.z1;
        } else {
            nxt.a0 -= z.z0;
            nxt.a1 -= z.z1;
        }
    } else {
        switch (tau) {
            case 0u: // inv = +1
                nxt.a0 += z.z0; nxt.a1 += z.z1;
                break;
            case 1u: // inv = -1
                nxt.a0 -= z.z0; nxt.a1 -= z.z1;
                break;
            case 2u: // inv = +w^2 = -1 - w
                nxt.a0 -= z.z0; nxt.a1 -= z.z1;
                nxt.b0 -= z.z0; nxt.b1 -= z.z1;
                break;
            case 3u: // inv = -w^2 = +1 + w
                nxt.a0 += z.z0; nxt.a1 += z.z1;
                nxt.b0 += z.z0; nxt.b1 += z.z1;
                break;
            case 4u: // inv = +w
                nxt.b0 += z.z0; nxt.b1 += z.z1;
                break;
            default: // case 5u: inv = -w
                nxt.b0 -= z.z0; nxt.b1 -= z.z1;
                break;
        }
    }
    return nxt;
}

enum class KickMode : int {
    BASELINE_RANDOM_NON_TABLE = 0,
    DETERMINISTIC_KICK_R13    = 1
};

struct SimResult {
    int group_order = 2;
    u32 K = 64;
    u32 n_walkers = 0;
    u32 T = 3008;
    u64 total_steps = 0;
    u64 escape_count = 0;
    u64 brent_suspects = 0;
    u64 brent_fp = 0;
    u64 len2 = 0;
    u64 len3 = 0;
    u64 len4 = 0;
    u64 len_gt4 = 0;
    u64 kicks_len4_total = 0;
    u64 kicks_len4_nonfinal = 0;
    u64 direct_reentry_total = 0;
    u64 direct_reentry_nonfinal = 0;
    u64 bounceback_1hop_nonfinal = 0;
};

static double p4_obs_theory(int group_order, u32 K, u32 T) {
    const double k = static_cast<double>(K);
    const double g = static_cast<double>(group_order);
    const double p_e1 = (g - 1.0) / (g * k);
    const double p_e0 = (group_order == 2)
        ? ((2.0 * k + 2.0) / (8.0 * k * k * k))
        : ((6.0 * k + 14.0) / (216.0 * k * k * k));
    const double p_e1_c = (group_order == 2)
        ? (2.0 / (8.0 * k * k * k))
        : (10.0 / (216.0 * k * k * k));
    const double p_stat = (1.0 - p_e1) * p_e0 + p_e1 * p_e1_c;
    return (p_stat / (1.0 + 30.5 * p_stat)) * (static_cast<double>(T - 15u) / static_cast<double>(T));
}

template <int GROUP_ORDER, KickMode KICK_MODE>
static SimResult run_sim_config(u64 base_seed, u32 K, u32 n_walkers, u32 T) {
    const u32 k_mask = K - 1u;
    std::vector<ZTag> ztab(K);
    for (u32 j = 0; j < K; ++j) {
        u64 s0 = base_seed ^ (static_cast<u64>(GROUP_ORDER) << 56) ^ (static_cast<u64>(K) << 32) ^ (static_cast<u64>(j) * 2u + 1u);
        u64 s1 = s0 ^ 0xD1B54A32D192ED03ull;
        ztab[j] = ZTag{splitmix64(s0), splitmix64(s1)};
    }

    const u32 n_chunks = T / CHUNK_STEPS;
    u64 g_esc = 0, g_susp = 0, g_fp = 0;
    u64 g_l2 = 0, g_l3 = 0, g_l4 = 0, g_lgt4 = 0;
    u64 g_k4_tot = 0, g_k4_nf = 0, g_re_tot = 0, g_re_nf = 0, g_bb1_nf = 0;

    #pragma omp parallel reduction(+:g_esc,g_susp,g_fp,g_l2,g_l3,g_l4,g_lgt4,g_k4_tot,g_k4_nf,g_re_tot,g_re_nf,g_bb1_nf)
    {
        #pragma omp for schedule(static)
        for (u32 w = 0; w < n_walkers; ++w) {
            const u64 w_salt = splitmix64(
                base_seed ^ (static_cast<u64>(GROUP_ORDER) * 0x517CC1B727220A95ull)
                          ^ (static_cast<u64>(K) * 0x2545F4914F6CDD1Dull)
                          ^ (static_cast<u64>(w) + 1ull));
            OrbitKey st{};
            OracleOut cur = eval_oracle<GROUP_ORDER>(w_salt, st, k_mask);

            u32 esc_in = 0u;
            u32 esc_cnt = 0u;
            u32 brent_snap = 0u;
            u32 suspect_bit = 0u;
            u32 queued_bit = 0u;
            u64 fresh_kick_seq = 0ull;

            OrbitKey prev_cyc[4];
            u32 check_1hop = 0u;

            u32 step_num = 0u;
            for (u32 ch = 0; ch < n_chunks; ++ch) {
                for (u32 si = 0; si < CHUNK_STEPS; ++si) {
                    ++step_num;
                    const u32 s = (cur.raw_idx + esc_in) & k_mask;
                    const OrbitKey nxt = add_jump_orbit<GROUP_ORDER>(st, cur.tau, ztab[s]);
                    const OracleOut nxt_o = eval_oracle<GROUP_ORDER>(w_salt, nxt, k_mask);

                    if (check_1hop) {
                        check_1hop = 0u;
                        if (nxt == prev_cyc[0] || nxt == prev_cyc[1] ||
                            nxt == prev_cyc[2] || nxt == prev_cyc[3]) {
                            ++g_bb1_nf;
                        }
                    }

                    const bool sig_nonid = (nxt_o.tau != cur.tau);
                    u32 next_esc = 0u;
                    if (sig_nonid && (nxt_o.raw_idx == s)) {
                        next_esc = 1u;
                        esc_cnt = (esc_cnt + 1u) & ESC_CNT_MASK;
                        ++g_esc;
                    }

                    // Exact Brent 2-hit filter mirroring src/kernels/walk_384_448.cuh:971-988
                    if ((step_num & (BRENT_PERIOD - 1u)) == 1u) {
                        brent_snap = nxt_o.h22;
                    } else if (nxt_o.h22 == brent_snap) {
                        if (!suspect_bit) {
                            suspect_bit = 1u;
                        } else if (!queued_bit) {
                            queued_bit = 1u;
                            ++g_susp;
                        }
                    }

                    st = nxt;
                    cur = nxt_o;
                    esc_in = next_esc;
                }

                // Exact chunk-end `k_confirm_cycles` mirroring walk_384_448.cuh:1455-1525
                if (queued_bit) {
                    const OrbitKey st0 = st;
                    const OracleOut o0 = cur;
                    const u32 esc0 = esc_in;

                    OrbitKey cx = st0;
                    OracleOut co = o0;
                    u32 ce = esc0;
                    OrbitKey cyc_pts[4];
                    u32 found_len = 0u;

                    for (u32 L = 1u; L <= MAX_CONFIRM; ++L) {
                        if (L <= 4u) cyc_pts[L - 1u] = cx;
                        const u32 cs = (co.raw_idx + ce) & k_mask;
                        const OrbitKey cnxt = add_jump_orbit<GROUP_ORDER>(cx, co.tau, ztab[cs]);
                        const OracleOut cnxt_o = eval_oracle<GROUP_ORDER>(w_salt, cnxt, k_mask);
                        const bool csig = (cnxt_o.tau != co.tau);
                        ce = (csig && (cnxt_o.raw_idx == cs)) ? 1u : 0u;
                        cx = cnxt;
                        co = cnxt_o;
                        if (ce == esc0 && cx == st0) {
                            found_len = L;
                            break;
                        }
                    }

                    if (found_len != 0u) {
                        if (found_len == 2u)      ++g_l2;
                        else if (found_len == 3u) ++g_l3;
                        else if (found_len == 4u) ++g_l4;
                        else                      ++g_lgt4;

                        OrbitKey kicked{};
                        if constexpr (KICK_MODE == KickMode::DETERMINISTIC_KICK_R13) {
                            const u32 kick_s = (o0.raw_idx + 13u + esc_cnt) & k_mask;
                            kicked = add_jump_orbit<GROUP_ORDER>(st0, o0.tau, ztab[kick_s]);
                        } else {
                            ++fresh_kick_seq;
                            const u64 ks = splitmix64(w_salt ^ (fresh_kick_seq * 0x9E3779B97F4A7C15ull) ^ 0x6A09E667F3BCC908ull);
                            ZTag zfresh{splitmix64(ks ^ 1ull), splitmix64(ks ^ 2ull)};
                            kicked = add_jump_orbit<GROUP_ORDER>(st0, o0.tau, zfresh);
                        }

                        if (found_len == 4u) {
                            const bool is_nonfinal = (ch + 1u < n_chunks);
                            ++g_k4_tot;
                            if (is_nonfinal) ++g_k4_nf;
                            const bool reentered =
                                (kicked == cyc_pts[0]) || (kicked == cyc_pts[1]) ||
                                (kicked == cyc_pts[2]) || (kicked == cyc_pts[3]);
                            if (reentered) {
                                ++g_re_tot;
                                if (is_nonfinal) ++g_re_nf;
                            } else if (is_nonfinal) {
                                for (int k = 0; k < 4; ++k) prev_cyc[k] = cyc_pts[k];
                                check_1hop = 1u;
                            }
                        }

                        st = kicked;
                        cur = eval_oracle<GROUP_ORDER>(w_salt, st, k_mask);
                        brent_snap = cur.h22;
                        esc_cnt = (esc_cnt + 1u) & ESC_CNT_MASK;
                        esc_in = 0u; // Exact walk_384_448.cuh:1521 (META_ESC_BIT cleared)
                        suspect_bit = 0u;
                        queued_bit = 0u;
                    } else {
                        ++g_fp;
                        suspect_bit = 0u;
                        queued_bit = 0u;
                    }
                }
            }
        }
    }

    SimResult res{};
    res.group_order = GROUP_ORDER;
    res.K = K;
    res.n_walkers = n_walkers;
    res.T = T;
    res.total_steps = static_cast<u64>(n_walkers) * static_cast<u64>(T);
    res.escape_count = g_esc;
    res.brent_suspects = g_susp;
    res.brent_fp = g_fp;
    res.len2 = g_l2;
    res.len3 = g_l3;
    res.len4 = g_l4;
    res.len_gt4 = g_lgt4;
    res.kicks_len4_total = g_k4_tot;
    res.kicks_len4_nonfinal = g_k4_nf;
    res.direct_reentry_total = g_re_tot;
    res.direct_reentry_nonfinal = g_re_nf;
    res.bounceback_1hop_nonfinal = g_bb1_nf;
    return res;
}

static void emit_arm_json(std::ostringstream& oss, const SimResult& r, const char* indent) {
    const double p_obs = p4_obs_theory(r.group_order, r.K, r.T);
    const double exp_l4 = static_cast<double>(r.total_steps) * p_obs;
    const double obs_d = static_cast<double>(r.len4);
    const double excess_pct = 100.0 * (obs_d - exp_l4) / exp_l4;
    const double se_pct = 100.0 * std::sqrt(obs_d) / exp_l4;
    const double ci95_lo = excess_pct - 1.959963984540054 * se_pct;
    const double ci95_hi = excess_pct + 1.959963984540054 * se_pct;
    const double z_score = (obs_d - exp_l4) / std::sqrt(exp_l4);
    const double reentry_pct = (r.kicks_len4_total > 0u)
        ? (100.0 * static_cast<double>(r.direct_reentry_total) / static_cast<double>(r.kicks_len4_total))
        : 0.0;
    const double reentry_nf_pct = (r.kicks_len4_nonfinal > 0u)
        ? (100.0 * static_cast<double>(r.direct_reentry_nonfinal) / static_cast<double>(r.kicks_len4_nonfinal))
        : 0.0;
    const double bb1_nf_pct = (r.kicks_len4_nonfinal > 0u)
        ? (100.0 * static_cast<double>(r.bounceback_1hop_nonfinal) / static_cast<double>(r.kicks_len4_nonfinal))
        : 0.0;
    const u64 tot_re_nf = r.direct_reentry_nonfinal + r.bounceback_1hop_nonfinal;
    const double tot_re_nf_pct = (r.kicks_len4_nonfinal > 0u)
        ? (100.0 * static_cast<double>(tot_re_nf) / static_cast<double>(r.kicks_len4_nonfinal))
        : 0.0;

    oss << "{\n";
    oss << indent << "  \"total_steps\": " << r.total_steps << ",\n";
    oss << indent << "  \"escape_count\": " << r.escape_count << ",\n";
    oss << indent << "  \"brent_suspects\": " << r.brent_suspects << ",\n";
    oss << indent << "  \"brent_false_positives\": " << r.brent_fp << ",\n";
    oss << indent << "  \"len2\": " << r.len2 << ",\n";
    oss << indent << "  \"len3\": " << r.len3 << ",\n";
    oss << indent << "  \"len4\": " << r.len4 << ",\n";
    oss << indent << "  \"len_gt4\": " << r.len_gt4 << ",\n";
    oss << indent << "  \"expected_p4_obs_rate\": " << std::scientific << std::setprecision(8) << p_obs << std::fixed << ",\n";
    oss << indent << "  \"expected_len4_p4_obs\": " << std::setprecision(4) << exp_l4 << ",\n";
    oss << indent << "  \"excess_pct\": " << std::setprecision(4) << excess_pct << ",\n";
    oss << indent << "  \"excess_ci95_lo_pct\": " << std::setprecision(4) << ci95_lo << ",\n";
    oss << indent << "  \"excess_ci95_hi_pct\": " << std::setprecision(4) << ci95_hi << ",\n";
    oss << indent << "  \"z_score\": " << std::setprecision(4) << z_score << ",\n";
    oss << indent << "  \"kicks_len4_total\": " << r.kicks_len4_total << ",\n";
    oss << indent << "  \"kicks_len4_nonfinal\": " << r.kicks_len4_nonfinal << ",\n";
    oss << indent << "  \"direct_reentry_total\": " << r.direct_reentry_total << ",\n";
    oss << indent << "  \"direct_reentry_nonfinal\": " << r.direct_reentry_nonfinal << ",\n";
    oss << indent << "  \"bounceback_1hop_nonfinal\": " << r.bounceback_1hop_nonfinal << ",\n";
    oss << indent << "  \"total_reentry_0_1hop_nonfinal\": " << tot_re_nf << ",\n";
    oss << indent << "  \"direct_reentry_rate_pct\": " << std::setprecision(4) << reentry_pct << ",\n";
    oss << indent << "  \"direct_reentry_nonfinal_rate_pct\": " << std::setprecision(4) << reentry_nf_pct << ",\n";
    oss << indent << "  \"bounceback_1hop_nonfinal_rate_pct\": " << std::setprecision(4) << bb1_nf_pct << ",\n";
    oss << indent << "  \"total_reentry_0_1hop_nonfinal_rate_pct\": " << std::setprecision(4) << tot_re_nf_pct << "\n";
    oss << indent << "}";
}

} // namespace

int main(int argc, char** argv) {
    u64 seed = 20261216ull;
    u32 n_walkers = 1500000u; // 1.5M * 3008 = 4,512,000,000 (4.512B) steps per arm
    u32 T = 3008u;
    std::string out_json;
    bool self_test = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = std::strtoull(argv[++i], nullptr, 10);
        } else if (std::strcmp(argv[i], "--n-walkers") == 0 && i + 1 < argc) {
            n_walkers = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--steps") == 0 && i + 1 < argc) {
            T = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_json = argv[++i];
        } else if (std::strcmp(argv[i], "--self-test") == 0) {
            self_test = true;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 2;
        }
    }

    if (T < 64u || (T % CHUNK_STEPS) != 0u) {
        std::fprintf(stderr, "ERROR: --steps must be >= 64 and divisible by %u (got %u)\n", CHUNK_STEPS, T);
        return 2;
    }

    if (self_test) {
        const u32 st_w = 50000u;
        const auto b2 = run_sim_config<2, KickMode::BASELINE_RANDOM_NON_TABLE>(seed, 64u, st_w, 3008u);
        const auto d2 = run_sim_config<2, KickMode::DETERMINISTIC_KICK_R13>(seed, 64u, st_w, 3008u);
        const auto d6 = run_sim_config<6, KickMode::DETERMINISTIC_KICK_R13>(seed, 64u, st_w, 3008u);
        const bool ok = (b2.len2 == 0 && b2.len3 == 0 && b2.direct_reentry_total == 0 &&
                         b2.bounceback_1hop_nonfinal == 0 &&
                         d2.len2 == 0 && d2.len3 == 0 && d2.direct_reentry_total > 0 &&
                         d2.bounceback_1hop_nonfinal > 0 &&
                         d6.len2 == 0 && d6.len3 == 0 && d2.len4 > 5000 && d6.len4 > 500);
        std::printf("[SIM_ESCAPE_KICK SELF-TEST] %s: Z2_base_re=%llu+%llu Z2_r13_re=%llu+%llu/%llu Z6_r13_re=%llu+%llu/%llu\n",
                    ok ? "PASS" : "FAIL",
                    static_cast<unsigned long long>(b2.direct_reentry_nonfinal),
                    static_cast<unsigned long long>(b2.bounceback_1hop_nonfinal),
                    static_cast<unsigned long long>(d2.direct_reentry_nonfinal),
                    static_cast<unsigned long long>(d2.bounceback_1hop_nonfinal),
                    static_cast<unsigned long long>(d2.kicks_len4_nonfinal),
                    static_cast<unsigned long long>(d6.direct_reentry_nonfinal),
                    static_cast<unsigned long long>(d6.bounceback_1hop_nonfinal),
                    static_cast<unsigned long long>(d6.kicks_len4_nonfinal));
        return ok ? 0 : 1;
    }

    const u32 ks[3] = {64u, 128u, 256u};
    const int groups[2] = {2, 6};

    std::printf("=== Free-Module Escape-Kick Re-Entry Simulation ===\n");
    std::printf("  seed=%llu | n_walkers=%u | T=%u | steps/arm=%llu\n",
                static_cast<unsigned long long>(seed), n_walkers, T,
                static_cast<unsigned long long>(static_cast<u64>(n_walkers) * T));

    struct ConfigPair {
        int group_order = 2;
        u32 K = 64;
        SimResult base{};
        SimResult det{};
    };
    std::vector<ConfigPair> configs;
    configs.reserve(6);

    for (int g : groups) {
        for (u32 K : ks) {
            ConfigPair cp{};
            cp.group_order = g;
            cp.K = K;
            if (g == 2) {
                cp.base = run_sim_config<2, KickMode::BASELINE_RANDOM_NON_TABLE>(seed, K, n_walkers, T);
                cp.det  = run_sim_config<2, KickMode::DETERMINISTIC_KICK_R13>(seed, K, n_walkers, T);
            } else {
                cp.base = run_sim_config<6, KickMode::BASELINE_RANDOM_NON_TABLE>(seed, K, n_walkers, T);
                cp.det  = run_sim_config<6, KickMode::DETERMINISTIC_KICK_R13>(seed, K, n_walkers, T);
            }
            const double p_obs = p4_obs_theory(g, K, T);
            const double exp_l4 = static_cast<double>(cp.det.total_steps) * p_obs;
            const double ex_b = 100.0 * (static_cast<double>(cp.base.len4) - exp_l4) / exp_l4;
            const double ex_d = 100.0 * (static_cast<double>(cp.det.len4) - exp_l4) / exp_l4;
            const double delta_bd = 100.0 * (static_cast<double>(cp.det.len4) - static_cast<double>(cp.base.len4)) / static_cast<double>(cp.base.len4);
            const double emp_re0 = 100.0 * static_cast<double>(cp.det.direct_reentry_nonfinal) / static_cast<double>(cp.det.kicks_len4_nonfinal);
            const double emp_bb1 = 100.0 * static_cast<double>(cp.det.bounceback_1hop_nonfinal) / static_cast<double>(cp.det.kicks_len4_nonfinal);
            std::printf("  Z/%d K=%3u | exp=%9.1f | base=%+6.3f%% | r13=%+6.3f%% (z=%+5.2f) | r13-base=%+6.3f%% | re0=%.3f%% + bb1=%.3f%% = %.3f%%\n",
                        g, K, exp_l4, ex_b, ex_d,
                        (static_cast<double>(cp.det.len4) - exp_l4) / std::sqrt(exp_l4),
                        delta_bd, emp_re0, emp_bb1, emp_re0 + emp_bb1);
            std::fflush(stdout);
            configs.push_back(cp);
        }
    }

    std::ostringstream oss;
    oss << std::fixed;
    oss << "{\n";
    oss << "  \"schema_version\": \"phase3_escape_kick_sim_v1\",\n";
    oss << "  \"simulator\": \"src/cpu_baseline/sim_escape_kick.cpp\",\n";
    oss << "  \"kernel_reference\": \"src/kernels/walk_384_448.cuh:k_confirm_cycles (kick_s = (raw0 + 13 + esc_cnt) & k_mask; META_ESC_BIT cleared)\",\n";
    oss << "  \"seed\": " << seed << ",\n";
    oss << "  \"n_walkers\": " << n_walkers << ",\n";
    oss << "  \"T\": " << T << ",\n";
    oss << "  \"chunk_steps\": " << CHUNK_STEPS << ",\n";
    oss << "  \"brent_period\": " << BRENT_PERIOD << ",\n";
    oss << "  \"max_confirm_len\": " << MAX_CONFIRM << ",\n";
    oss << "  \"steps_per_config\": " << (static_cast<u64>(n_walkers) * static_cast<u64>(T)) << ",\n";
    oss << "  \"configs\": [\n";
    for (size_t i = 0; i < configs.size(); ++i) {
        const auto& cp = configs[i];
        const double g = static_cast<double>(cp.group_order);
        const double k = static_cast<double>(cp.K);
        const double nf_frac = static_cast<double>(T - 47u) / static_cast<double>(T - 15u);
        const double th_re0_pct = 100.0 / (g * (k - 1.0));
        const double th_bb1_pct = 100.0 * (1.0 / (g * k) + 1.0 / (4.0 * g * (k - 1.0)));
        const double th_markov_excl_pct = -100.0 / (g * k);
        const double th_net_vs_p4_obs_pct = th_markov_excl_pct + nf_frac * (th_re0_pct + th_bb1_pct);
        const double delta_bd = 100.0 * (static_cast<double>(cp.det.len4) - static_cast<double>(cp.base.len4)) / static_cast<double>(cp.base.len4);

        oss << "    {\n";
        oss << "      \"symmetry\": \"Z/" << cp.group_order << "\",\n";
        oss << "      \"group_order\": " << cp.group_order << ",\n";
        oss << "      \"K\": " << cp.K << ",\n";
        oss << "      \"theory_reentry_0hop_pct\": " << std::setprecision(4) << th_re0_pct << ",\n";
        oss << "      \"theory_bounceback_1hop_pct\": " << std::setprecision(4) << th_bb1_pct << ",\n";
        oss << "      \"theory_total_reentry_pct\": " << std::setprecision(4) << (th_re0_pct + th_bb1_pct) << ",\n";
        oss << "      \"theory_markov_1step_excl_pct\": " << std::setprecision(4) << th_markov_excl_pct << ",\n";
        oss << "      \"theory_net_excess_vs_p4_obs_pct\": " << std::setprecision(4) << th_net_vs_p4_obs_pct << ",\n";
        oss << "      \"r13_vs_baseline_delta_pct\": " << std::setprecision(4) << delta_bd << ",\n";
        oss << "      \"automaton_baseline_random_kick\": ";
        emit_arm_json(oss, cp.base, "      ");
        oss << ",\n";
        oss << "      \"automaton_deterministic_kick_r13\": ";
        emit_arm_json(oss, cp.det, "      ");
        oss << "\n";
        oss << "    }" << (i + 1 < configs.size() ? "," : "") << "\n";
    }
    oss << "  ]\n";
    oss << "}\n";

    if (!out_json.empty()) {
        std::ofstream ofs(out_json, std::ios::binary);
        if (!ofs) {
            std::fprintf(stderr, "ERROR: cannot write %s\n", out_json.c_str());
            return 1;
        }
        ofs << oss.str();
        std::printf("Saved archived simulation JSON to: %s\n", out_json.c_str());
    }
    return 0;
}
