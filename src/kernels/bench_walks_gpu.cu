// Paper #3 Phase 2: Full Pollard rho Walk Benchmark, Geometry Sweep,
// 12-Permutation H1/H2 Showdown, A/B/C Production Overhead, Direct Z/2 vs Z/6
// Cycle-Law Experiment, and Sustained P-384 Production Benchmark.
//
// Modes:
//   --mode sweep    [--out path.json]  Geometry & L2 residency sweep (b256/b384/b512, K_INV=4/2, M=8/12/16/20)
//   --mode showdown [--out path.json]  2x6=12 counterbalanced H1/H2 walk showdown across P-384, Ed448, BLS12-381
//   --mode abc      [--out path.json]  2x6=12 counterbalanced Stage A/B/C overhead + inline 64/64 memcmp DP replay
//   --mode cycles   [--cycle-seed u64[,u64...]] [--ed448-k256-only | --cycles-filter ed448_256] [--out path.json]
//                                      Direct Z/2 (P-384, Ed448) vs Z/6 (BLS12-381) cycle-law K-sweep
//   --mode p384-prod [--seconds N] [--out path.json]  Sustained P-384 Stage A production run for 1:1 pairing
//   --mode burnin-all [--seconds N] [--out path.json] Sequential sustained 1 Hz NVML burn-in on P-384, Ed448, BLS12-381

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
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

#include "cpu_baseline/ec_384_448_cpu.hpp"
#include "kernels/walk_host_helpers.cuh"

using u32 = uint32_t;
using u64 = uint64_t;
using namespace p384_walk;
using namespace p384_host;

// ============================================================================
// Dynamic NVML Telemetry Sampler (supports 50 ms trial average & 1 Hz series)
// ============================================================================

struct NvmlPoint {
    double t_s = 0.0;
    double power_w = 0.0;
    double temp_c = 0.0;
    double sm_clock_mhz = 0.0;
    double mem_clock_mhz = 0.0;
};

struct NvmlSample {
    double power_w = 0.0;
    double power_w_raw = 0.0;
    double power_w_steady = 0.0;
    double temp_c = 0.0;
    double sm_clock_mhz = 0.0;
    double mem_clock_mhz = 0.0;
    int samples = 0;
    int steady_samples = 0;
    std::vector<NvmlPoint> series;
};

class NvmlMonitor {
public:
    NvmlMonitor() {
        lib_ = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
        if (!lib_) lib_ = dlopen("libnvidia-ml.so", RTLD_LAZY);
        if (!lib_) return;

        using InitFn = int (*)();
        using GetDevFn = int (*)(unsigned int, void**);
        auto fn_init = reinterpret_cast<InitFn>(dlsym(lib_, "nvmlInit_v2"));
        auto fn_get  = reinterpret_cast<GetDevFn>(dlsym(lib_, "nvmlDeviceGetHandleByIndex_v2"));
        fn_power_    = reinterpret_cast<PowerFn>(dlsym(lib_, "nvmlDeviceGetPowerUsage"));
        fn_temp_     = reinterpret_cast<TempFn>(dlsym(lib_, "nvmlDeviceGetTemperature"));
        fn_clock_    = reinterpret_cast<ClockFn>(dlsym(lib_, "nvmlDeviceGetClockInfo"));
        fn_shutdown_ = reinterpret_cast<ShutdownFn>(dlsym(lib_, "nvmlShutdown"));

        if (fn_init && fn_get && fn_init() == 0 && fn_get(0, &dev_) == 0) {
            available_ = true;
        }
    }

    ~NvmlMonitor() {
        if (available_ && fn_shutdown_) fn_shutdown_();
        if (lib_) dlclose(lib_);
    }

    bool available() const { return available_; }

    void start_window(int period_ms = 50, bool record_series = false) {
        if (!available_) return;
        stop_flag_.store(false);
        sum_power_ = 0.0; sum_temp_ = 0.0; sum_clock_ = 0.0; sum_mem_clock_ = 0.0; count_ = 0;
        series_.clear();
        t_start_ = std::chrono::steady_clock::now();
        sampler_ = std::thread([this, period_ms, record_series]() {
            if (record_series) {
                // Delay 250 ms so first 1 Hz sample is strictly inside active kernel execution
                for (int w = 0; w < 250 && !stop_flag_.load(std::memory_order_relaxed); w += 25) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(25));
                }
                while (!stop_flag_.load(std::memory_order_relaxed)) {
                    sample_once(true);
                    for (int w = 0; w < period_ms && !stop_flag_.load(std::memory_order_relaxed); w += 50) {
                        int step = std::min(50, period_ms - w);
                        std::this_thread::sleep_for(std::chrono::milliseconds(step));
                    }
                }
                // Do not sample post-cudaEventSynchronize idle state after stop_flag_ is raised
            } else {
                while (!stop_flag_.load(std::memory_order_relaxed)) {
                    sample_once(false);
                    std::this_thread::sleep_for(std::chrono::milliseconds(period_ms));
                }
                sample_once(false);
            }
        });
    }

    NvmlSample stop_window() {
        NvmlSample out{};
        if (!available_) return out;
        stop_flag_.store(true);
        if (sampler_.joinable()) sampler_.join();
        if (count_ > 0) {
            out.power_w_raw   = sum_power_     / count_;
            out.temp_c        = sum_temp_      / count_;
            out.sm_clock_mhz  = sum_clock_     / count_;
            out.mem_clock_mhz = sum_mem_clock_ / count_;
            out.samples       = count_;
        }
        out.series = series_;
        if (series_.size() >= 3) {
            double sp = 0.0, st = 0.0, sc = 0.0, sm = 0.0;
            size_t n_trim = series_.size() - 2;
            for (size_t i = 1; i + 1 < series_.size(); ++i) {
                sp += series_[i].power_w;
                st += series_[i].temp_c;
                sc += series_[i].sm_clock_mhz;
                sm += series_[i].mem_clock_mhz;
            }
            out.power_w_steady = sp / static_cast<double>(n_trim);
            out.power_w        = out.power_w_steady;
            out.temp_c         = st / static_cast<double>(n_trim);
            out.sm_clock_mhz   = sc / static_cast<double>(n_trim);
            out.mem_clock_mhz  = sm / static_cast<double>(n_trim);
            out.steady_samples = static_cast<int>(n_trim);
        } else {
            out.power_w_steady = out.power_w_raw;
            out.power_w        = out.power_w_raw;
            out.steady_samples = out.samples;
        }
        return out;
    }

private:
    void sample_once(bool record_series) {
        unsigned int mw = 0, tc = 0, clk = 0, mclk = 0;
        bool ok = false;
        double pw = 0.0, tp = 0.0, ck = 0.0, mck = 0.0;
        if (fn_power_ && fn_power_(dev_, &mw) == 0) { pw = mw / 1000.0; sum_power_ += pw; ok = true; }
        if (fn_temp_  && fn_temp_(dev_, 0, &tc) == 0) { tp = static_cast<double>(tc); sum_temp_ += tp; ok = true; }
        if (fn_clock_ && fn_clock_(dev_, 1, &clk) == 0) { ck = static_cast<double>(clk); sum_clock_ += ck; ok = true; }
        if (fn_clock_ && fn_clock_(dev_, 2, &mclk) == 0) { mck = static_cast<double>(mclk); sum_mem_clock_ += mck; ok = true; }
        if (ok) {
            ++count_;
            if (record_series) {
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start_).count();
                series_.push_back(NvmlPoint{dt, pw, tp, ck, mck});
            }
        }
    }

    using PowerFn    = int (*)(void*, unsigned int*);
    using TempFn     = int (*)(void*, int, unsigned int*);
    using ClockFn    = int (*)(void*, int, unsigned int*);
    using ShutdownFn = int (*)();

    void* lib_ = nullptr;
    void* dev_ = nullptr;
    bool available_ = false;
    PowerFn fn_power_ = nullptr;
    TempFn fn_temp_ = nullptr;
    ClockFn fn_clock_ = nullptr;
    ShutdownFn fn_shutdown_ = nullptr;

    std::atomic<bool> stop_flag_{false};
    std::thread sampler_;
    std::chrono::steady_clock::time_point t_start_{};
    double sum_power_ = 0.0, sum_temp_ = 0.0, sum_clock_ = 0.0, sum_mem_clock_ = 0.0;
    int count_ = 0;
    std::vector<NvmlPoint> series_;
};

// ============================================================================
// Statistics Helpers: Summary, Exact Two-Sided Sign Test, Exact Wilcoxon,
// 99% Bootstrap CI, Exact Poisson p-value & Pearson Chi-Square p-value
// ============================================================================

struct SummaryStats {
    double median = 0.0;
    double mean = 0.0;
    double iqr = 0.0;
    double cv_pct = 0.0;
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

static SummaryStats compute_stats(const std::vector<double>& vals) {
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
    double p = 2.0 * tail / std::ldexp(1.0, n);
    return std::min(1.0, p);
}

// Exact two-sided Wilcoxon signed-rank test (exact enumeration over 2^n for n <= 20)
static void exact_wilcoxon_signed_rank(const std::vector<double>& diffs, double& w_plus_out, double& p_out) {
    std::vector<std::pair<double, int>> nz;
    for (double d : diffs) {
        if (std::fabs(d) > 1e-15) nz.push_back({std::fabs(d), d > 0.0 ? 1 : -1});
    }
    int m = static_cast<int>(nz.size());
    if (m == 0) { w_plus_out = 0.0; p_out = 1.0; return; }
    std::sort(nz.begin(), nz.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<double> ranks(m);
    for (int i = 0; i < m; ) {
        int j = i + 1;
        while (j < m && std::fabs(nz[j].first - nz[i].first) <= 1e-15) ++j;
        double avg_r = 0.5 * static_cast<double>(i + 1 + j);
        for (int t = i; t < j; ++t) ranks[t] = avg_r;
        i = j;
    }
    double total_r = 0.0;
    double w_plus = 0.0;
    for (int i = 0; i < m; ++i) {
        total_r += ranks[i];
        if (nz[i].second > 0) w_plus += ranks[i];
    }
    w_plus_out = w_plus;
    double obs_dist = std::fabs(w_plus - 0.5 * total_r);
    if (m <= 20) {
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
    } else {
        double sd = std::sqrt(static_cast<double>(m) * (m + 1) * (2 * m + 1) / 24.0);
        double z = (sd > 0.0) ? (obs_dist / sd) : 0.0;
        p_out = std::erfc(z / std::sqrt(2.0));
    }
}

struct PairComparison {
    std::string name;
    std::string prop_id;
    std::string ctrl_id;
    double median_delta_pct = 0.0;
    double mean_delta_pct = 0.0;
    double ci99_lo_pct = 0.0;
    double ci99_hi_pct = 0.0;
    int sign_wins = 0;
    int n_trials = 0;
    double sign_p_two_sided = 1.0;
    double wilcoxon_w_plus = 0.0;
    double wilcoxon_p_two_sided = 1.0;
};

static PairComparison compare_paired(
        const std::string& name,
        const std::string& prop_id, const std::vector<double>& prop,
        const std::string& ctrl_id, const std::vector<double>& ctrl,
        std::mt19937_64& boot_rng) {
    PairComparison pc{};
    pc.name = name;
    pc.prop_id = prop_id;
    pc.ctrl_id = ctrl_id;
    int n = static_cast<int>(std::min(prop.size(), ctrl.size()));
    pc.n_trials = n;
    std::vector<double> rel_pcts(n);
    std::vector<double> raw_diffs(n);
    int wins = 0;
    for (int i = 0; i < n; ++i) {
        double d = prop[i] - ctrl[i];
        raw_diffs[i] = d;
        rel_pcts[i] = 100.0 * d / ctrl[i];
        if (d > 0.0) ++wins;
    }
    pc.sign_wins = wins;
    pc.sign_p_two_sided = exact_two_sided_sign_p(wins, n);
    exact_wilcoxon_signed_rank(raw_diffs, pc.wilcoxon_w_plus, pc.wilcoxon_p_two_sided);

    SummaryStats ps = compute_stats(prop);
    SummaryStats cs = compute_stats(ctrl);
    pc.median_delta_pct = 100.0 * (ps.median - cs.median) / cs.median;
    double sum_rel_pct  = std::accumulate(rel_pcts.begin(), rel_pcts.end(), 0.0);
    pc.mean_delta_pct   = (n > 0) ? (sum_rel_pct / static_cast<double>(n)) : 0.0;

    constexpr int B = 20000;
    std::vector<double> boot_means(B);
    std::uniform_int_distribution<int> dist(0, n - 1);
    for (int b = 0; b < B; ++b) {
        double acc = 0.0;
        for (int i = 0; i < n; ++i) acc += rel_pcts[dist(boot_rng)];
        boot_means[b] = acc / static_cast<double>(n);
    }
    std::sort(boot_means.begin(), boot_means.end());
    pc.ci99_lo_pct = boot_means[static_cast<size_t>(0.005 * B)];
    pc.ci99_hi_pct = boot_means[static_cast<size_t>(0.995 * B)];
    return pc;
}

// Regularized upper incomplete gamma Q(a, x) for exact Poisson & Chi-square p-values
static double gamma_q(double a, double x) {
    if (x <= 0.0) return 1.0;
    double gln = std::lgamma(a);
    if (x < a + 1.0) {
        // Series representation for P(a, x) -> return 1 - P
        double ap = a;
        double sum = 1.0 / a;
        double del = sum;
        for (int n = 1; n <= 400; ++n) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (std::fabs(del) < std::fabs(sum) * 1e-14) break;
        }
        double p = sum * std::exp(-x + a * std::log(x) - gln);
        return std::max(0.0, std::min(1.0, 1.0 - p));
    } else {
        // Continued fraction (Lentz) for Q(a, x)
        double b = x + 1.0 - a;
        double c = 1.0 / 1e-30;
        double d = 1.0 / b;
        double h = d;
        for (int i = 1; i <= 400; ++i) {
            double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
            b += 2.0;
            d = an * d + b;
            if (std::fabs(d) < 1e-30) d = 1e-30;
            c = b + an / c;
            if (std::fabs(c) < 1e-30) c = 1e-30;
            d = 1.0 / d;
            double del = d * c;
            h *= del;
            if (std::fabs(del - 1.0) < 1e-14) break;
        }
        double q = std::exp(-x + a * std::log(x) - gln) * h;
        return std::max(0.0, std::min(1.0, q));
    }
}

// Exact two-sided Poisson p-value (min(1, 2 * min(P(X <= k), P(X >= k))))
static double exact_poisson_p_two_sided(u64 k, double lambda) {
    if (lambda <= 0.0) return (k == 0) ? 1.0 : 0.0;
    // P(X <= k) = Q(k + 1, lambda); P(X >= k) = 1 - Q(k, lambda) for k > 0
    double p_le = gamma_q(static_cast<double>(k + 1u), lambda);
    double p_ge = (k == 0u) ? 1.0 : (1.0 - gamma_q(static_cast<double>(k), lambda));
    return std::min(1.0, 2.0 * std::min(p_le, p_ge));
}

static double chi2_p_value(double chi2, int df) {
    if (df <= 0 || chi2 < 0.0) return 1.0;
    return gamma_q(0.5 * static_cast<double>(df), 0.5 * chi2);
}

static std::string json_escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out;
}

static std::vector<std::vector<int>> make_balanced_12_orders(int k) {
    std::vector<std::vector<int>> orders;
    if (k == 2) {
        for (int r = 0; r < 6; ++r) {
            orders.push_back({0, 1});
            orders.push_back({1, 0});
        }
    } else if (k == 3) {
        const int p[6][3] = {
            {0, 1, 2}, {1, 2, 0}, {2, 0, 1},
            {0, 2, 1}, {1, 0, 2}, {2, 1, 0}
        };
        for (int blk = 0; blk < 2; ++blk) {
            for (int r = 0; r < 6; ++r) orders.push_back({p[r][0], p[r][1], p[r][2]});
        }
    } else {
        for (int t = 0; t < 12; ++t) {
            std::vector<int> ord(k);
            int shift = (t / 2) % k;
            bool rev = (t % 2) == 1;
            for (int j = 0; j < k; ++j) {
                int idx = rev ? ((k - 1 - j + shift) % k) : ((j + shift) % k);
                ord[j] = idx;
            }
            orders.push_back(std::move(ord));
        }
    }
    return orders;
}

// ============================================================================
// Runtime Kernel Metadata & Unified Walk Runner Abstraction
// ============================================================================

struct KernelMeta {
    int regs = 0;
    size_t local_bytes = 0;
    size_t static_smem_bytes = 0;
    size_t dynamic_smem_bytes = 0;
    int active_blocks_per_sm = 0;
    int active_warps_per_sm = 0;
};

template <typename KernelFn>
static KernelMeta query_kernel_meta(KernelFn fn, int bdim, size_t dyn_smem) {
    ensure_optin_smem(fn, dyn_smem);
    cudaFuncAttributes attr{};
    WALK_CUDA_CHECK(cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(fn)));
    int active_blks = 0;
    WALK_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active_blks, reinterpret_cast<const void*>(fn), bdim, dyn_smem));
    KernelMeta km{};
    km.regs = attr.numRegs;
    km.local_bytes = attr.localSizeBytes;
    km.static_smem_bytes = attr.sharedSizeBytes;
    km.dynamic_smem_bytes = dyn_smem;
    km.active_blocks_per_sm = active_blks;
    km.active_warps_per_sm = active_blks * (bdim / 32);
    return km;
}

enum class EngineKind {
    P384_1T_SOLINAS,
    P384_1T_MONT128,
    P384_1T_CIOS,
    P384_2T_SOLINAS,
    P384_2T_MONT128,
    ED448_1T_KAR,
    ED448_1T_MONT224,
    ED448_2T_KAR,
    ED448_2T_MONT224,
    BLS381_1T_CIOS,
    BLS381_2T_CIOS
};

struct GeomSpec {
    int bdim = 256;
    int k_inv = 4;
    int cta_per_sm = 1; // 1 or 2
    int m_batch = 12;
    std::string tag() const {
        std::ostringstream oss;
        oss << "b" << bdim << "_k" << k_inv << "_c" << cta_per_sm << "_m" << m_batch;
        return oss.str();
    }
};

static std::string engine_name(EngineKind e) {
    switch (e) {
        case EngineKind::P384_1T_SOLINAS:  return "p384_1t_solinas";
        case EngineKind::P384_1T_MONT128:  return "p384_1t_mont128";
        case EngineKind::P384_1T_CIOS:     return "p384_1t_cios";
        case EngineKind::P384_2T_SOLINAS:  return "p384_2t_solinas";
        case EngineKind::P384_2T_MONT128:  return "p384_2t_mont128";
        case EngineKind::ED448_1T_KAR:     return "ed448_1t_karatsuba";
        case EngineKind::ED448_1T_MONT224: return "ed448_1t_mont224";
        case EngineKind::ED448_2T_KAR:     return "ed448_2t_karatsuba";
        case EngineKind::ED448_2T_MONT224: return "ed448_2t_mont224";
        case EngineKind::BLS381_1T_CIOS:   return "bls381_1t_cios_w4_z6";
        case EngineKind::BLS381_2T_CIOS:   return "bls381_2t_cios_w4_z6";
    }
    return "unknown";
}

static std::string engine_curve(EngineKind e) {
    switch (e) {
        case EngineKind::P384_1T_SOLINAS:
        case EngineKind::P384_1T_MONT128:
        case EngineKind::P384_1T_CIOS:
        case EngineKind::P384_2T_SOLINAS:
        case EngineKind::P384_2T_MONT128:  return "nist_p384";
        case EngineKind::ED448_1T_KAR:
        case EngineKind::ED448_1T_MONT224:
        case EngineKind::ED448_2T_KAR:
        case EngineKind::ED448_2T_MONT224: return "ed448";
        case EngineKind::BLS381_1T_CIOS:
        case EngineKind::BLS381_2T_CIOS:   return "bls12_381";
    }
    return "unknown";
}

static int engine_tpe(EngineKind e) {
    switch (e) {
        case EngineKind::P384_2T_SOLINAS:
        case EngineKind::P384_2T_MONT128:
        case EngineKind::ED448_2T_KAR:
        case EngineKind::ED448_2T_MONT224:
        case EngineKind::BLS381_2T_CIOS:   return 2;
        default:                           return 1;
    }
}

static bool engine_is_mont(EngineKind e) {
    switch (e) {
        case EngineKind::P384_1T_MONT128:
        case EngineKind::P384_1T_CIOS:
        case EngineKind::P384_2T_MONT128:
        case EngineKind::ED448_1T_MONT224:
        case EngineKind::ED448_2T_MONT224:
        case EngineKind::BLS381_1T_CIOS:
        case EngineKind::BLS381_2T_CIOS:   return true;
        default:                           return false;
    }
}

static double walker_state_mib(EngineKind e, u32 n_walkers) {
    // xa + ya + pref + meta
    size_t limbs = (engine_curve(e) == "ed448") ? 14u : 12u;
    size_t bytes_per_walker = 3u * limbs * sizeof(u32) + sizeof(u32);
    return static_cast<double>(n_walkers) * static_cast<double>(bytes_per_walker) / (1024.0 * 1024.0);
}

// ============================================================================
// Templated Launch Dispatch (Runtime M via M=0 template parameter!)
// ============================================================================

template <typename Traits1T, int STAGE, int MODE>
static KernelMeta dispatch_1t_stage(
        u32 grid, const GeomSpec& g,
        const typename Traits1T::Soa& soa, const typename Traits1T::Jump& jump,
        const WalkParams& wp, bool launch) {
    auto run = [&](auto bd_c, auto ki_c, auto mc_c) -> KernelMeta {
        constexpr int BD = decltype(bd_c)::value;
        constexpr int KI = decltype(ki_c)::value;
        constexpr int MC = decltype(mc_c)::value;
        constexpr size_t SM = walk_smem_bytes<Traits1T, BD, KI>();
        auto fn = k_walk_1t_p4<Traits1T, BD, KI, 0, STAGE, MODE, MC>;
        KernelMeta km = query_kernel_meta(fn, BD, SM);
        if (launch) fn<<<grid, BD, SM>>>(soa, jump, wp);
        return km;
    };
    if (g.bdim == 256 && g.k_inv == 4 && g.cta_per_sm == 1)
        return run(std::integral_constant<int, 256>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
    if (g.bdim == 256 && g.k_inv == 2 && g.cta_per_sm == 1)
        return run(std::integral_constant<int, 256>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
    if (g.bdim == 384 && g.k_inv == 4 && g.cta_per_sm == 1)
        return run(std::integral_constant<int, 384>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
    if (g.bdim == 512 && g.k_inv == 4 && g.cta_per_sm == 1)
        return run(std::integral_constant<int, 512>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
    if (g.bdim == 512 && g.k_inv == 2 && g.cta_per_sm == 1)
        return run(std::integral_constant<int, 512>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
    std::fprintf(stderr, "Unsupported 1T geometry: %s\n", g.tag().c_str());
    std::exit(2);
}

template <typename Traits2T, int STAGE, int MODE>
static KernelMeta dispatch_2t_stage(
        u32 grid, const GeomSpec& g,
        const typename Traits2T::Soa& soa, const typename Traits2T::Jump& jump,
        const WalkParams& wp, bool launch) {
    auto run = [&](auto bd_c, auto ki_c, auto mc_c) -> KernelMeta {
        constexpr int BD = decltype(bd_c)::value;
        constexpr int KI = decltype(ki_c)::value;
        constexpr int MC = decltype(mc_c)::value;
        constexpr size_t SM = walk_smem_bytes<Traits2T, BD, KI>();
        auto fn = k_walk_2t_p5<Traits2T, BD, KI, 0, STAGE, MODE, MC>;
        KernelMeta km = query_kernel_meta(fn, BD, SM);
        if (launch) fn<<<grid, BD, SM>>>(soa, jump, wp);
        return km;
    };
    if (g.bdim == 256 && g.k_inv == 4 && g.cta_per_sm == 1)
        return run(std::integral_constant<int, 256>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
    if (g.bdim == 256 && g.k_inv == 2 && g.cta_per_sm == 1)
        return run(std::integral_constant<int, 256>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
    if (g.bdim == 384 && g.k_inv == 4 && g.cta_per_sm == 1)
        return run(std::integral_constant<int, 384>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
    if (g.bdim == 512 && g.k_inv == 4 && g.cta_per_sm == 1)
        return run(std::integral_constant<int, 512>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
    if (g.bdim == 512 && g.k_inv == 2 && g.cta_per_sm == 1)
        return run(std::integral_constant<int, 512>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
    if (g.bdim == 256 && g.k_inv == 4 && g.cta_per_sm == 2)
        return run(std::integral_constant<int, 256>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
    std::fprintf(stderr, "Unsupported 2T geometry: %s\n", g.tag().c_str());
    std::exit(2);
}

// Stage B & C dispatch (only compiled for champion candidates to keep compile fast)
template <typename Traits1T, int STAGE, int MODE>
static KernelMeta dispatch_1t_abc(
        u32 grid, const GeomSpec& g,
        const typename Traits1T::Soa& soa, const typename Traits1T::Jump& jump,
        const WalkParams& wp, bool launch) {
    auto run = [&](auto bd_c, auto ki_c) -> KernelMeta {
        constexpr int BD = decltype(bd_c)::value;
        constexpr int KI = decltype(ki_c)::value;
        constexpr size_t SM = walk_smem_bytes<Traits1T, BD, KI>();
        auto fn = k_walk_1t_p4<Traits1T, BD, KI, 0, STAGE, MODE, 1>;
        KernelMeta km = query_kernel_meta(fn, BD, SM);
        if (launch) fn<<<grid, BD, SM>>>(soa, jump, wp);
        return km;
    };
    if (g.bdim == 256 && g.k_inv == 4) return run(std::integral_constant<int, 256>{}, std::integral_constant<int, 4>{});
    if (g.bdim == 256 && g.k_inv == 2) return run(std::integral_constant<int, 256>{}, std::integral_constant<int, 2>{});
    if (g.bdim == 384 && g.k_inv == 4) return run(std::integral_constant<int, 384>{}, std::integral_constant<int, 4>{});
    if (g.bdim == 512 && g.k_inv == 4) return run(std::integral_constant<int, 512>{}, std::integral_constant<int, 4>{});
    if (g.bdim == 512 && g.k_inv == 2) return run(std::integral_constant<int, 512>{}, std::integral_constant<int, 2>{});
    std::fprintf(stderr, "Unsupported 1T ABC geometry: %s\n", g.tag().c_str());
    std::exit(2);
}

template <typename Traits2T, int STAGE, int MODE>
static KernelMeta dispatch_2t_abc(
        u32 grid, const GeomSpec& g,
        const typename Traits2T::Soa& soa, const typename Traits2T::Jump& jump,
        const WalkParams& wp, bool launch) {
    auto run = [&](auto bd_c, auto ki_c, auto mc_c) -> KernelMeta {
        constexpr int BD = decltype(bd_c)::value;
        constexpr int KI = decltype(ki_c)::value;
        constexpr int MC = decltype(mc_c)::value;
        constexpr size_t SM = walk_smem_bytes<Traits2T, BD, KI>();
        auto fn = k_walk_2t_p5<Traits2T, BD, KI, 0, STAGE, MODE, MC>;
        KernelMeta km = query_kernel_meta(fn, BD, SM);
        if (launch) fn<<<grid, BD, SM>>>(soa, jump, wp);
        return km;
    };
    if (g.bdim == 256 && g.k_inv == 4 && g.cta_per_sm == 1)
        return run(std::integral_constant<int, 256>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
    if (g.bdim == 256 && g.k_inv == 2 && g.cta_per_sm == 1)
        return run(std::integral_constant<int, 256>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
    if (g.bdim == 384 && g.k_inv == 4 && g.cta_per_sm == 1)
        return run(std::integral_constant<int, 384>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
    if (g.bdim == 512 && g.k_inv == 4 && g.cta_per_sm == 1)
        return run(std::integral_constant<int, 512>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
    if (g.bdim == 512 && g.k_inv == 2 && g.cta_per_sm == 1)
        return run(std::integral_constant<int, 512>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
    if (g.bdim == 256 && g.k_inv == 4 && g.cta_per_sm == 2)
        return run(std::integral_constant<int, 256>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
    std::fprintf(stderr, "Unsupported 2T ABC geometry: %s\n", g.tag().c_str());
    std::exit(2);
}

// ============================================================================
// Reusable Curve Workspace (pre-built on-curve jump tables & walker snapshots)
// ============================================================================

static u64 mix_cycle_salt(u64 seed, u64 domain_tag) {
    if (seed == 0ull) return 0ull;
    u64 st = seed ^ domain_tag;
    return p384_host::splitmix64_next(st);
}

struct CurveBenchData {
    u32 K = 16384u;
    std::vector<p384_ec_cpu::Pt384> p384_tbl_std, p384_tbl_mont;
    std::vector<p384_ec_cpu::Pt448> ed448_tbl_std, ed448_tbl_mont;
    std::vector<p384_ec_cpu::Pt384> bls_tbl_mont;

    std::vector<p384_ec_cpu::Pt384> p384_w_std, p384_w_mont;
    std::vector<p384_ec_cpu::Pt448> ed448_w_std, ed448_w_mont;
    std::vector<p384_ec_cpu::Pt384> bls_w_mont;

    DevJump12 j_p384_std, j_p384_mont, j_bls_mont;
    DevJump14 j_ed_std, j_ed_mont;

    void init_tables(u32 k_val, bool need_p384, bool need_ed448, bool need_bls, u64 cycle_seed = 0ull) {
        K = k_val;
        const u64 salt = mix_cycle_salt(cycle_seed, 0xA5A5A5A55A5A5A5Aull);
        if (need_p384) {
            p384_tbl_std = build_p384_jump_table(K, 1001ull ^ salt, false);
            p384_tbl_mont.resize(K);
            for (u32 i = 0; i < K; ++i) p384_tbl_mont[i] = p384_ec_cpu::p384::to_mont_pt(p384_tbl_std[i]);
            j_p384_std.upload(p384_tbl_std);
            j_p384_mont.upload(p384_tbl_mont);
        }
        if (need_ed448) {
            ed448_tbl_std = build_ed448_jump_table(K, 2002ull ^ salt, false);
            ed448_tbl_mont.resize(K);
            for (u32 i = 0; i < K; ++i) ed448_tbl_mont[i] = p384_ec_cpu::ed448::to_mont_pt(ed448_tbl_std[i]);
            j_ed_std.upload(ed448_tbl_std);
            j_ed_mont.upload(ed448_tbl_mont);
        }
        if (need_bls) {
            bls_tbl_mont = build_bls381_jump_table(K, 3003ull ^ salt);
            j_bls_mont.upload(bls_tbl_mont);
        }
    }

    void ensure_walkers(u32 max_n, bool need_p384, bool need_ed448, bool need_bls, u64 cycle_seed = 0ull) {
        const u64 salt = mix_cycle_salt(cycle_seed, 0x3C3C3C3CC3C3C3C3ull);
        if (need_p384 && p384_w_std.size() < max_n) {
            p384_w_std = build_p384_points(max_n, 50001ull ^ salt, false);
            p384_w_mont.resize(max_n);
            for (u32 i = 0; i < max_n; ++i) p384_w_mont[i] = p384_ec_cpu::p384::to_mont_pt(p384_w_std[i]);
        }
        if (need_ed448 && ed448_w_std.size() < max_n) {
            ed448_w_std = build_ed448_points(max_n, 60002ull ^ salt, false);
            ed448_w_mont.resize(max_n);
            for (u32 i = 0; i < max_n; ++i) ed448_w_mont[i] = p384_ec_cpu::ed448::to_mont_pt(ed448_w_std[i]);
        }
        if (need_bls && bls_w_mont.size() < max_n) {
            bls_w_mont = build_bls381_points(max_n, 70003ull ^ salt);
        }
    }
};

// Reusable live engine execution context (allocates device SoA once per variant)
struct EngineSession {
    EngineKind kind;
    GeomSpec geom;
    int stage = STAGE_A_PROD_DP;
    u32 grid = 0;
    u32 n_walkers = 0;
    KernelMeta kmeta{};
    DevRuntime rt;

    DevWalk12_1T w12_1t;
    DevWalk12_2T w12_2t;
    DevWalk14_1T w14_1t;
    DevWalk14_2T w14_2t;

    const CurveBenchData* data = nullptr;
    u32 step_cursor = 0;

    void setup(EngineKind k, const GeomSpec& g, int stg, int num_sms,
               const CurveBenchData& cdata, u32 dp_cap = 262144u, u32 susp_cap = 65536u) {
        kind = k;
        geom = g;
        stage = stg;
        data = &cdata;
        grid = static_cast<u32>(num_sms * g.cta_per_sm);
        int tpe = engine_tpe(k);
        n_walkers = grid * static_cast<u32>(g.bdim / tpe) * static_cast<u32>(g.m_batch);
        rt.alloc(dp_cap, susp_cap);
        step_cursor = 0;

        std::vector<u32> meta(n_walkers, 0u);
        std::string curve = engine_curve(k);
        bool mont = engine_is_mont(k);

        if (curve == "nist_p384") {
            const auto& src = mont ? cdata.p384_w_mont : cdata.p384_w_std;
            std::vector<p384_ec_cpu::Pt384> sub(src.begin(), src.begin() + n_walkers);
            if (tpe == 1) { w12_1t.alloc(n_walkers); w12_1t.upload(sub, meta); }
            else          { w12_2t.alloc(n_walkers); w12_2t.upload(sub, meta); }
        } else if (curve == "ed448") {
            const auto& src = mont ? cdata.ed448_w_mont : cdata.ed448_w_std;
            std::vector<p384_ec_cpu::Pt448> sub(src.begin(), src.begin() + n_walkers);
            if (tpe == 1) { w14_1t.alloc(n_walkers); w14_1t.upload(sub, meta); }
            else          { w14_2t.alloc(n_walkers); w14_2t.upload(sub, meta); }
        } else {
            const auto& src = cdata.bls_w_mont;
            std::vector<p384_ec_cpu::Pt384> sub(src.begin(), src.begin() + n_walkers);
            if (tpe == 1) { w12_1t.alloc(n_walkers); w12_1t.upload(sub, meta); }
            else          { w12_2t.alloc(n_walkers); w12_2t.upload(sub, meta); }
        }

        // Query exact kernel attributes without launching
        WalkParams dummy{};
        kmeta = invoke_walk(dummy, false);
    }

    KernelMeta invoke_walk(const WalkParams& wp, bool launch) {
        if (stage == STAGE_A_PROD_DP) {
            switch (kind) {
                case EngineKind::P384_1T_SOLINAS:
                    return dispatch_1t_stage<P384Solinas1T, STAGE_A_PROD_DP, MODE_RHO_Z2>(grid, geom, w12_1t.d, data->j_p384_std.view_1t(), wp, launch);
                case EngineKind::P384_1T_MONT128:
                    return dispatch_1t_stage<P384Mont1281T, STAGE_A_PROD_DP, MODE_RHO_Z2>(grid, geom, w12_1t.d, data->j_p384_mont.view_1t(), wp, launch);
                case EngineKind::P384_1T_CIOS:
                    return dispatch_1t_stage<P384Cios1T,    STAGE_A_PROD_DP, MODE_RHO_Z2>(grid, geom, w12_1t.d, data->j_p384_mont.view_1t(), wp, launch);
                case EngineKind::P384_2T_SOLINAS:
                    return dispatch_2t_stage<P384Solinas2T, STAGE_A_PROD_DP, MODE_RHO_Z2>(grid, geom, w12_2t.d, data->j_p384_std.view_2t(), wp, launch);
                case EngineKind::P384_2T_MONT128:
                    return dispatch_2t_stage<P384Mont1282T, STAGE_A_PROD_DP, MODE_RHO_Z2>(grid, geom, w12_2t.d, data->j_p384_mont.view_2t(), wp, launch);
                case EngineKind::ED448_1T_KAR:
                    return dispatch_1t_stage<Ed448Kar1T,    STAGE_A_PROD_DP, MODE_RHO_Z2>(grid, geom, w14_1t.d, data->j_ed_std.view_1t(), wp, launch);
                case EngineKind::ED448_1T_MONT224:
                    return dispatch_1t_stage<Ed448Mont2241T,STAGE_A_PROD_DP, MODE_RHO_Z2>(grid, geom, w14_1t.d, data->j_ed_mont.view_1t(), wp, launch);
                case EngineKind::ED448_2T_KAR:
                    return dispatch_2t_stage<Ed448Kar2T,    STAGE_A_PROD_DP, MODE_RHO_Z2>(grid, geom, w14_2t.d, data->j_ed_std.view_2t(), wp, launch);
                case EngineKind::ED448_2T_MONT224:
                    return dispatch_2t_stage<Ed448Mont2242T,STAGE_A_PROD_DP, MODE_RHO_Z2>(grid, geom, w14_2t.d, data->j_ed_mont.view_2t(), wp, launch);
                case EngineKind::BLS381_1T_CIOS:
                    return dispatch_1t_stage<Bls381Cios1T,  STAGE_A_PROD_DP, MODE_RHO_Z6>(grid, geom, w12_1t.d, data->j_bls_mont.view_1t(), wp, launch);
                case EngineKind::BLS381_2T_CIOS:
                    return dispatch_2t_stage<Bls381Cios2T,  STAGE_A_PROD_DP, MODE_RHO_Z6>(grid, geom, w12_2t.d, data->j_bls_mont.view_2t(), wp, launch);
            }
        } else if (stage == STAGE_B_CNT_CONFIRM) {
            switch (kind) {
                case EngineKind::P384_1T_SOLINAS:
                    return dispatch_1t_abc<P384Solinas1T, STAGE_B_CNT_CONFIRM, MODE_RHO_Z2>(grid, geom, w12_1t.d, data->j_p384_std.view_1t(), wp, launch);
                case EngineKind::P384_2T_SOLINAS:
                    return dispatch_2t_abc<P384Solinas2T, STAGE_B_CNT_CONFIRM, MODE_RHO_Z2>(grid, geom, w12_2t.d, data->j_p384_std.view_2t(), wp, launch);
                case EngineKind::ED448_1T_KAR:
                    return dispatch_1t_abc<Ed448Kar1T,    STAGE_B_CNT_CONFIRM, MODE_RHO_Z2>(grid, geom, w14_1t.d, data->j_ed_std.view_1t(), wp, launch);
                case EngineKind::ED448_2T_KAR:
                    return dispatch_2t_abc<Ed448Kar2T,    STAGE_B_CNT_CONFIRM, MODE_RHO_Z2>(grid, geom, w14_2t.d, data->j_ed_std.view_2t(), wp, launch);
                case EngineKind::BLS381_1T_CIOS:
                    return dispatch_1t_abc<Bls381Cios1T,  STAGE_B_CNT_CONFIRM, MODE_RHO_Z6>(grid, geom, w12_1t.d, data->j_bls_mont.view_1t(), wp, launch);
                case EngineKind::BLS381_2T_CIOS:
                    return dispatch_2t_abc<Bls381Cios2T,  STAGE_B_CNT_CONFIRM, MODE_RHO_Z6>(grid, geom, w12_2t.d, data->j_bls_mont.view_2t(), wp, launch);
                default: break;
            }
        } else {
            switch (kind) {
                case EngineKind::P384_1T_SOLINAS:
                    return dispatch_1t_abc<P384Solinas1T, STAGE_C_BARE_WALK, MODE_RHO_Z2>(grid, geom, w12_1t.d, data->j_p384_std.view_1t(), wp, launch);
                case EngineKind::P384_2T_SOLINAS:
                    return dispatch_2t_abc<P384Solinas2T, STAGE_C_BARE_WALK, MODE_RHO_Z2>(grid, geom, w12_2t.d, data->j_p384_std.view_2t(), wp, launch);
                case EngineKind::ED448_1T_KAR:
                    return dispatch_1t_abc<Ed448Kar1T,    STAGE_C_BARE_WALK, MODE_RHO_Z2>(grid, geom, w14_1t.d, data->j_ed_std.view_1t(), wp, launch);
                case EngineKind::ED448_2T_KAR:
                    return dispatch_2t_abc<Ed448Kar2T,    STAGE_C_BARE_WALK, MODE_RHO_Z2>(grid, geom, w14_2t.d, data->j_ed_std.view_2t(), wp, launch);
                case EngineKind::BLS381_1T_CIOS:
                    return dispatch_1t_abc<Bls381Cios1T,  STAGE_C_BARE_WALK, MODE_RHO_Z6>(grid, geom, w12_1t.d, data->j_bls_mont.view_1t(), wp, launch);
                case EngineKind::BLS381_2T_CIOS:
                    return dispatch_2t_abc<Bls381Cios2T,  STAGE_C_BARE_WALK, MODE_RHO_Z6>(grid, geom, w12_2t.d, data->j_bls_mont.view_2t(), wp, launch);
                default: break;
            }
        }
        std::fprintf(stderr, "Unsupported stage/engine combo\n");
        std::exit(2);
    }

    void invoke_confirm(const WalkParams& wp, u32 max_len = 64u) {
        switch (kind) {
            case EngineKind::P384_1T_SOLINAS:
                launch_confirm_cycles<P384Solinas1T>(w12_1t.d, data->j_p384_std.view_1t(), wp, max_len); break;
            case EngineKind::P384_1T_MONT128:
            case EngineKind::P384_1T_CIOS:
                launch_confirm_cycles<P384Mont1281T>(w12_1t.d, data->j_p384_mont.view_1t(), wp, max_len); break;
            case EngineKind::P384_2T_SOLINAS:
                launch_confirm_cycles<P384Solinas1T>(w12_2t.d, data->j_p384_std.view_1t(), wp, max_len); break;
            case EngineKind::P384_2T_MONT128:
                launch_confirm_cycles<P384Mont1281T>(w12_2t.d, data->j_p384_mont.view_1t(), wp, max_len); break;
            case EngineKind::ED448_1T_KAR:
                launch_confirm_cycles<Ed448Kar1T>(w14_1t.d, data->j_ed_std.view_1t(), wp, max_len); break;
            case EngineKind::ED448_1T_MONT224:
                launch_confirm_cycles<Ed448Mont2241T>(w14_1t.d, data->j_ed_mont.view_1t(), wp, max_len); break;
            case EngineKind::ED448_2T_KAR:
                launch_confirm_cycles<Ed448Kar1T>(w14_2t.d, data->j_ed_std.view_1t(), wp, max_len); break;
            case EngineKind::ED448_2T_MONT224:
                launch_confirm_cycles<Ed448Mont2241T>(w14_2t.d, data->j_ed_mont.view_1t(), wp, max_len); break;
            case EngineKind::BLS381_1T_CIOS:
                launch_confirm_cycles<Bls381Cios1T>(w12_1t.d, data->j_bls_mont.view_1t(), wp, max_len); break;
            case EngineKind::BLS381_2T_CIOS:
                launch_confirm_cycles<Bls381Cios1T>(w12_2t.d, data->j_bls_mont.view_1t(), wp, max_len); break;
        }
    }

    // Run `total_steps` steps per walker in chunks of `chunk_steps` (running k_confirm_cycles if stage != C)
    double run_timed(u32 total_steps, u32 chunk_steps, u32 dp_mask, u32 brent_period,
                     NvmlMonitor& nvml, NvmlSample& nvs, bool record_1hz = false) {
        rt.reset_counters();
        cudaEvent_t ev0, ev1;
        WALK_CUDA_CHECK(cudaEventCreate(&ev0));
        WALK_CUDA_CHECK(cudaEventCreate(&ev1));
        WALK_CUDA_CHECK(cudaDeviceSynchronize());

        nvml.start_window(record_1hz ? 1000 : 50, record_1hz);
        WALK_CUDA_CHECK(cudaEventRecord(ev0));
        u32 done = 0;
        while (done < total_steps) {
            u32 c = std::min(chunk_steps, total_steps - done);
            WalkParams wp{};
            wp.n_walkers = n_walkers;
            wp.k_mask = data->K - 1u;
            wp.dp_mask = dp_mask;
            wp.dp_cap = rt.dp_cap;
            wp.suspect_cap = rt.suspect_cap;
            wp.step_base = step_cursor;
            wp.n_steps = c;
            wp.brent_snap_period = brent_period;
            wp.dp_buf = rt.d_dp;
            wp.suspect_buf = rt.d_suspect;
            wp.counters = rt.d_cnt;
            wp.m_batch = static_cast<u32>(geom.m_batch);

            invoke_walk(wp, true);
            if (stage != STAGE_C_BARE_WALK) {
                invoke_confirm(wp, 32u);
            }
            step_cursor += c;
            done += c;
        }
        WALK_CUDA_CHECK(cudaEventRecord(ev1));
        WALK_CUDA_CHECK(cudaEventSynchronize(ev1));
        nvs = nvml.stop_window();
        float ms = 0.0f;
        WALK_CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        WALK_CUDA_CHECK(cudaEventDestroy(ev0));
        WALK_CUDA_CHECK(cudaEventDestroy(ev1));
        return static_cast<double>(ms);
    }
};

// ============================================================================
// Inline Independent 64/64 32-Byte std::memcmp CPU DP Replay Gate
// ============================================================================

struct InlineReplaySummary {
    int checked = 0;
    int passed = 0;
    u32 emitted = 0;
    u32 overflow = 0;
    int malformed = 0;
    bool gate_ok = false;
};

static InlineReplaySummary run_inline_dp_replay_64(
        EngineKind kind, const GeomSpec& geom, int num_sms, const CurveBenchData& cdata) {
    InlineReplaySummary out{};
    EngineSession ses;
    ses.setup(kind, geom, STAGE_A_PROD_DP, num_sms, cdata, 65536u, 65536u);

    std::string curve = engine_curve(kind);
    bool mont = engine_is_mont(kind);
    const u32 n_steps = 48u;
    const u32 dp_mask = 0x3FFFu; // 1 in 16384 -> ~500-2000 DPs cleanly across all walkers
    const u32 brent_period = 16u;

    WalkParams wp{};
    wp.n_walkers = ses.n_walkers;
    wp.k_mask = cdata.K - 1u;
    wp.dp_mask = dp_mask;
    wp.dp_cap = ses.rt.dp_cap;
    wp.suspect_cap = ses.rt.suspect_cap;
    wp.step_base = 0u;
    wp.n_steps = n_steps;
    wp.brent_snap_period = brent_period;
    wp.dp_buf = ses.rt.d_dp;
    wp.suspect_buf = ses.rt.d_suspect;
    wp.counters = ses.rt.d_cnt;
    wp.m_batch = static_cast<u32>(geom.m_batch);

    ses.invoke_walk(wp, true);
    WALK_CUDA_CHECK(cudaDeviceSynchronize());
    auto cnt = ses.rt.read_counters();
    out.emitted = cnt.dp_emitted;
    out.overflow = cnt.dp_overflow;
    if (cnt.dp_emitted < 64u || cnt.dp_overflow != 0u) return out;

    auto dps = ses.rt.download_dps(cnt.dp_emitted);
    int limit = std::min(64, static_cast<int>(dps.size()));
    for (int i = 0; i < limit; ++i) {
        const DpRecord& got = dps[i];
        u32 got_step = got.step_or_dist_lo;
        if (got.walker_id >= ses.n_walkers || got_step == 0u || got_step > n_steps ||
            (got.x0 & dp_mask) != 0u) {
            ++out.malformed;
            continue;
        }
        DpRecord exp{};
        bool found = false;
        if (curve == "nist_p384") {
            auto p = mont ? cdata.p384_w_mont[got.walker_id] : cdata.p384_w_std[got.walker_id];
            const auto& tbl = mont ? cdata.p384_tbl_mont : cdata.p384_tbl_std;
            u32 meta = 0u;
            p384_ec_cpu::CpuStepResult sr{};
            for (u32 st = 1u; st <= got_step; ++st) {
                sr = p384_ec_cpu::cpu_step_p384(p, meta, got.walker_id, st, tbl, cdata.K - 1u,
                                                dp_mask, mont, false, true, brent_period);
            }
            auto p_chk = mont ? p384_ec_cpu::p384::from_mont_pt(p) : p;
            if (sr.emitted_dp && p384_ec_cpu::p384::is_on_curve(p_chk) && ((p.y.v[0] & 1u) == 0u)) {
                exp = sr.dp;
                found = true;
            }
        } else if (curve == "ed448") {
            auto p = mont ? cdata.ed448_w_mont[got.walker_id] : cdata.ed448_w_std[got.walker_id];
            const auto& tbl = mont ? cdata.ed448_tbl_mont : cdata.ed448_tbl_std;
            u32 meta = 0u;
            p384_ec_cpu::CpuStepResult sr{};
            for (u32 st = 1u; st <= got_step; ++st) {
                sr = p384_ec_cpu::cpu_step_ed448(p, meta, got.walker_id, st, tbl, cdata.K - 1u,
                                                 dp_mask, mont, false, true, brent_period);
            }
            auto p_chk = mont ? p384_ec_cpu::ed448::from_mont_pt(p) : p;
            if (sr.emitted_dp && p384_ec_cpu::ed448::is_on_sw(p_chk) && ((p.y.v[0] & 1u) == 0u)) {
                exp = sr.dp;
                found = true;
            }
        } else {
            auto p = cdata.bls_w_mont[got.walker_id];
            u32 meta = 0u;
            p384_ec_cpu::CpuStepResult sr{};
            for (u32 st = 1u; st <= got_step; ++st) {
                sr = p384_ec_cpu::cpu_step_bls381(p, meta, got.walker_id, st, cdata.bls_tbl_mont, cdata.K - 1u,
                                                  dp_mask, false, true, brent_period);
            }
            auto p_chk = p384_ec_cpu::bls381::from_mont_pt(p);
            if (sr.emitted_dp && p384_ec_cpu::bls381::is_on_curve_std(p_chk) && ((p.y.v[0] & 1u) == 0u)) {
                exp = sr.dp;
                found = true;
            }
        }
        ++out.checked;
        if (found && std::memcmp(&got, &exp, sizeof(DpRecord)) == 0) ++out.passed;
        else ++out.malformed;
    }
    out.gate_ok = (out.checked == 64 && out.passed == 64 && out.malformed == 0 && out.overflow == 0);
    return out;
}

// ============================================================================
// Geometry String Parser ("b384_k4_c1_m12")
// ============================================================================

static GeomSpec parse_geom(const std::string& s) {
    GeomSpec g{};
    if (std::sscanf(s.c_str(), "b%d_k%d_c%d_m%d", &g.bdim, &g.k_inv, &g.cta_per_sm, &g.m_batch) != 4) {
        std::fprintf(stderr, "Invalid geometry string '%s' (expected e.g. b384_k4_c1_m12)\n", s.c_str());
        std::exit(2);
    }
    return g;
}

static void thermal_warmup(int num_sms, const CurveBenchData& cdata, int warmup_sec) {
    if (warmup_sec <= 0) return;
    std::printf("Running %ds thermal warm-up burn-in...\n", warmup_sec);
    EngineSession ses;
    ses.setup(EngineKind::P384_1T_SOLINAS, GeomSpec{256, 4, 1, 12}, STAGE_A_PROD_DP, num_sms, cdata);
    NvmlMonitor dummy_nvml;
    NvmlSample dummy_s{};
    auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < warmup_sec) {
        ses.run_timed(64u, 64u, (1u << 22) - 1u, 32u, dummy_nvml, dummy_s, false);
    }
}

// ============================================================================
// MODE 1: Geometry & L2-Residency Sweep (`--mode sweep`)
// ============================================================================

static int run_mode_sweep(const cudaDeviceProp& prop, int runtime_ver, int driver_ver,
                          NvmlMonitor& nvml, const std::string& out_json, int warmup_sec,
                          double ops_scale) {
    const int num_sms = prop.multiProcessorCount;
    CurveBenchData cdata;
    cdata.init_tables(16384u, true, true, true);
    // Max walkers needed across sweep: num_sms * 512 * 16 (for 1T) or num_sms * 256 * 20 (for 2T)
    u32 max_w = static_cast<u32>(num_sms) * 512u * 16u;
    cdata.ensure_walkers(max_w, true, true, true);

    thermal_warmup(num_sms, cdata, warmup_sec);

    struct SweepEntry {
        EngineKind eng;
        GeomSpec geom;
        KernelMeta km;
        double l2_mib;
        double gits;
        double power_w;
        double clock_mhz;
        double temp_c;
        double eff_mits_w;
        u32 dp_emitted;
        u32 dp_overflow;
    };

    std::vector<std::pair<EngineKind, GeomSpec>> plan;
    auto add_1t_geoms = [&](EngineKind e, bool include_b512_m12) {
        for (int m : {8, 12, 16}) plan.push_back({e, GeomSpec{256, 4, 1, m}});
        for (int m : {8, 12, 16}) plan.push_back({e, GeomSpec{256, 2, 1, m}});
        for (int m : {8, 12, 16}) plan.push_back({e, GeomSpec{384, 4, 1, m}});
        plan.push_back({e, GeomSpec{512, 4, 1, 8}});
        plan.push_back({e, GeomSpec{512, 2, 1, 8}});
        if (include_b512_m12) {
            plan.push_back({e, GeomSpec{512, 4, 1, 12}});
            plan.push_back({e, GeomSpec{512, 2, 1, 12}});
        }
    };
    auto add_2t_geoms = [&](EngineKind e, bool include_c2) {
        for (int m : {8, 12, 16}) plan.push_back({e, GeomSpec{256, 4, 1, m}});
        for (int m : {8, 12, 16}) plan.push_back({e, GeomSpec{256, 2, 1, m}});
        for (int m : {8, 12, 16, 20}) plan.push_back({e, GeomSpec{384, 4, 1, m}});
        for (int m : {8, 12, 16, 20}) plan.push_back({e, GeomSpec{512, 4, 1, m}});
        for (int m : {8, 12, 16}) plan.push_back({e, GeomSpec{512, 2, 1, m}});
        if (include_c2) {
            for (int m : {8, 12}) plan.push_back({e, GeomSpec{256, 4, 2, m}});
        }
    };

    add_1t_geoms(EngineKind::P384_1T_SOLINAS, true);
    add_1t_geoms(EngineKind::P384_1T_MONT128, false);
    add_2t_geoms(EngineKind::P384_2T_SOLINAS, true);
    add_2t_geoms(EngineKind::P384_2T_MONT128, true);
    add_1t_geoms(EngineKind::ED448_1T_KAR, false);
    add_2t_geoms(EngineKind::ED448_2T_KAR, false);
    add_1t_geoms(EngineKind::BLS381_1T_CIOS, false);
    add_2t_geoms(EngineKind::BLS381_2T_CIOS, true);

    std::vector<SweepEntry> rows;
    const u32 dp_mask = (1u << 22) - 1u;

    std::printf("\n=== Phase 2 Geometry & L2-Residency Sweep (Stage A Production, K=16384) ===\n");
    std::printf("%-22s %-15s | %4s %5s %3s %5s | %6s | %8s | %6s %5s %5s | %s\n",
                "Engine", "Geometry", "Regs", "Spill", "W/S", "SMEM", "L2 MiB",
                "G it/s", "M/s/W", "P(W)", "Clk", "Ovf");
    std::printf("-------------------------------------------------------------------------------------------------------------\n");

    for (const auto& item : plan) {
        EngineKind e = item.first;
        GeomSpec g = item.second;
        EngineSession ses;
        ses.setup(e, g, STAGE_A_PROD_DP, num_sms, cdata);

        // Aim ~400-800 ms per sweep point (scaled by ops_scale)
        u32 target_steps = std::max(128u, static_cast<u32>((400000000.0 * ops_scale) / ses.n_walkers));
        target_steps = ((target_steps + 127u) / 128u) * 128u;
        if (target_steps > 2048u) target_steps = 2048u;

        // 1 quick warmup launch
        NvmlSample nvs_w{};
        ses.run_timed(64u, 64u, dp_mask, 16u, nvml, nvs_w, false);

        // 3 timed runs, take median
        std::vector<double> thrs, pwrs, clks, tmps;
        u32 last_dp = 0, last_ovf = 0;
        for (int r = 0; r < 3; ++r) {
            NvmlSample nvs{};
            double ms = ses.run_timed(target_steps, 512u, dp_mask, 16u, nvml, nvs, false);
            double ops = static_cast<double>(ses.n_walkers) * static_cast<double>(target_steps);
            thrs.push_back(ops / (ms * 1e6));
            if (nvs.samples > 0) {
                pwrs.push_back(nvs.power_w);
                clks.push_back(nvs.sm_clock_mhz);
                tmps.push_back(nvs.temp_c);
            }
            auto cnt = ses.rt.read_counters();
            last_dp = cnt.dp_emitted;
            last_ovf = cnt.dp_overflow;
        }
        double gits = compute_stats(thrs).median;
        double pw = pwrs.empty() ? 0.0 : compute_stats(pwrs).median;
        double ck = clks.empty() ? 0.0 : compute_stats(clks).median;
        double tp = tmps.empty() ? 0.0 : compute_stats(tmps).median;
        double eff = (pw > 0.0) ? (gits * 1000.0 / pw) : 0.0;
        double l2 = walker_state_mib(e, ses.n_walkers);

        std::printf("%-22s %-15s | %4d %5zu %3d %5zu | %6.1f | %8.4f | %6.2f %5.1f %5.0f | %u\n",
                    engine_name(e).c_str(), g.tag().c_str(),
                    ses.kmeta.regs, ses.kmeta.local_bytes, ses.kmeta.active_warps_per_sm,
                    ses.kmeta.dynamic_smem_bytes, l2, gits, eff, pw, ck, last_ovf);
        std::fflush(stdout);

        rows.push_back(SweepEntry{e, g, ses.kmeta, l2, gits, pw, ck, tp, eff, last_dp, last_ovf});
    }

    if (!out_json.empty()) {
        std::ostringstream oss;
        oss << std::fixed;
        oss << "{\n";
        oss << "  \"schema_version\": \"phase2_walk_sweep_v1\",\n";
        oss << "  \"gpu\": {\n";
        oss << "    \"name\": \"" << json_escape(prop.name) << "\",\n";
        oss << "    \"compute_capability\": \"sm_" << prop.major << prop.minor << "\",\n";
        oss << "    \"multiprocessors\": " << num_sms << ",\n";
        oss << "    \"l2_cache_mib\": " << std::setprecision(1) << (prop.l2CacheSize / (1024.0 * 1024.0)) << ",\n";
        oss << "    \"cuda_runtime_version\": " << runtime_ver << ",\n";
        oss << "    \"cuda_driver_version\": " << driver_ver << "\n";
        oss << "  },\n";
        oss << "  \"entries\": [\n";
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& r = rows[i];
            oss << "    {\"engine\": \"" << engine_name(r.eng)
                << "\", \"curve\": \"" << engine_curve(r.eng)
                << "\", \"threads_per_elem\": " << engine_tpe(r.eng)
                << ", \"geometry\": \"" << r.geom.tag()
                << "\", \"bdim\": " << r.geom.bdim
                << ", \"k_inv\": " << r.geom.k_inv
                << ", \"cta_per_sm\": " << r.geom.cta_per_sm
                << ", \"m_batch\": " << r.geom.m_batch
                << ", \"regs_per_thread\": " << r.km.regs
                << ", \"local_bytes\": " << r.km.local_bytes
                << ", \"dynamic_smem_bytes\": " << r.km.dynamic_smem_bytes
                << ", \"active_blocks_per_sm\": " << r.km.active_blocks_per_sm
                << ", \"active_warps_per_sm\": " << r.km.active_warps_per_sm
                << ", \"l2_state_mib\": " << std::setprecision(2) << r.l2_mib
                << ", \"median_gits\": " << std::setprecision(6) << r.gits
                << ", \"median_power_w\": " << std::setprecision(2) << r.power_w
                << ", \"median_sm_clock_mhz\": " << std::setprecision(1) << r.clock_mhz
                << ", \"median_temp_c\": " << std::setprecision(1) << r.temp_c
                << ", \"efficiency_mits_per_w\": " << std::setprecision(4) << r.eff_mits_w
                << ", \"dp_emitted\": " << r.dp_emitted
                << ", \"dp_overflow\": " << r.dp_overflow << "}"
                << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        oss << "  ]\n";
        oss << "}\n";
        std::ofstream ofs(out_json, std::ios::binary);
        ofs << oss.str();
        std::printf("\nSaved sweep JSON to: %s\n", out_json.c_str());
    }
    return 0;
}

// ============================================================================
// MODE 2: 12-Permutation Balanced H1/H2 Walk Showdown (`--mode showdown`)
// ============================================================================

struct WalkTrial {
    int trial_idx = 0;
    int order_pos = 0;
    double elapsed_ms = 0.0;
    double gits = 0.0;
    u32 dp_emitted = 0;
    u32 dp_overflow = 0;
    NvmlSample nvml{};
};

struct WalkVariantSummary {
    std::string id;
    std::string curve;
    int tpe = 1;
    std::string stage_name;
    GeomSpec geom;
    u32 grid = 0;
    u32 n_walkers = 0;
    u32 steps_per_trial = 0;
    double l2_mib = 0.0;
    KernelMeta km{};
    std::vector<WalkTrial> trials;
    SummaryStats stats{};
    double power_w_med = 0.0;
    double temp_c_med = 0.0;
    double clk_mhz_med = 0.0;
    double eff_mits_w = 0.0;
    u64 total_dp_overflow = 0;
};

struct ShowdownItem {
    WalkVariantSummary sum;
    EngineSession ses;
};

static void run_balanced_12_group(
        const std::string& label, std::vector<ShowdownItem>& items,
        u32 dp_mask, NvmlMonitor& nvml) {
    const int k = static_cast<int>(items.size());
    auto orders = make_balanced_12_orders(k);

    // Quick 1-launch warmup of each variant
    for (auto& it : items) {
        NvmlSample dummy{};
        it.ses.run_timed(128u, 128u, dp_mask, 16u, nvml, dummy, false);
    }

    std::printf("\n=== Balanced 2x6=12 Group: %s (%d variants) ===\n", label.c_str(), k);
    for (int t = 0; t < 12; ++t) {
        for (int pos = 0; pos < k; ++pos) {
            auto& it = items[orders[t][pos]];
            NvmlSample nvs{};
            double ms = it.ses.run_timed(it.sum.steps_per_trial, 512u, dp_mask, 16u, nvml, nvs, false);
            double ops = static_cast<double>(it.sum.n_walkers) * static_cast<double>(it.sum.steps_per_trial);
            double gits = ops / (ms * 1e6);
            auto cnt = it.ses.rt.read_counters();
            it.sum.total_dp_overflow += cnt.dp_overflow;
            it.sum.trials.push_back(WalkTrial{t, pos, ms, gits, cnt.dp_emitted, cnt.dp_overflow, nvs});
        }
    }

    for (auto& it : items) {
        std::vector<double> thrs, pwrs, tmps, clks;
        for (const auto& tr : it.sum.trials) {
            thrs.push_back(tr.gits);
            if (tr.nvml.samples > 0) {
                pwrs.push_back(tr.nvml.power_w);
                tmps.push_back(tr.nvml.temp_c);
                clks.push_back(tr.nvml.sm_clock_mhz);
            }
        }
        it.sum.stats = compute_stats(thrs);
        if (!pwrs.empty()) {
            it.sum.power_w_med = compute_stats(pwrs).median;
            it.sum.temp_c_med  = compute_stats(tmps).median;
            it.sum.clk_mhz_med = compute_stats(clks).median;
            if (it.sum.power_w_med > 0.0) {
                it.sum.eff_mits_w = (it.sum.stats.median * 1000.0) / it.sum.power_w_med;
            }
        }
        std::printf("  %-26s (%-15s) | med=%7.4f G it/s (IQR=%6.4f, CV=%4.2f%%) | regs=%3d spill=%3zuB | P=%5.1fW clk=%4.0fMHz eff=%6.2f M/s/W | ovf=%llu\n",
                    it.sum.id.c_str(), it.sum.geom.tag().c_str(),
                    it.sum.stats.median, it.sum.stats.iqr, it.sum.stats.cv_pct,
                    it.sum.km.regs, it.sum.km.local_bytes,
                    it.sum.power_w_med, it.sum.clk_mhz_med, it.sum.eff_mits_w,
                    static_cast<unsigned long long>(it.sum.total_dp_overflow));
    }
}

static void write_variant_json(std::ostringstream& oss, const WalkVariantSummary& v) {
    oss << "    {\n";
    oss << "      \"id\": \"" << v.id << "\",\n";
    oss << "      \"curve\": \"" << v.curve << "\",\n";
    oss << "      \"threads_per_elem\": " << v.tpe << ",\n";
    oss << "      \"stage\": \"" << v.stage_name << "\",\n";
    oss << "      \"geometry\": \"" << v.geom.tag() << "\",\n";
    oss << "      \"bdim\": " << v.geom.bdim << ",\n";
    oss << "      \"k_inv\": " << v.geom.k_inv << ",\n";
    oss << "      \"cta_per_sm\": " << v.geom.cta_per_sm << ",\n";
    oss << "      \"m_batch\": " << v.geom.m_batch << ",\n";
    oss << "      \"grid_blocks\": " << v.grid << ",\n";
    oss << "      \"n_walkers\": " << v.n_walkers << ",\n";
    oss << "      \"steps_per_trial\": " << v.steps_per_trial << ",\n";
    oss << "      \"l2_state_mib\": " << std::setprecision(2) << v.l2_mib << ",\n";
    oss << "      \"regs_per_thread\": " << v.km.regs << ",\n";
    oss << "      \"local_bytes\": " << v.km.local_bytes << ",\n";
    oss << "      \"dynamic_smem_bytes\": " << v.km.dynamic_smem_bytes << ",\n";
    oss << "      \"active_blocks_per_sm\": " << v.km.active_blocks_per_sm << ",\n";
    oss << "      \"active_warps_per_sm\": " << v.km.active_warps_per_sm << ",\n";
    oss << "      \"median_gits\": " << std::setprecision(6) << v.stats.median << ",\n";
    oss << "      \"mean_gits\": " << std::setprecision(6) << v.stats.mean << ",\n";
    oss << "      \"iqr_gits\": " << std::setprecision(6) << v.stats.iqr << ",\n";
    oss << "      \"cv_pct\": " << std::setprecision(4) << v.stats.cv_pct << ",\n";
    oss << "      \"min_gits\": " << std::setprecision(6) << v.stats.min_v << ",\n";
    oss << "      \"max_gits\": " << std::setprecision(6) << v.stats.max_v << ",\n";
    oss << "      \"median_power_w\": " << std::setprecision(2) << v.power_w_med << ",\n";
    oss << "      \"median_temp_c\": " << std::setprecision(1) << v.temp_c_med << ",\n";
    oss << "      \"median_sm_clock_mhz\": " << std::setprecision(1) << v.clk_mhz_med << ",\n";
    oss << "      \"efficiency_mits_per_w\": " << std::setprecision(4) << v.eff_mits_w << ",\n";
    oss << "      \"total_dp_overflow\": " << v.total_dp_overflow << ",\n";
    oss << "      \"trials\": [\n";
    for (size_t i = 0; i < v.trials.size(); ++i) {
        const auto& tr = v.trials[i];
        oss << "        {\"trial\": " << tr.trial_idx
            << ", \"order_pos\": " << tr.order_pos
            << ", \"elapsed_ms\": " << std::setprecision(4) << tr.elapsed_ms
            << ", \"gits\": " << std::setprecision(6) << tr.gits
            << ", \"dp_emitted\": " << tr.dp_emitted
            << ", \"dp_overflow\": " << tr.dp_overflow
            << ", \"power_w\": " << std::setprecision(2) << tr.nvml.power_w
            << ", \"temp_c\": " << std::setprecision(1) << tr.nvml.temp_c
            << ", \"sm_clock_mhz\": " << std::setprecision(1) << tr.nvml.sm_clock_mhz
            << ", \"nvml_samples\": " << tr.nvml.samples << "}"
            << (i + 1 < v.trials.size() ? "," : "") << "\n";
    }
    oss << "      ]\n";
    oss << "    }";
}

static void write_comparisons_json(std::ostringstream& oss, const std::vector<PairComparison>& comps) {
    oss << "  \"paired_comparisons\": [\n";
    for (size_t i = 0; i < comps.size(); ++i) {
        const auto& c = comps[i];
        oss << "    {\n";
        oss << "      \"name\": \"" << c.name << "\",\n";
        oss << "      \"proposal\": \"" << c.prop_id << "\",\n";
        oss << "      \"control\": \"" << c.ctrl_id << "\",\n";
        oss << "      \"median_delta_pct\": " << std::setprecision(4) << c.median_delta_pct << ",\n";
        oss << "      \"mean_delta_pct\": " << std::setprecision(4) << c.mean_delta_pct << ",\n";
        oss << "      \"ci99_lo_pct\": " << std::setprecision(4) << c.ci99_lo_pct << ",\n";
        oss << "      \"ci99_hi_pct\": " << std::setprecision(4) << c.ci99_hi_pct << ",\n";
        oss << "      \"sign_test_S\": " << c.sign_wins << ",\n";
        oss << "      \"sign_test_n\": " << c.n_trials << ",\n";
        oss << "      \"sign_test_p_two_sided\": " << std::setprecision(6) << c.sign_p_two_sided << ",\n";
        oss << "      \"wilcoxon_W_plus\": " << std::setprecision(2) << c.wilcoxon_w_plus << ",\n";
        oss << "      \"wilcoxon_p_two_sided\": " << std::setprecision(6) << c.wilcoxon_p_two_sided << "\n";
        oss << "    }" << (i + 1 < comps.size() ? "," : "") << "\n";
    }
    oss << "  ]\n";
}

struct ShowdownGeoms {
    GeomSpec p384_1t{512, 2, 1, 8};
    GeomSpec p384_1t_mont{256, 2, 1, 12};
    GeomSpec p384_2t{512, 2, 1, 12};
    GeomSpec ed448_1t{256, 2, 1, 12};
    GeomSpec ed448_2t{512, 2, 1, 16};
    GeomSpec bls_1t{256, 2, 1, 16};
    GeomSpec bls_2t{512, 2, 1, 16};
};

static int run_mode_showdown(
        const cudaDeviceProp& prop, int runtime_ver, int driver_ver,
        NvmlMonitor& nvml, const std::string& out_json, int warmup_sec,
        const ShowdownGeoms& sg, double trial_target_ops_scale,
        bool p384_only = false) {
    const int num_sms = prop.multiProcessorCount;
    CurveBenchData cdata;
    cdata.init_tables(16384u, true, !p384_only, !p384_only);
    u32 max_w = static_cast<u32>(num_sms) * 512u * 20u;
    cdata.ensure_walkers(max_w, true, !p384_only, !p384_only);
    thermal_warmup(num_sms, cdata, warmup_sec);

    const u32 dp_mask = (1u << 22) - 1u;
    std::vector<WalkVariantSummary> all_variants;
    std::vector<PairComparison> all_comps;
    std::mt19937_64 boot_rng(20261215ull);

    auto extract_gits = [](const WalkVariantSummary& v) {
        std::vector<double> r;
        for (const auto& t : v.trials) r.push_back(t.gits);
        return r;
    };

    auto mk_item = [&](EngineKind e, const GeomSpec& g, double target_ops) {
        ShowdownItem it;
        it.ses.setup(e, g, STAGE_A_PROD_DP, num_sms, cdata);
        u32 steps = std::max(64u, static_cast<u32>(target_ops / static_cast<double>(it.ses.n_walkers)));
        steps = ((steps + 63u) / 64u) * 64u;
        it.sum.id = engine_name(e);
        it.sum.curve = engine_curve(e);
        it.sum.tpe = engine_tpe(e);
        it.sum.stage_name = "stage_a_prod_dp";
        it.sum.geom = g;
        it.sum.grid = it.ses.grid;
        it.sum.n_walkers = it.ses.n_walkers;
        it.sum.steps_per_trial = steps;
        it.sum.l2_mib = walker_state_mib(e, it.ses.n_walkers);
        it.sum.km = it.ses.kmeta;
        return it;
    };

    // 1. NIST P-384 (5 variants x 12 balanced trials)
    {
        double ops = 1.0e9 * trial_target_ops_scale; // ~1.0-1.5s/trial
        std::vector<ShowdownItem> grp;
        grp.push_back(mk_item(EngineKind::P384_1T_SOLINAS, sg.p384_1t, ops));
        grp.push_back(mk_item(EngineKind::P384_1T_MONT128, sg.p384_1t_mont, ops));
        grp.push_back(mk_item(EngineKind::P384_1T_CIOS,    sg.p384_1t_mont, ops));
        grp.push_back(mk_item(EngineKind::P384_2T_SOLINAS, sg.p384_2t, ops));
        grp.push_back(mk_item(EngineKind::P384_2T_MONT128, sg.p384_2t, ops));
        run_balanced_12_group("NIST P-384 Full Walk (Stage A)", grp, dp_mask, nvml);

        all_comps.push_back(compare_paired("p384_1t_solinas_vs_1t_mont128", grp[0].sum.id, extract_gits(grp[0].sum), grp[1].sum.id, extract_gits(grp[1].sum), boot_rng));
        all_comps.push_back(compare_paired("p384_1t_solinas_vs_1t_cios",    grp[0].sum.id, extract_gits(grp[0].sum), grp[2].sum.id, extract_gits(grp[2].sum), boot_rng));
        all_comps.push_back(compare_paired("p384_1t_mont128_vs_1t_cios",    grp[1].sum.id, extract_gits(grp[1].sum), grp[2].sum.id, extract_gits(grp[2].sum), boot_rng));
        all_comps.push_back(compare_paired("p384_2t_solinas_vs_1t_solinas", grp[3].sum.id, extract_gits(grp[3].sum), grp[0].sum.id, extract_gits(grp[0].sum), boot_rng));
        all_comps.push_back(compare_paired("p384_2t_mont128_vs_1t_mont128", grp[4].sum.id, extract_gits(grp[4].sum), grp[1].sum.id, extract_gits(grp[1].sum), boot_rng));
        all_comps.push_back(compare_paired("p384_2t_solinas_vs_2t_mont128", grp[3].sum.id, extract_gits(grp[3].sum), grp[4].sum.id, extract_gits(grp[4].sum), boot_rng));
        for (auto& g : grp) all_variants.push_back(std::move(g.sum));
    }

    // 2. Ed448 Goldilocks (4 variants x 12 balanced trials)
    if (!p384_only) {
        double ops = 7.5e8 * trial_target_ops_scale; // ~1.0-1.8s/trial
        std::vector<ShowdownItem> grp;
        grp.push_back(mk_item(EngineKind::ED448_1T_KAR,     sg.ed448_1t, ops));
        grp.push_back(mk_item(EngineKind::ED448_1T_MONT224, sg.ed448_1t, ops));
        grp.push_back(mk_item(EngineKind::ED448_2T_KAR,     sg.ed448_2t, ops));
        grp.push_back(mk_item(EngineKind::ED448_2T_MONT224, sg.ed448_2t, ops));
        run_balanced_12_group("Ed448 Goldilocks Full Walk (Stage A)", grp, dp_mask, nvml);

        all_comps.push_back(compare_paired("ed448_1t_kar_vs_1t_mont224", grp[0].sum.id, extract_gits(grp[0].sum), grp[1].sum.id, extract_gits(grp[1].sum), boot_rng));
        all_comps.push_back(compare_paired("ed448_2t_kar_vs_2t_mont224", grp[2].sum.id, extract_gits(grp[2].sum), grp[3].sum.id, extract_gits(grp[3].sum), boot_rng));
        all_comps.push_back(compare_paired("ed448_2t_kar_vs_1t_kar",     grp[2].sum.id, extract_gits(grp[2].sum), grp[0].sum.id, extract_gits(grp[0].sum), boot_rng));
        all_comps.push_back(compare_paired("ed448_2t_mont224_vs_1t_mont224", grp[3].sum.id, extract_gits(grp[3].sum), grp[1].sum.id, extract_gits(grp[1].sum), boot_rng));
        for (auto& g : grp) all_variants.push_back(std::move(g.sum));
    }

    // 3. BLS12-381 G1 Z/6 (2 variants x 12 balanced trials)
    if (!p384_only) {
        double ops = 7.0e8 * trial_target_ops_scale; // ~1.0-1.6s/trial
        std::vector<ShowdownItem> grp;
        grp.push_back(mk_item(EngineKind::BLS381_1T_CIOS, sg.bls_1t, ops));
        grp.push_back(mk_item(EngineKind::BLS381_2T_CIOS, sg.bls_2t, ops));
        run_balanced_12_group("BLS12-381 G1 Z/6 Full Walk (Stage A)", grp, dp_mask, nvml);

        all_comps.push_back(compare_paired("bls381_2t_vs_1t_cios_w4_z6", grp[1].sum.id, extract_gits(grp[1].sum), grp[0].sum.id, extract_gits(grp[0].sum), boot_rng));
        for (auto& g : grp) all_variants.push_back(std::move(g.sum));
    }

    std::printf("\n=== Paired 2x6=12 Comparisons (Sign Test + Exact Wilcoxon + 99%% Bootstrap CI) ===\n");
    for (const auto& c : all_comps) {
        std::printf("  %-34s : med %+7.2f%% (99%% CI [%+6.2f%%, %+6.2f%%]) | S=%2d/%d (p=%.6f) | W+=%5.1f (p=%.6f)\n",
                    c.name.c_str(), c.median_delta_pct, c.ci99_lo_pct, c.ci99_hi_pct,
                    c.sign_wins, c.n_trials, c.sign_p_two_sided, c.wilcoxon_w_plus, c.wilcoxon_p_two_sided);
    }

    if (!out_json.empty()) {
        std::ostringstream oss;
        oss << std::fixed;
        oss << "{\n";
        oss << "  \"schema_version\": \"phase2_walks_showdown_v1\",\n";
        oss << "  \"protocol\": \"2x6_12_balanced_counterbalanced_paired\",\n";
        oss << "  \"sign_test_rule\": \"exact_two_sided_binomial_S_ge_11_p_0.006348\",\n";
        oss << "  \"gpu\": {\n";
        oss << "    \"name\": \"" << json_escape(prop.name) << "\",\n";
        oss << "    \"compute_capability\": \"sm_" << prop.major << prop.minor << "\",\n";
        oss << "    \"multiprocessors\": " << num_sms << ",\n";
        oss << "    \"l2_cache_mib\": " << std::setprecision(1) << (prop.l2CacheSize / (1024.0 * 1024.0)) << ",\n";
        oss << "    \"memory_mib\": " << (prop.totalGlobalMem / (1024 * 1024)) << ",\n";
        oss << "    \"cuda_runtime_version\": " << runtime_ver << ",\n";
        oss << "    \"cuda_driver_version\": " << driver_ver << ",\n";
        oss << "    \"nvml_active\": " << (nvml.available() ? "true" : "false") << "\n";
        oss << "  },\n";
        oss << "  \"warmup_seconds\": " << warmup_sec << ",\n";
        oss << "  \"jump_table_K\": 16384,\n";
        oss << "  \"trials_per_variant\": 12,\n";
        oss << "  \"variants\": [\n";
        for (size_t i = 0; i < all_variants.size(); ++i) {
            write_variant_json(oss, all_variants[i]);
            oss << (i + 1 < all_variants.size() ? "," : "") << "\n";
        }
        oss << "  ],\n";
        write_comparisons_json(oss, all_comps);
        oss << "}\n";
        std::ofstream ofs(out_json, std::ios::binary);
        ofs << oss.str();
        std::printf("\nSaved showdown JSON to: %s\n", out_json.c_str());
    }
    return 0;
}

// ============================================================================
// MODE 3: 12-Permutation S_3 A/B/C Production Overhead + 64/64 memcmp Replay
// ============================================================================

static int run_mode_abc(
        const cudaDeviceProp& prop, int runtime_ver, int driver_ver,
        NvmlMonitor& nvml, const std::string& out_json, int warmup_sec,
        EngineKind p384_eng, const GeomSpec& p384_g,
        EngineKind ed448_eng, const GeomSpec& ed448_g,
        EngineKind bls_eng, const GeomSpec& bls_g,
        double trial_target_ops_scale) {
    const int num_sms = prop.multiProcessorCount;
    CurveBenchData cdata;
    cdata.init_tables(16384u, true, true, true);
    u32 max_w = static_cast<u32>(num_sms) * 512u * 20u;
    cdata.ensure_walkers(max_w, true, true, true);
    thermal_warmup(num_sms, cdata, warmup_sec);

    const u32 dp_mask = (1u << 22) - 1u;
    std::vector<WalkVariantSummary> all_variants;
    std::vector<PairComparison> all_comps;
    std::mt19937_64 boot_rng(20261215ull);

    struct AbcReplayRow {
        std::string curve;
        std::string engine;
        std::string geometry;
        InlineReplaySummary rep;
    };
    std::vector<AbcReplayRow> replays;

    auto extract_gits = [](const WalkVariantSummary& v) {
        std::vector<double> r;
        for (const auto& t : v.trials) r.push_back(t.gits);
        return r;
    };

    auto run_curve_abc = [&](const std::string& label, EngineKind eng, const GeomSpec& g, double target_ops) {
        std::vector<ShowdownItem> grp;
        const int stgs[3] = {STAGE_A_PROD_DP, STAGE_B_CNT_CONFIRM, STAGE_C_BARE_WALK};
        const char* sname[3] = {"stage_a_prod_dp", "stage_b_cnt_confirm", "stage_c_bare_walk"};
        for (int s = 0; s < 3; ++s) {
            ShowdownItem it;
            it.ses.setup(eng, g, stgs[s], num_sms, cdata);
            u32 steps = std::max(64u, static_cast<u32>(target_ops / static_cast<double>(it.ses.n_walkers)));
            steps = ((steps + 63u) / 64u) * 64u;
            it.sum.id = engine_name(eng) + "_" + sname[s];
            it.sum.curve = engine_curve(eng);
            it.sum.tpe = engine_tpe(eng);
            it.sum.stage_name = sname[s];
            it.sum.geom = g;
            it.sum.grid = it.ses.grid;
            it.sum.n_walkers = it.ses.n_walkers;
            it.sum.steps_per_trial = steps;
            it.sum.l2_mib = walker_state_mib(eng, it.ses.n_walkers);
            it.sum.km = it.ses.kmeta;
            grp.push_back(std::move(it));
        }
        run_balanced_12_group(label + " A/B/C (2x6 S_3)", grp, dp_mask, nvml);

        all_comps.push_back(compare_paired(engine_curve(eng) + "_stage_a_vs_stage_c", grp[0].sum.id, extract_gits(grp[0].sum), grp[2].sum.id, extract_gits(grp[2].sum), boot_rng));
        all_comps.push_back(compare_paired(engine_curve(eng) + "_stage_a_vs_stage_b", grp[0].sum.id, extract_gits(grp[0].sum), grp[1].sum.id, extract_gits(grp[1].sum), boot_rng));
        all_comps.push_back(compare_paired(engine_curve(eng) + "_stage_b_vs_stage_c", grp[1].sum.id, extract_gits(grp[1].sum), grp[2].sum.id, extract_gits(grp[2].sum), boot_rng));

        auto rep = run_inline_dp_replay_64(eng, g, num_sms, cdata);
        std::printf("  [INLINE 32B MEMCMP REPLAY] %s (%s): %d/%d PASS | emitted=%u ovf=%u malformed=%d | gate=%s\n",
                    engine_name(eng).c_str(), g.tag().c_str(),
                    rep.passed, rep.checked, rep.emitted, rep.overflow, rep.malformed,
                    rep.gate_ok ? "PASS" : "FAIL");
        replays.push_back(AbcReplayRow{engine_curve(eng), engine_name(eng), g.tag(), rep});
        for (auto& x : grp) all_variants.push_back(std::move(x.sum));
    };

    run_curve_abc("NIST P-384",    p384_eng,  p384_g,  1.0e9 * trial_target_ops_scale);
    run_curve_abc("Ed448",         ed448_eng, ed448_g, 7.5e8 * trial_target_ops_scale);
    run_curve_abc("BLS12-381 G1",  bls_eng,   bls_g,   7.0e8 * trial_target_ops_scale);

    bool all_replay_ok = true;
    for (const auto& r : replays) if (!r.rep.gate_ok) all_replay_ok = false;

    std::printf("\n=== A/B/C Production Overhead Summary ===\n");
    for (const auto& c : all_comps) {
        std::printf("  %-30s : med %+6.2f%% (99%% CI [%+6.2f%%, %+6.2f%%]) | S=%2d/%d (p=%.6f) | W+=%5.1f (p=%.6f)\n",
                    c.name.c_str(), c.median_delta_pct, c.ci99_lo_pct, c.ci99_hi_pct,
                    c.sign_wins, c.n_trials, c.sign_p_two_sided, c.wilcoxon_w_plus, c.wilcoxon_p_two_sided);
    }

    if (!out_json.empty()) {
        std::ostringstream oss;
        oss << std::fixed;
        oss << "{\n";
        oss << "  \"schema_version\": \"phase2_abc_overhead_v1\",\n";
        oss << "  \"protocol\": \"2x6_12_S3_permutations_ABC_BCA_CAB_ACB_BAC_CBA\",\n";
        oss << "  \"gpu\": {\n";
        oss << "    \"name\": \"" << json_escape(prop.name) << "\",\n";
        oss << "    \"compute_capability\": \"sm_" << prop.major << prop.minor << "\",\n";
        oss << "    \"multiprocessors\": " << num_sms << ",\n";
        oss << "    \"cuda_runtime_version\": " << runtime_ver << ",\n";
        oss << "    \"cuda_driver_version\": " << driver_ver << "\n";
        oss << "  },\n";
        oss << "  \"all_inline_memcmp_replays_passed\": " << (all_replay_ok ? "true" : "false") << ",\n";
        oss << "  \"inline_dp_replays\": [\n";
        for (size_t i = 0; i < replays.size(); ++i) {
            const auto& r = replays[i];
            oss << "    {\"curve\": \"" << r.curve << "\", \"engine\": \"" << r.engine
                << "\", \"geometry\": \"" << r.geometry
                << "\", \"checked\": " << r.rep.checked << ", \"passed\": " << r.rep.passed
                << ", \"emitted\": " << r.rep.emitted << ", \"overflow\": " << r.rep.overflow
                << ", \"malformed\": " << r.rep.malformed
                << ", \"gate_passed\": " << (r.rep.gate_ok ? "true" : "false") << "}"
                << (i + 1 < replays.size() ? "," : "") << "\n";
        }
        oss << "  ],\n";
        oss << "  \"variants\": [\n";
        for (size_t i = 0; i < all_variants.size(); ++i) {
            write_variant_json(oss, all_variants[i]);
            oss << (i + 1 < all_variants.size() ? "," : "") << "\n";
        }
        oss << "  ],\n";
        write_comparisons_json(oss, all_comps);
        oss << "}\n";
        std::ofstream ofs(out_json, std::ios::binary);
        ofs << oss.str();
        std::printf("\nSaved A/B/C overhead JSON to: %s\n", out_json.c_str());
    }
    return all_replay_ok ? 0 : 1;
}

// ============================================================================
// MODE 4: Direct Empirical Z/2 vs Z/6 Cycle-Law K-Sweep (`--mode cycles`)
// ============================================================================

struct CyclePoint {
    u64 cycle_seed = 0;
    std::string curve;
    std::string symmetry;
    int group_order = 2;
    std::string engine;
    u32 K = 0;
    u64 total_ops = 0;
    u64 escape_count = 0;
    u64 brent_suspects = 0;
    u64 brent_fp = 0;
    u64 len2 = 0;
    u64 len3 = 0;
    u64 len4 = 0;
    u64 len_gt4 = 0;
    u32 suspect_overflow = 0;
    double elapsed_s = 0.0;
    double expected_len4_asymp = 0.0;
    double expected_len4_finite_k = 0.0;
    double obs_rate_len4 = 0.0;
    double poisson_p_asymp = 1.0;
    double poisson_p_finite_k = 1.0;
};

static CyclePoint run_single_cycle_k(
        EngineKind eng, const GeomSpec& geom, int group_order,
        u32 K, u64 target_ops, int num_sms, NvmlMonitor& nvml, u64 cycle_seed = 0ull,
        u32 min_steps = 0u) {
    CurveBenchData cdata;
    bool need_p = (engine_curve(eng) == "nist_p384");
    bool need_e = (engine_curve(eng) == "ed448");
    bool need_b = (engine_curve(eng) == "bls12_381");
    cdata.init_tables(K, need_p, need_e, need_b, cycle_seed);

    int tpe = engine_tpe(eng);
    u32 n_w = static_cast<u32>(num_sms * geom.cta_per_sm) * static_cast<u32>(geom.bdim / tpe) * static_cast<u32>(geom.m_batch);
    cdata.ensure_walkers(n_w, need_p, need_e, need_b, cycle_seed);

    EngineSession ses;
    ses.setup(eng, geom, STAGE_B_CNT_CONFIRM, num_sms, cdata, 65536u, n_w);

    const u32 chunk_steps = 32u;
    const u32 brent_period = 16u;
    u32 total_steps = std::max(std::max(64u, min_steps), static_cast<u32>((target_ops + n_w - 1ull) / n_w));
    total_steps = ((total_steps + chunk_steps - 1u) / chunk_steps) * chunk_steps;

    NvmlSample nvs{};
    double ms = ses.run_timed(total_steps, chunk_steps, 0x7FFFFFFFu, brent_period, nvml, nvs, false);
    auto cnt = ses.rt.read_counters();

    CyclePoint cp{};
    cp.cycle_seed = cycle_seed;
    cp.curve = engine_curve(eng);
    cp.symmetry = (group_order == 6) ? "Z/6" : "Z/2";
    cp.group_order = group_order;
    cp.engine = engine_name(eng);
    cp.K = K;
    cp.total_ops = static_cast<u64>(n_w) * static_cast<u64>(total_steps);
    cp.escape_count = cnt.escape_count;
    cp.brent_suspects = cnt.brent_suspects;
    cp.brent_fp = cnt.brent_false_positives;
    cp.len2 = cnt.confirmed_len2;
    cp.len3 = cnt.confirmed_len3;
    cp.len4 = cnt.confirmed_len4;
    cp.len_gt4 = cnt.confirmed_len_gt4;
    cp.suspect_overflow = cnt.suspect_overflow;
    cp.elapsed_s = ms / 1000.0;

    double g2 = static_cast<double>(group_order * group_order);
    double kd = static_cast<double>(K);
    cp.expected_len4_asymp = static_cast<double>(cp.total_ops) / (g2 * kd * kd);
    // Exact finite-K deferred-escape (s -> s+1 on sig_nonid && next_raw == s) 4-cycle probability:
    //   Z/2: (K + 1) / (4 K^3)     = (1 / (4 K^2))  * (1 + 1/K)
    //   Z/6: (6K + 14) / (216 K^3) = (1 / (36 K^2)) * (1 + 7/(3K))
    cp.expected_len4_finite_k = (group_order == 2)
        ? (static_cast<double>(cp.total_ops) * (kd + 1.0) / (4.0 * kd * kd * kd))
        : (static_cast<double>(cp.total_ops) * (6.0 * kd + 14.0) / (216.0 * kd * kd * kd));
    cp.obs_rate_len4 = static_cast<double>(cp.len4) / static_cast<double>(cp.total_ops);
    cp.poisson_p_asymp = exact_poisson_p_two_sided(cp.len4, cp.expected_len4_asymp);
    cp.poisson_p_finite_k = exact_poisson_p_two_sided(cp.len4, cp.expected_len4_finite_k);

    std::printf("  %-10s %-3s K=%5u seed=%llu | ops=%11llu (%.2fs) | len2=%llu len3=%llu len4=%6llu (exp_inf=%8.2f, exp_fK=%8.2f, p=%.4f) | len>4=%5llu | ovf=%u\n",
                cp.curve.c_str(), cp.symmetry.c_str(), cp.K, static_cast<unsigned long long>(cp.cycle_seed),
                static_cast<unsigned long long>(cp.total_ops), cp.elapsed_s,
                static_cast<unsigned long long>(cp.len2), static_cast<unsigned long long>(cp.len3),
                static_cast<unsigned long long>(cp.len4), cp.expected_len4_asymp, cp.expected_len4_finite_k,
                cp.poisson_p_finite_k, static_cast<unsigned long long>(cp.len_gt4), cp.suspect_overflow);
    std::fflush(stdout);
    return cp;
}

static void write_cycle_point_vec(std::ostringstream& oss, const std::vector<CyclePoint>& v, bool include_seed) {
    oss << "[\n";
    for (size_t i = 0; i < v.size(); ++i) {
        const auto& c = v[i];
        oss << "    {";
        if (include_seed) oss << "\"cycle_seed\": " << c.cycle_seed << ", ";
        oss << "\"curve\": \"" << c.curve << "\", \"symmetry\": \"" << c.symmetry
            << "\", \"group_order\": " << c.group_order << ", \"engine\": \"" << c.engine
            << "\", \"K\": " << c.K << ", \"total_ops\": " << c.total_ops
            << ", \"elapsed_s\": " << std::setprecision(4) << c.elapsed_s
            << ", \"escape_count\": " << c.escape_count
            << ", \"brent_suspects\": " << c.brent_suspects
            << ", \"brent_false_positives\": " << c.brent_fp
            << ", \"len2\": " << c.len2 << ", \"len3\": " << c.len3
            << ", \"len4\": " << c.len4 << ", \"len_gt4\": " << c.len_gt4
            << ", \"suspect_overflow\": " << c.suspect_overflow
            << ", \"expected_len4_asymp\": " << std::setprecision(4) << c.expected_len4_asymp
            << ", \"expected_len4_finite_k\": " << std::setprecision(4) << c.expected_len4_finite_k
            << ", \"obs_rate_len4\": " << std::scientific << std::setprecision(6) << c.obs_rate_len4 << std::fixed
            << ", \"poisson_p_asymp\": " << std::setprecision(6) << c.poisson_p_asymp
            << ", \"poisson_p_finite_k\": " << std::setprecision(6) << c.poisson_p_finite_k << "}"
            << (i + 1 < v.size() ? "," : "") << "\n";
    }
    oss << "  ]";
}

static int run_mode_cycles_ed448_k256(
        const cudaDeviceProp& prop, int runtime_ver, int driver_ver,
        NvmlMonitor& nvml, const std::string& out_json,
        EngineKind ed448_eng, const GeomSpec& ed448_g,
        const std::vector<u64>& seeds) {
    const int num_sms = prop.multiProcessorCount;
    std::vector<u64> eff_seeds = seeds.empty() ? std::vector<u64>{0ull} : seeds;
    std::printf("\n=== Independent-Seed Ed448 K=256 Cycle-Law Recheck (%zu seed(s)) ===\n", eff_seeds.size());

    std::vector<CyclePoint> runs;
    u64 sum_ops = 0, sum_len2 = 0, sum_len3 = 0, sum_len4 = 0, sum_gt4 = 0, sum_fp = 0;
    u32 sum_ovf = 0;
    double sum_exp_fk = 0.0, sum_exp_as = 0.0, chi2_fk = 0.0, chi2_as = 0.0;

    for (u64 sd : eff_seeds) {
        auto cp = run_single_cycle_k(ed448_eng, ed448_g, 2, 256u, 1000000000ull, num_sms, nvml, sd);
        sum_ops += cp.total_ops;
        sum_len2 += cp.len2;
        sum_len3 += cp.len3;
        sum_len4 += cp.len4;
        sum_gt4 += cp.len_gt4;
        sum_fp += cp.brent_fp;
        sum_ovf += cp.suspect_overflow;
        sum_exp_fk += cp.expected_len4_finite_k;
        sum_exp_as += cp.expected_len4_asymp;
        double d_fk = static_cast<double>(cp.len4) - cp.expected_len4_finite_k;
        double d_as = static_cast<double>(cp.len4) - cp.expected_len4_asymp;
        chi2_fk += (d_fk * d_fk) / cp.expected_len4_finite_k;
        chi2_as += (d_as * d_as) / cp.expected_len4_asymp;
        runs.push_back(cp);
    }

    int df = static_cast<int>(runs.size());
    double pooled_rate = static_cast<double>(sum_len4) / static_cast<double>(sum_ops);
    double pooled_p_fk = exact_poisson_p_two_sided(sum_len4, sum_exp_fk);
    double pooled_p_as = exact_poisson_p_two_sided(sum_len4, sum_exp_as);
    double chi2_p_fk = chi2_p_value(chi2_fk, df);
    double chi2_p_as = chi2_p_value(chi2_as, df);

    std::printf("  POOLED (%d seeds) | ops=%llu | len2=%llu len3=%llu len4=%llu (exp_fK=%.2f, p=%.4f) | chi2(df=%d)=%.3f (p=%.4f) | ovf=%u\n",
                df, static_cast<unsigned long long>(sum_ops),
                static_cast<unsigned long long>(sum_len2), static_cast<unsigned long long>(sum_len3),
                static_cast<unsigned long long>(sum_len4), sum_exp_fk, pooled_p_fk,
                df, chi2_fk, chi2_p_fk, sum_ovf);

    if (!out_json.empty()) {
        std::ostringstream oss;
        oss << std::fixed;
        oss << "{\n";
        oss << "  \"schema_version\": \"phase2_ed448_k256_recheck_v1\",\n";
        oss << "  \"filter\": \"ed448_256\",\n";
        oss << "  \"gpu\": {\n";
        oss << "    \"name\": \"" << json_escape(prop.name) << "\",\n";
        oss << "    \"compute_capability\": \"sm_" << prop.major << prop.minor << "\",\n";
        oss << "    \"multiprocessors\": " << num_sms << ",\n";
        oss << "    \"cuda_runtime_version\": " << runtime_ver << ",\n";
        oss << "    \"cuda_driver_version\": " << driver_ver << "\n";
        oss << "  },\n";
        oss << "  \"invariants\": {\n";
        oss << "    \"total_len2\": " << sum_len2 << ",\n";
        oss << "    \"total_len3\": " << sum_len3 << ",\n";
        oss << "    \"total_brent_false_positives\": " << sum_fp << ",\n";
        oss << "    \"total_suspect_overflow\": " << sum_ovf << ",\n";
        oss << "    \"len2_and_len3_zero_passed\": " << ((sum_len2 == 0 && sum_len3 == 0 && sum_ovf == 0) ? "true" : "false") << "\n";
        oss << "  },\n";
        oss << "  \"pooled_summary\": {\n";
        oss << "    \"num_seeds\": " << df << ",\n";
        oss << "    \"K\": 256,\n";
        oss << "    \"total_ops\": " << sum_ops << ",\n";
        oss << "    \"total_len4\": " << sum_len4 << ",\n";
        oss << "    \"total_len_gt4\": " << sum_gt4 << ",\n";
        oss << "    \"total_expected_len4_finite_k\": " << std::setprecision(4) << sum_exp_fk << ",\n";
        oss << "    \"total_expected_len4_asymp\": " << std::setprecision(4) << sum_exp_as << ",\n";
        oss << "    \"pooled_obs_rate_len4\": " << std::scientific << std::setprecision(6) << pooled_rate << std::fixed << ",\n";
        oss << "    \"pooled_poisson_p_finite_k\": " << std::setprecision(6) << pooled_p_fk << ",\n";
        oss << "    \"pooled_poisson_p_asymp\": " << std::setprecision(6) << pooled_p_as << ",\n";
        oss << "    \"chi2_df_n_finite_k\": " << std::setprecision(4) << chi2_fk << ",\n";
        oss << "    \"chi2_p_finite_k\": " << std::setprecision(6) << chi2_p_fk << ",\n";
        oss << "    \"chi2_df_n_asymp\": " << std::setprecision(4) << chi2_as << ",\n";
        oss << "    \"chi2_p_asymp\": " << std::setprecision(6) << chi2_p_as << "\n";
        oss << "  },\n";
        oss << "  \"runs\": "; write_cycle_point_vec(oss, runs, true); oss << "\n";
        oss << "}\n";
        std::ofstream ofs(out_json, std::ios::binary);
        ofs << oss.str();
        std::printf("\nSaved Ed448 K=256 independent-seed recheck JSON to: %s\n", out_json.c_str());
    }
    return (sum_len2 == 0 && sum_len3 == 0 && sum_ovf == 0) ? 0 : 1;
}

static int run_mode_cycles(
        const cudaDeviceProp& prop, int runtime_ver, int driver_ver,
        NvmlMonitor& nvml, const std::string& out_json,
        EngineKind p384_eng, const GeomSpec& p384_g,
        EngineKind ed448_eng, const GeomSpec& ed448_g,
        EngineKind bls_eng, const GeomSpec& bls_g,
        u64 cycle_seed = 0ull, u32 min_cycle_steps = 0u) {
    const int num_sms = prop.multiProcessorCount;
    std::printf("\n=== Direct Empirical Z/2 vs Z/6 Cycle-Law K-Sweep (cycle_seed=%llu, min_steps=%u) ===\n",
                static_cast<unsigned long long>(cycle_seed), min_cycle_steps);

    struct KSpec { u32 K; u64 ops_z2; u64 ops_z6; };
    const std::vector<KSpec> sweep_k = {
        {   64u,  1000000000ull,  1000000000ull},
        {  128u,  1000000000ull,  1000000000ull},
        {  256u,  1200000000ull,  1200000000ull},
        { 1024u,  2500000000ull,  2500000000ull},
        { 4096u,  6500000000ull,  8500000000ull},
        {16384u, 12000000000ull, 12000000000ull}
    };

    std::vector<CyclePoint> p384_pts, bls_pts, ed_pts;
    for (const auto& ks : sweep_k) {
        p384_pts.push_back(run_single_cycle_k(p384_eng, p384_g, 2, ks.K, ks.ops_z2, num_sms, nvml, cycle_seed, min_cycle_steps));
    }
    for (const auto& ks : sweep_k) {
        bls_pts.push_back(run_single_cycle_k(bls_eng, bls_g, 6, ks.K, ks.ops_z6, num_sms, nvml, cycle_seed, min_cycle_steps));
    }
    for (u32 ek : {256u, 1024u, 4096u}) {
        u64 ops = (ek == 256u) ? 1000000000ull : (ek == 1024u ? 2000000000ull : 5000000000ull);
        ed_pts.push_back(run_single_cycle_k(ed448_eng, ed448_g, 2, ek, ops, num_sms, nvml, cycle_seed, min_cycle_steps));
    }

    // Pearson chi^2 GOF for P-384 (Z/2) and BLS12-381 (Z/6) across K in {64, 128, 256, 1024, 4096}
    // (and across all 6 K including 16384!)
    auto calc_chi2 = [](const std::vector<CyclePoint>& pts, bool use_finite_k, size_t max_n) {
        double c2 = 0.0;
        for (size_t i = 0; i < std::min(pts.size(), max_n); ++i) {
            double e = use_finite_k ? pts[i].expected_len4_finite_k : pts[i].expected_len4_asymp;
            double d = static_cast<double>(pts[i].len4) - e;
            if (e > 0.0) c2 += (d * d) / e;
        }
        return c2;
    };

    double p384_chi2_all6_fk = calc_chi2(p384_pts, true, 6);
    double p384_p_all6_fk    = chi2_p_value(p384_chi2_all6_fk, 6);
    double p384_chi2_all6_as = calc_chi2(p384_pts, false, 6);
    double p384_p_all6_as    = chi2_p_value(p384_chi2_all6_as, 6);

    double bls_chi2_all6_fk  = calc_chi2(bls_pts, true, 6);
    double bls_p_all6_fk     = chi2_p_value(bls_chi2_all6_fk, 6);
    double bls_chi2_all6_as  = calc_chi2(bls_pts, false, 6);
    double bls_p_all6_as     = chi2_p_value(bls_chi2_all6_as, 6);

    // Direct Z/2 vs Z/6 4-cycle rate ratio per K and pooled inverse-variance / K^2-weighted ratio
    struct RatioRow {
        u32 K = 0;
        double rate_z2 = 0.0;
        double rate_z6 = 0.0;
        double emp_ratio = 0.0;
        double ci95_lo = 0.0;
        double ci95_hi = 0.0;
    };
    std::vector<RatioRow> ratios;
    double pooled_num_z2 = 0.0, pooled_den_z2 = 0.0;
    double pooled_num_z6 = 0.0, pooled_den_z6 = 0.0;
    u64 sum_len4_z2 = 0, sum_len4_z6 = 0;
    u64 sum_len2_all = 0, sum_len3_all = 0;
    u32 sum_ovf_all = 0;

    std::printf("\n=== Direct Empirical Z/2 (P-384) / Z/6 (BLS12-381) 4-Cycle Ratio (Theory = 9.000x) ===\n");
    for (size_t i = 0; i < p384_pts.size(); ++i) {
        const auto& a = p384_pts[i];
        const auto& b = bls_pts[i];
        sum_len4_z2 += a.len4;
        sum_len4_z6 += b.len4;
        sum_len2_all += a.len2 + b.len2;
        sum_len3_all += a.len3 + b.len3;
        sum_ovf_all  += a.suspect_overflow + b.suspect_overflow;

        double r = (b.obs_rate_len4 > 0.0) ? (a.obs_rate_len4 / b.obs_rate_len4) : 0.0;
        double se_log = (a.len4 > 0 && b.len4 > 0)
            ? std::sqrt(1.0 / static_cast<double>(a.len4) + 1.0 / static_cast<double>(b.len4)) : 0.0;
        double lo = (r > 0.0 && se_log > 0.0) ? r * std::exp(-1.96 * se_log) : 0.0;
        double hi = (r > 0.0 && se_log > 0.0) ? r * std::exp( 1.96 * se_log) : 0.0;
        ratios.push_back(RatioRow{a.K, a.obs_rate_len4, b.obs_rate_len4, r, lo, hi});

        // Weighted by K^2 * ops with exact deferred-escape finite-K factor -> effective 1/|G|^2 estimator
        double kd = static_cast<double>(a.K);
        pooled_num_z2 += static_cast<double>(a.len4);
        pooled_den_z2 += static_cast<double>(a.total_ops) * (kd + 1.0) / (kd * kd * kd);
        pooled_num_z6 += static_cast<double>(b.len4);
        pooled_den_z6 += static_cast<double>(b.total_ops) * (kd + (7.0 / 3.0)) / (kd * kd * kd);

        std::printf("  K=%5u | Z/2 rate=%.4e (n=%6llu) | Z/6 rate=%.4e (n=%5llu) | ratio=%6.3fx (95%% CI [%.3fx, %.3fx])\n",
                    a.K, a.obs_rate_len4, static_cast<unsigned long long>(a.len4),
                    b.obs_rate_len4, static_cast<unsigned long long>(b.len4), r, lo, hi);
    }
    for (const auto& e : ed_pts) {
        sum_len2_all += e.len2;
        sum_len3_all += e.len3;
        sum_ovf_all  += e.suspect_overflow;
    }

    double c_z2 = pooled_num_z2 / pooled_den_z2; // theory 0.2500
    double c_z6 = pooled_num_z6 / pooled_den_z6; // theory 1/36 = 0.02778
    double pooled_ratio = c_z2 / c_z6;           // theory 9.0000
    double se_pool = std::sqrt(1.0 / static_cast<double>(sum_len4_z2) + 1.0 / static_cast<double>(sum_len4_z6));
    double pool_lo = pooled_ratio * std::exp(-1.96 * se_pool);
    double pool_hi = pooled_ratio * std::exp( 1.96 * se_pool);

    std::printf("  POOLED  | c_Z2=%.5f (th 0.25000) | c_Z6=%.5f (th 0.02778) | Z2/Z6=%.4fx (95%% CI [%.4fx, %.4fx])\n",
                c_z2, c_z6, pooled_ratio, pool_lo, pool_hi);
    std::printf("  CHI2    | P-384 (df=6, fK): chi2=%.3f (p=%.4f) | BLS12-381 (df=6, fK): chi2=%.3f (p=%.4f) | total len2=%llu len3=%llu ovf=%u\n",
                p384_chi2_all6_fk, p384_p_all6_fk, bls_chi2_all6_fk, bls_p_all6_fk,
                static_cast<unsigned long long>(sum_len2_all), static_cast<unsigned long long>(sum_len3_all), sum_ovf_all);

    if (!out_json.empty()) {
        std::ostringstream oss;
        oss << std::fixed;
        oss << "{\n";
        oss << "  \"schema_version\": \"phase2_cycles_z2_vs_z6_v1\",\n";
        oss << "  \"cycle_seed\": " << cycle_seed << ",\n";
        if (min_cycle_steps > 0u) {
            oss << "  \"min_cycle_steps\": " << min_cycle_steps << ",\n";
        }
        oss << "  \"gpu\": {\n";
        oss << "    \"name\": \"" << json_escape(prop.name) << "\",\n";
        oss << "    \"compute_capability\": \"sm_" << prop.major << prop.minor << "\",\n";
        oss << "    \"multiprocessors\": " << num_sms << ",\n";
        oss << "    \"cuda_runtime_version\": " << runtime_ver << ",\n";
        oss << "    \"cuda_driver_version\": " << driver_ver << "\n";
        oss << "  },\n";
        oss << "  \"invariants\": {\n";
        oss << "    \"total_len2\": " << sum_len2_all << ",\n";
        oss << "    \"total_len3\": " << sum_len3_all << ",\n";
        oss << "    \"total_suspect_overflow\": " << sum_ovf_all << ",\n";
        oss << "    \"len2_and_len3_zero_passed\": " << ((sum_len2_all == 0 && sum_len3_all == 0 && sum_ovf_all == 0) ? "true" : "false") << "\n";
        oss << "  },\n";
        oss << "  \"goodness_of_fit\": {\n";
        oss << "    \"p384_z2_df6_finite_k_chi2\": " << std::setprecision(4) << p384_chi2_all6_fk << ",\n";
        oss << "    \"p384_z2_df6_finite_k_p\": " << std::setprecision(6) << p384_p_all6_fk << ",\n";
        oss << "    \"p384_z2_df6_asymp_chi2\": " << std::setprecision(4) << p384_chi2_all6_as << ",\n";
        oss << "    \"p384_z2_df6_asymp_p\": " << std::setprecision(6) << p384_p_all6_as << ",\n";
        oss << "    \"bls381_z6_df6_finite_k_chi2\": " << std::setprecision(4) << bls_chi2_all6_fk << ",\n";
        oss << "    \"bls381_z6_df6_finite_k_p\": " << std::setprecision(6) << bls_p_all6_fk << ",\n";
        oss << "    \"bls381_z6_df6_asymp_chi2\": " << std::setprecision(4) << bls_chi2_all6_as << ",\n";
        oss << "    \"bls381_z6_df6_asymp_p\": " << std::setprecision(6) << bls_p_all6_as << "\n";
        oss << "  },\n";
        oss << "  \"z2_vs_z6_ratio\": {\n";
        oss << "    \"theoretical_ratio\": 9.0,\n";
        oss << "    \"pooled_c_z2\": " << std::setprecision(6) << c_z2 << ",\n";
        oss << "    \"pooled_c_z6\": " << std::setprecision(6) << c_z6 << ",\n";
        oss << "    \"pooled_empirical_ratio\": " << std::setprecision(4) << pooled_ratio << ",\n";
        oss << "    \"pooled_ratio_ci95_lo\": " << std::setprecision(4) << pool_lo << ",\n";
        oss << "    \"pooled_ratio_ci95_hi\": " << std::setprecision(4) << pool_hi << ",\n";
        oss << "    \"per_k\": [\n";
        for (size_t i = 0; i < ratios.size(); ++i) {
            const auto& r = ratios[i];
            oss << "      {\"K\": " << r.K
                << ", \"rate_z2\": " << std::scientific << std::setprecision(6) << r.rate_z2
                << ", \"rate_z6\": " << std::setprecision(6) << r.rate_z6 << std::fixed
                << ", \"empirical_ratio\": " << std::setprecision(4) << r.emp_ratio
                << ", \"ci95_lo\": " << std::setprecision(4) << r.ci95_lo
                << ", \"ci95_hi\": " << std::setprecision(4) << r.ci95_hi << "}"
                << (i + 1 < ratios.size() ? "," : "") << "\n";
        }
        oss << "    ]\n";
        oss << "  },\n";
        oss << "  \"p384_z2\": "; write_cycle_point_vec(oss, p384_pts, false); oss << ",\n";
        oss << "  \"bls381_z6\": "; write_cycle_point_vec(oss, bls_pts, false); oss << ",\n";
        oss << "  \"ed448_z2_validation\": "; write_cycle_point_vec(oss, ed_pts, false); oss << "\n";
        oss << "}\n";
        std::ofstream ofs(out_json, std::ios::binary);
        ofs << oss.str();
        std::printf("\nSaved Z/2 vs Z/6 cycle-law JSON to: %s\n", out_json.c_str());
    }
    return (sum_len2_all == 0 && sum_len3_all == 0 && sum_ovf_all == 0) ? 0 : 1;
}

// ============================================================================
// MODE 5 & 6: Sustained Production Run (`--mode p384-prod` & `--mode burnin-all`)
// ============================================================================

struct ProdCurveResult {
    std::string curve;
    std::string engine;
    std::string geometry;
    KernelMeta kmeta{};
    u32 n_walkers = 0;
    double l2_mib = 0.0;
    u32 total_steps = 0;
    u64 total_ops = 0;
    double elapsed_s = 0.0;
    double gits = 0.0;
    double eff_mits_per_w = 0.0;
    u32 dp_emitted = 0;
    u32 dp_overflow = 0;
    InlineReplaySummary rep{};
    NvmlSample nvs{};
    bool passed = false;
};

static ProdCurveResult run_single_prod_curve(
        const char* tag, EngineKind eng, const GeomSpec& g, int target_sec,
        int num_sms, const CurveBenchData& cdata, NvmlMonitor& nvml, int in_session_warmup_sec = 0) {
    const int eff_sec = std::max(1, target_sec);
    ProdCurveResult res{};
    res.curve = engine_curve(eng);
    res.engine = engine_name(eng);
    res.geometry = g.tag();

    res.rep = run_inline_dp_replay_64(eng, g, num_sms, cdata);
    std::printf("[%s] %s inline 32B memcmp replay: %d/%d PASS (ovf=%u, malformed=%d)\n",
                tag, res.engine.c_str(), res.rep.passed, res.rep.checked,
                res.rep.overflow, res.rep.malformed);

    EngineSession ses;
    ses.setup(eng, g, STAGE_A_PROD_DP, num_sms, cdata, 2097152u, 262144u);
    res.kmeta = ses.kmeta;
    res.n_walkers = ses.n_walkers;
    res.l2_mib = walker_state_mib(eng, ses.n_walkers);

    const u32 dp_mask = (1u << 22) - 1u;
    const u32 step_unit = (eff_sec <= 5) ? 128u : 512u;

    // Calibrate steps for ~eff_sec seconds
    NvmlSample cal_s{};
    double cal_ms = ses.run_timed(step_unit, step_unit, dp_mask, 16u, nvml, cal_s, false);
    u32 total_steps = std::max(
        step_unit,
        static_cast<u32>(static_cast<double>(step_unit) * (eff_sec * 1000.0) / std::max(1.0, cal_ms)));
    total_steps = ((total_steps + step_unit - 1u) / step_unit) * step_unit;

    // Active in-session continuous GPU pre-burn immediately before timed NVML window
    if (in_session_warmup_sec > 0) {
        std::printf("[%s] %s active in-session warmup (%ds) before timed NVML window...\n",
                    tag, res.engine.c_str(), in_session_warmup_sec);
        std::fflush(stdout);
        u32 warm_steps = std::max(
            step_unit,
            static_cast<u32>(static_cast<double>(step_unit) * (in_session_warmup_sec * 1000.0) / std::max(1.0, cal_ms)));
        warm_steps = ((warm_steps + step_unit - 1u) / step_unit) * step_unit;
        u32 wdone = 0;
        while (wdone < warm_steps) {
            u32 c = std::min(step_unit, warm_steps - wdone);
            WalkParams wp{};
            wp.n_walkers = ses.n_walkers;
            wp.k_mask = cdata.K - 1u;
            wp.dp_mask = dp_mask;
            wp.dp_cap = ses.rt.dp_cap;
            wp.suspect_cap = ses.rt.suspect_cap;
            wp.step_base = ses.step_cursor;
            wp.n_steps = c;
            wp.brent_snap_period = 16u;
            wp.dp_buf = ses.rt.d_dp;
            wp.suspect_buf = ses.rt.d_suspect;
            wp.counters = ses.rt.d_cnt;
            wp.m_batch = static_cast<u32>(g.m_batch);
            ses.invoke_walk(wp, true);
            if (ses.stage != STAGE_C_BARE_WALK) {
                ses.invoke_confirm(wp, 32u);
            }
            ses.step_cursor += c;
            wdone += c;
        }
    }

    double ms = ses.run_timed(total_steps, step_unit, dp_mask, 16u, nvml, res.nvs, true);
    auto cnt = ses.rt.read_counters();
    res.total_steps = total_steps;
    res.elapsed_s = ms / 1000.0;
    res.total_ops = static_cast<u64>(ses.n_walkers) * static_cast<u64>(total_steps);
    res.gits = static_cast<double>(res.total_ops) / (res.elapsed_s * 1e9);
    res.eff_mits_per_w = (res.nvs.power_w_steady > 0.0) ? (res.gits * 1000.0 / res.nvs.power_w_steady) : 0.0;
    res.dp_emitted = cnt.dp_emitted;
    res.dp_overflow = cnt.dp_overflow;
    res.passed = (res.rep.gate_ok && cnt.dp_overflow == 0u);

    std::printf("[%s] %s (%s) | %.2f s | %llu ops | %.4f G it/s | P_steady=%.2f W (raw=%.2f W, n=%d/%d) | clk=%.0f MHz (mem=%.0f MHz) | T=%.1f C | eff=%.4f M it/s/W | dp=%u ovf=%u\n",
                tag, res.engine.c_str(), res.geometry.c_str(), res.elapsed_s,
                static_cast<unsigned long long>(res.total_ops), res.gits,
                res.nvs.power_w_steady, res.nvs.power_w_raw, res.nvs.steady_samples, res.nvs.samples,
                res.nvs.sm_clock_mhz, res.nvs.mem_clock_mhz, res.nvs.temp_c, res.eff_mits_per_w,
                res.dp_emitted, res.dp_overflow);
    std::fflush(stdout);
    return res;
}

static void write_prod_curve_fields(std::ostringstream& oss, const ProdCurveResult& r, const std::string& indent) {
    double eff_raw = (r.nvs.power_w_raw > 0.0) ? (r.gits * 1000.0 / r.nvs.power_w_raw) : 0.0;
    oss << indent << "\"curve\": \"" << r.curve << "\",\n";
    oss << indent << "\"engine\": \"" << r.engine << "\",\n";
    oss << indent << "\"geometry\": \"" << r.geometry << "\",\n";
    oss << indent << "\"regs_per_thread\": " << r.kmeta.regs << ",\n";
    oss << indent << "\"local_bytes\": " << r.kmeta.local_bytes << ",\n";
    oss << indent << "\"dynamic_smem_bytes\": " << r.kmeta.dynamic_smem_bytes << ",\n";
    oss << indent << "\"active_warps_per_sm\": " << r.kmeta.active_warps_per_sm << ",\n";
    oss << indent << "\"n_walkers\": " << r.n_walkers << ",\n";
    oss << indent << "\"l2_state_mib\": " << std::setprecision(2) << r.l2_mib << ",\n";
    oss << indent << "\"total_steps\": " << r.total_steps << ",\n";
    oss << indent << "\"total_ops\": " << r.total_ops << ",\n";
    oss << indent << "\"elapsed_s\": " << std::setprecision(4) << r.elapsed_s << ",\n";
    oss << indent << "\"gits\": " << std::setprecision(6) << r.gits << ",\n";
    oss << indent << "\"mean_power_w\": " << std::setprecision(2) << r.nvs.power_w_steady << ",\n";
    oss << indent << "\"power_w_steady_mean\": " << std::setprecision(2) << r.nvs.power_w_steady << ",\n";
    oss << indent << "\"power_w_raw_mean\": " << std::setprecision(2) << r.nvs.power_w_raw << ",\n";
    oss << indent << "\"nvml_samples_raw\": " << r.nvs.samples << ",\n";
    oss << indent << "\"nvml_samples_steady\": " << r.nvs.steady_samples << ",\n";
    oss << indent << "\"mean_sm_clock_mhz\": " << std::setprecision(1) << r.nvs.sm_clock_mhz << ",\n";
    oss << indent << "\"mean_mem_clock_mhz\": " << std::setprecision(1) << r.nvs.mem_clock_mhz << ",\n";
    oss << indent << "\"mean_temp_c\": " << std::setprecision(1) << r.nvs.temp_c << ",\n";
    oss << indent << "\"efficiency_mits_per_w\": " << std::setprecision(4) << r.eff_mits_per_w << ",\n";
    oss << indent << "\"efficiency_mits_per_w_raw\": " << std::setprecision(4) << eff_raw << ",\n";
    oss << indent << "\"dp_emitted\": " << r.dp_emitted << ",\n";
    oss << indent << "\"dp_overflow\": " << r.dp_overflow << ",\n";
    oss << indent << "\"inline_memcmp_passed\": " << r.rep.passed << ",\n";
    oss << indent << "\"inline_memcmp_checked\": " << r.rep.checked << ",\n";
    oss << indent << "\"nvml_1hz_series\": [\n";
    for (size_t i = 0; i < r.nvs.series.size(); ++i) {
        const auto& pt = r.nvs.series[i];
        oss << indent << "  {\"t_s\": " << std::setprecision(2) << pt.t_s
            << ", \"power_w\": " << std::setprecision(2) << pt.power_w
            << ", \"temp_c\": " << std::setprecision(1) << pt.temp_c
            << ", \"sm_clock_mhz\": " << std::setprecision(1) << pt.sm_clock_mhz
            << ", \"mem_clock_mhz\": " << std::setprecision(1) << pt.mem_clock_mhz << "}"
            << (i + 1 < r.nvs.series.size() ? "," : "") << "\n";
    }
    oss << indent << "]\n";
}

static int run_mode_p384_prod(
        const cudaDeviceProp& prop, int runtime_ver, int driver_ver,
        NvmlMonitor& nvml, const std::string& out_json, int warmup_sec,
        EngineKind eng, const GeomSpec& g, int target_sec) {
    const int num_sms = prop.multiProcessorCount;
    CurveBenchData cdata;
    cdata.init_tables(16384u, true, false, false);
    int tpe = engine_tpe(eng);
    u32 n_w = static_cast<u32>(num_sms * g.cta_per_sm) * static_cast<u32>(g.bdim / tpe) * static_cast<u32>(g.m_batch);
    u32 max_w = std::max(n_w, static_cast<u32>(num_sms) * 256u * 12u);
    cdata.ensure_walkers(max_w, true, false, false);

    ProdCurveResult r = run_single_prod_curve("P384-PROD", eng, g, target_sec, num_sms, cdata, nvml, warmup_sec);

    if (!out_json.empty()) {
        double eff_raw = (r.nvs.power_w_raw > 0.0) ? (r.gits * 1000.0 / r.nvs.power_w_raw) : 0.0;
        std::ostringstream oss;
        oss << std::fixed;
        oss << "{\n";
        oss << "  \"schema_version\": \"phase2_p384_prod_v1\",\n";
        oss << "  \"engine\": \"" << r.engine << "\",\n";
        oss << "  \"geometry\": \"" << r.geometry << "\",\n";
        oss << "  \"warmup_seconds\": " << warmup_sec << ",\n";
        oss << "  \"gpu\": {\n";
        oss << "    \"name\": \"" << json_escape(prop.name) << "\",\n";
        oss << "    \"compute_capability\": \"sm_" << prop.major << prop.minor << "\",\n";
        oss << "    \"multiprocessors\": " << num_sms << ",\n";
        oss << "    \"cuda_runtime_version\": " << runtime_ver << ",\n";
        oss << "    \"cuda_driver_version\": " << driver_ver << "\n";
        oss << "  },\n";
        oss << "  \"regs_per_thread\": " << r.kmeta.regs << ",\n";
        oss << "  \"local_bytes\": " << r.kmeta.local_bytes << ",\n";
        oss << "  \"dynamic_smem_bytes\": " << r.kmeta.dynamic_smem_bytes << ",\n";
        oss << "  \"active_warps_per_sm\": " << r.kmeta.active_warps_per_sm << ",\n";
        oss << "  \"n_walkers\": " << r.n_walkers << ",\n";
        oss << "  \"l2_state_mib\": " << std::setprecision(2) << r.l2_mib << ",\n";
        oss << "  \"total_steps\": " << r.total_steps << ",\n";
        oss << "  \"total_ops\": " << r.total_ops << ",\n";
        oss << "  \"elapsed_s\": " << std::setprecision(4) << r.elapsed_s << ",\n";
        oss << "  \"gits\": " << std::setprecision(6) << r.gits << ",\n";
        oss << "  \"mean_power_w\": " << std::setprecision(2) << r.nvs.power_w_steady << ",\n";
        oss << "  \"power_w_steady_mean\": " << std::setprecision(2) << r.nvs.power_w_steady << ",\n";
        oss << "  \"power_w_raw_mean\": " << std::setprecision(2) << r.nvs.power_w_raw << ",\n";
        oss << "  \"nvml_samples_raw\": " << r.nvs.samples << ",\n";
        oss << "  \"nvml_samples_steady\": " << r.nvs.steady_samples << ",\n";
        oss << "  \"mean_sm_clock_mhz\": " << std::setprecision(1) << r.nvs.sm_clock_mhz << ",\n";
        oss << "  \"mean_mem_clock_mhz\": " << std::setprecision(1) << r.nvs.mem_clock_mhz << ",\n";
        oss << "  \"mean_temp_c\": " << std::setprecision(1) << r.nvs.temp_c << ",\n";
        oss << "  \"efficiency_mits_per_w\": " << std::setprecision(4) << r.eff_mits_per_w << ",\n";
        oss << "  \"efficiency_mits_per_w_raw\": " << std::setprecision(4) << eff_raw << ",\n";
        oss << "  \"dp_emitted\": " << r.dp_emitted << ",\n";
        oss << "  \"dp_overflow\": " << r.dp_overflow << ",\n";
        oss << "  \"inline_memcmp_passed\": " << r.rep.passed << ",\n";
        oss << "  \"inline_memcmp_checked\": " << r.rep.checked << ",\n";
        oss << "  \"nvml_1hz_series\": [\n";
        for (size_t i = 0; i < r.nvs.series.size(); ++i) {
            const auto& pt = r.nvs.series[i];
            oss << "    {\"t_s\": " << std::setprecision(2) << pt.t_s
                << ", \"power_w\": " << std::setprecision(2) << pt.power_w
                << ", \"temp_c\": " << std::setprecision(1) << pt.temp_c
                << ", \"sm_clock_mhz\": " << std::setprecision(1) << pt.sm_clock_mhz
                << ", \"mem_clock_mhz\": " << std::setprecision(1) << pt.mem_clock_mhz << "}"
                << (i + 1 < r.nvs.series.size() ? "," : "") << "\n";
        }
        oss << "  ]\n";
        oss << "}\n";
        std::ofstream ofs(out_json, std::ios::binary);
        ofs << oss.str();
        std::printf("Saved P-384 production JSON to: %s\n", out_json.c_str());
    }
    return r.passed ? 0 : 1;
}

static int run_mode_burnin_all(
        const cudaDeviceProp& prop, int runtime_ver, int driver_ver,
        NvmlMonitor& nvml, const std::string& out_json, int warmup_sec,
        EngineKind p384_eng, const GeomSpec& p384_g,
        EngineKind ed448_eng, const GeomSpec& ed448_g,
        EngineKind bls_eng, const GeomSpec& bls_g,
        int target_sec) {
    const int num_sms = prop.multiProcessorCount;
    auto calc_nw = [&](EngineKind e, const GeomSpec& g) -> u32 {
        return static_cast<u32>(num_sms * g.cta_per_sm) *
               static_cast<u32>(g.bdim / engine_tpe(e)) *
               static_cast<u32>(g.m_batch);
    };
    u32 max_w = std::max({
        calc_nw(p384_eng, p384_g),
        calc_nw(ed448_eng, ed448_g),
        calc_nw(bls_eng, bls_g),
        static_cast<u32>(num_sms) * 256u * 12u
    });

    CurveBenchData cdata;
    cdata.init_tables(16384u, true, true, true);
    cdata.ensure_walkers(max_w, true, true, true);
    thermal_warmup(num_sms, cdata, warmup_sec);

    std::printf("\n=== Sustained 3-Curve Burn-In (%ds per curve, 1 Hz NVML, Stage A + 64/64 memcmp) ===\n",
                std::max(1, target_sec));
    std::vector<ProdCurveResult> results;
    results.push_back(run_single_prod_curve("BURNIN-P384",  p384_eng,  p384_g,  target_sec, num_sms, cdata, nvml));
    results.push_back(run_single_prod_curve("BURNIN-ED448", ed448_eng, ed448_g, target_sec, num_sms, cdata, nvml));
    results.push_back(run_single_prod_curve("BURNIN-BLS",   bls_eng,   bls_g,   target_sec, num_sms, cdata, nvml));

    bool all_ok = true;
    bool all_memcmp = true;
    u64 total_ovf = 0;
    for (const auto& r : results) {
        if (!r.passed) all_ok = false;
        if (!r.rep.gate_ok) all_memcmp = false;
        total_ovf += r.dp_overflow;
    }

    if (!out_json.empty()) {
        std::ostringstream oss;
        oss << std::fixed;
        oss << "{\n";
        oss << "  \"schema_version\": \"phase3_burnin_all_v1\",\n";
        oss << "  \"target_seconds_per_curve\": " << std::max(1, target_sec) << ",\n";
        oss << "  \"warmup_seconds\": " << warmup_sec << ",\n";
        oss << "  \"gpu\": {\n";
        oss << "    \"name\": \"" << json_escape(prop.name) << "\",\n";
        oss << "    \"compute_capability\": \"sm_" << prop.major << prop.minor << "\",\n";
        oss << "    \"multiprocessors\": " << num_sms << ",\n";
        oss << "    \"l2_cache_mib\": " << std::setprecision(1) << (prop.l2CacheSize / (1024.0 * 1024.0)) << ",\n";
        oss << "    \"cuda_runtime_version\": " << runtime_ver << ",\n";
        oss << "    \"cuda_driver_version\": " << driver_ver << ",\n";
        oss << "    \"nvml_active\": " << (nvml.available() ? "true" : "false") << "\n";
        oss << "  },\n";
        oss << "  \"all_curves_passed\": " << (all_ok ? "true" : "false") << ",\n";
        oss << "  \"all_inline_memcmp_passed\": " << (all_memcmp ? "true" : "false") << ",\n";
        oss << "  \"total_dp_overflow\": " << total_ovf << ",\n";
        oss << "  \"curves\": [\n";
        for (size_t i = 0; i < results.size(); ++i) {
            oss << "    {\n";
            write_prod_curve_fields(oss, results[i], "      ");
            oss << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
        }
        oss << "  ]\n";
        oss << "}\n";
        std::ofstream ofs(out_json, std::ios::binary);
        ofs << oss.str();
        std::printf("\nSaved 3-curve burn-in JSON to: %s\n", out_json.c_str());
    }
    return all_ok ? 0 : 1;
}

static EngineKind parse_engine(const std::string& s) {
    if (s == "p384_1t_solinas")   return EngineKind::P384_1T_SOLINAS;
    if (s == "p384_1t_mont128")   return EngineKind::P384_1T_MONT128;
    if (s == "p384_1t_cios")      return EngineKind::P384_1T_CIOS;
    if (s == "p384_2t_solinas")   return EngineKind::P384_2T_SOLINAS;
    if (s == "p384_2t_mont128")   return EngineKind::P384_2T_MONT128;
    if (s == "ed448_1t_karatsuba")return EngineKind::ED448_1T_KAR;
    if (s == "ed448_1t_mont224")  return EngineKind::ED448_1T_MONT224;
    if (s == "ed448_2t_karatsuba")return EngineKind::ED448_2T_KAR;
    if (s == "ed448_2t_mont224")  return EngineKind::ED448_2T_MONT224;
    if (s == "bls381_1t_cios_w4_z6") return EngineKind::BLS381_1T_CIOS;
    if (s == "bls381_2t_cios_w4_z6") return EngineKind::BLS381_2T_CIOS;
    std::fprintf(stderr, "Unknown engine '%s'\n", s.c_str());
    std::exit(2);
}

static void parse_u64_seed_list(const std::string& arg, std::vector<u64>& out) {
    std::stringstream ss(arg);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        char* endp = nullptr;
        unsigned long long v = std::strtoull(tok.c_str(), &endp, 0);
        if (!endp || *endp != '\0') {
            std::fprintf(stderr, "Invalid --cycle-seed token '%s'\n", tok.c_str());
            std::exit(2);
        }
        out.push_back(static_cast<u64>(v));
    }
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string mode = "sweep";
    std::string out_json;
    std::string cycles_filter = "all";
    std::vector<u64> cycle_seeds;
    int warmup_sec = 3;
    int prod_sec = 35;
    bool seconds_specified = false;
    double ops_scale = 1.0;
    u32 min_cycle_steps = 0u;
    bool p384_only = false;

    ShowdownGeoms sg{};
    EngineKind p384_champ  = EngineKind::P384_1T_SOLINAS;
    EngineKind ed448_champ = EngineKind::ED448_1T_KAR;
    EngineKind bls_champ   = EngineKind::BLS381_1T_CIOS;
    GeomSpec p384_champ_g  = sg.p384_1t;
    GeomSpec ed448_champ_g = sg.ed448_1t;
    GeomSpec bls_champ_g   = sg.bls_1t;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_json = argv[++i];
        else if (std::strcmp(argv[i], "--warmup-sec") == 0 && i + 1 < argc) warmup_sec = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--seconds") == 0 && i + 1 < argc) { prod_sec = std::atoi(argv[++i]); seconds_specified = true; }
        else if (std::strcmp(argv[i], "--ops-scale") == 0 && i + 1 < argc) ops_scale = std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--min-cycle-steps") == 0 && i + 1 < argc) min_cycle_steps = static_cast<u32>(std::strtoul(argv[++i], nullptr, 0));
        else if (std::strcmp(argv[i], "--p384-only") == 0) p384_only = true;
        else if ((std::strcmp(argv[i], "--cycle-seed") == 0 || std::strcmp(argv[i], "--cycle-seeds") == 0) && i + 1 < argc) {
            parse_u64_seed_list(argv[++i], cycle_seeds);
        }
        else if (std::strcmp(argv[i], "--ed448-k256-only") == 0) cycles_filter = "ed448_256";
        else if (std::strcmp(argv[i], "--cycles-filter") == 0 && i + 1 < argc) cycles_filter = argv[++i];
        else if (std::strcmp(argv[i], "--p384-1t-geom") == 0 && i + 1 < argc) sg.p384_1t = parse_geom(argv[++i]);
        else if (std::strcmp(argv[i], "--p384-1t-mont-geom") == 0 && i + 1 < argc) sg.p384_1t_mont = parse_geom(argv[++i]);
        else if (std::strcmp(argv[i], "--p384-2t-geom") == 0 && i + 1 < argc) sg.p384_2t = parse_geom(argv[++i]);
        else if (std::strcmp(argv[i], "--ed448-1t-geom") == 0 && i + 1 < argc) sg.ed448_1t = parse_geom(argv[++i]);
        else if (std::strcmp(argv[i], "--ed448-2t-geom") == 0 && i + 1 < argc) sg.ed448_2t = parse_geom(argv[++i]);
        else if (std::strcmp(argv[i], "--bls-1t-geom") == 0 && i + 1 < argc) sg.bls_1t = parse_geom(argv[++i]);
        else if (std::strcmp(argv[i], "--bls-2t-geom") == 0 && i + 1 < argc) sg.bls_2t = parse_geom(argv[++i]);
        else if (std::strcmp(argv[i], "--p384-champ") == 0 && i + 1 < argc) p384_champ = parse_engine(argv[++i]);
        else if (std::strcmp(argv[i], "--p384-champ-geom") == 0 && i + 1 < argc) p384_champ_g = parse_geom(argv[++i]);
        else if (std::strcmp(argv[i], "--ed448-champ") == 0 && i + 1 < argc) ed448_champ = parse_engine(argv[++i]);
        else if (std::strcmp(argv[i], "--ed448-champ-geom") == 0 && i + 1 < argc) ed448_champ_g = parse_geom(argv[++i]);
        else if (std::strcmp(argv[i], "--bls-champ") == 0 && i + 1 < argc) bls_champ = parse_engine(argv[++i]);
        else if (std::strcmp(argv[i], "--bls-champ-geom") == 0 && i + 1 < argc) bls_champ_g = parse_geom(argv[++i]);
        else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 2;
        }
    }

    if (mode == "burnin-all" && !seconds_specified) {
        prod_sec = 300;
    }

    int dev_count = 0;
    WALK_CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (dev_count <= 0) { std::fprintf(stderr, "No CUDA GPU found.\n"); return 1; }
    cudaDeviceProp prop{};
    WALK_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int runtime_ver = 0, driver_ver = 0;
    WALK_CUDA_CHECK(cudaRuntimeGetVersion(&runtime_ver));
    WALK_CUDA_CHECK(cudaDriverGetVersion(&driver_ver));
    NvmlMonitor nvml;

    std::printf("GPU: %s (sm_%d%d, %d SMs, L2=%.1f MiB, %.2f GiB) | CUDA rt=%d drv=%d | NVML=%s\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.l2CacheSize / (1024.0 * 1024.0),
                prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
                runtime_ver, driver_ver, nvml.available() ? "ACTIVE" : "UNAVAILABLE");

    if (mode == "sweep") {
        return run_mode_sweep(prop, runtime_ver, driver_ver, nvml, out_json, warmup_sec, ops_scale);
    } else if (mode == "showdown") {
        return run_mode_showdown(prop, runtime_ver, driver_ver, nvml, out_json, warmup_sec, sg, ops_scale, p384_only);
    } else if (mode == "abc") {
        return run_mode_abc(prop, runtime_ver, driver_ver, nvml, out_json, warmup_sec,
                            p384_champ, p384_champ_g, ed448_champ, ed448_champ_g, bls_champ, bls_champ_g, ops_scale);
    } else if (mode == "cycles") {
        if (cycles_filter == "ed448_256") {
            return run_mode_cycles_ed448_k256(prop, runtime_ver, driver_ver, nvml, out_json,
                                              ed448_champ, ed448_champ_g, cycle_seeds);
        } else if (cycles_filter == "all") {
            u64 seed0 = cycle_seeds.empty() ? 0ull : cycle_seeds[0];
            return run_mode_cycles(prop, runtime_ver, driver_ver, nvml, out_json,
                                   p384_champ, p384_champ_g, ed448_champ, ed448_champ_g, bls_champ, bls_champ_g, seed0, min_cycle_steps);
        } else {
            std::fprintf(stderr, "Unknown --cycles-filter '%s' (expected 'all' or 'ed448_256')\n", cycles_filter.c_str());
            return 2;
        }
    } else if (mode == "p384-prod") {
        return run_mode_p384_prod(prop, runtime_ver, driver_ver, nvml, out_json, warmup_sec,
                                  p384_champ, p384_champ_g, prod_sec);
    } else if (mode == "burnin-all") {
        return run_mode_burnin_all(prop, runtime_ver, driver_ver, nvml, out_json, warmup_sec,
                                   p384_champ, p384_champ_g, ed448_champ, ed448_champ_g, bls_champ, bls_champ_g, prod_sec);
    } else {
        std::fprintf(stderr, "Unknown --mode '%s'\n", mode.c_str());
        return 2;
    }
}
