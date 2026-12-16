#!/usr/bin/env python3
"""Cryptanalytic Security Bounds Model (IEEE TIFS Table VI) for Paper #3.

Computes exact full-ECDLP (Pollard rho) and adversary-tiered partial-key-leak
Pollard Kangaroo security bounds for:
  1. NIST P-384 (secp384r1): 384-bit prime order, Aut(E) = Z/2 (|G| = 2)
  2. Ed448 Goldilocks (RFC 7748/8032): 446-bit prime subgroup l_448, cofactor h = 4,
     RFC 8032 clamping -> 445 free secret bits (s = 2^447 + 4*k, k in [0, 2^445)),
     Aut(E) = Z/2 (|G| = 2)
  3. BLS12-381 G1: 254.857-bit prime subgroup r_255, CM D_CM = -3 (j = 0),
     GLV Aut(E) = Z/6 (|G| = 6 -> sqrt(6)x orbit reduction)

Strict epistemic & reproducibility discipline:
  - Anchored 100% to archived [M]/[V] JSONs (ZERO hardcoded benchmark rates, ZERO
    fabricated numbers). Automatically ingests optional Phase 3 `--maxq-walks <json>`
    (and optional `--maxq-kangaroo <json>`) for RTX PRO 6000 Max-Q (188 SM, 300 W).
  - Explicitly includes the DP tail overhead in every Kangaroo bound:
        E[ops] = c_emp * 2 * sqrt(W) + m * 2^d
    calibrated directly from the 65 live GPU solves in `phase2_kangaroo_rtx5090.json`.
  - ZERO `assert` statements (100% immune to `python -O` / `python -OO`).
  - Read-only by default: compares freshly computed deterministic JSON byte-for-byte
    against `results/phase2_security_bounds.json` (`[ARCHIVE MATCH]`).

Usage:
    python scripts/security_bounds_model.py              # verify & [ARCHIVE MATCH]
    python -O scripts/security_bounds_model.py           # same, immune to -O
    python scripts/security_bounds_model.py --write      # regenerate archived JSON
    python scripts/security_bounds_model.py --maxq-walks results/phase3_walks_maxq.json --out tmp.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CURVE_JSON = ROOT / "results" / "phase0_curve_verification.json"
DEFAULT_CERTS_JSON = ROOT / "results" / "phase2_primality_cm_certs.json"
DEFAULT_LAPTOP_WALKS = ROOT / "results" / "phase2_walks_rtx5090_laptop.json"
DEFAULT_LAPTOP_KANGAROO = ROOT / "results" / "phase2_kangaroo_rtx5090.json"
DEFAULT_ARCHIVE_JSON = ROOT / "results" / "phase2_security_bounds.json"

# Exact curve group orders (matching scripts/verify_curves_384_448.py)
P256_N_REF = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
P384_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFC7634D81F4372DDF581A0DB248B0A77AECEC196ACCC52973
ED448_L = (1 << 446) - 13818066809895115352007386748515426880336692474882178609894547503885
BLS_R = 0x73EDA753299D7D483339D80809A1D80553BDA402FFFE5BFEFFFFFFFF00000001

# Physical & architectural constants
SECONDS_PER_DAY = 86_400.0
SECONDS_PER_WEEK = 7.0 * SECONDS_PER_DAY
SECONDS_PER_MONTH = 30.0 * SECONDS_PER_DAY
SECONDS_PER_YEAR = 365.25 * SECONDS_PER_DAY
JOULES_PER_KWH = 3.6e6
JOULES_PER_MWH = 3.6e9
DP_RECORD_BYTES = 32  # Verified 32-byte coalesced DP record from Phase 2 memcmp replay
KANGAROO_DP_TAIL_TARGET_FRAC = 0.10  # Target m*2^d <= 10% of c_emp * 2*sqrt(W)
KANGAROO_MIN_DP_BITS = 8  # Minimum practical DP filter (keeps host ingestion feasible)

# Phase 3 target workstation hardware specification (RTX PRO 6000 Blackwell Max-Q)
MAXQ_SPEC_SMS = 188
MAXQ_SPEC_TDP_W = 300.0
MAXQ_SPEC_L2_MIB = 128.0

# Partial-key-leak entropy grid (unknown secret bits b)
PARTIAL_LEAK_BITS = (56, 64, 72, 80, 96, 112, 128)

# Adversary tiers
ADVERSARY_TIERS: list[dict[str, Any]] = [
    {
        "tier_id": "single_gpu_1d",
        "label": "Single GPU, 1 day",
        "profile": "Individual researcher / commodity node",
        "n_gpus": 1,
        "duration_days": 1.0,
        "duration_s": SECONDS_PER_DAY,
    },
    {
        "tier_id": "rig_8gpu_1w",
        "label": "8-GPU rig, 1 week",
        "profile": "Academic lab / single 8x Blackwell server",
        "n_gpus": 8,
        "duration_days": 7.0,
        "duration_s": SECONDS_PER_WEEK,
    },
    {
        "tier_id": "cluster_1000gpu_1m",
        "label": "1,000-GPU cluster, 1 month",
        "profile": "Well-funded organization / commercial cloud cluster",
        "n_gpus": 1_000,
        "duration_days": 30.0,
        "duration_s": SECONDS_PER_MONTH,
    },
    {
        "tier_id": "state_100000gpu_1y",
        "label": "100,000-GPU cluster, 1 year",
        "profile": "Nation-state / hyperscale supercomputer",
        "n_gpus": 100_000,
        "duration_days": 365.25,
        "duration_s": SECONDS_PER_YEAR,
    },
]


# ---------------------------------------------------------------------------
# Runtime Check Ledger (ZERO `assert`, 100% immune to `python -O`)
# ---------------------------------------------------------------------------

class ModelError(RuntimeError):
    """Raised whenever an input invariant or mathematical check fails."""


class CheckLedger:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0

    def check(self, condition: bool, message: str) -> None:
        if not condition:
            self.failed += 1
            raise ModelError(f"CHECK FAILED: {message}")
        self.passed += 1


def round_f(x: float, ndigits: int = 6) -> float:
    return round(float(x), ndigits)


def fmt_sci_from_log10(log10_val: float, sig: int = 3) -> str:
    """Format 10^log10_val cleanly without float overflow even for 10^60."""
    exp = math.floor(log10_val)
    mant = 10.0 ** (log10_val - exp)
    if mant >= 9.9995:
        mant /= 10.0
        exp += 1
    return f"{mant:.{sig}f}e{exp:+d}"


def format_duration_human(seconds: float) -> str:
    if seconds < 1.0:
        return f"{seconds * 1e3:.2f} ms"
    if seconds < 60.0:
        return f"{seconds:.2f} s"
    if seconds < 3600.0:
        return f"{seconds / 60.0:.2f} min"
    if seconds < SECONDS_PER_DAY:
        return f"{seconds / 3600.0:.2f} h"
    if seconds < SECONDS_PER_YEAR:
        return f"{seconds / SECONDS_PER_DAY:.2f} d"
    years = seconds / SECONDS_PER_YEAR
    if years < 1e6:
        return f"{years:.2f} yr"
    return f"{fmt_sci_from_log10(math.log10(years), 2)} yr"


# ---------------------------------------------------------------------------
# Archived Input Extraction
# ---------------------------------------------------------------------------

def extract_walk_champions(walks_path: Path, ledger: CheckLedger) -> dict[str, Any]:
    """Extract Stage A champion engine per curve directly from a timed walks JSON."""
    ledger.check(walks_path.exists(), f"Walks JSON not found: {walks_path}")
    raw = json.loads(walks_path.read_text(encoding="utf-8"))
    gpu = raw.get("gpu")
    variants = raw.get("variants")
    ledger.check(isinstance(gpu, dict) and isinstance(variants, list), f"Malformed walks JSON: {walks_path}")

    curve_map = {
        "nist_p384": "nist_p384",
        "ed448": "ed448",
        "bls12_381": "bls12_381",
    }
    best: dict[str, dict[str, Any]] = {}
    for v in variants:
        c = v.get("curve")
        if c not in curve_map:
            continue
        if v.get("stage") != "stage_a_prod_dp":
            continue
        ledger.check(v.get("total_dp_overflow", -1) == 0, f"Non-zero dp_overflow in {v.get('id')}")
        gits = float(v["median_gits"])
        ledger.check(gits > 0.0, f"Invalid median_gits in {v.get('id')}")
        if c not in best or gits > float(best[c]["median_gits"]):
            best[c] = v

    for c in ("nist_p384", "ed448", "bls12_381"):
        ledger.check(c in best, f"Missing Stage A champion for curve '{c}' in {walks_path}")

    champions: dict[str, Any] = {}
    for c in ("nist_p384", "ed448", "bls12_381"):
        v = best[c]
        rate_its = float(v["median_gits"]) * 1e9
        power_w = float(v["median_power_w"])
        eff_mits_per_w = float(v["efficiency_mits_per_w"])
        ledger.check(power_w > 0.0 and eff_mits_per_w > 0.0, f"Invalid NVML power/efficiency in {v['id']}")
        # Cross-check efficiency consistency within 1%
        recomputed_eff = (rate_its / 1e6) / power_w
        ledger.check(
            abs(recomputed_eff - eff_mits_per_w) / eff_mits_per_w < 0.01,
            f"Efficiency mismatch for {v['id']}: {recomputed_eff} vs {eff_mits_per_w}",
        )
        champions[c] = {
            "engine_id": v["id"],
            "geometry": v["geometry"],
            "threads_per_elem": int(v["threads_per_elem"]),
            "n_walkers": int(v["n_walkers"]),
            "regs_per_thread": int(v["regs_per_thread"]),
            "local_bytes": int(v["local_bytes"]),
            "median_gits": round_f(float(v["median_gits"]), 6),
            "median_its": round_f(rate_its, 2),
            "median_power_w": round_f(power_w, 2),
            "median_sm_clock_mhz": round_f(float(v["median_sm_clock_mhz"]), 1),
            "efficiency_mits_per_w": round_f(eff_mits_per_w, 4),
            "recomputed_efficiency_mits_per_w": round_f(recomputed_eff, 4),
            "cv_pct": round_f(float(v["cv_pct"]), 4),
            "total_dp_overflow": int(v["total_dp_overflow"]),
        }

    return {
        "source_json": walks_path.relative_to(ROOT).as_posix() if walks_path.is_relative_to(ROOT) else str(walks_path),
        "gpu": {
            "name": gpu["name"],
            "compute_capability": gpu["compute_capability"],
            "multiprocessors": int(gpu["multiprocessors"]),
            "l2_cache_mib": float(gpu.get("l2_cache_mib", 0.0)),
            "nvml_active": bool(gpu.get("nvml_active", False)),
        },
        "champions": champions,
    }


def extract_kangaroo_calibration(kang_path: Path, ledger: CheckLedger) -> dict[str, Any]:
    """Extract empirical Kangaroo DP-tail calibration directly from archived live solves."""
    ledger.check(kang_path.exists(), f"Kangaroo JSON not found: {kang_path}")
    raw = json.loads(kang_path.read_text(encoding="utf-8"))
    groups = raw.get("groups")
    ledger.check(isinstance(groups, list) and len(groups) > 0, f"Malformed Kangaroo JSON: {kang_path}")

    group_stats: dict[str, Any] = {}
    total_solves = 0
    weighted_c_num = 0.0
    c_64_list: list[float] = []

    for g in groups:
        gid = g["group_id"]
        curve = g["curve"]
        b = int(g["range_bits"])
        m = int(g["n_walkers"])
        d = int(g["dp_bits"])
        trials = g["trials"]
        n_trials = len(trials)
        ledger.check(n_trials == int(g["total_trials"]) and n_trials == int(g["solved_count"]), f"{gid}: incomplete solves")
        ledger.check(int(g["total_dp_overflow"]) == 0, f"{gid}: non-zero dp_overflow")

        ops_list = [int(tr["ops"]) for tr in trials]
        gits_list = [float(tr["gits"]) for tr in trials]
        wall_list = [float(tr["wall_s"]) for tr in trials]

        mean_ops = sum(ops_list) / n_trials
        med_ops = statistics.median(ops_list)
        two_sqrt_w = 2.0 * (2.0 ** (b / 2.0))
        dp_tail_ops = float(m * (1 << d))
        raw_ratio = mean_ops / two_sqrt_w
        c_emp_pre_tail = (mean_ops - dp_tail_ops) / two_sqrt_w
        ledger.check(c_emp_pre_tail > 0.0, f"{gid}: negative c_emp_pre_tail {c_emp_pre_tail}")

        # Steady-state throughput: for 56-bit P-384 (where trials 0..28 ran before 33 W thermal clamp
        # and trials 30..49 ran at steady 33 W), record both overall median, steady-state tail median,
        # and peak pre-throttle burst rate transparently.
        med_gits = statistics.median(gits_list)
        max_gits = max(gits_list)
        min_gits = min(gits_list)
        mean_wall_gits = (sum(ops_list) / sum(wall_list)) / 1e9

        group_stats[gid] = {
            "curve": curve,
            "engine": g["engine"],
            "range_bits": b,
            "n_trials": n_trials,
            "n_walkers": m,
            "dp_bits": d,
            "two_sqrt_w": round_f(two_sqrt_w, 2),
            "dp_tail_ops": int(m * (1 << d)),
            "dp_tail_frac_of_2sqrtw": round_f(dp_tail_ops / two_sqrt_w, 6),
            "dp_tail_share_of_mean_ops_pct": round_f(100.0 * dp_tail_ops / mean_ops, 4),
            "mean_ops": round_f(mean_ops, 2),
            "median_ops": round_f(med_ops, 2),
            "raw_ratio_to_2sqrtw": round_f(raw_ratio, 6),
            "c_emp_pre_tail": round_f(c_emp_pre_tail, 6),
            "median_gits": round_f(med_gits, 6),
            "aggregate_ops_per_wall_s_gits": round_f(mean_wall_gits, 6),
            "min_trial_gits": round_f(min_gits, 6),
            "max_trial_gits": round_f(max_gits, 6),
            "total_dp_overflow": 0,
        }

        total_solves += n_trials
        weighted_c_num += n_trials * c_emp_pre_tail
        if b == 64:
            c_64_list.append(c_emp_pre_tail)

    ledger.check(total_solves > 0, "Zero Kangaroo solves found")
    c_pooled_all = weighted_c_num / total_solves
    c_pooled_64 = sum(c_64_list) / len(c_64_list) if c_64_list else c_pooled_all
    c_n50_p384_56b = group_stats["nist_p384_56bit"]["c_emp_pre_tail"] if "nist_p384_56bit" in group_stats else c_pooled_all

    # Per-curve 64-bit steady-state calibration map
    per_curve_64b: dict[str, dict[str, Any]] = {}
    for gid, curve_key in (
        ("nist_p384_64bit", "nist_p384"),
        ("ed448_64bit", "ed448"),
        ("bls12_381_64bit", "bls12_381"),
    ):
        ledger.check(gid in group_stats, f"Missing required 64-bit Kangaroo group '{gid}'")
        gs = group_stats[gid]
        per_curve_64b[curve_key] = {
            "source_group": gid,
            "n_trials": gs["n_trials"],
            "n_walkers_per_gpu": gs["n_walkers"],
            "c_emp_pre_tail_64b": gs["c_emp_pre_tail"],
            "c_emp_n50_calibrated": c_n50_p384_56b,
            "c_emp_pooled_all65": round_f(c_pooled_all, 6),
            "measured_kangaroo_median_gits": gs["median_gits"],
            "measured_kangaroo_agg_gits": gs["aggregate_ops_per_wall_s_gits"],
        }

    return {
        "source_json": kang_path.relative_to(ROOT).as_posix() if kang_path.is_relative_to(ROOT) else str(kang_path),
        "total_verified_solves": total_solves,
        "c_emp_n50_p384_56bit": round_f(c_n50_p384_56b, 6),
        "c_emp_pooled_64bit_15solves": round_f(c_pooled_64, 6),
        "c_emp_pooled_all_65solves": round_f(c_pooled_all, 6),
        "groups": group_stats,
        "per_curve_64bit": per_curve_64b,
    }


# ---------------------------------------------------------------------------
# Full ECDLP Pollard Rho & Partial-Key-Leak Kangaroo Cost Evaluators
# ---------------------------------------------------------------------------

def compute_full_ecdlp_rho(
    curve_id: str,
    order_n: int,
    aut_order: int,
    rate_its: float,
    power_w: float,
    extra_notes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute exact full-ECDLP Pollard rho steps, GPU-years, and energy (MWh)."""
    log2_n = math.log2(order_n)
    # Expected steps = sqrt(pi * n / (2 * |G|))
    log2_expected_ops = 0.5 * (log2_n + math.log2(math.pi) - 1.0 - math.log2(aut_order))
    # Median (50% collision) steps = sqrt(2 * ln(2) * n / |G|)
    log2_median_ops = 0.5 * (log2_n + math.log2(2.0 * math.log(2.0)) - math.log2(aut_order))
    # Orbit-reduced classical bit-security = log2(sqrt(n / |G|))
    log2_sqrt_n_over_g = 0.5 * (log2_n - math.log2(aut_order))

    log10_ops = log2_expected_ops * math.log10(2.0)
    log10_gpu_s = log10_ops - math.log10(rate_its)
    log10_gpu_yr = log10_gpu_s - math.log10(SECONDS_PER_YEAR)
    log10_100k_cluster_yr = log10_gpu_yr - 5.0

    # Energy (J) = E[ops] / (rate_its / power_w) = E[ops] * power_w / rate_its
    eff_its_per_w = rate_its / power_w
    log10_energy_j = log10_ops - math.log10(eff_its_per_w)
    log10_energy_mwh = log10_energy_j - math.log10(JOULES_PER_MWH)

    res: dict[str, Any] = {
        "curve_id": curve_id,
        "subgroup_order_bits": order_n.bit_length(),
        "subgroup_order_log2": round_f(log2_n, 6),
        "automorphism_order": aut_order,
        "orbit_speedup_factor": round_f(math.sqrt(aut_order), 6),
        "expected_ops_log2": round_f(log2_expected_ops, 4),
        "median_ops_log2": round_f(log2_median_ops, 4),
        "sqrt_n_over_G_log2": round_f(log2_sqrt_n_over_g, 4),
        "expected_ops_sci": fmt_sci_from_log10(log10_ops, 3),
        "rate_gits": round_f(rate_its / 1e9, 6),
        "power_w": round_f(power_w, 2),
        "efficiency_mits_per_w": round_f(eff_its_per_w / 1e6, 4),
        "gpu_years_log10": round_f(log10_gpu_yr, 4),
        "gpu_years_sci": fmt_sci_from_log10(log10_gpu_yr, 3),
        "cluster_100k_gpu_years_log10": round_f(log10_100k_cluster_yr, 4),
        "cluster_100k_gpu_years_sci": fmt_sci_from_log10(log10_100k_cluster_yr, 3),
        "energy_mwh_log10": round_f(log10_energy_mwh, 4),
        "energy_mwh_sci": fmt_sci_from_log10(log10_energy_mwh, 3),
    }
    if extra_notes:
        res.update(extra_notes)
    return res


def choose_dp_bits(b_unknown: float, c_emp: float, m_total: int) -> int:
    """Choose DP bit threshold d keeping DP tail m*2^d <= 10% of c_emp*2*sqrt(W), d >= 8."""
    base_ops = c_emp * 2.0 * (2.0 ** (b_unknown / 2.0))
    ratio = (KANGAROO_DP_TAIL_TARGET_FRAC * base_ops) / float(m_total)
    if ratio <= float(1 << KANGAROO_MIN_DP_BITS):
        return KANGAROO_MIN_DP_BITS
    return max(KANGAROO_MIN_DP_BITS, int(math.floor(math.log2(ratio))))


def eval_kangaroo_cost(
    b_unknown: float,
    c_emp: float,
    m_per_gpu: int,
    n_gpus: int,
    rate_its_per_gpu: float,
    power_w_per_gpu: float,
) -> dict[str, Any]:
    """Evaluate E[ops] = c_emp * 2*sqrt(2^b) + (n_gpus * m_per_gpu) * 2^d."""
    m_total = n_gpus * m_per_gpu
    d_bits = choose_dp_bits(b_unknown, c_emp, m_total)
    base_ops = c_emp * 2.0 * (2.0 ** (b_unknown / 2.0))
    dp_tail_ops = float(m_total) * (2.0 ** d_bits)
    total_ops = base_ops + dp_tail_ops

    agg_rate = float(n_gpus) * rate_its_per_gpu
    agg_power_w = float(n_gpus) * power_w_per_gpu
    wall_s = total_ops / agg_rate
    energy_j = wall_s * agg_power_w
    energy_kwh = energy_j / JOULES_PER_KWH
    energy_mwh = energy_j / JOULES_PER_MWH

    expected_dps = total_ops / (2.0 ** d_bits)
    dp_table_gib = (expected_dps * DP_RECORD_BYTES) / float(1 << 30)
    dp_tail_share_pct = 100.0 * dp_tail_ops / total_ops

    return {
        "unknown_bits": round_f(b_unknown, 4),
        "c_emp": round_f(c_emp, 6),
        "m_total_kangaroos": m_total,
        "dp_bits": d_bits,
        "base_ops_sci": fmt_sci_from_log10(math.log10(base_ops), 3),
        "dp_tail_ops_sci": fmt_sci_from_log10(math.log10(dp_tail_ops), 3),
        "total_ops_sci": fmt_sci_from_log10(math.log10(total_ops), 3),
        "total_ops_log2": round_f(math.log2(total_ops), 4),
        "dp_tail_share_pct": round_f(dp_tail_share_pct, 3),
        "dp_tail_dominated": dp_tail_share_pct > 25.0,
        "expected_dps_sci": fmt_sci_from_log10(math.log10(expected_dps), 3),
        "dp_table_gib": round_f(dp_table_gib, 4),
        "wall_seconds": round_f(wall_s, 4) if wall_s < 1e12 else None,
        "wall_seconds_log10": round_f(math.log10(wall_s), 4),
        "wall_human": format_duration_human(wall_s),
        "energy_kwh": round_f(energy_kwh, 4) if energy_kwh < 1e12 else None,
        "energy_mwh_log10": round_f(math.log10(energy_mwh), 4),
        "energy_mwh_sci": fmt_sci_from_log10(math.log10(energy_mwh), 3),
    }


def solve_max_breakable_bits(
    c_emp: float,
    m_per_gpu: int,
    n_gpus: int,
    duration_s: float,
    rate_its_per_gpu: float,
) -> float:
    """Exact bisection for max unknown bits b s.t. E[ops(b, N_GPU, d(b))] <= N_GPU * R * T."""
    ops_budget = float(n_gpus) * rate_its_per_gpu * duration_s
    m_total = n_gpus * m_per_gpu
    min_possible_tail = float(m_total) * float(1 << KANGAROO_MIN_DP_BITS)
    if ops_budget <= min_possible_tail:
        return 0.0

    lo = 0.0
    hi = 256.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        d = choose_dp_bits(mid, c_emp, m_total)
        total_ops = c_emp * 2.0 * (2.0 ** (mid / 2.0)) + float(m_total) * (2.0 ** d)
        if total_ops <= ops_budget:
            lo = mid
        else:
            hi = mid
    return lo


def build_hardware_security_block(
    hw_id: str,
    hw_label: str,
    epistemic_tag: str,
    sms: int,
    l2_mib: float,
    power_note: str,
    curve_rates_rho: dict[str, dict[str, float]],
    curve_rates_kang: dict[str, dict[str, float]],
    c_emp_n50: float,
    ledger: CheckLedger,
) -> dict[str, Any]:
    """Build complete Table VI full-ECDLP + partial-key-leak Kangaroo tables for one GPU profile."""
    curve_specs = [
        ("nist_p384", "NIST P-384 (secp384r1)", P384_N, 2, 384),
        ("ed448", "Ed448 Goldilocks (RFC 8032)", ED448_L, 2, 445),
        ("bls12_381", "BLS12-381 G1 (Z/6 GLV)", BLS_R, 6, 255),
    ]

    full_ecdlp: dict[str, Any] = {}
    for cid, label, order_n, aut_g, free_bits in curve_specs:
        r_info = curve_rates_rho[cid]
        extra: dict[str, Any] = {
            "curve_label": label,
            "free_secret_bits": free_bits,
        }
        if cid == "ed448":
            # Explicitly document RFC 8032 clamping (445 free bits, cofactor 4)
            log2_clamped_rho_ideal = 0.5 * (445.0 + math.log2(math.pi) - 1.0 - math.log2(2.0))
            log2_gpr_kang = math.log2(1.36) + 445.0 / 2.0
            log2_vow_kang = 1.0 + 445.0 / 2.0
            extra["rfc8032_clamping"] = {
                "cofactor": 4,
                "fixed_low_bits_zero": 2,
                "fixed_bit_447_one": True,
                "fixed_high_bits_448_455_zero": 8,
                "free_secret_bits": 445,
                "scalar_form": "s = 2^447 + 4*k, k in [0, 2^445 - 1]",
                "clamped_interval_log2_W": 445.0,
                "idealized_birthday_on_2_445_z2_log2": round_f(log2_clamped_rho_ideal, 4),
                "gpr2010_z2_kangaroo_1p36sqrtW_log2": round_f(log2_gpr_kang, 4),
                "vow1999_kangaroo_2sqrtW_log2": round_f(log2_vow_kang, 4),
                "note": (
                    "RFC 8032 clamping narrows the scalar interval to 2^445 (~l_448 / 2), reducing "
                    "idealized birthday space by 0.5 bits (222.33 vs 222.83), while full-subgroup "
                    "Pollard rho pays 222.83 bits and Galbraith-Pollard-Ruprai Z/2 interval Kangaroo "
                    "pays 222.94 bits."
                ),
            }
        full_ecdlp[cid] = compute_full_ecdlp_rho(
            cid, order_n, aut_g, r_info["rate_its"], r_info["power_w"], extra_notes=extra
        )

    # Algebraic security-margin contrasts (exact, independent of GPU clock)
    p256_rho_log2 = 0.5 * (math.log2(P256_N_REF) + math.log2(math.pi) - 1.0 - math.log2(2.0))
    bls_rho_log2 = full_ecdlp["bls12_381"]["expected_ops_log2"]
    p384_rho_log2 = full_ecdlp["nist_p384"]["expected_ops_log2"]
    ed448_rho_log2 = full_ecdlp["ed448"]["expected_ops_log2"]
    ed448_clamped_ideal_log2 = full_ecdlp["ed448"]["rfc8032_clamping"]["idealized_birthday_on_2_445_z2_log2"]

    security_margin_contrast = {
        "nist_p256_reference_rho_log2": round_f(p256_rho_log2, 4),
        "bls12_381_g1_rho_log2": bls_rho_log2,
        "nist_p384_rho_log2": p384_rho_log2,
        "ed448_full_subgroup_rho_log2": ed448_rho_log2,
        "ed448_clamped_ideal_log2": ed448_clamped_ideal_log2,
        "bls12_381_vs_p256_delta_bits": round_f(bls_rho_log2 - p256_rho_log2, 4),
        "p384_over_bls12_381_delta_bits": round_f(p384_rho_log2 - bls_rho_log2, 4),
        "ed448_over_bls12_381_delta_bits": round_f(ed448_rho_log2 - bls_rho_log2, 4),
        "ed448_clamped_over_bls12_381_delta_bits": round_f(ed448_clamped_ideal_log2 - bls_rho_log2, 4),
    }

    # Partial-key-leak Kangaroo tables:
    #   (A) Primary empirically calibrated model (per-curve 64-bit c_emp & measured Kangaroo rate)
    #   (B) Attacker-favorable sensitivity bound (n=50 high-sample c_emp=1.0360 & Stage A walk rate)
    partial_leak_by_curve: dict[str, Any] = {}
    for cid, label, _, _, free_bits in curve_specs:
        k_info = curve_rates_kang[cid]
        r_info = curve_rates_rho[cid]

        c_emp_64b = k_info["c_emp_64b"]
        m_gpu_kang = int(k_info["m_per_gpu"])
        rate_kang = k_info["rate_its"]
        power_w = k_info["power_w"]

        # Sweep b in {56, 64, 72, 80, 96, 112, 128} across all 4 adversary tiers
        entropy_grid: dict[str, Any] = {}
        for b in PARTIAL_LEAK_BITS:
            tier_entries: dict[str, Any] = {}
            for tier in ADVERSARY_TIERS:
                tid = tier["tier_id"]
                ev = eval_kangaroo_cost(
                    b_unknown=float(b),
                    c_emp=c_emp_64b,
                    m_per_gpu=m_gpu_kang,
                    n_gpus=tier["n_gpus"],
                    rate_its_per_gpu=rate_kang,
                    power_w_per_gpu=power_w,
                )
                ev["within_tier_budget"] = (10.0 ** ev["wall_seconds_log10"]) <= tier["duration_s"]
                ev["leaked_bits_required"] = free_bits - b
                tier_entries[tid] = ev
            entropy_grid[f"{b}bit"] = {
                "unknown_bits": b,
                "leaked_bits_required": free_bits - b,
                "tiers": tier_entries,
            }

        # Exact max breakable unknown bits per adversary tier (both empirical 64b & attacker-favorable)
        tier_reach: dict[str, Any] = {}
        for tier in ADVERSARY_TIERS:
            tid = tier["tier_id"]
            bmax_emp = solve_max_breakable_bits(
                c_emp=c_emp_64b,
                m_per_gpu=m_gpu_kang,
                n_gpus=tier["n_gpus"],
                duration_s=tier["duration_s"],
                rate_its_per_gpu=rate_kang,
            )
            ev_at_bmax_emp = eval_kangaroo_cost(
                b_unknown=bmax_emp,
                c_emp=c_emp_64b,
                m_per_gpu=m_gpu_kang,
                n_gpus=tier["n_gpus"],
                rate_its_per_gpu=rate_kang,
                power_w_per_gpu=power_w,
            )
            bmax_opt = solve_max_breakable_bits(
                c_emp=c_emp_n50,
                m_per_gpu=int(r_info["n_walkers"]),
                n_gpus=tier["n_gpus"],
                duration_s=tier["duration_s"],
                rate_its_per_gpu=r_info["rate_its"],
            )
            ledger.check(bmax_opt >= bmax_emp - 1.5, f"Unexpected inversion of sensitivity bound for {cid}/{tid}")

            budget_energy_mwh = (float(tier["n_gpus"]) * power_w * tier["duration_s"]) / JOULES_PER_MWH
            tier_reach[tid] = {
                "tier_label": tier["label"],
                "n_gpus": tier["n_gpus"],
                "duration_days": tier["duration_days"],
                "budget_energy_mwh": round_f(budget_energy_mwh, 4),
                "empirical_64b_calibrated": {
                    "max_breakable_unknown_bits": round_f(bmax_emp, 2),
                    "max_breakable_int_bits": int(math.floor(bmax_emp)),
                    "min_leaked_bits_for_break": round_f(free_bits - bmax_emp, 2),
                    "dp_bits_at_bmax": ev_at_bmax_emp["dp_bits"],
                    "dp_tail_share_pct_at_bmax": ev_at_bmax_emp["dp_tail_share_pct"],
                    "dp_table_gib_at_bmax": ev_at_bmax_emp["dp_table_gib"],
                },
                "attacker_favorable_n50_stage_a": {
                    "c_emp_used": round_f(c_emp_n50, 6),
                    "rate_gits_used": round_f(r_info["rate_its"] / 1e9, 6),
                    "max_breakable_unknown_bits": round_f(bmax_opt, 2),
                    "max_breakable_int_bits": int(math.floor(bmax_opt)),
                },
            }

        partial_leak_by_curve[cid] = {
            "curve_label": label,
            "free_secret_bits": free_bits,
            "calibration": {
                "c_emp_64b_pre_tail": round_f(c_emp_64b, 6),
                "c_emp_n50_pre_tail": round_f(c_emp_n50, 6),
                "m_per_gpu_kangaroo": m_gpu_kang,
                "kangaroo_rate_gits": round_f(rate_kang / 1e9, 6),
                "stage_a_rho_rate_gits": round_f(r_info["rate_its"] / 1e9, 6),
                "power_w_per_gpu": round_f(power_w, 2),
            },
            "adversary_tier_reach": tier_reach,
            "entropy_grid": entropy_grid,
        }

    return {
        "hardware_id": hw_id,
        "hardware_label": hw_label,
        "epistemic_tag": epistemic_tag,
        "multiprocessors": sms,
        "l2_cache_mib": l2_mib,
        "power_telemetry_note": power_note,
        "full_ecdlp_pollard_rho": full_ecdlp,
        "security_margin_contrast": security_margin_contrast,
        "partial_key_leak_kangaroo": partial_leak_by_curve,
    }


def compute_model_payload(
    curve_json: Path,
    certs_json: Path,
    laptop_walks_json: Path,
    laptop_kangaroo_json: Path,
    maxq_walks_json: Path | None,
    maxq_kangaroo_json: Path | None,
    ledger: CheckLedger,
) -> dict[str, Any]:
    # 1. Cross-check Phase 0 & Phase 2 formal primality / CM certificate inputs
    ledger.check(curve_json.exists(), f"Curve verification JSON missing: {curve_json}")
    curve_data = json.loads(curve_json.read_text(encoding="utf-8"))
    ledger.check(curve_data.get("all_passed") is True, "Phase 0 curve verification not all_passed")

    ledger.check(certs_json.exists(), f"Primality & CM certs JSON missing: {certs_json}")
    certs_data = json.loads(certs_json.read_text(encoding="utf-8"))
    csum = certs_data.get("summary", {})
    ledger.check(csum.get("core_curve_primes_formal_proved") == 8, "Expected 8/8 formal core curve primes")
    ledger.check(csum.get("cm_discriminants_exact_proved") == 3, "Expected 3/3 exact CM discriminants")

    # 2. Extract exact [M] RTX 5090 Laptop walk champions & Kangaroo calibration
    laptop_walks = extract_walk_champions(laptop_walks_json, ledger)
    laptop_kang = extract_kangaroo_calibration(laptop_kangaroo_json, ledger)
    c_emp_n50 = laptop_kang["c_emp_n50_p384_56bit"]

    # Build Laptop rate maps from archived JSONs
    laptop_rho_rates: dict[str, dict[str, float]] = {}
    laptop_kang_rates: dict[str, dict[str, float]] = {}
    for cid in ("nist_p384", "ed448", "bls12_381"):
        ch = laptop_walks["champions"][cid]
        k64 = laptop_kang["per_curve_64bit"][cid]
        laptop_rho_rates[cid] = {
            "rate_its": ch["median_its"],
            "power_w": ch["median_power_w"],
            "n_walkers": float(ch["n_walkers"]),
        }
        laptop_kang_rates[cid] = {
            "rate_its": k64["measured_kangaroo_median_gits"] * 1e9,
            "power_w": ch["median_power_w"],  # Same 33 W steady-state OEM power ceiling
            "m_per_gpu": float(k64["n_walkers_per_gpu"]),
            "c_emp_64b": k64["c_emp_pre_tail_64b"],
        }

    laptop_block = build_hardware_security_block(
        hw_id="rtx_5090_laptop_82sm_33w",
        hw_label=f"{laptop_walks['gpu']['name']} ({laptop_walks['gpu']['multiprocessors']} SM, OEM 33 W SW Power Cap)",
        epistemic_tag="[M]+[D]",
        sms=laptop_walks["gpu"]["multiprocessors"],
        l2_mib=laptop_walks["gpu"]["l2_cache_mib"],
        power_note=(
            "Steady-state Phase 2 runs operated under the laptop OEM 33.0 W SW Power Cap "
            "(366-440 MHz SM clock, 65 C); efficiency M it/s/W is directly measured by live NVML. "
            f"Pre-throttle burst Kangaroo on P-384 56-bit reached {laptop_kang['groups']['nist_p384_56bit']['max_trial_gits']:.5f} G it/s [M]."
        ),
        curve_rates_rho=laptop_rho_rates,
        curve_rates_kang=laptop_kang_rates,
        c_emp_n50=c_emp_n50,
        ledger=ledger,
    )

    # 3. Phase 3 RTX PRO 6000 Blackwell Max-Q (188 SM, 300 W) slot:
    #    - If --maxq-walks is provided, populate 100% [M]+[D] measured Max-Q tables automatically.
    #    - Otherwise, emit an explicit parameterized slot with zero fabricated measured numbers
    #      plus clearly tagged [E:bracket] iso-clock floor and iso-efficiency ceiling bounds.
    if maxq_walks_json is not None:
        maxq_walks = extract_walk_champions(maxq_walks_json, ledger)
        maxq_kang_data = (
            extract_kangaroo_calibration(maxq_kangaroo_json, ledger)
            if maxq_kangaroo_json is not None
            else laptop_kang
        )
        maxq_rho_rates: dict[str, dict[str, float]] = {}
        maxq_kang_rates: dict[str, dict[str, float]] = {}
        sm_ratio = maxq_walks["gpu"]["multiprocessors"] / float(laptop_walks["gpu"]["multiprocessors"])
        for cid in ("nist_p384", "ed448", "bls12_381"):
            ch = maxq_walks["champions"][cid]
            k64 = maxq_kang_data["per_curve_64bit"][cid]
            maxq_rho_rates[cid] = {
                "rate_its": ch["median_its"],
                "power_w": ch["median_power_w"],
                "n_walkers": float(ch["n_walkers"]),
            }
            if maxq_kangaroo_json is not None:
                k_rate = k64["measured_kangaroo_median_gits"] * 1e9
                k_m = float(k64["n_walkers_per_gpu"])
            else:
                # Preserve measured Kangaroo/Stage-A ratio from Phase 2 if Phase 3 kangaroo JSON omitted
                ratio_k_to_rho = laptop_kang_rates[cid]["rate_its"] / laptop_rho_rates[cid]["rate_its"]
                k_rate = ch["median_its"] * ratio_k_to_rho
                k_m = round(laptop_kang_rates[cid]["m_per_gpu"] * sm_ratio)
            maxq_kang_rates[cid] = {
                "rate_its": k_rate,
                "power_w": ch["median_power_w"],
                "m_per_gpu": k_m,
                "c_emp_64b": k64["c_emp_pre_tail_64b"],
            }
        maxq_slot: dict[str, Any] = {
            "status": "measured_phase3",
            "source_walks_json": maxq_walks["source_json"],
            "source_kangaroo_json": maxq_kang_data["source_json"],
            "results": build_hardware_security_block(
                hw_id="rtx_pro_6000_maxq_188sm_300w",
                hw_label=f"{maxq_walks['gpu']['name']} ({maxq_walks['gpu']['multiprocessors']} SM, 300 W Max-Q)",
                epistemic_tag="[M]+[D]",
                sms=maxq_walks["gpu"]["multiprocessors"],
                l2_mib=maxq_walks["gpu"]["l2_cache_mib"],
                power_note="Directly measured on RTX PRO 6000 Blackwell Max-Q via --maxq-walks.",
                curve_rates_rho=maxq_rho_rates,
                curve_rates_kang=maxq_kang_rates,
                c_emp_n50=maxq_kang_data["c_emp_n50_p384_56bit"],
                ledger=ledger,
            ),
        }
    else:
        sm_scale = MAXQ_SPEC_SMS / float(laptop_walks["gpu"]["multiprocessors"])
        brackets: dict[str, Any] = {}
        for cid in ("nist_p384", "ed448", "bls12_381"):
            ch = laptop_walks["champions"][cid]
            # Conservative iso-clock floor: scale SM count 188/82 at the laptop's 366-440 MHz clock
            iso_clock_floor_gits = ch["median_gits"] * sm_scale
            # Iso-efficiency ceiling: scale measured 33 W M it/s/W up to 300 W TDP
            iso_eff_ceiling_gits = (ch["efficiency_mits_per_w"] * MAXQ_SPEC_TDP_W) / 1e3
            # Illustrative tier reach shift relative to 33 W laptop: +2*log2(rate_ratio) bits
            delta_bits_floor = 2.0 * math.log2(iso_clock_floor_gits / ch["median_gits"])
            delta_bits_ceiling = 2.0 * math.log2(iso_eff_ceiling_gits / ch["median_gits"])
            brackets[cid] = {
                "iso_clock_floor_gits": round_f(iso_clock_floor_gits, 4),
                "iso_efficiency_300w_ceiling_gits": round_f(iso_eff_ceiling_gits, 4),
                "scale_factor_floor_x": round_f(sm_scale, 4),
                "scale_factor_iso_eff_x": round_f(iso_eff_ceiling_gits / ch["median_gits"], 4),
                "kangaroo_bmax_shift_bits_bracket": [
                    round_f(delta_bits_floor, 2),
                    round_f(delta_bits_ceiling, 2),
                ],
            }
        maxq_slot = {
            "status": "pending_phase3_measurement",
            "epistemic_tag": "[E:parameterized_slot]",
            "target_hardware": "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
            "multiprocessors": MAXQ_SPEC_SMS,
            "tdp_w": MAXQ_SPEC_TDP_W,
            "l2_cache_mib": MAXQ_SPEC_L2_MIB,
            "cli_hook": "python scripts/security_bounds_model.py --maxq-walks <phase3_walks.json> [--maxq-kangaroo <phase3_kang.json>] --write",
            "note": (
                "No fabricated Phase 3 throughput values are stored. Only algebraic [E] scaling "
                "brackets derived from archived [M] 82-SM 33 W measurements are shown: an "
                "iso-clock floor (188/82 = 2.293x at 366-440 MHz) and an iso-efficiency ceiling "
                "(300 W * [M] M it/s/W; true 300 W silicon typically sits below iso-efficiency due "
                "to V^2*f voltage scaling and above the 366 MHz floor)."
            ),
            "algebraic_scaling_brackets": brackets,
        }

    return {
        "schema_version": "phase2_security_bounds_v1",
        "generator": "scripts/security_bounds_model.py",
        "epistemic_note": (
            "All RTX 5090 Laptop rates, powers, M it/s/W efficiencies, and Kangaroo c_emp factors "
            "are extracted directly from archived [M] JSON logs. Security bounds are [D] exact "
            "algebraic derivations from [M]/[V] inputs. Phase 3 Max-Q slot is [E:parameterized_slot] "
            "until --maxq-walks is supplied."
        ),
        "inputs": {
            "curve_verification_json": curve_json.relative_to(ROOT).as_posix() if curve_json.is_relative_to(ROOT) else str(curve_json),
            "primality_cm_certs_json": certs_json.relative_to(ROOT).as_posix() if certs_json.is_relative_to(ROOT) else str(certs_json),
            "laptop_walks_json": laptop_walks["source_json"],
            "laptop_kangaroo_json": laptop_kang["source_json"],
            "core_primes_formal_proved": "8/8",
            "cm_discriminants_exact_proved": "3/3",
        },
        "model_equations": {
            "full_ecdlp_pollard_rho_expected_ops": "sqrt(pi * n / (2 * |G|)), |G|=2 for P-384/Ed448, |G|=6 for BLS12-381 G1",
            "partial_key_leak_kangaroo_expected_ops": "c_emp * 2 * sqrt(2^b) + (N_GPU * m_GPU) * 2^d",
            "dp_bit_selection_rule": "d = max(8, floor(log2(0.10 * c_emp * 2 * sqrt(2^b) / (N_GPU * m_GPU))))",
            "dp_record_bytes": DP_RECORD_BYTES,
            "energy_formula_mwh": "(E[ops] / (rate_its / power_w)) / 3.6e9",
        },
        "adversary_tiers": ADVERSARY_TIERS,
        "measured_baselines": {
            "rtx_5090_laptop_walks": laptop_walks,
            "rtx_5090_laptop_kangaroo_calibration": laptop_kang,
        },
        "hardware_profiles": {
            "rtx_5090_laptop_82sm_33w": laptop_block,
            "rtx_pro_6000_maxq_188sm_300w": maxq_slot,
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Compute Paper #3 Table VI cryptanalytic security bounds strictly from archived [M] JSONs. "
            "Read-only by default (verifies [ARCHIVE MATCH] against results/phase2_security_bounds.json)."
        )
    )
    ap.add_argument("--curve-json", type=Path, default=DEFAULT_CURVE_JSON)
    ap.add_argument("--certs-json", type=Path, default=DEFAULT_CERTS_JSON)
    ap.add_argument("--laptop-walks", type=Path, default=DEFAULT_LAPTOP_WALKS)
    ap.add_argument("--laptop-kangaroo", type=Path, default=DEFAULT_LAPTOP_KANGAROO)
    ap.add_argument(
        "--maxq-walks",
        type=Path,
        default=None,
        help="Optional Phase 3 RTX PRO 6000 Max-Q walks JSON to populate measured 188-SM 300 W bounds.",
    )
    ap.add_argument(
        "--maxq-kangaroo",
        type=Path,
        default=None,
        help="Optional Phase 3 RTX PRO 6000 Max-Q Kangaroo JSON.",
    )
    ap.add_argument(
        "--write",
        action="store_true",
        help="Write/update archived results/phase2_security_bounds.json (strictly LF).",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write JSON output to a custom path instead of modifying the archived file.",
    )
    ap.add_argument(
        "--no-archive-check",
        action="store_true",
        help="Skip byte-for-byte comparison against archived JSON in read-only mode.",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.out is not None and not args.write:
        out_resolved = args.out.expanduser().resolve()
        archive_resolved = DEFAULT_ARCHIVE_JSON.resolve()
        same_target = out_resolved == archive_resolved
        if not same_target and out_resolved.exists() and archive_resolved.exists():
            try:
                same_target = out_resolved.samefile(archive_resolved)
            except OSError:
                same_target = False
        if same_target:
            print(
                f"ERROR: --out points to tracked archive {DEFAULT_ARCHIVE_JSON.relative_to(ROOT).as_posix()}; "
                "pass --write explicitly to update the archived file.",
                file=sys.stderr,
            )
            return 2

    t0 = time.perf_counter()
    ledger = CheckLedger()
    payload = compute_model_payload(
        curve_json=args.curve_json.expanduser().resolve(),
        certs_json=args.certs_json.expanduser().resolve(),
        laptop_walks_json=args.laptop_walks.expanduser().resolve(),
        laptop_kangaroo_json=args.laptop_kangaroo.expanduser().resolve(),
        maxq_walks_json=args.maxq_walks.expanduser().resolve() if args.maxq_walks else None,
        maxq_kangaroo_json=args.maxq_kangaroo.expanduser().resolve() if args.maxq_kangaroo else None,
        ledger=ledger,
    )
    payload_text = json.dumps(payload, indent=2) + "\n"

    # Print concise verification summary
    lap = payload["hardware_profiles"]["rtx_5090_laptop_82sm_33w"]
    for cid in ("nist_p384", "ed448", "bls12_381"):
        r = lap["full_ecdlp_pollard_rho"][cid]
        pk = lap["partial_key_leak_kangaroo"][cid]["adversary_tier_reach"]
        print(
            f"  [MODEL] {cid:<10s} | rho=2^{r['expected_ops_log2']:6.2f} ops "
            f"({r['gpu_years_sci']} GPU-yr, {r['energy_mwh_sci']} MWh @ {r['efficiency_mits_per_w']:.2f} M/s/W) | "
            f"Kang b_max: 1GPU/1d={pk['single_gpu_1d']['empirical_64b_calibrated']['max_breakable_unknown_bits']:.1f}b, "
            f"8GPU/1w={pk['rig_8gpu_1w']['empirical_64b_calibrated']['max_breakable_unknown_bits']:.1f}b, "
            f"1kGPU/1m={pk['cluster_1000gpu_1m']['empirical_64b_calibrated']['max_breakable_unknown_bits']:.1f}b, "
            f"100kGPU/1y={pk['state_100000gpu_1y']['empirical_64b_calibrated']['max_breakable_unknown_bits']:.1f}b"
        )

    if not args.write and not args.no_archive_check and args.maxq_walks is None and DEFAULT_ARCHIVE_JSON.exists():
        archived_text = DEFAULT_ARCHIVE_JSON.read_bytes().decode("utf-8")
        if archived_text != payload_text:
            print(
                f"ERROR: Fresh security bounds JSON differs from archived "
                f"{DEFAULT_ARCHIVE_JSON.relative_to(ROOT).as_posix()}!",
                file=sys.stderr,
            )
            return 1
        print(
            f"[ARCHIVE MATCH] Fresh security bounds match "
            f"{DEFAULT_ARCHIVE_JSON.relative_to(ROOT).as_posix()} byte-for-byte (read-only mode)"
        )

    if args.write:
        DEFAULT_ARCHIVE_JSON.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_ARCHIVE_JSON.write_text(payload_text, encoding="utf-8", newline="\n")
        print(f"Wrote archived security bounds -> {DEFAULT_ARCHIVE_JSON.relative_to(ROOT).as_posix()}")

    if args.out is not None:
        out_target = args.out.expanduser()
        out_target.parent.mkdir(parents=True, exist_ok=True)
        out_target.write_text(payload_text, encoding="utf-8", newline="\n")
        print(f"Wrote security bounds -> {args.out}")

    elapsed = time.perf_counter() - t0
    print(
        f"\nSECURITY BOUNDS MODEL PASSED ({ledger.passed} runtime checks, 0 failed, "
        f"optimize={sys.flags.optimize}, Python {sys.version.split()[0]}, {elapsed:.3f} s)"
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ModelError as exc:
        print(f"MODEL ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
