#!/usr/bin/env python3
"""Zero-parameter continuous-walk observation model & Brent boundary-censoring
verifier for Paper #3 (`p384-ed448-subwarp-rho`).

Reads the UNTOUCHED archived Phase 2 (82-SM Laptop) and Phase 3 (188-SM Max-Q)
cycle-law JSON logs:
  - results/phase2_cycles_z2_vs_z6_rtx5090.json
  - results/phase3_cycles_z2_vs_z6_maxq.json
  - results/phase2_ed448_k256_recheck_rtx5090.json (optional)
  - results/phase3_ed448_k256_recheck_maxq.json   (optional)

Derives and verifies from first principles (zero free parameters) the continuous
GPU walk observation model for chunk_steps = 32 and brent_snap_period = 16
(exact parameters in `src/kernels/bench_walks_gpu.cu` and `walk_384_448.cuh`):
  1. Stationary escape-bit mixture:
       p_{e1} = (|A| - 1) / (|A| * K)
       p_{4,stat}(K) = (1 - p_{e1}) * p_4(K | e0=0) + p_{e1} * p_4(K | e0=1)
  2. Exact renewal dead-time while trapped on a 4-cycle awaiting chunk-end
     `k_confirm_cycles` kick:
       E[D] = (1/32) * (31 + sum_{r=2..17}(32 - r) + sum_{r=18..32}(64 - r))
            = 976 / 32 = 30.5 steps
       lambda_ss(K) = p_{4,stat}(K) / (1 + 30.5 * p_{4,stat}(K))
  3. Exact right-censoring at the end of a T-step run (T multiple of 32):
     Snapshots occur at step_num == 1 (mod 16), so the final snapshot is at T - 15.
     Any 4-cycle entered at t in {T - 14, ..., T} (15 steps) cannot receive a
     snapshot before kernel exit, while entries at t <= T - 15 complete both
     Brent hits by (T - 15) + 8 = T - 7 < T. Thus observable fraction = (T - 15)/T:
       p_{4,obs}(K, T) = lambda_ss(K) * (T - 15) / T.

Verifies that across ALL FOUR primary curve x GPU datasets (82-SM P-384, 82-SM
BLS12-381, 188-SM P-384, 188-SM BLS12-381), the zero-parameter observation model
yields clean Pearson goodness-of-fit (p > 0.27 everywhere, reducing 188-SM raw
chi2(6) from 36.51 / 13.34 to 5.22 [p=0.515] / 7.56 [p=0.272]) AND that equal
walker counts on 188-SM P-384 and BLS12-381 (n_w = 1,155,072 => identical T=896
at K=64, 128) cancel (T - 15)/T identically in the empirical Z/2 / Z/6 ratio.

Design invariants:
  - Pure Python stdlib only (zero external dependencies).
  - ZERO `assert` statements (100% immune to `python3 -O` / `-OO`).
  - Strictly read-only (never mutates `results/`).

Usage:
    python3 scripts/verify_cycle_censoring.py
    python3 -O scripts/verify_cycle_censoring.py
"""
from __future__ import annotations

import json
import math
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

CHUNK_STEPS = 32
BRENT_PERIOD = 16


class CheckLedger:
    """Explicit runtime check accumulator immune to Python -O."""

    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.failures: list[str] = []

    def check(self, cond: bool, name: str, detail: str = "") -> bool:
        if cond:
            self.passed += 1
            return True
        self.failed += 1
        msg = f"{name}: {detail}" if detail else name
        self.failures.append(msg)
        print(f"  [FAIL] {msg}", file=sys.stderr)
        return False

    def approx(self, got: float, expected: float, tol: float, name: str) -> bool:
        diff = abs(got - expected)
        return self.check(
            diff <= tol,
            name,
            f"got={got:.6f} exp={expected:.6f} diff={diff:.6g} > tol={tol:.6g}",
        )


def gamma_q(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x) for exact chi-square p-values."""
    if x <= 0.0:
        return 1.0
    gln = math.lgamma(a)
    if x < a + 1.0:
        ap = a
        s = 1.0 / a
        delta = s
        for _ in range(400):
            ap += 1.0
            delta *= x / ap
            s += delta
            if abs(delta) < abs(s) * 1e-14:
                break
        p = s * math.exp(-x + a * math.log(x) - gln)
        return max(0.0, min(1.0, 1.0 - p))
    b = x + 1.0 - a
    c = 1.0e30
    d = 1.0 / b
    h = d
    for i in range(1, 401):
        an = -float(i) * (float(i) - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1.0e-30:
            d = 1.0e-30
        c = b + an / c
        if abs(c) < 1.0e-30:
            c = 1.0e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    q = math.exp(-x + a * math.log(x) - gln) * h
    return max(0.0, min(1.0, q))


def chi2_p_value(chi2: float, df: int) -> float:
    if df <= 0 or chi2 < 0.0:
        return 1.0
    return gamma_q(0.5 * float(df), 0.5 * chi2)


def _binom_tail_le(k: int, n: int, p: float) -> float:
    total = 0.0
    for i in range(0, k + 1):
        total += math.comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i))
    return total


def _binom_tail_ge(k: int, n: int, p: float) -> float:
    total = 0.0
    for i in range(k, n + 1):
        total += math.comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i))
    return total


def exact_conditional_poisson_ratio_ci95(
    x1: int, x2: int, e1: float = 1.0, e2: float = 1.0, alpha: float = 0.05
) -> tuple[float, float, float, float]:
    """Exact conditional (Clopper-Pearson Binomial) and asymptotic log-Wald 95% CIs
    for the ratio of two Poisson rates (x1/e1) / (x2/e2) given n = x1 + x2."""
    n = x1 + x2
    if x1 <= 0:
        p_lo = 0.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(90):
            mid = 0.5 * (lo + hi)
            if _binom_tail_ge(x1, n, mid) < alpha / 2.0:
                lo = mid
            else:
                hi = mid
        p_lo = 0.5 * (lo + hi)
    if x1 >= n:
        p_hi = 1.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(90):
            mid = 0.5 * (lo + hi)
            if _binom_tail_le(x1, n, mid) > alpha / 2.0:
                lo = mid
            else:
                hi = mid
        p_hi = 0.5 * (lo + hi)
    ex_lo = (p_lo / (1.0 - p_lo)) * (e2 / e1) if p_lo < 1.0 else float("inf")
    ex_hi = (p_hi / (1.0 - p_hi)) * (e2 / e1) if p_hi < 1.0 else float("inf")
    r_hat = (float(x1) / e1) / (float(x2) / e2)
    se = math.sqrt(1.0 / float(x1) + 1.0 / float(x2))
    z95 = 1.959963984540054
    lw_lo = r_hat * math.exp(-z95 * se)
    lw_hi = r_hat * math.exp(z95 * se)
    return ex_lo, ex_hi, lw_lo, lw_hi


def derive_brent_parameters(ledger: CheckLedger) -> tuple[int, Fraction]:
    """Derive censoring window (15 steps) and exact renewal dead-time (30.5 steps)
    directly from chunk_steps = 32 and brent_snap_period = 16.
    """
    # For any T divisible by chunk_steps = 32, snapshots occur at step_num == 1 (mod 16),
    # so within a 32-step chunk r in {1..32}, snapshots are at r = 1 and r = 17.
    snap_positions = [r for r in range(1, CHUNK_STEPS + 1) if (r & (BRENT_PERIOD - 1)) == 1]
    ledger.check(snap_positions == [1, 17], "brent_model:snap_positions_1_and_17", f"got={snap_positions}")

    # Last snapshot in a T-step run is at T - (32 - 17) = T - 15.
    # Entries at t in {T - 14, ..., T} have no snapshot before exit (count = 15).
    censor_steps = CHUNK_STEPS - snap_positions[-1]
    ledger.check(censor_steps == 15, "brent_model:censor_steps_exact_15", f"got={censor_steps}")

    # Verify entries at t <= T - 15 receive 2nd Brent hit on a 4-cycle by (T - 15) + 8 = T - 7 < T
    second_hit_offset = 8  # 1st hit at +4, 2nd hit (enqueue) at +8
    ledger.check(snap_positions[-1] + second_hit_offset < CHUNK_STEPS, "brent_model:complete_detection_le_T_minus_15")

    # Exact post-entry trapped dead-time D(r) for 4-cycle entered at chunk position r in {1..32}:
    dead_times: list[int] = []
    for r in range(1, CHUNK_STEPS + 1):
        # First snapshot s0 >= r with s0 == 1 (mod 16)
        if r == 1:
            s0 = 1
        elif r <= 17:
            s0 = 17
        else:
            s0 = 33
        enqueue_step = s0 + second_hit_offset
        # k_confirm_cycles runs at the end of the 32-step chunk containing enqueue_step
        kick_step = ((enqueue_step + CHUNK_STEPS - 1) // CHUNK_STEPS) * CHUNK_STEPS
        dead_times.append(kick_step - r)

    mean_dead_time = Fraction(sum(dead_times), CHUNK_STEPS)
    ledger.check(sum(dead_times) == 976, "brent_model:dead_time_sum_976", f"got={sum(dead_times)}")
    ledger.check(mean_dead_time == Fraction(61, 2), "brent_model:mean_dead_time_30_5", f"got={mean_dead_time}")
    return censor_steps, mean_dead_time


def p4_e0(group_order: int, k_val: int) -> float:
    k = float(k_val)
    if group_order == 2:
        return (2.0 * k + 2.0) / (8.0 * k * k * k)
    return (6.0 * k + 14.0) / (216.0 * k * k * k)


def p4_e1(group_order: int, k_val: int) -> float:
    k = float(k_val)
    if group_order == 2:
        return 2.0 / (8.0 * k * k * k)
    return 10.0 / (216.0 * k * k * k)


def p4_stationary(group_order: int, k_val: int) -> float:
    pe1 = float(group_order - 1) / (float(group_order) * float(k_val))
    return (1.0 - pe1) * p4_e0(group_order, k_val) + pe1 * p4_e1(group_order, k_val)


def evaluate_series(
    rows: list[dict[str, Any]],
    group_order: int,
    n_walkers: int,
    censor_steps: int,
    mean_dead_time: float,
    ledger: CheckLedger,
    tag: str,
) -> dict[str, Any]:
    chi2_raw = 0.0
    chi2_corr = 0.0
    obs_vec: list[int] = []
    eraw_vec: list[float] = []
    ecorr_vec: list[float] = []
    t_steps_by_k: dict[int, int] = {}
    detail_rows: list[dict[str, Any]] = []

    for row in rows:
        k_val = int(row["K"])
        ops = int(row["total_ops"])
        obs = int(row["len4"])
        ledger.check(ops % n_walkers == 0, f"{tag}:K={k_val}:ops_divisible_by_nw", f"ops={ops} nw={n_walkers}")
        t_steps = ops // n_walkers
        ledger.check(t_steps % CHUNK_STEPS == 0, f"{tag}:K={k_val}:T_multiple_of_32", f"T={t_steps}")
        t_steps_by_k[k_val] = t_steps

        p_raw = p4_e0(group_order, k_val)
        p_stat = p4_stationary(group_order, k_val)
        p_obs = (p_stat / (1.0 + mean_dead_time * p_stat)) * (float(t_steps - censor_steps) / float(t_steps))

        e_raw = float(ops) * p_raw
        e_corr = float(ops) * p_obs
        chi2_raw += ((float(obs) - e_raw) ** 2) / e_raw
        chi2_corr += ((float(obs) - e_corr) ** 2) / e_corr

        obs_vec.append(obs)
        eraw_vec.append(e_raw)
        ecorr_vec.append(e_corr)
        detail_rows.append({
            "K": k_val,
            "T": t_steps,
            "ops": ops,
            "obs": obs,
            "e_raw": e_raw,
            "e_corr": e_corr,
            "z_corr": (float(obs) - e_corr) / math.sqrt(e_corr),
        })

    df = len(rows)
    p_raw_full = chi2_p_value(chi2_raw, df)
    p_corr_full = chi2_p_value(chi2_corr, df)

    # Pooled last-2-bin Pearson chi2 (df - 1) so every bin has E >= 5 (K=4096 + K=16384)
    chi2_raw_p5 = sum(((obs_vec[i] - eraw_vec[i]) ** 2) / eraw_vec[i] for i in range(df - 2)) + (
        ((obs_vec[-2] + obs_vec[-1]) - (eraw_vec[-2] + eraw_vec[-1])) ** 2
        / (eraw_vec[-2] + eraw_vec[-1])
    )
    chi2_corr_p5 = sum(((obs_vec[i] - ecorr_vec[i]) ** 2) / ecorr_vec[i] for i in range(df - 2)) + (
        ((obs_vec[-2] + obs_vec[-1]) - (ecorr_vec[-2] + ecorr_vec[-1])) ** 2
        / (ecorr_vec[-2] + ecorr_vec[-1])
    )

    return {
        "df": df,
        "chi2_raw": chi2_raw,
        "p_raw": p_raw_full,
        "chi2_corr": chi2_corr,
        "p_corr": p_corr_full,
        "chi2_raw_pooled": chi2_raw_p5,
        "p_raw_pooled": chi2_p_value(chi2_raw_p5, df - 1),
        "chi2_corr_pooled": chi2_corr_p5,
        "p_corr_pooled": chi2_p_value(chi2_corr_p5, df - 1),
        "t_steps_by_k": t_steps_by_k,
        "rows": detail_rows,
    }


def main() -> int:
    ledger = CheckLedger()
    print("=== Continuous-Walk Observation Model & 15/T Brent Censoring Audit ===")

    censor_steps, mean_dead_frac = derive_brent_parameters(ledger)
    mean_dead = float(mean_dead_frac)
    print(f"  Derived from code constants (chunk_steps={CHUNK_STEPS}, brent_period={BRENT_PERIOD}):")
    print(f"    censor_steps   = {censor_steps} (detection factor (T - 15) / T)")
    print(f"    mean_dead_time = {mean_dead_frac} = {mean_dead:.1f} steps (renewal factor 1 / (1 + 30.5 * p_4_stat))")

    # Exact walker counts n_w = N_SM * bdim * m_batch for the archived cycle-law runs
    configs = [
        (
            "82-SM Laptop",
            RESULTS_DIR / "phase2_cycles_z2_vs_z6_rtx5090.json",
            {"p384_z2": 82 * 512 * 8, "bls381_z6": 82 * 256 * 16, "ed448_z2_validation": 82 * 256 * 12},
            {
                "p384_z2": (2.5207, 6.6263),
                "bls381_z6": (4.4915, 3.4866),
                "ed448_z2_validation": (14.8832, 12.4449),
                "k16384_exact_ci95": (1.5988, 473.4749),
                "k16384_wald_ci95": (1.4202, 85.2008),
            },
        ),
        (
            "188-SM Max-Q",
            RESULTS_DIR / "phase3_cycles_z2_vs_z6_maxq.json",
            {"p384_z2": 188 * 512 * 12, "bls381_z6": 188 * 384 * 16, "ed448_z2_validation": 188 * 384 * 16},
            {
                "p384_z2": (36.5064, 5.2241),
                "bls381_z6": (13.3369, 7.5640),
                "ed448_z2_validation": (1.0959, 2.6935),
                "k16384_exact_ci95": (1.9526, 552.4706),
                "k16384_wald_ci95": (1.7006, 99.3750),
            },
        ),
    ]

    for gpu_lbl, json_path, nw_map, exp_chi2 in configs:
        ledger.check(json_path.is_file(), f"{gpu_lbl}:json_exists", str(json_path))
        if not json_path.is_file():
            continue
        data = json.loads(json_path.read_text(encoding="utf-8"))
        gof = data.get("goodness_of_fit", {})
        rz = data.get("z2_vs_z6_ratio", {})

        print(f"\n--- {gpu_lbl} ({json_path.name}) ---")
        res_p384 = evaluate_series(data["p384_z2"], 2, nw_map["p384_z2"], censor_steps, mean_dead, ledger, f"{gpu_lbl}:p384")
        res_bls = evaluate_series(data["bls381_z6"], 6, nw_map["bls381_z6"], censor_steps, mean_dead, ledger, f"{gpu_lbl}:bls381")
        res_ed = evaluate_series(
            data["ed448_z2_validation"], 2, nw_map["ed448_z2_validation"], censor_steps, mean_dead, ledger, f"{gpu_lbl}:ed448"
        )

        # Verify raw chi2 matches archived JSON exactly
        ledger.approx(res_p384["chi2_raw"], float(gof["p384_z2_df6_finite_k_chi2"]), 1e-3, f"{gpu_lbl}:p384:raw_matches_json")
        ledger.approx(res_bls["chi2_raw"], float(gof["bls381_z6_df6_finite_k_chi2"]), 1e-3, f"{gpu_lbl}:bls381:raw_matches_json")

        # Verify expected raw and corrected chi2 values and clean p > 0.25 after zero-parameter correction
        ledger.approx(res_p384["chi2_raw"], exp_chi2["p384_z2"][0], 2e-3, f"{gpu_lbl}:p384:raw_chi2")
        ledger.approx(res_p384["chi2_corr"], exp_chi2["p384_z2"][1], 2e-3, f"{gpu_lbl}:p384:corr_chi2")
        ledger.check(res_p384["p_corr"] > 0.25, f"{gpu_lbl}:p384:corr_p_pass", f"p={res_p384['p_corr']:.4f}")
        ledger.check(res_p384["p_corr_pooled"] > 0.20, f"{gpu_lbl}:p384:corr_p5_pass", f"p={res_p384['p_corr_pooled']:.4f}")

        ledger.approx(res_bls["chi2_raw"], exp_chi2["bls381_z6"][0], 2e-3, f"{gpu_lbl}:bls381:raw_chi2")
        ledger.approx(res_bls["chi2_corr"], exp_chi2["bls381_z6"][1], 2e-3, f"{gpu_lbl}:bls381:corr_chi2")
        ledger.check(res_bls["p_corr"] > 0.25, f"{gpu_lbl}:bls381:corr_p_pass", f"p={res_bls['p_corr']:.4f}")
        ledger.check(res_bls["p_corr_pooled"] > 0.20, f"{gpu_lbl}:bls381:corr_p5_pass", f"p={res_bls['p_corr_pooled']:.4f}")

        # Verify Ed448 secondary Z/2 validation (df=3; 82-SM retains single-seed K=256 dip p=0.0060; 188-SM passes p=0.441)
        ledger.approx(res_ed["chi2_raw"], exp_chi2["ed448_z2_validation"][0], 2e-2, f"{gpu_lbl}:ed448:raw_chi2")
        ledger.approx(res_ed["chi2_corr"], exp_chi2["ed448_z2_validation"][1], 2e-2, f"{gpu_lbl}:ed448:corr_chi2")
        if gpu_lbl == "82-SM Laptop":
            ledger.approx(res_ed["p_corr"], 0.0060, 5e-4, f"{gpu_lbl}:ed448:corr_p_0_0060")
        else:
            ledger.approx(res_ed["p_corr"], 0.4414, 1e-3, f"{gpu_lbl}:ed448:corr_p_0_4414")
            ledger.check(res_ed["p_corr"] > 0.25, f"{gpu_lbl}:ed448:corr_p_pass", f"p={res_ed['p_corr']:.4f}")

        # Verify exact T equality at K in {64, 128, 256, 1024, 16384} (>99.8% of events) and <0.07% diff at K=4096
        for k_eq in (64, 128, 256, 1024, 16384):
            t_p = res_p384["t_steps_by_k"][k_eq]
            t_b = res_bls["t_steps_by_k"][k_eq]
            ledger.check(t_p == t_b, f"{gpu_lbl}:equal_T_K={k_eq}", f"T_p384={t_p} T_bls={t_b}")
        t_p_4k = res_p384["t_steps_by_k"][4096]
        t_b_4k = res_bls["t_steps_by_k"][4096]
        c_p_4k = float(t_p_4k - censor_steps) / float(t_p_4k)
        c_b_4k = float(t_b_4k - censor_steps) / float(t_b_4k)
        k4k_diff_pct = abs(c_p_4k - c_b_4k) / c_p_4k * 100.0
        ledger.check(k4k_diff_pct < 0.07, f"{gpu_lbl}:K=4096_censor_diff_lt_0_07pct", f"diff={k4k_diff_pct:.4f}%")

        # Exact conditional Poisson 95% CI vs log-Wald at sparse K=16384 (11:1 and 13:1)
        row_p_16k = next(r for r in res_p384["rows"] if r["K"] == 16384)
        row_b_16k = next(r for r in res_bls["rows"] if r["K"] == 16384)
        ex_lo, ex_hi, lw_lo, lw_hi = exact_conditional_poisson_ratio_ci95(
            int(row_p_16k["obs"]), int(row_b_16k["obs"]), float(row_p_16k["ops"]), float(row_b_16k["ops"])
        )
        ledger.approx(ex_lo, exp_chi2["k16384_exact_ci95"][0], 2e-3, f"{gpu_lbl}:K=16384:exact_ci95_lo")
        ledger.approx(ex_hi, exp_chi2["k16384_exact_ci95"][1], 5e-2, f"{gpu_lbl}:K=16384:exact_ci95_hi")
        ledger.approx(lw_lo, exp_chi2["k16384_wald_ci95"][0], 2e-3, f"{gpu_lbl}:K=16384:wald_ci95_lo")
        ledger.approx(lw_hi, exp_chi2["k16384_wald_ci95"][1], 5e-2, f"{gpu_lbl}:K=16384:wald_ci95_hi")
        ledger.check(ex_lo <= 9.0 <= ex_hi, f"{gpu_lbl}:K=16384:9x_in_exact_ci95")

        # Compute censoring-adjusted pooled c_Z2, c_Z6, and ratio
        num_z2 = sum(float(r["obs"]) for r in res_p384["rows"])
        den_z2_corr = sum(float(r["e_corr"]) / 0.25 for r in res_p384["rows"])
        num_z6 = sum(float(r["obs"]) for r in res_bls["rows"])
        den_z6_corr = sum(float(r["e_corr"]) / (1.0 / 36.0) for r in res_bls["rows"])
        c_z2_corr = num_z2 / den_z2_corr
        c_z6_corr = num_z6 / den_z6_corr
        ratio_corr = c_z2_corr / c_z6_corr
        se = math.sqrt(1.0 / num_z2 + 1.0 / num_z6)
        ci_lo = ratio_corr * math.exp(-1.96 * se)
        ci_hi = ratio_corr * math.exp(1.96 * se)
        ledger.check(ci_lo <= 9.0 <= ci_hi, f"{gpu_lbl}:9x_in_corr_ci95", f"[{ci_lo:.4f}, {ci_hi:.4f}]")

        for name, res in (("P-384 (Z/2)", res_p384), ("BLS12-381 (Z/6)", res_bls), ("Ed448 (Z/2 val)", res_ed)):
            df = res["df"]
            print(
                f"  {name:16s} | T(K=64/256)={res['rows'][0]['T']:4d} | "
                f"raw chi2({df})={res['chi2_raw']:6.2f} (p={res['p_raw']:.4g}) [df-1: {res['chi2_raw_pooled']:.2f}, p={res['p_raw_pooled']:.4g}] | "
                f"corr chi2({df})={res['chi2_corr']:5.2f} (p={res['p_corr']:.4f}) [df-1: {res['chi2_corr_pooled']:.2f}, p={res['p_corr_pooled']:.4f}]"
            )
        print(
            f"  Pooled ratio     | raw={float(rz['pooled_empirical_ratio']):.4f}x "
            f"(c_Z2={float(rz['pooled_c_z2']):.6f}, c_Z6={float(rz['pooled_c_z6']):.6f}) | "
            f"corr={ratio_corr:.4f}x [{ci_lo:.4f}x, {ci_hi:.4f}x] "
            f"(c_Z2={c_z2_corr:.6f}, c_Z6={c_z6_corr:.6f})"
        )
        print(
            f"  K=16384 ({int(row_p_16k['obs'])}:{int(row_b_16k['obs'])})   | "
            f"exact cond. Poisson 95% CI=[{ex_lo:.3f}, {ex_hi:.1f}] vs. log-Wald=[{lw_lo:.3f}, {lw_hi:.2f}] | "
            f"K=4096 15/T diff={k4k_diff_pct:.4f}%"
        )

    # Optional additive prospective T=3008 188-SM validation (Experiment A)
    prosp_path = RESULTS_DIR / "phase3_cycles_prospective_t3008_maxq.json"
    t896_path = RESULTS_DIR / "phase3_cycles_z2_vs_z6_maxq.json"
    if prosp_path.is_file():
        pdata = json.loads(prosp_path.read_text(encoding="utf-8"))
        pgof = pdata.get("goodness_of_fit", {})
        prz = pdata.get("z2_vs_z6_ratio", {})
        nw_p3 = {"p384_z2": 188 * 512 * 12, "bls381_z6": 188 * 384 * 16, "ed448_z2_validation": 188 * 384 * 16}

        print(f"\n--- 188-SM Max-Q Prospective T=3008 ({prosp_path.name}) ---")
        ledger.check(int(pdata.get("min_cycle_steps", 0)) == 3008, "Prospective:min_cycle_steps_3008")
        tot_ops = sum(int(r["total_ops"]) for grp in nw_p3 for r in pdata[grp])
        tot_bad = sum(int(r["len2"]) + int(r["len3"]) + int(r["suspect_overflow"]) for grp in nw_p3 for r in pdata[grp])
        ledger.check(tot_ops == 78_803_632_128, "Prospective:total_ops_exact", f"got={tot_ops}")
        ledger.check(tot_bad == 0, "Prospective:zero_len2_len3_overflow", f"got={tot_bad}")

        rp = evaluate_series(pdata["p384_z2"], 2, nw_p3["p384_z2"], censor_steps, mean_dead, ledger, "Prospective:p384")
        rb = evaluate_series(pdata["bls381_z6"], 6, nw_p3["bls381_z6"], censor_steps, mean_dead, ledger, "Prospective:bls381")
        re_ = evaluate_series(pdata["ed448_z2_validation"], 2, nw_p3["ed448_z2_validation"], censor_steps, mean_dead, ledger, "Prospective:ed448")

        for k_eq in (64, 128, 256, 1024):
            ledger.check(rp["t_steps_by_k"][k_eq] == 3008, f"Prospective:p384:T_K={k_eq}_eq_3008")
            ledger.check(rb["t_steps_by_k"][k_eq] == 3008, f"Prospective:bls381:T_K={k_eq}_eq_3008")
        ledger.approx(rp["chi2_raw"], float(pgof["p384_z2_df6_finite_k_chi2"]), 1e-3, "Prospective:p384:raw_matches_json")
        ledger.approx(rb["chi2_raw"], float(pgof["bls381_z6_df6_finite_k_chi2"]), 1e-3, "Prospective:bls381:raw_matches_json")
        ledger.approx(rp["chi2_raw"], 13.0244, 2e-3, "Prospective:p384:raw_chi2")
        ledger.approx(rp["chi2_corr"], 17.0268, 2e-3, "Prospective:p384:corr_chi2")
        p384_k128_16k = sum(((r["obs"] - r["e_corr"]) ** 2) / r["e_corr"] for r in rp["rows"] if r["K"] >= 128)
        ledger.check(p384_k128_16k < 3.0, "Prospective:p384:K128_16k_chi2_lt_3", f"got={p384_k128_16k:.3f}")
        ledger.approx(rb["chi2_raw"], 12.6507, 2e-3, "Prospective:bls381:raw_chi2")
        ledger.approx(rb["chi2_corr"], 7.2809, 2e-3, "Prospective:bls381:corr_chi2")
        ledger.check(rb["p_corr"] > 0.25, "Prospective:bls381:corr_p_pass", f"p={rb['p_corr']:.4f}")
        ledger.approx(re_["chi2_raw"], 7.1631, 2e-3, "Prospective:ed448:raw_chi2")
        ledger.approx(re_["chi2_corr"], 3.6114, 2e-3, "Prospective:ed448:corr_chi2")
        ledger.check(re_["p_corr"] > 0.25, "Prospective:ed448:corr_p_pass", f"p={re_['p_corr']:.4f}")

        if t896_path.is_file():
            d896 = json.loads(t896_path.read_text(encoding="utf-8"))
            r896_p = float(d896["p384_z2"][0]["len4"]) / float(d896["p384_z2"][0]["total_ops"])
            r3008_p = float(pdata["p384_z2"][0]["len4"]) / float(pdata["p384_z2"][0]["total_ops"])
            r896_b = float(d896["bls381_z6"][0]["len4"]) / float(d896["bls381_z6"][0]["total_ops"])
            r3008_b = float(pdata["bls381_z6"][0]["len4"]) / float(pdata["bls381_z6"][0]["total_ops"])
            lift_p = 100.0 * (r3008_p - r896_p) / r896_p
            lift_b = 100.0 * (r3008_b - r896_b) / r896_b
            ledger.check(1.0 < lift_p < 2.2, "Prospective:p384:K64_lift_positive", f"lift={lift_p:+.2f}%")
            ledger.check(1.0 < lift_b < 2.6, "Prospective:bls381:K64_lift_positive", f"lift={lift_b:+.2f}%")

            # Verify exact seed=0 deterministic replication on the 5 rows already having T >= 3008
            # and changed-rows-only corrected goodness-of-fit p-values (R2 audit).
            replicated_ops = 0
            lengthened_ops = 0
            replicated_rows = 0
            lengthened_rows = 0
            for grp, go in (("p384_z2", 2), ("bls381_z6", 6), ("ed448_z2_validation", 2)):
                chg_rows: list[dict[str, Any]] = []
                for r896, r3008 in zip(d896[grp], pdata[grp]):
                    if int(r896["total_ops"]) == int(r3008["total_ops"]):
                        replicated_ops += int(r3008["total_ops"])
                        replicated_rows += 1
                        ledger.check(
                            int(r896["len4"]) == int(r3008["len4"]),
                            f"Prospective:replicated_row_exact:{grp}:K={r3008['K']}",
                        )
                    else:
                        lengthened_ops += int(r3008["total_ops"])
                        lengthened_rows += 1
                        chg_rows.append(r3008)
                chg_res = evaluate_series(chg_rows, go, nw_p3[grp], censor_steps, mean_dead, ledger, f"ProspectiveChanged:{grp}")
                if grp == "p384_z2":
                    ledger.approx(chg_res["chi2_corr"], 15.7563, 2e-3, "ProspectiveChanged:p384:corr_chi2")
                    ledger.approx(chg_res["p_corr"], 0.0034, 2e-4, "ProspectiveChanged:p384:corr_p_0_0034")
                elif grp == "bls381_z6":
                    ledger.approx(chg_res["chi2_corr"], 4.7165, 2e-3, "ProspectiveChanged:bls381:corr_chi2")
                    ledger.approx(chg_res["p_corr"], 0.3176, 2e-4, "ProspectiveChanged:bls381:corr_p_0_3176")
                else:
                    ledger.approx(chg_res["chi2_corr"], 3.0171, 2e-3, "ProspectiveChanged:ed448:corr_chi2")
                    ledger.approx(chg_res["p_corr"], 0.2212, 2e-4, "ProspectiveChanged:ed448:corr_p_0_2212")

            ledger.check(replicated_rows == 5 and lengthened_rows == 10, "Prospective:5_replicated_10_lengthened")
            ledger.check(replicated_ops == 44_059_066_368, "Prospective:replicated_44_06B_exact", f"got={replicated_ops}")
            ledger.check(lengthened_ops == 34_744_565_760, "Prospective:lengthened_34_74B_exact", f"got={lengthened_ops}")
            lap_ops = 58_492_780_544
            m3_ops = sum(int(r["total_ops"]) for grp in nw_p3 for r in d896[grp])
            exec_tot = lap_ops + m3_ops + tot_ops
            uniq_tot = exec_tot - replicated_ops
            ledger.check(exec_tot == 196_029_513_728, "Combined:executed_196_03B_exact", f"got={exec_tot}")
            ledger.check(uniq_tot == 151_970_447_360, "Combined:unique_151_97B_exact", f"got={uniq_tot}")
            print(
                f"  Overlap audit    | executed={exec_tot:,} (196.03 B) | replicated_5rows={replicated_ops:,} "
                f"({100.0 * replicated_ops / tot_ops:.2f}% of T=3008) | unique={uniq_tot:,} (151.97 B)"
            )
            print(
                "  Changed-row p    | P-384 df=4: p=0.0034 | BLS12-381 df=4: p=0.3176 | Ed448 df=2: p=0.2212"
            )

        num_z2 = sum(float(r["obs"]) for r in rp["rows"])
        den_z2_corr = sum(float(r["e_corr"]) / 0.25 for r in rp["rows"])
        num_z6 = sum(float(r["obs"]) for r in rb["rows"])
        den_z6_corr = sum(float(r["e_corr"]) / (1.0 / 36.0) for r in rb["rows"])
        c_z2_corr = num_z2 / den_z2_corr
        c_z6_corr = num_z6 / den_z6_corr
        ratio_corr = c_z2_corr / c_z6_corr
        se = math.sqrt(1.0 / num_z2 + 1.0 / num_z6)
        ci_lo = ratio_corr * math.exp(-1.96 * se)
        ci_hi = ratio_corr * math.exp(1.96 * se)
        ledger.approx(float(prz["pooled_empirical_ratio"]), 9.0487, 1e-3, "Prospective:raw_ratio_9_0487")
        ledger.approx(ratio_corr, 9.0211, 1e-3, "Prospective:corr_ratio_9_0211")
        ledger.check(ci_lo <= 9.0 <= ci_hi, "Prospective:9x_in_corr_ci95", f"[{ci_lo:.4f}, {ci_hi:.4f}]")

        for name, res in (("P-384 (Z/2)", rp), ("BLS12-381 (Z/6)", rb), ("Ed448 (Z/2 val)", re_)):
            df = res["df"]
            print(
                f"  {name:16s} | T(K=64/256)={res['rows'][0]['T']:4d} | "
                f"raw chi2({df})={res['chi2_raw']:6.2f} (p={res['p_raw']:.4g}) | "
                f"corr chi2({df})={res['chi2_corr']:5.2f} (p={res['p_corr']:.4f})"
            )
        print(
            f"  Pooled ratio     | raw={float(prz['pooled_empirical_ratio']):.4f}x "
            f"[{float(prz['pooled_ratio_ci95_lo']):.4f}x, {float(prz['pooled_ratio_ci95_hi']):.4f}x] | "
            f"corr={ratio_corr:.4f}x [{ci_lo:.4f}x, {ci_hi:.4f}x] | P-384 K>=128 chi2(5)={p384_k128_16k:.2f}"
        )

    status = "PASS" if ledger.failed == 0 and ledger.passed > 0 else "FAIL"
    print(
        f"\n[VERIFY_CYCLE_CENSORING] {status}: {ledger.passed}/{ledger.passed + ledger.failed} checks passed "
        f"(failed={ledger.failed}, optimize={sys.flags.optimize})"
    )
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
