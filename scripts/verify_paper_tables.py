#!/usr/bin/env python3
"""Cross-file data-to-manuscript verification suite for Paper #3 (`p384-ed448-subwarp-rho`).

Verifies internal numerical and structural consistency across ALL archived Phase 0-2
(and optional Phase 3 workstation) JSON artifacts in `results/`, recomputing summary
statistics, exact two-sided binomial sign tests, finite-K cycle-law Pearson chi-square
and pooled Z/2 vs Z/6 ratios, 1:1 aburan28 speedups, Kangaroo solve statistics, CPU
baseline statistics, formal primality & CM discriminant certificate summaries,
cryptanalytic security bounds, and static `ptxas` register/spill agreement against
runtime walk JSONs.

Design invariants:
  - ZERO `ast.Assert` statements (100% immune to `python -O` / `python -OO`).
  - Strictly read-only by default (never mutates `results/` or `paper/sections/*.tex`).
  - Optional `--write-metrics` emits deterministic `paper/figures/generated_metrics.json`
    (LF-only, zero wall-clock timestamps).
  - Optional `--check-tex` performs exhaustive read-only row-level and prose numeric
    cross-verification across all 12 manuscript `.tex` files in `paper/sections/`
    (Tables I-VI, Appendices B-D, and headline prose anchors).

Usage:
    python scripts/verify_paper_tables.py
    python -O scripts/verify_paper_tables.py
    python scripts/verify_paper_tables.py --check-tex
    python -O scripts/verify_paper_tables.py --check-tex
    python scripts/verify_paper_tables.py --write-metrics
"""
from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
DEFAULT_METRICS_OUT = ROOT / "paper" / "figures" / "generated_metrics.json"
DEFAULT_PAPER_DIR = ROOT / "paper"

PINNED_ABURAN_SHA = "8b524a0315711793bfc690611a99e069f11a6a4a"

ENGINE_TO_TRAITS: dict[str, tuple[str, str]] = {
    "p384_1t_solinas":      ("P384Solinas1T",  "rho_z2"),
    "p384_1t_mont128":      ("P384Mont1281T",  "rho_z2"),
    "p384_1t_cios":         ("P384Cios1T",     "rho_z2"),
    "p384_2t_solinas":      ("P384Solinas2T",  "rho_z2"),
    "p384_2t_mont128":      ("P384Mont1282T",  "rho_z2"),
    "ed448_1t_karatsuba":   ("Ed448Kar1T",     "rho_z2"),
    "ed448_1t_mont224":     ("Ed448Mont2241T", "rho_z2"),
    "ed448_2t_karatsuba":   ("Ed448Kar2T",     "rho_z2"),
    "ed448_2t_mont224":     ("Ed448Mont2242T", "rho_z2"),
    "bls381_1t_cios_w4_z6": ("Bls381Cios1T",   "rho_z6"),
    "bls381_2t_cios_w4_z6": ("Bls381Cios2T",   "rho_z6"),
}

# Exact documented CUDA 13.0.88 (cuda_runtime_version == 13000, Workstation) vs.
# CUDA 13.1.115 (cuda_runtime_version == 13010, Phase 2 Laptop audit) ptxas register
# allocation deltas on sm_120 (zero relaxation; exact register match enforced).
CUDA130_EXACT_REG_OVERRIDES: dict[str, int] = {
    "P384Mont1282T_b512_k2_c1_stage_a_prod_dp_rho_z2": 116,
    "Ed448Kar1T_b384_k4_c1_stage_a_prod_dp_rho_z2": 165,
}


class CheckLedger:
    """Explicit runtime check accumulator immune to Python -O / -OO optimization."""

    def __init__(self) -> None:
        self.passed: int = 0
        self.failed: int = 0
        self.failures: list[str] = []

    def check(self, cond: bool, label: str, detail: str = "") -> None:
        if cond:
            self.passed += 1
        else:
            self.failed += 1
            msg = f"{label}: {detail}" if detail else label
            self.failures.append(msg)

    def approx(self, got: float, expected: float, tol: float, label: str) -> None:
        diff = abs(got - expected)
        self.check(
            diff <= tol,
            label,
            f"got={got:.6f}, expected={expected:.6f}, diff={diff:.6g} > tol={tol:.6g}",
        )

    @property
    def total(self) -> int:
        return self.passed + self.failed

    @property
    def all_passed(self) -> bool:
        return self.failed == 0 and self.passed > 0


def load_json(path: Path, ledger: CheckLedger, label: str) -> dict[str, Any] | None:
    if not path.is_file():
        ledger.check(False, f"{label}:exists", f"missing {path}")
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        ledger.check(False, f"{label}:parse", str(exc))
        return None
    ledger.check(isinstance(data, dict), f"{label}:is_dict", "top-level JSON must be object")
    return data if isinstance(data, dict) else None


def quantile_linear(vals: list[float], q: float) -> float:
    s = sorted(vals)
    idx = q * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def exact_two_sided_sign_p(wins: int, n: int) -> float:
    if n <= 0:
        return 1.0
    k = min(wins, n - wins)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * tail / (2 ** n))


# ---------------------------------------------------------------------------
# Phase 0-2 JSON Consistency Verifiers
# ---------------------------------------------------------------------------

def verify_phase0(ledger: CheckLedger, metrics: dict[str, Any], results_dir: Path) -> None:
    d = load_json(results_dir / "phase0_curve_verification.json", ledger, "phase0")
    if d is None:
        return
    ledger.check(d.get("all_passed") is True, "phase0:all_passed")
    ledger.check(d.get("runtime_checks_failed") == 0, "phase0:zero_failures")
    ledger.check(
        int(d.get("runtime_checks_executed", 0)) == 352346,
        "phase0:exact_352346_checks",
        f"got={d.get('runtime_checks_executed')}",
    )
    curves = d.get("curves", {})
    p448_p = curves.get("ed448_goldilocks", {}).get("primality", {}).get("p", {})
    r255_r = curves.get("bls12_381_g1", {}).get("primality", {}).get("r", {})
    ledger.check(p448_p.get("proved_prime") is True, "phase0:p448_proved_prime")
    ledger.check(r255_r.get("proved_prime") is True, "phase0:r255_proved_prime")
    metrics["phase0"] = {
        "runtime_checks_executed": int(d["runtime_checks_executed"]),
        "runtime_checks_failed": int(d["runtime_checks_failed"]),
        "all_passed": bool(d["all_passed"]),
        "p448_proved_prime": bool(p448_p.get("proved_prime")),
        "r255_proved_prime": bool(r255_r.get("proved_prime")),
    }


def verify_phase1_gate1(ledger: CheckLedger, metrics: dict[str, Any], results_dir: Path) -> None:
    d = load_json(results_dir / "phase1_gate1_verification.json", ledger, "phase1_gate1")
    if d is None:
        return
    checks = d.get("checks", [])
    ledger.check(d.get("all_passed") is True, "phase1_gate1:all_passed")
    ledger.check(d.get("total_mismatches") == 0, "phase1_gate1:zero_mismatches")
    ledger.check(len(checks) == 54, "phase1_gate1:54_pairs", f"got={len(checks)}")
    ledger.check(d.get("total_primitive_engine_pairs") == 54, "phase1_gate1:header_54_pairs")
    total_sum = sum(int(c.get("canonical_pass", 0)) for c in checks)
    ledger.check(total_sum == 5400000, "phase1_gate1:5_400_000_checks", f"sum={total_sum}")
    ledger.check(d.get("total_canonical_checks") == total_sum, "phase1_gate1:header_sum_match")
    for c in checks:
        tag = f"phase1_gate1:{c.get('curve')}:{c.get('engine')}:{c.get('primitive')}"
        ledger.check(
            c.get("tested") == 100000 and c.get("canonical_pass") == 100000 and c.get("mismatches") == 0,
            tag,
            f"tested={c.get('tested')} pass={c.get('canonical_pass')} mis={c.get('mismatches')}",
        )
    metrics["phase1_gate1"] = {
        "primitive_engine_pairs": len(checks),
        "total_canonical_checks": total_sum,
        "total_mismatches": int(d["total_mismatches"]),
        "all_passed": bool(d["all_passed"]),
    }


def verify_phase1_ptxas(ledger: CheckLedger, metrics: dict[str, Any], results_dir: Path) -> dict[str, dict[str, Any]]:
    d = load_json(results_dir / "phase1_ptxas_sass_audit.json", ledger, "phase1_ptxas")
    if d is None:
        return {}
    kernels = d.get("kernels", [])
    ledger.check(d.get("all_zero_spill") is True, "phase1_ptxas:all_zero_spill")
    ledger.check(d.get("entries_with_stack_or_spills") == 0, "phase1_ptxas:zero_stack_entries")
    ledger.check(d.get("entries_with_ldl_or_stl") == 0, "phase1_ptxas:zero_ldl_stl_entries")
    ledger.check(len(kernels) == 34, "phase1_ptxas:34_kernels", f"got={len(kernels)}")
    pair_count = 0
    sm120_regs: dict[str, int] = {}
    p1_idx: dict[str, dict[str, Any]] = {}
    for k in kernels:
        kname = k.get("kernel", "")
        p1_idx[kname] = k
        archs = k.get("archs", {})
        for arch in ("sm_86", "sm_89", "sm_120"):
            entry = archs.get(arch)
            ledger.check(entry is not None, f"phase1_ptxas:{kname}:{arch}:present")
            if entry is None:
                continue
            pair_count += 1
            ptx = entry.get("ptxas", {})
            sass = entry.get("sass", {})
            ledger.check(
                ptx.get("stack_bytes") == 0
                and ptx.get("spill_stores_bytes") == 0
                and ptx.get("spill_loads_bytes") == 0,
                f"phase1_ptxas:{kname}:{arch}:zero_ptxas_spill",
            )
            ledger.check(
                sass.get("ldl") == 0 and sass.get("stl") == 0,
                f"phase1_ptxas:{kname}:{arch}:zero_sass_ldl_stl",
            )
            if arch == "sm_120":
                sm120_regs[kname] = int(ptx.get("regs", -1))
    ledger.check(pair_count == 102, "phase1_ptxas:102_kernel_arch_pairs", f"got={pair_count}")
    metrics["phase1_ptxas"] = {
        "total_kernels": len(kernels),
        "total_kernel_arch_pairs": pair_count,
        "all_zero_spill": bool(d["all_zero_spill"]),
        "sm120_regs": sm120_regs,
    }
    return p1_idx


def verify_phase1_fields(
    ledger: CheckLedger,
    metrics: dict[str, Any],
    json_path: Path,
    metric_key: str = "phase1_fields_rtx5090_laptop",
) -> None:
    d = load_json(json_path, ledger, metric_key)
    if d is None:
        return
    variants = d.get("variants", [])
    ledger.check(len(variants) == 34, f"{metric_key}:34_variants", f"got={len(variants)}")
    trial_thrs: dict[str, list[float]] = {}
    for v in variants:
        vid = v["id"]
        trials = v.get("trials", [])
        ledger.check(len(trials) == 12, f"{metric_key}:{vid}:12_trials", f"got={len(trials)}")
        thrs = [float(t["throughput"]) for t in trials]
        trial_thrs[vid] = thrs
        ledger.approx(float(v["median_throughput"]), statistics.median(thrs), 1e-4, f"{metric_key}:{vid}:median")
        ledger.approx(float(v["mean_throughput"]), statistics.mean(thrs), 1e-4, f"{metric_key}:{vid}:mean")
        iqr = quantile_linear(thrs, 0.75) - quantile_linear(thrs, 0.25)
        ledger.approx(float(v["iqr_throughput"]), iqr, 1e-4, f"{metric_key}:{vid}:iqr")

    comps = d.get("paired_comparisons", [])
    ledger.check(len(comps) == 29, f"{metric_key}:29_comparisons", f"got={len(comps)}")
    comp_summary: dict[str, dict[str, Any]] = {}
    for c in comps:
        cname = c["name"]
        p_vec = trial_thrs.get(c["proposal"], [])
        c_vec = trial_thrs.get(c["control"], [])
        ledger.check(len(p_vec) == 12 and len(c_vec) == 12, f"{metric_key}:comp:{cname}:vectors")
        if len(p_vec) == 12 and len(c_vec) == 12:
            exp_med_delta = 100.0 * (statistics.median(p_vec) - statistics.median(c_vec)) / statistics.median(c_vec)
            exp_wins = sum(1 for a, b in zip(p_vec, c_vec) if a > b)
            exp_p = exact_two_sided_sign_p(exp_wins, 12)
            ledger.approx(float(c["median_delta_pct"]), exp_med_delta, 0.02, f"{metric_key}:comp:{cname}:med_delta")
            ledger.check(int(c["sign_test_S"]) == exp_wins, f"{metric_key}:comp:{cname}:sign_S")
            ledger.approx(float(c["sign_test_p_two_sided"]), exp_p, 1e-5, f"{metric_key}:comp:{cname}:sign_p")
            comp_summary[cname] = {
                "median_delta_pct": round(float(c["median_delta_pct"]), 4),
                "sign_test_S": int(c["sign_test_S"]),
                "sign_test_p_two_sided": round(float(c["sign_test_p_two_sided"]), 6),
            }

    metrics[metric_key] = {
        "variants_count": len(variants),
        "total_trials": sum(len(v.get("trials", [])) for v in variants),
        "medians": {v["id"]: round(float(v["median_throughput"]), 4) for v in variants},
        "paired_comparisons": comp_summary,
    }


def verify_phase2_gate2(ledger: CheckLedger, metrics: dict[str, Any], results_dir: Path) -> None:
    d = load_json(results_dir / "phase2_gate2_verification.json", ledger, "phase2_gate2")
    if d is None:
        return
    ledger.check(d.get("all_passed") is True, "phase2_gate2:all_passed")
    ledger.check(d.get("p384_2t_solinas_100k_passed") is True, "phase2_gate2:p384_2t_solinas_100k")
    ledger.check(d.get("p384_2t_solinas_100k_checks") == 300000, "phase2_gate2:300k_checks")
    ledger.check(d.get("zero_dp_fail_loud_rejected") is True, "phase2_gate2:zero_dp_fail_loud")

    engines = d.get("walk_engines", [])
    ledger.check(len(engines) == 11, "phase2_gate2:11_walk_engines", f"got={len(engines)}")
    for e in engines:
        tag = f"phase2_gate2:walk:{e.get('engine')}"
        ledger.check(
            e.get("passed") is True
            and e.get("mismatches") == 0
            and int(e.get("dbl_count", 0)) > 0
            and int(e.get("inv_count", 0)) > 0
            and int(e.get("inf_count", 0)) > 0,
            tag,
        )

    confirms = d.get("confirm_cycles", [])
    ledger.check(len(confirms) == 6, "phase2_gate2:6_confirm_engines", f"got={len(confirms)}")
    gate2_fp_total = 0
    for c in confirms:
        tag = f"phase2_gate2:confirm:{c.get('engine')}"
        ledger.check(
            c.get("passed") is True
            and c.get("len2") == 0
            and c.get("len3") == 0
            and c.get("suspect_overflow") == 0
            and int(c.get("len4", 0)) > 0,
            tag,
        )
        gate2_fp_total += int(c.get("false_positives", 0))
    ledger.check(gate2_fp_total == 56, "phase2_gate2:56_rejected_brent_fp", f"got={gate2_fp_total}")

    replays = d.get("dp_memcmp_replays", [])
    ledger.check(len(replays) == 6, "phase2_gate2:6_dp_replays", f"got={len(replays)}")
    total_replayed = 0
    trap_counts: list[int] = []
    for r in replays:
        tag = f"phase2_gate2:dp_replay:{r.get('engine')}"
        ledger.check(
            r.get("dp_replay_gate_passed") is True
            and r.get("replayed") == 64
            and r.get("memcmp_pass") == 64
            and r.get("malformed") == 0
            and r.get("dp_overflow") == 0,
            tag,
        )
        total_replayed += int(r.get("memcmp_pass", 0))
        trap_counts.append(int(r.get("trap_flag_replayed", 0)))
    ledger.check(total_replayed == 384, "phase2_gate2:384_total_memcmp", f"got={total_replayed}")
    metrics["phase2_gate2"] = {
        "walk_engines_passed": len(engines),
        "confirm_engines_passed": len(confirms),
        "confirm_rejected_brent_fp": gate2_fp_total,
        "dp_memcmp_passed": total_replayed,
        "trap_flag_min": min(trap_counts) if trap_counts else 0,
        "trap_flag_max": max(trap_counts) if trap_counts else 0,
        "zero_dp_fail_loud_rejected": bool(d["zero_dp_fail_loud_rejected"]),
        "all_passed": bool(d["all_passed"]),
    }


def load_phase2_audit_index(
    ledger: CheckLedger, metrics: dict[str, Any], results_dir: Path
) -> dict[str, dict[str, Any]]:
    d = load_json(results_dir / "phase2_ptxas_sass_audit.json", ledger, "phase2_ptxas")
    if d is None:
        return {}
    kernels = d.get("kernels", [])
    ledger.check(d.get("compiler_warnings") == 0, "phase2_ptxas:zero_warnings")
    ledger.check(len(kernels) == 154, "phase2_ptxas:154_kernels", f"got={len(kernels)}")
    ledger.check(d.get("total_audited_kernels") == len(kernels), "phase2_ptxas:header_count")

    idx: dict[str, dict[str, Any]] = {k["id"]: k for k in kernels}

    wall_checks = [
        ("Ed448Kar1T_b512_k2_c1_stage_a_prod_dp_rho_z2", 128, 56, 43),
        ("Bls381Cios1T_b512_k2_c1_stage_a_prod_dp_rho_z6", 128, 16, 6),
        ("P384Solinas2T_b512_k2_c1_stage_a_prod_dp_rho_z2", 110, 0, 0),
        ("Ed448Kar2T_b512_k2_c1_stage_a_prod_dp_rho_z2", 127, 0, 0),
        ("Bls381Cios2T_b512_k2_c1_stage_a_prod_dp_rho_z6", 115, 0, 0),
    ]
    wall_summary: dict[str, dict[str, int]] = {}
    for kid, exp_regs, exp_stack, exp_ldl_stl in wall_checks:
        entry = idx.get(kid)
        ledger.check(entry is not None, f"phase2_ptxas:wall:{kid}:present")
        if entry is None:
            continue
        s120 = entry.get("archs", {}).get("sm_120", {})
        ptx = s120.get("ptxas", {})
        sass = s120.get("sass", {})
        ldl_stl = int(sass.get("ldl", 0)) + int(sass.get("stl", 0))
        ledger.check(int(ptx.get("regs", -1)) == exp_regs, f"phase2_ptxas:wall:{kid}:regs")
        ledger.check(int(ptx.get("stack_bytes", -1)) == exp_stack, f"phase2_ptxas:wall:{kid}:stack")
        ledger.check(ldl_stl == exp_ldl_stl, f"phase2_ptxas:wall:{kid}:ldl_stl")
        wall_summary[kid] = {
            "regs": int(ptx["regs"]),
            "stack_bytes": int(ptx["stack_bytes"]),
            "ldl_plus_stl": ldl_stl,
            "shfl": int(sass.get("shfl", 0)),
            "imad_mul": int(sass.get("imad_mul", 0)),
            "total_sass": int(sass.get("total_sass", 0)),
        }

    metrics["phase2_ptxas"] = {
        "total_audited_kernels": len(kernels),
        "compiler_warnings": int(d["compiler_warnings"]),
        "b512_register_wall_sm120": wall_summary,
    }
    return idx


def audit_key_for_runtime_variant(engine_id: str, bdim: int, k_inv: int, cta: int, stage: str) -> str | None:
    pair = ENGINE_TO_TRAITS.get(engine_id)
    if pair is None:
        return None
    traits, mode = pair
    return f"{traits}_b{bdim}_k{k_inv}_c{cta}_{stage}_{mode}"


def verify_phase2_walks(
    ledger: CheckLedger,
    audit_idx: dict[str, dict[str, Any]],
    metrics: dict[str, Any],
    json_path: Path,
    metric_key: str,
) -> dict[str, Any] | None:
    d = load_json(json_path, ledger, metric_key)
    if d is None:
        return None
    variants = d.get("variants", [])
    ledger.check(len(variants) == 11, f"{metric_key}:11_variants", f"got={len(variants)}")
    trial_gits: dict[str, list[float]] = {}
    var_summary: dict[str, dict[str, Any]] = {}

    cuda_rt = int(d.get("gpu", {}).get("cuda_runtime_version", 13010))
    for v in variants:
        vid = v["id"]
        trials = v.get("trials", [])
        ledger.check(len(trials) == 12, f"{metric_key}:{vid}:12_trials")
        ledger.check(int(v.get("total_dp_overflow", -1)) == 0, f"{metric_key}:{vid}:zero_dp_overflow")
        is_ed448_mont224_b384_wall = (vid == "ed448_1t_mont224" and int(v["bdim"]) >= 384)
        if is_ed448_mont224_b384_wall:
            # Non-Karatsuba 224-224 schoolbook authentically hits the 168-reg b384 register wall
            # (24 B stack in CUDA 13.0, 16 B in CUDA 13.1), demonstrating Golden-Ratio Karatsuba's
            # zero-spill advantage (165/166 regs, 0 B local) at identical b384_k4 geometry.
            exp_loc = 24 if cuda_rt == 13000 else 16
            ledger.check(
                int(v.get("local_bytes", -1)) == exp_loc and int(v.get("regs_per_thread", -1)) == 168,
                f"{metric_key}:{vid}:documented_b384_regwall_spill",
                f"cuda_rt={cuda_rt} regs={v.get('regs_per_thread')} local_bytes={v.get('local_bytes')} exp_loc={exp_loc}",
            )
        else:
            # Strict zero-spill enforcement across ALL 3 curve champions, ALL 5 P5-2T engines,
            # and all spill-free 1T-P4 geometries.
            ledger.check(int(v.get("local_bytes", -1)) == 0, f"{metric_key}:{vid}:zero_local_bytes")

        gits = [float(t["gits"]) for t in trials]
        trial_gits[vid] = gits
        mean_g = statistics.mean(gits)
        sd_g = statistics.stdev(gits) if len(gits) > 1 else 0.0
        cv_g = (100.0 * sd_g / mean_g) if mean_g > 0.0 else 0.0
        ledger.approx(float(v["median_gits"]), statistics.median(gits), 1e-4, f"{metric_key}:{vid}:median_gits")
        ledger.approx(float(v["mean_gits"]), mean_g, 1e-4, f"{metric_key}:{vid}:mean_gits")
        iqr = quantile_linear(gits, 0.75) - quantile_linear(gits, 0.25)
        ledger.approx(float(v["iqr_gits"]), iqr, 1e-4, f"{metric_key}:{vid}:iqr_gits")
        ledger.approx(float(v["cv_pct"]), cv_g, 0.02, f"{metric_key}:{vid}:cv_pct")

        akey = audit_key_for_runtime_variant(
            vid, int(v["bdim"]), int(v["k_inv"]), int(v["cta_per_sm"]), str(v["stage"])
        )
        if akey and akey in audit_idx:
            s120 = audit_idx[akey]["archs"]["sm_120"]
            ptx_regs = int(s120["ptxas"]["regs"])
            ptx_stk = int(s120["ptxas"]["stack_bytes"])
            sass_sp = int(s120["sass"].get("ldl", 0)) + int(s120["sass"].get("stl", 0))
            exp_regs = CUDA130_EXACT_REG_OVERRIDES.get(akey, ptx_regs) if cuda_rt == 13000 else ptx_regs
            ledger.check(
                exp_regs == int(v["regs_per_thread"]),
                f"{metric_key}:cross_ptxas:{vid}:regs",
                f"cuda_rt={cuda_rt} exp_regs={exp_regs} (cuda13.1_ptxas={ptx_regs}) vs walk={v['regs_per_thread']}",
            )
            if is_ed448_mont224_b384_wall:
                ledger.check(
                    ptx_stk == 16 and sass_sp == 4,
                    f"{metric_key}:cross_ptxas:{vid}:documented_b384_spill",
                    f"cuda13.1_stk={ptx_stk} cuda13.1_ldl_stl={sass_sp}",
                )
            else:
                ledger.check(ptx_stk == 0 and sass_sp == 0, f"{metric_key}:cross_ptxas:{vid}:zero_spill")
        else:
            ledger.check(False, f"{metric_key}:cross_ptxas:{vid}:found", f"missing {akey}")

        var_summary[vid] = {
            "curve": v["curve"],
            "threads_per_elem": int(v["threads_per_elem"]),
            "geometry": v["geometry"],
            "regs_per_thread": int(v["regs_per_thread"]),
            "local_bytes": int(v.get("local_bytes", 0)),
            "dynamic_smem_bytes": int(v["dynamic_smem_bytes"]),
            "l2_state_mib": round(float(v["l2_state_mib"]), 2),
            "median_gits": round(float(v["median_gits"]), 6),
            "iqr_gits": round(float(v["iqr_gits"]), 6),
            "cv_pct": round(float(v["cv_pct"]), 4),
            "median_power_w": round(float(v["median_power_w"]), 2),
            "median_sm_clock_mhz": round(float(v.get("median_sm_clock_mhz", 0.0)), 1),
            "efficiency_mits_per_w": round(float(v["efficiency_mits_per_w"]), 4),
        }

    comps = d.get("paired_comparisons", [])
    ledger.check(len(comps) == 11, f"{metric_key}:11_comparisons", f"got={len(comps)}")
    comp_out: dict[str, dict[str, Any]] = {}
    for c in comps:
        cname = c["name"]
        p_vec = trial_gits.get(c["proposal"], [])
        c_vec = trial_gits.get(c["control"], [])
        if len(p_vec) == 12 and len(c_vec) == 12:
            exp_med = 100.0 * (statistics.median(p_vec) - statistics.median(c_vec)) / statistics.median(c_vec)
            exp_paired_mean = 100.0 * statistics.mean((a - b) / b for a, b in zip(p_vec, c_vec))
            exp_wins = sum(1 for a, b in zip(p_vec, c_vec) if a > b)
            exp_p = exact_two_sided_sign_p(exp_wins, 12)
            ledger.approx(float(c["median_delta_pct"]), exp_med, 0.02, f"{metric_key}:comp:{cname}:med_delta")
            ledger.check(int(c["sign_test_S"]) == exp_wins, f"{metric_key}:comp:{cname}:sign_S")
            ledger.approx(float(c["sign_test_p_two_sided"]), exp_p, 1e-5, f"{metric_key}:comp:{cname}:sign_p")
            comp_out[cname] = {
                "median_delta_pct": round(float(c["median_delta_pct"]), 4),
                "mean_delta_pct": round(float(c.get("mean_delta_pct", 0.0)), 4),
                "paired_mean_delta_pct": round(exp_paired_mean, 4),
                "ci99_lo_pct": round(float(c["ci99_lo_pct"]), 4),
                "ci99_hi_pct": round(float(c["ci99_hi_pct"]), 4),
                "sign_test_S": int(c["sign_test_S"]),
                "sign_test_p_two_sided": round(float(c["sign_test_p_two_sided"]), 6),
                "wilcoxon_W_plus": round(float(c.get("wilcoxon_W_plus", 0.0)), 1),
            }

    cvs = [v["cv_pct"] for v in var_summary.values()]
    metrics[metric_key] = {
        "gpu": d.get("gpu", {}),
        "h5_cv_summary": {
            "variants_cv_lt_2pct": sum(1 for c in cvs if c < 2.0),
            "variants_total": len(cvs),
            "max_cv_pct": round(max(cvs), 4) if cvs else 0.0,
            "all_cv_lt_2pct": all(c < 2.0 for c in cvs),
        },
        "variants": var_summary,
        "paired_comparisons": comp_out,
    }
    return d


def verify_phase2_abc(
    ledger: CheckLedger,
    audit_idx: dict[str, dict[str, Any]],
    metrics: dict[str, Any],
    json_path: Path,
    metric_key: str,
) -> dict[str, Any] | None:
    d = load_json(json_path, ledger, metric_key)
    if d is None:
        return None
    ledger.check(d.get("all_inline_memcmp_replays_passed") is True, f"{metric_key}:all_inline_memcmp")
    replays = d.get("inline_dp_replays", [])
    ledger.check(len(replays) == 3, f"{metric_key}:3_inline_replays")
    inline_total = 0
    for r in replays:
        ledger.check(
            r.get("gate_passed") is True
            and r.get("checked") == 64
            and r.get("passed") == 64
            and r.get("overflow") == 0
            and r.get("malformed") == 0,
            f"{metric_key}:inline:{r.get('curve')}",
        )
        inline_total += int(r.get("passed", 0))
    ledger.check(inline_total == 192, f"{metric_key}:192_inline_memcmp")

    variants = d.get("variants", [])
    ledger.check(len(variants) == 9, f"{metric_key}:9_stage_variants")
    trial_gits: dict[str, list[float]] = {}
    abc_cvs: dict[str, float] = {}
    abc_variants_summary: dict[str, dict[str, float]] = {}
    cuda_rt = int(d.get("gpu", {}).get("cuda_runtime_version", 13010))
    for v in variants:
        vid = v["id"]
        trials = v.get("trials", [])
        ledger.check(len(trials) == 12, f"{metric_key}:{vid}:12_trials")
        ledger.check(int(v.get("total_dp_overflow", -1)) == 0, f"{metric_key}:{vid}:zero_overflow")
        gits = [float(t["gits"]) for t in trials]
        trial_gits[vid] = gits
        mean_g = statistics.mean(gits)
        sd_g = statistics.stdev(gits) if len(gits) > 1 else 0.0
        cv_g = (100.0 * sd_g / mean_g) if mean_g > 0.0 else 0.0
        ledger.approx(float(v["median_gits"]), statistics.median(gits), 1e-4, f"{metric_key}:{vid}:median")
        ledger.approx(float(v["cv_pct"]), cv_g, 0.02, f"{metric_key}:{vid}:cv_pct")
        abc_cvs[vid] = round(float(v["cv_pct"]), 4)
        abc_variants_summary[vid] = {
            "median_gits": round(float(v["median_gits"]), 6),
            "iqr_gits": round(float(v.get("iqr_gits", 0.0)), 6),
            "cv_pct": round(float(v["cv_pct"]), 4),
            "median_power_w": round(float(v.get("median_power_w", 0.0)), 2),
            "median_sm_clock_mhz": round(float(v.get("median_sm_clock_mhz", 0.0)), 1),
        }

        stage = str(v["stage"])
        if stage == "stage_a_prod_dp":
            ledger.check(int(v.get("local_bytes", -1)) == 0, f"{metric_key}:{vid}:stage_a_zero_local_bytes")
        base_eng = vid[: -(len(stage) + 1)] if vid.endswith("_" + stage) else vid
        akey = audit_key_for_runtime_variant(
            base_eng, int(v["bdim"]), int(v["k_inv"]), int(v["cta_per_sm"]), stage
        )
        if akey and akey in audit_idx:
            ptx_regs = int(audit_idx[akey]["archs"]["sm_120"]["ptxas"]["regs"])
            exp_regs = CUDA130_EXACT_REG_OVERRIDES.get(akey, ptx_regs) if cuda_rt == 13000 else ptx_regs
            ledger.check(
                exp_regs == int(v["regs_per_thread"]),
                f"{metric_key}:cross_ptxas:{vid}:regs",
                f"cuda_rt={cuda_rt} exp_regs={exp_regs} (cuda13.1_ptxas={ptx_regs}) vs abc={v['regs_per_thread']}",
            )

    stage_ac: dict[str, dict[str, Any]] = {}
    for c in d.get("paired_comparisons", []):
        cname = c["name"]
        p_vec = trial_gits.get(c["proposal"], [])
        c_vec = trial_gits.get(c["control"], [])
        if len(p_vec) == 12 and len(c_vec) == 12:
            exp_med = 100.0 * (statistics.median(p_vec) - statistics.median(c_vec)) / statistics.median(c_vec)
            exp_mean = 100.0 * (statistics.mean(p_vec) - statistics.mean(c_vec)) / statistics.mean(c_vec)
            exp_paired_mean = 100.0 * statistics.mean((a - b) / b for a, b in zip(p_vec, c_vec))
            exp_wins = sum(1 for a, b in zip(p_vec, c_vec) if a > b)
            ledger.approx(float(c["median_delta_pct"]), exp_med, 0.02, f"{metric_key}:comp:{cname}:med_delta")
            ledger.approx(float(c["mean_delta_pct"]), exp_mean, 0.02, f"{metric_key}:comp:{cname}:mean_delta")
            ledger.check(int(c["sign_test_S"]) == exp_wins, f"{metric_key}:comp:{cname}:sign_S")
            if cname.endswith("stage_a_vs_stage_c"):
                stage_ac[cname] = {
                    "sign_convention": "(StageA - StageC) / StageC (positive = Stage A faster)",
                    "median_delta_pct": round(float(c["median_delta_pct"]), 4),
                    "mean_delta_pct": round(float(c["mean_delta_pct"]), 4),
                    "paired_mean_delta_pct": round(exp_paired_mean, 4),
                    "ci99_lo_pct": round(float(c["ci99_lo_pct"]), 4),
                    "ci99_hi_pct": round(float(c["ci99_hi_pct"]), 4),
                    "sign_test_S": int(c["sign_test_S"]),
                    "sign_test_p_two_sided": round(float(c["sign_test_p_two_sided"]), 6),
                }

    metrics[metric_key] = {
        "inline_memcmp_passed": inline_total,
        "h5_abc_cv_pct": abc_cvs,
        "h5_all_cv_lt_2pct": all(c < 2.0 for c in abc_cvs.values()),
        "variants": abc_variants_summary,
        "stage_a_vs_c": stage_ac,
    }
    return d


def verify_phase2_cycles(
    ledger: CheckLedger,
    metrics: dict[str, Any],
    json_path: Path,
    metric_key: str,
) -> dict[str, Any] | None:
    d = load_json(json_path, ledger, metric_key)
    if d is None:
        return None
    inv = d.get("invariants", {})
    ledger.check(inv.get("len2_and_len3_zero_passed") is True, f"{metric_key}:len2_len3_zero")
    ledger.check(inv.get("total_len2") == 0, f"{metric_key}:total_len2_zero")
    ledger.check(inv.get("total_len3") == 0, f"{metric_key}:total_len3_zero")
    ledger.check(inv.get("total_suspect_overflow") == 0, f"{metric_key}:zero_suspect_ovf")

    p384_pts = d.get("p384_z2", [])
    bls_pts = d.get("bls381_z6", [])
    ed_pts = d.get("ed448_z2_validation", [])
    ledger.check(len(p384_pts) == 6 and len(bls_pts) == 6 and len(ed_pts) == 3, f"{metric_key}:15_runs")

    total_ops = 0
    total_brent_fp = 0
    chi2_p384 = 0.0
    chi2_bls = 0.0
    pooled_num_z2 = 0.0
    pooled_den_z2 = 0.0
    pooled_num_z6 = 0.0
    pooled_den_z6 = 0.0
    sum_l4_z2 = 0
    sum_l4_z6 = 0

    for row in p384_pts:
        k = float(row["K"])
        ops = float(row["total_ops"])
        total_ops += int(row["total_ops"])
        total_brent_fp += int(row.get("brent_false_positives", 0))
        exp_fk = ops * (k + 1.0) / (4.0 * k * k * k)
        ledger.approx(float(row["expected_len4_finite_k"]), exp_fk, 1e-2, f"{metric_key}:p384:K={int(k)}:exp_fk")
        ledger.check(row["len2"] == 0 and row["len3"] == 0 and row["suspect_overflow"] == 0, f"{metric_key}:p384:K={int(k)}:inv")
        chi2_p384 += ((float(row["len4"]) - exp_fk) ** 2) / exp_fk
        pooled_num_z2 += float(row["len4"])
        pooled_den_z2 += ops * (k + 1.0) / (k * k * k)
        sum_l4_z2 += int(row["len4"])

    for row in bls_pts:
        k = float(row["K"])
        ops = float(row["total_ops"])
        total_ops += int(row["total_ops"])
        total_brent_fp += int(row.get("brent_false_positives", 0))
        exp_fk = ops * (6.0 * k + 14.0) / (216.0 * k * k * k)
        ledger.approx(float(row["expected_len4_finite_k"]), exp_fk, 1e-2, f"{metric_key}:bls:K={int(k)}:exp_fk")
        ledger.check(row["len2"] == 0 and row["len3"] == 0 and row["suspect_overflow"] == 0, f"{metric_key}:bls:K={int(k)}:inv")
        chi2_bls += ((float(row["len4"]) - exp_fk) ** 2) / exp_fk
        pooled_num_z6 += float(row["len4"])
        pooled_den_z6 += ops * (k + 7.0 / 3.0) / (k * k * k)
        sum_l4_z6 += int(row["len4"])

    for row in ed_pts:
        total_ops += int(row["total_ops"])
        total_brent_fp += int(row.get("brent_false_positives", 0))
        ledger.check(row["len2"] == 0 and row["len3"] == 0 and row["suspect_overflow"] == 0, f"{metric_key}:ed448:K={row['K']}:inv")

    if metric_key == "phase2_cycles_z2_vs_z6_rtx5090":
        ledger.check(total_ops == 58492780544, f"{metric_key}:exact_58_49B_ops", f"got={total_ops}")
        ledger.check(total_brent_fp == 37, f"{metric_key}:exact_37_rejected_brent_fp", f"got={total_brent_fp}")

    gof = d.get("goodness_of_fit", {})
    ledger.approx(float(gof["p384_z2_df6_finite_k_chi2"]), chi2_p384, 1e-3, f"{metric_key}:chi2_p384")
    ledger.approx(float(gof["bls381_z6_df6_finite_k_chi2"]), chi2_bls, 1e-3, f"{metric_key}:chi2_bls")

    c_z2 = pooled_num_z2 / pooled_den_z2
    c_z6 = pooled_num_z6 / pooled_den_z6
    ratio = c_z2 / c_z6
    se = math.sqrt(1.0 / sum_l4_z2 + 1.0 / sum_l4_z6)
    ci_lo = ratio * math.exp(-1.96 * se)
    ci_hi = ratio * math.exp(1.96 * se)

    rz = d.get("z2_vs_z6_ratio", {})
    ledger.approx(float(rz["pooled_c_z2"]), c_z2, 1e-5, f"{metric_key}:pooled_c_z2")
    ledger.approx(float(rz["pooled_c_z6"]), c_z6, 1e-5, f"{metric_key}:pooled_c_z6")
    ledger.approx(float(rz["pooled_empirical_ratio"]), ratio, 1e-3, f"{metric_key}:pooled_ratio")
    ledger.approx(float(rz["pooled_ratio_ci95_lo"]), ci_lo, 1e-3, f"{metric_key}:pooled_ci_lo")
    ledger.approx(float(rz["pooled_ratio_ci95_hi"]), ci_hi, 1e-3, f"{metric_key}:pooled_ci_hi")
    ledger.check(ci_lo <= 9.0 <= ci_hi, f"{metric_key}:9x_inside_ci95")
    h4a_supported = (7.5 <= ratio <= 10.5) and (ci_lo <= 9.0 <= ci_hi)
    ledger.check(h4a_supported, f"{metric_key}:h4a_supported_band_7_5_to_10_5")

    metrics[metric_key] = {
        "total_ops": total_ops,
        "total_brent_false_positives_rejected": total_brent_fp,
        "p384_chi2": round(chi2_p384, 4),
        "p384_p": round(float(gof["p384_z2_df6_finite_k_p"]), 6),
        "bls381_chi2": round(chi2_bls, 4),
        "bls381_p": round(float(gof["bls381_z6_df6_finite_k_p"]), 6),
        "pooled_c_z2": round(c_z2, 6),
        "pooled_c_z6": round(c_z6, 6),
        "pooled_empirical_ratio": round(ratio, 4),
        "pooled_ratio_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "h4a_verdict": "Supported" if h4a_supported else "Refuted",
    }
    return d


def verify_phase2_buran(
    ledger: CheckLedger,
    audit_idx: dict[str, dict[str, Any]],
    metrics: dict[str, Any],
    json_path: Path,
    metric_key: str,
) -> dict[str, Any] | None:
    d = load_json(json_path, ledger, metric_key)
    if d is None:
        return None
    ab = d.get("aburan28_p384_w16", {})
    ab_p384 = ab.get("p384", {})
    ab_ptx = ab_p384.get("ptxas", {})
    o1 = d.get("ours_p384_1t_solinas_prod", {})
    o2 = d.get("ours_p384_2t_solinas_prod", {})
    cmp_d = d.get("comparison", {})

    cuda_rt = int(
        d.get("gpu", {}).get("cuda_runtime_version")
        or o1.get("gpu", {}).get("cuda_runtime_version")
        or 13010
    )
    ledger.check(ab.get("pinned_commit") == PINNED_ABURAN_SHA, f"{metric_key}:pinned_commit")
    ledger.check(ab_p384.get("W") == 16, f"{metric_key}:aburan_W16")
    if cuda_rt == 13000:
        # CUDA 13.0.88 on Workstation: aburan28 k_rho<P384, W=16> allocates 164 regs with 2,576 B
        # local stack frame and 0/0 B compiler register spills (yet still emits 1.436B local-memory
        # sectors in ncu due to its 2,576 B/thread local stack array).
        ledger.check(ab_ptx.get("regs_per_thread") == 164, f"{metric_key}:aburan_cuda130_164_regs")
        ledger.check(ab_ptx.get("stack_frame_bytes") == 2576, f"{metric_key}:aburan_cuda130_2576_stack")
        ledger.check(ab_ptx.get("spill_store_bytes") == 0, f"{metric_key}:aburan_cuda130_0B_st")
        ledger.check(ab_ptx.get("spill_load_bytes") == 0, f"{metric_key}:aburan_cuda130_0B_ld")
    else:
        # CUDA 13.1.115 on Phase 2 Laptop: aburan28 saturates 255 regs/thread with 2,592 B stack
        # and 36/44 B compiler register spills.
        ledger.check(ab_ptx.get("regs_per_thread") == 255, f"{metric_key}:aburan_255_regs")
        ledger.check(ab_ptx.get("stack_frame_bytes") == 2592, f"{metric_key}:aburan_2592_stack")
        ledger.check(ab_ptx.get("spill_store_bytes") == 36, f"{metric_key}:aburan_36B_st")
        ledger.check(ab_ptx.get("spill_load_bytes") == 44, f"{metric_key}:aburan_44B_ld")

    for tag, obj, expected_eng in (("1t", o1, "p384_1t_solinas"), ("2t", o2, "p384_2t_solinas")):
        ledger.check(obj.get("engine") == expected_eng, f"{metric_key}:ours_{tag}:engine")
        ledger.check(obj.get("dp_overflow") == 0, f"{metric_key}:ours_{tag}:zero_dp_overflow")
        ledger.check(
            obj.get("inline_memcmp_passed") == 64 and obj.get("inline_memcmp_checked") == 64,
            f"{metric_key}:ours_{tag}:memcmp_64_64",
        )
        ledger.check(obj.get("local_bytes") == 0, f"{metric_key}:ours_{tag}:zero_local_bytes")
        m_geom = re.match(r"b(\d+)_k(\d+)_c(\d+)_m(\d+)", str(obj.get("geometry", "")))
        if m_geom:
            akey = audit_key_for_runtime_variant(
                expected_eng, int(m_geom.group(1)), int(m_geom.group(2)), int(m_geom.group(3)), "stage_a_prod_dp"
            )
            if akey and akey in audit_idx:
                ptx_regs = int(audit_idx[akey]["archs"]["sm_120"]["ptxas"]["regs"])
                ledger.check(
                    ptx_regs == int(obj["regs_per_thread"]),
                    f"{metric_key}:cross_ptxas:ours_{tag}:regs",
                    f"ptxas={ptx_regs} vs prod={obj['regs_per_thread']}",
                )

    ab_rate = float(ab_p384["gsteps_per_s"])
    ab_eff = float(ab_p384["nvml_window"]["efficiency_msteps_per_w"])
    o1_rate = float(o1["gits"])
    o1_eff = float(o1["efficiency_mits_per_w"])
    o2_rate = float(o2["gits"])
    o2_eff = float(o2["efficiency_mits_per_w"])

    o1_ser = [float(s["power_w"]) for s in o1.get("nvml_1hz_series", [])]
    o2_ser = [float(s["power_w"]) for s in o2.get("nvml_1hz_series", [])]
    ab_ser = [float(s["power_w"]) for s in ab_p384.get("nvml_window", {}).get("series", [])]
    o1_ss_pwr = statistics.mean(o1_ser[1:-1]) if len(o1_ser) >= 3 else float(o1["mean_power_w"])
    o2_ss_pwr = statistics.mean(o2_ser[1:-1]) if len(o2_ser) >= 3 else float(o2["mean_power_w"])
    ab_ss_pwr = statistics.mean(ab_ser[1:-1]) if len(ab_ser) >= 3 else float(ab_p384["nvml_window"]["mean_power_w"])

    if "summary_stats" not in d:
        ledger.approx(float(cmp_d["ours_1t_vs_aburan28_w16_speedup"]), o1_rate / ab_rate, 1e-3, f"{metric_key}:1t_speedup")
        ledger.approx(float(cmp_d["ours_1t_vs_aburan28_w16_eff_ratio"]), o1_eff / ab_eff, 2e-3, f"{metric_key}:1t_eff_ratio")
        ledger.approx(float(cmp_d["ours_2t_vs_aburan28_w16_speedup"]), o2_rate / ab_rate, 1e-3, f"{metric_key}:2t_speedup")
        ledger.approx(float(cmp_d["ours_2t_vs_aburan28_w16_eff_ratio"]), o2_eff / ab_eff, 2e-3, f"{metric_key}:2t_eff_ratio")
        ab_ss_eff = (ab_rate * 1000.0) / ab_ss_pwr
        o1_ss_eff = (o1_rate * 1000.0) / o1_ss_pwr
        o2_ss_eff = (o2_rate * 1000.0) / o2_ss_pwr
        o1_ss_ratio = o1_ss_eff / ab_ss_eff
        o2_ss_ratio = o2_ss_eff / ab_ss_eff
    else:
        ss = d["summary_stats"]
        ab_med = float(ss["aburan28_w16_gsteps"]["median"])
        o1_med = float(ss["ours_1t_solinas_gits"]["median"])
        o2_med = float(ss["ours_2t_solinas_gits"]["median"])
        ledger.approx(float(cmp_d["ours_1t_vs_aburan28_w16_speedup"]), o1_med / ab_med, 2e-3, f"{metric_key}:1t_med_speedup")
        ledger.approx(float(cmp_d["ours_2t_vs_aburan28_w16_speedup"]), o2_med / ab_med, 2e-3, f"{metric_key}:2t_med_speedup")
        if "nvml_methodology" in d:
            ab_ss_pwr = float(ss["aburan28_w16_power_w"]["median"])
            o1_ss_pwr = float(ss["ours_1t_solinas_power_w"]["median"])
            o2_ss_pwr = float(ss["ours_2t_solinas_power_w"]["median"])
            ab_ss_eff = float(ss["aburan28_w16_eff_msteps_per_w"]["median"])
            o1_ss_eff = float(ss["ours_1t_solinas_eff_mits_per_w"]["median"])
            o2_ss_eff = float(ss["ours_2t_solinas_eff_mits_per_w"]["median"])
            o1_ss_ratio = float(cmp_d["ours_1t_vs_aburan28_w16_eff_ratio"])
            o2_ss_ratio = float(cmp_d["ours_2t_vs_aburan28_w16_eff_ratio"])
            ledger.approx(o1_ss_ratio, o1_ss_eff / ab_ss_eff, 2e-3, f"{metric_key}:1t_steady_eff_ratio")
            ledger.approx(o2_ss_ratio, o2_ss_eff / ab_ss_eff, 2e-3, f"{metric_key}:2t_steady_eff_ratio")
        else:
            ab_ss_eff = (ab_med * 1000.0) / ab_ss_pwr
            o1_ss_eff = (o1_med * 1000.0) / o1_ss_pwr
            o2_ss_eff = (o2_med * 1000.0) / o2_ss_pwr
            o1_ss_ratio = o1_ss_eff / ab_ss_eff
            o2_ss_ratio = o2_ss_eff / ab_ss_eff

    metrics[metric_key] = {
        "aburan_gsteps_per_s": ab_rate,
        "aburan_eff_msteps_per_w": ab_eff,
        "aburan_power_w": float(ab_p384["nvml_window"]["mean_power_w"]),
        "aburan_steady_power_w": round(ab_ss_pwr, 2),
        "aburan_steady_eff_msteps_per_w": round(ab_ss_eff, 4),
        "aburan_clock_mhz": float(ab_p384["nvml_window"]["mean_sm_clock_mhz"]),
        "aburan_regs": int(ab_ptx["regs_per_thread"]),
        "aburan_stack_bytes": int(ab_ptx["stack_frame_bytes"]),
        "ours_1t_gits": round(o1_rate, 6),
        "ours_1t_median_gits": round(float(d["summary_stats"]["ours_1t_solinas_gits"]["median"]) if "summary_stats" in d else o1_rate, 6),
        "ours_1t_power_w": float(o1["mean_power_w"]),
        "ours_1t_steady_power_w": round(o1_ss_pwr, 2),
        "ours_1t_clock_mhz": float(o1["mean_sm_clock_mhz"]),
        "ours_1t_eff_mits_per_w": round(o1_eff, 4),
        "ours_1t_steady_eff_mits_per_w": round(o1_ss_eff, 4),
        "ours_1t_speedup": float(cmp_d["ours_1t_vs_aburan28_w16_speedup"]),
        "ours_1t_eff_ratio": float(cmp_d["ours_1t_vs_aburan28_w16_eff_ratio"]),
        "ours_1t_steady_eff_ratio": round(o1_ss_ratio, 4),
        "ours_2t_gits": round(o2_rate, 6),
        "ours_2t_median_gits": round(float(d["summary_stats"]["ours_2t_solinas_gits"]["median"]) if "summary_stats" in d else o2_rate, 6),
        "ours_2t_power_w": float(o2["mean_power_w"]),
        "ours_2t_steady_power_w": round(o2_ss_pwr, 2),
        "ours_2t_clock_mhz": float(o2["mean_sm_clock_mhz"]),
        "ours_2t_eff_mits_per_w": round(o2_eff, 4),
        "ours_2t_steady_eff_mits_per_w": round(o2_ss_eff, 4),
        "ours_2t_speedup": float(cmp_d["ours_2t_vs_aburan28_w16_speedup"]),
        "ours_2t_eff_ratio": float(cmp_d["ours_2t_vs_aburan28_w16_eff_ratio"]),
        "ours_2t_steady_eff_ratio": round(o2_ss_ratio, 4),
    }
    return d


def verify_phase2_kangaroo(
    ledger: CheckLedger,
    metrics: dict[str, Any],
    json_path: Path,
    metric_key: str,
) -> dict[str, Any] | None:
    d = load_json(json_path, ledger, metric_key)
    if d is None:
        return None
    groups = d.get("groups", [])
    expected_counts = {
        "nist_p384_56bit": (56, 50),
        "nist_p384_64bit": (64, 5),
        "ed448_56bit": (56, 50),
        "ed448_64bit": (64, 5),
        "bls12_381_56bit": (56, 50),
        "bls12_381_64bit": (64, 5),
    }
    if metric_key == "phase2_kangaroo_rtx5090":
        ledger.check(len(groups) == 4, f"{metric_key}:4_groups", f"got={len(groups)}")
    elif metric_key == "phase2_kangaroo_rtx5090_ext56":
        ledger.check(len(groups) == 2, f"{metric_key}:2_groups", f"got={len(groups)}")
    elif metric_key == "phase3_kangaroo_holdout64_maxq":
        ledger.check(len(groups) == 3, f"{metric_key}:3_groups_holdout64", f"got={len(groups)}")
        ledger.check(int(d.get("seed_offset", 0)) == 100000, f"{metric_key}:seed_offset_100000")
    else:
        ledger.check(len(groups) in (4, 6), f"{metric_key}:4_or_6_groups", f"got={len(groups)}")

    total_solved = 0
    total_trials = 0
    total_ovf = 0
    grp_out: dict[str, dict[str, Any]] = {}

    for g in groups:
        gid = g["group_id"]
        exp_bits, exp_n = expected_counts.get(gid, (-1, -1))
        trials = g.get("trials", [])
        ledger.check(int(g.get("range_bits", -1)) == exp_bits, f"{metric_key}:{gid}:range_bits")
        ledger.check(len(trials) == exp_n, f"{metric_key}:{gid}:trial_count", f"got={len(trials)} exp={exp_n}")
        ledger.check(int(g.get("solved_count", -1)) == exp_n, f"{metric_key}:{gid}:solved_count")
        ledger.check(int(g.get("total_dp_overflow", -1)) == 0, f"{metric_key}:{gid}:zero_dp_overflow")

        ops_list: list[float] = []
        wall_sum = 0.0
        for tr in trials:
            ledger.check(tr.get("solved") is True, f"{metric_key}:{gid}[{tr.get('trial_idx')}]:solved")
            ledger.check(int(tr.get("dp_overflow", -1)) == 0, f"{metric_key}:{gid}[{tr.get('trial_idx')}]:zero_ovf")
            ops_list.append(float(tr["ops"]))
            wall_sum += float(tr["wall_s"])
            total_ovf += int(tr["dp_overflow"])

        mean_ops = statistics.mean(ops_list) if ops_list else 0.0
        two_sqrt_w = 2.0 * (2.0 ** (exp_bits / 2.0))
        ratio = mean_ops / two_sqrt_w if two_sqrt_w > 0 else 0.0
        ledger.approx(float(g["mean_ops"]), mean_ops, 2.0, f"{metric_key}:{gid}:mean_ops")
        ledger.approx(float(g["ratio_to_2sqrtW"]), ratio, 1e-3, f"{metric_key}:{gid}:ratio_2sqrtW")

        c_vals = [op / two_sqrt_w for op in ops_list]
        total_solved += int(g["solved_count"])
        total_trials += len(trials)
        grp_out[gid] = {
            "curve": g["curve"],
            "engine": g["engine"],
            "range_bits": exp_bits,
            "n_walkers": int(g["n_walkers"]),
            "dp_bits": int(g["dp_bits"]),
            "solved": int(g["solved_count"]),
            "total": len(trials),
            "mean_ops": round(mean_ops, 1),
            "ratio_to_2sqrtW": round(ratio, 4),
            "median_c": round(statistics.median(c_vals), 4),
            "total_wall_s": round(wall_sum, 3),
        }

    if metric_key == "phase2_kangaroo_rtx5090":
        ledger.check(total_solved == 65 and total_trials == 65, f"{metric_key}:65_of_65_solved")
    elif metric_key == "phase2_kangaroo_rtx5090_ext56":
        ledger.check(total_solved == 100 and total_trials == 100, f"{metric_key}:100_of_100_solved")
    elif metric_key == "phase3_kangaroo_holdout64_maxq":
        ledger.check(total_solved == 15 and total_trials == 15, f"{metric_key}:15_of_15_holdout_solved")
    else:
        ledger.check(
            total_solved == total_trials and total_solved in (65, 165),
            f"{metric_key}:all_solved_65_or_165",
            f"solved={total_solved} total={total_trials}",
        )
    ledger.check(total_ovf == 0, f"{metric_key}:global_zero_dp_overflow")
    metrics[metric_key] = {
        "total_solved": total_solved,
        "total_trials": total_trials,
        "total_dp_overflow": total_ovf,
        "groups": grp_out,
    }
    return d


def verify_phase2_ed448_k256_recheck(
    ledger: CheckLedger,
    metrics: dict[str, Any],
    json_path: Path,
    metric_key: str,
) -> dict[str, Any] | None:
    d = load_json(json_path, ledger, metric_key)
    if d is None:
        return None
    inv = d.get("invariants", {})
    ledger.check(inv.get("len2_and_len3_zero_passed") is True, f"{metric_key}:len2_len3_zero")
    ledger.check(int(inv.get("total_len2", -1)) == 0, f"{metric_key}:total_len2_zero")
    ledger.check(int(inv.get("total_len3", -1)) == 0, f"{metric_key}:total_len3_zero")
    ledger.check(int(inv.get("total_suspect_overflow", -1)) == 0, f"{metric_key}:zero_ovf")

    runs = d.get("runs", [])
    ledger.check(len(runs) == 3, f"{metric_key}:3_seeds", f"got={len(runs)}")
    tot_ops = 0
    tot_len4 = 0
    tot_exp_fk = 0.0
    chi2_fk = 0.0
    for r in runs:
        k = float(r["K"])
        ops = float(r["total_ops"])
        ledger.check(int(k) == 256, f"{metric_key}:seed{r.get('cycle_seed')}:K256")
        ledger.check(
            int(r["len2"]) == 0 and int(r["len3"]) == 0 and int(r["suspect_overflow"]) == 0,
            f"{metric_key}:seed{r.get('cycle_seed')}:inv",
        )
        exp_fk = ops * (k + 1.0) / (4.0 * k * k * k)
        ledger.approx(float(r["expected_len4_finite_k"]), exp_fk, 1e-2, f"{metric_key}:seed{r.get('cycle_seed')}:exp_fk")
        tot_ops += int(r["total_ops"])
        tot_len4 += int(r["len4"])
        tot_exp_fk += exp_fk
        chi2_fk += ((float(r["len4"]) - exp_fk) ** 2) / exp_fk

    ps = d.get("pooled_summary", {})
    ledger.check(int(ps.get("total_ops", -1)) == tot_ops, f"{metric_key}:pooled_ops")
    ledger.check(int(ps.get("total_len4", -1)) == tot_len4, f"{metric_key}:pooled_len4")
    ledger.approx(float(ps.get("total_expected_len4_finite_k", 0.0)), tot_exp_fk, 2e-2, f"{metric_key}:pooled_exp_fk")
    ledger.approx(float(ps.get("chi2_df_n_finite_k", 0.0)), chi2_fk, 1e-3, f"{metric_key}:chi2_fk")
    ledger.check(float(ps.get("chi2_p_finite_k", 0.0)) > 0.05, f"{metric_key}:chi2_p_clean")

    metrics[metric_key] = {
        "num_seeds": len(runs),
        "total_ops": tot_ops,
        "total_len4": tot_len4,
        "pooled_poisson_p_finite_k": round(float(ps["pooled_poisson_p_finite_k"]), 6),
        "chi2_df_n_finite_k": round(chi2_fk, 4),
        "chi2_p_finite_k": round(float(ps["chi2_p_finite_k"]), 6),
    }
    return d


# ---------------------------------------------------------------------------
# Additional Phase 2 JSON Verifiers (CPU Baseline, Primality/CM, Security Bounds)
# ---------------------------------------------------------------------------

def verify_cpu_baseline(
    ledger: CheckLedger,
    metrics: dict[str, Any],
    json_path: Path,
    metric_key: str,
) -> dict[str, Any] | None:
    d = load_json(json_path, ledger, metric_key)
    if d is None:
        return None
    cpu = d.get("cpu", {})
    st = d.get("self_test", {})
    ledger.check(cpu.get("compiled_with_bmi2_adx") is True, f"{metric_key}:bmi2_adx_enabled")
    ledger.check(st.get("all_passed") is True, f"{metric_key}:self_test_passed")
    ledger.check(int(st.get("total_mismatches", -1)) == 0, f"{metric_key}:self_test_zero_mismatches")

    peak_threads = int(d.get("peak_threads", 0))
    ledger.check(peak_threads > 0, f"{metric_key}:peak_threads_positive")
    ts = d.get("thread_scaling", [])
    peak_entries = {e["id"]: e for e in ts if int(e.get("threads", 0)) == peak_threads}
    one_t_entries = {e["id"]: e for e in ts if int(e.get("threads", 0)) == 1}

    walk_ids = ("p384_solinas_walk_rho", "ed448_karatsuba_walk_rho", "bls381_cios_walk_rho")
    walk_medians: dict[str, float] = {}
    for wid in walk_ids:
        entry = peak_entries.get(wid)
        ledger.check(entry is not None, f"{metric_key}:peak:{wid}:present")
        if entry is None:
            continue
        trials = entry.get("trials", [])
        ledger.check(len(trials) == 12, f"{metric_key}:peak:{wid}:12_trials", f"got={len(trials)}")
        rates = [float(t["rate"]) for t in trials]
        ledger.approx(float(entry["median"]), statistics.median(rates), 1e-3, f"{metric_key}:peak:{wid}:median")
        ledger.approx(float(entry["mean"]), statistics.mean(rates), 1e-3, f"{metric_key}:peak:{wid}:mean")
        walk_medians[wid] = round(float(entry["median"]), 4)

    one_t_p384 = one_t_entries.get("p384_solinas_walk_rho")
    if one_t_p384 is not None:
        ledger.check(float(one_t_p384["median"]) > 0.0, f"{metric_key}:1t:p384_positive")

    comps = d.get("paired_comparisons", [])
    comp_map: dict[str, dict[str, Any]] = {}
    for c in comps:
        cname = c["name"]
        p_e = peak_entries.get(c["proposal"])
        c_e = peak_entries.get(c["control"])
        if p_e and c_e:
            p_vec = [float(t["rate"]) for t in p_e["trials"]]
            c_vec = [float(t["rate"]) for t in c_e["trials"]]
            if len(p_vec) == 12 and len(c_vec) == 12:
                exp_wins = sum(1 for a, b in zip(p_vec, c_vec) if a > b)
                exp_p = exact_two_sided_sign_p(exp_wins, 12)
                ledger.check(int(c["sign_test_S"]) == exp_wins, f"{metric_key}:comp:{cname}:sign_S")
                ledger.approx(float(c["sign_test_p_two_sided"]), exp_p, 1e-5, f"{metric_key}:comp:{cname}:sign_p")
                comp_map[cname] = {
                    "median_delta_pct": round(float(c["median_delta_pct"]), 4),
                    "sign_test_S": int(c["sign_test_S"]),
                    "sign_test_p_two_sided": round(float(c["sign_test_p_two_sided"]), 6),
                }

    metrics[metric_key] = {
        "model_name": str(cpu.get("model_name", "")),
        "physical_cores": int(cpu.get("physical_cores", 0)),
        "logical_cpus": int(cpu.get("logical_cpus", 0)),
        "peak_threads": peak_threads,
        "walk_medians_mits": walk_medians,
        "p384_1t_median_mits": round(float(one_t_p384["median"]), 4) if one_t_p384 else 0.0,
        "paired_comparisons": comp_map,
    }
    return d


def verify_phase2_primality_cm(
    ledger: CheckLedger, metrics: dict[str, Any], results_dir: Path
) -> dict[str, Any] | None:
    d = load_json(results_dir / "phase2_primality_cm_certs.json", ledger, "phase2_primality_cm")
    if d is None:
        return None
    s = d.get("summary", {})
    ledger.check(int(s.get("core_curve_primes_total", 0)) == 8, "phase2_primality_cm:8_core_primes")
    ledger.check(int(s.get("core_curve_primes_formal_proved", 0)) == 8, "phase2_primality_cm:8_formal_proved")
    ledger.check(int(s.get("core_curve_primes_mr50_remaining", -1)) == 0, "phase2_primality_cm:0_mr50_remaining")
    ledger.check(int(s.get("core_ecpp_certs", 0)) == 6, "phase2_primality_cm:6_core_ecpp")
    ledger.check(int(s.get("core_n_plus_minus_1_certs", 0)) == 2, "phase2_primality_cm:2_n_pm_1")
    ledger.check(int(s.get("cm_factor_ecpp_certs", 0)) == 3, "phase2_primality_cm:3_cm_factor_ecpp")
    ledger.check(int(s.get("total_formal_primality_certs", 0)) == 11, "phase2_primality_cm:11_total_certs")
    ledger.check(int(s.get("cm_discriminants_exact_proved", 0)) == 3, "phase2_primality_cm:3_cm_discriminants")

    core = d.get("core_curve_primes", {})
    cm_fac = d.get("cm_factor_ecpp_certs", {})
    core_steps = sum(
        len(v.get("steps", [])) for v in core.values() if v.get("method") == "atkin_morain_ecpp"
    )
    cm_steps = sum(
        len(v.get("steps", [])) for v in cm_fac.values() if v.get("method") == "atkin_morain_ecpp"
    )
    ledger.check(core_steps == int(s.get("total_ecpp_steps_core", -1)), "phase2_primality_cm:core_ecpp_steps_sum")
    ledger.check(cm_steps == int(s.get("total_ecpp_steps_cm_factors", -1)), "phase2_primality_cm:cm_ecpp_steps_sum")
    ledger.check(
        core_steps + cm_steps == int(s.get("total_ecpp_steps_all", -1)) == 111,
        "phase2_primality_cm:111_total_ecpp_steps",
    )

    cms = d.get("cm_discriminants", {})
    p384_cm = cms.get("nist_p384", {})
    ed_cm = cms.get("ed448_goldilocks", {})
    bls_cm = cms.get("bls12_381_g1", {})
    ledger.check(
        int(p384_cm.get("fundamental_cm_discriminant_abs_bits", 0)) == 386
        and p384_cm.get("conductor_f_hex") == "0x1"
        and p384_cm.get("automorphism_group") == "Z/2"
        and p384_cm.get("fundamental_discriminant_exact_proved") is True,
        "phase2_primality_cm:p384_386b_f1_z2",
    )
    ledger.check(
        int(ed_cm.get("fundamental_cm_discriminant_abs_bits", 0)) == 448
        and ed_cm.get("conductor_f_hex") == "0x2"
        and ed_cm.get("automorphism_group") == "Z/2"
        and ed_cm.get("fundamental_discriminant_exact_proved") is True,
        "phase2_primality_cm:ed448_448b_f2_z2",
    )
    ledger.check(
        bls_cm.get("fundamental_cm_discriminant_hex") == "-0x3"
        and bls_cm.get("automorphism_group") == "Z/6"
        and bls_cm.get("fundamental_discriminant_exact_proved") is True,
        "phase2_primality_cm:bls381_minus3_z6",
    )

    metrics["phase2_primality_cm_certs"] = {
        "total_formal_primality_certs": int(s["total_formal_primality_certs"]),
        "core_curve_primes_formal_proved": int(s["core_curve_primes_formal_proved"]),
        "core_curve_primes_mr50_remaining": int(s["core_curve_primes_mr50_remaining"]),
        "total_ecpp_steps_all": int(s["total_ecpp_steps_all"]),
        "p384_cm_bits": int(p384_cm["fundamental_cm_discriminant_abs_bits"]),
        "ed448_cm_bits": int(ed_cm["fundamental_cm_discriminant_abs_bits"]),
        "bls381_cm_hex": str(bls_cm["fundamental_cm_discriminant_hex"]),
    }
    return d


def verify_phase2_security_bounds(
    ledger: CheckLedger, metrics: dict[str, Any], results_dir: Path
) -> dict[str, Any] | None:
    d = load_json(results_dir / "phase2_security_bounds.json", ledger, "phase2_security_bounds")
    if d is None:
        return None
    hw = d.get("hardware_profiles", {})
    lap = hw.get("rtx_5090_laptop_82sm_33w", {})
    rho = lap.get("full_ecdlp_pollard_rho", {})
    margin = lap.get("security_margin_contrast", {})
    kang = lap.get("partial_key_leak_kangaroo", {})
    cal = d.get("measured_baselines", {}).get("rtx_5090_laptop_kangaroo_calibration", {})

    ledger.approx(float(rho["nist_p384"]["expected_ops_log2"]), 191.8257, 1e-3, "phase2_security:p384_rho_log2")
    ledger.approx(float(rho["ed448"]["expected_ops_log2"]), 222.8257, 1e-3, "phase2_security:ed448_rho_log2")
    ledger.approx(float(rho["bls12_381"]["expected_ops_log2"]), 126.4618, 1e-3, "phase2_security:bls381_rho_log2")
    ledger.approx(float(margin["bls12_381_vs_p256_delta_bits"]), -1.3639, 1e-3, "phase2_security:bls_vs_p256_delta")
    ledger.approx(float(margin["p384_over_bls12_381_delta_bits"]), 65.3639, 1e-3, "phase2_security:p384_vs_bls_delta")
    ledger.approx(float(margin["ed448_over_bls12_381_delta_bits"]), 96.3639, 1e-3, "phase2_security:ed448_vs_bls_delta")
    ledger.approx(float(cal["c_emp_n50_p384_56bit"]), 1.036011, 1e-4, "phase2_security:c_emp_n50")

    # Cross-check walk champion rates in security bounds against phase2_walks_rtx5090_laptop
    w_lap = metrics.get("phase2_walks_rtx5090_laptop", {}).get("variants", {})
    for cid, eng_id in (
        ("nist_p384", "p384_1t_solinas"),
        ("ed448", "ed448_1t_karatsuba"),
        ("bls12_381", "bls381_1t_cios_w4_z6"),
    ):
        if eng_id in w_lap:
            ledger.approx(
                float(rho[cid]["rate_gits"]),
                float(w_lap[eng_id]["median_gits"]),
                1e-5,
                f"phase2_security:cross_walk_rate:{cid}",
            )
            ledger.approx(
                float(rho[cid]["power_w"]),
                float(w_lap[eng_id]["median_power_w"]),
                0.05,
                f"phase2_security:cross_walk_power:{cid}",
            )
        tr = kang.get(cid, {}).get("adversary_tier_reach", {})
        for tid in ("single_gpu_1d", "rig_8gpu_1w", "cluster_1000gpu_1m", "state_100000gpu_1y"):
            bmax = float(tr.get(tid, {}).get("empirical_64b_calibrated", {}).get("max_breakable_unknown_bits", 0.0))
            ledger.check(50.0 < bmax < 200.0, f"phase2_security:tier_reach_sane:{cid}:{tid}")

    metrics["phase2_security_bounds"] = {
        "p384_rho_log2": float(rho["nist_p384"]["expected_ops_log2"]),
        "ed448_rho_log2": float(rho["ed448"]["expected_ops_log2"]),
        "bls381_rho_log2": float(rho["bls12_381"]["expected_ops_log2"]),
        "bls_vs_p256_delta_bits": float(margin["bls12_381_vs_p256_delta_bits"]),
        "c_emp_n50": float(cal["c_emp_n50_p384_56bit"]),
    }
    return d


# ---------------------------------------------------------------------------
# Exhaustive Read-Only LaTeX Cross-Verification (--check-tex)
# ---------------------------------------------------------------------------

def _strip_tex_cell(cell: str) -> str:
    """Strip common LaTeX formatting macros from a table cell for clean numeric parsing."""
    s = cell.strip()
    s = re.sub(r"\\(?:textbf|emph|code|texttt|textsf|mathrm|mathbf)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:textbf|emph|code|texttt|textsf|mathrm|mathbf)\{([^{}]*)\}", r"\1", s)
    s = s.replace("{,}", ",").replace("\\,", "").replace("~", " ").replace("$", "")
    s = s.replace("\\%", "%").replace("\\times", "x").replace("\\star", "")
    s = s.replace("^\\dagger", "").replace("\\dagger", "")
    return " ".join(s.split())


def _extract_table_block(tex_text: str, label: str) -> str:
    needle = f"\\label{{{label}}}"
    for m in re.finditer(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", tex_text, re.DOTALL):
        blk = m.group(0)
        if needle in blk:
            return blk
    return ""


def _fmt_half_up(val: float, decimals: int) -> str:
    q = Decimal("1") if decimals == 0 else Decimal("1." + "0" * decimals)
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def _round_candidates(val: float, decimals: int) -> tuple[str, ...]:
    a = f"{val:.{decimals}f}"
    b = _fmt_half_up(val, decimals)
    return (a,) if a == b else (a, b)


def _find_table_row(table_block: str, predicate_substrings: tuple[str, ...]) -> list[str] | None:
    for raw_line in table_block.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%") or line.startswith("\\caption") or line.startswith("\\multicolumn"):
            continue
        if not re.search(r"(?<!\\)&", line):
            continue
        if all(sub in line for sub in predicate_substrings):
            row_body = line.split("\\\\")[0]
            return [_strip_tex_cell(c) for c in re.split(r"(?<!\\)&", row_body)]
    return None


def _parse_int(tok: str) -> int | None:
    m = re.search(r"-?\d[\d,]*", tok)
    if not m:
        return None
    return int(m.group(0).replace(",", ""))


def _parse_float(tok: str) -> float | None:
    m = re.search(r"[+-]?\d+(?:,\d+)*(?:\.\d+)?", tok)
    if not m:
        return None
    return float(m.group(0).replace(",", ""))


def _parse_all_floats(tok: str) -> list[float]:
    return [float(x.replace(",", "")) for x in re.findall(r"[+-]?\d+(?:,\d+)*(?:\.\d+)?", tok)]


def _check_tokens_in_text(
    ledger: CheckLedger, text: str, label: str, candidates: tuple[str, ...], scope_name: str
) -> None:
    matched = any(tok in text for tok in candidates)
    ledger.check(
        matched,
        f"tex:{label}",
        f"expected one of {candidates} in {scope_name}",
    )


def check_tex_anchors(
    ledger: CheckLedger,
    metrics: dict[str, Any],
    paper_dir: Path,
    raw_ctx: dict[str, Any],
) -> int:
    """Exhaustive read-only numeric cross-verification across all manuscript .tex files."""
    tex_files = sorted(
        list((paper_dir / "sections").glob("*.tex")) + list((paper_dir / "tables").glob("*.tex"))
    )
    if not tex_files:
        print(f"[CHECK-TEX] No .tex files found under {paper_dir}/sections or {paper_dir}/tables (skipping).")
        return 0

    by_name: dict[str, str] = {p.name: p.read_text(encoding="utf-8", errors="replace") for p in tex_files}
    corpus = "\n".join(by_name.values())
    start_checks = ledger.total

    # 0. Explicit `% METRIC_CHECK:<dotted.path>=<expected>` annotations (backward compatible)
    tag_re = re.compile(r"%\s*METRIC_CHECK:([A-Za-z0-9_.-]+)=([0-9.+\-]+)")
    tag_hits = 0
    for m in tag_re.finditer(corpus):
        tag_hits += 1
        path_key, exp_str = m.group(1), m.group(2)
        cur: Any = metrics
        ok_lookup = True
        for seg in path_key.split("."):
            if isinstance(cur, dict) and seg in cur:
                cur = cur[seg]
            else:
                ok_lookup = False
                break
        ledger.check(ok_lookup, f"tex_anchor:{path_key}:exists")
        if ok_lookup:
            try:
                ledger.approx(float(cur), float(exp_str), max(1e-3, 0.005 * abs(float(exp_str))), f"tex_anchor:{path_key}")
            except (TypeError, ValueError):
                ledger.check(str(cur) == exp_str, f"tex_anchor:{path_key}:str")

    sec01 = by_name.get("01_intro.tex", "")
    sec02 = by_name.get("02_background_regwall.tex", "")
    sec03 = by_name.get("03_field_arithmetic.tex", "")
    sec04 = by_name.get("04_subwarp_architecture.tex", "")
    sec05 = by_name.get("05_cycles_kangaroo.tex", "")
    sec06 = by_name.get("06_evaluation.tex", "")
    sec07 = by_name.get("07_security.tex", "")
    sec08 = by_name.get("08_conclusion.tex", "")
    app_b = by_name.get("app_b_tables.tex", "")
    app_c = by_name.get("app_c_primality.tex", "")
    app_d = by_name.get("app_d_kangaroo.tex", "")

    # -----------------------------------------------------------------------
    # 1. TABLE I & Appendix C: Curves, 11/11 Formal Primality, Exact CM, Phase 0
    # -----------------------------------------------------------------------
    p0_checks = int(metrics.get("phase0", {}).get("runtime_checks_executed", 352346))
    cm_m = metrics.get("phase2_primality_cm_certs", {})
    _check_tokens_in_text(ledger, sec02, "tab1:phase0_352346_checks", (f"{p0_checks:,}", "352{,}346"), "02_background_regwall.tex")
    _check_tokens_in_text(ledger, sec02, "tab1:11_11_formal_certs", (f"{cm_m.get('total_formal_primality_certs', 11)}/11",), "02_background_regwall.tex")
    _check_tokens_in_text(ledger, sec02, "tab1:8_8_core_primes", ("8/8",), "02_background_regwall.tex")
    _check_tokens_in_text(ledger, sec02, "tab1:77262_cert_checks", ("77{,}262", "77,262"), "02_background_regwall.tex")
    _check_tokens_in_text(ledger, sec02, "tab1:111_ecpp_steps", (str(cm_m.get("total_ecpp_steps_all", 111)),), "02_background_regwall.tex")
    _check_tokens_in_text(ledger, sec02, "tab1:p384_cm_386b", (f"{cm_m.get('p384_cm_bits', 386)}~b", "386~bits"), "02_background_regwall.tex")
    _check_tokens_in_text(ledger, sec02, "tab1:ed448_cm_448b", (f"{cm_m.get('ed448_cm_bits', 448)}~b", "448~bits"), "02_background_regwall.tex")
    _check_tokens_in_text(ledger, sec02, "tab1:bls381_cm_minus3", ("D_{\\mathrm{CM}}=-3", "D_{\\mathrm{CM}} = -3"), "02_background_regwall.tex")
    _check_tokens_in_text(ledger, sec02, "tab1:fermat_383S_14M", ("383S+14M",), "02_background_regwall.tex")
    _check_tokens_in_text(ledger, sec02, "tab1:fermat_447S_13M", ("447S+13M",), "02_background_regwall.tex")
    _check_tokens_in_text(ledger, sec02, "tab1:fermat_378S_85M", ("378S+85M",), "02_background_regwall.tex")
    _check_tokens_in_text(ledger, sec02, "tab1:fermat_378S_82M", ("378S+82M",), "02_background_regwall.tex")
    _check_tokens_in_text(ledger, app_c, "app_c:77262_checks", ("77,262/77,262", "77{,}262"), "app_c_primality.tex")
    _check_tokens_in_text(ledger, app_c, "app_c:111_ecpp_steps", ("111",), "app_c_primality.tex")

    certs_raw = raw_ctx.get("primality_cm")
    if certs_raw and app_c:
        tab_certs = _extract_table_block(app_c, "tab:app_certs")
        for pname, pinfo in list(certs_raw.get("core_curve_primes", {}).items()) + list(certs_raw.get("cm_factor_ecpp_certs", {}).items()):
            tex_pname = pname.replace("_", "\\_")
            row = _find_table_row(tab_certs, (tex_pname,))
            ledger.check(row is not None and len(row) >= 4, f"tex:app_c:{pname}:row_present")
            if row and len(row) >= 4:
                ledger.check(_parse_int(row[2]) == int(pinfo["bits"]), f"tex:app_c:{pname}:bits", f"got={row[2]} exp={pinfo['bits']}")
                if pinfo.get("method") == "atkin_morain_ecpp":
                    ledger.check(
                        _parse_int(row[3]) == len(pinfo["steps"]),
                        f"tex:app_c:{pname}:ecpp_steps",
                        f"got={row[3]} exp={len(pinfo['steps'])}",
                    )

    # -----------------------------------------------------------------------
    # 2. TABLE II (04_subwarp_architecture.tex): All 13 Walk Kernels + aburan28
    # -----------------------------------------------------------------------
    audit_idx = raw_ctx.get("audit_idx", {})
    tab2 = _extract_table_block(sec04, "tab:ptxas")
    ledger.check(bool(tab2), "tex:tab2:present")
    tab2_map = [
        ("P384Solinas1T_b512_k2_c1_stage_a_prod_dp_rho_z2",  ("P-384", "1T-P4", "Solinas")),
        ("P384Mont1281T_b256_k2_c1_stage_a_prod_dp_rho_z2",  ("P-384", "1T-P4", "Mont128")),
        ("P384Cios1T_b256_k2_c1_stage_a_prod_dp_rho_z2",     ("P-384", "1T-P4", "CIOS")),
        ("P384Solinas2T_b512_k2_c1_stage_a_prod_dp_rho_z2",  ("P-384", "P5-2T", "Solinas")),
        ("P384Mont1282T_b512_k2_c1_stage_a_prod_dp_rho_z2",  ("P-384", "P5-2T", "Mont128")),
        ("Ed448Kar1T_b256_k2_c1_stage_a_prod_dp_rho_z2",     ("Ed448", "1T-P4", "Karatsuba", "b256")),
        ("Ed448Kar1T_b512_k2_c1_stage_a_prod_dp_rho_z2",     ("Ed448", "1T-P4", "Karatsuba", "b512")),
        ("Ed448Mont2241T_b256_k2_c1_stage_a_prod_dp_rho_z2", ("Ed448", "1T-P4", "Mont224")),
        ("Ed448Kar2T_b512_k2_c1_stage_a_prod_dp_rho_z2",     ("Ed448", "P5-2T", "Karatsuba")),
        ("Ed448Mont2242T_b512_k2_c1_stage_a_prod_dp_rho_z2", ("Ed448", "P5-2T", "Mont224")),
        ("Bls381Cios1T_b256_k2_c1_stage_a_prod_dp_rho_z6",   ("BLS12-381", "1T-P4", "CIOS", "b256")),
        ("Bls381Cios1T_b512_k2_c1_stage_a_prod_dp_rho_z6",   ("BLS12-381", "1T-P4", "CIOS", "b512")),
        ("Bls381Cios2T_b512_k2_c1_stage_a_prod_dp_rho_z6",   ("BLS12-381", "P5-2T", "CIOS")),
    ]
    for kid, keys in tab2_map:
        row = _find_table_row(tab2, keys)
        entry = audit_idx.get(kid)
        ledger.check(row is not None and entry is not None and len(row) >= 9, f"tex:tab2:{kid}:row_found")
        if row and entry and len(row) >= 9:
            archs = entry["archs"]
            exp_regs = [int(archs[a]["ptxas"]["regs"]) for a in ("sm_86", "sm_89", "sm_120")]
            exp_stks = [int(archs[a]["ptxas"]["stack_bytes"]) for a in ("sm_86", "sm_89", "sm_120")]
            s120 = archs["sm_120"]["sass"]
            got_regs = [int(x) for x in re.findall(r"\d+", row[2])]
            got_stks = [int(x) for x in re.findall(r"\d+", row[3])]
            ledger.check(got_regs == exp_regs, f"tex:tab2:{kid}:regs_86_89_120", f"got={got_regs} exp={exp_regs}")
            ledger.check(got_stks == exp_stks, f"tex:tab2:{kid}:stack_86_89_120", f"got={got_stks} exp={exp_stks}")
            ledger.check(_parse_int(row[4]) == int(s120["total_sass"]), f"tex:tab2:{kid}:sass", f"got={row[4]} exp={s120['total_sass']}")
            ledger.check(_parse_int(row[5]) == int(s120["imad_mul"]), f"tex:tab2:{kid}:imad", f"got={row[5]} exp={s120['imad_mul']}")
            ledger.check(_parse_int(row[6]) == int(s120["iadd"]), f"tex:tab2:{kid}:iadd", f"got={row[6]} exp={s120['iadd']}")
            ledger.check(_parse_int(row[7]) == int(s120["shfl"]), f"tex:tab2:{kid}:shfl", f"got={row[7]} exp={s120['shfl']}")
            exp_ldl_stl = int(s120["ldl"]) + int(s120["stl"])
            ledger.check(_parse_int(row[8]) == exp_ldl_stl, f"tex:tab2:{kid}:ldl_stl", f"got={row[8]} exp={exp_ldl_stl}")

    buran_m = metrics.get("phase2_buran_p384_1to1_rtx5090", {})
    row_ab2 = _find_table_row(tab2, ("aburan28",))
    ledger.check(row_ab2 is not None and len(row_ab2) >= 4, "tex:tab2:aburan28:row_found")
    if row_ab2 and len(row_ab2) >= 4:
        ledger.check(_parse_int(row_ab2[2]) == int(buran_m.get("aburan_regs", 255)), "tex:tab2:aburan28:255_regs")
        ledger.check(_parse_int(row_ab2[3]) == int(buran_m.get("aburan_stack_bytes", 2592)), "tex:tab2:aburan28:2592_stack")
    _check_tokens_in_text(ledger, sec01, "sec01:aburan28_255_2592", ("255~registers/thread",), "01_intro.tex")
    _check_tokens_in_text(ledger, sec01, "sec01:aburan28_stack", ("2,592~B", "2{,}592"), "01_intro.tex")

    # -----------------------------------------------------------------------
    # 3. TABLE III (06_evaluation.tex) & Sec III Field Arithmetic Microbenchmarks
    # -----------------------------------------------------------------------
    p1_meds = metrics.get("phase1_fields_rtx5090_laptop", {}).get("medians", {})
    p1_comps = metrics.get("phase1_fields_rtx5090_laptop", {}).get("paired_comparisons", {})
    p1_idx = raw_ctx.get("p1_idx", {})
    tab3 = _extract_table_block(sec06, "tab:fields")
    ledger.check(bool(tab3), "tex:tab3:present")

    tab3_map: list[tuple[str, tuple[str, ...], str | None, str | None, str | None]] = [
        ("p384_1t_solinas",   ("P-384", "1T", "Solinas"),       "p384_1t_solinas_mul",   "p384_1t_solinas_sqr",   "p384_1t_solinas_inv"),
        ("p384_1t_mont128",   ("P-384", "1T", "Mont128"),       "p384_1t_mont128_mul",   "p384_1t_mont128_sqr",   "p384_1t_mont128_inv"),
        ("p384_2t_mont128",   ("P-384", "2T", "Mont128"),       "p384_2t_mont128_mul",   "p384_2t_mont128_sqr",   "p384_2t_mont128_inv"),
        ("p384_1t_cios",      ("P-384", "1T", "CIOS"),          "p384_1t_cios_mul",      "p384_1t_cios_sqr",      "p384_1t_cios_inv"),
        ("ed448_1t_kar",      ("Ed448", "1T", "Karatsuba"),     "ed448_1t_kar_mul",      "ed448_1t_kar_sqr",      "ed448_1t_kar_inv"),
        ("ed448_1t_solinas",  ("Ed448", "1T", "Solinas"),       "ed448_1t_solinas_mul",  "ed448_1t_solinas_sqr",  None),
        ("ed448_1t_mont224",  ("Ed448", "1T", "Mont224"),       "ed448_1t_mont224_mul",  "ed448_1t_mont224_sqr",  "ed448_1t_mont224_inv"),
        ("ed448_2t_kar",      ("Ed448", "2T", "Karatsuba"),     "ed448_2t_kar_mul",      "ed448_2t_kar_sqr",      "ed448_2t_kar_inv"),
        ("ed448_2t_mont224",  ("Ed448", "2T", "Mont224"),       "ed448_2t_mont224_mul",  "ed448_2t_mont224_sqr",  "ed448_2t_mont224_inv"),
        ("bls381_1t_w4",      ("BLS381", "1T", "w=4"),          "bls381_1t_cios_mul",    "bls381_1t_sos_sqr",     "bls381_1t_inv_w4"),
        ("bls381_1t_w5",      ("BLS381", "1T", "w=5"),          None,                    None,                    "bls381_1t_inv_w5"),
        ("bls381_2t_w4",      ("BLS381", "2T", "w=4"),          "bls381_2t_cios_mul",    "bls381_2t_sos_sqr",     "bls381_2t_inv_w4"),
    ]
    for tag, keys, k_mul, k_sqr, k_inv in tab3_map:
        row = _find_table_row(tab3, keys)
        ledger.check(row is not None and len(row) >= 6, f"tex:tab3:{tag}:row_found")
        if not row or len(row) < 6:
            continue
        if k_mul and k_mul in p1_meds:
            got_m = _parse_float(row[3])
            ledger.check(got_m is not None, f"tex:tab3:{tag}:mul_parsed")
            if got_m is not None:
                ledger.approx(got_m, float(p1_meds[k_mul]), 0.015, f"tex:tab3:{tag}:mul")
            p1_k = p1_idx.get(f"k_bench_{k_mul}")
            if p1_k:
                exp_imad = int(p1_k["archs"]["sm_120"]["sass"]["imad_mul"])
                ledger.check(_parse_int(row[2]) == exp_imad, f"tex:tab3:{tag}:imad_mul", f"got={row[2]} exp={exp_imad}")
        # Check sm_120 Regs (m/s/i) triple against phase1_ptxas_sass_audit.json
        reg_parts = [p.strip() for p in row[1].split("/")]
        if len(reg_parts) == 3:
            for r_idx, k_op in enumerate((k_mul, k_sqr, k_inv)):
                if k_op and f"k_bench_{k_op}" in p1_idx:
                    exp_reg = int(p1_idx[f"k_bench_{k_op}"]["archs"]["sm_120"]["ptxas"]["regs"])
                    ledger.check(
                        _parse_int(reg_parts[r_idx]) == exp_reg,
                        f"tex:tab3:{tag}:reg_{('m', 's', 'i')[r_idx]}",
                        f"got={reg_parts[r_idx]} exp={exp_reg}",
                    )
        if k_sqr and k_sqr in p1_meds:
            got_s = _parse_float(row[4])
            ledger.check(got_s is not None, f"tex:tab3:{tag}:sqr_parsed")
            if got_s is not None:
                ledger.approx(got_s, float(p1_meds[k_sqr]), 0.015, f"tex:tab3:{tag}:sqr")
        if k_inv and k_inv in p1_meds:
            got_i = _parse_float(row[5])
            ledger.check(got_i is not None, f"tex:tab3:{tag}:inv_parsed")
            if got_i is not None:
                ledger.approx(got_i, float(p1_meds[k_inv]), 0.015, f"tex:tab3:{tag}:inv")

    # Key Phase 1 paired comparisons in prose (Sec I, III, VI)
    w4_vs_w5 = float(p1_comps.get("bls381_inv_1t_w4_vs_1t_w5", {}).get("median_delta_pct", 19.4395))
    w4_vs_w5_2t = float(p1_comps.get("bls381_inv_2t_w4_vs_2t_w5", {}).get("median_delta_pct", 20.2352))
    ed_kar_mul = float(p1_comps.get("ed448_mul_1t_kar_vs_1t_mont224", {}).get("median_delta_pct", 35.0405))
    p384_mc_mul = float(p1_comps.get("p384_mul_1t_mont128_vs_cios", {}).get("median_delta_pct", 60.4449))
    p384_mc_sqr = float(p1_comps.get("p384_sqr_1t_mont128_vs_cios", {}).get("median_delta_pct", 157.5899))
    p384_mc_inv = float(p1_comps.get("p384_inv_1t_mont128_vs_cios", {}).get("median_delta_pct", 164.0718))
    _check_tokens_in_text(ledger, sec06, "sec06:bls_w4_vs_w5_19_44", (f"+{w4_vs_w5:.2f}\\%",), "06_evaluation.tex")
    _check_tokens_in_text(ledger, sec03, "sec03:bls_w4_vs_w5_19_44", (f"+{w4_vs_w5:.2f}\\%",), "03_field_arithmetic.tex")
    _check_tokens_in_text(ledger, sec06, "sec06:bls_2t_w4_vs_w5_20_24", (f"+{w4_vs_w5_2t:.2f}\\%",), "06_evaluation.tex")
    _check_tokens_in_text(ledger, sec06, "sec06:ed448_kar_mul_35_04", (f"+{ed_kar_mul:.2f}\\%",), "06_evaluation.tex")
    _check_tokens_in_text(ledger, sec06, "sec06:p384_mont128_vs_cios_mul", (f"+{p384_mc_mul:.2f}\\%",), "06_evaluation.tex")
    _check_tokens_in_text(ledger, sec06, "sec06:p384_mont128_vs_cios_sqr", (f"+{p384_mc_sqr:.2f}\\%",), "06_evaluation.tex")
    _check_tokens_in_text(ledger, sec06, "sec06:p384_mont128_vs_cios_inv", (f"+{p384_mc_inv:.2f}\\%",), "06_evaluation.tex")
    # P0-3 regression guard: verify exact (Solinas - Mont128) / Mont128 deltas in Phase 1 prose
    if all(k in p1_meds for k in ("p384_1t_solinas_mul", "p384_1t_mont128_mul", "p384_1t_solinas_sqr", "p384_1t_mont128_sqr", "p384_1t_solinas_inv", "p384_1t_mont128_inv")):
        d_sm_mul = 100.0 * (float(p1_meds["p384_1t_solinas_mul"]) - float(p1_meds["p384_1t_mont128_mul"])) / float(p1_meds["p384_1t_mont128_mul"])
        d_sm_sqr = 100.0 * (float(p1_meds["p384_1t_solinas_sqr"]) - float(p1_meds["p384_1t_mont128_sqr"])) / float(p1_meds["p384_1t_mont128_sqr"])
        d_sm_inv = 100.0 * (float(p1_meds["p384_1t_solinas_inv"]) - float(p1_meds["p384_1t_mont128_inv"])) / float(p1_meds["p384_1t_mont128_inv"])
        _check_tokens_in_text(ledger, sec06, "sec06:p384_sol_over_mont128_mul", (f"+{d_sm_mul:.2f}\\%",), "06_evaluation.tex")
        _check_tokens_in_text(ledger, sec06, "sec06:p384_sol_over_mont128_sqr", (f"+{d_sm_sqr:.2f}\\%",), "06_evaluation.tex")
        _check_tokens_in_text(ledger, sec06, "sec06:p384_sol_over_mont128_inv", (f"+{d_sm_inv:.2f}\\%",), "06_evaluation.tex")
    _check_tokens_in_text(ledger, sec03, "sec03:ed448_295_imad", ("295~\\code{IMAD}s", "295 \\code{IMAD}"), "03_field_arithmetic.tex")

    # -----------------------------------------------------------------------
    # 4. TABLE IV (06_evaluation.tex) + Ryzen HX 370 CPU + Appendix B Walks
    # -----------------------------------------------------------------------
    w_lap = metrics.get("phase2_walks_rtx5090_laptop", {}).get("variants", {})
    w_comps = metrics.get("phase2_walks_rtx5090_laptop", {}).get("paired_comparisons", {})
    tab4 = _extract_table_block(sec06, "tab:walks")
    ledger.check(bool(tab4), "tex:tab4:present")

    for eng_id, vinfo in w_lap.items():
        tex_eid = eng_id.replace("_", "\\_")
        row = _find_table_row(tab4, (tex_eid,))
        ledger.check(row is not None and len(row) >= 10, f"tex:tab4:{eng_id}:row_found")
        if not row or len(row) < 10:
            continue
        ledger.check(_parse_int(row[3]) == int(vinfo["threads_per_elem"]), f"tex:tab4:{eng_id}:t")
        ledger.check(_parse_int(row[4]) == int(vinfo["regs_per_thread"]), f"tex:tab4:{eng_id}:regs")
        got_l2 = _parse_float(row[5])
        got_med = _parse_float(row[6])
        got_cv = _parse_float(row[7])
        pwr_clk = _parse_all_floats(row[8])
        got_eff = _parse_float(row[9])
        if got_l2 is not None:
            ledger.approx(got_l2, float(vinfo["l2_state_mib"]), 0.06, f"tex:tab4:{eng_id}:l2_mib")
        if got_med is not None:
            ledger.approx(got_med, float(vinfo["median_gits"]), 0.00015, f"tex:tab4:{eng_id}:median_gits")
        if got_cv is not None:
            ledger.approx(got_cv, float(vinfo["cv_pct"]), 0.015, f"tex:tab4:{eng_id}:cv_pct")
        ledger.check(len(pwr_clk) == 2, f"tex:tab4:{eng_id}:pwr_clk_pair")
        if len(pwr_clk) == 2:
            ledger.approx(pwr_clk[0], float(vinfo["median_power_w"]), 0.06, f"tex:tab4:{eng_id}:power_w")
            ledger.approx(pwr_clk[1], float(vinfo["median_sm_clock_mhz"]), 0.6, f"tex:tab4:{eng_id}:clock_mhz")
        if got_eff is not None:
            ledger.approx(got_eff, float(vinfo["efficiency_mits_per_w"]), 0.015, f"tex:tab4:{eng_id}:eff")

    # Ryzen HX 370 CPU baseline in Table IV footnote
    cpu_m = metrics.get("phase2_cpu_baseline_ryzen_hx370", {})
    cpu_w = cpu_m.get("walk_medians_mits", {})
    cpu_c = cpu_m.get("paired_comparisons", {})
    if cpu_w:
        p384_cpu = float(cpu_w["p384_solinas_walk_rho"])
        ed448_cpu = float(cpu_w["ed448_karatsuba_walk_rho"])
        bls_cpu = float(cpu_w["bls381_cios_walk_rho"])
        _check_tokens_in_text(ledger, tab4, "tab4:cpu_p384_19_48", (f"{p384_cpu:.2f}~M it/s",), "tab:walks")
        _check_tokens_in_text(ledger, tab4, "tab4:cpu_ed448_15_38", (f"{ed448_cpu:.2f}~M it/s",), "tab:walks")
        _check_tokens_in_text(ledger, tab4, "tab4:cpu_bls381_11_95", (f"{bls_cpu:.2f}~M it/s",), "tab:walks")
        gpu_p384_ratio = (float(w_lap["p384_1t_solinas"]["median_gits"]) * 1000.0) / p384_cpu
        gpu_ed448_ratio = (float(w_lap["ed448_1t_karatsuba"]["median_gits"]) * 1000.0) / ed448_cpu
        gpu_bls_ratio = (float(w_lap["bls381_1t_cios_w4_z6"]["median_gits"]) * 1000.0) / bls_cpu
        _check_tokens_in_text(ledger, tab4, "tab4:cpu_gpu_ratio_p384", (f"{gpu_p384_ratio:.2f}\\times",), "tab:walks")
        _check_tokens_in_text(ledger, tab4, "tab4:cpu_gpu_ratio_ed448", (f"{gpu_ed448_ratio:.2f}\\times",), "tab:walks")
        _check_tokens_in_text(ledger, tab4, "tab4:cpu_gpu_ratio_bls", (f"{gpu_bls_ratio:.2f}\\times",), "tab:walks")
        if "p384_solinas_vs_p384_mont128_walk_rho" in cpu_c:
            d_cpu = float(cpu_c["p384_solinas_vs_p384_mont128_walk_rho"]["median_delta_pct"])
            _check_tokens_in_text(ledger, tab4, "tab4:cpu_p384_sol_vs_mont", (f"+{d_cpu:.2f}\\%",), "tab:walks")
        if "p384_solinas_vs_p384_cios_walk_rho" in cpu_c:
            d_cpu = float(cpu_c["p384_solinas_vs_p384_cios_walk_rho"]["median_delta_pct"])
            _check_tokens_in_text(ledger, tab4, "tab4:cpu_p384_sol_vs_cios", (f"+{d_cpu:.2f}\\%",), "tab:walks")

    # Appendix B Table: All 11 paired walk comparisons
    tab_wp = _extract_table_block(app_b, "tab:app_walks_pairs")
    wp_map = [
        ("p384_1t_solinas_vs_1t_mont128",  ("p384\\_1t\\_solinas", "p384\\_1t\\_mont128")),
        ("p384_1t_solinas_vs_1t_cios",     ("p384\\_1t\\_solinas", "p384\\_1t\\_cios")),
        ("p384_1t_mont128_vs_1t_cios",     ("p384\\_1t\\_mont128", "p384\\_1t\\_cios")),
        ("p384_2t_solinas_vs_1t_solinas",  ("p384\\_2t\\_solinas", "p384\\_1t\\_solinas")),
        ("p384_2t_mont128_vs_1t_mont128",  ("p384\\_2t\\_mont128", "p384\\_1t\\_mont128")),
        ("p384_2t_solinas_vs_2t_mont128",  ("p384\\_2t\\_solinas", "p384\\_2t\\_mont128")),
        ("ed448_1t_kar_vs_1t_mont224",     ("ed448\\_1t\\_karatsuba", "ed448\\_1t\\_mont224")),
        ("ed448_2t_kar_vs_2t_mont224",     ("ed448\\_2t\\_karatsuba", "ed448\\_2t\\_mont224")),
        ("ed448_2t_kar_vs_1t_kar",         ("ed448\\_2t\\_karatsuba", "ed448\\_1t\\_karatsuba")),
        ("ed448_2t_mont224_vs_1t_mont224", ("ed448\\_2t\\_mont224", "ed448\\_1t\\_mont224")),
        ("bls381_2t_vs_1t_cios_w4_z6",     ("bls381\\_2t\\_cios\\_w4", "bls381\\_1t\\_cios\\_w4")),
    ]
    for cname, keys in wp_map:
        row = _find_table_row(tab_wp, keys)
        cinfo = w_comps.get(cname)
        ledger.check(row is not None and cinfo is not None and len(row) >= 7, f"tex:app_b_walks:{cname}:row_found")
        if row and cinfo and len(row) >= 7:
            dmed = _parse_float(row[1])
            dmean = _parse_float(row[2])
            ci_vals = _parse_all_floats(row[3])
            if dmed is not None:
                ledger.approx(dmed, float(cinfo["median_delta_pct"]), 0.015, f"tex:app_b_walks:{cname}:med_delta")
            if dmean is not None:
                ledger.approx(
                    dmean,
                    float(cinfo.get("paired_mean_delta_pct", cinfo["mean_delta_pct"])),
                    0.015,
                    f"tex:app_b_walks:{cname}:mean_delta",
                )
            if len(ci_vals) == 2:
                ledger.approx(ci_vals[0], float(cinfo["ci99_lo_pct"]), 0.015, f"tex:app_b_walks:{cname}:ci_lo")
                ledger.approx(ci_vals[1], float(cinfo["ci99_hi_pct"]), 0.015, f"tex:app_b_walks:{cname}:ci_hi")
            ledger.check(f"{cinfo['sign_test_S']}/12" in row[4], f"tex:app_b_walks:{cname}:sign_S")

    # -----------------------------------------------------------------------
    # 5. TABLE V (06_evaluation.tex) & SOTA 1:1 Headlines (Sec I, VI, VIII)
    # -----------------------------------------------------------------------
    tab5 = _extract_table_block(sec06, "tab:sota")
    ledger.check(bool(tab5), "tex:tab5:present")
    sp1 = float(buran_m.get("ours_1t_speedup", 5.3632))
    ef1 = float(buran_m.get("ours_1t_eff_ratio", 5.4159))
    sp2 = float(buran_m.get("ours_2t_speedup", 4.15))
    ef2 = float(buran_m.get("ours_2t_eff_ratio", 4.183))
    r_ab = float(buran_m.get("aburan_gsteps_per_s", 0.025))
    r_o1 = float(buran_m.get("ours_1t_gits", 0.134079))
    r_o2 = float(buran_m.get("ours_2t_gits", 0.103751))

    row_ab5 = _find_table_row(tab5, ("aburan28", "k\\_rho", "W=16"))
    row_2t5 = _find_table_row(tab5, ("P5-2T", "Stage~A"))
    row_1t5 = _find_table_row(tab5, ("1T-P4", "Stage~A"))
    for tag, row, exp_r, exp_eff, exp_sp, exp_efr in (
        ("aburan28", row_ab5, r_ab, float(buran_m.get("aburan_eff_msteps_per_w", 0.7569)), 1.0, 1.0),
        ("ours_2t",  row_2t5, r_o2, float(buran_m.get("ours_2t_eff_mits_per_w", 3.1661)), sp2, ef2),
        ("ours_1t",  row_1t5, r_o1, float(buran_m.get("ours_1t_eff_mits_per_w", 4.0993)), sp1, ef1),
    ):
        ledger.check(row is not None and len(row) >= 8, f"tex:tab5:{tag}:row_found")
        if row and len(row) >= 8:
            got_r = _parse_float(row[4])
            got_e = _parse_float(row[6])
            sp_vals = _parse_all_floats(row[7])
            if got_r is not None:
                ledger.approx(got_r, exp_r, 0.00055, f"tex:tab5:{tag}:rate")
            if got_e is not None:
                ledger.approx(got_e, exp_eff, 0.015, f"tex:tab5:{tag}:eff")
            ledger.check(len(sp_vals) >= 2, f"tex:tab5:{tag}:speedup_pair")
            if len(sp_vals) >= 2:
                ledger.approx(sp_vals[0], exp_sp, 0.006, f"tex:tab5:{tag}:speedup")
                ledger.approx(sp_vals[1], exp_efr, 0.006, f"tex:tab5:{tag}:eff_ratio")

    _check_tokens_in_text(ledger, sec01, "sec01:sota_5_36x", (f"{sp1:.2f}", f"{sp1:.3f}", f"{sp1:.4f}"), "01_intro.tex")
    _check_tokens_in_text(ledger, sec01, "sec01:sota_5_42x", (f"{ef1:.2f}", f"{ef1:.3f}", f"{ef1:.4f}"), "01_intro.tex")
    _check_tokens_in_text(ledger, sec01, "sec01:sota_4_15x", (f"{sp2:.2f}", f"{sp2:.3f}", f"{sp2:.4f}"), "01_intro.tex")
    _check_tokens_in_text(ledger, sec01, "sec01:sota_4_18x", (f"{ef2:.2f}", f"{ef2:.3f}", f"{ef2:.4f}"), "01_intro.tex")
    _check_tokens_in_text(ledger, sec08, "sec08:sota_5_36x", (f"{sp1:.2f}", f"{sp1:.3f}"), "08_conclusion.tex")

    # -----------------------------------------------------------------------
    # 6. CYCLE LAW (05_cycles_kangaroo.tex, 06_evaluation.tex, app_b_tables.tex)
    # -----------------------------------------------------------------------
    cyc_m = metrics.get("phase2_cycles_z2_vs_z6_rtx5090", {})
    tot_ops = int(cyc_m.get("total_ops", 58492780544))
    fp_cnt = int(cyc_m.get("total_brent_false_positives_rejected", 37))
    chi2_p = float(cyc_m.get("p384_chi2", 2.5207))
    p_p = float(cyc_m.get("p384_p", 0.866145))
    chi2_b = float(cyc_m.get("bls381_chi2", 4.4915))
    p_b = float(cyc_m.get("bls381_p", 0.610476))
    rat = float(cyc_m.get("pooled_empirical_ratio", 9.0656))
    ci_lo, ci_hi = cyc_m.get("pooled_ratio_ci95", [8.8736, 9.2617])

    cyc_raw_local = raw_ctx.get("cycles_raw") or {}
    chi2_p_exact = float(cyc_raw_local.get("goodness_of_fit", {}).get("p384_z2_df6_finite_k_chi2", chi2_p))
    chi2_b_exact = sum(
        ((float(r["len4"]) - float(r["total_ops"]) * (6.0 * float(r["K"]) + 14.0) / (216.0 * (float(r["K"]) ** 3))) ** 2)
        / (float(r["total_ops"]) * (6.0 * float(r["K"]) + 14.0) / (216.0 * (float(r["K"]) ** 3)))
        for r in cyc_raw_local.get("bls381_z6", [])
    ) if cyc_raw_local.get("bls381_z6") else chi2_b

    _check_tokens_in_text(ledger, sec06, "sec06:cycles_58_49B_exact", ("58{,}492{,}780{,}544", f"{tot_ops:,}"), "06_evaluation.tex")
    _check_tokens_in_text(ledger, sec06, "sec06:cycles_58_49B_short", (f"{tot_ops / 1e9:.2f}",), "06_evaluation.tex")
    _check_tokens_in_text(ledger, sec05, "sec05:cycles_37_brent_fp", (f"{fp_cnt} rejected", f"only {fp_cnt}"), "05_cycles_kangaroo.tex")
    _check_tokens_in_text(ledger, sec06, "sec06:cycles_p384_chi2", _round_candidates(chi2_p_exact, 3), "06_evaluation.tex")
    _check_tokens_in_text(ledger, sec06, "sec06:cycles_p384_p", _round_candidates(p_p, 4), "06_evaluation.tex")
    _check_tokens_in_text(ledger, sec06, "sec06:cycles_bls_chi2", _round_candidates(chi2_b_exact, 3), "06_evaluation.tex")
    _check_tokens_in_text(ledger, sec06, "sec06:cycles_bls_p", _round_candidates(p_b, 4), "06_evaluation.tex")
    _check_tokens_in_text(ledger, sec06, "sec06:cycles_ratio_9_0656", (f"{rat:.4f}",), "06_evaluation.tex")
    _check_tokens_in_text(ledger, sec06, "sec06:cycles_ci_lo", (f"{ci_lo:.4f}",), "06_evaluation.tex")
    _check_tokens_in_text(ledger, sec06, "sec06:cycles_ci_hi", (f"{ci_hi:.4f}",), "06_evaluation.tex")
    _check_tokens_in_text(ledger, sec05, "sec05:cycles_ratio_9_0656", (f"{rat:.4f}",), "05_cycles_kangaroo.tex")

    def _n_walkers_from_walk_json(cyc_doc: dict[str, Any], walk_vars: dict[str, Any], eng_id: str) -> int:
        n_sm = int(cyc_doc.get("gpu", {}).get("multiprocessors", 82))
        geom = str(walk_vars.get(eng_id, {}).get("geometry", ""))
        m_g = re.match(r"b(\d+)_k(\d+)_c(\d+)_m(\d+)", geom)
        if m_g:
            return n_sm * int(m_g.group(1)) * int(m_g.group(3)) * int(m_g.group(4))
        return 1

    def _exp_obs_15_t(grp_key: str, k_val: int, ops: int, n_w: int) -> float:
        t_steps = ops / float(n_w)
        if grp_key == "bls381_z6":
            p_e1 = 5.0 / (6.0 * k_val)
            p_0 = (6.0 * k_val + 14.0) / (216.0 * (k_val ** 3))
            p_1 = 10.0 / (216.0 * (k_val ** 3))
        else:
            p_e1 = 1.0 / (2.0 * k_val)
            p_0 = (2.0 * k_val + 2.0) / (8.0 * (k_val ** 3))
            p_1 = 2.0 / (8.0 * (k_val ** 3))
        p_stat = (1.0 - p_e1) * p_0 + p_e1 * p_1
        p_obs = (p_stat / (1.0 + 30.5 * p_stat)) * ((t_steps - 15.0) / t_steps)
        return ops * p_obs

    cyc_raw = raw_ctx.get("cycles_raw")
    if cyc_raw and app_b:
        tab_cyc = _extract_table_block(app_b, "tab:app_cycles")
        for grp_key, tex_curve in (
            ("p384_z2", "P-384"),
            ("bls381_z6", "BLS381"),
            ("ed448_z2_validation", "Ed448"),
        ):
            for crow in cyc_raw.get(grp_key, []):
                k_val = int(crow["K"])
                k_tok = f"{k_val:,}"
                row = _find_table_row(tab_cyc, (tex_curve, f"& {k_tok} &"))
                ledger.check(row is not None and len(row) >= 10, f"tex:app_b_cycles:{grp_key}:K={k_val}:row")
                if row and len(row) >= 10:
                    n_w = _n_walkers_from_walk_json(cyc_raw, w_lap, str(crow["engine"]))
                    exp_t = int(crow["total_ops"]) // n_w
                    ledger.check(_parse_int(row[2]) == exp_t, f"tex:app_b_cycles:{grp_key}:K={k_val}:T")
                    ledger.check(_parse_int(row[4]) == int(crow["brent_false_positives"]), f"tex:app_b_cycles:{grp_key}:K={k_val}:fp")
                    ledger.check(_parse_int(row[5]) == int(crow["len4"]), f"tex:app_b_cycles:{grp_key}:K={k_val}:len4")
                    got_exp = _parse_float(row[6])
                    if got_exp is not None:
                        ledger.approx(got_exp, float(crow["expected_len4_finite_k"]), 0.02, f"tex:app_b_cycles:{grp_key}:K={k_val}:exp_len4")
                    got_exp15 = _parse_float(row[7])
                    if got_exp15 is not None:
                        ledger.approx(
                            got_exp15,
                            _exp_obs_15_t(grp_key, k_val, int(crow["total_ops"]), n_w),
                            0.02,
                            f"tex:app_b_cycles:{grp_key}:K={k_val}:exp_15_T",
                        )
                    ledger.check(_parse_int(row[8]) == int(crow["len_gt4"]), f"tex:app_b_cycles:{grp_key}:K={k_val}:len_gt4")

    # Ed448 K=256 3-seed independent recheck in Sec VI & Appendix B
    ed_rec = metrics.get("phase2_ed448_k256_recheck_rtx5090")
    if ed_rec:
        _check_tokens_in_text(ledger, sec06, "sec06:ed448_k256_recheck_chi2", (f"{ed_rec['chi2_df_n_finite_k']:.4f}",), "06_evaluation.tex")
        _check_tokens_in_text(ledger, sec06, "sec06:ed448_k256_recheck_p", (f"{ed_rec['chi2_p_finite_k']:.4f}",), "06_evaluation.tex")
        _check_tokens_in_text(ledger, app_b, "app_b:ed448_k256_recheck_chi2", (f"{ed_rec['chi2_df_n_finite_k']:.4f}",), "app_b_tables.tex")
        _check_tokens_in_text(ledger, app_b, "app_b:ed448_k256_recheck_p", (f"{ed_rec['chi2_p_finite_k']:.4f}",), "app_b_tables.tex")
    # -----------------------------------------------------------------------
    # 7. A/B/C SIGNED DELTAS & 576/576 DP REPLAY (Sec I, VI, App B, App D)
    # -----------------------------------------------------------------------
    abc_m = metrics.get("phase2_abc_overhead_rtx5090", {})
    sac = abc_m.get("stage_a_vs_c", {})
    p384_ac = sac.get("nist_p384_stage_a_vs_stage_c", {})
    ed_ac = sac.get("ed448_stage_a_vs_stage_c", {})
    bls_ac = sac.get("bls12_381_stage_a_vs_stage_c", {})

    _check_tokens_in_text(ledger, sec06, "sec06:abc_p384_med_delta", (f"{float(p384_ac['median_delta_pct']):+.2f}\\%",), "06_evaluation.tex")
    _check_tokens_in_text(ledger, sec06, "sec06:abc_ed448_med_delta", (f"{float(ed_ac['median_delta_pct']):+.2f}\\%",), "06_evaluation.tex")
    _check_tokens_in_text(ledger, sec06, "sec06:abc_bls_med_delta", (f"{float(bls_ac['median_delta_pct']):+.2f}\\%",), "06_evaluation.tex")
    _check_tokens_in_text(ledger, sec06, "sec06:abc_p384_mean_delta", (f"{float(p384_ac.get('paired_mean_delta_pct', p384_ac['mean_delta_pct'])):+.2f}\\%",), "06_evaluation.tex")
    _check_tokens_in_text(ledger, sec06, "sec06:abc_ed448_mean_delta", (f"{float(ed_ac.get('paired_mean_delta_pct', ed_ac['mean_delta_pct'])):+.2f}\\%",), "06_evaluation.tex")
    _check_tokens_in_text(ledger, sec06, "sec06:abc_bls_mean_delta", (f"{float(bls_ac.get('paired_mean_delta_pct', bls_ac['mean_delta_pct'])):+.2f}\\%",), "06_evaluation.tex")

    g2_m = metrics.get("phase2_gate2", {})
    total_memcmp = int(g2_m.get("dp_memcmp_passed", 384)) + int(abc_m.get("inline_memcmp_passed", 192))
    trap_lo = int(g2_m.get("trap_flag_min", 31))
    trap_hi = int(g2_m.get("trap_flag_max", 52))
    _check_tokens_in_text(ledger, sec06, "sec06:dp_memcmp_576", (f"{total_memcmp}/{total_memcmp}",), "06_evaluation.tex")
    _check_tokens_in_text(ledger, sec06, "sec06:trap_flag_31_52", (f"{trap_lo}--{trap_hi}",), "06_evaluation.tex")
    _check_tokens_in_text(ledger, app_d, "app_d:dp_memcmp_576", (f"{total_memcmp}/{total_memcmp}",), "app_d_kangaroo.tex")
    _check_tokens_in_text(ledger, app_d, "app_d:trap_flag_31_52", (f"{trap_lo}--{trap_hi}",), "app_d_kangaroo.tex")

    # Appendix B Table tab:app_abc (medians, CVs, powers, clocks for all 9 stage variants)
    abc_vars = abc_m.get("variants", {})
    tab_abc = _extract_table_block(app_b, "tab:app_abc")
    abc_row_specs = [
        ("p384_1t_solinas_stage_a_prod_dp",        ("NIST P-384", "Stage~A")),
        ("p384_1t_solinas_stage_b_cnt_confirm",    ("p384\\_1t\\_solinas", "Stage~B")),
        ("p384_1t_solinas_stage_c_bare_walk",      ("Stage~C", "0.1368")),
        ("ed448_1t_karatsuba_stage_a_prod_dp",     ("Ed448", "Stage~A")),
        ("ed448_1t_karatsuba_stage_b_cnt_confirm", ("ed448\\_1t\\_kar", "Stage~B")),
        ("ed448_1t_karatsuba_stage_c_bare_walk",   ("Stage~C", "0.1090")),
        ("bls381_1t_cios_w4_z6_stage_a_prod_dp",   ("BLS12-381", "Stage~A")),
        ("bls381_1t_cios_w4_z6_stage_b_cnt_confirm", ("bls381\\_1t\\_cios", "Stage~B")),
        ("bls381_1t_cios_w4_z6_stage_c_bare_walk", ("Stage~C", "0.0735")),
    ]
    for vid, keys in abc_row_specs:
        row = _find_table_row(tab_abc, keys)
        vinfo = abc_vars.get(vid)
        ledger.check(row is not None and vinfo is not None and len(row) >= 6, f"tex:app_b_abc:{vid}:row_found")
        if row and vinfo and len(row) >= 6:
            got_m = _parse_float(row[2])
            got_iqr = _parse_float(row[3])
            got_cv = _parse_float(row[4])
            pc = _parse_all_floats(row[5])
            if got_m is not None:
                ledger.approx(got_m, float(vinfo["median_gits"]), 0.00015, f"tex:app_b_abc:{vid}:med")
            if got_iqr is not None:
                ledger.approx(got_iqr, float(vinfo["iqr_gits"]), 0.00015, f"tex:app_b_abc:{vid}:iqr")
            if got_cv is not None:
                ledger.approx(got_cv, float(vinfo["cv_pct"]), 0.015, f"tex:app_b_abc:{vid}:cv")
            if len(pc) == 2:
                ledger.approx(pc[0], float(vinfo["median_power_w"]), 0.02, f"tex:app_b_abc:{vid}:pwr")
                ledger.approx(pc[1], float(vinfo["median_sm_clock_mhz"]), 0.15, f"tex:app_b_abc:{vid}:clk")

    # -----------------------------------------------------------------------
    # 8. KANGAROO (06_evaluation.tex & Appendix D tab:app_kangaroo; 165/165)
    # -----------------------------------------------------------------------
    kang_m = metrics.get("phase2_kangaroo_rtx5090", {})
    kang_ext_m = metrics.get("phase2_kangaroo_rtx5090_ext56", {})
    k_grps = dict(kang_m.get("groups", {}))
    k_grps.update(kang_ext_m.get("groups", {}))
    k_tot = int(kang_m.get("total_solved", 65)) + int(kang_ext_m.get("total_solved", 0))
    _check_tokens_in_text(ledger, sec06, "sec06:kangaroo_total_solved", (f"{k_tot}/{k_tot}",), "06_evaluation.tex")
    _check_tokens_in_text(ledger, app_d, "app_d:kangaroo_total_solved", (f"{k_tot}/{k_tot}",), "app_d_kangaroo.tex")
    kang_raw = raw_ctx.get("kangaroo_raw")
    kang_ext_raw = raw_ctx.get("kangaroo_ext56_raw")
    kang_raw_by_gid = {g["group_id"]: g for g in (kang_raw.get("groups", []) if kang_raw else [])}
    if kang_ext_raw:
        for g in kang_ext_raw.get("groups", []):
            kang_raw_by_gid[g["group_id"]] = g
    for gid, lbl in (
        ("nist_p384_56bit", "p384_56b_ratio"),
        ("nist_p384_64bit", "p384_64b_ratio"),
        ("ed448_56bit", "ed448_56b_ratio"),
        ("ed448_64bit", "ed448_64b_ratio"),
        ("bls12_381_56bit", "bls381_56b_ratio"),
        ("bls12_381_64bit", "bls381_64b_ratio"),
    ):
        g_raw = kang_raw_by_gid.get(gid)
        if g_raw:
            exact_rat = float(g_raw["mean_ops"]) / (2.0 * (2.0 ** (int(g_raw["range_bits"]) / 2.0)))
        elif gid in k_grps:
            exact_rat = float(k_grps[gid]["ratio_to_2sqrtW"])
        else:
            continue
        cands = tuple(tok for r in _round_candidates(exact_rat, 3) for tok in (f"{r}\\times", r))
        _check_tokens_in_text(ledger, sec06, f"sec06:kangaroo:{lbl}", cands, "06_evaluation.tex")
    if kang_raw:
        g56 = next((g for g in kang_raw["groups"] if g["group_id"] == "nist_p384_56bit"), None)
        if g56:
            burst20 = [float(t["gits"]) for t in g56["trials"][:20]]
            lo_b, hi_b = min(burst20), max(burst20)
            _check_tokens_in_text(
                ledger, sec06, "sec06:kangaroo_burst_0386_0437",
                (f"{lo_b:.3f}$--${hi_b:.3f}", f"{lo_b:.3f}--{hi_b:.3f}"),
                "06_evaluation.tex",
            )
        tab_k = _extract_table_block(app_d, "tab:app_kangaroo")
        for g in kang_raw["groups"]:
            if int(g["range_bits"]) != 64:
                continue
            for tr in g["trials"]:
                dhex = str(tr["d_hex"])
                row = _find_table_row(tab_k, (dhex,))
                ledger.check(row is not None and len(row) >= 6, f"tex:app_d_kang:{g['group_id']}[{tr['trial_idx']}]:row")
                if row and len(row) >= 6:
                    ledger.check(_parse_int(row[3]) == int(tr["ops"]), f"tex:app_d_kang:{g['group_id']}[{tr['trial_idx']}]:ops")
                    got_w = _parse_float(row[4])
                    if got_w is not None:
                        ledger.approx(got_w, float(tr["wall_s"]), 0.015, f"tex:app_d_kang:{g['group_id']}[{tr['trial_idx']}]:wall_s")

    # -----------------------------------------------------------------------
    # 9. TABLE VI (07_security.tex): Full ECDLP + Adversary-Tiered Kangaroo Reach
    # -----------------------------------------------------------------------
    sb_raw = raw_ctx.get("security_bounds")
    tab6 = _extract_table_block(sec07, "tab:security")
    ledger.check(bool(tab6), "tex:tab6:present")
    if sb_raw:
        lap = sb_raw["hardware_profiles"]["rtx_5090_laptop_82sm_33w"]
        rho = lap["full_ecdlp_pollard_rho"]
        margin = lap["security_margin_contrast"]
        kang_s = lap["partial_key_leak_kangaroo"]
        cal = sb_raw["measured_baselines"]["rtx_5090_laptop_kangaroo_calibration"]

        _check_tokens_in_text(ledger, sec07, "sec07:p384_rho_2_191_83", (f"2^{{{rho['nist_p384']['expected_ops_log2']:.2f}}}",), "07_security.tex")
        _check_tokens_in_text(ledger, sec07, "sec07:ed448_rho_2_222_83", (f"2^{{{rho['ed448']['expected_ops_log2']:.2f}}}",), "07_security.tex")
        _check_tokens_in_text(ledger, sec07, "sec07:bls381_rho_2_126_46", (f"2^{{{rho['bls12_381']['expected_ops_log2']:.2f}}}",), "07_security.tex")
        _check_tokens_in_text(ledger, sec07, "sec07:bls_1_36_below_p256", (f"{abs(margin['bls12_381_vs_p256_delta_bits']):.2f}",), "07_security.tex")
        _check_tokens_in_text(ledger, sec07, "sec07:p384_over_bls_65_36", (f"{margin['p384_over_bls12_381_delta_bits']:.2f}",), "07_security.tex")
        _check_tokens_in_text(ledger, sec07, "sec07:ed448_over_bls_96_36", (f"{margin['ed448_over_bls12_381_delta_bits']:.2f}",), "07_security.tex")
        _check_tokens_in_text(ledger, sec07, "sec07:c_emp_1_0360", (f"{cal['c_emp_n50_p384_56bit']:.4f}",), "07_security.tex")
        bls_100k_leaked = float(kang_s["bls12_381"]["adversary_tier_reach"]["state_100000gpu_1y"]["empirical_64b_calibrated"]["min_leaked_bits_for_break"])
        _check_tokens_in_text(ledger, sec07, "sec07:bls_100k_leaked_123_4", _round_candidates(bls_100k_leaked, 1), "07_security.tex")
        _check_tokens_in_text(ledger, sec07, "sec07:bls_100k_leaked_48_4pct", _round_candidates(100.0 * bls_100k_leaked / 255.0, 1), "07_security.tex")
        for cid, key_lbl in (("nist_p384", "p384"), ("ed448", "ed448"), ("bls12_381", "bls381")):
            gy_val = float(rho[cid]["gpu_years_sci"].split("e")[0])
            en_val = float(rho[cid]["energy_mwh_sci"].split("e")[0])
            _check_tokens_in_text(ledger, sec07, f"sec07:{key_lbl}_gpu_years", (f"{gy_val:.1f}", f"{gy_val:.2f}", f"{gy_val:.3f}"), "07_security.tex")
            _check_tokens_in_text(ledger, sec07, f"sec07:{key_lbl}_energy_mwh", (f"{en_val:.1f}", f"{en_val:.2f}", f"{en_val:.3f}"), "07_security.tex")

        tier_rows = [
            ("single_gpu_1d",      ("Single GPU, 1 day",)),
            ("rig_8gpu_1w",        ("8-GPU rig, 1 week",)),
            ("cluster_1000gpu_1m", ("1,000-GPU cluster, 1 month",)),
            ("state_100000gpu_1y", ("100,000-GPU cluster, 1 year",)),
        ]
        for tid, keys in tier_rows:
            row = _find_table_row(tab6, keys)
            ledger.check(row is not None and len(row) >= 5, f"tex:tab6:{tid}:row_found")
            if not row or len(row) < 5:
                continue
            for col_i, cid in ((2, "nist_p384"), (3, "ed448"), (4, "bls12_381")):
                tr = kang_s[cid]["adversary_tier_reach"][tid]
                exp_emp = float(tr["empirical_64b_calibrated"]["max_breakable_unknown_bits"])
                exp_opt = float(tr["attacker_favorable_n50_stage_a"]["max_breakable_unknown_bits"])
                nums = _parse_all_floats(row[col_i])
                ledger.check(len(nums) >= 2, f"tex:tab6:{tid}:{cid}:emp_opt_parsed")
                if len(nums) >= 2:
                    ledger.approx(nums[0], exp_emp, 0.06, f"tex:tab6:{tid}:{cid}:bmax_emp")
                    ledger.approx(nums[1], exp_opt, 0.06, f"tex:tab6:{tid}:{cid}:bmax_opt")

        # Wall-clock b=64, 80, 96 rows in Table VI
        for b_key, keys, tier_pair in (
            ("64bit", ("b=64",), ("single_gpu_1d", "rig_8gpu_1w")),
            ("80bit", ("b=80",), ("single_gpu_1d", "cluster_1000gpu_1m")),
            ("96bit", ("b=96",), ("rig_8gpu_1w", "cluster_1000gpu_1m")),
        ):
            row = _find_table_row(tab6, keys)
            ledger.check(row is not None and len(row) >= 5, f"tex:tab6:{b_key}:row_found")
            if not row or len(row) < 5:
                continue
            for col_i, cid in ((2, "nist_p384"), (3, "ed448"), (4, "bls12_381")):
                eg = kang_s[cid]["entropy_grid"][b_key]["tiers"]
                exp_a = _parse_float(eg[tier_pair[0]]["wall_human"])
                exp_b = _parse_float(eg[tier_pair[1]]["wall_human"])
                nums = _parse_all_floats(row[col_i])
                if exp_a is not None and exp_b is not None and len(nums) >= 2:
                    ledger.approx(nums[0], exp_a, max(0.06, 0.01 * exp_a), f"tex:tab6:{b_key}:{cid}:t1")
                    ledger.approx(nums[1], exp_b, max(0.06, 0.01 * exp_b), f"tex:tab6:{b_key}:{cid}:t2")

    # -----------------------------------------------------------------------
    # 10. Optional Phase 3 Populated TeX Cross-Verification (when \evPending == 0)
    # -----------------------------------------------------------------------
    pending_count = sum(
        line.count("\\evPending")
        for text in by_name.values()
        for line in text.splitlines()
        if not line.lstrip().startswith("%") and "\\newcommand{\\evPending}" not in line
    )
    if pending_count == 0 and "phase3_walks_maxq" in metrics:
        w3 = metrics["phase3_walks_maxq"].get("variants", {})
        for eng_id, vinfo in w3.items():
            tex_eid = eng_id.replace("_", "\\_")
            row = _find_table_row(tab4, (tex_eid,))
            if row and len(row) >= 11:
                got_p3 = _parse_float(row[10])
                ledger.check(got_p3 is not None, f"tex:tab4_p3:{eng_id}:parsed")
                if got_p3 is not None:
                    ledger.approx(got_p3, float(vinfo["median_gits"]), 0.002, f"tex:tab4_p3:{eng_id}:median_gits")
        if "phase3_buran_p384_1to1_maxq" in metrics:
            b3 = metrics["phase3_buran_p384_1to1_maxq"]
            row_p3_1t = _find_table_row(tab5, ("1T-P4", "300~W Max-Q"))
            row_p3_2t = _find_table_row(tab5, ("P5-2T", "300~W Max-Q"))
            ledger.check(row_p3_1t is not None and len(row_p3_1t) >= 8, "tex:tab5_p3:1t_row_found")
            ledger.check(row_p3_2t is not None and len(row_p3_2t) >= 8, "tex:tab5_p3:2t_row_found")
            if row_p3_1t and len(row_p3_1t) >= 8:
                r1 = _parse_float(row_p3_1t[4])
                if r1 is not None:
                    ledger.approx(r1, float(b3.get("ours_1t_median_gits", b3["ours_1t_gits"])), 0.001, "tex:tab5_p3:1t_rate")
                eff1 = _parse_float(row_p3_1t[6])
                if eff1 is not None:
                    ledger.approx(
                        eff1,
                        float(b3.get("ours_1t_steady_eff_mits_per_w", b3["ours_1t_eff_mits_per_w"])),
                        0.015,
                        "tex:tab5_p3:1t_steady_eff",
                    )
                sp1_p3 = _parse_all_floats(row_p3_1t[7])
                ledger.check(len(sp1_p3) >= 2, "tex:tab5_p3:1t_speedup_pair")
                if len(sp1_p3) >= 2:
                    ledger.approx(sp1_p3[0], float(b3["ours_1t_speedup"]), 0.002, "tex:tab5_p3:1t_speedup")
                    ledger.approx(
                        sp1_p3[1],
                        float(b3.get("ours_1t_steady_eff_ratio", b3["ours_1t_eff_ratio"])),
                        0.002,
                        "tex:tab5_p3:1t_steady_eff_ratio",
                    )
            if row_p3_2t and len(row_p3_2t) >= 8:
                r2 = _parse_float(row_p3_2t[4])
                if r2 is not None:
                    ledger.approx(r2, float(b3.get("ours_2t_median_gits", b3["ours_2t_gits"])), 0.001, "tex:tab5_p3:2t_rate")
                eff2 = _parse_float(row_p3_2t[6])
                if eff2 is not None:
                    ledger.approx(
                        eff2,
                        float(b3.get("ours_2t_steady_eff_mits_per_w", b3["ours_2t_eff_mits_per_w"])),
                        0.015,
                        "tex:tab5_p3:2t_steady_eff",
                    )
                sp2_p3 = _parse_all_floats(row_p3_2t[7])
                ledger.check(len(sp2_p3) >= 2, "tex:tab5_p3:2t_speedup_pair")
                if len(sp2_p3) >= 2:
                    ledger.approx(sp2_p3[0], float(b3["ours_2t_speedup"]), 0.002, "tex:tab5_p3:2t_speedup")
                    ledger.approx(
                        sp2_p3[1],
                        float(b3.get("ours_2t_steady_eff_ratio", b3["ours_2t_eff_ratio"])),
                        0.002,
                        "tex:tab5_p3:2t_steady_eff_ratio",
                    )
        # Verify new Supplemental 188-SM full 11-row walk table (tab:app_walks_188sm)
        tab_w188 = _extract_table_block(app_b, "tab:app_walks_188sm")
        ledger.check(bool(tab_w188), "tex:app_b_walks_188sm:present")
        for eng_id, vinfo in w3.items():
            tex_eid = eng_id.replace("_", "\\_")
            row = _find_table_row(tab_w188, (tex_eid,))
            ledger.check(row is not None and len(row) >= 12, f"tex:app_b_walks_188sm:{eng_id}:row")
            if row and len(row) >= 12:
                rs = [int(x) for x in re.findall(r"\d+", row[4])]
                if len(rs) >= 2:
                    ledger.check(rs[0] == int(vinfo["regs_per_thread"]), f"tex:app_b_walks_188sm:{eng_id}:regs")
                    ledger.check(rs[1] == int(vinfo.get("local_bytes", 0)), f"tex:app_b_walks_188sm:{eng_id}:spill")
                got_l2 = _parse_float(row[6])
                got_med = _parse_float(row[7])
                got_cv = _parse_float(row[8])
                got_pwr = _parse_float(row[9])
                got_eff = _parse_float(row[11])
                if got_l2 is not None:
                    ledger.approx(got_l2, float(vinfo["l2_state_mib"]), 0.06, f"tex:app_b_walks_188sm:{eng_id}:l2")
                if got_med is not None:
                    ledger.approx(got_med, float(vinfo["median_gits"]), 0.00015, f"tex:app_b_walks_188sm:{eng_id}:med")
                if got_cv is not None:
                    ledger.approx(got_cv, float(vinfo["cv_pct"]), 0.015, f"tex:app_b_walks_188sm:{eng_id}:cv")
                if got_pwr is not None:
                    ledger.approx(got_pwr, float(vinfo["median_power_w"]), 0.06, f"tex:app_b_walks_188sm:{eng_id}:pwr")
                if got_eff is not None:
                    ledger.approx(got_eff, float(vinfo["efficiency_mits_per_w"]), 0.015, f"tex:app_b_walks_188sm:{eng_id}:eff")

        # Verify new Supplemental Stage 7 12-trial table (tab:app_stage7_trials)
        p3_buran_raw = raw_ctx.get("phase3_buran_raw")
        if p3_buran_raw and app_b:
            tab_s7 = _extract_table_block(app_b, "tab:app_stage7_trials")
            ledger.check(bool(tab_s7), "tex:app_b_stage7:present")
            for tr in p3_buran_raw.get("paired_trials", []):
                idx = int(tr["trial"])
                row = _find_table_row(tab_s7, (f"{idx} & {float(tr['aburan_gsteps']):.3f} &",))
                ledger.check(row is not None and len(row) >= 9, f"tex:app_b_stage7:trial{idx}:row")
                if row and len(row) >= 9:
                    ledger.approx(_parse_float(row[1]) or 0.0, float(tr["aburan_gsteps"]), 0.0006, f"tex:app_b_stage7:t{idx}:ab")
                    ledger.approx(_parse_float(row[3]) or 0.0, float(tr["ours_1t_gits"]), 0.00015, f"tex:app_b_stage7:t{idx}:1t")
                    ledger.approx(_parse_float(row[5]) or 0.0, float(tr["ours_2t_gits"]), 0.00015, f"tex:app_b_stage7:t{idx}:2t")

        # Verify new Supplemental 188-SM 15-run cycle table (tab:app_cycles_188sm)
        p3_cyc_raw = raw_ctx.get("phase3_cycles_raw")
        if p3_cyc_raw and app_b:
            tab_cyc3 = _extract_table_block(app_b, "tab:app_cycles_188sm")
            ledger.check(bool(tab_cyc3), "tex:app_b_cycles_188sm:present")
            for grp_key, tex_curve in (
                ("p384_z2", "P-384"),
                ("bls381_z6", "BLS381"),
                ("ed448_z2_validation", "Ed448"),
            ):
                for crow in p3_cyc_raw.get(grp_key, []):
                    k_val = int(crow["K"])
                    k_tok = f"{k_val:,}"
                    row = _find_table_row(tab_cyc3, (tex_curve, f"& {k_tok} &"))
                    ledger.check(row is not None and len(row) >= 10, f"tex:app_b_cycles_188sm:{grp_key}:K={k_val}:row")
                    if row and len(row) >= 10:
                        n_w = _n_walkers_from_walk_json(p3_cyc_raw, w3, str(crow["engine"]))
                        exp_t = int(crow["total_ops"]) // n_w
                        ledger.check(_parse_int(row[2]) == exp_t, f"tex:app_b_cycles_188sm:{grp_key}:K={k_val}:T")
                        ledger.check(_parse_int(row[4]) == int(crow["brent_false_positives"]), f"tex:app_b_cycles_188sm:{grp_key}:K={k_val}:fp")
                        ledger.check(_parse_int(row[5]) == int(crow["len4"]), f"tex:app_b_cycles_188sm:{grp_key}:K={k_val}:len4")
                        got_exp = _parse_float(row[6])
                        if got_exp is not None:
                            ledger.approx(got_exp, float(crow["expected_len4_finite_k"]), 0.02, f"tex:app_b_cycles_188sm:{grp_key}:K={k_val}:exp_len4")
                        got_exp15 = _parse_float(row[7])
                        if got_exp15 is not None:
                            ledger.approx(
                                got_exp15,
                                _exp_obs_15_t(grp_key, k_val, int(crow["total_ops"]), n_w),
                                0.02,
                                f"tex:app_b_cycles_188sm:{grp_key}:K={k_val}:exp_15_T",
                            )
                        ledger.check(_parse_int(row[8]) == int(crow["len_gt4"]), f"tex:app_b_cycles_188sm:{grp_key}:K={k_val}:len_gt4")

        # Key P0/P1 prose anchors in Sec VI + additive prospective/control/holdout anchors
        _check_tokens_in_text(ledger, sec06, "sec06:p0_1_chi2_corr_p384", ("5.22",), "06_evaluation.tex")
        _check_tokens_in_text(ledger, sec06, "sec06:p0_1_chi2_corr_bls", ("7.56",), "06_evaluation.tex")
        _check_tokens_in_text(ledger, sec06, "sec06:p0_5_sm_thr_all6", ("34.40\\%--61.44\\%",), "06_evaluation.tex")
        _check_tokens_in_text(ledger, sec06, "sec06:p0_5_sm_thr_1t", ("42.35\\%--61.44\\%",), "06_evaluation.tex")
        _check_tokens_in_text(ledger, sec06, "sec06:p1_1_stage7_ci99_med", ("[6.268\\times, 6.337\\times]",), "06_evaluation.tex")
        _check_tokens_in_text(ledger, sec06, "sec06:p1_2_pooled_c_6dec", ("0.248803",), "06_evaluation.tex")
        _check_tokens_in_text(ledger, sec06, "sec06:p1_2_pooled_c_z6_6dec", ("0.027445",), "06_evaluation.tex")
        if "phase3_common_geom_p384_maxq" in metrics:
            _check_tokens_in_text(ledger, sec06, "sec06:common_geom_sol_vs_mont128", ("+7.86\\%",), "06_evaluation.tex")
            _check_tokens_in_text(ledger, sec06, "sec06:common_geom_sol_vs_cios", ("+79.03\\%",), "06_evaluation.tex")
            _check_tokens_in_text(ledger, sec06, "sec06:common_geom_direct_6_70", ("+6.70\\%",), "06_evaluation.tex")
            _check_tokens_in_text(ledger, app_b, "app_b:common_geom_sol_vs_mont128", ("+7.86\\%",), "app_b_tables.tex")
            _check_tokens_in_text(ledger, app_b, "app_b:common_geom_direct_6_70", ("+6.70\\%",), "app_b_tables.tex")
        if "phase3_cycles_prospective_t3008_maxq" in metrics:
            _check_tokens_in_text(ledger, sec06, "sec06:prospective_ratio_raw", ("9.0487",), "06_evaluation.tex")
            _check_tokens_in_text(ledger, sec06, "sec06:prospective_ratio_corr", ("9.0211",), "06_evaluation.tex")
            _check_tokens_in_text(ledger, sec06, "sec06:unique_steps_151_97", ("151.97",), "06_evaluation.tex")
            _check_tokens_in_text(ledger, sec06, "sec06:changed_row_p_p384", ("0.0034",), "06_evaluation.tex")
            _check_tokens_in_text(ledger, sec06, "sec06:changed_row_p_bls", ("0.3176",), "06_evaluation.tex")
            _check_tokens_in_text(ledger, sec06, "sec06:changed_row_p_ed448", ("0.2212",), "06_evaluation.tex")
            _check_tokens_in_text(ledger, app_b, "app_b:prospective_ratio_raw", ("9.0487",), "app_b_tables.tex")
            _check_tokens_in_text(ledger, app_b, "app_b:unique_steps_151_97", ("151.97",), "app_b_tables.tex")
            _check_tokens_in_text(ledger, app_b, "app_b:changed_row_p_p384", ("0.0034",), "app_b_tables.tex")
            _check_tokens_in_text(ledger, app_b, "app_b:changed_row_p_bls", ("0.3176",), "app_b_tables.tex")
            _check_tokens_in_text(ledger, app_b, "app_b:changed_row_p_ed448", ("0.2212",), "app_b_tables.tex")
        if "phase3_escape_kick_sim" in metrics:
            _check_tokens_in_text(ledger, sec06, "sec06:escape_kick_sim_json", ("phase3\\_escape\\_kick\\_sim.json",), "06_evaluation.tex")
            _check_tokens_in_text(ledger, sec06, "sec06:escape_kick_z2_k64_ex", ("+0.880\\%",), "06_evaluation.tex")
            _check_tokens_in_text(ledger, sec06, "sec06:escape_kick_z2_k64_z", ("+4.62",), "06_evaluation.tex")
            _check_tokens_in_text(ledger, app_b, "app_b:escape_kick_sim_json", ("phase3\\_escape\\_kick\\_sim.json",), "app_b_tables.tex")
            _check_tokens_in_text(ledger, app_b, "app_b:escape_kick_z2_k64_ex", ("+0.880\\%",), "app_b_tables.tex")
            _check_tokens_in_text(ledger, app_b, "app_b:escape_kick_z6_k64_ex", ("+0.025\\%",), "app_b_tables.tex")
            _check_tokens_in_text(ledger, app_b, "app_b:sha256_85_85", ("85/85",), "app_b_tables.tex")
            _check_tokens_in_text(ledger, app_d, "app_d:sha256_85_85", ("85/85",), "app_d_kangaroo.tex")
        if "phase3_kangaroo_holdout64_maxq" in metrics:
            _check_tokens_in_text(ledger, sec06, "sec06:holdout64_cwalk", ("0.953",), "06_evaluation.tex")
            _check_tokens_in_text(ledger, sec06, "sec06:holdout64_dev_p384", ("+74.1\\%",), "06_evaluation.tex")
            _check_tokens_in_text(ledger, sec06, "sec06:holdout64_dev_ed448", ("+0.2\\%",), "06_evaluation.tex")
            _check_tokens_in_text(ledger, sec06, "sec06:holdout64_dev_bls", ("+7.0\\%",), "06_evaluation.tex")
            _check_tokens_in_text(ledger, sec07, "sec07:holdout64_cwalk", ("0.953",), "07_security.tex")
            _check_tokens_in_text(ledger, sec07, "sec07:holdout64_dev_p384", ("+74.1\\%",), "07_security.tex")
            _check_tokens_in_text(ledger, sec07, "sec07:holdout64_dev_ed448", ("+0.2\\%",), "07_security.tex")
            _check_tokens_in_text(ledger, sec07, "sec07:holdout64_dev_bls", ("+7.0\\%",), "07_security.tex")
            _check_tokens_in_text(ledger, app_d, "app_d:holdout64_cwalk", ("0.953",), "app_d_kangaroo.tex")
            _check_tokens_in_text(ledger, sec06, "sec06:thirdparty_883", ("883/883",), "06_evaluation.tex")
        # R1/R2 regression guards on framing accuracy
        main_tifs_txt = (paper_dir / "main_tifs.tex").read_text(encoding="utf-8") if (paper_dir / "main_tifs.tex").is_file() else ""
        main_eprint_txt = (paper_dir / "main_eprint.tex").read_text(encoding="utf-8") if (paper_dir / "main_eprint.tex").is_file() else ""
        sec08_txt = by_name.get("08_conclusion.tex", "")
        sec01_txt = by_name.get("01_intro.tex", "")
        ledger.check("confirming three" not in main_tifs_txt.lower(), "tex:r1_no_confirming_three_tifs")
        ledger.check("confirming three" not in main_eprint_txt.lower(), "tex:r1_no_confirming_three_eprint")
        ledger.check("151.97" in main_tifs_txt, "tex:r2_unique_151_97_in_abstract_tifs")
        ledger.check("151.97" in sec01_txt and "151.97" in sec08_txt, "tex:r2_unique_151_97_in_sec01_sec08")
        for fname_g, txt_g in (("01_intro", sec01_txt), ("06_evaluation", sec06), ("08_conclusion", sec08_txt), ("app_b_tables", app_b)):
            ledger.check("resolving" not in txt_g.lower(), f"tex:r2_no_resolving_in_{fname_g}")

    tex_checks_added = ledger.total - start_checks
    print(
        f"[CHECK-TEX] Scanned {len(tex_files)} .tex file(s) "
        f"({tag_hits} explicit METRIC_CHECK tags + {tex_checks_added - tag_hits} structured table/prose assertions, "
        f"evPending={pending_count})."
    )
    return len(tex_files)


# ---------------------------------------------------------------------------
# Optional Phase 3 Verifiers
# ---------------------------------------------------------------------------

def verify_phase3_ncu(
    ledger: CheckLedger,
    metrics: dict[str, Any],
    json_path: Path,
    metric_key: str,
) -> None:
    d = load_json(json_path, ledger, metric_key)
    if d is None:
        return
    h4b = d.get("h4b_l2_residency", {})
    champ_l2 = h4b.get("champion_l2_hit_pct", {})
    ledger.check(isinstance(champ_l2, dict) and len(champ_l2) == 3, f"{metric_key}:h4b_3_champions")
    if len(champ_l2) == 3:
        min_l2 = min(float(v) for v in champ_l2.values())
        exp_v = "Refuted" if min_l2 < 75.0 else ("Supported" if min_l2 >= 90.0 else "Inconclusive")
        ledger.check(h4b.get("verdict") == exp_v, f"{metric_key}:h4b_verdict_consistent", f"got={h4b.get('verdict')} exp={exp_v}")

    profiles = d.get("profiles", {})
    our_kernels = (
        "p384_1t_solinas",
        "p384_2t_solinas",
        "ed448_1t_karatsuba",
        "ed448_2t_karatsuba",
        "bls381_1t_cios_w4_z6",
        "bls381_2t_cios_w4_z6",
    )
    ncu_summary: dict[str, Any] = {}
    has_detailed_km = any(
        isinstance(profiles.get(k, {}).get("key_metrics"), dict) for k in our_kernels
    )
    if has_detailed_km:
        for k in our_kernels:
            prof = profiles.get(k, {})
            km = prof.get("key_metrics", {})
            ld_sec = float(km.get("l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum", {}).get("value", -1.0))
            st_sec = float(km.get("l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum", {}).get("value", -1.0))
            ledger.check(
                ld_sec == 0.0 and st_sec == 0.0,
                f"{metric_key}:{k}:zero_local_sectors",
                f"ld={ld_sec} st={st_sec}",
            )
            ncu_summary[k] = {
                "l2_hit_pct": float(prof.get("l2_sector_hit_rate_pct", 0.0)),
                "local_ld_sectors": int(ld_sec),
                "local_st_sectors": int(st_sec),
                "sm_throughput_pct": float(km.get("sm__throughput.avg.pct_of_peak_sustained_elapsed", {}).get("value", 0.0)),
                "dram_throughput_pct": float(km.get("DRAM Throughput", {}).get("value", 0.0)),
                "stall_short_sb_pct": float(km.get("smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct", {}).get("value", 0.0)),
            }

        # Verify P5-2T inflates Short Scoreboard stalls >50x over 1T-P4 (hardware root cause of H2)
        for k1, k2 in (
            ("p384_1t_solinas", "p384_2t_solinas"),
            ("ed448_1t_karatsuba", "ed448_2t_karatsuba"),
            ("bls381_1t_cios_w4_z6", "bls381_2t_cios_w4_z6"),
        ):
            s1 = ncu_summary[k1]["stall_short_sb_pct"]
            s2 = ncu_summary[k2]["stall_short_sb_pct"]
            ledger.check(
                s1 > 0.0 and (s2 / s1) > 50.0,
                f"{metric_key}:h2_short_sb_inflation:{k2}_vs_{k1}",
                f"s1={s1}% s2={s2}% ratio={(s2 / s1) if s1 > 0 else 0.0:.1f}x",
            )

        # Verify external aburan28 spills >1.4B local-memory sectors even under CUDA 13.0
        ab_prof = profiles.get("aburan28_p384_w16", {})
        ab_km = ab_prof.get("key_metrics", {})
        ab_ld = float(ab_km.get("l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum", {}).get("value", 0.0))
        ab_st = float(ab_km.get("l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum", {}).get("value", 0.0))
        ab_tot_loc = int(ab_ld + ab_st)
        ledger.check(
            ab_tot_loc > 1_400_000_000,
            f"{metric_key}:aburan28_heavy_local_spill_sectors",
            f"ld={int(ab_ld)} st={int(ab_st)} total={ab_tot_loc}",
        )
        ncu_summary["aburan28_p384_w16"] = {
            "l2_hit_pct": float(ab_prof.get("l2_sector_hit_rate_pct", 0.0)),
            "local_ld_sectors": int(ab_ld),
            "local_st_sectors": int(ab_st),
            "local_total_sectors": ab_tot_loc,
            "sm_throughput_pct": float(ab_km.get("sm__throughput.avg.pct_of_peak_sustained_elapsed", {}).get("value", 0.0)),
            "achieved_occ_pct": float(ab_km.get("Achieved Occupancy", {}).get("value", 0.0)),
        }

    metrics[metric_key] = {
        "h4b_l2_residency": h4b,
        "profiles_summary": ncu_summary,
    }


def verify_phase3_burnin(
    ledger: CheckLedger,
    metrics: dict[str, Any],
    json_path: Path,
    metric_key: str,
) -> None:
    d = load_json(json_path, ledger, metric_key)
    if d is None:
        return
    ecc = d.get("ecc_check", {})
    nvml = d.get("nvml_steady_state_summary", {})
    prod = d.get("p384_prod", {})
    ledger.check(ecc.get("zero_uncorrected_ecc_errors") is True, f"{metric_key}:zero_ecc")
    ledger.check(int(prod.get("dp_overflow", -1)) == 0, f"{metric_key}:zero_dp_overflow")
    ledger.check(int(prod.get("inline_memcmp_passed", -1)) == 64, f"{metric_key}:memcmp_64")
    ledger.check(float(nvml.get("power_w_mean", 0.0)) > 0.0, f"{metric_key}:power_positive")
    target_s = int(d.get("target_duration_s", d.get("target_duration_s_per_curve", 0)))
    ledger.check(target_s >= 300, f"{metric_key}:target_duration_ge_300s", f"got={target_s}")

    total_ops_3curve = 0
    burnin_all = d.get("burnin_all")
    if isinstance(burnin_all, dict):
        ledger.check(burnin_all.get("all_curves_passed") is True, f"{metric_key}:burnin_all:all_curves_passed")
        ledger.check(burnin_all.get("all_inline_memcmp_passed") is True, f"{metric_key}:burnin_all:all_memcmp")
        ledger.check(int(burnin_all.get("total_dp_overflow", -1)) == 0, f"{metric_key}:burnin_all:zero_overflow")
        curves = burnin_all.get("curves", [])
        ledger.check(len(curves) == 3, f"{metric_key}:burnin_all:3_curves", f"got={len(curves)}")
        for cr in curves:
            cid = cr.get("curve", "unknown")
            ledger.check(int(cr.get("dp_overflow", -1)) == 0, f"{metric_key}:burnin_all:{cid}:zero_overflow")
            ledger.check(int(cr.get("inline_memcmp_passed", -1)) == 64, f"{metric_key}:burnin_all:{cid}:memcmp_64")
            total_ops_3curve += int(cr.get("total_ops", 0))

    metrics[metric_key] = {
        "target_duration_s": target_s,
        "zero_uncorrected_ecc_errors": bool(ecc.get("zero_uncorrected_ecc_errors")),
        "total_ops_3curve": total_ops_3curve,
        "nvml_steady_state_summary": nvml,
    }


def verify_phase3_hypothesis_verdicts(
    ledger: CheckLedger,
    metrics: dict[str, Any],
    json_path: Path,
    metric_key: str,
) -> dict[str, Any] | None:
    d = load_json(json_path, ledger, metric_key)
    if d is None:
        return None
    h3 = d.get("H3", {})
    b2 = metrics.get("phase2_buran_p384_1to1_rtx5090", {})
    b3 = metrics.get("phase3_buran_p384_1to1_maxq", {})
    if b2:
        ledger.approx(float(h3.get("s_82sm", 0.0)), float(b2["ours_1t_speedup"]), 5e-4, f"{metric_key}:h3_s_82sm_matches_p2")
    if b3:
        ledger.approx(float(h3.get("s_188sm", 0.0)), float(b3["ours_1t_speedup"]), 5e-4, f"{metric_key}:h3_s_188sm_matches_p3")
        ledger.approx(float(h3.get("r_300w_gits", 0.0)), float(b3.get("ours_1t_median_gits", b3["ours_1t_gits"])), 5e-4, f"{metric_key}:h3_r_300w_matches_p3")
    ncu = metrics.get("phase3_ncu_roofline_maxq", {}).get("h4b_l2_residency", {})
    h4b = d.get("H4", {}).get("H4b_l2_residency", {})
    if ncu and h4b:
        ncu_ch = ncu.get("champion_l2_hit_pct", {})
        v_ch = h4b.get("champion_l2_hit_pct", {})
        for cid in ("p384_1t_solinas", "ed448_1t_karatsuba", "bls381_1t_cios_w4_z6"):
            if cid in ncu_ch and cid in v_ch:
                ledger.approx(float(v_ch[cid]), float(ncu_ch[cid]), 0.015, f"{metric_key}:h4b_l2_{cid}_matches_ncu")
        if v_ch:
            ledger.approx(
                float(h4b.get("min_l2_hit_pct", 0.0)),
                min(float(x) for x in v_ch.values()),
                0.015,
                f"{metric_key}:h4b_min_l2_consistent",
            )
    metrics[metric_key] = {"h3_s_188sm": h3.get("s_188sm"), "h3_r_300w_gits": h3.get("r_300w_gits"), "h4b_min_l2": h4b.get("min_l2_hit_pct")}
    return d


def verify_phase3_common_geom_p384(
    ledger: CheckLedger,
    metrics: dict[str, Any],
    json_path: Path,
    metric_key: str,
) -> dict[str, Any] | None:
    d = load_json(json_path, ledger, metric_key)
    if d is None:
        return None
    variants = {v["id"]: v for v in d.get("variants", [])}
    pairs = {p["name"]: p for p in d.get("paired_comparisons", [])}
    for eid in ("p384_1t_solinas", "p384_1t_mont128", "p384_1t_cios"):
        v = variants.get(eid)
        ledger.check(v is not None, f"{metric_key}:{eid}:present")
        if v is not None:
            ledger.check(v.get("geometry") == "b384_k4_c1_m16", f"{metric_key}:{eid}:common_geom_b384_k4_c1_m16", f"got={v.get('geometry')}")
            ledger.check(int(v.get("local_bytes", -1)) == 0, f"{metric_key}:{eid}:zero_spill")
            ledger.check(int(v.get("total_dp_overflow", -1)) == 0, f"{metric_key}:{eid}:zero_overflow")
    for pname, exp_med in (
        ("p384_1t_solinas_vs_1t_mont128", 7.8639),
        ("p384_1t_solinas_vs_1t_cios", 79.0272),
        ("p384_1t_mont128_vs_1t_cios", 65.9751),
    ):
        pc = pairs.get(pname)
        ledger.check(pc is not None, f"{metric_key}:{pname}:present")
        if pc is not None:
            ledger.approx(float(pc["median_delta_pct"]), exp_med, 0.02, f"{metric_key}:{pname}:med_delta")
            ledger.check(int(pc["sign_test_S"]) == 12 and int(pc["sign_test_n"]) == 12, f"{metric_key}:{pname}:sign_12_12")
    metrics[metric_key] = {
        "common_geometry": "b384_k4_c1_m16",
        "solinas_gits": float(variants["p384_1t_solinas"]["median_gits"]),
        "mont128_gits": float(variants["p384_1t_mont128"]["median_gits"]),
        "cios_gits": float(variants["p384_1t_cios"]["median_gits"]),
        "sol_vs_mont128_pct": float(pairs["p384_1t_solinas_vs_1t_mont128"]["median_delta_pct"]),
        "sol_vs_cios_pct": float(pairs["p384_1t_solinas_vs_1t_cios"]["median_delta_pct"]),
    }
    return d


def verify_phase3_escape_kick_sim(
    ledger: CheckLedger,
    metrics: dict[str, Any],
    json_path: Path,
    metric_key: str,
) -> dict[str, Any] | None:
    d = load_json(json_path, ledger, metric_key)
    if d is None:
        return None
    ledger.check(d.get("schema_version") == "phase3_escape_kick_sim_v1", f"{metric_key}:schema_version")
    ledger.check(int(d.get("T", 0)) == 3008, f"{metric_key}:T_3008")
    ledger.check(int(d.get("chunk_steps", 0)) == 32 and int(d.get("brent_period", 0)) == 16, f"{metric_key}:chunk32_brent16")
    configs = d.get("configs", [])
    ledger.check(len(configs) == 6, f"{metric_key}:6_configs", f"got={len(configs)}")
    summary_cfgs: dict[str, dict[str, float]] = {}
    for cfg in configs:
        tag = f"Z{cfg['group_order']}_K{cfg['K']}"
        b = cfg["automaton_baseline_random_kick"]
        r = cfg["automaton_deterministic_kick_r13"]
        ledger.check(int(b["len2"]) == 0 and int(b["len3"]) == 0, f"{metric_key}:{tag}:base_zero_len2_len3")
        ledger.check(int(r["len2"]) == 0 and int(r["len3"]) == 0, f"{metric_key}:{tag}:r13_zero_len2_len3")
        ledger.check(
            int(b["direct_reentry_total"]) == 0 and int(b["bounceback_1hop_nonfinal"]) == 0,
            f"{metric_key}:{tag}:base_zero_reentry",
        )
        summary_cfgs[tag] = {
            "base_excess_pct": float(b["excess_pct"]),
            "r13_excess_pct": float(r["excess_pct"]),
            "r13_ci95_lo_pct": float(r["excess_ci95_lo_pct"]),
            "r13_ci95_hi_pct": float(r["excess_ci95_hi_pct"]),
            "r13_z_score": float(r["z_score"]),
            "r13_re0_pct": float(r["direct_reentry_nonfinal_rate_pct"]),
            "r13_bb1_pct": float(r["bounceback_1hop_nonfinal_rate_pct"]),
        }
    if "Z2_K64" in summary_cfgs and "Z6_K64" in summary_cfgs:
        z2 = summary_cfgs["Z2_K64"]
        z6 = summary_cfgs["Z6_K64"]
        ledger.check(z2["r13_z_score"] > 3.5, f"{metric_key}:Z2_K64_significant_excess", f"z={z2['r13_z_score']}")
        ledger.check(z2["r13_ci95_lo_pct"] <= 0.83 <= z2["r13_ci95_hi_pct"], f"{metric_key}:Z2_K64_ci95_contains_gpu_0_83")
        ledger.check(z6["r13_ci95_lo_pct"] <= 0.0 <= z6["r13_ci95_hi_pct"], f"{metric_key}:Z6_K64_ci95_spans_zero")
    metrics[metric_key] = {
        "seed": int(d.get("seed", 0)),
        "steps_per_config": int(d.get("steps_per_config", 0)),
        "configs": summary_cfgs,
    }
    return d


def verify_optional_phase3(
    ledger: CheckLedger,
    audit_idx: dict[str, dict[str, Any]],
    metrics: dict[str, Any],
    results_dir: Path,
) -> tuple[list[str], dict[str, Any]]:
    """Gracefully verify Phase 3 Max-Q JSON artifacts when present."""
    found: list[str] = []
    raw_p3: dict[str, Any] = {}
    optional_checks: list[tuple[str, str, Any, bool]] = [
        ("phase3_fields_maxq.json", "phase3_fields_maxq", verify_phase1_fields, False),
        ("phase3_walks_maxq.json", "phase3_walks_maxq", verify_phase2_walks, True),
        ("phase3_common_geom_p384_maxq.json", "phase3_common_geom_p384_maxq", verify_phase3_common_geom_p384, False),
        ("phase3_abc_overhead_maxq.json", "phase3_abc_overhead_maxq", verify_phase2_abc, True),
        ("phase3_cycles_z2_vs_z6_maxq.json", "phase3_cycles_z2_vs_z6_maxq", verify_phase2_cycles, False),
        ("phase3_cycles_prospective_t3008_maxq.json", "phase3_cycles_prospective_t3008_maxq", verify_phase2_cycles, False),
        ("phase3_escape_kick_sim.json", "phase3_escape_kick_sim", verify_phase3_escape_kick_sim, False),
        ("phase3_ed448_k256_recheck_maxq.json", "phase3_ed448_k256_recheck_maxq", verify_phase2_ed448_k256_recheck, False),
        ("phase3_buran_p384_1to1_maxq.json", "phase3_buran_p384_1to1_maxq", verify_phase2_buran, True),
        ("phase3_kangaroo_maxq.json", "phase3_kangaroo_maxq", verify_phase2_kangaroo, False),
        ("phase3_kangaroo_holdout64_maxq.json", "phase3_kangaroo_holdout64_maxq", verify_phase2_kangaroo, False),
        ("phase3_ncu_roofline_maxq.json", "phase3_ncu_roofline_maxq", verify_phase3_ncu, False),
        ("phase3_burnin_maxq.json", "phase3_burnin_maxq", verify_phase3_burnin, False),
        ("phase3_cpu_baseline_workstation.json", "phase3_cpu_baseline_workstation", verify_cpu_baseline, False),
        ("phase3_hypothesis_verdicts.json", "phase3_hypothesis_verdicts", verify_phase3_hypothesis_verdicts, False),
    ]
    for fname, mkey, fn, needs_audit in optional_checks:
        p = results_dir / fname
        if p.is_file():
            found.append(fname)
            if needs_audit:
                res = fn(ledger, audit_idx, metrics, p, mkey)
            else:
                res = fn(ledger, metrics, p, mkey)
            if res is not None:
                raw_p3[mkey] = res
    return found, raw_p3


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify cross-file numerical integrity for Paper #3 tables & figures.")
    ap.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Directory containing archived Phase 0-3 JSON artifacts (default: results/).",
    )
    ap.add_argument(
        "--write-metrics",
        nargs="?",
        const=str(DEFAULT_METRICS_OUT),
        default=None,
        help=f"Write deterministic verified metrics JSON (default: {DEFAULT_METRICS_OUT.relative_to(ROOT).as_posix()}).",
    )
    ap.add_argument(
        "--check-tex",
        nargs="?",
        const=str(DEFAULT_PAPER_DIR),
        default=None,
        help="Read-only exhaustive numeric verification of manuscript .tex files under paper/sections & paper/tables.",
    )
    args = ap.parse_args(argv)
    results_dir = args.results_dir.expanduser().resolve()

    ledger = CheckLedger()
    metrics: dict[str, Any] = {
        "schema_version": "paper3_verified_metrics_v1",
        "source_results_dir": "results",
    }

    verify_phase0(ledger, metrics, results_dir)
    verify_phase1_gate1(ledger, metrics, results_dir)
    p1_idx = verify_phase1_ptxas(ledger, metrics, results_dir)
    verify_phase1_fields(ledger, metrics, results_dir / "phase1_fields_rtx5090_laptop.json", "phase1_fields_rtx5090_laptop")
    verify_phase2_gate2(ledger, metrics, results_dir)
    audit_idx = load_phase2_audit_index(ledger, metrics, results_dir)
    verify_phase2_walks(ledger, audit_idx, metrics, results_dir / "phase2_walks_rtx5090_laptop.json", "phase2_walks_rtx5090_laptop")
    verify_phase2_abc(ledger, audit_idx, metrics, results_dir / "phase2_abc_overhead_rtx5090.json", "phase2_abc_overhead_rtx5090")
    cycles_raw = verify_phase2_cycles(ledger, metrics, results_dir / "phase2_cycles_z2_vs_z6_rtx5090.json", "phase2_cycles_z2_vs_z6_rtx5090")
    verify_phase2_buran(ledger, audit_idx, metrics, results_dir / "phase2_buran_p384_1to1_rtx5090.json", "phase2_buran_p384_1to1_rtx5090")
    kang_raw = verify_phase2_kangaroo(ledger, metrics, results_dir / "phase2_kangaroo_rtx5090.json", "phase2_kangaroo_rtx5090")
    kang_ext56_path = results_dir / "phase2_kangaroo_rtx5090_ext56.json"
    kang_ext56_raw = (
        verify_phase2_kangaroo(ledger, metrics, kang_ext56_path, "phase2_kangaroo_rtx5090_ext56")
        if kang_ext56_path.is_file()
        else None
    )
    ed448_recheck_path = results_dir / "phase2_ed448_k256_recheck_rtx5090.json"
    if ed448_recheck_path.is_file():
        verify_phase2_ed448_k256_recheck(ledger, metrics, ed448_recheck_path, "phase2_ed448_k256_recheck_rtx5090")
    verify_cpu_baseline(ledger, metrics, results_dir / "phase2_cpu_baseline_ryzen_hx370.json", "phase2_cpu_baseline_ryzen_hx370")
    prim_raw = verify_phase2_primality_cm(ledger, metrics, results_dir)
    sb_raw = verify_phase2_security_bounds(ledger, metrics, results_dir)

    p3_found, p3_raw = verify_optional_phase3(ledger, audit_idx, metrics, results_dir)
    metrics["phase3_artifacts_verified"] = p3_found

    if args.check_tex is not None:
        raw_ctx = {
            "p1_idx": p1_idx,
            "audit_idx": audit_idx,
            "cycles_raw": cycles_raw,
            "kangaroo_raw": kang_raw,
            "kangaroo_ext56_raw": kang_ext56_raw,
            "primality_cm": prim_raw,
            "security_bounds": sb_raw,
            "phase3_cycles_raw": p3_raw.get("phase3_cycles_z2_vs_z6_maxq"),
            "phase3_buran_raw": p3_raw.get("phase3_buran_p384_1to1_maxq"),
        }
        check_tex_anchors(ledger, metrics, Path(args.check_tex), raw_ctx)

    metrics["verification_summary"] = {
        "checks_passed": ledger.passed,
        "checks_failed": ledger.failed,
        "checks_total": ledger.total,
        "all_passed": ledger.all_passed,
    }

    if args.write_metrics is not None and ledger.all_passed:
        out_path = Path(args.write_metrics)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"[METRICS] Wrote canonical verified metrics -> {out_path}")

    for fail in ledger.failures:
        print(f"FAIL: {fail}", file=sys.stderr)

    status = "PASS" if ledger.all_passed else "FAIL"
    print(
        f"[VERIFY_PAPER_TABLES] {status}: {ledger.passed}/{ledger.total} checks passed "
        f"(failed={ledger.failed}, phase3_optional={len(p3_found)}, optimize={sys.flags.optimize})"
    )
    return 0 if ledger.all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
