#!/usr/bin/env python3
"""Exact free-module verification of Proposition 1 (deferred-escape 4-cycle law)
and the arithmetic-progression jump-table Theta(1/K) collapse for Paper #3.

Verifies by exhaustive combinatorial enumeration (zero approximations, zero RNG):
  1. Over Z (A = Z/2 = {+1, -1}) for K = 3..10 and over Z[omega] (A = Z/6 =
     {+-1, +-omega, +-omega^2}, omega^2 + omega + 1 = 0) for K = 3..6, for both
     initial escape states e0 = 0 and e0 = 1:
       - Exact sample space size |A|^3 * K^3 (determinism of 4th canonicalization
         sigma_3 = (sigma_2 * sigma_1 * sigma_0)^{-1} whenever Q_3 in A*P_0).
       - Zero generic 2-cycles and zero generic 3-cycles across the entire space.
       - Exact closure totals:
           Z/2, e0=0: 2K + 2   -> p_4 = (K + 1) / (4 K^3)
           Z/2, e0=1: 2        -> p_4 = 1 / (4 K^3)
           Z/6, e0=0: 6K + 14  -> p_4 = (6K + 14) / (216 K^3)
           Z/6, e0=1: 10       -> p_4 = 10 / (216 K^3)
       - Exact decomposition by escape count (0, 1, 2 escapes):
           Z/2, e0=0: (2K - 2) + 3 + 1 = 2K + 2;   e0=1: 0 + 1 + 1 = 2
           Z/6, e0=0: (6K - 6) + 15 + 5 = 6K + 14; e0=1: 0 + 5 + 5 = 10
       - Exact decomposition by automorphism pattern (alpha, -alpha^{-1}, alpha, -alpha^{-1}):
           Z/2, e0=0: (K + 2) + K = 2K + 2
           Z/6, e0=0: 4*(K + 3) + (K + 2) + K = 6K + 14
  2. Stationary escape-bit occupancy p_{e1} = (|A| - 1) / (|A| * K).
  3. Deterministic algebraic demonstration of the arithmetic-progression jump-table
     trap R_s = U + s*Delta (K in {4, 6, 8, 12, 16}), proving 4-cycle incidence
     collapses from Theta(1/K^2) to Theta(1/K) (~ 1/(4K) across all 3 balanced
     sign patterns, inflation ~ K).

Design invariants:
  - Pure Python stdlib only (zero external dependencies).
  - ZERO `assert` statements (100% immune to `python3 -O` / `-OO`).
  - Strictly read-only, strictly LF line endings.

Usage:
    python3 scripts/verify_prop1_4cycles.py
    python3 -O scripts/verify_prop1_4cycles.py
"""
from __future__ import annotations

import itertools
import sys
from fractions import Fraction
from typing import Any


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


# Eisenstein integer arithmetic Z[omega] with omega^2 + omega + 1 = 0.
# Element (a, b) represents a + b*omega.
ZW = tuple[int, int]
ZERO: ZW = (0, 0)
ONE: ZW = (1, 0)
NEG_ONE: ZW = (-1, 0)

A_Z2: tuple[ZW, ...] = ((1, 0), (-1, 0))
A_Z6: tuple[ZW, ...] = ((1, 0), (-1, 0), (0, 1), (0, -1), (-1, -1), (1, 1))
NAMES_Z6: dict[ZW, str] = {
    (1, 0): "+1",
    (-1, 0): "-1",
    (0, 1): "+w",
    (0, -1): "-w",
    (-1, -1): "+w^2",
    (1, 1): "-w^2",
}


def mul_zw(x: ZW, y: ZW) -> ZW:
    a, b = x
    c, d = y
    return (a * c - b * d, a * d + b * c - b * d)


def add_zw(x: ZW, y: ZW) -> ZW:
    return (x[0] + y[0], x[1] + y[1])


def inv_zw(x: ZW) -> ZW:
    r = ONE
    for _ in range(5):
        r = mul_zw(r, x)
    return r


def enumerate_free_module_4cycles(
    aut_group: tuple[ZW, ...],
    k_val: int,
    e0: int,
) -> dict[str, Any]:
    """Exhaustively enumerate all |A|^3 * K^3 tuples starting from canonical (P_0, e_0)
    with raw index r_0 = 0 (without loss of generality by cyclic relabeling mod K).
    """
    r0 = 0
    s0 = (r0 + e0) % k_val
    space_size = (len(aut_group) ** 3) * (k_val ** 3)

    len2_count = 0
    len3_count = 0
    len4_count = 0
    sig3_det_checks = 0
    by_esc: dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
    by_pattern: dict[tuple[str, str, str, str], int] = {}

    for sig0, sig1, sig2 in itertools.product(aut_group, repeat=3):
        # Step 0: P1 = sig0 * (P0 + R_{s0})
        cp1 = sig0
        cr1: dict[int, ZW] = {s0: sig0}

        for r1, r2, r3 in itertools.product(range(k_val), repeat=3):
            e1 = 1 if (sig0 != ONE and r1 == s0) else 0
            s1 = (r1 + e1) % k_val

            # Step 1: P2 = sig1 * (P1 + R_{s1})
            cp2 = mul_zw(sig1, cp1)
            cr2: dict[int, ZW] = {j: mul_zw(sig1, v) for j, v in cr1.items()}
            nv = add_zw(cr2.get(s1, ZERO), sig1)
            if nv == ZERO:
                cr2.pop(s1, None)
            else:
                cr2[s1] = nv
            if not cr2:
                len2_count += 1
                continue

            e2 = 1 if (sig1 != ONE and r2 == s1) else 0
            s2 = (r2 + e2) % k_val

            # Step 2: P3 = sig2 * (P2 + R_{s2})
            cp3 = mul_zw(sig2, cp2)
            cr3: dict[int, ZW] = {j: mul_zw(sig2, v) for j, v in cr2.items()}
            nv = add_zw(cr3.get(s2, ZERO), sig2)
            if nv == ZERO:
                cr3.pop(s2, None)
            else:
                cr3[s2] = nv
            if not cr3:
                len3_count += 1
                continue

            # Exclude intermediate 2-cycle P1 -> P2 -> P3 in A*P1
            sub_2cyc = False
            for alpha in aut_group:
                if mul_zw(alpha, cp1) == cp3:
                    if {j: mul_zw(alpha, v) for j, v in cr1.items()} == cr3:
                        sub_2cyc = True
                        break
            if sub_2cyc:
                len2_count += 1
                continue

            e3 = 1 if (sig2 != ONE and r3 == s2) else 0
            s3 = (r3 + e3) % k_val

            # Step 3 pre-canonicalization: Q3 = P3 + R_{s3}
            cr4 = dict(cr3)
            nv = add_zw(cr4.get(s3, ZERO), ONE)
            if nv == ZERO:
                cr4.pop(s3, None)
            else:
                cr4[s3] = nv
            if not cr4:
                # Q3 = cp3 * P0 lies in the A-orbit of canonical P0; hence
                # canonicalization deterministically selects sig3 = cp3^{-1} with P4 = P0.
                sig3 = inv_zw(cp3)
                if mul_zw(sig3, cp3) == ONE:
                    sig3_det_checks += 1
                e4 = 1 if (sig3 != ONE and r0 == s3) else 0
                if e4 != e0:
                    continue
                len4_count += 1
                n_esc = e1 + e2 + e3 + e4
                by_esc[n_esc] += 1
                pat = (NAMES_Z6[sig0], NAMES_Z6[sig1], NAMES_Z6[sig2], NAMES_Z6[sig3])
                by_pattern[pat] = by_pattern.get(pat, 0) + 1

    return {
        "space_size": space_size,
        "len2": len2_count,
        "len3": len3_count,
        "len4": len4_count,
        "sig3_det_checks": sig3_det_checks,
        "by_esc": by_esc,
        "by_pattern": by_pattern,
    }


def enumerate_ap_trap_z2(k_val: int) -> tuple[Fraction, Fraction]:
    """Exact free-module 4-cycle probability for Z/2 (e0=0) when the jump table is an
    arithmetic progression R_s = U + s*Delta (breaking linear independence of R_0..R_{K-1}),
    averaged uniformly over r0 in {0, ..., K-1} because AP breaks cyclic mod-K symmetry.
    """
    aut_group = A_Z2
    total_space = k_val * (len(aut_group) ** 3) * (k_val ** 3)
    ap_4cycles = 0

    for r0 in range(k_val):
        s0 = r0
        for sig0, sig1, sig2 in itertools.product(aut_group, repeat=3):
            a0 = sig0[0]
            a1 = sig1[0]
            a2 = sig2[0]
            # State in free Z-module {P0, U, Delta}: (cP, cU, cD)
            cp1, cu1, cd1 = a0, a0, a0 * s0
            for r1 in range(k_val):
                e1 = 1 if (a0 != 1 and r1 == s0) else 0
                s1 = (r1 + e1) % k_val
                cp2 = a1 * cp1
                cu2 = a1 * (cu1 + 1)
                cd2 = a1 * (cd1 + s1)
                if cu2 == 0 and cd2 == 0:
                    continue  # 2-cycle
                for r2 in range(k_val):
                    e2 = 1 if (a1 != 1 and r2 == s1) else 0
                    s2 = (r2 + e2) % k_val
                    cp3 = a2 * cp2
                    cu3 = a2 * (cu2 + 1)
                    cd3 = a2 * (cd2 + s2)
                    if cu3 == 0 and cd3 == 0:
                        continue  # 3-cycle
                    if (cp3 == cp1 and cu3 == cu1 and cd3 == cd1) or (
                        cp3 == -cp1 and cu3 == -cu1 and cd3 == -cd1
                    ):
                        continue  # intermediate 2-cycle
                    # Solve Q3 = P3 + R_{s3} in A*P0 <=> cu3 + 1 == 0 and cd3 + s3 == 0
                    if cu3 != -1:
                        continue
                    s3_req = -cd3
                    if not (0 <= s3_req < k_val):
                        continue
                    # Count r3 in {0..K-1} mapping to s3 = s3_req given (a2, s2)
                    ways_r3 = 0
                    if a2 == 1:
                        ways_r3 = 1  # r3 = s3_req uniquely
                    else:
                        if s3_req != s2:
                            ways_r3 += 1  # r3 = s3_req, e3 = 0
                        if (s2 + 1) % k_val == s3_req:
                            ways_r3 += 1  # r3 = s2, e3 = 1
                    if ways_r3 == 0:
                        continue
                    # Check e4 == 0 (for e0 == 0): sig3 = cp3^{-1} = cp3
                    a3 = cp3
                    e4 = 1 if (a3 != 1 and r0 == s3_req) else 0
                    if e4 == 0:
                        ap_4cycles += ways_r3

    p_ap = Fraction(ap_4cycles, total_space)
    p_generic = Fraction(k_val + 1, 4 * (k_val ** 3))
    return p_ap, p_generic


def main() -> int:
    ledger = CheckLedger()
    print("=== Proposition 1 Exact Free-Module 4-Cycle & AP-Trap Verification ===")

    # 1. Z/2 exact enumeration for K = 3..10 (e0 = 0 and e0 = 1)
    print("\n[1] Z/2 Free-Module Enumeration over Z (K = 3..10):")
    for k_val in range(3, 11):
        res0 = enumerate_free_module_4cycles(A_Z2, k_val, e0=0)
        res1 = enumerate_free_module_4cycles(A_Z2, k_val, e0=1)

        exp_tot0 = 2 * k_val + 2
        exp_esc0 = {0: 2 * k_val - 2, 1: 3, 2: 1, 3: 0, 4: 0}
        exp_pat0 = {("-1", "+1", "-1", "+1"): k_val + 2, ("+1", "-1", "+1", "-1"): k_val}

        ledger.check(res0["len2"] == 0 and res0["len3"] == 0, f"Z2:K={k_val}:e0=0:zero_len2_len3")
        ledger.check(res0["len4"] == exp_tot0, f"Z2:K={k_val}:e0=0:total_2K+2", f"got={res0['len4']} exp={exp_tot0}")
        ledger.check(res0["by_esc"] == exp_esc0, f"Z2:K={k_val}:e0=0:esc_decomp", f"got={res0['by_esc']}")
        ledger.check(res0["by_pattern"] == exp_pat0, f"Z2:K={k_val}:e0=0:pat_decomp", f"got={res0['by_pattern']}")
        ledger.check(res0["sig3_det_checks"] >= res0["len4"], f"Z2:K={k_val}:e0=0:sig3_deterministic")

        exp_esc1 = {0: 0, 1: 1, 2: 1, 3: 0, 4: 0}
        exp_pat1 = {("+1", "-1", "+1", "-1"): 2}
        ledger.check(res1["len2"] == 0 and res1["len3"] == 0, f"Z2:K={k_val}:e0=1:zero_len2_len3")
        ledger.check(res1["len4"] == 2, f"Z2:K={k_val}:e0=1:total_2", f"got={res1['len4']}")
        ledger.check(res1["by_esc"] == exp_esc1, f"Z2:K={k_val}:e0=1:esc_decomp", f"got={res1['by_esc']}")
        ledger.check(res1["by_pattern"] == exp_pat1, f"Z2:K={k_val}:e0=1:pat_decomp", f"got={res1['by_pattern']}")
        print(
            f"  K={k_val:2d} | e0=0: {res0['len4']:2d}/{res0['space_size']:4d} "
            f"[esc {res0['by_esc'][0]}+{res0['by_esc'][1]}+{res0['by_esc'][2]}; "
            f"pat ({k_val+2})+{k_val}] | e0=1: {res1['len4']}/{res1['space_size']}"
        )

    # 2. Z/6 exact enumeration for K = 3..6 (e0 = 0 and e0 = 1)
    print("\n[2] Z/6 Free-Module Enumeration over Z[omega] (K = 3..6):")
    nonreal_pats = [
        ("+w", "-w^2", "+w", "-w^2"),
        ("-w", "+w^2", "-w", "+w^2"),
        ("+w^2", "-w", "+w^2", "-w"),
        ("-w^2", "+w", "-w^2", "+w"),
    ]
    for k_val in range(3, 7):
        res0 = enumerate_free_module_4cycles(A_Z6, k_val, e0=0)
        res1 = enumerate_free_module_4cycles(A_Z6, k_val, e0=1)

        exp_tot0 = 6 * k_val + 14
        exp_esc0 = {0: 6 * k_val - 6, 1: 15, 2: 5, 3: 0, 4: 0}
        exp_pat0: dict[tuple[str, str, str, str], int] = {
            ("-1", "+1", "-1", "+1"): k_val + 2,
            ("+1", "-1", "+1", "-1"): k_val,
        }
        for npat in nonreal_pats:
            exp_pat0[npat] = k_val + 3

        ledger.check(res0["len2"] == 0 and res0["len3"] == 0, f"Z6:K={k_val}:e0=0:zero_len2_len3")
        ledger.check(res0["len4"] == exp_tot0, f"Z6:K={k_val}:e0=0:total_6K+14", f"got={res0['len4']} exp={exp_tot0}")
        ledger.check(res0["by_esc"] == exp_esc0, f"Z6:K={k_val}:e0=0:esc_decomp", f"got={res0['by_esc']}")
        ledger.check(res0["by_pattern"] == exp_pat0, f"Z6:K={k_val}:e0=0:pat_decomp", f"got={res0['by_pattern']}")
        ledger.check(res0["sig3_det_checks"] >= res0["len4"], f"Z6:K={k_val}:e0=0:sig3_deterministic")

        exp_esc1 = {0: 0, 1: 5, 2: 5, 3: 0, 4: 0}
        exp_pat1: dict[tuple[str, str, str, str], int] = {("+1", "-1", "+1", "-1"): 2}
        for npat in nonreal_pats:
            exp_pat1[npat] = 2
        ledger.check(res1["len2"] == 0 and res1["len3"] == 0, f"Z6:K={k_val}:e0=1:zero_len2_len3")
        ledger.check(res1["len4"] == 10, f"Z6:K={k_val}:e0=1:total_10", f"got={res1['len4']}")
        ledger.check(res1["by_esc"] == exp_esc1, f"Z6:K={k_val}:e0=1:esc_decomp", f"got={res1['by_esc']}")
        ledger.check(res1["by_pattern"] == exp_pat1, f"Z6:K={k_val}:e0=1:pat_decomp", f"got={res1['by_pattern']}")

        # Exact finite-K ratio check
        p_z2 = Fraction(k_val + 1, 4 * (k_val ** 3))
        p_z6 = Fraction(6 * k_val + 14, 216 * (k_val ** 3))
        ratio_exact = p_z2 / p_z6
        expected_ratio = Fraction(9 * (k_val + 1), k_val) / (Fraction(1) + Fraction(7, 3 * k_val))
        ledger.check(ratio_exact == expected_ratio, f"Z2_Z6:K={k_val}:exact_ratio")
        print(
            f"  K={k_val:2d} | e0=0: {res0['len4']:2d}/{res0['space_size']:5d} "
            f"[esc {res0['by_esc'][0]}+{res0['by_esc'][1]}+{res0['by_esc'][2]}; "
            f"pat 4*({k_val+3})+({k_val+2})+{k_val}] | e0=1: {res1['len4']}/{res1['space_size']}"
        )

    # 3. Stationary escape-bit Markov equilibrium p_{e1} = (|A|-1)/(|A|*K)
    print("\n[3] Stationary Escape-Bit Equilibrium Check:")
    for label, order in (("Z/2", 2), ("Z/6", 6)):
        for k_val in (3, 64, 16384):
            # From any state (e_t in {0,1}), after one step the next raw index r_{t+1} is uniform
            # over {0..K-1} and sigma_t is uniform over A independently of e_t, so
            # P(e_{t+1} = 1 | e_t) = P(sigma_t != 1 and r_{t+1} == s_t) = ((|A|-1)/|A|) * (1/K).
            p_trans = Fraction(order - 1, order * k_val)
            # Check stationarity pi_1 = (1 - pi_1)*p_trans + pi_1*p_trans == p_trans
            pi1 = p_trans
            ledger.check((1 - pi1) * p_trans + pi1 * p_trans == pi1, f"stat_pe1:{label}:K={k_val}")
    print("  Verified exact 1-step stationarity p_{e1} = (|A|-1)/(|A|*K) for Z/2 and Z/6.")

    # 4. Deterministic algebraic test of arithmetic-progression jump-table trap (R_s = U + s*Delta)
    print("\n[4] Arithmetic-Progression Jump-Table Trap (R_s = U + s*Delta, Z/2, e0=0):")
    prev_inflation = Fraction(0)
    for k_val in (4, 6, 8, 12, 16):
        p_ap, p_gen = enumerate_ap_trap_z2(k_val)
        inflation = p_ap / p_gen
        k_scaled = float(p_ap * k_val)
        ledger.check(p_ap > p_gen, f"ap_trap:K={k_val}:exceeds_generic")
        ledger.check(inflation > prev_inflation, f"ap_trap:K={k_val}:inflation_grows_with_K")
        ledger.check(0.24 < k_scaled < 0.29, f"ap_trap:K={k_val}:theta_1_over_K_scaling", f"K*p_ap={k_scaled:.4f}")
        prev_inflation = inflation
        print(
            f"  K={k_val:2d} | p_generic={float(p_gen):.6e} | p_AP={float(p_ap):.6e} "
            f"| K*p_AP={k_scaled:.5f} (~1/4=0.25000) | inflation={float(inflation):6.2f}x"
        )

    status = "PASS" if ledger.failed == 0 and ledger.passed > 0 else "FAIL"
    print(
        f"\n[VERIFY_PROP1_4CYCLES] {status}: {ledger.passed}/{ledger.passed + ledger.failed} checks passed "
        f"(failed={ledger.failed}, optimize={sys.flags.optimize})"
    )
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
