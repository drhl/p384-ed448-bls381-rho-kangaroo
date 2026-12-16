#!/usr/bin/env python3
"""Generate formal Atkin-Morain ECPP primality & exact CM discriminant certificates.

Runs single-threaded using PARI/GP via `cypari` (installed in a temporary venv outside
the repo, e.g. `/var/tmp/p384_ecpp_venv`) to generate deterministic, machine-verifiable
certificates for all Paper #3 curve primes and CM discriminant prime factors:

  Core curve primes (8/8 formally proved, zero MR-50 remaining):
    1. NIST P-384 `p_384` (384b)         -> Atkin-Morain ECPP + recursive Pratt base
    2. NIST P-384 `n_384` (384b)         -> Atkin-Morain ECPP + recursive Pratt base
    3. NIST P-384 `twist_384` (385b)     -> Atkin-Morain ECPP + recursive Pratt base
    4. Ed448 `p_448` (448b)              -> Deterministic BLS N+1 (Phase 0)
    5. Ed448 `l_448` (446b)              -> Atkin-Morain ECPP + recursive Pratt base
    6. Ed448 `twist_448` (447b, q_447)   -> Atkin-Morain ECPP + recursive Pratt base
    7. BLS12-381 `p_381` (381b)          -> Atkin-Morain ECPP + recursive Pratt base
    8. BLS12-381 `r_255` (255b)          -> Deterministic recursive Pratt N-1 (Phase 0)

  Exact fundamental CM discriminant prime factors (3/3 curves formally proved):
    - NIST P-384:  Delta = -17299349 * q2(98b) * q3(265b), conductor f=1, D_CM = Delta
      (exact trial division for 17299349 + ECPP for q2 and q3)
    - Ed448:       Delta = 2^2 * (-5 * 7 * q443(443b)), conductor f=2, D_CM = -35 * q443
      (exact trial division for 5, 7 + ECPP for q443)
    - BLS12-381:   Delta = -3 * f^2, f = (1 - u)*(2*u^2 - 1)/3, D_CM = -3 (exact identity)

Every ECPP chain terminates in a recursive deterministic Pratt N-1 certificate down to
exact trial division (<= 10^8), so `scripts/verify_primality_certs.py` verifies 100% of
the proofs in pure Python stdlib with ZERO external dependencies and ZERO heuristics.

Safety & determinism guarantees:
  - ZERO `assert` statements (100% immune to `python -O`).
  - Strictly single-threaded (`pari.default('nbthreads', 1)`).
  - Deterministic PARI RNG seed (`pari.setrand(20261215)`), no timestamps in JSON.
  - Read-only by default: compares against archived `results/phase2_primality_cm_certs.json`
    unless `--write` or `--out <path>` is explicitly specified.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE_JSON = ROOT / "results" / "phase2_primality_cm_certs.json"

PARI_RAND_SEED = 20261215
TRIAL_DIV_LIMIT = 100_000_000

# ---------------------------------------------------------------------------
# Exact Curve Parameters (matching scripts/verify_curves_384_448.py bit-exact)
# ---------------------------------------------------------------------------

# 1. NIST P-384 (secp384r1)
P384_P = (1 << 384) - (1 << 128) - (1 << 96) + (1 << 32) - 1
P384_A = P384_P - 3
P384_B = 0xB3312FA7E23EE7E4988E056BE3F82D19181D9C6EFE8141120314088F5013875AC656398D8A2ED19D2A85C8EDD3EC2AEF
P384_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFC7634D81F4372DDF581A0DB248B0A77AECEC196ACCC52973
P384_TWIST = 2 * (P384_P + 1) - P384_N
P384_TRACE = P384_P + 1 - P384_N
P384_DELTA = P384_TRACE * P384_TRACE - 4 * P384_P
# Exact complete prime factorization of -P384_DELTA (verified directly):
P384_CM_Q1 = 17299349
P384_CM_Q2 = 295429921339288635355502201959
P384_CM_Q3 = 30461532566489734432033897907025322605647670983785646081730729521647935009277217

# 2. Ed448 Goldilocks (RFC 7748 / RFC 8032)
ED448_P = (1 << 448) - (1 << 224) - 1
ED448_L = (1 << 446) - 13818066809895115352007386748515426880336692474882178609894547503885
ED448_COFACTOR = 4
ED448_D = (-39081) % ED448_P
ED448_GROUP_ORDER = ED448_COFACTOR * ED448_L
ED448_TWIST_ORDER = 2 * (ED448_P + 1) - ED448_GROUP_ORDER
ED448_TWIST_PRIME = ED448_TWIST_ORDER // 4
ED448_TRACE = ED448_P + 1 - ED448_GROUP_ORDER
ED448_DELTA = ED448_TRACE * ED448_TRACE - 4 * ED448_P
ED448_CM_Q443 = (-ED448_DELTA) // (4 * 5 * 7)

# 3. BLS12-381 G1
BLS_U = -0xD201000000010000
BLS_P = 0x1A0111EA397FE69A4B1BA7B6434BACD764774B84F38512BF6730D2A0F6B0F6241EABFFFEB153FFFFB9FEFFFFFFFFAAAB
BLS_R = 0x73EDA753299D7D483339D80809A1D80553BDA402FFFE5BFEFFFFFFFF00000001
BLS_A = 0
BLS_B = 4
BLS_H1 = ((BLS_U - 1) ** 2) // 3
BLS_GROUP_ORDER = BLS_H1 * BLS_R
BLS_TRACE = BLS_P + 1 - BLS_GROUP_ORDER
BLS_DELTA = BLS_TRACE * BLS_TRACE - 4 * BLS_P
BLS_CM_CONDUCTOR = ((1 - BLS_U) * (2 * BLS_U * BLS_U - 1)) // 3
BLS_R_MINUS_1_FACTORS: list[tuple[int, int]] = [
    (2, 32),
    (3, 1),
    (11, 1),
    (19, 1),
    (10177, 1),
    (125527, 1),
    (859267, 1),
    (906349, 2),
    (2508409, 1),
    (2529403, 1),
    (52437899, 1),
    (254760293, 2),
]


class ProofGenerationError(RuntimeError):
    """Raised when certificate generation or sanity verification fails."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ProofGenerationError(message)


def fmt_hex(n: int) -> str:
    if n < 0:
        return f"-0x{-n:x}"
    return f"0x{n:x}"


def is_prime_trial_exact(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    d = 5
    limit = math.isqrt(n)
    while d <= limit:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def j_invariant_sw(a: int, b: int, p: int) -> int:
    num = (1728 * 4 * pow(a, 3, p)) % p
    den = (4 * pow(a, 3, p) + 27 * pow(b, 2, p)) % p
    require(den != 0, "Singular elliptic curve (4a^3 + 27b^2 == 0 mod p)")
    return (num * pow(den, -1, p)) % p


def ed448_sw_coeffs() -> tuple[int, int]:
    p = ED448_P
    inv_1_minus_d = pow((1 - ED448_D) % p, -1, p)
    a_mont = (2 * (1 + ED448_D) * inv_1_minus_d) % p
    b_mont = (4 * inv_1_minus_d) % p
    inv_b = pow(b_mont, -1, p)
    inv_3 = pow(3, -1, p)
    inv_27 = pow(27, -1, p)
    a_sw = ((3 - a_mont * a_mont) * inv_3 * inv_b * inv_b) % p
    b_sw = ((2 * pow(a_mont, 3, p) - 9 * a_mont) * inv_27 * pow(inv_b, 3, p)) % p
    return a_sw, b_sw


def build_pratt_cert_recursive(n: int, pari: Any) -> dict[str, Any]:
    """Build a deterministic recursive Pratt N-1 certificate down to trial division <= 10^8."""
    require(n >= 2, f"Pratt target must be >= 2, got {n}")
    if n <= TRIAL_DIV_LIMIT:
        require(is_prime_trial_exact(n), f"Base integer {n} failed exact trial division")
        return {
            "method": "exact_trial_division",
            "n_hex": fmt_hex(n),
            "bits": n.bit_length(),
        }

    require((n & 1) == 1, f"Pratt requires odd N > 2, got {n}")
    fac = pari.factor(n - 1)
    factors: list[tuple[int, int]] = [
        (int(pr), int(ex)) for pr, ex in zip(fac[0], fac[1])
    ]
    prod = 1
    for q, e in factors:
        prod *= q ** e
    require(prod == n - 1, f"PARI factorization product != N-1 for {n}")

    witness = None
    for cand in range(2, 1000):
        if pow(cand, n - 1, n) == 1 and all(
            pow(cand, (n - 1) // q, n) != 1 for q, _ in factors
        ):
            witness = cand
            break
    require(witness is not None, f"Failed to find Pratt primitive root witness for {n}")

    subcerts: dict[str, Any] = {}
    for q, _ in factors:
        if q > TRIAL_DIV_LIMIT:
            subcerts[fmt_hex(q)] = build_pratt_cert_recursive(q, pari)
        else:
            require(is_prime_trial_exact(q), f"Small Pratt factor {q} is not prime")

    out: dict[str, Any] = {
        "method": "deterministic_pratt_n_minus_1",
        "n_hex": fmt_hex(n),
        "bits": n.bit_length(),
        "witness_a": int(witness),
        "n_minus_1_factors": [[fmt_hex(q), e] for q, e in factors],
    }
    if subcerts:
        out["subcertificates"] = subcerts
    return out


def build_ecpp_cert(name: str, target_n: int, pari: Any) -> dict[str, Any]:
    """Generate and structurally validate a PARI Atkin-Morain ECPP certificate."""
    raw = pari.primecert(target_n)
    require(int(pari.primecertisvalid(raw)) == 1, f"PARI rejected own ECPP cert for {name}")
    n_steps = len(raw)
    require(n_steps >= 1, f"Unexpected empty ECPP cert for {name}")

    steps: list[dict[str, Any]] = []
    cur_expected_n = target_n
    last_q = 0

    for idx in range(n_steps):
        entry = raw[idx]
        require(len(entry) == 5, f"{name} step {idx + 1}: expected 5-tuple, got {len(entry)}")
        n_i = int(entry[0])
        t_i = int(entry[1])
        s_i = int(entry[2])
        a_i = int(entry[3]) % n_i
        pt = entry[4]
        require(len(pt) == 2, f"{name} step {idx + 1}: expected affine point [x, y]")
        px_i = int(pt[0]) % n_i
        py_i = int(pt[1]) % n_i

        require(n_i == cur_expected_n, f"{name} step {idx + 1}: chain N mismatch")
        m_i = n_i + 1 - t_i
        require(s_i >= 1 and m_i % s_i == 0, f"{name} step {idx + 1}: s does not divide m")
        q_i = m_i // s_i
        b_i = (py_i * py_i - px_i * px_i * px_i - a_i * px_i) % n_i

        # Exact integer Goldwasser-Kilian bound: q > (N^{1/4} + 1)^2
        require(
            q_i > 1 and (q_i + 1) ** 2 > n_i and ((q_i - 1) ** 2 + n_i) ** 2 > 4 * (q_i + 1) ** 2 * n_i,
            f"{name} step {idx + 1}: q <= (N^(1/4) + 1)^2",
        )
        disc_i = (4 * pow(a_i, 3, n_i) + 27 * pow(b_i, 2, n_i)) % n_i
        require(math.gcd(disc_i, n_i) == 1, f"{name} step {idx + 1}: singular curve mod N")

        steps.append(
            {
                "step": idx + 1,
                "n_bits": n_i.bit_length(),
                "q_bits": q_i.bit_length(),
                "N_hex": fmt_hex(n_i),
                "t_hex": fmt_hex(t_i),
                "s_hex": fmt_hex(s_i),
                "m_hex": fmt_hex(m_i),
                "q_hex": fmt_hex(q_i),
                "a_hex": fmt_hex(a_i),
                "b_hex": fmt_hex(b_i),
                "Px_hex": fmt_hex(px_i),
                "Py_hex": fmt_hex(py_i),
            }
        )
        cur_expected_n = q_i
        last_q = q_i

    base_cert = build_pratt_cert_recursive(last_q, pari)
    return {
        "method": "atkin_morain_ecpp",
        "bits": target_n.bit_length(),
        "value_hex": fmt_hex(target_n),
        "step_count": len(steps),
        "steps": steps,
        "base_prime_certificate": base_cert,
    }


def generate_payload() -> tuple[dict[str, Any], float]:
    try:
        from cypari import pari  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ProofGenerationError(
            "cypari is required to generate ECPP certificates (run inside /var/tmp/p384_ecpp_venv; "
            "verification in scripts/verify_primality_certs.py requires zero external dependencies)."
        ) from exc

    t0 = time.perf_counter()
    pari.allocatemem(256 * 1024 * 1024)
    pari.default("nbthreads", 1)
    pari.setrand(PARI_RAND_SEED)

    pari_ver = ".".join(str(int(x)) for x in pari.version())

    # Sanity-check exact algebraic identities before generating certificates
    require(P384_CM_Q1 * P384_CM_Q2 * P384_CM_Q3 == -P384_DELTA, "P-384 CM factorization mismatch")
    require(P384_DELTA % 4 == 1, "P-384 Delta mod 4 != 1")
    require(ED448_TWIST_ORDER % 4 == 0, "Ed448 twist order not divisible by 4")
    require(4 * 5 * 7 * ED448_CM_Q443 == -ED448_DELTA, "Ed448 CM factorization mismatch")
    require((ED448_DELTA // 4) % 4 == 1, "Ed448 Delta/4 mod 4 != 1")
    require(BLS_DELTA == -3 * BLS_CM_CONDUCTOR * BLS_CM_CONDUCTOR, "BLS12-381 CM identity failed")

    # 1. Generate the 6 ECPP certificates for the remaining core curve primes
    ecpp_specs = [
        ("p_384", "NIST P-384 (secp384r1)", "field_prime", P384_P),
        ("n_384", "NIST P-384 (secp384r1)", "group_order", P384_N),
        ("twist_384", "NIST P-384 (secp384r1)", "quadratic_twist_order", P384_TWIST),
        ("l_448", "Ed448 Goldilocks (RFC 7748 / RFC 8032)", "subgroup_order", ED448_L),
        ("twist_448", "Ed448 Goldilocks (RFC 7748 / RFC 8032)", "quadratic_twist_prime_factor", ED448_TWIST_PRIME),
        ("p_381", "BLS12-381 G1", "field_prime", BLS_P),
    ]

    core_primes: dict[str, Any] = {}
    for key, curve, role, val in ecpp_specs:
        cert = build_ecpp_cert(key, val, pari)
        cert["curve"] = curve
        cert["role"] = role
        core_primes[key] = cert

    # 2. Include the 2 deterministic Phase 0 N+-1 certificates so all 8/8 primes are unified
    core_primes["p_448"] = {
        "curve": "Ed448 Goldilocks (RFC 7748 / RFC 8032)",
        "role": "field_prime",
        "method": "deterministic_bls_n_plus_1",
        "bits": ED448_P.bit_length(),
        "value_hex": fmt_hex(ED448_P),
        "lucas_P": 3,
        "lucas_Q": -1,
        "lucas_D": 13,
        "f1_factors": [[2, 224], [3, 1]],
        "f1_bits": 226,
    }
    core_primes["r_255"] = {
        "curve": "BLS12-381 G1",
        "role": "subgroup_order",
        "method": "deterministic_pratt_n_minus_1",
        "bits": BLS_R.bit_length(),
        "value_hex": fmt_hex(BLS_R),
        "witness_a": 7,
        "n_minus_1_factors": [[fmt_hex(q), e] for q, e in BLS_R_MINUS_1_FACTORS],
        "subcertificates": {
            fmt_hex(254760293): build_pratt_cert_recursive(254760293, pari),
        },
    }

    # Reorder core_primes canonically by curve
    canonical_order = [
        "p_384",
        "n_384",
        "twist_384",
        "p_448",
        "l_448",
        "twist_448",
        "p_381",
        "r_255",
    ]
    core_primes_ordered = {k: core_primes[k] for k in canonical_order}

    # 3. Generate the 3 ECPP certificates for the large prime factors of CM discriminants
    cm_factor_certs: dict[str, Any] = {
        "p384_cm_q2": build_ecpp_cert("p384_cm_q2", P384_CM_Q2, pari),
        "p384_cm_q3": build_ecpp_cert("p384_cm_q3", P384_CM_Q3, pari),
        "ed448_cm_q443": build_ecpp_cert("ed448_cm_q443", ED448_CM_Q443, pari),
    }

    # 4. Exact j-invariants and CM discriminant structures
    j_p384 = j_invariant_sw(P384_A, P384_B, P384_P)
    a_sw_448, b_sw_448 = ed448_sw_coeffs()
    j_ed448 = j_invariant_sw(a_sw_448, b_sw_448, ED448_P)
    j_bls = j_invariant_sw(BLS_A, BLS_B, BLS_P)

    cm_discriminants = {
        "nist_p384": {
            "curve": "NIST P-384 (secp384r1)",
            "p_hex": fmt_hex(P384_P),
            "group_order_hex": fmt_hex(P384_N),
            "cofactor": 1,
            "frobenius_trace_t_hex": fmt_hex(P384_TRACE),
            "frobenius_discriminant_delta_hex": fmt_hex(P384_DELTA),
            "delta_abs_bits": (-P384_DELTA).bit_length(),
            "delta_mod_4": P384_DELTA % 4,
            "fundamental_cm_discriminant_hex": fmt_hex(P384_DELTA),
            "fundamental_cm_discriminant_abs_bits": (-P384_DELTA).bit_length(),
            "conductor_f_hex": fmt_hex(1),
            "fundamental_discriminant_exact_proved": True,
            "j_invariant_hex": fmt_hex(j_p384),
            "j_invariant_special": False,
            "automorphism_group": "Z/2",
            "automorphism_order": 2,
            "glv_endomorphism_present": False,
            "safecurves_large_cm_gt_2_100": (-P384_DELTA) > (1 << 100),
            "factorization_witness": {
                "identity": "Delta = -1 * q1 * q2 * q3, f = 1, D_CM = Delta == 1 (mod 4)",
                "squarefree_prime_factors": [
                    {
                        "label": "p384_cm_q1",
                        "bits": P384_CM_Q1.bit_length(),
                        "value_hex": fmt_hex(P384_CM_Q1),
                        "proof_method": "exact_trial_division",
                    },
                    {
                        "label": "p384_cm_q2",
                        "bits": P384_CM_Q2.bit_length(),
                        "value_hex": fmt_hex(P384_CM_Q2),
                        "proof_method": "atkin_morain_ecpp",
                        "cert_ref": "p384_cm_q2",
                    },
                    {
                        "label": "p384_cm_q3",
                        "bits": P384_CM_Q3.bit_length(),
                        "value_hex": fmt_hex(P384_CM_Q3),
                        "proof_method": "atkin_morain_ecpp",
                        "cert_ref": "p384_cm_q3",
                    },
                ],
            },
        },
        "ed448_goldilocks": {
            "curve": "Ed448 Goldilocks (RFC 7748 / RFC 8032)",
            "p_hex": fmt_hex(ED448_P),
            "group_order_hex": fmt_hex(ED448_GROUP_ORDER),
            "cofactor": ED448_COFACTOR,
            "frobenius_trace_t_hex": fmt_hex(ED448_TRACE),
            "frobenius_discriminant_delta_hex": fmt_hex(ED448_DELTA),
            "delta_abs_bits": (-ED448_DELTA).bit_length(),
            "delta_mod_4": ED448_DELTA % 4,
            "fundamental_cm_discriminant_hex": fmt_hex(ED448_DELTA // 4),
            "fundamental_cm_discriminant_abs_bits": (-(ED448_DELTA // 4)).bit_length(),
            "conductor_f_hex": fmt_hex(2),
            "fundamental_discriminant_exact_proved": True,
            "j_invariant_hex": fmt_hex(j_ed448),
            "j_invariant_special": False,
            "automorphism_group": "Z/2",
            "automorphism_order": 2,
            "glv_endomorphism_present": False,
            "safecurves_large_cm_gt_2_100": (-(ED448_DELTA // 4)) > (1 << 100),
            "factorization_witness": {
                "identity": "Delta = 2^2 * (-1 * 5 * 7 * q443), f = 2, D_CM = -35 * q443 == 1 (mod 4)",
                "squarefree_prime_factors": [
                    {
                        "label": "5",
                        "bits": (5).bit_length(),
                        "value_hex": fmt_hex(5),
                        "proof_method": "exact_trial_division",
                    },
                    {
                        "label": "7",
                        "bits": (7).bit_length(),
                        "value_hex": fmt_hex(7),
                        "proof_method": "exact_trial_division",
                    },
                    {
                        "label": "ed448_cm_q443",
                        "bits": ED448_CM_Q443.bit_length(),
                        "value_hex": fmt_hex(ED448_CM_Q443),
                        "proof_method": "atkin_morain_ecpp",
                        "cert_ref": "ed448_cm_q443",
                    },
                ],
            },
        },
        "bls12_381_g1": {
            "curve": "BLS12-381 G1",
            "p_hex": fmt_hex(BLS_P),
            "group_order_hex": fmt_hex(BLS_GROUP_ORDER),
            "cofactor": BLS_H1,
            "cofactor_hex": fmt_hex(BLS_H1),
            "frobenius_trace_t_hex": fmt_hex(BLS_TRACE),
            "frobenius_discriminant_delta_hex": fmt_hex(BLS_DELTA),
            "delta_abs_bits": (-BLS_DELTA).bit_length(),
            "delta_mod_4": BLS_DELTA % 4,
            "fundamental_cm_discriminant_hex": fmt_hex(-3),
            "fundamental_cm_discriminant_abs_bits": 2,
            "conductor_f_hex": fmt_hex(BLS_CM_CONDUCTOR),
            "conductor_f_bits": BLS_CM_CONDUCTOR.bit_length(),
            "fundamental_discriminant_exact_proved": True,
            "j_invariant_hex": fmt_hex(j_bls),
            "j_invariant_special": True,
            "automorphism_group": "Z/6",
            "automorphism_order": 6,
            "glv_endomorphism_present": True,
            "safecurves_large_cm_gt_2_100": False,
            "factorization_witness": {
                "identity": "Delta = -3 * f^2, f = (1 - u)*(2*u^2 - 1)/3, D_CM = -3 == 1 (mod 4)",
                "bls_u_hex": fmt_hex(BLS_U),
                "squarefree_prime_factors": [
                    {
                        "label": "3",
                        "bits": (3).bit_length(),
                        "value_hex": fmt_hex(3),
                        "proof_method": "exact_trial_division",
                    }
                ],
            },
        },
    }

    core_ecpp_steps = sum(
        c["step_count"]
        for c in core_primes_ordered.values()
        if c["method"] == "atkin_morain_ecpp"
    )
    cm_ecpp_steps = sum(c["step_count"] for c in cm_factor_certs.values())

    payload: dict[str, Any] = {
        "schema_version": "phase2_primality_cm_certs_v1",
        "generator": "scripts/prove_primality_ecpp.py",
        "pari_version": pari_ver,
        "pari_rand_seed": PARI_RAND_SEED,
        "pari_nbthreads": 1,
        "trial_division_base_limit": TRIAL_DIV_LIMIT,
        "summary": {
            "core_curve_primes_total": len(core_primes_ordered),
            "core_curve_primes_formal_proved": len(core_primes_ordered),
            "core_curve_primes_mr50_remaining": 0,
            "core_ecpp_certs": sum(
                1 for c in core_primes_ordered.values() if c["method"] == "atkin_morain_ecpp"
            ),
            "core_n_plus_minus_1_certs": sum(
                1 for c in core_primes_ordered.values() if c["method"] != "atkin_morain_ecpp"
            ),
            "cm_factor_ecpp_certs": len(cm_factor_certs),
            "total_formal_primality_certs": len(core_primes_ordered) + len(cm_factor_certs),
            "total_ecpp_steps_core": core_ecpp_steps,
            "total_ecpp_steps_cm_factors": cm_ecpp_steps,
            "total_ecpp_steps_all": core_ecpp_steps + cm_ecpp_steps,
            "cm_discriminants_exact_proved": len(cm_discriminants),
        },
        "core_curve_primes": core_primes_ordered,
        "cm_discriminants": cm_discriminants,
        "cm_factor_ecpp_certs": cm_factor_certs,
    }
    return payload, time.perf_counter() - t0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Generate formal Atkin-Morain ECPP & exact CM discriminant certificates "
            "(read-only by default; pass --write to update results/phase2_primality_cm_certs.json)."
        )
    )
    ap.add_argument(
        "--write",
        action="store_true",
        help="Write/update archived results/phase2_primality_cm_certs.json (strictly LF).",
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

    payload, elapsed = generate_payload()
    payload_text = json.dumps(payload, indent=2) + "\n"

    s = payload["summary"]
    print(
        f"[ECPP GENERATOR] Generated {s['core_curve_primes_formal_proved']}/{s['core_curve_primes_total']} "
        f"core curve primality certs ({s['core_ecpp_certs']} ECPP [{s['total_ecpp_steps_core']} steps] + "
        f"{s['core_n_plus_minus_1_certs']} N+-1) + {s['cm_factor_ecpp_certs']} CM-factor ECPP certs "
        f"[{s['total_ecpp_steps_cm_factors']} steps] in {elapsed:.3f} s (PARI {payload['pari_version']}, 1 thread)"
    )

    if not args.write and not args.no_archive_check and DEFAULT_ARCHIVE_JSON.exists():
        archived_text = DEFAULT_ARCHIVE_JSON.read_bytes().decode("utf-8")
        if archived_text != payload_text:
            print(
                f"ERROR: Fresh certificate output differs from archived "
                f"{DEFAULT_ARCHIVE_JSON.relative_to(ROOT).as_posix()}!",
                file=sys.stderr,
            )
            return 1
        print(
            f"[ARCHIVE MATCH] Fresh certificates match "
            f"{DEFAULT_ARCHIVE_JSON.relative_to(ROOT).as_posix()} byte-for-byte (read-only mode)"
        )

    if args.write:
        DEFAULT_ARCHIVE_JSON.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_ARCHIVE_JSON.write_text(payload_text, encoding="utf-8", newline="\n")
        print(f"Wrote archived certificates -> {DEFAULT_ARCHIVE_JSON.relative_to(ROOT).as_posix()}")

    if args.out is not None:
        out_target = args.out.expanduser()
        out_target.parent.mkdir(parents=True, exist_ok=True)
        out_target.write_text(payload_text, encoding="utf-8", newline="\n")
        print(f"Wrote certificates -> {args.out}")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ProofGenerationError as exc:
        print(f"PROOF GENERATION ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
