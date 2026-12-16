#!/usr/bin/env python3
"""Independent zero-dependency pure-Python verifier for Paper #3 primality & CM certificates.

Independently verifies 100% of `results/phase2_primality_cm_certs.json` using Python stdlib
only (NO PARI/GP, NO cypari, NO external packages, ZERO `assert` statements):

  1. Curve Parameter & Group Order Binding (3 curves):
     - NIST P-384 (secp384r1): G on E, [n]G = O, [n-1]G = -G, twist = 2(p+1)-n, j != 0, 1728
     - Ed448 Goldilocks: B on native untwisted Edwards, [l]B = (0,1), [l-1]B = -B,
       twist_order = 4 * twist_448, zero-sqrt birational SW j != 0, 1728
     - BLS12-381 G1: exact parametric u formulas for p, r, h1; G1 on y^2 = x^3 + 4;
       [r]G1 = O; j = 0; Z/6 GLV cube roots beta, lambda with (beta*x, y) = [lambda](x, y)

  2. Formal Primality Verification (8/8 core curve primes + 3 CM-discriminant prime factors):
     - Atkin-Morain / Goldwasser-Kilian ECPP (6 core + 3 CM primes = 9 ECPP chains):
       For every step: N_i == q_{i-1}, gcd(N, 6) == 1, gcd(4a^3 + 27b^2, N) == 1,
       P on y^2 = x^3 + ax + b (mod N), m = N + 1 - t = s * q, t^2 < 4N,
       exact integer bound q > (N^{1/4} + 1)^2, strict affine EC arithmetic over Z/NZ
       checking gcd(denom, N) == 1 on EVERY addition/doubling so Q = [s]P != O (mod p)
       and [q]Q = O (mod p) simultaneously for EVERY prime factor p | N; followed by
       recursive deterministic Pratt N-1 proof of the terminal base prime down to exact
       trial division (<= 10^8).
     - Deterministic BLS N+1 Lucas proof for Ed448 p_448 (F1 = 2^224 * 3 > sqrt(p) + 1).
     - Deterministic recursive Pratt N-1 proof for BLS12-381 r_255 down to exact trial division.

  3. Exact Fundamental CM Discriminant Verification (3/3 curves):
     - Verifies t = p + 1 - #E(F_p), Delta = t^2 - 4p = D_CM * f^2, exact fundamental
       discriminant congruence, exact square-free prime factorization of |D_CM| into
       strictly distinct formally proven primes, j-invariant, and Aut(E) (Z/2 vs Z/6).

  4. Read-Only Archive Integrity (`[ARCHIVE MATCH]`):
     - Never mutates the archive JSON; verifies summary counts and canonical JSON formatting.

Usage:
    python scripts/verify_primality_certs.py
    python -O scripts/verify_primality_certs.py
    python scripts/verify_primality_certs.py --certs path/to/certs.json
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
DEFAULT_CERTS_JSON = ROOT / "results" / "phase2_primality_cm_certs.json"
TRIAL_DIV_LIMIT = 100_000_000

# ---------------------------------------------------------------------------
# Exact Standardized Curve Parameters (FIPS 186-4, RFC 7748/8032, BLS12-381)
# ---------------------------------------------------------------------------

P384_P = (1 << 384) - (1 << 128) - (1 << 96) + (1 << 32) - 1
P384_A = P384_P - 3
P384_B = 0xB3312FA7E23EE7E4988E056BE3F82D19181D9C6EFE8141120314088F5013875AC656398D8A2ED19D2A85C8EDD3EC2AEF
P384_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFC7634D81F4372DDF581A0DB248B0A77AECEC196ACCC52973
P384_GX = 0xAA87CA22BE8B05378EB1C71EF320AD746E1D3B628BA79B9859F741E082542A385502F25DBF55296C3A545E3872760AB7
P384_GY = 0x3617DE4A96262C6F5D9E98BF9292DC29F8F41DBD289A147CE9DA3113B5F0B8C00A60B1CE1D7E819D7A431D7C90EA0E5F
P384_TWIST = 2 * (P384_P + 1) - P384_N

ED448_P = (1 << 448) - (1 << 224) - 1
ED448_L = (1 << 446) - 13818066809895115352007386748515426880336692474882178609894547503885
ED448_COFACTOR = 4
ED448_D = (-39081) % ED448_P
ED448_BX = 224580040295924300187604334099896036246789641632564134246125461686950415467406032909029192869357953282578032075146446173674602635247710
ED448_BY = 298819210078481492676017930443930673437544040154080242095928241372331506189835876003536878655418784733982303233503462500531545062832660
ED448_TWIST_ORDER = 2 * (ED448_P + 1) - ED448_COFACTOR * ED448_L
ED448_TWIST_PRIME = ED448_TWIST_ORDER // 4

BLS_U = -0xD201000000010000
BLS_P = 0x1A0111EA397FE69A4B1BA7B6434BACD764774B84F38512BF6730D2A0F6B0F6241EABFFFEB153FFFFB9FEFFFFFFFFAAAB
BLS_R = 0x73EDA753299D7D483339D80809A1D80553BDA402FFFE5BFEFFFFFFFF00000001
BLS_A = 0
BLS_B = 4
BLS_H1 = ((BLS_U - 1) ** 2) // 3
BLS_G1X = 0x17F1D3A73197D7942695638C4FA9AC0FC3688C4F9774B905A14E3A3F171BAC586C55E83FF97A1AEFFB3AF00ADB22C6BB
BLS_G1Y = 0x08B3F481E3AAA0F1A09E30ED741D8AE4FCF5E095D5D00AF600DB18CB2C04B3EDD03CC744A2888AE40CAA232946C5E7E1


# ---------------------------------------------------------------------------
# Runtime Check Ledger (ZERO `assert`, 100% immune to `python -O` / `-OO`)
# ---------------------------------------------------------------------------

class VerificationError(RuntimeError):
    """Raised immediately whenever any certificate or invariant check fails."""


class CheckLedger:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0

    def check(self, condition: bool, message: str) -> None:
        if not condition:
            self.failed += 1
            raise VerificationError(f"CHECK FAILED: {message}")
        self.passed += 1


def parse_hex(val: Any, label: str, ledger: CheckLedger) -> int:
    ledger.check(isinstance(val, str) and len(val) > 0, f"{label}: expected non-empty hex string")
    s = val.strip()
    neg = s.startswith("-")
    if neg:
        s = s[1:]
    ledger.check(s.startswith(("0x", "0X")) and len(s) > 2, f"{label}: invalid hex format '{val}'")
    n = int(s[2:], 16)
    return -n if neg else n


# ---------------------------------------------------------------------------
# Exact Number-Theoretic Primitives
# ---------------------------------------------------------------------------

def is_prime_trial_exact(n: int) -> bool:
    """Exact deterministic trial-division primality test (used for base cases <= 10^8)."""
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


def jacobi_symbol(a: int, n: int, ledger: CheckLedger) -> int:
    ledger.check(n > 0 and (n & 1) == 1, f"Jacobi modulus must be positive odd, got {n}")
    a %= n
    result = 1
    while a != 0:
        while (a & 1) == 0:
            a >>= 1
            r = n & 7
            if r in (3, 5):
                result = -result
        a, n = n, a
        if (a & 3) == 3 and (n & 3) == 3:
            result = -result
        a %= n
    return result if n == 1 else 0


def lucas_uv_mod(p_param: int, q_param: int, k: int, mod: int) -> tuple[int, int]:
    """Compute Lucas sequence (U_k, V_k) mod odd `mod` via exact binary ladder."""
    if k == 0:
        return 0, 2 % mod
    disc = (p_param * p_param - 4 * q_param) % mod
    u = 1
    v = p_param % mod
    qk = q_param % mod
    for bit in bin(k)[3:]:
        u = (u * v) % mod
        v = (v * v - 2 * qk) % mod
        qk = (qk * qk) % mod
        if bit == "1":
            num_u = p_param * u + v
            if num_u & 1:
                num_u += mod
            u_next = (num_u >> 1) % mod
            num_v = disc * u + p_param * v
            if num_v & 1:
                num_v += mod
            v_next = (num_v >> 1) % mod
            u, v = u_next, v_next
            qk = (qk * q_param) % mod
    return u, v


def check_goldwasser_kilian_bound(q: int, n: int) -> bool:
    """Exact integer equivalence for q > (N^{1/4} + 1)^2 (zero floating-point).

    Proof:
      q > (N^{1/4} + 1)^2  <=>  sqrt(q) - 1 > N^{1/4}   (requires q > 1)
      <=> q + 1 - 2*sqrt(q) > sqrt(N)
      <=> q + 1 - sqrt(N) > 2*sqrt(q)   (requires q + 1 > sqrt(N), i.e. (q+1)^2 > N)
      <=> (q + 1 - sqrt(N))^2 > 4*q
      <=> (q - 1)^2 + N > 2*(q + 1)*sqrt(N)   (both sides positive)
      <=> ((q - 1)^2 + N)^2 > 4 * (q + 1)^2 * N.
    """
    if q <= 1 or n <= 0:
        return False
    if (q + 1) * (q + 1) <= n:
        return False
    lhs = (q - 1) * (q - 1) + n
    return lhs * lhs > 4 * (q + 1) * (q + 1) * n


# ---------------------------------------------------------------------------
# Strict Affine Elliptic Curve Arithmetic over Z / N Z (for ECPP Soundness)
# ---------------------------------------------------------------------------

def ec_on_curve_mod_n(pt: tuple[int, int] | None, a: int, b: int, n: int) -> bool:
    if pt is None:
        return True
    x, y = pt
    if not (0 <= x < n and 0 <= y < n):
        return False
    return (y * y - (x * x * x + a * x + b)) % n == 0


def ec_add_mod_n(
    p1: tuple[int, int] | None,
    p2: tuple[int, int] | None,
    a: int,
    n: int,
    ledger: CheckLedger,
) -> tuple[int, int] | None:
    """Strict affine addition over Z/NZ (odd N, gcd(N, 6) = 1).

    Every non-cancellation inversion verifies gcd(denom, N) == 1 so the group law
    reduces identically to E(F_p) simultaneously for EVERY prime factor p | N.
    Cancellation returns None (O) ONLY when x1 == x2 (mod N) AND y1 + y2 == 0 (mod N),
    which implies P1 + P2 == O_p in E(F_p) for EVERY prime factor p | N.
    """
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % n == 0:
            return None
        ledger.check(
            (y1 - y2) % n == 0,
            "ECPP ring addition encountered x1 == x2 with y1 != +-y2 (mod N) -> N composite",
        )
        denom = (2 * y1) % n
        ledger.check(
            math.gcd(denom, n) == 1,
            "ECPP ring doubling encountered non-unit 2*y1 (mod N) -> N composite",
        )
        lam = ((3 * x1 * x1 + a) * pow(denom, -1, n)) % n
    else:
        denom = (x2 - x1) % n
        ledger.check(
            math.gcd(denom, n) == 1,
            "ECPP ring addition encountered non-unit (x2 - x1) (mod N) -> N composite",
        )
        lam = ((y2 - y1) * pow(denom, -1, n)) % n
    x3 = (lam * lam - x1 - x2) % n
    y3 = (lam * (x1 - x3) - y1) % n
    return (x3, y3)


def ec_mul_mod_n(
    k: int,
    pt: tuple[int, int] | None,
    a: int,
    n: int,
    ledger: CheckLedger,
) -> tuple[int, int] | None:
    ledger.check(k >= 0, f"ec_mul_mod_n requires k >= 0, got {k}")
    res: tuple[int, int] | None = None
    addend = pt
    while k > 0:
        if k & 1:
            res = ec_add_mod_n(res, addend, a, n, ledger)
        k >>= 1
        if k > 0:
            addend = ec_add_mod_n(addend, addend, a, n, ledger)
    return res


def ed448_on_curve(pt: tuple[int, int]) -> bool:
    x, y = pt
    if not (0 <= x < ED448_P and 0 <= y < ED448_P):
        return False
    x2 = (x * x) % ED448_P
    y2 = (y * y) % ED448_P
    return (x2 + y2 - (1 + ED448_D * x2 * y2)) % ED448_P == 0


def ed448_add(p1: tuple[int, int], p2: tuple[int, int]) -> tuple[int, int]:
    x1, y1 = p1
    x2, y2 = p2
    t = (ED448_D * x1 * x2 * y1 * y2) % ED448_P
    x3 = ((x1 * y2 + y1 * x2) * pow((1 + t) % ED448_P, -1, ED448_P)) % ED448_P
    y3 = ((y1 * y2 - x1 * x2) * pow((1 - t) % ED448_P, -1, ED448_P)) % ED448_P
    return (x3, y3)


def ed448_mul(k: int, pt: tuple[int, int]) -> tuple[int, int]:
    res = (0, 1)
    addend = pt
    while k > 0:
        if k & 1:
            res = ed448_add(res, addend)
        k >>= 1
        if k > 0:
            addend = ed448_add(addend, addend)
    return res


def j_invariant_sw(a: int, b: int, p: int, ledger: CheckLedger) -> int:
    num = (1728 * 4 * pow(a, 3, p)) % p
    den = (4 * pow(a, 3, p) + 27 * pow(b, 2, p)) % p
    ledger.check(den != 0, "Singular elliptic curve (4a^3 + 27b^2 == 0 mod p)")
    return (num * pow(den, -1, p)) % p


# ---------------------------------------------------------------------------
# Independent Certificate Verifiers (Pratt N-1, BLS N+1, Atkin-Morain ECPP)
# ---------------------------------------------------------------------------

def verify_pratt_cert(
    expected_n: int,
    cert: dict[str, Any],
    label: str,
    ledger: CheckLedger,
) -> None:
    """Verify a recursive deterministic Pratt N-1 certificate down to trial division <= 10^8."""
    method = cert.get("method")
    if method == "exact_trial_division":
        n_val = parse_hex(cert.get("n_hex"), f"{label}.n_hex", ledger)
        ledger.check(n_val == expected_n, f"{label}: n_hex mismatch")
        ledger.check(n_val <= TRIAL_DIV_LIMIT, f"{label}: trial division target exceeds limit")
        ledger.check(is_prime_trial_exact(n_val), f"{label}: exact trial division failed for {n_val}")
        return

    ledger.check(method == "deterministic_pratt_n_minus_1", f"{label}: unexpected Pratt method {method}")
    n_field = "value_hex" if "value_hex" in cert else "n_hex"
    n_val = parse_hex(cert.get(n_field), f"{label}.{n_field}", ledger)
    ledger.check(n_val == expected_n, f"{label}: Pratt target mismatch")
    ledger.check(n_val > 2 and (n_val & 1) == 1, f"{label}: Pratt requires odd N > 2")
    ledger.check(cert.get("bits") == n_val.bit_length(), f"{label}: bit length mismatch")

    witness = cert.get("witness_a")
    ledger.check(isinstance(witness, int) and 2 <= witness < n_val, f"{label}: invalid Pratt witness")

    raw_factors = cert.get("n_minus_1_factors")
    ledger.check(isinstance(raw_factors, list) and len(raw_factors) > 0, f"{label}: missing n_minus_1_factors")
    subcerts = cert.get("subcertificates", {})
    ledger.check(isinstance(subcerts, dict), f"{label}: subcertificates must be dict")

    prod = 1
    seen_q: set[int] = set()
    parsed_factors: list[tuple[int, int]] = []
    for idx, pair in enumerate(raw_factors):
        ledger.check(isinstance(pair, list) and len(pair) == 2, f"{label}: malformed factor[{idx}]")
        q_raw, exp = pair
        q_int = q_raw if isinstance(q_raw, int) else parse_hex(q_raw, f"{label}.factor[{idx}]", ledger)
        ledger.check(isinstance(exp, int) and exp >= 1, f"{label}: invalid exponent for {q_int}")
        ledger.check(q_int not in seen_q, f"{label}: duplicate factor {q_int}")
        seen_q.add(q_int)
        prod *= q_int ** exp
        parsed_factors.append((q_int, exp))

        if q_int <= TRIAL_DIV_LIMIT:
            ledger.check(is_prime_trial_exact(q_int), f"{label}: small factor {q_int} not prime")
        else:
            q_key_hex = f"0x{q_int:x}"
            q_key_dec = str(q_int)
            sub = subcerts.get(q_key_hex) or subcerts.get(q_key_dec)
            ledger.check(isinstance(sub, dict), f"{label}: missing recursive Pratt subcert for {q_int}")
            verify_pratt_cert(q_int, sub, f"{label}.sub[{q_key_hex}]", ledger)

    ledger.check(prod == n_val - 1, f"{label}: product of factors != N - 1")
    ledger.check(pow(witness, n_val - 1, n_val) == 1, f"{label}: Fermat test failed for witness {witness}")
    for q_int, _ in parsed_factors:
        ledger.check(
            pow(witness, (n_val - 1) // q_int, n_val) != 1,
            f"{label}: Pratt order test failed for factor {q_int}",
        )


def verify_bls_n_plus_1_cert(
    expected_n: int,
    cert: dict[str, Any],
    label: str,
    ledger: CheckLedger,
) -> None:
    """Verify a deterministic Morrison / BLS N+1 primality proof."""
    ledger.check(cert.get("method") == "deterministic_bls_n_plus_1", f"{label}: unexpected BLS method")
    n_val = parse_hex(cert.get("value_hex"), f"{label}.value_hex", ledger)
    ledger.check(n_val == expected_n, f"{label}: BLS target mismatch")
    ledger.check(n_val > 3 and (n_val & 1) == 1, f"{label}: BLS requires odd N > 3")
    ledger.check(cert.get("bits") == n_val.bit_length(), f"{label}: bit length mismatch")

    p_param = cert.get("lucas_P")
    q_param = cert.get("lucas_Q")
    d_param = cert.get("lucas_D")
    ledger.check(isinstance(p_param, int) and isinstance(q_param, int), f"{label}: invalid Lucas P, Q")
    disc = p_param * p_param - 4 * q_param
    ledger.check(d_param == disc, f"{label}: Lucas D mismatch")

    raw_f1 = cert.get("f1_factors")
    ledger.check(isinstance(raw_f1, list) and len(raw_f1) > 0, f"{label}: missing f1_factors")
    f1 = 1
    f1_factors: list[tuple[int, int]] = []
    for q_val, exp in raw_f1:
        ledger.check(isinstance(q_val, int) and isinstance(exp, int) and exp >= 1, f"{label}: invalid F1 factor")
        ledger.check(q_val <= TRIAL_DIV_LIMIT and is_prime_trial_exact(q_val), f"{label}: F1 factor {q_val} not prime")
        f1 *= q_val ** exp
        f1_factors.append((q_val, exp))

    ledger.check((n_val + 1) % f1 == 0, f"{label}: F1 does not divide N + 1")
    r1 = (n_val + 1) // f1
    ledger.check(math.gcd(f1, r1) == 1, f"{label}: gcd(F1, R1) != 1")
    ledger.check((f1 - 1) * (f1 - 1) > n_val, f"{label}: F1 - 1 <= sqrt(N)")
    ledger.check(math.gcd(n_val, 2 * q_param * disc) == 1, f"{label}: gcd(N, 2*Q*D) != 1")
    ledger.check(jacobi_symbol(disc, n_val, ledger) == -1, f"{label}: Jacobi(D, N) != -1")

    u_full, _ = lucas_uv_mod(p_param, q_param, n_val + 1, n_val)
    ledger.check(u_full == 0, f"{label}: U_{{N+1}} != 0 (mod N)")
    for q_val, _ in f1_factors:
        u_sub, _ = lucas_uv_mod(p_param, q_param, (n_val + 1) // q_val, n_val)
        ledger.check(math.gcd(u_sub, n_val) == 1, f"{label}: gcd(U_{{(N+1)/{q_val}}}, N) != 1")


def verify_ecpp_cert(
    expected_n: int,
    cert: dict[str, Any],
    label: str,
    ledger: CheckLedger,
) -> int:
    """Verify every step of an Atkin-Morain ECPP certificate + terminal Pratt base cert.

    Returns the verified ECPP step count.
    """
    ledger.check(cert.get("method") == "atkin_morain_ecpp", f"{label}: expected atkin_morain_ecpp")
    n_top = parse_hex(cert.get("value_hex"), f"{label}.value_hex", ledger)
    ledger.check(n_top == expected_n, f"{label}: top value_hex mismatch")
    ledger.check(cert.get("bits") == n_top.bit_length(), f"{label}: bit length mismatch")

    steps = cert.get("steps")
    ledger.check(isinstance(steps, list) and len(steps) >= 1, f"{label}: ECPP steps missing or empty")
    ledger.check(cert.get("step_count") == len(steps), f"{label}: step_count mismatch")

    cur_n = n_top
    last_q = 0
    for idx, st in enumerate(steps):
        s_tag = f"{label}[step {idx + 1}]"
        ledger.check(st.get("step") == idx + 1, f"{s_tag}: step index mismatch")
        n_i = parse_hex(st.get("N_hex"), f"{s_tag}.N_hex", ledger)
        t_i = parse_hex(st.get("t_hex"), f"{s_tag}.t_hex", ledger)
        s_i = parse_hex(st.get("s_hex"), f"{s_tag}.s_hex", ledger)
        m_i = parse_hex(st.get("m_hex"), f"{s_tag}.m_hex", ledger)
        q_i = parse_hex(st.get("q_hex"), f"{s_tag}.q_hex", ledger)
        a_i = parse_hex(st.get("a_hex"), f"{s_tag}.a_hex", ledger)
        b_i = parse_hex(st.get("b_hex"), f"{s_tag}.b_hex", ledger)
        px_i = parse_hex(st.get("Px_hex"), f"{s_tag}.Px_hex", ledger)
        py_i = parse_hex(st.get("Py_hex"), f"{s_tag}.Py_hex", ledger)

        # 1. Chain continuity & basic ring invariants
        ledger.check(n_i == cur_n, f"{s_tag}: chain break N_i != previous q")
        ledger.check(n_i > 3 and math.gcd(n_i, 6) == 1, f"{s_tag}: N must satisfy N > 3 and gcd(N, 6) == 1")
        ledger.check(st.get("n_bits") == n_i.bit_length(), f"{s_tag}: n_bits mismatch")
        ledger.check(st.get("q_bits") == q_i.bit_length(), f"{s_tag}: q_bits mismatch")
        ledger.check(0 <= a_i < n_i and 0 <= b_i < n_i, f"{s_tag}: curve coefficients out of [0, N)")
        ledger.check(0 <= px_i < n_i and 0 <= py_i < n_i, f"{s_tag}: point P out of [0, N)")

        # 2. Curve non-singularity & P on E(Z/NZ)
        disc_i = (4 * pow(a_i, 3, n_i) + 27 * pow(b_i, 2, n_i)) % n_i
        ledger.check(math.gcd(disc_i, n_i) == 1, f"{s_tag}: gcd(4a^3 + 27b^2, N) != 1")
        pt_p = (px_i, py_i)
        ledger.check(ec_on_curve_mod_n(pt_p, a_i, b_i, n_i), f"{s_tag}: P not on y^2 = x^3 + ax + b (mod N)")

        # 3. Order decomposition, Hasse bound, and exact integer Goldwasser-Kilian bound
        ledger.check(m_i == n_i + 1 - t_i, f"{s_tag}: m != N + 1 - t")
        ledger.check(t_i * t_i < 4 * n_i, f"{s_tag}: Frobenius trace violates |t| < 2*sqrt(N)")
        ledger.check(s_i >= 1 and q_i >= 2 and s_i * q_i == m_i, f"{s_tag}: s * q != m")
        ledger.check(q_i < n_i, f"{s_tag}: q >= N (non-decreasing chain)")
        ledger.check(check_goldwasser_kilian_bound(q_i, n_i), f"{s_tag}: q <= (N^(1/4) + 1)^2")

        # 4. Exact point order checks over Z/NZ: Q = [s]P != O (mod p for all p|N) and [q]Q = O (mod p)
        pt_q = ec_mul_mod_n(s_i, pt_p, a_i, n_i, ledger)
        ledger.check(pt_q is not None, f"{s_tag}: [m/q]P == O (mod N)")
        ledger.check(ec_on_curve_mod_n(pt_q, a_i, b_i, n_i), f"{s_tag}: [m/q]P not on curve")
        pt_r = ec_mul_mod_n(q_i, pt_q, a_i, n_i, ledger)
        ledger.check(pt_r is None, f"{s_tag}: [q]([m/q]P) != O (mod N)")

        cur_n = q_i
        last_q = q_i

    # 5. Terminal base prime proof (recursive deterministic Pratt N-1 down to trial division <= 10^8)
    base_cert = cert.get("base_prime_certificate")
    ledger.check(isinstance(base_cert, dict), f"{label}: missing base_prime_certificate")
    verify_pratt_cert(last_q, base_cert, f"{label}.base", ledger)
    return len(steps)


# ---------------------------------------------------------------------------
# Curve Binding & Exact CM Discriminant Verification
# ---------------------------------------------------------------------------

def verify_curve_bindings(ledger: CheckLedger) -> dict[str, int]:
    """Bind all certified primes directly to the standardized curves & compute exact j-invariants."""
    # NIST P-384
    g384 = (P384_GX, P384_GY)
    ledger.check(ec_on_curve_mod_n(g384, P384_A, P384_B, P384_P), "P-384 G not on curve")
    ledger.check(ec_mul_mod_n(P384_N, g384, P384_A, P384_P, ledger) is None, "P-384 [n]G != O")
    ledger.check(
        ec_mul_mod_n(P384_N - 1, g384, P384_A, P384_P, ledger) == (P384_GX, (-P384_GY) % P384_P),
        "P-384 [n-1]G != -G",
    )
    j384 = j_invariant_sw(P384_A, P384_B, P384_P, ledger)
    ledger.check(j384 not in (0, 1728 % P384_P), "P-384 unexpected special j-invariant")

    # Ed448 Goldilocks
    b448 = (ED448_BX, ED448_BY)
    ledger.check(ed448_on_curve(b448), "Ed448 B not on native Edwards448")
    ledger.check(ed448_mul(ED448_L, b448) == (0, 1), "Ed448 [l]B != (0, 1)")
    ledger.check(
        ed448_mul(ED448_L - 1, b448) == ((-ED448_BX) % ED448_P, ED448_BY),
        "Ed448 [l-1]B != -B",
    )
    ledger.check(ED448_TWIST_ORDER == 4 * ED448_TWIST_PRIME, "Ed448 twist order not 4 * q_447")
    inv_1_minus_d = pow((1 - ED448_D) % ED448_P, -1, ED448_P)
    a_mont = (2 * (1 + ED448_D) * inv_1_minus_d) % ED448_P
    b_mont = (4 * inv_1_minus_d) % ED448_P
    inv_b = pow(b_mont, -1, ED448_P)
    a_sw = ((3 - a_mont * a_mont) * pow(3, -1, ED448_P) * inv_b * inv_b) % ED448_P
    b_sw = ((2 * pow(a_mont, 3, ED448_P) - 9 * a_mont) * pow(27, -1, ED448_P) * pow(inv_b, 3, ED448_P)) % ED448_P
    j448 = j_invariant_sw(a_sw, b_sw, ED448_P, ledger)
    ledger.check(j448 not in (0, 1728 % ED448_P), "Ed448 unexpected special j-invariant")

    # BLS12-381 G1
    ledger.check(((BLS_U - 1) ** 2 * (BLS_U ** 4 - BLS_U ** 2 + 1)) // 3 + BLS_U == BLS_P, "BLS p(u) failed")
    ledger.check(BLS_U ** 4 - BLS_U ** 2 + 1 == BLS_R, "BLS r(u) failed")
    g1 = (BLS_G1X, BLS_G1Y)
    ledger.check(ec_on_curve_mod_n(g1, BLS_A, BLS_B, BLS_P), "BLS12-381 G1 not on curve")
    ledger.check(ec_mul_mod_n(BLS_R, g1, BLS_A, BLS_P, ledger) is None, "BLS12-381 [r]G1 != O")
    j381 = j_invariant_sw(BLS_A, BLS_B, BLS_P, ledger)
    ledger.check(j381 == 0, "BLS12-381 j != 0")
    lam = (BLS_U * BLS_U - 1) % BLS_R
    p_lam = ec_mul_mod_n(lam, g1, BLS_A, BLS_P, ledger)
    ledger.check(p_lam is not None and p_lam[1] == BLS_G1Y, "BLS12-381 [lambda]G1 y mismatch")
    beta = (p_lam[0] * pow(BLS_G1X, -1, BLS_P)) % BLS_P  # type: ignore[index]
    ledger.check(pow(beta, 3, BLS_P) == 1 and beta != 1, "BLS12-381 beta^3 != 1")

    return {"nist_p384": j384, "ed448_goldilocks": j448, "bls12_381_g1": j381}


def verify_cm_discriminant(
    curve_key: str,
    entry: dict[str, Any],
    expected_p: int,
    expected_group_order: int,
    expected_j: int,
    verified_cm_primes: dict[str, int],
    ledger: CheckLedger,
) -> None:
    tag = f"cm[{curve_key}]"
    p_val = parse_hex(entry.get("p_hex"), f"{tag}.p_hex", ledger)
    order_val = parse_hex(entry.get("group_order_hex"), f"{tag}.group_order_hex", ledger)
    t_val = parse_hex(entry.get("frobenius_trace_t_hex"), f"{tag}.t_hex", ledger)
    delta_val = parse_hex(entry.get("frobenius_discriminant_delta_hex"), f"{tag}.delta_hex", ledger)
    d_cm = parse_hex(entry.get("fundamental_cm_discriminant_hex"), f"{tag}.d_cm_hex", ledger)
    f_cond = parse_hex(entry.get("conductor_f_hex"), f"{tag}.conductor_f_hex", ledger)
    j_val = parse_hex(entry.get("j_invariant_hex"), f"{tag}.j_invariant_hex", ledger)

    ledger.check(p_val == expected_p, f"{tag}: p mismatch")
    ledger.check(order_val == expected_group_order, f"{tag}: #E(F_p) mismatch")
    ledger.check(j_val == expected_j, f"{tag}: j-invariant mismatch")

    # Frobenius trace & discriminant identities
    ledger.check(t_val == p_val + 1 - order_val, f"{tag}: t != p + 1 - #E")
    ledger.check(t_val != 0 and (t_val % p_val) != 0, f"{tag}: curve is not ordinary (p | t)")
    ledger.check(t_val * t_val < 4 * p_val, f"{tag}: trace violates Hasse bound")
    ledger.check(delta_val == t_val * t_val - 4 * p_val, f"{tag}: Delta != t^2 - 4p")
    ledger.check(delta_val < 0, f"{tag}: Delta >= 0")
    ledger.check(entry.get("delta_abs_bits") == (-delta_val).bit_length(), f"{tag}: delta_abs_bits mismatch")
    ledger.check(entry.get("delta_mod_4") == (delta_val % 4), f"{tag}: delta_mod_4 mismatch")

    # Fundamental discriminant identity Delta = D_CM * f^2
    ledger.check(f_cond >= 1, f"{tag}: conductor f < 1")
    ledger.check(d_cm < 0, f"{tag}: D_CM >= 0")
    ledger.check(delta_val == d_cm * f_cond * f_cond, f"{tag}: Delta != D_CM * f^2")
    ledger.check(
        entry.get("fundamental_cm_discriminant_abs_bits") == (-d_cm).bit_length(),
        f"{tag}: |D_CM| bit length mismatch",
    )

    # Fundamental negative discriminant criterion: D_CM == 1 (mod 4) with |D_CM| square-free,
    # OR D_CM == 0 (mod 4) with (D_CM/4) == 2 or 3 (mod 4) and |D_CM|/4 square-free.
    if d_cm % 4 == 1:
        sqfree_target = -d_cm
    else:
        ledger.check(d_cm % 4 == 0 and ((d_cm // 4) % 4) in (2, 3), f"{tag}: D_CM not fundamental mod 4")
        sqfree_target = (-d_cm) // 4

    witness = entry.get("factorization_witness")
    ledger.check(isinstance(witness, dict), f"{tag}: missing factorization_witness")
    sf_factors = witness.get("squarefree_prime_factors")
    ledger.check(isinstance(sf_factors, list) and len(sf_factors) >= 1, f"{tag}: missing squarefree_prime_factors")

    prod = 1
    seen: set[int] = set()
    for idx, fobj in enumerate(sf_factors):
        f_tag = f"{tag}.factor[{idx}]"
        q_val = parse_hex(fobj.get("value_hex"), f"{f_tag}.value_hex", ledger)
        ledger.check(fobj.get("bits") == q_val.bit_length(), f"{f_tag}: bits mismatch")
        ledger.check(q_val >= 2 and q_val not in seen, f"{f_tag}: duplicate or invalid factor -> not square-free!")
        seen.add(q_val)
        pm = fobj.get("proof_method")
        if pm == "exact_trial_division":
            ledger.check(q_val <= TRIAL_DIV_LIMIT and is_prime_trial_exact(q_val), f"{f_tag}: trial div failed")
        elif pm == "atkin_morain_ecpp":
            ref = fobj.get("cert_ref")
            ledger.check(
                isinstance(ref, str) and ref in verified_cm_primes and verified_cm_primes[ref] == q_val,
                f"{f_tag}: ECPP cert_ref '{ref}' missing or value mismatch",
            )
        else:
            raise VerificationError(f"{f_tag}: unknown proof_method '{pm}'")
        prod *= q_val

    ledger.check(prod == sqfree_target, f"{tag}: product of distinct proven primes != |D_CM| core")
    ledger.check(entry.get("fundamental_discriminant_exact_proved") is True, f"{tag}: exact_proved flag != true")

    # Automorphism group & special-j consistency
    if curve_key == "bls12_381_g1":
        ledger.check(d_cm == -3 and j_val == 0, f"{tag}: BLS12-381 must have D_CM = -3 and j = 0")
        expected_f = ((1 - BLS_U) * (2 * BLS_U * BLS_U - 1)) // 3
        ledger.check(f_cond == expected_f, f"{tag}: BLS12-381 conductor formula mismatch")
        ledger.check(entry.get("automorphism_group") == "Z/6" and entry.get("automorphism_order") == 6, f"{tag}: Aut mismatch")
        ledger.check(entry.get("glv_endomorphism_present") is True, f"{tag}: GLV flag mismatch")
    else:
        ledger.check(j_val not in (0, 1728 % p_val), f"{tag}: unexpected special j-invariant")
        ledger.check((-d_cm) > (1 << 100), f"{tag}: |D_CM| <= 2^100")
        ledger.check(entry.get("automorphism_group") == "Z/2" and entry.get("automorphism_order") == 2, f"{tag}: Aut mismatch")
        ledger.check(entry.get("glv_endomorphism_present") is False, f"{tag}: GLV flag mismatch")
        ledger.check(entry.get("safecurves_large_cm_gt_2_100") is True, f"{tag}: SafeCurves flag mismatch")


def verify_archive(certs_path: Path) -> int:
    t0 = time.perf_counter()
    ledger = CheckLedger()

    ledger.check(certs_path.exists(), f"Certificate JSON not found: {certs_path}")
    raw_bytes = certs_path.read_bytes()
    ledger.check(b"\r\n" not in raw_bytes, f"{certs_path} contains CRLF (must be LF-only)")
    raw_text = raw_bytes.decode("utf-8")
    data: dict[str, Any] = json.loads(raw_text)

    ledger.check(data.get("schema_version") == "phase2_primality_cm_certs_v1", "Unexpected schema_version")

    # 1. Verify standardized curve bindings & exact j-invariants
    expected_j = verify_curve_bindings(ledger)

    # 2. Verify ALL 8/8 core curve primes
    core_primes = data.get("core_curve_primes")
    ledger.check(isinstance(core_primes, dict), "Missing core_curve_primes")
    expected_core: dict[str, tuple[int, str]] = {
        "p_384": (P384_P, "atkin_morain_ecpp"),
        "n_384": (P384_N, "atkin_morain_ecpp"),
        "twist_384": (P384_TWIST, "atkin_morain_ecpp"),
        "p_448": (ED448_P, "deterministic_bls_n_plus_1"),
        "l_448": (ED448_L, "atkin_morain_ecpp"),
        "twist_448": (ED448_TWIST_PRIME, "atkin_morain_ecpp"),
        "p_381": (BLS_P, "atkin_morain_ecpp"),
        "r_255": (BLS_R, "deterministic_pratt_n_minus_1"),
    }
    ledger.check(set(core_primes.keys()) == set(expected_core.keys()), "core_curve_primes key set mismatch")

    core_ecpp_count = 0
    core_npm1_count = 0
    core_ecpp_steps = 0
    for key, (val, expected_method) in expected_core.items():
        cert = core_primes[key]
        method = cert.get("method")
        ledger.check(method == expected_method, f"core[{key}]: expected {expected_method}, got {method}")
        if method == "atkin_morain_ecpp":
            steps = verify_ecpp_cert(val, cert, f"core.{key}", ledger)
            core_ecpp_count += 1
            core_ecpp_steps += steps
            print(f"  [PASS] {key:<12s} | {val.bit_length():3d}b | Atkin-Morain ECPP ({steps:2d} steps + Pratt base -> trial div)")
        elif method == "deterministic_bls_n_plus_1":
            verify_bls_n_plus_1_cert(val, cert, f"core.{key}", ledger)
            core_npm1_count += 1
            print(f"  [PASS] {key:<12s} | {val.bit_length():3d}b | Deterministic BLS N+1 (F1 = 2^224 * 3)")
        elif method == "deterministic_pratt_n_minus_1":
            verify_pratt_cert(val, cert, f"core.{key}", ledger)
            core_npm1_count += 1
            print(f"  [PASS] {key:<12s} | {val.bit_length():3d}b | Deterministic recursive Pratt N-1 (witness a={cert['witness_a']})")

    # 3. Verify ALL 3 CM-discriminant prime factor ECPP certificates
    cm_factor_certs = data.get("cm_factor_ecpp_certs")
    ledger.check(isinstance(cm_factor_certs, dict), "Missing cm_factor_ecpp_certs")
    expected_cm_keys = {"p384_cm_q2", "p384_cm_q3", "ed448_cm_q443"}
    ledger.check(set(cm_factor_certs.keys()) == expected_cm_keys, "cm_factor_ecpp_certs key set mismatch")

    verified_cm_primes: dict[str, int] = {}
    cm_ecpp_steps = 0
    for key in ("p384_cm_q2", "p384_cm_q3", "ed448_cm_q443"):
        cert = cm_factor_certs[key]
        q_val = parse_hex(cert.get("value_hex"), f"cm_factor.{key}.value_hex", ledger)
        steps = verify_ecpp_cert(q_val, cert, f"cm_factor.{key}", ledger)
        verified_cm_primes[key] = q_val
        cm_ecpp_steps += steps
        print(f"  [PASS] {key:<12s} | {q_val.bit_length():3d}b | Atkin-Morain ECPP ({steps:2d} steps + Pratt base) [CM factor]")

    # 4. Verify ALL 3 exact fundamental CM discriminants
    cm_discs = data.get("cm_discriminants")
    ledger.check(isinstance(cm_discs, dict), "Missing cm_discriminants")
    ledger.check(
        set(cm_discs.keys()) == {"nist_p384", "ed448_goldilocks", "bls12_381_g1"},
        "cm_discriminants key set mismatch",
    )
    verify_cm_discriminant(
        "nist_p384", cm_discs["nist_p384"], P384_P, P384_N, expected_j["nist_p384"], verified_cm_primes, ledger
    )
    verify_cm_discriminant(
        "ed448_goldilocks",
        cm_discs["ed448_goldilocks"],
        ED448_P,
        ED448_COFACTOR * ED448_L,
        expected_j["ed448_goldilocks"],
        verified_cm_primes,
        ledger,
    )
    verify_cm_discriminant(
        "bls12_381_g1",
        cm_discs["bls12_381_g1"],
        BLS_P,
        BLS_H1 * BLS_R,
        expected_j["bls12_381_g1"],
        verified_cm_primes,
        ledger,
    )
    for ckey in ("nist_p384", "ed448_goldilocks", "bls12_381_g1"):
        cd = cm_discs[ckey]
        print(
            f"  [PASS] CM[{ckey:<16s}] | |D_CM| = {cd['fundamental_cm_discriminant_abs_bits']:3d}b "
            f"| f = {cd['conductor_f_hex'][:14]} | Aut(E) = {cd['automorphism_group']} | exact square-free proved"
        )

    # 5. Summary consistency & canonical JSON [ARCHIVE MATCH]
    expected_summary = {
        "core_curve_primes_total": 8,
        "core_curve_primes_formal_proved": 8,
        "core_curve_primes_mr50_remaining": 0,
        "core_ecpp_certs": core_ecpp_count,
        "core_n_plus_minus_1_certs": core_npm1_count,
        "cm_factor_ecpp_certs": len(verified_cm_primes),
        "total_formal_primality_certs": 8 + len(verified_cm_primes),
        "total_ecpp_steps_core": core_ecpp_steps,
        "total_ecpp_steps_cm_factors": cm_ecpp_steps,
        "total_ecpp_steps_all": core_ecpp_steps + cm_ecpp_steps,
        "cm_discriminants_exact_proved": 3,
    }
    ledger.check(data.get("summary") == expected_summary, "Archived summary dict mismatch")

    canonical_text = json.dumps(data, indent=2) + "\n"
    ledger.check(raw_text == canonical_text, "Archived JSON is not canonical indent=2 LF formatting")

    rel_display = certs_path.relative_to(ROOT).as_posix() if certs_path.is_relative_to(ROOT) else str(certs_path)
    print(f"[ARCHIVE MATCH] Verified {rel_display} byte-for-byte canonical & mathematically sound (read-only mode)")

    elapsed = time.perf_counter() - t0
    print(
        f"\nALL PRIMALITY & CM CERTIFICATES VERIFIED INDEPENDENTLY "
        f"(8/8 core primes, 3/3 exact CM discriminants, 11/11 formal certs, "
        f"{core_ecpp_steps}+{cm_ecpp_steps}={core_ecpp_steps + cm_ecpp_steps} ECPP steps, "
        f"{ledger.passed} runtime checks, 0 failed, optimize={sys.flags.optimize}, "
        f"Python {sys.version.split()[0]}, {elapsed:.3f} s)"
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Independent pure-Python stdlib verifier for Paper #3 ECPP primality & "
            "exact CM discriminant certificates (read-only, zero external dependencies)."
        )
    )
    ap.add_argument(
        "--certs",
        type=Path,
        default=DEFAULT_CERTS_JSON,
        help="Path to archived primality & CM certificates JSON.",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    return verify_archive(args.certs.expanduser().resolve())


if __name__ == "__main__":
    try:
        sys.exit(main())
    except VerificationError as exc:
        print(f"VERIFICATION ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
