#!/usr/bin/env python3
"""Day-0 / Phase 0.1 mathematical & limb-level reducer verification suite.

Zero-dependency Python 3 verifier covering all three Paper #3 target curves:
  1. NIST P-384 (`secp384r1`, FIPS 186-4 / SP 800-186):
     - Exact curve parameters, 50-base Miller-Rabin probable primality (formal ECPP
       certificates deferred to Phase 3), on-curve, [n]G = O, twist MR-50, j-invariant
     - Exact congruence: -p_384^{-1} == 1 + 2^32 + 2^64 (mod 2^128)
     - Limb-by-limb (12x u32) 3-block radix-2^128 (`128-128-128`) zero-multiply
       Montgomery reducer (sloppy invariant [0, 2^384) + branchless canonicalization
       `csub_p` to bit-exact [0, p_384)) across 10,000 random + adversarial inputs
     - Exact 383S + 14M Fermat inversion chain for p_384 - 2
  2. Ed448 Goldilocks (RFC 7748 / RFC 8032):
     - Exact curve parameters, DETERMINISTIC Morrison/BLS N+1 primality proof for
       p_448 (F1 = 3 * 2^224 > sqrt(p_448) + 1), MR-50 for l_448 & twist l', cofactor 4,
       basepoint on-curve, [l]B = O, j-invariant
     - Exact congruence: -p_448^{-1} == 1 (mod 2^224)
     - Limb-by-limb (14x u32) 2-block radix-2^224 (`224-224`) zero-multiply Montgomery
       reducer + 2-half Golden-Ratio Karatsuba (phi = 2^224, phi^2 = phi + 1), each
       verified both in sloppy [0, 2^448) AND canonical bit-exact [0, p_448) via `csub_p`
     - Exact 447S + 13M Fermat inversion chain for p_448 - 2
     - Zero-sqrt birational homomorphism Edwards448 <-> Montgomery <-> Short Weierstrass
  3. BLS12-381 G1 (Pairing / ZK standard):
     - Exact p_381 (381-bit, MR-50), DETERMINISTIC recursive Pratt N-1 primality proof
       for subgroup order r_255 (255-bit), y^2 = x^3 + 4 (j=0), generator G1, [r]G1 = O
     - Exact Z/6 GLV cube roots beta (mod p_381) and lambda (mod r_255):
       phi(x, y) = (beta*x, y) == [lambda](x, y) on 100 random G1 points,
       plus x + beta*x + beta^2*x == 0 (mod p_381)
     - Sliding-window (w=5) Fermat inversion chain cost & verification for p_381 - 2
     - Limb-by-limb 12-round CIOS Montgomery multiplier (n0 = 0xfffcfffd), canonical [0, p_381)

Safety & reproducibility guarantees (Phase 0.1):
  - ZERO `assert` statements: every check executes via explicit runtime `CheckLedger`
    and remains 100% active under `python -O` / `python -OO`.
  - READ-ONLY BY DEFAULT: running without `--write` NEVER mutates the archived
    `results/phase0_curve_verification.json` (so `results/SHA256SUMS` is preserved).
    Instead, it compares the freshly computed deterministic payload byte-for-byte
    against the archived JSON if present.
  - DETERMINISTIC ARTIFACT: runtime wall-clock timing and Python minor version are
    logged to stdout only and excluded from the hashed JSON payload.

Usage:
    python scripts/verify_curves_384_448.py              # verify & compare vs archive
    python -O scripts/verify_curves_384_448.py           # same, immune to -O
    python scripts/verify_curves_384_448.py --write      # regenerate archived JSON
    python scripts/verify_curves_384_448.py --out tmp.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE_JSON = ROOT / "results" / "phase0_curve_verification.json"

MASK32 = 0xFFFFFFFF
BASE32 = 1 << 32
N_RANDOM_REDUCER = 10_000
N_RANDOM_INV = 100
N_RANDOM_EC = 100
RNG_SEED = 20261215


# ---------------------------------------------------------------------------
# Runtime check ledger (100% immune to `python -O` / `python -OO`)
# ---------------------------------------------------------------------------

class VerificationError(RuntimeError):
    """Raised immediately whenever any mathematical or invariant check fails."""


class CheckLedger:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0

    def check(self, condition: bool, message: str) -> None:
        if not condition:
            self.failed += 1
            raise VerificationError(f"CHECK FAILED: {message}")
        self.passed += 1


# ---------------------------------------------------------------------------
# Primality: 50-base Miller-Rabin + deterministic BLS N+1 & Pratt N-1 proofs
# ---------------------------------------------------------------------------

def is_probable_prime_mr50(n: int, rounds: int = 50) -> bool:
    """50-base Miller-Rabin probable primality test (NOT a deterministic certificate)."""
    if n < 2:
        return False
    small_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47)
    for sp in small_primes:
        if n == sp:
            return True
        if n % sp == 0:
            return False
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    rng = random.Random(0x5EED_384_448)
    bases = list(small_primes)
    while len(bases) < rounds:
        bases.append(rng.randrange(53, n - 2))
    for a in bases[:rounds]:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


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


def jacobi_symbol(a: int, n: int) -> int:
    """Exact Jacobi symbol (a / n) for positive odd integer n."""
    if n <= 0 or (n & 1) == 0:
        raise VerificationError("Jacobi modulus must be positive and odd")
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
    """Compute Lucas sequence (U_k, V_k) mod odd `mod` via binary ladder."""
    if k == 0:
        return 0, 2 % mod
    disc = (p_param * p_param - 4 * q_param) % mod
    u = 1
    v = p_param % mod
    qk = q_param % mod
    for bit in bin(k)[3:]:
        # Double: k -> 2k
        u = (u * v) % mod
        v = (v * v - 2 * qk) % mod
        qk = (qk * qk) % mod
        if bit == "1":
            # Add 1: 2k -> 2k + 1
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


def verify_bls_n_plus_1_prime(
    n: int,
    f1_prime_factors: list[tuple[int, int]],
    p_param: int,
    q_param: int,
    ledger: CheckLedger,
) -> dict[str, Any]:
    """Deterministic Morrison / Brillhart-Lehmer-Selfridge (BLS 1975) N+1 primality proof.

    Proves N is prime given N+1 = F1 * R1 with gcd(F1, R1) = 1, F1 - 1 > sqrt(N),
    and a Lucas sequence (P, Q) with D = P^2 - 4Q, (D / N) = -1, gcd(N, 2*Q*D) = 1,
    U_{N+1} == 0 (mod N), and gcd(U_{(N+1)/q}, N) == 1 for all prime factors q | F1.
    """
    ledger.check(n > 3 and (n & 1) == 1, "BLS N+1 requires odd N > 3")
    f1 = 1
    for q, e in f1_prime_factors:
        ledger.check(is_prime_trial_exact(q), f"BLS N+1 factor {q} is not prime")
        ledger.check(e >= 1, f"BLS N+1 exponent for {q} must be >= 1")
        f1 *= q ** e
    ledger.check((n + 1) % f1 == 0, "F1 does not divide N + 1")
    r1 = (n + 1) // f1
    ledger.check(math.gcd(f1, r1) == 1, "gcd(F1, R1) != 1")
    ledger.check((f1 - 1) * (f1 - 1) > n, "F1 - 1 <= sqrt(N); bound insufficient")

    disc = p_param * p_param - 4 * q_param
    ledger.check(math.gcd(n, 2 * q_param * disc) == 1, "gcd(N, 2*Q*D) != 1")
    ledger.check(jacobi_symbol(disc, n) == -1, "Jacobi(D, N) != -1")

    u_full, _ = lucas_uv_mod(p_param, q_param, n + 1, n)
    ledger.check(u_full == 0, "U_{N+1} != 0 (mod N)")
    for q, _ in f1_prime_factors:
        u_sub, _ = lucas_uv_mod(p_param, q_param, (n + 1) // q, n)
        ledger.check(math.gcd(u_sub, n) == 1, f"gcd(U_{{(N+1)/{q}}}, N) != 1")

    return {
        "proved_prime": True,
        "method": "deterministic_bls_n_plus_1",
        "lucas_P": p_param,
        "lucas_Q": q_param,
        "lucas_D": disc,
        "f1_factors": [[q, e] for q, e in f1_prime_factors],
        "f1_bits": f1.bit_length(),
    }


def factor_small_complete(n: int) -> list[tuple[int, int]]:
    """Deterministic trial factorization for integers whose prime factors are <= 10^8."""
    factors: list[tuple[int, int]] = []
    rem = n
    d = 2
    while d * d <= rem:
        if rem % d == 0:
            e = 0
            while rem % d == 0:
                rem //= d
                e += 1
            factors.append((d, e))
        d = 3 if d == 2 else d + 2
    if rem > 1:
        factors.append((rem, 1))
    return factors


def verify_pratt_n_minus_1_prime(
    n: int,
    n_minus_1_factors: list[tuple[int, int]],
    witness_a: int,
    ledger: CheckLedger,
) -> dict[str, Any]:
    """Deterministic Pratt / Lucas N-1 primality proof (recursive to exact trial division).

    Proves N is prime given complete prime factorization N - 1 = prod q_i^{e_i}
    and witness a with a^{N-1} == 1 (mod N) and a^{(N-1)/q_i} != 1 (mod N) for all q_i.
    Factors <= 10^8 are verified by exact trial division; larger factors are verified
    recursively via their own Pratt N-1 certificate.
    """
    ledger.check(n > 2 and (n & 1) == 1, "Pratt requires odd N > 2")
    prod = 1
    sub_certs: dict[str, Any] = {}
    for q, e in n_minus_1_factors:
        ledger.check(e >= 1, f"Pratt exponent for {q} must be >= 1")
        prod *= q ** e
        if q <= 100_000_000:
            ledger.check(is_prime_trial_exact(q), f"Pratt base factor {q} failed exact trial division")
        else:
            # Recursively prove large factor q via Pratt N-1 (here q <= 10^13 so q-1 factors fast)
            q_factors = factor_small_complete(q - 1)
            q_witness = None
            for cand in range(2, 100):
                if pow(cand, q - 1, q) == 1 and all(
                    pow(cand, (q - 1) // fq, q) != 1 for fq, _ in q_factors
                ):
                    q_witness = cand
                    break
            ledger.check(q_witness is not None, f"Failed to find Pratt witness for subfactor {q}")
            sub_certs[str(q)] = verify_pratt_n_minus_1_prime(q, q_factors, int(q_witness), ledger)

    ledger.check(prod == n - 1, f"Pratt factorization product != N - 1 for N={n}")
    ledger.check(2 <= witness_a < n, "Pratt witness out of range")
    ledger.check(pow(witness_a, n - 1, n) == 1, f"Fermat test failed for witness {witness_a}")
    for q, _ in n_minus_1_factors:
        ledger.check(
            pow(witness_a, (n - 1) // q, n) != 1,
            f"Pratt order test failed for factor {q} and witness {witness_a}",
        )

    out: dict[str, Any] = {
        "proved_prime": True,
        "method": "deterministic_pratt_n_minus_1",
        "witness_a": witness_a,
        "n_minus_1_factors": [[q, e] for q, e in n_minus_1_factors],
    }
    if sub_certs:
        out["recursive_subcertificates"] = sub_certs
    return out


# ---------------------------------------------------------------------------
# Limb conversions & 32-bit unsigned word arithmetic
# ---------------------------------------------------------------------------

def int_to_limbs(x: int, n_limbs: int) -> list[int]:
    if x < 0 or x >= (1 << (32 * n_limbs)):
        raise VerificationError(f"Integer out of range for {n_limbs}x u32")
    return [(x >> (32 * i)) & MASK32 for i in range(n_limbs)]


def limbs_to_int(limbs: list[int]) -> int:
    acc = 0
    for i, w in enumerate(limbs):
        if w < 0 or w > MASK32:
            raise VerificationError(f"Limb[{i}] out of u32 range: {w}")
        acc |= w << (32 * i)
    return acc


def add32(a: int, b: int, c_in: int = 0) -> tuple[int, int]:
    s = a + b + c_in
    return s & MASK32, s >> 32


def sub32(a: int, b: int, b_in: int = 0) -> tuple[int, int]:
    d = a - b - b_in
    if d < 0:
        return (d + BASE32) & MASK32, 1
    return d & MASK32, 0


def csub_p_limbs(u_limbs: list[int], p_limbs: list[int]) -> tuple[list[int], bool]:
    """Branchless 1-pass canonicalization [0, 2*p) -> [0, p): subtract p iff u >= p.

    Returns (canonical_limbs, did_subtract).
    """
    n = len(u_limbs)
    diff = [0] * n
    bw = 0
    for i in range(n):
        diff[i], bw = sub32(u_limbs[i], p_limbs[i], bw)
    # Branchless select: mask = 0xFFFFFFFF if bw == 0 (u >= p) else 0
    mask = MASK32 if bw == 0 else 0
    out = [(u_limbs[i] & (~mask & MASK32)) | (diff[i] & mask) for i in range(n)]
    return out, (bw == 0)


def schoolbook_mul_limbs(a: list[int], b: list[int]) -> list[int]:
    """Exact unsigned limb multiplication producing len(a)+len(b) u32 limbs."""
    na, nb = len(a), len(b)
    out = [0] * (na + nb)
    for i in range(na):
        carry = 0
        ai = a[i]
        for j in range(nb):
            prod = out[i + j] + ai * b[j] + carry
            out[i + j] = prod & MASK32
            carry = prod >> 32
        k = i + nb
        while carry:
            s = out[k] + carry
            out[k] = s & MASK32
            carry = s >> 32
            k += 1
    return out


# ---------------------------------------------------------------------------
# Elliptic curve arithmetic (Short Weierstrass & Untwisted Edwards)
# ---------------------------------------------------------------------------

def sw_is_on_curve(pt: tuple[int, int] | None, a: int, b: int, p: int) -> bool:
    if pt is None:
        return True
    x, y = pt
    return (y * y - (x * x * x + a * x + b)) % p == 0


def sw_add(
    p1: tuple[int, int] | None,
    p2: tuple[int, int] | None,
    a: int,
    p: int,
) -> tuple[int, int] | None:
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % p == 0:
            return None
        lam = ((3 * x1 * x1 + a) * pow((2 * y1) % p, -1, p)) % p
    else:
        lam = ((y2 - y1) * pow((x2 - x1) % p, -1, p)) % p
    x3 = (lam * lam - x1 - x2) % p
    y3 = (lam * (x1 - x3) - y1) % p
    return (x3, y3)


def sw_mul(k: int, pt: tuple[int, int] | None, a: int, p: int) -> tuple[int, int] | None:
    if k < 0:
        if pt is None:
            return None
        pt = (pt[0], (-pt[1]) % p)
        k = -k
    res: tuple[int, int] | None = None
    addend = pt
    while k:
        if k & 1:
            res = sw_add(res, addend, a, p)
        addend = sw_add(addend, addend, a, p)
        k >>= 1
    return res


def ed448_is_on_curve(pt: tuple[int, int], d: int, p: int) -> bool:
    x, y = pt
    return (x * x + y * y - (1 + d * x * x * y * y)) % p == 0


def ed448_add(
    p1: tuple[int, int],
    p2: tuple[int, int],
    d: int,
    p: int,
) -> tuple[int, int]:
    """Complete addition law for untwisted Edwards curve x^2 + y^2 = 1 + d*x^2*y^2."""
    x1, y1 = p1
    x2, y2 = p2
    t = (d * x1 * x2 * y1 * y2) % p
    x3 = ((x1 * y2 + y1 * x2) * pow((1 + t) % p, -1, p)) % p
    y3 = ((y1 * y2 - x1 * x2) * pow((1 - t) % p, -1, p)) % p
    return (x3, y3)


def ed448_mul(k: int, pt: tuple[int, int], d: int, p: int) -> tuple[int, int]:
    if k < 0:
        pt = ((-pt[0]) % p, pt[1])
        k = -k
    res = (0, 1)
    addend = pt
    while k:
        if k & 1:
            res = ed448_add(res, addend, d, p)
        addend = ed448_add(addend, addend, d, p)
        k >>= 1
    return res


def j_invariant(a: int, b: int, p: int, ledger: CheckLedger) -> int:
    num = (1728 * 4 * pow(a, 3, p)) % p
    den = (4 * pow(a, 3, p) + 27 * pow(b, 2, p)) % p
    ledger.check(den != 0, "Singular elliptic curve (discriminant == 0)")
    return (num * pow(den, -1, p)) % p


# ===========================================================================
# 1. NIST P-384 (secp384r1) — 3-block radix-2^128 (`128-128-128`) reducer
# ===========================================================================

P384_P = (1 << 384) - (1 << 128) - (1 << 96) + (1 << 32) - 1
P384_P_LIMBS = int_to_limbs(P384_P, 12)
P384_A = P384_P - 3
P384_B = 0xB3312FA7E23EE7E4988E056BE3F82D19181D9C6EFE8141120314088F5013875AC656398D8A2ED19D2A85C8EDD3EC2AEF
P384_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFC7634D81F4372DDF581A0DB248B0A77AECEC196ACCC52973
P384_GX = 0xAA87CA22BE8B05378EB1C71EF320AD746E1D3B628BA79B9859F741E082542A385502F25DBF55296C3A545E3872760AB7
P384_GY = 0x3617DE4A96262C6F5D9E98BF9292DC29F8F41DBD289A147CE9DA3113B5F0B8C00A60B1CE1D7E819D7A431D7C90EA0E5F
P384_DELTA = (1 << 384) - P384_P  # 2^128 + 2^96 - 2^32 + 1
P384_DELTA_LIMBS = int_to_limbs(P384_DELTA, 12)


def p384_mont_red768_limbs(t_limbs: list[int], ledger: CheckLedger) -> tuple[list[int], dict[str, int]]:
    """Limb-by-limb 3-block radix-2^128 (`128-128-128`) zero-multiply Montgomery reducer.

    Uses -p_384^{-1} == 1 + 2^32 + 2^64 (mod 2^128).
    Input:  t_limbs[0..23] representing T in [0, 2^768 - 1].
    Output: sloppy u_limbs[0..11] in [0, 2^384 - 1] satisfying u == T * 2^{-384} (mod p_384).
            Apply `csub_p_limbs(u_limbs, P384_P_LIMBS)` for canonical [0, p_384).
    """
    ledger.check(len(t_limbs) == 24, "p384_mont_red768_limbs requires 24 u32 limbs")
    w = list(t_limbs)
    w_top = 0
    borrow_violations = 0
    low_zero_violations = 0

    for r in range(3):
        off = 4 * r
        t0, t1, t2, t3 = w[off], w[off + 1], w[off + 2], w[off + 3]

        # Step A: Q = T_lo * (1 + 2^32 + 2^64) mod 2^128 (pure 32-bit add/addc, 0 multiplies)
        u0 = t0
        u1, c1 = add32(t1, t0)
        u2, c2 = add32(t2, t1, c1)
        u3, _ = add32(t3, t2, c2)

        q0 = u0
        q1 = u1
        q2, d2 = add32(u2, t0)
        q3, _ = add32(u3, t1, d2)

        # Step B: 128-bit boundary carries cp (from T_lo + (Q<<32)) and cn (from q3+q0)
        a1, k1 = add32(t1, q0)
        a2, k2 = add32(t2, q1, k1)
        a3, cp = add32(t3, q2, k2)
        b3, cn = add32(q3, q0)
        if a1 != q1 or a2 != q2 or a3 != b3:
            low_zero_violations += 1

        # Step C: (p0, p1) = q3 + cp - cn (q3 == 0 => cn == 0, so q3 - cn never borrows)
        p0_tmp, b_q3 = sub32(q3, cn)
        if b_q3 != 0:
            borrow_violations += 1
        p0, p1 = add32(p0_tmp, cp)

        # Step D: R[0..4] = Q + (Q >> 32)
        r0, rc = add32(q0, q1)
        r1, rc = add32(q1, q2, rc)
        r2, rc = add32(q2, q3, rc)
        r3, r4 = add32(q3, 0, rc)

        # Step E: S[0..11] = (Q*p_384 + T_lo) >> 128 in [0, p_384 - 1], final borrow == 0
        s = [0] * 12
        s[0], bw = sub32(p0, r0)
        s[1], bw = sub32(p1, r1, bw)
        s[2], bw = sub32(0, r2, bw)
        s[3], bw = sub32(0, r3, bw)
        s[4], b4 = sub32(0, r4, bw)
        fill = MASK32 if b4 else 0
        s[5] = fill
        s[6] = fill
        s[7] = fill
        s[8], bw = sub32(q0, 0, b4)
        s[9], bw = sub32(q1, 0, bw)
        s[10], bw = sub32(q2, 0, bw)
        s[11], b_final = sub32(q3, 0, bw)
        if b_final != 0:
            borrow_violations += 1

        # Step F: Accumulate S[0..11] into w[off+4 .. off+15] with carry propagation
        carry = 0
        for i in range(12):
            w[off + 4 + i], carry = add32(w[off + 4 + i], s[i], carry)
        idx = off + 16
        while carry and idx < 24:
            w[idx], carry = add32(w[idx], 0, carry)
            idx += 1
        w_top += carry

    ledger.check(w_top in (0, 1), f"Unexpected P-384 top carry: {w_top}")
    res = w[12:24]
    # Branchless fold of top_carry * 2^384 == top_carry * (2^128 + 2^96 - 2^32 + 1) (mod p_384)
    mask = MASK32 if w_top == 1 else 0
    carry = 0
    for i in range(12):
        res[i], carry = add32(res[i], P384_DELTA_LIMBS[i] & mask, carry)
    fold_overflow = carry
    if fold_overflow != 0:
        borrow_violations += 1

    return res, {
        "borrow_violations": borrow_violations,
        "low_zero_violations": low_zero_violations,
        "top_carry": w_top,
        "fold_overflow": fold_overflow,
    }


def p384_fermat_inv_chain(a: int, p: int = P384_P) -> tuple[int, int, int]:
    """Verified short 383S + 14M Fermat inversion chain for p_384 - 2 (0 B local table)."""
    s_cnt = 0
    m_cnt = 0

    def sqrn(val: int, k: int) -> int:
        nonlocal s_cnt
        for _ in range(k):
            val = (val * val) % p
            s_cnt += 1
        return val

    def mul(u: int, v: int) -> int:
        nonlocal m_cnt
        m_cnt += 1
        return (u * v) % p

    x1 = a % p
    x2 = mul(sqrn(x1, 1), x1)
    x3 = mul(sqrn(x2, 1), x1)
    x6 = mul(sqrn(x3, 3), x3)
    x12 = mul(sqrn(x6, 6), x6)
    x15 = mul(sqrn(x12, 3), x3)
    x30 = mul(sqrn(x15, 15), x15)
    x60 = mul(sqrn(x30, 30), x30)
    x120 = mul(sqrn(x60, 60), x60)
    x240 = mul(sqrn(x120, 120), x120)
    x255 = mul(sqrn(x240, 15), x15)
    t1 = mul(sqrn(x255, 31), x30)
    t2 = mul(sqrn(t1, 2), x2)
    t3 = mul(sqrn(t2, 94), x30)
    out = mul(sqrn(t3, 2), x1)
    return out, s_cnt, m_cnt


def p384_fermat_chain_exponent() -> tuple[int, int, int]:
    s_cnt = 0
    m_cnt = 0

    def sqrn(e: int, k: int) -> int:
        nonlocal s_cnt
        s_cnt += k
        return e << k

    def mul(e1: int, e2: int) -> int:
        nonlocal m_cnt
        m_cnt += 1
        return e1 + e2

    x1 = 1
    x2 = mul(sqrn(x1, 1), x1)
    x3 = mul(sqrn(x2, 1), x1)
    x6 = mul(sqrn(x3, 3), x3)
    x12 = mul(sqrn(x6, 6), x6)
    x15 = mul(sqrn(x12, 3), x3)
    x30 = mul(sqrn(x15, 15), x15)
    x60 = mul(sqrn(x30, 30), x30)
    x120 = mul(sqrn(x60, 60), x60)
    x240 = mul(sqrn(x120, 120), x120)
    x255 = mul(sqrn(x240, 15), x15)
    t1 = mul(sqrn(x255, 31), x30)
    t2 = mul(sqrn(t1, 2), x2)
    t3 = mul(sqrn(t2, 94), x30)
    out = mul(sqrn(t3, 2), x1)
    return out, s_cnt, m_cnt


def verify_p384(rng: random.Random, ledger: CheckLedger) -> dict[str, Any]:
    # 1. Curve constants & group law (MR-50 probable primality; formal ECPP in Phase 3)
    ledger.check(is_probable_prime_mr50(P384_P), "P-384 p failed MR-50")
    ledger.check(is_probable_prime_mr50(P384_N), "P-384 n failed MR-50")
    g = (P384_GX, P384_GY)
    ledger.check(sw_is_on_curve(g, P384_A, P384_B, P384_P), "P-384 G not on curve")
    ledger.check(sw_mul(P384_N, g, P384_A, P384_P) is None, "P-384 [n]G != O")
    ledger.check(
        sw_mul(P384_N - 1, g, P384_A, P384_P) == (P384_GX, (-P384_GY) % P384_P),
        "P-384 [n-1]G != -G",
    )
    j_val = j_invariant(P384_A, P384_B, P384_P, ledger)
    ledger.check(j_val not in (0, 1728 % P384_P), "Unexpected special j-invariant for P-384")
    twist_order = 2 * (P384_P + 1) - P384_N
    twist_mr50 = is_probable_prime_mr50(twist_order)
    ledger.check(twist_mr50, "P-384 twist order failed MR-50")

    # 2. Exact congruence -p_384^{-1} == 1 + 2^32 + 2^64 (mod 2^128)
    inv_neg_p_128 = (-pow(P384_P, -1, 1 << 128)) % (1 << 128)
    expected_128 = 1 + (1 << 32) + (1 << 64)
    ledger.check(inv_neg_p_128 == expected_128, "P-384 mod 2^128 congruence failed")
    ledger.check(((-P384_P) * expected_128) % (1 << 128) == 1, "P-384 inverse check failed")

    # 3. Limb-by-limb 128-128-128 reducer: sloppy [0, 2^384) + canonical [0, p_384) bit-exact
    r_inv_384 = pow(1 << 384, -1, P384_P)
    adversarial_pairs = [
        (0, 0),
        (0, 1),
        (1, 1),
        (1, P384_P - 1),
        (P384_P - 1, P384_P - 1),
        (P384_P, P384_P),
        (P384_P, (1 << 384) - 1),
        ((1 << 384) - 1, (1 << 384) - 1),
        ((1 << 128) - 1, (1 << 384) - 1),
        (1 << 383, 1 << 383),
    ]
    adversarial_direct = [
        0,
        1,
        P384_P,
        (1 << 384) - 1,
        (1 << 384),
        (1 << 768) - 1,
        (1 << 768) - (1 << 384),
        P384_P * ((1 << 384) - 1),
    ]

    total_tests = 0
    borrow_viols = 0
    low_zero_viols = 0
    fold_overflows = 0
    top_carry_hist = {"0": 0, "1": 0}
    sloppy_noncanonical_count = 0
    max_sloppy_output = 0
    t_eq_p_sloppy_eq_p = False
    t_eq_p_canon_eq_0 = False

    def check_t(t_int: int) -> None:
        nonlocal total_tests, borrow_viols, low_zero_viols, fold_overflows
        nonlocal sloppy_noncanonical_count, max_sloppy_output
        nonlocal t_eq_p_sloppy_eq_p, t_eq_p_canon_eq_0
        t_limbs = int_to_limbs(t_int, 24)
        sloppy_limbs, stats = p384_mont_red768_limbs(t_limbs, ledger)
        sloppy_int = limbs_to_int(sloppy_limbs)
        borrow_viols += stats["borrow_violations"]
        low_zero_viols += stats["low_zero_violations"]
        fold_overflows += stats["fold_overflow"]
        top_carry_hist[str(stats["top_carry"])] += 1
        if sloppy_int > max_sloppy_output:
            max_sloppy_output = sloppy_int
        if sloppy_int >= P384_P:
            sloppy_noncanonical_count += 1

        expected = (t_int * r_inv_384) % P384_P
        # Sloppy invariant check: in [0, 2^384) and congruent mod p_384
        ledger.check(sloppy_int < (1 << 384), "P-384 sloppy output >= 2^384")
        ledger.check(sloppy_int % P384_P == expected, "P-384 sloppy modular mismatch")

        # Canonicalization check: branchless csub_p yields strict bit-for-bit canonical [0, p_384)
        canon_limbs, did_sub = csub_p_limbs(sloppy_limbs, P384_P_LIMBS)
        expected_limbs = int_to_limbs(expected, 12)
        ledger.check(did_sub == (sloppy_int >= P384_P), "P-384 csub_p predicate mismatch")
        ledger.check(canon_limbs == expected_limbs, "P-384 canonical bit-exact mismatch")

        if t_int == P384_P:
            t_eq_p_sloppy_eq_p = (sloppy_int == P384_P)
            t_eq_p_canon_eq_0 = (limbs_to_int(canon_limbs) == 0)
        total_tests += 1

    for a, b in adversarial_pairs:
        t_limbs = schoolbook_mul_limbs(int_to_limbs(a, 12), int_to_limbs(b, 12))
        ledger.check(limbs_to_int(t_limbs) == a * b, "P-384 schoolbook limb mul mismatch")
        check_t(a * b)
    for t_val in adversarial_direct:
        check_t(t_val)
    for _ in range(N_RANDOM_REDUCER):
        a = rng.randrange(0, 1 << 384)
        b = rng.randrange(0, 1 << 384)
        check_t(a * b)

    ledger.check(borrow_viols == 0, "P-384 borrow_violations != 0")
    ledger.check(low_zero_viols == 0, "P-384 low_zero_violations != 0")
    ledger.check(fold_overflows == 0, "P-384 fold_overflows != 0")
    ledger.check(t_eq_p_sloppy_eq_p and t_eq_p_canon_eq_0, "P-384 T=p sloppy/canonical edge check failed")

    # 4. Verified short 383S + 14M Fermat inversion chain
    exp_val, s_cnt, m_cnt = p384_fermat_chain_exponent()
    ledger.check(exp_val == P384_P - 2, "P-384 Fermat exponent mismatch")
    ledger.check((s_cnt, m_cnt) == (383, 14), f"Unexpected P-384 chain cost: {s_cnt}S+{m_cnt}M")
    for edge in (0, P384_P):
        inv_e, sc, mc = p384_fermat_inv_chain(edge)
        ledger.check(inv_e == 0 and (sc, mc) == (383, 14), "P-384 Fermat edge failed")
    for _ in range(N_RANDOM_INV):
        a = rng.randrange(1, P384_P)
        inv_a, sc, mc = p384_fermat_inv_chain(a)
        ledger.check((a * inv_a) % P384_P == 1, "P-384 Fermat inversion failed")
        ledger.check((sc, mc) == (383, 14), "P-384 Fermat op count drift")

    return {
        "curve": "NIST P-384 (secp384r1)",
        "p_bits": P384_P.bit_length(),
        "n_bits": P384_N.bit_length(),
        "p_hex": f"0x{P384_P:096x}",
        "n_hex": f"0x{P384_N:096x}",
        "primality": {
            "p": {"probable_prime_mr50": True, "formal_certificate": "pending_ecpp_phase3"},
            "n": {"probable_prime_mr50": True, "formal_certificate": "pending_ecpp_phase3"},
            "twist_order": {
                "bits": twist_order.bit_length(),
                "probable_prime_mr50": twist_mr50,
                "formal_certificate": "pending_ecpp_phase3",
            },
        },
        "generator_on_curve": True,
        "nG_is_infinity": True,
        "j_invariant_special": False,
        "automorphism_group": "Z/2",
        "montgomery_congruence": "-p_384^{-1} == 1 + 2^32 + 2^64 (mod 2^128)",
        "montgomery_congruence_hex": f"0x{inv_neg_p_128:032x}",
        "reducer_128_128_128": {
            "output_representation": "sloppy [0, 2^384) mod p_384; canonical [0, p_384) via 1-pass branchless csub_p",
            "total_tests": total_tests,
            "random_tests": N_RANDOM_REDUCER,
            "adversarial_tests": total_tests - N_RANDOM_REDUCER,
            "borrow_violations": borrow_viols,
            "low_zero_violations": low_zero_viols,
            "fold_overflows": fold_overflows,
            "top_carry_histogram": top_carry_hist,
            "sloppy_noncanonical_count": sloppy_noncanonical_count,
            "t_eq_p_maps_to_sloppy_p_then_canonical_0": (t_eq_p_sloppy_eq_p and t_eq_p_canon_eq_0),
            "canonical_bit_exact_after_csub_p": True,
            "max_sloppy_output_lt_2_384": max_sloppy_output < (1 << 384),
        },
        "fermat_chain": {
            "squarings": s_cnt,
            "multiplications": m_cnt,
            "exponent_exact": True,
            "random_inversions_tested": N_RANDOM_INV,
            "edge_cases_zero_and_p_tested": True,
        },
    }


# ===========================================================================
# 2. Ed448 Goldilocks (RFC 7748 / RFC 8032)
# ===========================================================================

ED448_P = (1 << 448) - (1 << 224) - 1
ED448_P_LIMBS = int_to_limbs(ED448_P, 14)
ED448_L = (1 << 446) - 13818066809895115352007386748515426880336692474882178609894547503885
ED448_COFACTOR = 4
ED448_D = (-39081) % ED448_P
ED448_BX = 224580040295924300187604334099896036246789641632564134246125461686950415467406032909029192869357953282578032075146446173674602635247710
ED448_BY = 298819210078481492676017930443930673437544040154080242095928241372331506189835876003536878655418784733982303233503462500531545062832660
ED448_DELTA_LIMBS = int_to_limbs((1 << 224) + 1, 14)


def ed448_mont_red896_limbs(t_limbs: list[int], ledger: CheckLedger) -> tuple[list[int], dict[str, int]]:
    """Limb-by-limb 2-block radix-2^224 (`224-224`) zero-multiply Montgomery reducer.

    Uses -p_448^{-1} == 1 (mod 2^224) => Q = T_lo, S = (Q << 224) - Q.
    Input:  t_limbs[0..27] representing T in [0, 2^896 - 1].
    Output: sloppy u_limbs[0..13] in [0, 2^448 - 1] with u == T * 2^{-448} (mod p_448).
            Apply `csub_p_limbs(u_limbs, ED448_P_LIMBS)` for canonical [0, p_448).
    """
    ledger.check(len(t_limbs) == 28, "ed448_mont_red896_limbs requires 28 u32 limbs")
    w = list(t_limbs)
    w_top = 0
    borrow_violations = 0

    for r in range(2):
        off = 7 * r
        q = w[off : off + 7]

        s = [0] * 14
        bw = 0
        for i in range(7):
            s[i], bw = sub32(0, q[i], bw)
        for i in range(7):
            s[7 + i], bw = sub32(q[i], 0, bw)
        if bw != 0:
            borrow_violations += 1

        carry = 0
        for i in range(14):
            w[off + 7 + i], carry = add32(w[off + 7 + i], s[i], carry)
        idx = off + 21
        while carry and idx < 28:
            w[idx], carry = add32(w[idx], 0, carry)
            idx += 1
        w_top += carry

    ledger.check(w_top in (0, 1), f"Unexpected Ed448 top carry: {w_top}")
    res = w[14:28]
    # Branchless fold of top_carry * 2^448 == top_carry * (2^224 + 1) (mod p_448)
    mask = MASK32 if w_top == 1 else 0
    carry = 0
    for i in range(14):
        res[i], carry = add32(res[i], ED448_DELTA_LIMBS[i] & mask, carry)
    fold_overflow = carry
    if fold_overflow != 0:
        borrow_violations += 1

    return res, {
        "borrow_violations": borrow_violations,
        "top_carry": w_top,
        "fold_overflow": fold_overflow,
    }


def ed448_golden_karatsuba_limbs(
    a_limbs: list[int], b_limbs: list[int], ledger: CheckLedger
) -> list[int]:
    """2-half Golden-Ratio Karatsuba multiplication mod p_448 (14x u32 = 7 + 7 limbs).

    Returns sloppy 14-limb residue in [0, 2^448 - 1]; apply `csub_p_limbs` for [0, p_448).
    """
    ledger.check(len(a_limbs) == 14 and len(b_limbs) == 14, "Golden Karatsuba requires 14x u32 limbs")
    a0, a1 = a_limbs[:7], a_limbs[7:]
    b0, b1 = b_limbs[:7], b_limbs[7:]

    p0 = schoolbook_mul_limbs(a0, b0)
    p1 = schoolbook_mul_limbs(a1, b1)

    sa = [0] * 7
    ca = 0
    for i in range(7):
        sa[i], ca = add32(a0[i], a1[i], ca)
    sb = [0] * 7
    cb = 0
    for i in range(7):
        sb[i], cb = add32(b0[i], b1[i], cb)

    p2_base = schoolbook_mul_limbs(sa, sb)
    p2_top = 0
    if ca:
        c = 0
        for i in range(7):
            p2_base[7 + i], c = add32(p2_base[7 + i], sb[i], c)
        p2_top += c
    if cb:
        c = 0
        for i in range(7):
            p2_base[7 + i], c = add32(p2_base[7 + i], sa[i], c)
        p2_top += c
    if ca and cb:
        p2_top += 1

    u_all = [0] * 14
    u2 = 0
    for i in range(14):
        u_all[i], u2 = add32(p0[i], p1[i], u2)
    u0, u1 = u_all[:7], u_all[7:]

    v_all = [0] * 14
    bw = 0
    for i in range(14):
        v_all[i], bw = sub32(p2_base[i], p0[i], bw)
    v2 = p2_top - bw
    ledger.check(v2 >= 0, f"Unexpected negative v2 in Golden Karatsuba: {v2}")
    v0, v1 = v_all[:7], v_all[7:]

    low = [0] * 7
    c = u2 + v2
    for i in range(7):
        s = u0[i] + v1[i] + c
        low[i] = s & MASK32
        c = s >> 32
    c_l = c

    high = [0] * 7
    c = u2 + 2 * v2 + c_l
    for i in range(7):
        s = u1[i] + v0[i] + v1[i] + c
        high[i] = s & MASK32
        c = s >> 32
    c_h = c

    # Fold c_h * phi^2 == c_h + c_h * phi
    c = c_h
    for i in range(7):
        low[i], c = add32(low[i], 0, c)
    c += c_h
    for i in range(7):
        high[i], c = add32(high[i], 0, c)
    c_f = c
    ledger.check(c_f in (0, 1), f"Unexpected c_f in Golden Karatsuba: {c_f}")

    # Branchless second fold if c_f == 1
    c = c_f
    for i in range(7):
        low[i], c = add32(low[i], 0, c)
    c += c_f
    for i in range(7):
        high[i], c = add32(high[i], 0, c)
    ledger.check(c == 0, "Second Golden Karatsuba fold overflowed")

    return low + high


def ed448_fermat_inv_chain(a: int, p: int = ED448_P) -> tuple[int, int, int]:
    """Verified short 447S + 13M Fermat inversion chain for p_448 - 2 (0 B local table)."""
    s_cnt = 0
    m_cnt = 0

    def sqrn(val: int, k: int) -> int:
        nonlocal s_cnt
        for _ in range(k):
            val = (val * val) % p
            s_cnt += 1
        return val

    def mul(u: int, v: int) -> int:
        nonlocal m_cnt
        m_cnt += 1
        return (u * v) % p

    x1 = a % p
    x2 = mul(sqrn(x1, 1), x1)
    x3 = mul(sqrn(x2, 1), x1)
    x6 = mul(sqrn(x3, 3), x3)
    x9 = mul(sqrn(x6, 3), x3)
    x18 = mul(sqrn(x9, 9), x9)
    x36 = mul(sqrn(x18, 18), x18)
    x37 = mul(sqrn(x36, 1), x1)
    x74 = mul(sqrn(x37, 37), x37)
    x111 = mul(sqrn(x74, 37), x37)
    x222 = mul(sqrn(x111, 111), x111)
    x223 = mul(sqrn(x222, 1), x1)
    t = mul(sqrn(x223, 223), x222)
    out = mul(sqrn(t, 2), x1)
    return out, s_cnt, m_cnt


def ed448_fermat_chain_exponent() -> tuple[int, int, int]:
    s_cnt = 0
    m_cnt = 0

    def sqrn(e: int, k: int) -> int:
        nonlocal s_cnt
        s_cnt += k
        return e << k

    def mul(e1: int, e2: int) -> int:
        nonlocal m_cnt
        m_cnt += 1
        return e1 + e2

    x1 = 1
    x2 = mul(sqrn(x1, 1), x1)
    x3 = mul(sqrn(x2, 1), x1)
    x6 = mul(sqrn(x3, 3), x3)
    x9 = mul(sqrn(x6, 3), x3)
    x18 = mul(sqrn(x9, 9), x9)
    x36 = mul(sqrn(x18, 18), x18)
    x37 = mul(sqrn(x36, 1), x1)
    x74 = mul(sqrn(x37, 37), x37)
    x111 = mul(sqrn(x74, 37), x37)
    x222 = mul(sqrn(x111, 111), x111)
    x223 = mul(sqrn(x222, 1), x1)
    t = mul(sqrn(x223, 223), x222)
    out = mul(sqrn(t, 2), x1)
    return out, s_cnt, m_cnt


def verify_ed448(rng: random.Random, ledger: CheckLedger) -> dict[str, Any]:
    # 1. Deterministic BLS N+1 primality proof for p_448; MR-50 for l_448 and twist l'
    # Since p_448 == 3 (mod 4), Q = -1 is a quadratic non-residue mod p_448, ensuring
    # 2^224 divides the rank of apparition (whereas Q = 1 always forces U_{(N+1)/2} == 0).
    p_lucas, q_lucas = None, -1
    for p_cand in range(1, 200):
        disc = p_cand * p_cand - 4 * q_lucas
        if disc > 0 and math.isqrt(disc) ** 2 != disc and jacobi_symbol(disc, ED448_P) == -1:
            u_half, _ = lucas_uv_mod(p_cand, q_lucas, (ED448_P + 1) // 2, ED448_P)
            u_third, _ = lucas_uv_mod(p_cand, q_lucas, (ED448_P + 1) // 3, ED448_P)
            if math.gcd(u_half, ED448_P) == 1 and math.gcd(u_third, ED448_P) == 1:
                p_lucas = p_cand
                break
    ledger.check(p_lucas is not None, "Failed to find Lucas parameter for Ed448 p_448")
    p448_cert = verify_bls_n_plus_1_prime(ED448_P, [(2, 224), (3, 1)], int(p_lucas), q_lucas, ledger)

    ledger.check(is_probable_prime_mr50(ED448_L), "Ed448 l failed MR-50")
    b_ed = (ED448_BX, ED448_BY)
    ledger.check(ed448_is_on_curve(b_ed, ED448_D, ED448_P), "Ed448 B not on curve")
    ledger.check(ed448_mul(ED448_L, b_ed, ED448_D, ED448_P) == (0, 1), "Ed448 [l]B != O")
    ledger.check(
        ed448_mul(ED448_L - 1, b_ed, ED448_D, ED448_P) == ((-ED448_BX) % ED448_P, ED448_BY),
        "Ed448 [l-1]B != -B",
    )

    group_order = ED448_COFACTOR * ED448_L
    twist_order = 2 * (ED448_P + 1) - group_order
    ledger.check(twist_order % 4 == 0, "Ed448 twist order not divisible by 4")
    twist_prime_factor = twist_order // 4
    twist_mr50 = is_probable_prime_mr50(twist_prime_factor)
    ledger.check(twist_mr50, "Ed448 twist l' failed MR-50")

    # 2. Zero-sqrt birational map Edwards448 <-> Montgomery <-> Short Weierstrass
    inv_1_minus_d = pow((1 - ED448_D) % ED448_P, -1, ED448_P)
    a_mont = (2 * (1 + ED448_D) * inv_1_minus_d) % ED448_P
    b_mont = (4 * inv_1_minus_d) % ED448_P
    inv_b_mont = pow(b_mont, -1, ED448_P)
    inv_3 = pow(3, -1, ED448_P)
    inv_27 = pow(27, -1, ED448_P)

    a_sw = ((3 - a_mont * a_mont) * inv_3 * inv_b_mont * inv_b_mont) % ED448_P
    b_sw = ((2 * pow(a_mont, 3, ED448_P) - 9 * a_mont) * inv_27 * pow(inv_b_mont, 3, ED448_P)) % ED448_P
    j_val = j_invariant(a_sw, b_sw, ED448_P, ledger)
    ledger.check(j_val not in (0, 1728 % ED448_P), "Unexpected special j-invariant for Ed448")

    shift = (a_mont * inv_3 * inv_b_mont) % ED448_P
    shift_mont = (a_mont * inv_3) % ED448_P

    def ed_to_sw(pt: tuple[int, int]) -> tuple[int, int] | None:
        x, y = pt
        if x == 0 and y == 1:
            return None
        ledger.check(y != 1 and x != 0, "Invalid exceptional Ed448 subgroup point")
        u = ((1 + y) * pow((1 - y) % ED448_P, -1, ED448_P)) % ED448_P
        v = (u * pow(x, -1, ED448_P)) % ED448_P
        ledger.check(
            (b_mont * v * v - (u * u * u + a_mont * u * u + u)) % ED448_P == 0,
            "Ed448 Montgomery image off-curve",
        )
        return ((u * inv_b_mont + shift) % ED448_P, (v * inv_b_mont) % ED448_P)

    def sw_to_ed(pt: tuple[int, int] | None) -> tuple[int, int]:
        if pt is None:
            return (0, 1)
        x_sw, y_sw = pt
        u = (b_mont * x_sw - shift_mont) % ED448_P
        v = (b_mont * y_sw) % ED448_P
        x = (u * pow(v, -1, ED448_P)) % ED448_P
        y = ((u - 1) * pow((u + 1) % ED448_P, -1, ED448_P)) % ED448_P
        return (x, y)

    b_sw_pt = ed_to_sw(b_ed)
    ledger.check(sw_is_on_curve(b_sw_pt, a_sw, b_sw, ED448_P), "Ed448 SW basepoint off-curve")
    ledger.check(sw_to_ed(b_sw_pt) == b_ed, "Ed448 inverse map failed on basepoint")
    ledger.check(sw_mul(ED448_L, b_sw_pt, a_sw, ED448_P) is None, "Ed448 [l]B_sw != O")

    for _ in range(N_RANDOM_EC):
        k1 = rng.randrange(1, ED448_L)
        k2 = rng.randrange(1, ED448_L)
        p1_ed = ed448_mul(k1, b_ed, ED448_D, ED448_P)
        p2_ed = ed448_mul(k2, b_ed, ED448_D, ED448_P)
        sum_ed = ed448_add(p1_ed, p2_ed, ED448_D, ED448_P)

        p1_sw = ed_to_sw(p1_ed)
        p2_sw = ed_to_sw(p2_ed)
        sum_sw = sw_add(p1_sw, p2_sw, a_sw, ED448_P)
        ledger.check(sw_is_on_curve(sum_sw, a_sw, b_sw, ED448_P), "Ed448 SW sum off-curve")
        ledger.check(ed_to_sw(sum_ed) == sum_sw, "Ed448 birational homomorphism failed")
        ledger.check(sw_to_ed(sum_sw) == sum_ed, "Ed448 inverse birational map failed")

    # 3. Exact congruence -p_448^{-1} == 1 (mod 2^224)
    inv_neg_p_224 = (-pow(ED448_P, -1, 1 << 224)) % (1 << 224)
    ledger.check(inv_neg_p_224 == 1, "Ed448 mod 2^224 congruence failed")

    # 4. 224-224 reducer & Golden Karatsuba: sloppy [0, 2^448) + canonical [0, p_448) bit-exact
    r_inv_448 = pow(1 << 448, -1, ED448_P)
    adversarial_pairs = [
        (0, 0),
        (0, 1),
        (1, 1),
        (1, ED448_P - 1),
        (ED448_P - 1, ED448_P - 1),
        (ED448_P, ED448_P),
        (ED448_P, (1 << 448) - 1),
        ((1 << 448) - 1, (1 << 448) - 1),
        ((1 << 224) - 1, (1 << 224) - 1),
        ((1 << 224), (1 << 224)),
        ((1 << 448) - (1 << 224), (1 << 448) - 1),
    ]
    adversarial_direct = [0, 1, ED448_P, (1 << 448) - 1, (1 << 896) - 1]

    mont_tests = 0
    mont_borrow_viols = 0
    mont_fold_overflows = 0
    mont_top_hist = {"0": 0, "1": 0}
    mont_noncanon = 0
    t_eq_p_sloppy_eq_p = False
    t_eq_p_canon_eq_0 = False

    kar_tests = 0
    kar_noncanon = 0

    def check_mont_t(t_int: int) -> None:
        nonlocal mont_tests, mont_borrow_viols, mont_fold_overflows, mont_noncanon
        nonlocal t_eq_p_sloppy_eq_p, t_eq_p_canon_eq_0
        sloppy_limbs, stats = ed448_mont_red896_limbs(int_to_limbs(t_int, 28), ledger)
        sloppy_int = limbs_to_int(sloppy_limbs)
        mont_borrow_viols += stats["borrow_violations"]
        mont_fold_overflows += stats["fold_overflow"]
        mont_top_hist[str(stats["top_carry"])] += 1
        if sloppy_int >= ED448_P:
            mont_noncanon += 1

        expected = (t_int * r_inv_448) % ED448_P
        ledger.check(sloppy_int < (1 << 448), "Ed448 224-224 sloppy >= 2^448")
        ledger.check(sloppy_int % ED448_P == expected, "Ed448 224-224 modular mismatch")

        canon_limbs, did_sub = csub_p_limbs(sloppy_limbs, ED448_P_LIMBS)
        ledger.check(did_sub == (sloppy_int >= ED448_P), "Ed448 224-224 csub_p predicate mismatch")
        ledger.check(canon_limbs == int_to_limbs(expected, 14), "Ed448 224-224 canonical mismatch")
        if t_int == ED448_P:
            t_eq_p_sloppy_eq_p = (sloppy_int == ED448_P)
            t_eq_p_canon_eq_0 = (limbs_to_int(canon_limbs) == 0)
        mont_tests += 1

    def check_kar_ab(a: int, b: int) -> None:
        nonlocal kar_tests, kar_noncanon
        sloppy_limbs = ed448_golden_karatsuba_limbs(int_to_limbs(a, 14), int_to_limbs(b, 14), ledger)
        sloppy_int = limbs_to_int(sloppy_limbs)
        if sloppy_int >= ED448_P:
            kar_noncanon += 1
        expected = (a * b) % ED448_P
        ledger.check(sloppy_int < (1 << 448), "Ed448 Karatsuba sloppy >= 2^448")
        ledger.check(sloppy_int % ED448_P == expected, "Ed448 Karatsuba modular mismatch")

        canon_limbs, did_sub = csub_p_limbs(sloppy_limbs, ED448_P_LIMBS)
        ledger.check(did_sub == (sloppy_int >= ED448_P), "Ed448 Karatsuba csub_p predicate mismatch")
        ledger.check(canon_limbs == int_to_limbs(expected, 14), "Ed448 Karatsuba canonical mismatch")
        kar_tests += 1

    for a, b in adversarial_pairs:
        check_mont_t(a * b)
        check_kar_ab(a, b)
    for t_val in adversarial_direct:
        check_mont_t(t_val)
    for _ in range(N_RANDOM_REDUCER):
        a = rng.randrange(0, 1 << 448)
        b = rng.randrange(0, 1 << 448)
        check_mont_t(a * b)
        check_kar_ab(a, b)

    ledger.check(mont_borrow_viols == 0 and mont_fold_overflows == 0, "Ed448 224-224 carry/borrow error")
    ledger.check(t_eq_p_sloppy_eq_p and t_eq_p_canon_eq_0, "Ed448 T=p sloppy/canonical edge check failed")

    # 5. Verified short 447S + 13M Fermat inversion chain
    exp_val, s_cnt, m_cnt = ed448_fermat_chain_exponent()
    ledger.check(exp_val == ED448_P - 2, "Ed448 Fermat exponent mismatch")
    ledger.check((s_cnt, m_cnt) == (447, 13), f"Unexpected Ed448 chain cost: {s_cnt}S+{m_cnt}M")
    for edge in (0, ED448_P):
        inv_e, sc, mc = ed448_fermat_inv_chain(edge)
        ledger.check(inv_e == 0 and (sc, mc) == (447, 13), "Ed448 Fermat edge failed")
    for _ in range(N_RANDOM_INV):
        a = rng.randrange(1, ED448_P)
        inv_a, sc, mc = ed448_fermat_inv_chain(a)
        ledger.check((a * inv_a) % ED448_P == 1, "Ed448 Fermat inversion failed")
        ledger.check((sc, mc) == (447, 13), "Ed448 Fermat op count drift")

    return {
        "curve": "Ed448 Goldilocks (RFC 7748 / RFC 8032)",
        "p_bits": ED448_P.bit_length(),
        "l_bits": ED448_L.bit_length(),
        "cofactor": ED448_COFACTOR,
        "primality": {
            "p": p448_cert,
            "l": {"probable_prime_mr50": True, "formal_certificate": "pending_ecpp_phase3"},
            "twist_prime_factor": {
                "cofactor": 4,
                "bits": twist_prime_factor.bit_length(),
                "probable_prime_mr50": twist_mr50,
                "formal_certificate": "pending_ecpp_phase3",
            },
        },
        "basepoint_on_curve": True,
        "lB_is_identity": True,
        "j_invariant_special": False,
        "automorphism_group": "Z/2",
        "montgomery_congruence": "-p_448^{-1} == 1 (mod 2^224)",
        "reducer_224_224": {
            "output_representation": "sloppy [0, 2^448) mod p_448; canonical [0, p_448) via 1-pass branchless csub_p",
            "total_tests": mont_tests,
            "random_tests": N_RANDOM_REDUCER,
            "adversarial_tests": mont_tests - N_RANDOM_REDUCER,
            "borrow_violations": mont_borrow_viols,
            "fold_overflows": mont_fold_overflows,
            "top_carry_histogram": mont_top_hist,
            "sloppy_noncanonical_count": mont_noncanon,
            "t_eq_p_maps_to_sloppy_p_then_canonical_0": (t_eq_p_sloppy_eq_p and t_eq_p_canon_eq_0),
            "canonical_bit_exact_after_csub_p": True,
        },
        "golden_ratio_karatsuba": {
            "output_representation": "sloppy [0, 2^448) mod p_448; canonical [0, p_448) via 1-pass branchless csub_p",
            "total_tests": kar_tests,
            "random_tests": N_RANDOM_REDUCER,
            "adversarial_tests": kar_tests - N_RANDOM_REDUCER,
            "sloppy_noncanonical_count": kar_noncanon,
            "canonical_bit_exact_after_csub_p": True,
        },
        "birational_map_ed448_to_sw": {
            "requires_sqrt": False,
            "random_subgroup_homomorphism_tests": N_RANDOM_EC,
            "inverse_roundtrip_verified": True,
            "a_mont_hex": f"0x{a_mont:0112x}",
            "b_mont_hex": f"0x{b_mont:0112x}",
        },
        "fermat_chain": {
            "squarings": s_cnt,
            "multiplications": m_cnt,
            "exponent_exact": True,
            "random_inversions_tested": N_RANDOM_INV,
            "edge_cases_zero_and_p_tested": True,
        },
    }


# ===========================================================================
# 3. BLS12-381 G1 (381-bit field, 255-bit subgroup, j=0, Z/6 GLV)
# ===========================================================================

BLS_U = -0xD201000000010000
BLS_P = 0x1A0111EA397FE69A4B1BA7B6434BACD764774B84F38512BF6730D2A0F6B0F6241EABFFFEB153FFFFB9FEFFFFFFFFAAAB
BLS_R = 0x73EDA753299D7D483339D80809A1D80553BDA402FFFE5BFEFFFFFFFF00000001
BLS_A = 0
BLS_B = 4
BLS_G1X = 0x17F1D3A73197D7942695638C4FA9AC0FC3688C4F9774B905A14E3A3F171BAC586C55E83FF97A1AEFFB3AF00ADB22C6BB
BLS_G1Y = 0x08B3F481E3AAA0F1A09E30ED741D8AE4FCF5E095D5D00AF600DB18CB2C04B3EDD03CC744A2888AE40CAA232946C5E7E1
BLS_P_LIMBS = int_to_limbs(BLS_P, 12)
BLS_N0 = (-pow(BLS_P, -1, BASE32)) & MASK32  # 0xfffcfffd

# Exact prime factorization of BLS12-381 r - 1 = u^2 * (|u| - 1) * (|u| + 1)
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


def bls12_381_cios_mul_limbs(a: list[int], b: list[int], ledger: CheckLedger) -> list[int]:
    """Exact 12-round CIOS Montgomery multiplication mod p_381 (12x u32) -> canonical [0, p_381)."""
    ledger.check(len(a) == 12 and len(b) == 12, "BLS12-381 CIOS requires 12x u32 limbs")
    t = [0] * 14
    for i in range(12):
        c = 0
        bi = b[i]
        for j in range(12):
            prod = t[j] + a[j] * bi + c
            t[j] = prod & MASK32
            c = prod >> 32
        s = t[12] + c
        t[12] = s & MASK32
        t[13] = s >> 32

        m = (t[0] * BLS_N0) & MASK32
        prod0 = t[0] + m * BLS_P_LIMBS[0]
        ledger.check((prod0 & MASK32) == 0, "BLS12-381 CIOS low limb failed to cancel")
        c = prod0 >> 32
        for j in range(1, 12):
            prod = t[j] + m * BLS_P_LIMBS[j] + c
            t[j - 1] = prod & MASK32
            c = prod >> 32
        s = t[12] + c
        t[11] = s & MASK32
        t[12] = t[13] + (s >> 32)
        t[13] = 0

    ledger.check(t[12] == 0, "BLS12-381 CIOS overflowed 384 bits (3 spare MSB violated)")
    res_limbs = t[:12]
    # Because inputs < 2*p_381 and 4*p_381^2/2^384 + p_381 < 2*p_381, at most 1 csub_p needed:
    canon_limbs, _ = csub_p_limbs(res_limbs, BLS_P_LIMBS)
    return canon_limbs


def sliding_window_pow(a: int, exp: int, mod: int, w: int = 5) -> tuple[int, int, int, int]:
    """Evaluate a^exp mod `mod` using w-bit sliding window; returns (val, S, M, tbl_entries)."""
    a %= mod
    m_cnt = 0
    s_cnt = 0
    a2 = (a * a) % mod
    s_cnt += 1
    n_odd = 1 << (w - 1)
    tbl = [0] * (1 << w)
    tbl[1] = a
    for k in range(3, 1 << w, 2):
        tbl[k] = (tbl[k - 2] * a2) % mod
        m_cnt += 1

    bits = bin(exp)[2:]
    n = len(bits)
    i = 0
    res = 1
    started = False
    while i < n:
        if bits[i] == "0":
            if started:
                res = (res * res) % mod
                s_cnt += 1
            i += 1
        else:
            j = min(i + w, n)
            while bits[j - 1] == "0":
                j -= 1
            win_len = j - i
            win_val = int(bits[i:j], 2)
            if not started:
                res = tbl[win_val]
                started = True
            else:
                for _ in range(win_len):
                    res = (res * res) % mod
                    s_cnt += 1
                res = (res * tbl[win_val]) % mod
                m_cnt += 1
            i = j
    return res, s_cnt, m_cnt, n_odd


def verify_bls12_381(rng: random.Random, ledger: CheckLedger) -> dict[str, Any]:
    # 1. Exact parametric construction + deterministic Pratt proof for r_255, MR-50 for p_381
    ledger.check(((BLS_U - 1) ** 2 * (BLS_U ** 4 - BLS_U ** 2 + 1)) // 3 + BLS_U == BLS_P, "BLS p formula failed")
    ledger.check(BLS_U ** 4 - BLS_U ** 2 + 1 == BLS_R, "BLS r formula failed")
    h1 = ((BLS_U - 1) ** 2) // 3
    ledger.check(is_probable_prime_mr50(BLS_P), "BLS12-381 p failed MR-50")

    # Find smallest Pratt primitive root witness for r_255
    r_witness = None
    for cand in range(2, 100):
        if pow(cand, BLS_R - 1, BLS_R) == 1 and all(
            pow(cand, (BLS_R - 1) // q, BLS_R) != 1 for q, _ in BLS_R_MINUS_1_FACTORS
        ):
            r_witness = cand
            break
    ledger.check(r_witness is not None, "Failed to find Pratt witness for BLS12-381 r_255")
    r_cert = verify_pratt_n_minus_1_prime(BLS_R, BLS_R_MINUS_1_FACTORS, int(r_witness), ledger)

    ledger.check(BLS_P.bit_length() == 381, "BLS p bit length != 381")
    ledger.check(BLS_R.bit_length() == 255, "BLS r bit length != 255")
    ledger.check(BLS_N0 == 0xFFFCFFFD, f"Unexpected BLS12-381 n0: {hex(BLS_N0)}")

    g1 = (BLS_G1X, BLS_G1Y)
    ledger.check(sw_is_on_curve(g1, BLS_A, BLS_B, BLS_P), "BLS12-381 G1 not on curve")
    ledger.check(sw_mul(BLS_R, g1, BLS_A, BLS_P) is None, "BLS12-381 [r]G1 != O")
    ledger.check(
        sw_mul(BLS_R - 1, g1, BLS_A, BLS_P) == (BLS_G1X, (-BLS_G1Y) % BLS_P),
        "BLS12-381 [r-1]G1 != -G1",
    )
    ledger.check(j_invariant(BLS_A, BLS_B, BLS_P, ledger) == 0, "BLS12-381 j != 0")

    # 2. Exact Z/6 GLV cube roots beta (mod p_381) and lambda (mod r_255)
    lam1 = (BLS_U * BLS_U - 1) % BLS_R
    lam2 = (-BLS_U * BLS_U) % BLS_R
    ledger.check(pow(lam1, 3, BLS_R) == 1 and lam1 != 1, "BLS lambda1 not cube root of unity")
    ledger.check(pow(lam2, 3, BLS_R) == 1 and lam2 != 1, "BLS lambda2 not cube root of unity")
    ledger.check((1 + lam1 + lam2) % BLS_R == 0, "BLS 1 + lam1 + lam2 != 0")

    ledger.check((BLS_P - 1) % 3 == 0, "3 does not divide p_381 - 1")
    cand_b = None
    for base in range(2, 100):
        c = pow(base, (BLS_P - 1) // 3, BLS_P)
        if c != 1:
            cand_b = c
            break
    ledger.check(cand_b is not None, "Failed to find cube root of unity mod p_381")
    betas = [int(cand_b), (int(cand_b) * int(cand_b)) % BLS_P]
    p_lam1 = sw_mul(lam1, g1, BLS_A, BLS_P)
    ledger.check(p_lam1 is not None and p_lam1[1] == g1[1], "BLS [lam1]G1 y mismatch")
    beta = None
    for b_cand in betas:
        if (b_cand * g1[0]) % BLS_P == p_lam1[0]:
            beta = b_cand
            break
    ledger.check(beta is not None, "Failed to match GLV cube root beta to lambda")
    beta_int = int(beta)
    beta2 = (beta_int * beta_int) % BLS_P
    ledger.check(pow(beta_int, 3, BLS_P) == 1 and beta_int != 1, "BLS beta^3 != 1")
    ledger.check((1 + beta_int + beta2) % BLS_P == 0, "BLS 1 + beta + beta^2 != 0")

    for _ in range(N_RANDOM_EC):
        k = rng.randrange(1, BLS_R)
        pt = sw_mul(k, g1, BLS_A, BLS_P)
        ledger.check(pt is not None, "Random G1 point unexpectedly O")
        x, y = pt  # type: ignore[misc]
        ledger.check(((beta_int * x) % BLS_P, y) == sw_mul(lam1, pt, BLS_A, BLS_P), "BLS GLV mismatch")
        ledger.check((x + beta_int * x + beta2 * x) % BLS_P == 0, "BLS trace zero mismatch")

    # 3. Sliding-window Fermat inversion chain for p_381 - 2
    _, sw_s, sw_m, tbl_odd = sliding_window_pow(5, BLS_P - 2, BLS_P, w=5)
    for _ in range(N_RANDOM_INV):
        a = rng.randrange(1, BLS_P)
        inv_a, sc, mc, _ = sliding_window_pow(a, BLS_P - 2, BLS_P, w=5)
        ledger.check((a * inv_a) % BLS_P == 1, "BLS sliding-window inversion failed")
        ledger.check((sc, mc) == (sw_s, sw_m), "BLS sliding-window op count drift")

    # 4. Exact 12-round CIOS Montgomery multiplication (canonical [0, p_381) bit-exact)
    r_inv_384 = pow(1 << 384, -1, BLS_P)
    adv_pairs = [
        (0, 0),
        (0, 1),
        (1, 1),
        (1, BLS_P - 1),
        (BLS_P - 1, BLS_P - 1),
        (BLS_P, BLS_P),
        (2 * BLS_P - 1, 2 * BLS_P - 1),
        ((1 << 381) - 1, (1 << 381) - 1),
    ]
    cios_tests = 0
    for a, b in adv_pairs:
        got_limbs = bls12_381_cios_mul_limbs(int_to_limbs(a, 12), int_to_limbs(b, 12), ledger)
        exp_limbs = int_to_limbs((a * b * r_inv_384) % BLS_P, 12)
        ledger.check(got_limbs == exp_limbs, "BLS CIOS adversarial canonical mismatch")
        cios_tests += 1
    for _ in range(N_RANDOM_REDUCER):
        a = rng.randrange(0, 2 * BLS_P)
        b = rng.randrange(0, 2 * BLS_P)
        got_limbs = bls12_381_cios_mul_limbs(int_to_limbs(a, 12), int_to_limbs(b, 12), ledger)
        exp_limbs = int_to_limbs((a * b * r_inv_384) % BLS_P, 12)
        ledger.check(got_limbs == exp_limbs, "BLS CIOS random canonical mismatch")
        cios_tests += 1

    return {
        "curve": "BLS12-381 G1",
        "p_bits": BLS_P.bit_length(),
        "r_bits": BLS_R.bit_length(),
        "r_log2": round(math.log2(BLS_R), 6),
        "cofactor_h1_hex": f"0x{h1:x}",
        "primality": {
            "p": {"probable_prime_mr50": True, "formal_certificate": "pending_ecpp_phase3"},
            "r": r_cert,
        },
        "generator_on_curve": True,
        "rG1_is_infinity": True,
        "j_invariant": 0,
        "automorphism_group": "Z/6",
        "glv_endomorphism": {
            "beta_hex": f"0x{beta_int:096x}",
            "lambda_hex": f"0x{lam1:064x}",
            "random_g1_points_tested": N_RANDOM_EC,
            "trace_zero_verified": True,
        },
        "montgomery_cios_12x32": {
            "output_representation": "canonical [0, p_381) via 1-pass branchless csub_p",
            "n0_hex": f"0x{BLS_N0:08x}",
            "total_tests": cios_tests,
            "random_tests": N_RANDOM_REDUCER,
            "adversarial_tests": cios_tests - N_RANDOM_REDUCER,
            "canonical_bit_exact": True,
        },
        "fermat_sliding_window_w5": {
            "window_bits": 5,
            "table_odd_entries": tbl_odd,
            "table_bytes_fe384": tbl_odd * 48,
            "squarings": sw_s,
            "multiplications": sw_m,
            "random_inversions_tested": N_RANDOM_INV,
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Phase 0.1 deterministic mathematical & limb-level verification suite. "
            "Read-only by default (does not overwrite archived results/phase0_curve_verification.json)."
        )
    )
    ap.add_argument(
        "--write",
        action="store_true",
        help="Regenerate archived results/phase0_curve_verification.json (deterministic, strictly LF).",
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
        help="Skip comparing freshly computed JSON against archived results/phase0_curve_verification.json.",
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
    rng = random.Random(RNG_SEED)
    ledger = CheckLedger()

    p384_res = verify_p384(rng, ledger)
    print(
        f"[PASS] NIST P-384 : 128-128-128 {p384_res['reducer_128_128_128']['total_tests']} tests "
        f"(sloppy [0,2^384) + canonical bit-exact csub_p, noncanon={p384_res['reducer_128_128_128']['sloppy_noncanonical_count']}), "
        f"Fermat {p384_res['fermat_chain']['squarings']}S+{p384_res['fermat_chain']['multiplications']}M [MR-50; ECPP Phase 3]"
    )

    ed448_res = verify_ed448(rng, ledger)
    print(
        f"[PASS] Ed448      : p_448 PROVED PRIME (BLS N+1), 224-224 {ed448_res['reducer_224_224']['total_tests']} tests, "
        f"Karatsuba {ed448_res['golden_ratio_karatsuba']['total_tests']} tests (both canonical bit-exact csub_p), "
        f"zero-sqrt Ed448<->SW {ed448_res['birational_map_ed448_to_sw']['random_subgroup_homomorphism_tests']}/{N_RANDOM_EC}, "
        f"Fermat {ed448_res['fermat_chain']['squarings']}S+{ed448_res['fermat_chain']['multiplications']}M"
    )

    bls_res = verify_bls12_381(rng, ledger)
    print(
        f"[PASS] BLS12-381  : r_255 PROVED PRIME (Pratt N-1), Z/6 GLV {bls_res['glv_endomorphism']['random_g1_points_tested']}/{N_RANDOM_EC}, "
        f"CIOS 12x32 {bls_res['montgomery_cios_12x32']['total_tests']} tests canonical (n0={bls_res['montgomery_cios_12x32']['n0_hex']}), "
        f"Fermat w=5 {bls_res['fermat_sliding_window_w5']['squarings']}S+{bls_res['fermat_sliding_window_w5']['multiplications']}M"
    )

    all_passed = (ledger.failed == 0) and (ledger.passed > 0)
    ledger.check(all_passed, "Final ledger state check failed")

    # Deterministic JSON payload: excludes wall-clock runtime and Python version so
    # byte-for-byte SHA-256 matches identically across Python versions and hosts.
    summary = {
        "schema_version": "phase0_curve_verification_v2",
        "rng_seed": RNG_SEED,
        "runtime_checks_executed": ledger.passed,
        "runtime_checks_failed": ledger.failed,
        "all_passed": all_passed,
        "curves": {
            "nist_p384": p384_res,
            "ed448_goldilocks": ed448_res,
            "bls12_381_g1": bls_res,
        },
    }
    payload_text = json.dumps(summary, indent=2) + "\n"
    elapsed = time.perf_counter() - t0

    if not args.write and not args.no_archive_check and DEFAULT_ARCHIVE_JSON.exists():
        archived_text = DEFAULT_ARCHIVE_JSON.read_bytes().decode("utf-8")
        if archived_text != payload_text:
            print(
                f"ERROR: Fresh verification output differs from archived {DEFAULT_ARCHIVE_JSON.relative_to(ROOT).as_posix()}! "
                "Re-run with --write (and regenerate SHA256SUMS) only if this change is intentional.",
                file=sys.stderr,
            )
            return 1
        print(
            f"[ARCHIVE MATCH] Fresh output matches {DEFAULT_ARCHIVE_JSON.relative_to(ROOT).as_posix()} byte-for-byte (read-only mode)"
        )

    if args.write:
        DEFAULT_ARCHIVE_JSON.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_ARCHIVE_JSON.write_text(payload_text, encoding="utf-8", newline="\n")
        print(f"Updated archived JSON -> {DEFAULT_ARCHIVE_JSON.relative_to(ROOT).as_posix()}")

    if args.out is not None:
        out_target = args.out.expanduser()
        out_target.parent.mkdir(parents=True, exist_ok=True)
        out_target.write_text(payload_text, encoding="utf-8", newline="\n")
        print(f"Wrote deterministic verification JSON -> {args.out}")

    print(
        f"\nALL PHASE-0.1 CHECKS PASSED ({ledger.passed} runtime checks, 0 failed, "
        f"optimize={sys.flags.optimize}, Python {sys.version.split()[0]}, {elapsed:.3f} s)"
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except VerificationError as exc:
        print(f"VERIFICATION ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
