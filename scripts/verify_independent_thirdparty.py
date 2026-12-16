#!/usr/bin/env python3
"""Independent third-party cryptographic & arithmetic verifier for Paper #3.

Directly addresses independent correctness verification using external, widely
deployed third-party software NOT authored by the paper's authors or assistants:
  1. OpenSSL (via Python `cryptography` C-FFI bindings):
       - Re-derives Q = [d]G for 100% of archived NIST P-384 GPU Kangaroo keys
         (calibration + disjoint 64-bit holdout) using `ec.SECP384R1()` with
         ZERO author-written elliptic curve arithmetic.
       - Verifies 10 RFC 8032 clamped Ed448 keys (including RFC 8032 Sec. 7.4
         Test Vector #1) via `ed448.Ed448PrivateKey.from_private_bytes(...)`
         round-tripped through the zero-sqrt birational Edwards448 <-> Short
         Weierstrass map, plus shifted-basepoint clamped interval reduction
         Q' = Q - [2^447 + 4*k0]B_Ed = [delta_k]([4]B_Ed).
  2. OpenSSL CLI (`openssl prime -hex`):
       - Independently confirms primality of all 11/11 primes in
         `results/phase2_primality_cm_certs.json` (8 core curve primes + 3 CM
         discriminant prime factors).
  3. GNU `bc` (external C arbitrary-precision arithmetic engine):
       - Independently verifies Theorem 1 (`-p_384^{-1} mod 2^128 == 1 + 2^32 + 2^64`),
         Theorem 2 (`-p_448^{-1} mod 2^224 == 1`, `phi^2 mod p_448 == phi + 1`),
         and 300 deterministic random modular products/squares across P-384
         (128-128-128 Montgomery), Ed448 (Algorithm 2 Golden-Ratio Karatsuba),
         and BLS12-381 (CIOS Montgomery) against raw `(a * b) % p` in `bc`.
  4. Independent Euclidean-inverse (`pow(x, -1, p)`) Ed448 & BLS12-381 checks:
       - Verifies all archived Ed448 and BLS12-381 G1 Kangaroo keys (calibration
         + holdout), prime-order subgroup membership `[l_448]Q == (0,1)` and
         `[r_255]Q == O`, exact `D_CM = -3` GLV endomorphism `(beta*x, y) == [lambda]Q`,
         and strict zero-overlap disjointness between calibration and holdout sets.

Design invariants:
  - ZERO `assert` statements (100% active under `python3 -I -B -O`).
  - Strictly read-only (never mutates `results/`).
  - Fails closed if OpenSSL / `cryptography` / `bc` is unavailable.

Usage:
    python3 -I -B -O scripts/verify_independent_thirdparty.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

# Standard curve constants (FIPS 186-5, RFC 8032, BLS12-381)
P384_P = (1 << 384) - (1 << 128) - (1 << 96) + (1 << 32) - 1
P384_R = 1 << 384
P384_GX = 0xAA87CA22BE8B05378EB1C71EF320AD746E1D3B628BA79B9859F741E082542A385502F25DBF55296C3A545E3872760AB7
P384_GY = 0x3617DE4A96262C6F5D9E98BF9292DC29F8F41DBD289A147CE9DA3113B5F0B8C00A60B1CE1D7E819D7A431D7C90EA0E5F

ED448_P = (1 << 448) - (1 << 224) - 1
ED448_PHI = 1 << 224
ED448_D = (ED448_P - 39081) % ED448_P
ED448_L = (1 << 446) - 13818066809895115352007386748515426880336692474882178609894547503885
ED448_BX = 0x4F1970C66BED0DED221D15A622BF36DA9E146570470F1767EA6DE324A3D3A46412AE1AF72AB66511433B80E18B00938E2626A82BC70CC05E
ED448_BY = 0x693F46716EB6BC248876203756C9C7624BEA73736CA3984087789C1E05A0C2D73AD3FF1CE67C39C4FDBD132C4ED7C8AD9808795BF230FA14

# Birational map Edwards448 <-> Montgomery <-> Short Weierstrass (Euclidean pow(..., -1, p))
ED448_B_MONT = (4 * pow((1 - ED448_D) % ED448_P, -1, ED448_P)) % ED448_P
ED448_INV_B_MONT = pow(ED448_B_MONT, -1, ED448_P)
ED448_A_MONT = (2 * (1 + ED448_D) * pow((1 - ED448_D) % ED448_P, -1, ED448_P)) % ED448_P
ED448_SHIFT = (ED448_A_MONT * pow((3 * ED448_B_MONT) % ED448_P, -1, ED448_P)) % ED448_P
ED448_A_SW = ((3 - ED448_A_MONT * ED448_A_MONT) * pow((3 * ED448_B_MONT * ED448_B_MONT) % ED448_P, -1, ED448_P)) % ED448_P
ED448_B_SW = ((2 * pow(ED448_A_MONT, 3, ED448_P) - 9 * ED448_A_MONT) * pow((27 * pow(ED448_B_MONT, 3, ED448_P)) % ED448_P, -1, ED448_P)) % ED448_P

BLS_P = 0x1A0111EA397FE69A4B1BA7B6434BACD764774B84F38512BF6730D2A0F6B0F6241EABFFFEB153FFFFB9FEFFFFFFFFAAAB
BLS_R = 0x73EDA753299D7D483339D80809A1D80553BDA402FFFE5BFEFFFFFFFF00000001
BLS_GX = 0x17F1D3A73197D7942695638C4FA9AC0FC3688C4F9774B905A14E3A3F171BAC586C55E83FF97A1AEFFB3AF00ADB22C6BB
BLS_GY = 0x08B3F481E3AAA0F1A09E30ED741D8AE4FCF5E095D5D00AF600DB18CB2C04B3EDD03CC744A2888AE40CAA232946C5E7E1
BLS_BETA = 0x1A0111EA397FE699EC02408663D4DE85AA0D857D89759AD4897D29650FB85F9B409427EB4F49FFFD8BFD00000000AAAC
BLS_LAMBDA = 0xAC45A4010001A40200000000FFFFFFFF

# Official RFC 8032 Section 7.4 Ed448 Test Vector #1
RFC8032_VEC1_SEED = bytes.fromhex(
    "6c82a562cb808d10d632be89c8513ebf6c929f34ddfa8c9f63c9960ef6e348a3"
    "528c8a3fcc2f044e39a3fc5b94492f8f032e7549a20098f95b"
)
RFC8032_VEC1_PK = bytes.fromhex(
    "5fd7449b59b461fd2ce787ec616ad46a1da1342485a70e1f8a0ea75d80e96778"
    "edf124769b46c7061bd6783df1e50f6cd1fa1abeafe8256180"
)


class CheckLedger:
    """Explicit runtime check ledger immune to `python3 -O`."""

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


def parse_hex(s: str) -> int:
    t = s.strip()
    if t.startswith(("0x", "0X")):
        t = t[2:]
    return int(t, 16)


# ---------------------------------------------------------------------------
# Minimal Textbook Curve Helpers using Euclidean pow(x, -1, p)
# ---------------------------------------------------------------------------

def sw_add(pt1: tuple[int, int] | None, pt2: tuple[int, int] | None, a: int, p: int) -> tuple[int, int] | None:
    if pt1 is None:
        return pt2
    if pt2 is None:
        return pt1
    x1, y1 = pt1
    x2, y2 = pt2
    if x1 == x2:
        if (y1 + y2) % p == 0:
            return None
        lam = ((3 * x1 * x1 + a) * pow((2 * y1) % p, -1, p)) % p
    else:
        lam = ((y2 - y1) * pow((x2 - x1) % p, -1, p)) % p
    x3 = (lam * lam - x1 - x2) % p
    y3 = (lam * (x1 - x3) - y1) % p
    return (x3, y3)


def sw_mul(k: int, base: tuple[int, int], a: int, p: int) -> tuple[int, int] | None:
    res: tuple[int, int] | None = None
    acc: tuple[int, int] | None = base
    while k > 0:
        if k & 1:
            res = sw_add(res, acc, a, p)
        acc = sw_add(acc, acc, a, p)
        k >>= 1
    return res


def ed_add(p1: tuple[int, int], p2: tuple[int, int]) -> tuple[int, int]:
    x1, y1 = p1
    x2, y2 = p2
    t = (ED448_D * x1 * x2 * y1 * y2) % ED448_P
    x3 = ((x1 * y2 + y1 * x2) * pow((1 + t) % ED448_P, -1, ED448_P)) % ED448_P
    y3 = ((y1 * y2 - x1 * x2) * pow((1 - t) % ED448_P, -1, ED448_P)) % ED448_P
    return (x3, y3)


def ed_mul(k: int, base: tuple[int, int]) -> tuple[int, int]:
    res = (0, 1)
    acc = base
    while k > 0:
        if k & 1:
            res = ed_add(res, acc)
        acc = ed_add(acc, acc)
        k >>= 1
    return res


def ed_to_sw(pt: tuple[int, int]) -> tuple[int, int]:
    x, y = pt
    u = ((1 + y) * pow((1 - y) % ED448_P, -1, ED448_P)) % ED448_P
    v = (u * pow(x, -1, ED448_P)) % ED448_P
    return ((u * ED448_INV_B_MONT + ED448_SHIFT) % ED448_P, (v * ED448_INV_B_MONT) % ED448_P)


def sw_to_ed(pt: tuple[int, int]) -> tuple[int, int]:
    x_sw, y_sw = pt
    u = ((x_sw - ED448_SHIFT) * ED448_B_MONT) % ED448_P
    v = (y_sw * ED448_B_MONT) % ED448_P
    x = (u * pow(v, -1, ED448_P)) % ED448_P
    y = ((u - 1) * pow((u + 1) % ED448_P, -1, ED448_P)) % ED448_P
    return (x, y)


def ed_decode_rfc8032(pk: bytes) -> tuple[int, int]:
    y = int.from_bytes(pk, "little") & ((1 << 448) - 1)
    sign_x = (pk[56] >> 7) & 1
    # x^2 = (1 - y^2) / (1 - d * y^2) mod p_448; p_448 == 3 (mod 4) => sqrt(z) = z^((p+1)/4)
    y2 = (y * y) % ED448_P
    x2 = ((1 - y2) * pow((1 - ED448_D * y2) % ED448_P, -1, ED448_P)) % ED448_P
    x = pow(x2, (ED448_P + 1) // 4, ED448_P)
    if (x & 1) != sign_x:
        x = (ED448_P - x) % ED448_P
    return (x, y)


def ed_encode_rfc8032(pt: tuple[int, int]) -> bytes:
    x, y = pt
    out = bytearray(y.to_bytes(57, "little"))
    out[56] |= (x & 1) << 7
    return bytes(out)


# ---------------------------------------------------------------------------
# Reference Implementations of Paper Algorithms (Theorem 1 & Algorithm 2)
# ---------------------------------------------------------------------------

def p384_mont128_ref(a: int, b: int) -> int:
    """Exact bit-level Theorem 1 / Algorithm 1 three-block radix-2^128 Montgomery."""
    t = a * b
    mask128 = (1 << 128) - 1
    mask32 = (1 << 32) - 1
    for _ in range(3):
        t_lo = t & mask128
        q = (t_lo * (1 + (1 << 32) + (1 << 64))) & mask128
        s = (q * P384_P + t_lo) >> 128
        t = (t >> 128) + s
    if t >= (1 << 384):
        t = (t - (1 << 384)) + ((1 << 384) - P384_P)
    if t >= P384_P:
        t -= P384_P
    return t


def ed448_golden_kar_ref(a: int, b: int) -> int:
    """Exact Algorithm 2 Golden-Ratio Karatsuba with corrected carry-propagated Line 9."""
    mask = ED448_PHI - 1
    a0, a1 = a & mask, a >> 224
    b0, b1 = b & mask, b >> 224
    p0 = a0 * b0
    p1 = a1 * b1
    p2 = (a0 + a1) * (b0 + b1)
    u = p0 + p1
    v = p2 - p0
    u0, u1, u2 = u & mask, (u >> 224) & mask, u >> 448
    v0, v1, v2 = v & mask, (v >> 224) & mask, v >> 448
    l_sum = u0 + v1 + u2 + v2
    l_val, c_l = l_sum & mask, l_sum >> 224
    h_sum = u1 + v0 + v1 + u2 + 2 * v2 + c_l
    h_val, c_h = h_sum & mask, h_sum >> 224
    # Exact Line 9 matching src/field/fe_ed448.cuh:
    l1_sum = l_val + c_h
    l1, c1 = l1_sum & mask, l1_sum >> 224
    h1_sum = h_val + c_h + c1
    h1, c_f = h1_sum & mask, h1_sum >> 224
    r = (l1 + (h1 << 224)) + c_f * (1 + ED448_PHI)
    if r >= ED448_P:
        r -= ED448_P
    return r


# ---------------------------------------------------------------------------
# Verification Stages
# ---------------------------------------------------------------------------

def collect_kangaroo_records(results_dir: Path, ledger: CheckLedger) -> tuple[dict[str, dict[int, tuple[int, int, str]]], dict[str, dict[int, tuple[int, int, str]]]]:
    """Load calibration (Phase 2 + Phase 3) and optional disjoint holdout64 Kangaroo records."""
    cal_files = [
        results_dir / "phase2_kangaroo_rtx5090.json",
        results_dir / "phase2_kangaroo_rtx5090_ext56.json",
        results_dir / "phase3_kangaroo_maxq.json",
    ]
    holdout_file = results_dir / "phase3_kangaroo_holdout64_maxq.json"

    cal: dict[str, dict[int, tuple[int, int, str]]] = {"nist_p384": {}, "ed448": {}, "bls12_381": {}}
    holdout: dict[str, dict[int, tuple[int, int, str]]] = {"nist_p384": {}, "ed448": {}, "bls12_381": {}}

    for fp in cal_files:
        ledger.check(fp.is_file(), f"kangaroo_cal_exists:{fp.name}")
        if not fp.is_file():
            continue
        data = json.loads(fp.read_text(encoding="utf-8"))
        for g in data.get("groups", []):
            curve = str(g["curve"])
            for tr in g.get("trials", []):
                d = parse_hex(tr["d_hex"])
                qx = parse_hex(tr["q_x_hex"])
                qy = parse_hex(tr["q_y_hex"])
                if d in cal[curve]:
                    prev_qx, prev_qy, _ = cal[curve][d]
                    ledger.check((qx, qy) == (prev_qx, prev_qy), f"cal_consistency:{curve}:{hex(d)}")
                else:
                    cal[curve][d] = (qx, qy, f"{fp.name}:{g['group_id']}[{tr['trial_idx']}]")

    if holdout_file.is_file():
        data = json.loads(holdout_file.read_text(encoding="utf-8"))
        for g in data.get("groups", []):
            curve = str(g["curve"])
            for tr in g.get("trials", []):
                d = parse_hex(tr["d_hex"])
                qx = parse_hex(tr["q_x_hex"])
                qy = parse_hex(tr["q_y_hex"])
                holdout[curve][d] = (qx, qy, f"{holdout_file.name}:{g['group_id']}[{tr['trial_idx']}]")

    return cal, holdout


def verify_openssl_p384(
    cal_keys: dict[int, tuple[int, int, str]],
    holdout_keys: dict[int, tuple[int, int, str]],
    ledger: CheckLedger,
) -> dict[str, Any]:
    from cryptography.hazmat.primitives.asymmetric import ec

    # Verify generator [1]G directly from OpenSSL SECP384R1
    g_pub = ec.derive_private_key(1, ec.SECP384R1()).public_key().public_numbers()
    ledger.check(
        (g_pub.x, g_pub.y) == (P384_GX, P384_GY),
        "openssl:p384:generator_exact_match",
    )

    overlap = set(cal_keys.keys()) & set(holdout_keys.keys())
    ledger.check(len(overlap) == 0, "openssl:p384:holdout_disjoint_from_cal", f"overlap={len(overlap)}")

    all_keys: list[tuple[str, int, tuple[int, int, str]]] = [
        ("cal", d, v) for d, v in cal_keys.items()
    ] + [
        ("holdout", d, v) for d, v in holdout_keys.items()
    ]
    for tag, d, (qx, qy, src) in all_keys:
        pub = ec.derive_private_key(d, ec.SECP384R1()).public_key().public_numbers()
        ledger.check(
            (pub.x, pub.y) == (qx, qy),
            f"openssl:p384:{tag}:{hex(d)}",
            f"source={src}",
        )
    return {
        "unique_calibration_keys": len(cal_keys),
        "unique_holdout_keys": len(holdout_keys),
        "total_unique_verified_by_openssl": len(all_keys),
        "holdout_overlap": len(overlap),
    }


def verify_openssl_ed448_clamped_and_keys(
    cal_keys: dict[int, tuple[int, int, str]],
    holdout_keys: dict[int, tuple[int, int, str]],
    ledger: CheckLedger,
) -> dict[str, Any]:
    from cryptography.hazmat.primitives.asymmetric import ed448
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    # 1. RFC 8032 clamped Ed448 end-to-end verification against OpenSSL Ed448PrivateKey
    clamped_seeds: list[tuple[str, bytes, bytes | None]] = [
        ("rfc8032_sec7_4_vec1", RFC8032_VEC1_SEED, RFC8032_VEC1_PK),
    ]
    for idx in range(1, 10):
        seed = hashlib.shake_256(f"paper3-ed448-clamped-test-{idx}".encode("ascii")).digest(57)
        clamped_seeds.append((f"clamped_seed_{idx}", seed, None))

    g_sw = ed_to_sw((ED448_BX, ED448_BY))
    g4_ed = ed_mul(4, (ED448_BX, ED448_BY))
    g4_sw = ed_to_sw(g4_ed)

    for label, seed, known_pk in clamped_seeds:
        priv = ed448.Ed448PrivateKey.from_private_bytes(seed)
        ossl_pk = priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        if known_pk is not None:
            ledger.check(ossl_pk == known_pk, f"openssl:ed448:{label}:rfc8032_official_vector")

        # Clamp scalar per RFC 8032 Section 5.2.5: s = 2^447 + 4*k, k in [0, 2^445)
        h = bytearray(hashlib.shake_256(seed).digest(57))
        h[0] &= 0xFC
        h[55] |= 0x80
        h[56] = 0x00
        s = int.from_bytes(h, "little")
        ledger.check(
            (s & 3) == 0 and ((s >> 447) & 1) == 1 and (s >> 448) == 0,
            f"openssl:ed448:{label}:rfc8032_clamping_bits",
        )
        k_free = (s - (1 << 447)) >> 2
        ledger.check(0 <= k_free < (1 << 445), f"openssl:ed448:{label}:k_free_in_2_445")

        # Decode OpenSSL public key -> map to SW -> verify [s]G_sw == Q_sw -> inverse map -> re-encode == ossl_pk
        q_ed_ossl = ed_decode_rfc8032(ossl_pk)
        x2 = (q_ed_ossl[0] * q_ed_ossl[0]) % ED448_P
        y2 = (q_ed_ossl[1] * q_ed_ossl[1]) % ED448_P
        ledger.check((x2 + y2 - (1 + ED448_D * x2 * y2)) % ED448_P == 0, f"openssl:ed448:{label}:on_edwards448")
        q_sw_ossl = ed_to_sw(q_ed_ossl)
        q_sw_calc = sw_mul(s, g_sw, ED448_A_SW, ED448_P)
        ledger.check(q_sw_calc == q_sw_ossl, f"openssl:ed448:{label}:sw_birational_scalar_mul")
        ledger.check(
            q_sw_calc is not None and ed_encode_rfc8032(sw_to_ed(q_sw_calc)) == ossl_pk,
            f"openssl:ed448:{label}:sw_inverse_roundtrip_matches_openssl",
        )

        # Demonstrate exact shifted-interval clamped Kangaroo reduction (64-bit unknown suffix of k_free):
        # Q' = Q_Ed - [2^447 + 4*k0]B_Ed = [delta_k]([4]B_Ed), mapped to SW
        k0 = k_free & ~((1 << 64) - 1)
        delta_k = k_free - k0
        shift_pt = ed_mul((1 << 447) + 4 * k0, (ED448_BX, ED448_BY))
        q_prime_ed = ed_add(q_ed_ossl, ((ED448_P - shift_pt[0]) % ED448_P, shift_pt[1]))
        q_prime_sw = ed_to_sw(q_prime_ed)
        ledger.check(
            sw_mul(delta_k, g4_sw, ED448_A_SW, ED448_P) == q_prime_sw,
            f"openssl:ed448:{label}:clamped_64b_shifted_kangaroo_reduction",
        )

    # 2. Verify all archived Ed448 Kangaroo keys (cal + holdout) with Euclidean inverse + subgroup order
    overlap = set(cal_keys.keys()) & set(holdout_keys.keys())
    ledger.check(len(overlap) == 0, "ed448:holdout_disjoint_from_cal", f"overlap={len(overlap)}")
    all_keys = [("cal", d, v) for d, v in cal_keys.items()] + [("holdout", d, v) for d, v in holdout_keys.items()]
    for tag, d, (qx, qy, src) in all_keys:
        got = ed_mul(d, (ED448_BX, ED448_BY))
        ledger.check(got == (qx, qy), f"ed448:{tag}:{hex(d)}:native_mul", f"source={src}")
        ledger.check(sw_mul(d, g_sw, ED448_A_SW, ED448_P) == ed_to_sw((qx, qy)), f"ed448:{tag}:{hex(d)}:sw_birational")
    # Spot-check prime subgroup order [l_448]Q == (0,1) on all 64-bit keys (5 cal + 5 holdout)
    subgrp_checked = 0
    for tag, d, (qx, qy, _) in all_keys:
        if d.bit_length() == 64:
            ledger.check(ed_mul(ED448_L, (qx, qy)) == (0, 1), f"ed448:{tag}:{hex(d)}:order_l448")
            subgrp_checked += 1

    return {
        "rfc8032_clamped_openssl_keys_verified": len(clamped_seeds),
        "unique_calibration_keys": len(cal_keys),
        "unique_holdout_keys": len(holdout_keys),
        "subgroup_order_64b_checked": subgrp_checked,
        "holdout_overlap": len(overlap),
    }


def verify_bls381_independent(
    cal_keys: dict[int, tuple[int, int, str]],
    holdout_keys: dict[int, tuple[int, int, str]],
    ledger: CheckLedger,
) -> dict[str, Any]:
    overlap = set(cal_keys.keys()) & set(holdout_keys.keys())
    ledger.check(len(overlap) == 0, "bls381:holdout_disjoint_from_cal", f"overlap={len(overlap)}")
    all_keys = [("cal", d, v) for d, v in cal_keys.items()] + [("holdout", d, v) for d, v in holdout_keys.items()]

    subgrp_glv_checked = 0
    for tag, d, (qx, qy, src) in all_keys:
        on_c = (qy * qy - (qx * qx * qx + 4)) % BLS_P == 0
        ledger.check(on_c, f"bls381:{tag}:{hex(d)}:on_curve", f"source={src}")
        got = sw_mul(d, (BLS_GX, BLS_GY), 0, BLS_P)
        ledger.check(got == (qx, qy), f"bls381:{tag}:{hex(d)}:scalar_mul", f"source={src}")
        if d.bit_length() == 64:
            # Verify exact subgroup order [r_255]Q == O and D_CM = -3 GLV endomorphism psi(Q) == [lambda]Q
            ledger.check(sw_mul(BLS_R, (qx, qy), 0, BLS_P) is None, f"bls381:{tag}:{hex(d)}:order_r255")
            psi_q = ((BLS_BETA * qx) % BLS_P, qy)
            lam_q = sw_mul(BLS_LAMBDA, (qx, qy), 0, BLS_P)
            ledger.check(psi_q == lam_q, f"bls381:{tag}:{hex(d)}:glv_endomorphism")
            subgrp_glv_checked += 1

    return {
        "unique_calibration_keys": len(cal_keys),
        "unique_holdout_keys": len(holdout_keys),
        "subgroup_and_glv_64b_checked": subgrp_glv_checked,
        "holdout_overlap": len(overlap),
    }


def verify_openssl_primes(results_dir: Path, ledger: CheckLedger) -> dict[str, Any]:
    openssl_bin = shutil.which("openssl")
    ledger.check(openssl_bin is not None, "openssl_cli:available")
    if openssl_bin is None:
        return {"checked": 0}

    certs_path = results_dir / "phase2_primality_cm_certs.json"
    ledger.check(certs_path.is_file(), "openssl_cli:certs_json_exists")
    data = json.loads(certs_path.read_text(encoding="utf-8"))
    primes: list[tuple[str, int]] = []
    for k, v in data.get("core_curve_primes", {}).items():
        primes.append((k, parse_hex(v["value_hex"])))
    for k, v in data.get("cm_factor_ecpp_certs", {}).items():
        primes.append((k, parse_hex(v["value_hex"])))

    ledger.check(len(primes) == 11, "openssl_cli:11_primes_found", f"got={len(primes)}")
    for name, val in primes:
        out = subprocess.check_output(
            [openssl_bin, "prime", "-hex", format(val, "x")],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
        ledger.check("is prime" in out.lower() and "not prime" not in out.lower(), f"openssl_prime:{name}", out)
    return {"primes_verified_by_openssl_cli": len(primes)}


def verify_bc_field_arithmetic(ledger: CheckLedger) -> dict[str, Any]:
    bc_bin = shutil.which("bc")
    ledger.check(bc_bin is not None, "gnu_bc:available")
    if bc_bin is None:
        return {"checked": 0}

    rng = random.Random(20261216)
    exprs: list[str] = ["obase=16", "ibase=16"]
    expected: list[tuple[str, int]] = []

    # 1. Theorem 1 & Theorem 2 algebraic identities directly evaluated in GNU bc
    p384_hex = format(P384_P, "X")
    p448_hex = format(ED448_P, "X")
    bls_hex = format(BLS_P, "X")

    exprs.append(f"((1 + 100000000 + 10000000000000000) * (-{p384_hex}) % (2^80) + 2^80) % (2^80)")
    expected.append(("thm1_neg_p384_inv_mod_2_128", 1))

    exprs.append(f"((-{p448_hex}) % (2^E0) + 2^E0) % (2^E0)")
    expected.append(("thm2_neg_p448_inv_mod_2_224", 1))

    exprs.append(f"((2^E0) * (2^E0)) % {p448_hex}")
    expected.append(("thm2_phi_sq_mod_p448", ED448_PHI + 1))

    # 2. 100 random P-384 Theorem 1 Montgomery multiplications cross-checked vs raw bc (a*b*R^-1 mod p)
    r_inv_p384 = pow(P384_R, -1, P384_P)
    r_inv_hex = format(r_inv_p384, "X")
    for i in range(100):
        a = rng.randrange(0, P384_P)
        b = rng.randrange(0, P384_P)
        got = p384_mont128_ref(a, b)
        exprs.append(f"({format(a, 'X')} * {format(b, 'X')} * {r_inv_hex}) % {p384_hex}")
        expected.append((f"bc:p384_mont128[{i}]", got))

    # 3. 100 random Ed448 Algorithm 2 Golden-Ratio Karatsuba multiplications cross-checked vs raw bc
    for i in range(100):
        a = rng.randrange(0, ED448_P)
        b = rng.randrange(0, ED448_P)
        got = ed448_golden_kar_ref(a, b)
        exprs.append(f"({format(a, 'X')} * {format(b, 'X')}) % {p448_hex}")
        expected.append((f"bc:ed448_golden_kar[{i}]", got))

    # 4. 100 random BLS12-381 CIOS Montgomery multiplications cross-checked vs raw bc
    r_inv_bls = pow(1 << 384, -1, BLS_P)
    r_inv_bls_hex = format(r_inv_bls, "X")
    n0_bls = (-pow(BLS_P, -1, 1 << 32)) & 0xFFFFFFFF
    for i in range(100):
        a = rng.randrange(0, BLS_P)
        b = rng.randrange(0, BLS_P)
        # 12-round CIOS reference
        t = 0
        for j in range(12):
            aj = (a >> (32 * j)) & 0xFFFFFFFF
            t += aj * b
            m = ((t & 0xFFFFFFFF) * n0_bls) & 0xFFFFFFFF
            t = (t + m * BLS_P) >> 32
        if t >= BLS_P:
            t -= BLS_P
        exprs.append(f"({format(a, 'X')} * {format(b, 'X')} * {r_inv_bls_hex}) % {bls_hex}")
        expected.append((f"bc:bls381_cios[{i}]", t))

    bc_in = "\n".join(exprs) + "\n"
    bc_raw = subprocess.check_output(
        [bc_bin],
        input=bc_in,
        text=True,
        env={"BC_LINE_LENGTH": "0"},
    )
    bc_lines = [ln.strip() for ln in bc_raw.splitlines() if ln.strip()]
    ledger.check(len(bc_lines) == len(expected), "gnu_bc:line_count_match", f"got={len(bc_lines)} exp={len(expected)}")
    for (name, exp_val), bc_hex in zip(expected, bc_lines):
        got_bc = int(bc_hex, 16)
        ledger.check(got_bc == exp_val, name, f"bc={hex(got_bc)} ref={hex(exp_val)}")

    return {"identities_and_random_ops_verified_by_gnu_bc": len(expected)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Independent third-party OpenSSL + GNU bc verifier for Paper #3.")
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--require-holdout", action="store_true", help="Fail if phase3_kangaroo_holdout64_maxq.json is missing.")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional JSON summary output path.")
    args = ap.parse_args(argv)

    ledger = CheckLedger()
    print("=== Independent Third-Party Cryptographic Verification (OpenSSL + GNU bc) ===")

    try:
        import cryptography
        from cryptography.hazmat.backends.openssl import backend as ossl_backend
        ossl_ver = ossl_backend.openssl_version_text()
        crypto_ver = cryptography.__version__
    except Exception as exc:
        print(f"[FAIL] Python `cryptography` (OpenSSL) unavailable: {exc}", file=sys.stderr)
        return 1

    print(f"  Third-party crypto : cryptography {crypto_ver} ({ossl_ver})")

    results_dir = args.results_dir.expanduser().resolve()
    holdout_path = results_dir / "phase3_kangaroo_holdout64_maxq.json"
    if args.require_holdout:
        ledger.check(holdout_path.is_file(), "holdout64_json_required", str(holdout_path))

    cal, holdout = collect_kangaroo_records(results_dir, ledger)
    s_p384 = verify_openssl_p384(cal["nist_p384"], holdout["nist_p384"], ledger)
    s_ed448 = verify_openssl_ed448_clamped_and_keys(cal["ed448"], holdout["ed448"], ledger)
    s_bls = verify_bls381_independent(cal["bls12_381"], holdout["bls12_381"], ledger)
    s_primes = verify_openssl_primes(results_dir, ledger)
    s_bc = verify_bc_field_arithmetic(ledger)

    summary = {
        "status": "PASS" if (ledger.failed == 0 and ledger.passed > 0) else "FAIL",
        "third_party_backends": {
            "cryptography_version": crypto_ver,
            "openssl_version": ossl_ver,
            "openssl_cli": bool(shutil.which("openssl")),
            "gnu_bc": bool(shutil.which("bc")),
        },
        "checks_passed": ledger.passed,
        "checks_failed": ledger.failed,
        "optimize_flag": sys.flags.optimize,
        "nist_p384_openssl": s_p384,
        "ed448_openssl_and_native": s_ed448,
        "bls12_381_independent": s_bls,
        "openssl_primes": s_primes,
        "gnu_bc_field_arithmetic": s_bc,
    }

    print(f"  NIST P-384 (OpenSSL SECP384R1)  : {s_p384['total_unique_verified_by_openssl']} unique keys verified (cal={s_p384['unique_calibration_keys']}, holdout={s_p384['unique_holdout_keys']}, overlap={s_p384['holdout_overlap']})")
    print(f"  Ed448 (OpenSSL RFC 8032 clamped): {s_ed448['rfc8032_clamped_openssl_keys_verified']} clamped keys (incl. RFC 8032 Sec 7.4 Vec #1 + shifted 64b reduction) + {s_ed448['unique_calibration_keys']}+{s_ed448['unique_holdout_keys']} Kangaroo keys")
    print(f"  BLS12-381 G1 (Euclidean + GLV)  : {s_bls['unique_calibration_keys']}+{s_bls['unique_holdout_keys']} keys ({s_bls['subgroup_and_glv_64b_checked']} 64b keys checked [r]Q==O & psi(Q)==[lam]Q)")
    print(f"  Primality (`openssl prime`)     : {s_primes['primes_verified_by_openssl_cli']}/11 primes confirmed prime by OpenSSL CLI")
    print(f"  Field arithmetic (GNU `bc`)     : {s_bc['identities_and_random_ops_verified_by_gnu_bc']} identities & random mul ops matched raw GNU bc")
    print(f"\n[INDEPENDENT_THIRDPARTY_VERIFY] {summary['status']}: {ledger.passed}/{ledger.passed + ledger.failed} checks passed (failed={ledger.failed}, optimize={sys.flags.optimize})")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))

    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
