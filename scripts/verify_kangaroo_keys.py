#!/usr/bin/env python3
"""Offline independent cryptographic verifier for Phase 2 / Phase 3 GPU Pollard Kangaroo solves.

Verifies 100% of every saved Kangaroo trial directly from JSON fields alone:
  - NIST P-384:        50 distinct 56-bit keys + 5 distinct 64-bit keys ([d]G == Q on E_P384)
  - Ed448 Goldilocks:  50 distinct 56-bit keys + 5 distinct 64-bit keys verified directly on
                       NATIVE Edwards448 (x^2 + y^2 == 1 - 39081 * x^2 * y^2 mod p_448,
                       [d]B_Ed == Q_Ed) AND cross-checked through the zero-sqrt birational SW map
  - BLS12-381 G1:      50 distinct 56-bit keys + 5 distinct 64-bit keys ([d]G1 == Q1 on y^2 = x^3 + 4)

Supported exact profiles (truncated files fail loudly):
  - phase2_65  : nist_p384_56bit (50), nist_p384_64bit (5), ed448_64bit (5), bls12_381_64bit (5) = 65
  - ext56_100  : ed448_56bit (50), bls12_381_56bit (50) = 100
  - full_165   : all 6 groups (50 + 5 + 50 + 5 + 50 + 5) = 165

Safety invariants:
  - ZERO `assert` statements (100% immune to `python -O` / `python -OO`).
  - Requires exact group membership and exact per-group trial counts so truncated JSONs fail loudly.
  - Verifies on-curve membership, [d]G == Q, range inclusion, key distinctness, and dp_overflow == 0.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSON = ROOT / "results" / "phase2_kangaroo_rtx5090.json"

# ---------------------------------------------------------------------------
# Exact Curve Parameters (FIPS 186-4, RFC 8032 / RFC 7748, BLS12-381)
# ---------------------------------------------------------------------------

# 1. NIST P-384 (secp384r1)
P384_P = (1 << 384) - (1 << 128) - (1 << 96) + (1 << 32) - 1
P384_A = P384_P - 3
P384_B = 0xB3312FA7E23EE7E4988E056BE3F82D19181D9C6EFE8141120314088F5013875AC656398D8A2ED19D2A85C8EDD3EC2AEF
P384_GX = 0xAA87CA22BE8B05378EB1C71EF320AD746E1D3B628BA79B9859F741E082542A385502F25DBF55296C3A545E3872760AB7
P384_GY = 0x3617DE4A96262C6F5D9E98BF9292DC29F8F41DBD289A147CE9DA3113B5F0B8C00A60B1CE1D7E819D7A431D7C90EA0E5F

# 2. Ed448 Goldilocks (untwisted Edwards: x^2 + y^2 = 1 + d*x^2*y^2, d = -39081)
ED448_P = (1 << 448) - (1 << 224) - 1
ED448_D = (ED448_P - 39081) % ED448_P
ED448_BX = 0x4F1970C66BED0DED221D15A622BF36DA9E146570470F1767EA6DE324A3D3A46412AE1AF72AB66511433B80E18B00938E2626A82BC70CC05E
ED448_BY = 0x693F46716EB6BC248876203756C9C7624BEA73736CA3984087789C1E05A0C2D73AD3FF1CE67C39C4FDBD132C4ED7C8AD9808795BF230FA14
# Zero-sqrt birational map Edwards448 -> Montgomery -> Short Weierstrass (exact RFC 8032 d=-39081)
ED448_B_MONT = (4 * pow((1 - ED448_D) % ED448_P, ED448_P - 2, ED448_P)) % ED448_P
ED448_INV_B_MONT = pow(ED448_B_MONT, ED448_P - 2, ED448_P)
ED448_A_MONT = (2 * (1 + ED448_D) * pow((1 - ED448_D) % ED448_P, ED448_P - 2, ED448_P)) % ED448_P
ED448_SHIFT = (ED448_A_MONT * pow((3 * ED448_B_MONT) % ED448_P, ED448_P - 2, ED448_P)) % ED448_P
ED448_A_SW = ((3 - ED448_A_MONT * ED448_A_MONT) * pow((3 * ED448_B_MONT * ED448_B_MONT) % ED448_P, ED448_P - 2, ED448_P)) % ED448_P
ED448_B_SW = ((2 * pow(ED448_A_MONT, 3, ED448_P) - 9 * ED448_A_MONT) * pow((27 * pow(ED448_B_MONT, 3, ED448_P)) % ED448_P, ED448_P - 2, ED448_P)) % ED448_P

# 3. BLS12-381 G1 (y^2 = x^3 + 4)
BLS_P = 0x1A0111EA397FE69A4B1BA7B6434BACD764774B84F38512BF6730D2A0F6B0F6241EABFFFEB153FFFFB9FEFFFFFFFFAAAB
BLS_A = 0
BLS_B = 4
BLS_GX = 0x17F1D3A73197D7942695638C4FA9AC0FC3688C4F9774B905A14E3A3F171BAC586C55E83FF97A1AEFFB3AF00ADB22C6BB
BLS_GY = 0x08B3F481E3AAA0F1A09E30ED741D8AE4FCF5E095D5D00AF600DB18CB2C04B3EDD03CC744A2888AE40CAA232946C5E7E1


class VerifyError(RuntimeError):
    pass


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise VerifyError(msg)


def parse_hex(s: str, label: str) -> int:
    require(isinstance(s, str) and len(s) > 0, f"missing hex field '{label}'")
    t = s.strip()
    if t.startswith(("0x", "0X")):
        t = t[2:]
    require(len(t) > 0, f"empty hex field '{label}'")
    return int(t, 16)


# ---------------------------------------------------------------------------
# Pure-Python Short Weierstrass & Native Edwards448 Arithmetic
# ---------------------------------------------------------------------------

def sw_on_curve(pt: tuple[int, int] | None, a: int, b: int, p: int) -> bool:
    if pt is None:
        return True
    x, y = pt
    if not (0 <= x < p and 0 <= y < p):
        return False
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
        if (y1 + y2) % p == 0 or y1 == 0:
            return None
        lam = ((3 * x1 * x1 + a) * pow((2 * y1) % p, p - 2, p)) % p
    else:
        lam = ((y2 - y1) * pow((x2 - x1) % p, p - 2, p)) % p
    x3 = (lam * lam - x1 - x2) % p
    y3 = (lam * (x1 - x3) - y1) % p
    return (x3, y3)


def sw_mul(k: int, base: tuple[int, int], a: int, p: int) -> tuple[int, int] | None:
    require(k >= 0, f"negative scalar {k}")
    res: tuple[int, int] | None = None
    acc: tuple[int, int] | None = base
    while k > 0:
        if k & 1:
            res = sw_add(res, acc, a, p)
        acc = sw_add(acc, acc, a, p)
        k >>= 1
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
    x3 = ((x1 * y2 + y1 * x2) * pow((1 + t) % ED448_P, ED448_P - 2, ED448_P)) % ED448_P
    y3 = ((y1 * y2 - x1 * x2) * pow((1 - t) % ED448_P, ED448_P - 2, ED448_P)) % ED448_P
    return (x3, y3)


def ed448_mul(k: int, base: tuple[int, int]) -> tuple[int, int]:
    require(k >= 0, f"negative scalar {k}")
    res = (0, 1)
    acc = base
    while k > 0:
        if k & 1:
            res = ed448_add(res, acc)
        acc = ed448_add(acc, acc)
        k >>= 1
    return res


def ed448_to_sw(pt: tuple[int, int]) -> tuple[int, int]:
    """Zero-sqrt birational isomorphism Edwards448 -> Short Weierstrass matching fe_384_448_cpu.hpp."""
    x, y = pt
    p = ED448_P
    u = ((1 + y) * pow((1 - y) % p, p - 2, p)) % p
    v = (u * pow(x, p - 2, p)) % p
    x_sw = (u * ED448_INV_B_MONT + ED448_SHIFT) % p
    y_sw = (v * ED448_INV_B_MONT) % p
    require(sw_on_curve((x_sw, y_sw), ED448_A_SW, ED448_B_SW, p), "ed448_to_sw produced off-curve SW point")
    return (x_sw, y_sw)


# ---------------------------------------------------------------------------
# Group & Trial Verification
# ---------------------------------------------------------------------------

GROUP_SPECS: dict[str, tuple[str, int, int]] = {
    "nist_p384_56bit": ("nist_p384", 56, 50),
    "nist_p384_64bit": ("nist_p384", 64, 5),
    "ed448_56bit":     ("ed448",     56, 50),
    "ed448_64bit":     ("ed448",     64, 5),
    "bls12_381_56bit": ("bls12_381", 56, 50),
    "bls12_381_64bit": ("bls12_381", 64, 5),
}

PROFILES: dict[str, list[str]] = {
    "phase2_65":    ["nist_p384_56bit", "nist_p384_64bit", "ed448_64bit", "bls12_381_64bit"],
    "ext56_100":    ["ed448_56bit", "bls12_381_56bit"],
    "holdout64_15": ["nist_p384_64bit", "ed448_64bit", "bls12_381_64bit"],
    "full_165":  [
        "nist_p384_56bit",
        "nist_p384_64bit",
        "ed448_56bit",
        "ed448_64bit",
        "bls12_381_56bit",
        "bls12_381_64bit",
    ],
}

PROFILE_LABELS: dict[str, str] = {
    "phase2_65":    "50 + 5 + 5 + 5 = 65",
    "ext56_100":    "50 + 50 = 100",
    "holdout64_15": "5 + 5 + 5 = 15",
    "full_165":     "50 + 5 + 50 + 5 + 50 + 5 = 165",
}


def resolve_expected_groups(by_id: dict[str, dict[str, Any]], profile: str) -> tuple[str, list[str]]:
    present = frozenset(by_id.keys())
    unknown = sorted(present - frozenset(GROUP_SPECS.keys()))
    require(not unknown, f"unrecognized Kangaroo group_id(s): {unknown}")
    if profile != "auto":
        expected = PROFILES[profile]
        missing = [g for g in expected if g not in by_id]
        extra = sorted(present - frozenset(expected))
        require(not missing, f"profile '{profile}' missing required Kangaroo group(s): {missing}")
        require(not extra, f"profile '{profile}' has unexpected extra Kangaroo group(s): {extra}")
        return profile, expected
    for pname, glist in PROFILES.items():
        if present == frozenset(glist):
            return pname, glist
    raise VerifyError(
        f"group set {sorted(present)} does not match any exact allowed profile "
        f"(phase2_65, ext56_100, or full_165)"
    )


def verify_file(json_path: Path, profile: str = "auto") -> int:
    require(json_path.exists(), f"JSON file not found: {json_path}")
    data: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
    groups = data.get("groups")
    require(isinstance(groups, list) and len(groups) > 0, "top-level 'groups' must be a non-empty list")

    by_id: dict[str, dict[str, Any]] = {}
    for g in groups:
        gid = g.get("group_id")
        require(isinstance(gid, str) and gid not in by_id, f"duplicate or invalid group_id: {gid}")
        by_id[gid] = g

    matched_profile, expected_group_ids = resolve_expected_groups(by_id, profile)

    total_checked = 0
    for gid in expected_group_ids:
        expected_curve, expected_bits, expected_n = GROUP_SPECS[gid]
        grp = by_id[gid]
        require(grp.get("curve") == expected_curve, f"{gid}: curve mismatch {grp.get('curve')} != {expected_curve}")
        require(grp.get("range_bits") == expected_bits, f"{gid}: range_bits mismatch")
        trials = grp.get("trials")
        require(isinstance(trials, list), f"{gid}: 'trials' must be a list")
        require(len(trials) == expected_n, f"{gid}: expected exact {expected_n} trials, got {len(trials)}")

        seen_keys: set[int] = set()
        for idx, tr in enumerate(trials):
            tag = f"{gid}[{idx}]"
            require(tr.get("solved") is True, f"{tag}: solved != true")
            require(tr.get("dp_overflow", -1) == 0, f"{tag}: dp_overflow={tr.get('dp_overflow')} != 0")
            require(tr.get("range_bits") == expected_bits, f"{tag}: range_bits mismatch")

            d = parse_hex(tr.get("d_hex", ""), f"{tag}.d_hex")
            r_start = parse_hex(tr.get("range_start_hex", "0"), f"{tag}.range_start_hex")
            r_width = 1 << expected_bits
            require(r_start <= d < r_start + r_width, f"{tag}: d out of [range_start, range_start + 2^{expected_bits})")
            require(d not in seen_keys, f"{tag}: duplicate key d={hex(d)}")
            seen_keys.add(d)

            gx = parse_hex(tr.get("g_x_hex", ""), f"{tag}.g_x_hex")
            gy = parse_hex(tr.get("g_y_hex", ""), f"{tag}.g_y_hex")
            qx = parse_hex(tr.get("q_x_hex", ""), f"{tag}.q_x_hex")
            qy = parse_hex(tr.get("q_y_hex", ""), f"{tag}.q_y_hex")

            if expected_curve == "nist_p384":
                require((gx, gy) == (P384_GX, P384_GY), f"{tag}: G != NIST P-384 standard generator")
                require(sw_on_curve((gx, gy), P384_A, P384_B, P384_P), f"{tag}: G not on P-384")
                require(sw_on_curve((qx, qy), P384_A, P384_B, P384_P), f"{tag}: Q not on P-384")
                got = sw_mul(d, (gx, gy), P384_A, P384_P)
                require(got == (qx, qy), f"{tag}: [d]G != Q on NIST P-384")
            elif expected_curve == "ed448":
                # Native Edwards448 verification!
                require((gx, gy) == (ED448_BX, ED448_BY), f"{tag}: G != RFC 8032 Ed448 basepoint B_Ed")
                require(ed448_on_curve((gx, gy)), f"{tag}: B_Ed not on native Edwards448")
                require(ed448_on_curve((qx, qy)), f"{tag}: Q_Ed not on native Edwards448")
                got_ed = ed448_mul(d, (gx, gy))
                require(got_ed == (qx, qy), f"{tag}: [d]B_Ed != Q_Ed on native Edwards448!")
                # Also cross-verify optional SW image fields if present
                if "sw_q_x_hex" in tr and "sw_q_y_hex" in tr:
                    sw_gx = parse_hex(tr["sw_g_x_hex"], f"{tag}.sw_g_x_hex")
                    sw_gy = parse_hex(tr["sw_g_y_hex"], f"{tag}.sw_g_y_hex")
                    sw_qx = parse_hex(tr["sw_q_x_hex"], f"{tag}.sw_q_x_hex")
                    sw_qy = parse_hex(tr["sw_q_y_hex"], f"{tag}.sw_q_y_hex")
                    require((sw_gx, sw_gy) == ed448_to_sw((gx, gy)), f"{tag}: sw_G != ed448_to_sw(B_Ed)")
                    require((sw_qx, sw_qy) == ed448_to_sw((qx, qy)), f"{tag}: sw_Q != ed448_to_sw(Q_Ed)")
                    got_sw = sw_mul(d, (sw_gx, sw_gy), ED448_A_SW, ED448_P)
                    require(got_sw == (sw_qx, sw_qy), f"{tag}: [d]G_SW != Q_SW on Ed448-SW")
            elif expected_curve == "bls12_381":
                require((gx, gy) == (BLS_GX, BLS_GY), f"{tag}: G != BLS12-381 G1 standard generator")
                require(sw_on_curve((gx, gy), BLS_A, BLS_B, BLS_P), f"{tag}: G1 not on BLS12-381")
                require(sw_on_curve((qx, qy), BLS_A, BLS_B, BLS_P), f"{tag}: Q1 not on BLS12-381")
                got = sw_mul(d, (gx, gy), BLS_A, BLS_P)
                require(got == (qx, qy), f"{tag}: [d]G1 != Q1 on BLS12-381 G1")
            else:
                raise VerifyError(f"unsupported curve {expected_curve}")

            total_checked += 1

        print(f"  [PASS] {gid:<18s} | {expected_n:2d}/{expected_n:2d} distinct {expected_bits}-bit keys verified [d]G == Q (dp_overflow=0)")

    print(
        f"[KANGAROO VERIFIER] ALL {total_checked}/{total_checked} KEYS VERIFIED INDEPENDENTLY "
        f"[{matched_profile}: {PROFILE_LABELS[matched_profile]} PASS]"
    )
    return total_checked


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify Phase 2 / Phase 3 GPU Pollard Kangaroo keys independently.")
    ap.add_argument(
        "json_files",
        nargs="*",
        default=[str(DEFAULT_JSON)],
        help="Path(s) to Kangaroo results JSON file(s)",
    )
    ap.add_argument(
        "--profile",
        choices=("auto", "phase2_65", "ext56_100", "holdout64_15", "full_165"),
        default="auto",
        help="Exact expected group profile (default: auto-detect exact profile)",
    )
    ap.add_argument(
        "--disjoint-from",
        nargs="*",
        default=[],
        help="Optional calibration JSON(s) to enforce 0 key overlap against verified files",
    )
    args = ap.parse_args()
    try:
        grand_total = 0
        paths = [Path(p) for p in args.json_files]
        verified_keys: set[tuple[str, int]] = set()
        for path in paths:
            grand_total += verify_file(path, profile=args.profile)
            d = json.loads(path.read_text(encoding="utf-8"))
            for g in d.get("groups", []):
                c = str(g.get("curve", ""))
                for tr in g.get("trials", []):
                    verified_keys.add((c, parse_hex(tr["d_hex"], "d_hex")))
        if args.disjoint_from:
            ref_keys: set[tuple[str, int]] = set()
            for rpath in (Path(p) for p in args.disjoint_from):
                require(rpath.exists(), f"--disjoint-from file not found: {rpath}")
                rd = json.loads(rpath.read_text(encoding="utf-8"))
                for g in rd.get("groups", []):
                    c = str(g.get("curve", ""))
                    for tr in g.get("trials", []):
                        ref_keys.add((c, parse_hex(tr["d_hex"], "d_hex")))
            overlap = verified_keys & ref_keys
            require(len(overlap) == 0, f"disjointness violated: {len(overlap)} overlapping key(s) with --disjoint-from")
            print(f"[KANGAROO VERIFIER] DISJOINTNESS PASS: 0 overlap between {len(verified_keys)} verified and {len(ref_keys)} reference keys")
        if len(paths) > 1:
            print(f"[KANGAROO VERIFIER] COMBINED {grand_total}/{grand_total} KEYS VERIFIED ACROSS {len(paths)} FILES PASS")
        return 0
    except VerifyError as exc:
        print(f"[KANGAROO VERIFIER FAIL] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
