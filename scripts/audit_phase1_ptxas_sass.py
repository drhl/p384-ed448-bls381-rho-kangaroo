#!/usr/bin/env python3
"""Multi-architecture ptxas & cuobjdump SASS static audit for Paper #3 Phase 1.

Parses `nvcc --ptxas-options=-v` output and runs `cuobjdump --dump-sass` across
`sm_86`, `sm_89`, and `sm_120` on the compiled `bench_fields_gpu` binary to archive
exact register counts, local stack / spill bytes, and SASS instruction mix (`IMAD`,
`IADD`/`IADD3`, `SHFL`, `LDL`, `STL`, `LDS`, `STS`, total SASS) into JSON.

Usage:
    python3 scripts/audit_phase1_ptxas_sass.py \
        --ptxas-log /var/tmp/p384_phase1_build/build_ptxas.log \
        --binary /var/tmp/p384_phase1_build/bench_fields_gpu \
        --out results/phase1_ptxas_sass_audit.json
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ARCHS = ("sm_86", "sm_89", "sm_120")

# Regex matching CUDA 12/13 `ptxas -v` entry blocks
PTXAS_ENTRY_RE = re.compile(
    r"Compiling entry function '(?P<mangled>[^']+)' for '(?P<arch>sm_\d+)'\s*\n"
    r"ptxas info\s*:\s*Function properties for \S+\s*\n"
    r"\s*(?P<stack>\d+) bytes stack frame,\s*(?P<spill_st>\d+) bytes spill stores,\s*(?P<spill_ld>\d+) bytes spill loads\s*\n"
    r"ptxas info\s*:\s*Used (?P<regs>\d+) registers(?P<rest>[^\n]*)",
    re.MULTILINE,
)

KERNEL_SHORT_RE = re.compile(r"(k_bench_[a-z0-9_]+)")
SMEM_RE = re.compile(r"(\d+) bytes smem")
CMEM0_RE = re.compile(r"(\d+) bytes cmem\[0\]")
BARRIERS_RE = re.compile(r"used (\d+) barriers")

# SASS header and instruction line patterns for cuobjdump --dump-sass
SASS_FUNC_RE = re.compile(r"Function\s*:\s*(\S+)")
# Instruction lines look like: /*0010*/  @P0 IMAD.WIDE.U32 R4, R2, R3, R4 ;  /* 0x... */
SASS_INSTR_RE = re.compile(
    r"/\*[0-9a-fA-F]+\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]*)\b"
)


def parse_ptxas_log(log_path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    # Also check compiler warning count (zero warnings target)
    results: dict[str, dict[str, dict[str, Any]]] = {}
    for m in PTXAS_ENTRY_RE.finditer(text):
        mangled = m.group("mangled")
        short_m = KERNEL_SHORT_RE.search(mangled)
        if not short_m:
            continue
        kernel = short_m.group(1)
        arch = m.group("arch")
        rest = m.group("rest")
        smem_m = SMEM_RE.search(rest)
        cmem0_m = CMEM0_RE.search(rest)
        bar_m = BARRIERS_RE.search(rest)
        results.setdefault(kernel, {})[arch] = {
            "regs": int(m.group("regs")),
            "stack_bytes": int(m.group("stack")),
            "spill_stores_bytes": int(m.group("spill_st")),
            "spill_loads_bytes": int(m.group("spill_ld")),
            "static_smem_bytes": int(smem_m.group(1)) if smem_m else 0,
            "cmem0_bytes": int(cmem0_m.group(1)) if cmem0_m else 0,
            "barriers": int(bar_m.group(1)) if bar_m else 0,
        }
    return results


def parse_sass_for_arch(binary: Path, arch: str, cuobjdump: str) -> dict[str, dict[str, int]]:
    proc = subprocess.run(
        [cuobjdump, "--dump-sass", f"--gpu-architecture={arch}", str(binary)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    counts: dict[str, dict[str, int]] = {}
    cur_kernel: str | None = None
    in_code = False

    for line in proc.stdout.splitlines():
        if "Function :" in line or "Function:" in line:
            fm = SASS_FUNC_RE.search(line)
            cur_kernel = None
            in_code = False
            if fm:
                sm = KERNEL_SHORT_RE.search(fm.group(1))
                if sm:
                    cur_kernel = sm.group(1)
                    in_code = True
                    counts[cur_kernel] = {
                        "total_sass": 0,
                        "imad_mul": 0,
                        "imad_iadd": 0,
                        "imad_mov": 0,
                        "imad_all": 0,
                        "iadd": 0,
                        "shfl": 0,
                        "ldl": 0,
                        "stl": 0,
                        "lds": 0,
                        "sts": 0,
                        "lop3": 0,
                        "sel": 0,
                        "bra": 0,
                    }
            continue

        if not in_code or cur_kernel is None:
            continue
        if line.strip().startswith("....."):
            in_code = False
            cur_kernel = None
            continue

        im = SASS_INSTR_RE.search(line)
        if not im:
            continue
        op = im.group(1)
        if op == "NOP":
            continue
        c = counts[cur_kernel]
        c["total_sass"] += 1

        base = op.split(".")[0]
        if base == "IMAD":
            c["imad_all"] += 1
            if op.startswith("IMAD.IADD"):
                c["imad_iadd"] += 1
            elif op.startswith("IMAD.MOV"):
                c["imad_mov"] += 1
            else:
                c["imad_mul"] += 1
        elif base in ("IADD", "IADD3", "UIADD3"):
            c["iadd"] += 1
        elif base == "SHFL":
            c["shfl"] += 1
        elif base == "LDL":
            c["ldl"] += 1
        elif base == "STL":
            c["stl"] += 1
        elif base == "LDS":
            c["lds"] += 1
        elif base == "STS":
            c["sts"] += 1
        elif base in ("LOP3", "ULOP3"):
            c["lop3"] += 1
        elif base in ("SEL", "USEL"):
            c["sel"] += 1
        elif base in ("BRA", "BSSY", "BSYNC"):
            c["bra"] += 1

    return counts


def detect_curve_and_op(kernel: str) -> tuple[str, str, int]:
    if "_p384_" in kernel:
        curve = "nist_p384"
    elif "_ed448_" in kernel:
        curve = "ed448"
    elif "_bls381_" in kernel:
        curve = "bls12_381"
    else:
        curve = "unknown"

    if kernel.endswith("_mul"):
        op = "mul"
    elif kernel.endswith("_sqr"):
        op = "sqr"
    elif "_inv" in kernel:
        op = "inv"
    else:
        op = "other"

    tpe = 2 if "_2t_" in kernel else 1
    return curve, op, tpe


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit multi-arch ptxas + cuobjdump SASS stats.")
    ap.add_argument("--ptxas-log", type=Path, required=True)
    ap.add_argument("--binary", type=Path, required=True)
    ap.add_argument("--cuobjdump", type=str, default="/usr/local/cuda/bin/cuobjdump")
    ap.add_argument("--nvcc-version", type=str, default="CUDA 13.1 V13.1.115")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ptxas_data = parse_ptxas_log(args.ptxas_log)
    sass_by_arch: dict[str, dict[str, dict[str, int]]] = {}
    for arch in ARCHS:
        sass_by_arch[arch] = parse_sass_for_arch(args.binary, arch, args.cuobjdump)

    kernels = sorted(ptxas_data.keys())
    entries: list[dict[str, Any]] = []
    total_spills_entries = 0
    total_ldl_stl_entries = 0

    for k in kernels:
        curve, op, tpe = detect_curve_and_op(k)
        arch_map: dict[str, Any] = {}
        for arch in ARCHS:
            p = ptxas_data[k].get(arch, {})
            s = sass_by_arch[arch].get(k, {})
            if p.get("stack_bytes", 0) > 0 or p.get("spill_stores_bytes", 0) > 0 or p.get("spill_loads_bytes", 0) > 0:
                total_spills_entries += 1
            if s.get("ldl", 0) > 0 or s.get("stl", 0) > 0:
                total_ldl_stl_entries += 1
            arch_map[arch] = {"ptxas": p, "sass": s}
        entries.append({
            "kernel": k,
            "curve": curve,
            "op": op,
            "threads_per_elem": tpe,
            "archs": arch_map,
        })

    payload = {
        "schema_version": "phase1_ptxas_sass_audit_v1",
        "toolchain": args.nvcc_version,
        "architectures": list(ARCHS),
        "total_kernels": len(entries),
        "total_kernel_arch_pairs": len(entries) * len(ARCHS),
        "entries_with_stack_or_spills": total_spills_entries,
        "entries_with_ldl_or_stl": total_ldl_stl_entries,
        "all_zero_spill": (total_spills_entries == 0 and total_ldl_stl_entries == 0),
        "kernels": entries,
    }

    text = json.dumps(payload, indent=2) + "\n"
    args.out.write_text(text, encoding="utf-8", newline="\n")

    print(
        f"[AUDIT] {len(entries)} kernels x {len(ARCHS)} archs = {len(entries) * len(ARCHS)} pairs | "
        f"spills_entries={total_spills_entries}, ldl_stl_entries={total_ldl_stl_entries}"
    )
    print("\n--- sm_120 Summary (regs / stack / spills | total SASS, IMAD_mul, IADD, SHFL, LDL, STL) ---")
    for e in entries:
        p = e["archs"]["sm_120"]["ptxas"]
        s = e["archs"]["sm_120"]["sass"]
        print(
            f"  {e['kernel']:30s} | regs={p.get('regs',-1):3d} stk={p.get('stack_bytes',-1):3d}B "
            f"sp={p.get('spill_stores_bytes',-1):2d}/{p.get('spill_loads_bytes',-1):2d}B | "
            f"SASS={s.get('total_sass',-1):4d} IMAD_m={s.get('imad_mul',-1):4d} "
            f"IADD={s.get('iadd',-1):4d} SHFL={s.get('shfl',-1):3d} "
            f"LDL={s.get('ldl',-1):2d} STL={s.get('stl',-1):2d}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
