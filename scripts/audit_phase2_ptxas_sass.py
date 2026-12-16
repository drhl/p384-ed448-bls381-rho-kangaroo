#!/usr/bin/env python3
"""Multi-architecture ptxas & cuobjdump SASS static audit for Paper #3 Phase 2 walk kernels.

Parses multi-arch (`sm_86`, `sm_89`, `sm_120`) `nvcc --ptxas-options=-v` build logs and
disassembles compiled walk binaries (`bench_walks_gpu`, `kangaroo_384_448`) via
`cuobjdump --dump-sass` to archive exact register counts, stack/spill bytes, barriers,
and SASS instruction mix (`IMAD`, `IADD`/`IADD3`, `SHFL`, `LDL`, `STL`, `LDS`, `STS`,
`LDG`, `STG`, total SASS) into `results/phase2_ptxas_sass_audit.json`.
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

PTXAS_ENTRY_RE = re.compile(
    r"Compiling entry function '(?P<mangled>[^']+)' for '(?P<arch>sm_\d+)'\s*\n"
    r"ptxas info\s*:\s*Function properties for \S+\s*\n"
    r"\s*(?P<stack>\d+) bytes stack frame,\s*(?P<spill_st>\d+) bytes spill stores,\s*(?P<spill_ld>\d+) bytes spill loads\s*\n"
    r"ptxas info\s*:\s*Used (?P<regs>\d+) registers(?P<rest>[^\n]*)",
    re.MULTILINE,
)

SMEM_RE = re.compile(r"(\d+) bytes smem")
CMEM0_RE = re.compile(r"(\d+) bytes cmem\[0\]")
BARRIERS_RE = re.compile(r"used (\d+) barriers")
SASS_FUNC_RE = re.compile(r"Function\s*:\s*(\S+)")
SASS_INSTR_RE = re.compile(r"/\*[0-9a-fA-F]+\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]*)\b")


def demangle_walk_kernel(mangled: str) -> dict[str, Any] | None:
    """Decode Itanium-mangled p384_walk::k_walk_{1t_p4,2t_p5} or k_confirm_cycles symbol."""
    if "k_walk_1t_p4" in mangled or "k_walk_2t_p5" in mangled:
        kind = "k_walk_1t_p4" if "k_walk_1t_p4" in mangled else "k_walk_2t_p5"
        tpe = 1 if kind == "k_walk_1t_p4" else 2
        m_tr = re.search(r"INS_\d+([A-Za-z0-9_]+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)EE", mangled)
        if not m_tr:
            return None
        traits = m_tr.group(1)
        bdim, k_inv, m_tmpl, stage, mode, min_cta = (int(m_tr.group(i)) for i in range(2, 8))
        stage_map = {0: "stage_a_prod_dp", 1: "stage_b_cnt_confirm", 2: "stage_c_bare_walk"}
        mode_map = {0: "rho_z2", 1: "rho_z6", 2: "kangaroo"}
        if "P384" in traits:
            curve = "nist_p384"
        elif "Ed448" in traits:
            curve = "ed448"
        elif "Bls381" in traits:
            curve = "bls12_381"
        else:
            curve = "unknown"
        short_id = f"{traits}_b{bdim}_k{k_inv}_c{min_cta}_{stage_map.get(stage, str(stage))}_{mode_map.get(mode, str(mode))}"
        return {
            "id": short_id,
            "mangled": mangled,
            "kernel_family": kind,
            "traits": traits,
            "curve": curve,
            "threads_per_elem": tpe,
            "bdim": bdim,
            "k_inv": k_inv,
            "m_template": m_tmpl,
            "stage": stage_map.get(stage, str(stage)),
            "mode": mode_map.get(mode, str(mode)),
            "min_cta": min_cta,
        }
    if "k_confirm_cycles" in mangled:
        m_tr = re.search(r"INS_\d+([A-Za-z0-9_]+)ENS_\d+([A-Za-z0-9_]+)EE", mangled)
        if not m_tr:
            return None
        traits, soa = m_tr.group(1), m_tr.group(2)
        curve = "nist_p384" if "P384" in traits else ("ed448" if "Ed448" in traits else "bls12_381")
        return {
            "id": f"k_confirm_cycles_{traits}_{soa}",
            "mangled": mangled,
            "kernel_family": "k_confirm_cycles",
            "traits": traits,
            "curve": curve,
            "threads_per_elem": 2 if "2T" in soa else 1,
            "bdim": 64,
            "k_inv": 1,
            "m_template": 0,
            "stage": "confirm",
            "mode": "confirm",
            "min_cta": 1,
        }
    return None


def parse_ptxas_log(log_path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, dict[str, Any]]], int]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    warnings = len(re.findall(r"(?m)(?:^|\s)warning(?:\s+#\d+-D)?:", text))
    meta_by_id: dict[str, dict[str, Any]] = {}
    stats_by_id: dict[str, dict[str, dict[str, Any]]] = {}

    for m in PTXAS_ENTRY_RE.finditer(text):
        mangled = m.group("mangled")
        info = demangle_walk_kernel(mangled)
        if info is None:
            continue
        kid = info["id"]
        arch = m.group("arch")
        rest = m.group("rest")
        smem_m = SMEM_RE.search(rest)
        cmem0_m = CMEM0_RE.search(rest)
        bar_m = BARRIERS_RE.search(rest)
        meta_by_id[kid] = info
        stats_by_id.setdefault(kid, {})[arch] = {
            "regs": int(m.group("regs")),
            "stack_bytes": int(m.group("stack")),
            "spill_stores_bytes": int(m.group("spill_st")),
            "spill_loads_bytes": int(m.group("spill_ld")),
            "static_smem_bytes": int(smem_m.group(1)) if smem_m else 0,
            "cmem0_bytes": int(cmem0_m.group(1)) if cmem0_m else 0,
            "barriers": int(bar_m.group(1)) if bar_m else 0,
        }
    return meta_by_id, stats_by_id, warnings


def parse_sass_binary(binary: Path, arch: str, cuobjdump: str) -> dict[str, dict[str, int]]:
    proc = subprocess.run(
        [cuobjdump, "--dump-sass", f"--gpu-architecture={arch}", str(binary)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    counts: dict[str, dict[str, int]] = {}
    cur_id: str | None = None
    in_code = False

    for line in proc.stdout.splitlines():
        if "Function :" in line or "Function:" in line:
            fm = SASS_FUNC_RE.search(line)
            cur_id = None
            in_code = False
            if fm:
                info = demangle_walk_kernel(fm.group(1))
                if info is not None:
                    cur_id = info["id"]
                    in_code = True
                    counts[cur_id] = {
                        "total_sass": 0,
                        "imad_mul": 0,
                        "imad_all": 0,
                        "iadd": 0,
                        "shfl": 0,
                        "ldl": 0,
                        "stl": 0,
                        "lds": 0,
                        "sts": 0,
                        "ldg": 0,
                        "stg": 0,
                        "lop3": 0,
                        "bra": 0,
                    }
            continue

        if not in_code or cur_id is None:
            continue
        if line.strip().startswith("....."):
            in_code = False
            cur_id = None
            continue

        im = SASS_INSTR_RE.search(line)
        if not im:
            continue
        op = im.group(1)
        if op == "NOP":
            continue
        c = counts[cur_id]
        c["total_sass"] += 1
        base = op.split(".")[0]
        if base == "IMAD":
            c["imad_all"] += 1
            if not (op.startswith("IMAD.IADD") or op.startswith("IMAD.MOV")):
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
        elif base == "LDG":
            c["ldg"] += 1
        elif base == "STG":
            c["stg"] += 1
        elif base in ("LOP3", "ULOP3"):
            c["lop3"] += 1
        elif base in ("BRA", "BSSY", "BSYNC"):
            c["bra"] += 1
    return counts


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 2 multi-arch ptxas + SASS static audit.")
    ap.add_argument("--ptxas-log", type=Path, required=True)
    ap.add_argument("--binaries", type=Path, nargs="+", required=True)
    ap.add_argument("--cuobjdump", type=str, default="/usr/local/cuda/bin/cuobjdump")
    ap.add_argument("--nvcc-version", type=str, default="CUDA 13.1 V13.1.115")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    meta_by_id, ptxas_by_id, warning_count = parse_ptxas_log(args.ptxas_log)
    sass_by_arch: dict[str, dict[str, dict[str, int]]] = {a: {} for a in ARCHS}
    for bin_path in args.binaries:
        for arch in ARCHS:
            parsed = parse_sass_binary(bin_path, arch, args.cuobjdump)
            sass_by_arch[arch].update(parsed)

    kernels_out = []
    for kid in sorted(ptxas_by_id.keys()):
        entry = dict(meta_by_id[kid])
        arch_map: dict[str, Any] = {}
        for arch in ARCHS:
            a_ptx = ptxas_by_id[kid].get(arch)
            a_sass = sass_by_arch[arch].get(kid)
            if a_ptx is not None:
                arch_map[arch] = {"ptxas": a_ptx, "sass": a_sass or {}}
        entry["archs"] = arch_map
        kernels_out.append(entry)

    payload = {
        "schema_version": "phase2_ptxas_sass_audit_v1",
        "nvcc_version": args.nvcc_version,
        "architectures": list(ARCHS),
        "compiler_warnings": warning_count,
        "total_audited_kernels": len(kernels_out),
        "kernels": kernels_out,
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[AUDIT] Archived {len(kernels_out)} kernels across {list(ARCHS)} (warnings={warning_count}) -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
