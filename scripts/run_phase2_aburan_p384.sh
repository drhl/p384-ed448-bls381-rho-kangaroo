#!/usr/bin/env bash
# Reusable, pinned 1:1 benchmark runner for aburan28/rho-blackwell NIST P-384 (W=16)
# Pinned upstream commit: 8b524a0315711793bfc690611a99e069f11a6a4a
# Safe for both Phase 2 (RTX 5090 Laptop, 82 SM) and Phase 3 (RTX PRO 6000 Max-Q, 188 SM).
#
# Usage:
#   bash scripts/run_phase2_aburan_p384.sh [OUT_DIR] [ITERS] [ARCH] [--force-rebuild]
# Defaults:
#   OUT_DIR = /var/tmp/aburan_p384_1to1
#   ITERS   = 1024        (~30-45 s of P-384 k_rho regardless of SM count)
#   ARCH    = sm_120
#
# Output files inside OUT_DIR:
#   - aburan_build.log        (full make + ptxas -v output)
#   - aburan_run.log          (stdout of ./nist/bench 256 rho 16 <ITERS>)
#   - aburan_nvml_1hz.csv     (1 Hz NVML power/temp/clock during execution)
#   - aburan_p384_summary.json (parsed P-384 rate, ptxas metrics, sliced P-384 k_rho NVML)
#
# Runtime note (82-SM 33 W Laptop vs. 188-SM 300 W Max-Q):
#   aburan28's host-launched `k_rho_seed` initializes 5.37M walkers on 82 SMs
#   (12.32M on 188 SMs) via scalar multiplication. Under the 82-SM laptop's
#   33 W OEM cap (~315 MHz), `k_rho_seed` alone takes >20 min per trial (hence
#   Phase 2 executes one sustained 1:1 run on 82 SMs, whereas Phase 3 executes
#   all 2x6=12 counterbalanced S_3 paired trials on the 188-SM 300 W Max-Q).

set -euo pipefail
export PATH="/usr/local/cuda/bin:$PATH"

OUT_DIR="${1:-/var/tmp/aburan_p384_1to1}"
ITERS="${2:-1024}"
ARCH="${3:-sm_120}"
FORCE_REBUILD=0
for arg in "$@"; do
    if [ "$arg" = "--force-rebuild" ]; then
        FORCE_REBUILD=1
    fi
done
PINNED_SHA="8b524a0315711793bfc690611a99e069f11a6a4a"
UPSTREAM_URL="https://github.com/aburan28/rho-blackwell.git"

mkdir -p "$OUT_DIR"
REPO_DIR="$OUT_DIR/rho-blackwell"
BUILD_LOG="$OUT_DIR/aburan_build.log"

if [ ! -d "$REPO_DIR/.git" ]; then
    echo "[aburan28] Cloning $UPSTREAM_URL into $REPO_DIR..."
    git clone "$UPSTREAM_URL" "$REPO_DIR"
fi

ACTUAL_SHA="$(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || true)"
if [ "$ACTUAL_SHA" != "$PINNED_SHA" ]; then
    git -C "$REPO_DIR" fetch --all --tags --quiet || true
    git -C "$REPO_DIR" checkout --force "$PINNED_SHA"
    ACTUAL_SHA="$(git -C "$REPO_DIR" rev-parse HEAD)"
fi
if [ "$ACTUAL_SHA" != "$PINNED_SHA" ]; then
    echo "ERROR: expected pinned commit $PINNED_SHA, got $ACTUAL_SHA" >&2
    exit 1
fi
echo "[aburan28] Verified pinned commit: $ACTUAL_SHA"

if [ "$FORCE_REBUILD" -eq 1 ] || [ ! -x "$REPO_DIR/nist/bench" ] || [ ! -s "$BUILD_LOG" ]; then
    echo "[aburan28] Building make -C nist -B bench ARCH=$ARCH NIST_PTX=1 (expect ~6-20 min)..."
    make -C "$REPO_DIR/nist" -B bench ARCH="$ARCH" NIST_PTX=1 >"$BUILD_LOG" 2>&1
    echo "[aburan28] Build complete."
else
    echo "[aburan28] Reusing verified pre-built $REPO_DIR/nist/bench (HEAD=$ACTUAL_SHA) and $BUILD_LOG"
fi

RUN_LOG="$OUT_DIR/aburan_run.log"
NVML_CSV="$OUT_DIR/aburan_nvml_1hz.csv"
EVENTS_LOG="$OUT_DIR/aburan_events.log"
SUMMARY_JSON="$OUT_DIR/aburan_p384_summary.json"

: > "$RUN_LOG"
: > "$NVML_CSV"
: > "$EVENTS_LOG"

# Start 1 Hz NVML logger in background
echo "epoch_s,power_w,temp_c,sm_clock_mhz" > "$NVML_CSV"
(
    while true; do
        ts="$(date +%s.%3N)"
        vals="$(nvidia-smi --query-gpu=power.draw,temperature.gpu,clocks.current.sm --format=csv,noheader,nounits -i 0 2>/dev/null | head -n 1 | tr -d ' ')" || true
        if [ -n "$vals" ]; then
            echo "${ts},${vals}" >> "$NVML_CSV"
        fi
        sleep 1
    done
) &
NVML_PID=$!
trap 'kill "$NVML_PID" 2>/dev/null || true' EXIT

echo "[aburan28] Launching ./nist/bench 256 rho 16 $ITERS (runs P-256 then P-384)..."
T_START="$(date +%s.%3N)"
echo "START,$T_START" >> "$EVENTS_LOG"

stdbuf -oL "$REPO_DIR/nist/bench" 256 rho 16 "$ITERS" | while IFS= read -r line; do
    ts="$(date +%s.%3N)"
    echo "$line"
    echo "$line" >> "$RUN_LOG"
    case "$line" in
        "P-256 rho:"*) echo "P256_DONE,$ts" >> "$EVENTS_LOG" ;;
        "P-384 rho:"*) echo "P384_DONE,$ts" >> "$EVENTS_LOG" ;;
    esac
done

T_END="$(date +%s.%3N)"
echo "END,$T_END" >> "$EVENTS_LOG"
kill "$NVML_PID" 2>/dev/null || true
wait "$NVML_PID" 2>/dev/null || true
trap - EXIT

# Parse P-384 rate, ptxas metrics, and cleanly slice NVML to the pure P-384 k_rho window
python3 - "$BUILD_LOG" "$RUN_LOG" "$NVML_CSV" "$EVENTS_LOG" "$SUMMARY_JSON" "$PINNED_SHA" "$ARCH" "$ITERS" <<'PYEOF'
import csv
import json
import re
import statistics
import sys
from pathlib import Path

build_log = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
run_log   = Path(sys.argv[2]).read_text(encoding="utf-8", errors="replace")
nvml_csv  = Path(sys.argv[3])
events_txt = Path(sys.argv[4]).read_text(encoding="utf-8", errors="replace")
out_json  = Path(sys.argv[5])
pinned_sha = sys.argv[6]
arch      = sys.argv[7]
iters     = int(sys.argv[8])

# 1. Parse GPU header and P-384 rho line
gpu_line = ""
for ln in run_log.splitlines():
    if ln.startswith("GPU "):
        gpu_line = ln.strip()
        break

p384_re = re.compile(
    r"P-384\s+rho:\s+walks=(\d+)\s+threads/blk=(\d+)\s+blocks=(\d+)\s+W=(\d+)\s+([0-9.]+)\s+Gstep/s\s+\((\d+)\s+DPs,\s+dp_bits=(\d+)\)"
)
p256_re = re.compile(
    r"P-256\s+rho:\s+walks=(\d+)\s+threads/blk=(\d+)\s+blocks=(\d+)\s+W=(\d+)\s+([0-9.]+)\s+Gstep/s\s+\((\d+)\s+DPs,\s+dp_bits=(\d+)\)"
)
m384 = p384_re.search(run_log)
m256 = p256_re.search(run_log)
if not m384:
    raise SystemExit(f"ERROR: Could not parse 'P-384 rho:' line from:\n{run_log}")

walks_384   = int(m384.group(1))
tpb_384     = int(m384.group(2))
blocks_384  = int(m384.group(3))
w_384       = int(m384.group(4))
gsteps_384  = float(m384.group(5))
dps_384     = int(m384.group(6))
dp_bits_384 = int(m384.group(7))
total_steps_384 = walks_384 * iters
k_rho_s_384 = total_steps_384 / (gsteps_384 * 1e9)

# 2. Parse ptxas for k_rho<CurveP384, 16>
ptxas_p384_w16 = {}
blocks_ptx = build_log.split("ptxas info    : Compiling entry function ")
for blk in blocks_ptx[1:]:
    first_line = blk.splitlines()[0]
    if ("P384Mod" in first_line or "CurveP384" in first_line) and "ELi16EE" in first_line and "k_rho" in first_line and "seed" not in first_line:
        m_stk = re.search(r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", blk)
        m_reg = re.search(r"Used\s+(\d+)\s+registers", blk)
        m_sm  = re.search(r"(\d+)\s+bytes smem", blk)
        ptxas_p384_w16 = {
            "mangled_symbol": first_line.split("'")[1] if "'" in first_line else first_line,
            "regs_per_thread": int(m_reg.group(1)) if m_reg else None,
            "stack_frame_bytes": int(m_stk.group(1)) if m_stk else None,
            "spill_store_bytes": int(m_stk.group(2)) if m_stk else None,
            "spill_load_bytes": int(m_stk.group(3)) if m_stk else None,
            "static_smem_bytes": int(m_sm.group(1)) if m_sm else 0,
        }
        break

# 3. Parse events and slice 1 Hz NVML cleanly to [t_p384_done - 0.85 * k_rho_s, t_p384_done - 0.5]
events = {}
for ln in events_txt.splitlines():
    if "," in ln:
        k, v = ln.split(",", 1)
        events[k.strip()] = float(v.strip())

t_done = events.get("P384_DONE", events.get("END", 0.0))
t_p256 = events.get("P256_DONE", events.get("START", 0.0))
win_lo = max(t_p256 + 1.0, t_done - 0.85 * k_rho_s_384)
win_hi = t_done - 0.5

rows = []
with nvml_csv.open("r", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        try:
            ts = float(r["epoch_s"])
            pw = float(r["power_w"])
            tp = float(r["temp_c"])
            ck = float(r["sm_clock_mhz"])
        except (ValueError, KeyError):
            continue
        if win_lo <= ts <= win_hi:
            rows.append({"t_rel_s": round(ts - win_lo, 2), "power_w": pw, "temp_c": tp, "sm_clock_mhz": ck})

mean_p = statistics.mean(r["power_w"] for r in rows) if rows else 0.0
med_p  = statistics.median(r["power_w"] for r in rows) if rows else 0.0
mean_t = statistics.mean(r["temp_c"] for r in rows) if rows else 0.0
mean_c = statistics.mean(r["sm_clock_mhz"] for r in rows) if rows else 0.0
eff    = (gsteps_384 * 1000.0 / mean_p) if mean_p > 0.0 else 0.0

summary = {
    "upstream_repo": "https://github.com/aburan28/rho-blackwell",
    "pinned_commit": pinned_sha,
    "arch": arch,
    "gpu_header": gpu_line,
    "cli": f"./nist/bench 256 rho 16 {iters}",
    "p384": {
        "walks": walks_384,
        "threads_per_block": tpb_384,
        "blocks": blocks_384,
        "W": w_384,
        "iters": iters,
        "total_steps": total_steps_384,
        "k_rho_duration_s": round(k_rho_s_384, 3),
        "gsteps_per_s": gsteps_384,
        "dps": dps_384,
        "dp_bits": dp_bits_384,
        "ptxas": ptxas_p384_w16,
        "nvml_window": {
            "slice_rule": "[max(t_p256_done+1, t_p384_done-0.85*k_rho_s), t_p384_done-0.5]",
            "samples": len(rows),
            "mean_power_w": round(mean_p, 2),
            "median_power_w": round(med_p, 2),
            "mean_temp_c": round(mean_t, 1),
            "mean_sm_clock_mhz": round(mean_c, 1),
            "efficiency_msteps_per_w": round(eff, 4),
            "series": rows,
        },
    },
    "p256_incidental_gsteps_per_s": float(m256.group(5)) if m256 else None,
}
out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(f"[aburan28] P-384 W={w_384}: {gsteps_384:.4f} Gstep/s ({k_rho_s_384:.1f}s) | P={mean_p:.1f}W clk={mean_c:.0f}MHz eff={eff:.2f} M/s/W | ptxas={ptxas_p384_w16}")
print(f"[aburan28] Summary saved to {out_json}")
PYEOF
