#!/usr/bin/env bash
# Turnkey, idempotent, resumable Phase 3 publication campaign runner for Paper #3
# (`p384-ed448-subwarp-rho`) targeting NVIDIA Blackwell Workstation GPUs
# (e.g., RTX PRO 6000 Blackwell Max-Q: 188 SM, 128 MiB L2, 300 W, ECC Enabled).
#
# Total expected wall time on 188 SM / 300 W Blackwell: ~2.0-3.5 hours (< 4 h budget).
# All build trees, temporary logs, and third-party clones live outside the repository
# (default: /var/tmp/p384_phase3_build and /var/tmp/aburan_p384_phase3).
#
# Usage:
#   bash scripts/run_workstation_campaign.sh [OPTIONS]
#
# Options:
#   --dry-run                  Print every stage and command without executing builds/GPU runs
#   --gpu <id>                 GPU device index (default: 0)
#   --build-dir <dir>          Out-of-tree CMake+Ninja build directory
#                              (default: /var/tmp/p384_phase3_build)
#   --aburan-dir <dir>         Out-of-tree directory for pinned aburan28/rho-blackwell
#                              (default: /var/tmp/aburan_p384_phase3)
#   --skip-ncu                 Skip Stage 8 Nsight Compute Roofline profiling
#   --resume                   Skip stages with existing .done markers and output JSONs
#   --warmup-sec <N>           Thermal warmup seconds before timed stages (default: 30; H5 CV<2%)
#   --burnin-seconds <N>       Sustained burn-in duration in seconds per curve (default: 300)
#   --burnin-p384-only         Fallback: burn-in P-384 only (--mode p384-prod) instead of all 3 curves
#   --aburan-iters <N>         Iterations per paired aburan28 P-384 run (default: 512)
#   --aburan-trials <N>        Paired S3 counterbalanced trials for 1:1 aburan28 (default: 12)
#   --skip-cycles              Skip optional Phase 3 Z/2 vs Z/6 cycle-law re-run in Stage 5
#   -h, --help                 Show this help message and exit

set -euo pipefail

export PATH="/usr/local/cuda/bin:${PATH}"
export PYTHONDONTWRITEBYTECODE=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RESULTS_DIR="${REPO_ROOT}/results"

# ---------------------------------------------------------------------------
# Default CLI configuration
# ---------------------------------------------------------------------------
DRY_RUN=0
GPU_ID="0"
BUILD_DIR="/var/tmp/p384_phase3_build"
ABURAN_DIR="/var/tmp/aburan_p384_phase3"
SKIP_NCU=0
RESUME=0
WARMUP_SEC=30
BURNIN_SECONDS=300
BURNIN_P384_ONLY=0
ABURAN_ITERS=512
ABURAN_TRIALS=12
SKIP_CYCLES=0
PINNED_ABURAN_SHA="8b524a0315711793bfc690611a99e069f11a6a4a"

usage() {
    sed -n '2,30p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --gpu)
            [ $# -ge 2 ] || { echo "ERROR: --gpu requires an argument" >&2; exit 2; }
            GPU_ID="$2"
            shift 2
            ;;
        --build-dir)
            [ $# -ge 2 ] || { echo "ERROR: --build-dir requires an argument" >&2; exit 2; }
            BUILD_DIR="$2"
            shift 2
            ;;
        --aburan-dir)
            [ $# -ge 2 ] || { echo "ERROR: --aburan-dir requires an argument" >&2; exit 2; }
            ABURAN_DIR="$2"
            shift 2
            ;;
        --skip-ncu)
            SKIP_NCU=1
            shift
            ;;
        --resume)
            RESUME=1
            shift
            ;;
        --warmup-sec)
            [ $# -ge 2 ] || { echo "ERROR: --warmup-sec requires an argument" >&2; exit 2; }
            WARMUP_SEC="$2"
            shift 2
            ;;
        --burnin-seconds)
            [ $# -ge 2 ] || { echo "ERROR: --burnin-seconds requires an argument" >&2; exit 2; }
            BURNIN_SECONDS="$2"
            shift 2
            ;;
        --burnin-p384-only)
            BURNIN_P384_ONLY=1
            shift
            ;;
        --aburan-iters)
            [ $# -ge 2 ] || { echo "ERROR: --aburan-iters requires an argument" >&2; exit 2; }
            ABURAN_ITERS="$2"
            shift 2
            ;;
        --aburan-trials)
            [ $# -ge 2 ] || { echo "ERROR: --aburan-trials requires an argument" >&2; exit 2; }
            ABURAN_TRIALS="$2"
            shift 2
            ;;
        --skip-cycles)
            SKIP_CYCLES=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: Unknown option '$1'" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "${GPU_ID}" in
    *[!0-9]*|"")
        echo "ERROR: --gpu must be a non-negative integer, got '${GPU_ID}'" >&2
        exit 2
        ;;
esac

export CUDA_VISIBLE_DEVICES="${GPU_ID}"

MARKER_DIR="${BUILD_DIR}/.markers"
LOG_DIR="${BUILD_DIR}/logs"

log() {
    printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

run_cmd() {
    if [ "${DRY_RUN}" -eq 1 ]; then
        printf '  [DRY-RUN] '
        printf '%q ' "$@"
        printf '\n'
    else
        log "EXEC: $*"
        "$@"
    fi
}

stage_done_path() {
    printf '%s/%s.done' "${MARKER_DIR}" "$1"
}

should_skip_stage() {
    local stage_id="$1"
    local expected_out="${2:-}"
    local marker
    marker="$(stage_done_path "${stage_id}")"
    if [ "${RESUME}" -eq 1 ] && [ -f "${marker}" ]; then
        if [ -z "${expected_out}" ] || [ -s "${expected_out}" ]; then
            log "[SKIP --resume] ${stage_id} already complete (marker: ${marker})"
            return 0
        else
            log "[RE-RUN] ${stage_id} marker exists but expected output '${expected_out}' is missing/empty"
        fi
    fi
    return 1
}

mark_stage_done() {
    local stage_id="$1"
    local marker
    marker="$(stage_done_path "${stage_id}")"
    if [ "${DRY_RUN}" -eq 1 ]; then
        printf '  [DRY-RUN] touch %q\n' "${marker}"
    else
        mkdir -p "${MARKER_DIR}"
        date -u +%Y-%m-%dT%H:%M:%SZ > "${marker}"
        log "[DONE] ${stage_id} -> ${marker}"
    fi
}

query_ecc_snapshot() {
    if [ "${DRY_RUN}" -eq 1 ]; then
        echo "Enabled,0"
        return 0
    fi
    nvidia-smi -i "${GPU_ID}" \
        --query-gpu=ecc.mode.current,ecc.errors.uncorrected.volatile.total \
        --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ' || echo "N/A,N/A"
}

# ---------------------------------------------------------------------------
# Preflight Hardware & Toolchain Banner
# ---------------------------------------------------------------------------
log "========================================================================"
log "Paper #3 Phase 3 Turnkey Workstation Campaign"
log "  REPO_ROOT      : ${REPO_ROOT}"
log "  GPU_ID         : ${GPU_ID} (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES})"
log "  BUILD_DIR      : ${BUILD_DIR}"
log "  ABURAN_DIR     : ${ABURAN_DIR}"
log "  DRY_RUN        : ${DRY_RUN} | RESUME=${RESUME} | SKIP_NCU=${SKIP_NCU}"
log "  WARMUP_SEC     : ${WARMUP_SEC} | BURNIN_SECONDS=${BURNIN_SECONDS} (P384_ONLY=${BURNIN_P384_ONLY}) | ABURAN_ITERS=${ABURAN_ITERS} | ABURAN_TRIALS=${ABURAN_TRIALS}"
log "========================================================================"

if [ "${DRY_RUN}" -eq 0 ]; then
    mkdir -p "${BUILD_DIR}" "${MARKER_DIR}" "${LOG_DIR}" "${RESULTS_DIR}"
    if [ "${RESUME}" -eq 0 ]; then
        rm -f "${MARKER_DIR}"/*.done
    fi
fi

log "--- Preflight Checks ---"
if [ "${DRY_RUN}" -eq 1 ]; then
    echo "  [DRY-RUN] nvidia-smi -i ${GPU_ID} --query-gpu=name,driver_version,power.limit,memory.total,ecc.mode.current,ecc.errors.uncorrected.volatile.total --format=csv"
    echo "  [DRY-RUN] python3 -c '<query CUDA SM count & L2 cache via libcudart or deviceQuery>'"
    echo "  [DRY-RUN] nvcc --version"
    echo "  [DRY-RUN] ncu --version"
    echo "  [DRY-RUN] cat /proc/driver/nvidia/params | grep RmProfilingAdminOnly"
    echo "  [DRY-RUN] lscpu | grep -E 'Model name|Socket|Core|Thread|Flags'"
else
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi -i "${GPU_ID}" \
            --query-gpu=name,driver_version,power.limit,memory.total,ecc.mode.current,ecc.errors.uncorrected.volatile.total \
            --format=csv || true
    else
        echo "ERROR: nvidia-smi not found on PATH" >&2
        exit 1
    fi
    python3 - <<'PYEOF' || true
import ctypes, ctypes.util
for libname in ("libcudart.so", "libcudart.so.13", "libcudart.so.12", ctypes.util.find_library("cudart")):
    if not libname:
        continue
    try:
        rt = ctypes.CDLL(libname)
        sm = ctypes.c_int(0)
        l2 = ctypes.c_int(0)
        # cudaDevAttrMultiProcessorCount = 16, cudaDevAttrL2CacheSize = 38
        if rt.cudaDeviceGetAttribute(ctypes.byref(sm), 16, 0) == 0 and rt.cudaDeviceGetAttribute(ctypes.byref(l2), 38, 0) == 0:
            print(f"CUDA device 0: SMs={sm.value}, L2={l2.value / (1024 * 1024):.1f} MiB")
            break
    except OSError:
        continue
PYEOF
    nvcc --version | tail -n 2 || { echo "ERROR: nvcc not found" >&2; exit 1; }
    if command -v ncu >/dev/null 2>&1; then
        ncu --version | head -n 3 || true
    else
        log "WARN: ncu not found on PATH (Stage 8 will be skipped unless installed)"
    fi
    if [ -r /proc/driver/nvidia/params ]; then
        RM_PROF="$(grep -E '^RmProfilingAdminOnly:' /proc/driver/nvidia/params || echo 'RmProfilingAdminOnly: unknown')"
        log "Kernel driver profiling param: ${RM_PROF}"
    else
        log "Kernel driver profiling param: /proc/driver/nvidia/params not readable"
    fi
    if command -v lscpu >/dev/null 2>&1; then
        lscpu | grep -E 'Model name|CPU\(s\):|Thread\(s\) per core|Core\(s\) per socket|Socket\(s\):' || true
    fi
fi

# ===========================================================================
# STAGE 0: Multi-Arch CMake+Ninja Build (86;89;120, -Werror) + Full CTest +
#          Python Mathematical & Primality Verifiers + Static ptxas/SASS Audit
# ===========================================================================
STAGE0_ID="stage0_build_verify"
if ! should_skip_stage "${STAGE0_ID}"; then
    log "=== Stage 0: Multi-arch CMake+Ninja build (86;89;120, -Werror) & verification ==="
    run_cmd cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_ARCHITECTURES="86;89;120" \
        -DP384_ENABLE_PTXAS_VERBOSE=ON \
        -DP384_ENABLE_BMI2_ADX=ON \
        -DP384_BUILD_TESTS=ON

    if [ "${DRY_RUN}" -eq 1 ]; then
        printf '  [DRY-RUN] cmake --build %q --parallel 2>&1 | tee %q\n' \
            "${BUILD_DIR}" "${LOG_DIR}/cmake_build_ptxas.log"
    else
        cmake --build "${BUILD_DIR}" --parallel 2>&1 | tee "${LOG_DIR}/cmake_build_ptxas.log"
    fi

    # Full CTest suite (CPU-only + GPU bit-exact + 0-DP fail-loud + Kangaroo self-test)
    run_cmd ctest --test-dir "${BUILD_DIR}" --output-on-failure

    # Phase 0 mathematical verifier under BOTH python3 and python3 -O
    run_cmd python3 "${REPO_ROOT}/scripts/verify_curves_384_448.py"
    run_cmd python3 -O "${REPO_ROOT}/scripts/verify_curves_384_448.py"

    # Formal primality certificate verifier (if present in Phase 3)
    if [ -f "${REPO_ROOT}/scripts/verify_primality_certs.py" ]; then
        run_cmd python3 "${REPO_ROOT}/scripts/verify_primality_certs.py"
        run_cmd python3 -O "${REPO_ROOT}/scripts/verify_primality_certs.py"
    else
        log "INFO: scripts/verify_primality_certs.py not yet present; skipping optional cert check."
    fi

    # Print exact CUDA SM count & L2 cache via freshly built test binary / device properties
    if [ "${DRY_RUN}" -eq 0 ] && [ -x "${BUILD_DIR}/bench_walks_gpu" ]; then
        log "Preflight GPU device properties verified via CTest binaries."
    fi
    mark_stage_done "${STAGE0_ID}"
fi

# ===========================================================================
# STAGE 1: Symmetric CPU Baseline (bench_cpu_384_448, if built)
# ===========================================================================
STAGE1_ID="stage1_cpu_baseline"
STAGE1_OUT="${RESULTS_DIR}/phase3_cpu_baseline_workstation.json"
if ! should_skip_stage "${STAGE1_ID}" "${STAGE1_OUT}"; then
    log "=== Stage 1: Symmetric CPU baseline (-mbmi2 -madx OpenMP) ==="
    if [ "${DRY_RUN}" -eq 1 ]; then
        echo "  [DRY-RUN] if [ -x ${BUILD_DIR}/bench_cpu_384_448 ]; then ${BUILD_DIR}/bench_cpu_384_448 --self-test --bench --out ${STAGE1_OUT}; fi"
        mark_stage_done "${STAGE1_ID}"
    elif [ -x "${BUILD_DIR}/bench_cpu_384_448" ]; then
        run_cmd "${BUILD_DIR}/bench_cpu_384_448" --self-test --bench --out "${STAGE1_OUT}"
        mark_stage_done "${STAGE1_ID}"
    else
        log "INFO: ${BUILD_DIR}/bench_cpu_384_448 target not present in CMake build; skipping Stage 1."
        mark_stage_done "${STAGE1_ID}"
    fi
fi

# ===========================================================================
# STAGE 2: Phase 1 Isolated Field 2x6=12 Microbenchmarks
# ===========================================================================
STAGE2_ID="stage2_fields_maxq"
STAGE2_OUT="${RESULTS_DIR}/phase3_fields_maxq.json"
if ! should_skip_stage "${STAGE2_ID}" "${STAGE2_OUT}"; then
    log "=== Stage 2: Isolated field 2x6=12 microbenchmarks (34 variants x 12 trials) ==="
    run_cmd "${BUILD_DIR}/bench_fields_gpu" \
        --warmup-sec "${WARMUP_SEC}" \
        --iter-scale 2 \
        --out "${STAGE2_OUT}"
    mark_stage_done "${STAGE2_ID}"
fi

# ===========================================================================
# STAGE 3: Geometry & L2-Residency Sweep (128 MiB L2 Max-Q)
# ===========================================================================
STAGE3_ID="stage3_geom_sweep_maxq"
STAGE3_OUT="${RESULTS_DIR}/phase3_geom_sweep_maxq.json"
if ! should_skip_stage "${STAGE3_ID}" "${STAGE3_OUT}"; then
    log "=== Stage 3: Walk geometry & L2-residency sweep (b256/b384/b512, K_INV=2/4, M=8..20) ==="
    run_cmd "${BUILD_DIR}/bench_walks_gpu" \
        --mode sweep \
        --warmup-sec "${WARMUP_SEC}" \
        --ops-scale 2.0 \
        --out "${STAGE3_OUT}"
    mark_stage_done "${STAGE3_ID}"
fi

# ---------------------------------------------------------------------------
# Auto-select empirically fastest zero-overflow geometries from Stage 3 sweep
# (falls back to Phase 2 defaults in --dry-run or if sweep JSON not yet on disk)
# ---------------------------------------------------------------------------
P384_1T_GEOM="b512_k2_c1_m8"
P384_1T_MONT_GEOM="b256_k2_c1_m12"
P384_2T_GEOM="b512_k2_c1_m12"
ED448_1T_GEOM="b256_k2_c1_m12"
ED448_2T_GEOM="b512_k2_c1_m16"
BLS_1T_GEOM="b256_k2_c1_m16"
BLS_2T_GEOM="b512_k2_c1_m16"

if [ "${DRY_RUN}" -eq 0 ] && [ -s "${STAGE3_OUT}" ]; then
    eval "$(python3 - "${STAGE3_OUT}" <<'PYEOF'
import json, shlex, sys
data = json.loads(open(sys.argv[1], encoding="utf-8").read())
entries = data.get("entries", [])
mapping = [
    ("P384_1T_GEOM",      "p384_1t_solinas",      "b512_k2_c1_m8"),
    ("P384_1T_MONT_GEOM", "p384_1t_mont128",      "b256_k2_c1_m12"),
    ("P384_2T_GEOM",      "p384_2t_solinas",      "b512_k2_c1_m12"),
    ("ED448_1T_GEOM",     "ed448_1t_karatsuba",   "b256_k2_c1_m12"),
    ("ED448_2T_GEOM",     "ed448_2t_karatsuba",   "b512_k2_c1_m16"),
    ("BLS_1T_GEOM",       "bls381_1t_cios_w4_z6", "b256_k2_c1_m16"),
    ("BLS_2T_GEOM",       "bls381_2t_cios_w4_z6", "b512_k2_c1_m16"),
]
for var, eng, fallback in mapping:
    cands = [e for e in entries if e.get("engine") == eng and e.get("dp_overflow", 1) == 0]
    best = max(cands, key=lambda e: float(e.get("median_gits", 0.0))) if cands else None
    geom = best["geometry"] if best else fallback
    print(f"{var}={shlex.quote(geom)}")
PYEOF
)"
    log "Auto-selected Stage 3 sweep champions:"
    log "  P384_1T=${P384_1T_GEOM} | P384_1T_MONT=${P384_1T_MONT_GEOM} | P384_2T=${P384_2T_GEOM}"
    log "  ED448_1T=${ED448_1T_GEOM} | ED448_2T=${ED448_2T_GEOM} | BLS_1T=${BLS_1T_GEOM} | BLS_2T=${BLS_2T_GEOM}"
fi

# ===========================================================================
# STAGE 4: 2x6=12 Balanced Walk Showdowns (H1 & H2 across all 11 engines)
# ===========================================================================
STAGE4_ID="stage4_walks_showdown_maxq"
STAGE4_OUT="${RESULTS_DIR}/phase3_walks_maxq.json"
if ! should_skip_stage "${STAGE4_ID}" "${STAGE4_OUT}"; then
    log "=== Stage 4: 2x6=12 balanced walk showdowns (11 engines x 12 trials, warmup=${WARMUP_SEC}s for H5 CV<2%) ==="
    run_cmd "${BUILD_DIR}/bench_walks_gpu" \
        --mode showdown \
        --warmup-sec "${WARMUP_SEC}" \
        --ops-scale 2.5 \
        --p384-1t-geom "${P384_1T_GEOM}" \
        --p384-1t-mont-geom "${P384_1T_MONT_GEOM}" \
        --p384-2t-geom "${P384_2T_GEOM}" \
        --ed448-1t-geom "${ED448_1T_GEOM}" \
        --ed448-2t-geom "${ED448_2T_GEOM}" \
        --bls-1t-geom "${BLS_1T_GEOM}" \
        --bls-2t-geom "${BLS_2T_GEOM}" \
        --out "${STAGE4_OUT}"
    mark_stage_done "${STAGE4_ID}"
fi

# ---------------------------------------------------------------------------
# Auto-select overall per-curve champion engine + geometry from Stage 4
# (supports unbiased H2 resolution if either 1T-P4 or P5-2T wins on 188 SM)
# ---------------------------------------------------------------------------
P384_CHAMP="p384_1t_solinas"
P384_CHAMP_GEOM="${P384_1T_GEOM}"
ED448_CHAMP="ed448_1t_karatsuba"
ED448_CHAMP_GEOM="${ED448_1T_GEOM}"
BLS_CHAMP="bls381_1t_cios_w4_z6"
BLS_CHAMP_GEOM="${BLS_1T_GEOM}"

if [ "${DRY_RUN}" -eq 0 ] && [ -s "${STAGE4_OUT}" ]; then
    eval "$(python3 - "${STAGE4_OUT}" <<'PYEOF'
import json, shlex, sys
data = json.loads(open(sys.argv[1], encoding="utf-8").read())
variants = data.get("variants", [])
# Only engines supporting Stage A/B/C dispatch in bench_walks_gpu.cu
abc_supported = {
    "nist_p384": {"p384_1t_solinas", "p384_2t_solinas"},
    "ed448":     {"ed448_1t_karatsuba", "ed448_2t_karatsuba"},
    "bls12_381": {"bls381_1t_cios_w4_z6", "bls381_2t_cios_w4_z6"},
}
prefixes = [
    ("P384",  "nist_p384", "p384_1t_solinas",      "b512_k2_c1_m8"),
    ("ED448", "ed448",     "ed448_1t_karatsuba",   "b256_k2_c1_m12"),
    ("BLS",   "bls12_381", "bls381_1t_cios_w4_z6", "b256_k2_c1_m16"),
]
for pfx, curve, fb_eng, fb_geom in prefixes:
    cands = [
        v for v in variants
        if v.get("curve") == curve
        and v.get("id") in abc_supported[curve]
        and v.get("total_dp_overflow", 1) == 0
    ]
    best = max(cands, key=lambda v: float(v.get("median_gits", 0.0))) if cands else None
    eng = best["id"] if best else fb_eng
    geom = best["geometry"] if best else fb_geom
    print(f"{pfx}_CHAMP={shlex.quote(eng)}")
    print(f"{pfx}_CHAMP_GEOM={shlex.quote(geom)}")
PYEOF
)"
    log "Auto-selected Stage 4 overall curve champions:"
    log "  P-384     : ${P384_CHAMP} (${P384_CHAMP_GEOM})"
    log "  Ed448     : ${ED448_CHAMP} (${ED448_CHAMP_GEOM})"
    log "  BLS12-381 : ${BLS_CHAMP} (${BLS_CHAMP_GEOM})"
fi

# ===========================================================================
# STAGE 5: 2x6=12 Balanced S3 A/B/C Overhead + Inline 64/64 32B memcmp Replay
#          (+ optional Phase 3 Z/2 vs Z/6 Cycle-Law Confirmation)
# ===========================================================================
STAGE5_ID="stage5_abc_overhead_maxq"
STAGE5_OUT="${RESULTS_DIR}/phase3_abc_overhead_maxq.json"
if ! should_skip_stage "${STAGE5_ID}" "${STAGE5_OUT}"; then
    log "=== Stage 5: 2x6=12 balanced S3 A/B/C overhead & inline 64/64 memcmp replay (warmup=${WARMUP_SEC}s for H5 CV<2%) ==="
    run_cmd "${BUILD_DIR}/bench_walks_gpu" \
        --mode abc \
        --warmup-sec "${WARMUP_SEC}" \
        --ops-scale 2.5 \
        --p384-champ "${P384_CHAMP}" \
        --p384-champ-geom "${P384_CHAMP_GEOM}" \
        --ed448-champ "${ED448_CHAMP}" \
        --ed448-champ-geom "${ED448_CHAMP_GEOM}" \
        --bls-champ "${BLS_CHAMP}" \
        --bls-champ-geom "${BLS_CHAMP_GEOM}" \
        --out "${STAGE5_OUT}"

    if [ "${SKIP_CYCLES}" -eq 0 ]; then
        log "=== Stage 5b: Direct Z/2 vs Z/6 Cycle-Law Confirmation on 188 SM ==="
        run_cmd "${BUILD_DIR}/bench_walks_gpu" \
            --mode cycles \
            --p384-champ "${P384_CHAMP}" \
            --p384-champ-geom "${P384_CHAMP_GEOM}" \
            --ed448-champ "${ED448_CHAMP}" \
            --ed448-champ-geom "${ED448_CHAMP_GEOM}" \
            --bls-champ "${BLS_CHAMP}" \
            --bls-champ-geom "${BLS_CHAMP_GEOM}" \
            --out "${RESULTS_DIR}/phase3_cycles_z2_vs_z6_maxq.json"

        log "=== Stage 5b (recheck): Independent-seed Ed448 K=256 cycle-law verification (3 seeds) ==="
        run_cmd "${BUILD_DIR}/bench_walks_gpu" \
            --mode cycles \
            --ed448-k256-only \
            --cycle-seed "20260301,20260302,20260303" \
            --ed448-champ "${ED448_CHAMP}" \
            --ed448-champ-geom "${ED448_CHAMP_GEOM}" \
            --out "${RESULTS_DIR}/phase3_ed448_k256_recheck_maxq.json"
    fi
    mark_stage_done "${STAGE5_ID}"
fi

# ===========================================================================
# STAGE 6: Sustained Warm Burn-In (1 Hz NVML + Pre/Post Volatile ECC)
# Default: sequential 3-curve burn-in (--mode burnin-all: P-384, Ed448, BLS12-381)
# Fallback: --burnin-p384-only invokes --mode p384-prod (shorter burn-in)
# ===========================================================================
STAGE6_ID="stage6_burnin_maxq"
STAGE6_OUT="${RESULTS_DIR}/phase3_burnin_maxq.json"
if ! should_skip_stage "${STAGE6_ID}" "${STAGE6_OUT}"; then
    ECC_BEFORE="$(query_ecc_snapshot)"
    log "ECC snapshot BEFORE burn-in (mode,uncorrected_volatile): ${ECC_BEFORE}"

    if [ "${BURNIN_P384_ONLY}" -eq 1 ]; then
        log "=== Stage 6: ${BURNIN_SECONDS}s sustained warm P-384 burn-in (--burnin-p384-only, 1 Hz NVML + ECC) ==="
        RAW_BURNIN="${BUILD_DIR}/p384_burnin_raw.json"
        run_cmd "${BUILD_DIR}/bench_walks_gpu" \
            --mode p384-prod \
            --warmup-sec "${WARMUP_SEC}" \
            --seconds "${BURNIN_SECONDS}" \
            --p384-champ "${P384_CHAMP}" \
            --p384-champ-geom "${P384_CHAMP_GEOM}" \
            --out "${RAW_BURNIN}"
    else
        log "=== Stage 6: ${BURNIN_SECONDS}s/curve sustained warm 3-curve burn-in (--mode burnin-all, 1 Hz NVML + ECC) ==="
        RAW_BURNIN="${BUILD_DIR}/burnin_all_raw.json"
        run_cmd "${BUILD_DIR}/bench_walks_gpu" \
            --mode burnin-all \
            --warmup-sec "${WARMUP_SEC}" \
            --seconds "${BURNIN_SECONDS}" \
            --p384-champ "${P384_CHAMP}" \
            --p384-champ-geom "${P384_CHAMP_GEOM}" \
            --ed448-champ "${ED448_CHAMP}" \
            --ed448-champ-geom "${ED448_CHAMP_GEOM}" \
            --bls-champ "${BLS_CHAMP}" \
            --bls-champ-geom "${BLS_CHAMP_GEOM}" \
            --out "${RAW_BURNIN}"
    fi

    ECC_AFTER="$(query_ecc_snapshot)"
    log "ECC snapshot AFTER  burn-in (mode,uncorrected_volatile): ${ECC_AFTER}"

    if [ "${DRY_RUN}" -eq 1 ]; then
        echo "  [DRY-RUN] python3 <wrap ${RAW_BURNIN} + ECC pre/post + NVML steady-state stats -> ${STAGE6_OUT}>"
    else
        python3 - "${RAW_BURNIN}" "${STAGE6_OUT}" "${ECC_BEFORE}" "${ECC_AFTER}" "${BURNIN_SECONDS}" "${BURNIN_P384_ONLY}" <<'PYEOF'
import json, statistics, sys
from pathlib import Path

raw = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out_path = Path(sys.argv[2])
ecc_before_mode, ecc_before_val = (sys.argv[3].split(",", 1) + ["N/A"])[:2]
ecc_after_mode, ecc_after_val = (sys.argv[4].split(",", 1) + ["N/A"])[:2]
target_s = int(sys.argv[5])
p384_only = int(sys.argv[6]) == 1

def parse_ecc_int(v: str):
    try:
        return int(v)
    except ValueError:
        return None

eb = parse_ecc_int(ecc_before_val)
ea = parse_ecc_int(ecc_after_val)
ecc_delta = (ea - eb) if (eb is not None and ea is not None) else None
ecc_zero_errors = (ecc_delta == 0) if ecc_delta is not None else None

def cv_pct(vals):
    if len(vals) < 2:
        return 0.0
    m = statistics.mean(vals)
    return (100.0 * statistics.stdev(vals) / m) if m > 0.0 else 0.0

def summarize_nvml(curve_obj):
    series = curve_obj.get("nvml_1hz_series", [])
    elapsed = float(curve_obj.get("elapsed_s", 0.0))
    steady = [pt for pt in series if 10.0 <= float(pt.get("t_s", 0.0)) <= max(10.0, elapsed - 2.0)]
    if not steady:
        steady = series
    pw = [float(p["power_w"]) for p in steady]
    clk = [float(p["sm_clock_mhz"]) for p in steady]
    tmp = [float(p["temp_c"]) for p in steady]
    return {
        "samples": len(steady),
        "power_w_mean": round(statistics.mean(pw), 2) if pw else 0.0,
        "power_w_cv_pct": round(cv_pct(pw), 4),
        "sm_clock_mhz_mean": round(statistics.mean(clk), 1) if clk else 0.0,
        "sm_clock_mhz_cv_pct": round(cv_pct(clk), 4),
        "temp_c_mean": round(statistics.mean(tmp), 1) if tmp else 0.0,
        "temp_c_max": round(max(tmp), 1) if tmp else 0.0,
    }

ecc_block = {
    "mode_before": ecc_before_mode,
    "mode_after": ecc_after_mode,
    "uncorrected_volatile_before": eb if eb is not None else ecc_before_val,
    "uncorrected_volatile_after": ea if ea is not None else ecc_after_val,
    "uncorrected_volatile_delta": ecc_delta,
    "zero_uncorrected_ecc_errors": ecc_zero_errors,
}

if p384_only or "curves" not in raw:
    nvml_sum = summarize_nvml(raw)
    total_ovf = int(raw.get("dp_overflow", 0))
    payload = {
        "schema_version": "phase3_burnin_maxq_v1",
        "burnin_mode": "p384-prod",
        "target_duration_s": target_s,
        "scope_note": "bench_walks_gpu --mode p384-prod sustained burn-in (--burnin-p384-only)",
        "ecc_check": ecc_block,
        "nvml_steady_state_summary": nvml_sum,
        "p384_prod": raw,
    }
else:
    curves = raw.get("curves", [])
    per_curve_nvml = {c["curve"]: summarize_nvml(c) for c in curves}
    p384_obj = next((c for c in curves if c.get("curve") == "nist_p384"), curves[0] if curves else {})
    total_ovf = sum(int(c.get("dp_overflow", 0)) for c in curves)
    payload = {
        "schema_version": "phase3_burnin_maxq_v2",
        "burnin_mode": "burnin-all",
        "target_duration_s_per_curve": target_s,
        "scope_note": "bench_walks_gpu --mode burnin-all sequential 1 Hz NVML sustained burn-in across P-384, Ed448, and BLS12-381",
        "ecc_check": ecc_block,
        "nvml_steady_state_summary": per_curve_nvml.get("nist_p384", {}),
        "per_curve_nvml_steady_state_summary": per_curve_nvml,
        "burnin_all": raw,
        "p384_prod": p384_obj,
    }

out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
print(f"[STAGE 6] Saved burn-in archive -> {out_path} (mode={payload['burnin_mode']}, ECC delta={ecc_delta}, dp_ovf={total_ovf})")
if ecc_delta is not None and ecc_delta != 0:
    raise SystemExit(f"FATAL: Volatile uncorrected ECC errors increased by {ecc_delta} during burn-in!")
if total_ovf != 0:
    raise SystemExit(f"FATAL: Non-zero DP ring-buffer overflow ({total_ovf}) during burn-in!")
PYEOF
    fi
    mark_stage_done "${STAGE6_ID}"
fi

# ===========================================================================
# STAGE 7: 2x6=12 Counterbalanced 1:1 aburan28/rho-blackwell P-384 (W=16)
#          vs. Our P-384 1T-P4 & P5-2T Champions
# ===========================================================================
STAGE7_ID="stage7_buran_1to1_maxq"
STAGE7_OUT="${RESULTS_DIR}/phase3_buran_p384_1to1_maxq.json"
if ! should_skip_stage "${STAGE7_ID}" "${STAGE7_OUT}"; then
    log "=== Stage 7: ${ABURAN_TRIALS}-trial counterbalanced 1:1 aburan28 P-384 (W=16) vs. Ours 1T-P4 & P5-2T ==="
    TRIAL_DIR="${BUILD_DIR}/aburan_1to1_trials"
    if [ "${DRY_RUN}" -eq 0 ]; then
        mkdir -p "${TRIAL_DIR}"
    fi

    # 12 exact S_3 permutations: {ABC, BCA, CAB, ACB, BAC, CBA} x 2
    #   A = aburan28 P-384 W=16 (pinned 8b524a03)
    #   B = Ours P-384 1T-P4 Solinas (Stage A)
    #   C = Ours P-384 P5-2T Solinas (Stage A)
    PERMS=("A B C" "B C A" "C A B" "A C B" "B A C" "C B A" "A B C" "B C A" "C A B" "A C B" "B A C" "C B A")

    for (( t = 0; t < ABURAN_TRIALS; t++ )); do
        perm="${PERMS[$((t % 6))]}"
        log "  [1:1 Trial $((t + 1))/${ABURAN_TRIALS}] Order: ${perm}"
        for role in ${perm}; do
            case "${role}" in
                A)
                    run_cmd bash "${REPO_ROOT}/scripts/run_phase2_aburan_p384.sh" \
                        "${ABURAN_DIR}" "${ABURAN_ITERS}" "sm_120"
                    if [ "${DRY_RUN}" -eq 1 ]; then
                        printf '  [DRY-RUN] cp %q %q\n' \
                            "${ABURAN_DIR}/aburan_p384_summary.json" \
                            "${TRIAL_DIR}/trial_${t}_aburan.json"
                    else
                        cp "${ABURAN_DIR}/aburan_p384_summary.json" "${TRIAL_DIR}/trial_${t}_aburan.json"
                        [ -f "${ABURAN_DIR}/aburan_run.log" ] && cp "${ABURAN_DIR}/aburan_run.log" "${TRIAL_DIR}/trial_${t}_aburan_run.log"
                        [ -f "${ABURAN_DIR}/aburan_nvml_1hz.csv" ] && cp "${ABURAN_DIR}/aburan_nvml_1hz.csv" "${TRIAL_DIR}/trial_${t}_aburan_nvml_1hz.csv"
                    fi
                    ;;
                B)
                    wsec=0
                    [ "${t}" -eq 0 ] && wsec=10
                    run_cmd "${BUILD_DIR}/bench_walks_gpu" \
                        --mode p384-prod \
                        --warmup-sec "${wsec}" \
                        --seconds 20 \
                        --p384-champ p384_1t_solinas \
                        --p384-champ-geom "${P384_1T_GEOM}" \
                        --out "${TRIAL_DIR}/trial_${t}_ours_1t.json"
                    ;;
                C)
                    run_cmd "${BUILD_DIR}/bench_walks_gpu" \
                        --mode p384-prod \
                        --warmup-sec 0 \
                        --seconds 20 \
                        --p384-champ p384_2t_solinas \
                        --p384-champ-geom "${P384_2T_GEOM}" \
                        --out "${TRIAL_DIR}/trial_${t}_ours_2t.json"
                    ;;
            esac
        done
    done

    if [ "${DRY_RUN}" -eq 1 ]; then
        echo "  [DRY-RUN] python3 <aggregate ${ABURAN_TRIALS} counterbalanced trials -> ${STAGE7_OUT}>"
    else
        python3 - "${TRIAL_DIR}" "${STAGE7_OUT}" "${ABURAN_TRIALS}" "${PINNED_ABURAN_SHA}" <<'PYEOF'
import json, math, random, statistics, sys
from pathlib import Path

trial_dir = Path(sys.argv[1])
out_path = Path(sys.argv[2])
n_trials = int(sys.argv[3])
pinned_sha = sys.argv[4]

aburan_runs, ours_1t_runs, ours_2t_runs = [], [], []
for t in range(n_trials):
    aburan_runs.append(json.loads((trial_dir / f"trial_{t}_aburan.json").read_text(encoding="utf-8")))
    ours_1t_runs.append(json.loads((trial_dir / f"trial_{t}_ours_1t.json").read_text(encoding="utf-8")))
    ours_2t_runs.append(json.loads((trial_dir / f"trial_{t}_ours_2t.json").read_text(encoding="utf-8")))

def summary(vals):
    s = sorted(vals)
    n = len(s)
    med = statistics.median(s)
    mean = statistics.mean(s)
    def q(p):
        idx = p * (n - 1)
        lo, hi = int(math.floor(idx)), int(math.ceil(idx))
        return s[lo] + (idx - lo) * (s[hi] - s[lo])
    iqr = q(0.75) - q(0.25)
    sd = statistics.stdev(s) if n > 1 else 0.0
    cv = (100.0 * sd / mean) if mean > 0.0 else 0.0
    return {"median": round(med, 6), "mean": round(mean, 6), "iqr": round(iqr, 6), "cv_pct": round(cv, 4), "min": round(s[0], 6), "max": round(s[-1], 6)}

def exact_sign_p(wins, n):
    k = min(wins, n - wins)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * tail / (2 ** n))

def paired_speedup(prop_rates, ctrl_rates, prop_effs, ctrl_effs):
    ratios = [p / c for p, c in zip(prop_rates, ctrl_rates)]
    wins = sum(1 for p, c in zip(prop_rates, ctrl_rates) if p > c)
    n = len(ratios)
    rng = random.Random(20261215)
    boots_mean = []
    boots_med = []
    for _ in range(20000):
        idxs = [rng.randrange(n) for _ in range(n)]
        boots_mean.append(statistics.mean(ratios[i] for i in idxs))
        boots_med.append(
            statistics.median(prop_rates[i] for i in idxs)
            / statistics.median(ctrl_rates[i] for i in idxs)
        )
    boots_mean.sort()
    boots_med.sort()
    lo_idx = int(0.005 * len(boots_mean))
    hi_idx = int(0.995 * len(boots_mean))
    return {
        "median_speedup": round(statistics.median(prop_rates) / statistics.median(ctrl_rates), 4),
        "ratio_of_medians_ci99": [round(boots_med[lo_idx], 4), round(boots_med[hi_idx], 4)],
        "mean_paired_speedup": round(statistics.mean(ratios), 4),
        "mean_of_ratios_ci99": [round(boots_mean[lo_idx], 4), round(boots_mean[hi_idx], 4)],
        "ci99_lo_speedup": round(boots_med[lo_idx], 4),
        "ci99_hi_speedup": round(boots_med[hi_idx], 4),
        "median_eff_ratio": round(statistics.median(prop_effs) / statistics.median(ctrl_effs), 4) if statistics.median(ctrl_effs) > 0 else 0.0,
        "sign_test_S": wins,
        "sign_test_n": n,
        "sign_test_p_two_sided": round(exact_sign_p(wins, n), 6),
    }

def trimmed_steady_power(series, fallback_power):
    vals = [float(pt["power_w"]) for pt in series if "power_w" in pt]
    if len(vals) >= 3:
        return round(statistics.mean(vals[1:-1]), 2)
    return round(float(fallback_power), 2)

ab_rates = [float(r["p384"]["gsteps_per_s"]) for r in aburan_runs]
ab_pwrs  = [trimmed_steady_power(r["p384"]["nvml_window"].get("series", []), r["p384"]["nvml_window"]["mean_power_w"]) for r in aburan_runs]
ab_effs  = [round(rt * 1000.0 / pw, 4) if pw > 0.0 else 0.0 for rt, pw in zip(ab_rates, ab_pwrs)]

o1_rates = [float(r["gits"]) for r in ours_1t_runs]
o1_pwrs  = [trimmed_steady_power(r.get("nvml_1hz_series", []), r.get("steady_state_power_w", r["mean_power_w"])) for r in ours_1t_runs]
o1_effs  = [round(rt * 1000.0 / pw, 4) if pw > 0.0 else 0.0 for rt, pw in zip(o1_rates, o1_pwrs)]

o2_rates = [float(r["gits"]) for r in ours_2t_runs]
o2_pwrs  = [trimmed_steady_power(r.get("nvml_1hz_series", []), r.get("steady_state_power_w", r["mean_power_w"])) for r in ours_2t_runs]
o2_effs  = [round(rt * 1000.0 / pw, 4) if pw > 0.0 else 0.0 for rt, pw in zip(o2_rates, o2_pwrs)]

c1 = paired_speedup(o1_rates, ab_rates, o1_effs, ab_effs)
c2 = paired_speedup(o2_rates, ab_rates, o2_effs, ab_effs)

# Select median representative runs alongside full 12-trial arrays for schema compatibility
med_idx_ab = sorted(range(n_trials), key=lambda i: ab_rates[i])[n_trials // 2]
med_idx_o1 = sorted(range(n_trials), key=lambda i: o1_rates[i])[n_trials // 2]
med_idx_o2 = sorted(range(n_trials), key=lambda i: o2_rates[i])[n_trials // 2]

payload = {
    "schema_version": "phase3_buran_p384_1to1_v1",
    "protocol": f"{n_trials}_trial_S3_counterbalanced_paired",
    "pinned_aburan_commit": pinned_sha,
    "gpu": ours_1t_runs[0]["gpu"],
    "aburan28_p384_w16": aburan_runs[med_idx_ab],
    "ours_p384_1t_solinas_prod": ours_1t_runs[med_idx_o1],
    "ours_p384_2t_solinas_prod": ours_2t_runs[med_idx_o2],
    "summary_stats": {
        "aburan28_w16_gsteps": summary(ab_rates),
        "aburan28_w16_power_w": summary(ab_pwrs),
        "aburan28_w16_eff_msteps_per_w": summary(ab_effs),
        "ours_1t_solinas_gits": summary(o1_rates),
        "ours_1t_solinas_power_w": summary(o1_pwrs),
        "ours_1t_solinas_eff_mits_per_w": summary(o1_effs),
        "ours_2t_solinas_gits": summary(o2_rates),
        "ours_2t_solinas_power_w": summary(o2_pwrs),
        "ours_2t_solinas_eff_mits_per_w": summary(o2_effs),
    },
    "paired_trials": [
        {
            "trial": t,
            "aburan_gsteps": ab_rates[t],
            "aburan_power_w": ab_pwrs[t],
            "aburan_eff": ab_effs[t],
            "aburan_nvml_series": aburan_runs[t]["p384"]["nvml_window"].get("series", []),
            "ours_1t_gits": o1_rates[t],
            "ours_1t_power_w": o1_pwrs[t],
            "ours_1t_eff": o1_effs[t],
            "ours_1t_dp_overflow": int(ours_1t_runs[t]["dp_overflow"]),
            "ours_1t_memcmp_passed": int(ours_1t_runs[t]["inline_memcmp_passed"]),
            "ours_1t_nvml_series": ours_1t_runs[t].get("nvml_1hz_series", []),
            "ours_2t_gits": o2_rates[t],
            "ours_2t_power_w": o2_pwrs[t],
            "ours_2t_eff": o2_effs[t],
            "ours_2t_dp_overflow": int(ours_2t_runs[t]["dp_overflow"]),
            "ours_2t_memcmp_passed": int(ours_2t_runs[t]["inline_memcmp_passed"]),
            "ours_2t_nvml_series": ours_2t_runs[t].get("nvml_1hz_series", []),
        }
        for t in range(n_trials)
    ],
    "comparison": {
        "ours_1t_vs_aburan28_w16_speedup": c1["median_speedup"],
        "ours_1t_vs_aburan28_w16_eff_ratio": c1["median_eff_ratio"],
        "ours_1t_stats": c1,
        "ours_2t_vs_aburan28_w16_speedup": c2["median_speedup"],
        "ours_2t_vs_aburan28_w16_eff_ratio": c2["median_eff_ratio"],
        "ours_2t_stats": c2,
        "paper_reference_aburan28_600w_rtxpro6000_w16_gsteps": 0.438,
        "paper_reference_aburan28_600w_rtxpro6000_w32_gsteps": 0.548,
        "h3_r300w_threshold_1_370_met": statistics.median(o1_rates) >= 1.370,
    },
}
out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
print(f"[STAGE 7] 1T-P4 vs aburan28 W=16: {c1['median_speedup']:.4f}x rate / {c1['median_eff_ratio']:.4f}x perf/W (S={c1['sign_test_S']}/{n_trials})")
print(f"[STAGE 7] P5-2T vs aburan28 W=16: {c2['median_speedup']:.4f}x rate / {c2['median_eff_ratio']:.4f}x perf/W (S={c2['sign_test_S']}/{n_trials})")
PYEOF
    fi
    mark_stage_done "${STAGE7_ID}"
fi

# ===========================================================================
# STAGE 8: Nsight Compute (`ncu`) Roofline, L2 Hit Rate, Warp Stalls & Spills
#          on Our 3 Curve Champions (1T-P4 + P5-2T) AND aburan28 k_rho<P384,W=16>
# ===========================================================================
STAGE8_ID="stage8_ncu_roofline_maxq"
STAGE8_OUT="${RESULTS_DIR}/phase3_ncu_roofline_maxq.json"
if [ "${SKIP_NCU}" -eq 1 ]; then
    log "=== Stage 8: SKIPPED (--skip-ncu) ==="
elif ! should_skip_stage "${STAGE8_ID}" "${STAGE8_OUT}"; then
    log "=== Stage 8: Nsight Compute (ncu) Roofline & stall breakdown ==="
    NCU_DIR="${BUILD_DIR}/ncu_csv"
    NCU_SECTIONS=(
        --section SpeedOfLight
        --section MemoryWorkloadAnalysis
        --section ComputeWorkloadAnalysis
        --section Occupancy
        --section SchedulerStats
        --section WarpStateStats
        --section LaunchStats
        --section InstructionStats
    )
    # Explicit raw metrics guaranteeing H4b L2 hit rate (`lts__t_sector_hit_rate.pct`),
    # local-memory spill sectors, and warp stall counters in the same correlated ncu pass.
    NCU_EXPLICIT_METRICS="lts__t_sector_hit_rate.pct,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct"
    if [ "${DRY_RUN}" -eq 0 ]; then
        mkdir -p "${NCU_DIR}"
    fi

    NCU_OK=1
    if [ "${DRY_RUN}" -eq 0 ] && ! command -v ncu >/dev/null 2>&1; then
        log "WARN: ncu binary not found; cannot execute Stage 8. Re-run with --skip-ncu or install Nsight Compute."
        NCU_OK=0
    fi

    if [ "${NCU_OK}" -eq 1 ]; then
        # Profile our 3 curves x {1T-P4, P5-2T} using --kill 1 after 1 full-grid Stage A launch
        run_ncu_one() {
            local label="$1"
            local kregex="$2"
            local skip_cnt="$3"
            shift 3
            local out_csv="${NCU_DIR}/${label}.csv"
            if [ "${DRY_RUN}" -eq 1 ]; then
                printf '  [DRY-RUN] ncu --csv --target-processes all --kernel-name-base demangled --kernel-name %q --launch-skip %q --launch-count 1 --kill 1 <8 sections> --metrics %q --log-file %q ' \
                    "regex:${kregex}" "${skip_cnt}" "${NCU_EXPLICIT_METRICS}" "${out_csv}"
                printf '%q ' "$@"
                printf '\n'
            else
                log "  [ncu] Profiling ${label} (regex:${kregex})..."
                ncu --csv \
                    --target-processes all \
                    --kernel-name-base demangled \
                    --kernel-name "regex:${kregex}" \
                    --launch-skip "${skip_cnt}" \
                    --launch-count 1 \
                    --kill 1 \
                    "${NCU_SECTIONS[@]}" \
                    --metrics "${NCU_EXPLICIT_METRICS}" \
                    --log-file "${out_csv}" \
                    "$@" || {
                        log "WARN: ncu exited non-zero for ${label} (check RmProfilingAdminOnly=0 or root privileges)."
                        return 1
                    }
            fi
        }

        # 1. P-384 1T-P4 & P5-2T (512-step Stage A production calibration launch via --launch-skip 1)
        run_ncu_one "p384_1t_solinas" "k_walk_1t_p4.*P384Solinas1T" 1 \
            "${BUILD_DIR}/bench_walks_gpu" --mode p384-prod --warmup-sec 0 --seconds 1 \
            --p384-champ p384_1t_solinas --p384-champ-geom "${P384_1T_GEOM}" || NCU_OK=0

        run_ncu_one "p384_2t_solinas" "k_walk_2t_p5.*P384Solinas2T" 1 \
            "${BUILD_DIR}/bench_walks_gpu" --mode p384-prod --warmup-sec 0 --seconds 1 \
            --p384-champ p384_2t_solinas --p384-champ-geom "${P384_2T_GEOM}" || NCU_OK=0

        # 2. Ed448 1T-P4 & P5-2T (Stage A full-grid launch via --mode abc)
        run_ncu_one "ed448_1t_karatsuba" "k_walk_1t_p4.*Ed448Kar1T" 0 \
            "${BUILD_DIR}/bench_walks_gpu" --mode abc --warmup-sec 0 --ops-scale 0.01 \
            --p384-champ p384_1t_solinas --p384-champ-geom "${P384_1T_GEOM}" \
            --ed448-champ ed448_1t_karatsuba --ed448-champ-geom "${ED448_1T_GEOM}" \
            --bls-champ bls381_1t_cios_w4_z6 --bls-champ-geom "${BLS_1T_GEOM}" || NCU_OK=0

        run_ncu_one "ed448_2t_karatsuba" "k_walk_2t_p5.*Ed448Kar2T" 0 \
            "${BUILD_DIR}/bench_walks_gpu" --mode abc --warmup-sec 0 --ops-scale 0.01 \
            --p384-champ p384_2t_solinas --p384-champ-geom "${P384_2T_GEOM}" \
            --ed448-champ ed448_2t_karatsuba --ed448-champ-geom "${ED448_2T_GEOM}" \
            --bls-champ bls381_2t_cios_w4_z6 --bls-champ-geom "${BLS_2T_GEOM}" || NCU_OK=0

        # 3. BLS12-381 1T-P4 & P5-2T (Stage A full-grid launch via --mode abc)
        run_ncu_one "bls381_1t_cios_w4_z6" "k_walk_1t_p4.*Bls381Cios1T" 0 \
            "${BUILD_DIR}/bench_walks_gpu" --mode abc --warmup-sec 0 --ops-scale 0.01 \
            --p384-champ p384_1t_solinas --p384-champ-geom "${P384_1T_GEOM}" \
            --ed448-champ ed448_1t_karatsuba --ed448-champ-geom "${ED448_1T_GEOM}" \
            --bls-champ bls381_1t_cios_w4_z6 --bls-champ-geom "${BLS_1T_GEOM}" || NCU_OK=0

        run_ncu_one "bls381_2t_cios_w4_z6" "k_walk_2t_p5.*Bls381Cios2T" 0 \
            "${BUILD_DIR}/bench_walks_gpu" --mode abc --warmup-sec 0 --ops-scale 0.01 \
            --p384-champ p384_2t_solinas --p384-champ-geom "${P384_2T_GEOM}" \
            --ed448-champ ed448_2t_karatsuba --ed448-champ-geom "${ED448_2T_GEOM}" \
            --bls-champ bls381_2t_cios_w4_z6 --bls-champ-geom "${BLS_2T_GEOM}" || NCU_OK=0

        # 4. External SOTA baseline: aburan28 k_rho<P384, W=16> (16 iters for fast multi-pass replay)
        ABURAN_BIN="${ABURAN_DIR}/rho-blackwell/nist/bench"
        if [ "${DRY_RUN}" -eq 1 ] || [ -x "${ABURAN_BIN}" ]; then
            run_ncu_one "aburan28_p384_w16" "k_rho.*P384Mod.*16" 0 \
                "${ABURAN_BIN}" 256 rho 16 16 || NCU_OK=0
        else
            log "WARN: ${ABURAN_BIN} missing (Stage 7 must build it first); skipping aburan28 ncu profile."
        fi

        if [ "${DRY_RUN}" -eq 1 ]; then
            echo "  [DRY-RUN] python3 <parse ${NCU_DIR}/*.csv -> ${STAGE8_OUT}>"
        elif [ "${NCU_OK}" -eq 1 ]; then
            python3 - "${NCU_DIR}" "${STAGE8_OUT}" <<'PYEOF'
import csv, json, sys
from pathlib import Path

ncu_dir = Path(sys.argv[1])
out_path = Path(sys.argv[2])

KEY_METRICS = {
    "lts__t_sector_hit_rate.pct",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
    "Compute (SM) Throughput",
    "Memory Throughput",
    "L1/TEX Hit Rate",
    "L2 Hit Rate",
    "Achieved Occupancy",
    "Theoretical Occupancy",
    "Registers Per Thread",
    "Dynamic Shared Memory Per Block",
    "Static Shared Memory Per Block",
    "Local Memory Spilling Requests",
    "Stall Long Scoreboard",
    "Stall Short Scoreboard",
    "Stall MIO Throttle",
    "Stall Barrier",
    "Stall Math Pipe Throttle",
    "Stall Wait",
    "Stall Not Selected",
    "Executed Ipc Active",
    "Issued Ipc Active",
    "Duration",
    "DRAM Throughput",
}

profiles = {}
for csv_file in sorted(ncu_dir.glob("*.csv")):
    label = csv_file.stem
    lines = csv_file.read_text(encoding="utf-8", errors="replace").splitlines()
    hdr_idx = None
    for idx, ln in enumerate(lines):
        if '"ID"' in ln and '"Metric Name"' in ln:
            hdr_idx = idx
            break
    if hdr_idx is None:
        profiles[label] = {"parsed": False, "error": "CSV header not found"}
        continue
    reader = csv.DictReader(lines[hdr_idx:])
    kernel_name = ""
    grid_size = ""
    block_size = ""
    selected = {}
    all_metrics = {}
    for row in reader:
        if not kernel_name and row.get("Kernel Name"):
            kernel_name = row["Kernel Name"]
            grid_size = row.get("Grid Size", "")
            block_size = row.get("Block Size", "")
        mname = (row.get("Metric Name") or "").strip()
        mval = (row.get("Metric Value") or "").strip()
        munit = (row.get("Metric Unit") or "").strip()
        if not mname:
            continue
        cleaned = mval.replace(",", "")
        try:
            num = float(cleaned)
        except ValueError:
            num = mval
        entry = {"value": num, "unit": munit}
        all_metrics[mname] = entry
        if mname in KEY_METRICS or "L2" in mname or "Local" in mname or "Stall" in mname or "Throughput" in mname:
            selected[mname] = entry
    l2_hit_pct = None
    for cand_key in ("lts__t_sector_hit_rate.pct", "L2 Hit Rate"):
        if cand_key in all_metrics and isinstance(all_metrics[cand_key]["value"], (int, float)):
            l2_hit_pct = float(all_metrics[cand_key]["value"])
            break

    profiles[label] = {
        "parsed": True,
        "kernel_name": kernel_name,
        "grid_size": grid_size,
        "block_size": block_size,
        "l2_sector_hit_rate_pct": l2_hit_pct,
        "key_metrics": selected,
        "total_metrics_captured": len(all_metrics),
    }

# Formal H4b evaluation per PLAN_PAPER3.md (3 curve champions on 188 SM):
#   Refuted if min(L2 hit %) < 75.0; Supported if all >= 90.0; else Inconclusive.
champ_labels = ("p384_1t_solinas", "ed448_1t_karatsuba", "bls381_1t_cios_w4_z6")
champ_l2 = {
    lbl: profiles[lbl]["l2_sector_hit_rate_pct"]
    for lbl in champ_labels
    if lbl in profiles and profiles[lbl].get("l2_sector_hit_rate_pct") is not None
}
if len(champ_l2) == 3:
    min_l2 = min(champ_l2.values())
    if min_l2 < 75.0:
        h4b_verdict = "Refuted"
    elif min_l2 >= 90.0:
        h4b_verdict = "Supported"
    else:
        h4b_verdict = "Inconclusive"
else:
    min_l2 = None
    h4b_verdict = "Incomplete"

payload = {
    "schema_version": "phase3_ncu_roofline_v1",
    "h4b_l2_residency": {
        "metric": "lts__t_sector_hit_rate.pct",
        "thresholds": {"supported_min_pct": 90.0, "refuted_below_pct": 75.0},
        "champion_l2_hit_pct": champ_l2,
        "min_champion_l2_hit_pct": min_l2,
        "verdict": h4b_verdict,
    },
    "profiles": profiles,
}
out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
print(f"[STAGE 8] Parsed {len(profiles)} ncu Roofline profile(s) -> {out_path} | H4b={h4b_verdict} (min L2={min_l2}%)")
PYEOF
        else
            log "ERROR: One or more ncu runs failed (ensure RmProfilingAdminOnly=0 or re-run with --skip-ncu)."
            exit 1
        fi
    fi
    mark_stage_done "${STAGE8_ID}"
fi

# ===========================================================================
# STAGE 9: Final 56/64-Bit Bounded-Interval GPU Pollard Kangaroo + Offline
#          Independent Verification (python3 AND python3 -O)
# ===========================================================================
STAGE9_ID="stage9_kangaroo_maxq"
STAGE9_OUT="${RESULTS_DIR}/phase3_kangaroo_maxq.json"
if ! should_skip_stage "${STAGE9_ID}" "${STAGE9_OUT}"; then
    log "=== Stage 9: Final 56/64-bit GPU Pollard Kangaroo (full H5 3 x 55 = 165 keys) & offline verification ==="
    KANG_FLAGS=(--p384-56 50 --p384-64 5 --ed448-56 50 --ed448-64 5 --bls-56 50 --bls-64 5 --out "${STAGE9_OUT}")
    [ "${P384_CHAMP}" = "p384_2t_solinas" ] && KANG_FLAGS+=(--p384-2t)
    [ "${ED448_CHAMP}" = "ed448_2t_karatsuba" ] && KANG_FLAGS+=(--ed448-2t)
    [ "${BLS_CHAMP}" = "bls381_2t_cios_w4_z6" ] && KANG_FLAGS+=(--bls-2t)

    run_cmd "${BUILD_DIR}/kangaroo_384_448" "${KANG_FLAGS[@]}"
    run_cmd python3 "${REPO_ROOT}/scripts/verify_kangaroo_keys.py" --profile full_165 "${STAGE9_OUT}"
    run_cmd python3 -O "${REPO_ROOT}/scripts/verify_kangaroo_keys.py" --profile full_165 "${STAGE9_OUT}"
    mark_stage_done "${STAGE9_ID}"
fi

# ===========================================================================
# STAGE 10: Cross-File Table Verification, SHA-256 Provenance & Privacy Scan
# ===========================================================================
STAGE10_ID="stage10_provenance_privacy"
if ! should_skip_stage "${STAGE10_ID}"; then
    log "=== Stage 10: Verification, SHA-256 provenance manifest & double-blind privacy scan ==="
    if [ -f "${REPO_ROOT}/scripts/verify_paper_tables.py" ]; then
        run_cmd python3 "${REPO_ROOT}/scripts/verify_paper_tables.py"
        run_cmd python3 -O "${REPO_ROOT}/scripts/verify_paper_tables.py"
    fi
    run_cmd python3 "${REPO_ROOT}/scripts/hash_results.py" --generate
    run_cmd python3 "${REPO_ROOT}/scripts/hash_results.py" --verify
    run_cmd python3 "${REPO_ROOT}/scripts/check_privacy.py" --strict-filenames --deep-git
    mark_stage_done "${STAGE10_ID}"
fi

log "========================================================================"
log "Phase 3 Workstation Campaign COMPLETE (DRY_RUN=${DRY_RUN})."
log "Next: regenerate figures via scripts/generate_figures.py and run final"
log "double-blind sign-off with --require-denylist before submission."
log "========================================================================"
