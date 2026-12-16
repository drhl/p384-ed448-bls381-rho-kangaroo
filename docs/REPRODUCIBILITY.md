# Reproducibility & Artifact Evaluation Guide (`p384-ed448-subwarp-rho`)

This document provides self-contained instructions to verify all archived results offline, build all multi-architecture CUDA/C++20 targets, replicate Phase 2 local benchmarks, execute the turnkey Phase 3 workstation campaign, and regenerate all publication figures and verified metrics tables.

---

## 1. Hardware & Software Requirements

- **Primary Target GPU:** NVIDIA Blackwell (`sm_120`, e.g., RTX 5090 Laptop `82 SM / 64 MiB L2` for Phases 1–2 and RTX PRO 6000 Blackwell Max-Q `188 SM / 128 MiB L2 / 300 W / ECC Enabled` for Phase 3).
- **Backward-Compatible GPUs:** Multi-architecture binary fatbins compile cleanly for NVIDIA Ampere (`sm_86`), Ada Lovelace (`sm_89`), and Blackwell (`sm_120`).
- **Host CPU:** x86-64 with BMI2/ADX support (`-mbmi2 -madx` enabled by default via `P384_ENABLE_BMI2_ADX=ON`) and OpenMP.
- **Software Toolchain:**
  - NVIDIA CUDA Toolkit `13.0+` (`nvcc V13.0.88` on 188-SM workstation; `nvcc V13.1.115` on 82-SM laptop) with live NVML (`libnvidia-ml.so.1`)
  - GCC `13.3+` (C++20 / CUDA 20)
  - CMake `>= 3.24` and Ninja (`ninja-build`)
  - Python `>= 3.10` (standard library only for core verifiers; `python3-cryptography` [OpenSSL C-FFI], `openssl` CLI, and GNU `bc` for third-party `verify_independent_thirdparty.py`; `matplotlib` + `numpy` in an out-of-tree venv only for figure regeneration)
  - Optional: NVIDIA Nsight Compute (`ncu`) with `/proc/driver/nvidia/params` setting `RmProfilingAdminOnly: 0` (or root) for Stage 8 Roofline & `H4b` L2 hit-rate profiling.

---

## 2. Quick Offline Verification (CPU-Only, `< 15 s`, No GPU Required)

All offline verifiers contain **zero `assert` statements** (passing identically under `python3` and `python3 -O`), are **strictly read-only by default**, and never mutate `results/SHA256SUMS`:

```bash
# 1. Phase 0 mathematical, limb-reducer, birational-map & primality checks (352,346 checks)
python3 scripts/verify_curves_384_448.py
python3 -O scripts/verify_curves_384_448.py

# 2. Formal ECPP / N+-1 primality & CM discriminant certificate suite (77,262 checks, 11/11 certs)
python3 scripts/verify_primality_certs.py
python3 -O scripts/verify_primality_certs.py

# 3. Independent cryptographic verification of all 330/330 calibration + 15/15 disjoint 64-bit holdout Kangaroo solves ([d]G == Q)
python3 -O scripts/verify_kangaroo_keys.py \
  results/phase2_kangaroo_rtx5090.json \
  results/phase2_kangaroo_rtx5090_ext56.json
python3 -O scripts/verify_kangaroo_keys.py \
  --profile full_165 results/phase3_kangaroo_maxq.json
python3 -O scripts/verify_kangaroo_keys.py \
  --profile holdout64_15 results/phase3_kangaroo_holdout64_maxq.json

# 4. Third-party OpenSSL + GNU bc + minimal Python verification (883/883 checks: OpenSSL SECP384R1/clamped Ed448/primes, GNU bc field ops, minimal Python unclamped Ed448/BLS12-381)
python3 -O scripts/verify_independent_thirdparty.py --require-holdout

# 5. Cryptanalytic security-bounds recomputation & archive match (68/68 checks)
python3 -O scripts/security_bounds_model.py

# 6. Exhaustive Proposition 1 free-module 4-cycle enumeration & AP jump-table trap (133/133 checks)
python3 -O scripts/verify_prop1_4cycles.py

# 7. Zero-parameter continuous-walk 15/T censoring, seed=0 overlap & changed-row T=3,008 cycle verifier
python3 -O scripts/verify_cycle_censoring.py

# 8. Deterministic escape-kick 4-cycle re-entry combinatorial, MC & archived C++20 sim verifier (423/423 checks)
python3 -O scripts/verify_escape_kick_reentry.py

# 9. Cross-file table/figure/ptxas numerical verification across all 33 archived Phase 0-3 JSONs (add --check-tex when paper/ is present)
python3 -O scripts/verify_paper_tables.py

# 10. SHA-256 provenance manifest verification (85/85 PASS: 33 JSONs + 52 raw evidence files [48 Stage 7/8 + 4 prospective/control/holdout], strictly LF)
python3 -O scripts/hash_results.py --verify

# 11. Double-blind privacy scan (structural rules + deep git blob scan)
python3 scripts/check_privacy.py --strict-filenames --deep-git
```

---

## 3. Native Multi-Architecture Build & Full CTest Suite

Keep all build directories **outside the repository** (e.g., `/var/tmp/p384_build`) so the working tree remains spotless:

```bash
cmake -S . -B /var/tmp/p384_build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="86;89;120" \
  -DP384_ENABLE_PTXAS_VERBOSE=ON \
  -DP384_ENABLE_BMI2_ADX=ON \
  -DP384_BUILD_TESTS=ON

cmake --build /var/tmp/p384_build --parallel

# CPU-only unit tests (0 CUDA calls; safe on headless build nodes: 3/3 CPU targets)
ctest --test-dir /var/tmp/p384_build -R "cpu_only|cpu_baseline" --output-on-failure

# Full CPU + GPU CTest suite (7/7 targets, including mandatory 0-DP fail-loud test)
ctest --test-dir /var/tmp/p384_build --output-on-failure
```

Targets built by CMake:
- `test_fields_gpu` (`--cpu-only` and full GPU `5,400,000`-check Gate 1 suite)
- `test_walks_gpu` (`--cpu-only`, full GPU walk/corner-case/`64/64` `std::memcmp` DP replay, and `--test-zero-dp-fail`)
- `bench_fields_gpu` (Phase 1 isolated 34-variant `2 x 6 = 12` field microbenchmarks)
- `bench_walks_gpu` (Phase 2/3 `--mode sweep|showdown|abc|cycles|p384-prod|burnin-all`, plus `--p384-only`, `--cycle-seed`, `--min-cycle-steps`, `--ed448-k256-only`)
- `kangaroo_384_448` (`--quick-self-test` and full `3 x 55 = 165`-key bounded-interval Kangaroo campaign with `--p384-56/64`, `--ed448-56/64`, `--bls-56/64`, and `--seed-offset` for disjoint holdout keys)
- `bench_cpu_384_448` (symmetric `-mbmi2 -madx` OpenMP CPU baseline + `cpu_baseline_selftest`)
- `sim_escape_kick` (reproducible C++20 free-module escape-kick 4-cycle re-entry simulator generating `results/phase3_escape_kick_sim.json`)

---

## 4. Phase 2 Local Replication (RTX 5090 Laptop or Any `sm_120` GPU)

To replicate every archived Phase 1 & Phase 2 benchmark locally (writing temporary outputs to `/var/tmp/repro_phase2` so tracked `results/` stays untouched unless intentionally refreshed):

```bash
mkdir -p /var/tmp/repro_phase2

# Phase 1 isolated field microbenchmarks (34 variants x 12 balanced trials)
/var/tmp/p384_build/bench_fields_gpu \
  --warmup-sec 15 --out /var/tmp/repro_phase2/fields.json

# Phase 2 geometry & L2-residency sweep
/var/tmp/p384_build/bench_walks_gpu \
  --mode sweep --warmup-sec 5 --out /var/tmp/repro_phase2/sweep.json

# Phase 2 2x6=12 balanced H1/H2 walk showdown (11 engines)
/var/tmp/p384_build/bench_walks_gpu \
  --mode showdown --warmup-sec 5 --out /var/tmp/repro_phase2/walks.json

# Phase 2 2x6=12 S_3 A/B/C overhead + inline 64/64 32-byte memcmp DP replay
/var/tmp/p384_build/bench_walks_gpu \
  --mode abc --warmup-sec 5 --out /var/tmp/repro_phase2/abc.json

# Phase 2 direct Z/2 vs Z/6 4-cycle law K-sweep (> 58.49B ops)
/var/tmp/p384_build/bench_walks_gpu \
  --mode cycles --out /var/tmp/repro_phase2/cycles.json

# Phase 2 live 65-key Kangaroo solve + offline verification
/var/tmp/p384_build/kangaroo_384_448 \
  --out /var/tmp/repro_phase2/kangaroo.json
python3 -O scripts/verify_kangaroo_keys.py /var/tmp/repro_phase2/kangaroo.json

# Pinned 1:1 external baseline: aburan28/rho-blackwell@8b524a03 (P-384, W=16)
# Note: on 82-SM 33 W laptops (~315 MHz), aburan28's k_rho_seed for 5.37M walkers takes >20 min/trial.
bash scripts/run_phase2_aburan_p384.sh /var/tmp/aburan_repro 384 sm_120
```

---

## 5. Phase 3 Turnkey Workstation Campaign (`< 4 h` on 188 SM Blackwell Max-Q)

The single turnkey, idempotent, resumable script `scripts/run_workstation_campaign.sh` orchestrates the complete Phase 3 campaign on a `188 SM`, `300 W`, `ECC Enabled` workstation GPU.

### Dry-Run Inspection (Zero GPU / Zero Disk Side Effects)

```bash
bash scripts/run_workstation_campaign.sh --dry-run
```

### Full Execution & Resumability

```bash
# Full run (Stages 0-10, ~2.0-3.5 h total)
bash scripts/run_workstation_campaign.sh --gpu 0

# If interrupted at any stage, resume cleanly from the last completed .done marker:
bash scripts/run_workstation_campaign.sh --gpu 0 --resume

# Skip Stage 8 if Nsight Compute (RmProfilingAdminOnly=0) is unavailable:
bash scripts/run_workstation_campaign.sh --gpu 0 --skip-ncu
```

### CLI Options

| Flag | Default | Description |
|---|---|---|
| `--dry-run` | off | Print every preflight command and stage invocation without executing |
| `--gpu <id>` | `0` | Target GPU index (`CUDA_VISIBLE_DEVICES` and `nvidia-smi -i`) |
| `--build-dir <dir>` | `/var/tmp/p384_phase3_build` | Out-of-tree CMake+Ninja build, logs, and `.markers/*.done` |
| `--aburan-dir <dir>` | `/var/tmp/aburan_p384_phase3` | Out-of-tree clone & build of pinned `aburan28/rho-blackwell@8b524a03` |
| `--warmup-sec <N>` | `30` | Extended thermal warmup before timed stages (tests `H5` `CV < 2%` on `300 W`) |
| `--burnin-seconds <N>` | `300` | Sustained Stage 6 P-384 production burn-in duration |
| `--aburan-iters <N>` | `512` | Iterations per paired `aburan28` P-384 `W=16` trial |
| `--aburan-trials <N>` | `12` | Number of counterbalanced $S_3$ paired 1:1 trials (`2 x 6 = 12`) |
| `--skip-ncu` | off | Skip Stage 8 Nsight Compute Roofline profiling |
| `--skip-cycles` | off | Skip optional Stage 5b cycle-law re-run on `188 SM` |
| `--resume` | off | Skip stages with existing `.done` marker and non-empty output JSON |

### Campaign Stage Map & Outputs

| Stage | Artifact Output (`results/`) | Purpose & Verification |
|---|---|---|
| **Stage 0** | Build in `/var/tmp/p384_phase3_build` | Multi-arch `86;89;120` `-Werror` build, full `ctest`, `verify_curves_384_448.py`, optional `verify_primality_certs.py` |
| **Stage 1** | `phase3_cpu_baseline_workstation.json` | Symmetric `-mbmi2 -madx` OpenMP CPU baseline (`bench_cpu_384_448`, if built) |
| **Stage 2** | `phase3_fields_maxq.json` | 34-variant `2 x 6 = 12` isolated field microbenchmarks (`bench_fields_gpu`) |
| **Stage 3** | `phase3_geom_sweep_maxq.json` | Geometry & `128 MiB` L2-residency sweep (`bench_walks_gpu --mode sweep`) |
| **Stage 4** | `phase3_walks_maxq.json` | `2 x 6 = 12` balanced `H1`/`H2` walk showdowns (auto-selecting Stage 3 champions) |
| **Stage 5** | `phase3_abc_overhead_maxq.json` (+ `phase3_cycles_z2_vs_z6_maxq.json`) | `2 x 6 = 12` $S_3$ A/B/C overhead + `192/192` inline 32 B `memcmp` replay (+ cycle-law check) |
| **Stage 6** | `phase3_burnin_maxq.json` | `300 s` sustained warm P-384 burn-in with 1 Hz NVML and pre/post volatile uncorrected ECC check |
| **Stage 7** | `phase3_buran_p384_1to1_maxq.json` | `2 x 6 = 12` counterbalanced 1:1 `aburan28@8b524a03` (`W=16`) vs. our `1T-P4` & `P5-2T` champions |
| **Stage 8** | `phase3_ncu_roofline_maxq.json` | `ncu` Roofline, warp stalls, spill sectors, and explicit `lts__t_sector_hit_rate.pct` (`H4b` verdict) across 6 engines + `aburan28` |
| **Stage 9** | `phase3_kangaroo_maxq.json` | Final 56/64-bit GPU Pollard Kangaroo solve + offline `verify_kangaroo_keys.py` (`python3` + `-O`) |
| **Stage 10** | `results/SHA256SUMS` | `verify_paper_tables.py` (`python3` + `-O`), `hash_results.py --generate/--verify`, `check_privacy.py` |

> **Pre-Phase-3 Extensions Completed (`src/kernels/bench_walks_gpu.cu` & `src/kangaroo/kangaroo_384_448.cu`):**
> 1. **Stage 6 three-curve burn-in:** `bench_walks_gpu --mode burnin-all` runs sequential sustained Stage-A burn-in with 1 Hz NVML, `64/64` inline `std::memcmp` DP replay, and `dp_overflow == 0` across all three curve champions (with `--burnin-p384-only` fallback to `--mode p384-prod`).
> 2. **Full `3 x 55 = 165`-key `H5` Kangaroo matrix:** `kangaroo_384_448` supports `--p384-56/64`, `--ed448-56/64`, and `--bls-56/64` (`165/165` verified on `82 SM` across `phase2_kangaroo_rtx5090.json` + `phase2_kangaroo_rtx5090_ext56.json`, and full `165`-key `--profile full_165` verification in Stage 9).
> 3. **Independent-seed `Ed448 K=256` cycle recheck:** `bench_walks_gpu --mode cycles --ed448-k256-only --cycle-seed ...` resolved the Phase 2 `seed=0` fluctuation across 3 fresh seeds (`phase2_ed448_k256_recheck_rtx5090.json`, $\chi^2(3) = 1.6325, p = 0.6520$) and is wired into Stage 5b.

---

## 6. Docker Reproducibility

Build the multi-architecture CUDA 13.1 image (runs CPU-only CTest and all offline verifiers during `docker build`, requiring no GPU on the build host):

```bash
docker build -t p384-subwarp-rho:latest .
```

Run the full GPU + offline verification suite on any NVIDIA GPU host with NVIDIA Container Toolkit:

```bash
docker run --rm --gpus all p384-subwarp-rho:latest
```

Run the turnkey Phase 3 workstation campaign inside the container (mounting `results/` to persist outputs):

```bash
docker run --rm --gpus all \
  -v "$PWD/results:/workspace/p384-ed448-subwarp-rho/results" \
  p384-subwarp-rho:latest \
  bash scripts/run_workstation_campaign.sh --gpu 0 --skip-ncu
```

---

## 7. Regenerating Figures & Verifying Manuscript Tables

Install `matplotlib` and `numpy` in an out-of-tree virtual environment (never inside the repository):

```bash
python3 -m venv /var/tmp/p384_plot_venv
/var/tmp/p384_plot_venv/bin/pip install --quiet matplotlib numpy
```

Regenerate all four IEEE two-column vector PDF + 300 DPI PNG figures in `paper/figures/` (automatically incorporating Phase 3 `results/phase3_*_maxq.json` side-by-side when present) and regenerate the canonical verified metrics JSON:

```bash
PYTHONDONTWRITEBYTECODE=1 /var/tmp/p384_plot_venv/bin/python -W error -O scripts/generate_figures.py
PYTHONDONTWRITEBYTECODE=1 python3 -O scripts/verify_paper_tables.py --write-metrics --check-tex
```

---

## 8. Double-Blind Privacy Sign-Off (Gate 5)

Running `scripts/check_privacy.py --strict-filenames --deep-git` without an external denylist checks all 14 structural rules (`scope: structural_only (extra_terms=0)`). For final pre-submission / public release sign-off, supply an external author/institution/host denylist stored **outside the repository**:

```bash
python3 scripts/check_privacy.py \
  --strict-filenames --deep-git --require-denylist \
  --extra-terms-file /path/outside/repo/denylist.txt
```
