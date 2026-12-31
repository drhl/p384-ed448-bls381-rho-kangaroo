# `p384-ed448-subwarp-rho`

**Breaking the 384/448-Bit Register Wall on NVIDIA Blackwell (`sm_120`)**

> **Interactive Attack Explainer & Live 384/448-Bit Verifier (GitHub Pages):** [https://drhl.github.io/p384-ed448-bls381-rho-kangaroo/](https://drhl.github.io/p384-ed448-bls381-rho-kangaroo/) (`docs/index.html` — bilingual EN/PL, dark/light theme, live `BigInt` Theorems 1–2 / GLV / real-curve Pollard Kangaroo solver, Proposition 1 4-cycle simulator, Nsight Compute Roofline & calibrated security calculator).

Standalone research and artifact repository for L2-resident (`1T-P4`) and sub-warp cooperative (`P5-2T`) Pollard $\rho$ / Kangaroo ECDLP engines on high-security prime-field curves (**NIST P-384**, **Ed448 Goldilocks**, and **BLS12-381 $\mathbb{G}_1$**) targeting NVIDIA Blackwell (`sm_120`, GB202) alongside Ampere (`sm_86`) and Ada (`sm_89`).

## Target Curves & Final Dual-Blackwell Status (**Release `v1.0-tifs` / Submission-Ready — Gate 0.1–4 GO**)

> **Complete Verified Evidence (Phases 0–4 + additive adversarial-review validations complete; `0` `\evPending` slots remaining; `private_refs = 0`):**
> - **Formal Mathematics & Certificates (`[V]`):** `352,346/352,346` limb-level checks (`scripts/verify_curves_384_448.py`), **`11/11` formal primality proofs (`0` MR-50)** — `8/8` curve primes (`6` Atkin–Morain ECPP + BLS $N+1$ + Pratt $N-1$) and `3/3` CM factor ECPP proofs — verified by zero-dependency pure-Python `scripts/verify_primality_certs.py` (`77,262/77,262` PASS under `python` & `python -O`), unconditionally proving square-free CM discriminants (`386`-bit P-384, `448`-bit Ed448, `-3` BLS12-381), plus exhaustive free-module Proposition 1 & AP jump-table verification (`scripts/verify_prop1_4cycles.py`, `133/133` PASS), zero-parameter $15/T$ cycle-censoring & prospective $T=3{,}008$ overlap/changed-row verification (`scripts/verify_cycle_censoring.py`, **`211/211` PASS**), reproducible C++20 free-module escape-kick re-entry simulation & offline verifier (`src/cpu_baseline/sim_escape_kick.cpp`, `results/phase3_escape_kick_sim.json`, `scripts/verify_escape_kick_reentry.py`, **`423/423` PASS**), and third-party verification (`scripts/verify_independent_thirdparty.py --require-holdout`, **`883/883` PASS** under `-O`: external OpenSSL for all `60/60` P-384 `SECP384R1` keys, `10` RFC 8032 clamped `Ed448PrivateKey` keys, and `11/11` `openssl prime`; GNU `bc` for `303` field identities/products; and a separate minimal Python verifier for `60/60` unclamped Ed448 and `60/60` BLS12-381 $\mathbb{G}_1$ keys + GLV checks).
> - **Dual-Blackwell GPU Verification & SOTA 1:1 (`[M]`/`[V]`):** `5,400,000` canonical GPU field checks (`0` mismatches, `102/102` zero-spill `sm_86/89/120` builds), `11/11` bit-exact walk engines, `462` multi-arch walk/Kangaroo `ptxas`/SASS pairs (`0` warnings), **`330/330` offline-verified dual-GPU calibration Kangaroo solves** (`165` unique keys solved independently on each GPU: `165/165` on 82-SM Laptop + `165/165` in **`5.54 min`** on 188-SM Max-Q) **+ `15/15` disjoint 64-bit holdout solves** on 188-SM Max-Q (`seed_offset=100000`, `0` overlap, `177.9 s`, means `7.06/7.52/21.01 s` [`+74.1%/+0.2%/+7.0%` vs. Stage-A model `4.05/7.50/19.64 s` from `n=5` variance], pooled $c_{\mathrm{walk}} = 0.953$ vs. $1.000$ theory, `dp_overflow = 0`), **`196.0B` executed (`151.97B` unique, excluding `44.06B` deterministically replicated across 5 $T\ge 3{,}008$ rows)** dual-GPU empirical $\mathbb{Z}/2$ vs. $\mathbb{Z}/6$ 4-cycle ratios **`9.0656×`** (82-SM), **`9.0151×`** (188-SM), & **`9.0487×` raw / `9.0211×` corr.** (188-SM prospective $T=3{,}008$, `78.80B` executed / `34.74B` lengthened, passing BLS12-381 $p=0.2956$ full / $0.3176$ lengthened & Ed448 $p=0.3067$ / $0.2212$, while post-hoc escape-kick re-entry simulation matches P-384 $K=64$ $+0.83\%$ [$p=0.0092/0.0034$]; `len2=len3=ovf=0`), fixed-common-geometry (`b384_k4_c1_m16`) 188-SM P-384 control confirming pure Solinas beats Mont128 by **`+7.86%`** and CIOS by **`+79.03%`** (`12/12`; moving Solinas to `b512_k2_m12` yields a direct **`+6.70%`** gain), **`5.363×`** (82-SM, `5.416×` perf/W) & **`6.297×`** (188-SM Max-Q, 99% CI `[6.268×, 6.337×]`, **`6.297×` steady-state perf/W**, **`2.135 G it/s`**, **`7.12 M/s/W`** at locked `299.99 W`, **`3.90×`** above `aburan28` `600 W` `W=32` at half TDP) same-GPU 1:1 P-384 speedup over pinned `aburan28/rho-blackwell@8b524a03`, **`1.594 trillion`** sustained 300 s/curve 3-curve burn-in ops with **`0` volatile uncorrected ECC errors**, and complete Nsight Compute (`ncu`) Roofline telemetry (`0` local sectors and `34.40%–61.44%` SM throughput across all 6 of our kernels [`42.35%–61.44%` on `1T-P4`] vs. **`1.436B`** local sectors / `8.08%` SM throughput on `aburan28`; `74×–112×` Short Scoreboard stalls explaining `H2`; **`99.78%`** L2 hit rate on `< 128 MiB` `P5-2T` vs. `78.0%–81.2%` on deeper-batched `1T-P4`; all 48 Stage 7/8 raw evidence files + 4 prospective/control/holdout raw logs archived in `results/raw_logs_stage78_maxq/` and `results/raw_logs_prospective_maxq/`).
> - **Dual-CPU Symmetric Baselines (`-mbmi2 -madx -fopenmp`, `[M]`):** `12C/24T` Ryzen AI 9 HX 370 (`19.48 / 15.38 / 11.95 M it/s`) and `24C/48T` AMD Ryzen Threadripper 9960X (`68.27 / 51.15 / 41.57 M it/s` — `31.5× / 35.6× / 25.9×` Max-Q GPU/CPU speedup).
> - **Manuscript & QA (`paper/`):** `main_tifs.pdf` = **`13` pages (`<= 13`)** and `supplemental.pdf` = **`6` pages (`<= 6` IEEE SPS limit, continuous `Tables VII–XV`)** in BOTH double-blind and `CAMERA_READY=1` modes (`main_eprint.pdf` = `19` pp.), **`52/52` `lint_latex.py` PASS**, `0` errors, `0` overfull `> 1.0 pt`, `44` BibTeX entries (`43` cited per build via conditional `anon2026p256`/`glet2026p256`), `0` `\evPending`, **`3,739/3,739` `verify_paper_tables.py --check-tex` PASS**!

### Dual-GPU (`82 SM 33 W` vs. `188 SM 300 W`) & Dual-CPU (`24T` vs. `48T`) Headline Summary `[M]`

| Curve (`Stage A` Champion) | Prime & CM Proof (`[V]`) | `82 SM 33 W` Laptop (`G it/s` / `M/s/W`) | `188 SM 300 W` Max-Q (`G it/s` / `M/s/W` / `CV%`) | `188/82` Scaling | `24T` HX 370 CPU (`M it/s`) | `48T` TR 9960X CPU (`M it/s`) | Max-Q vs. `48T` CPU |
|---|---|---:|---:|---:|---:|---:|---:|
| **NIST P-384** (`p384_1t_solinas`) ★ | $p_{384}$ ECPP / $386\text{ b}$ $D_{\mathrm{CM}}$ ($\mathbb{Z}/2$) | `0.1417` / `4.31` | **`2.1499`** / **`7.18`** (`1.17%`) | **`15.17×`** | `19.48` | `68.27` | **`31.5×`** |
| **Ed448 Goldilocks** (`ed448_1t_karatsuba`) ★ | $p_{448}$ BLS $N+1$ / $448\text{ b}$ $D_{\mathrm{CM}}$ ($\mathbb{Z}/2$) | `0.1091` / `3.32` | **`1.8218`** / **`6.07`** (`0.44%`) | **`16.70×`** | `15.38` | `51.15` | **`35.6×`** |
| **BLS12-381 $\mathbb{G}_1$** (`bls381_1t_cios_w4_z6`) ★ | $p_{381}$ ECPP / $D_{\mathrm{CM}}=-3$ ($\mathbb{Z}/6$ GLV) | `0.0735` / `2.23` | **`1.0748`** / **`3.58`** (`1.02%`) | **`14.62×`** | `11.95` | `41.57` | **`25.9×`** |
| *SOTA 1:1 Control: `aburan28` P-384 (`W=16`)* | `8b524a03` (`2,592/2,576 B` stk, `1.436B` `ncu` loc.) | `0.0250` / `0.76` | `0.3390` / `1.13` (`0.52%`) | `13.56×` | — | — | Ours: **`6.297×`** (`6.297×` steady perf/W) |

### Final Formal Dual-GPU Hypothesis Verdicts (`H1`–`H5`, `results/phase3_hypothesis_verdicts.json`)

| ID | Pre-Specified Hypothesis | Final Dual-GPU Verdict | Key Evidence (`82 SM` + `188 SM`) |
|---|---|---|---|
| **`H1`** | Field arithmetic (`H1a` P-384 `128-128-128`; `H1b` Ed448 Karatsuba) | **`Refuted`** *(Composite)* | `H1a` vs. Solinas **Refuted** (`-15.90%`/`-13.58%`; branchless FIPS 186-5 Solinas wins `+18.91%`/`+15.72%`, and `+7.86%` at fixed `b384_k4_c1_m16`, `+87.7%`/`+93.4%` vs. CIOS); `H1a` vs. CIOS & `H1b` `1T` Karatsuba **Supported** (`+14.81%`/`+19.05%` walk, avoiding `24 B` `b384` spill); `H1b` `2T` **Inconclusive** (`+6.74%`/`+6.67%`). |
| **`H2`** | Sub-warp `P5-2T` vs. `1T-P4` register wall | **`Refuted`** *(Throughput)* | Static `<= 127` regs & `0 B` spills **PASS 100%** (`0` `ncu` local sectors, `99.78%` P-384 L2 hit), but `ncu` proves `74×–112×` higher `Stall Short Scoreboard` from `1,396–2,642` `__shfl_xor_sync` ops alongside `2×` thread cost & barrier stalls; `1T-P4` wins `12/12` on both GPUs (`-15.5%` to `-40.2%`). |
| **`H3`** | Same-GPU 1:1 P-384 speedup vs. `aburan28` (`s_min >= 3.0x`, `r_300W >= 1.370 G/s`) | **`Supported`** | **`5.363×`** (82-SM) & **`6.297×`** (`99% CI [6.268×, 6.337×]`, `6.297×` steady-state perf/W, **`2.135 G it/s`**, `7.12 M/s/W`, `S=12/12`) on 188-SM Max-Q (**`3.90×`** vs. `600 W` `W=32` at half TDP; `0` vs. `1.436B` `ncu` local sectors). |
| **`H4`** | Finite-$K$ $\mathbb{Z}/2/\mathbb{Z}/6$ 4-cycle ratio (`H4a`) & `ncu` L2 hit rate (`H4b`) | **`Inconclusive`** *(Composite)* | **`H4a` Supported** (`9.0656×` / `9.0151×`, and `9.0487×` raw / `9.0211×` corr. at $T=3{,}008$ across `196.0B` executed / `151.97B` unique ops); **`H4b` Inconclusive** (`78.0%–81.2%` on streaming `1T-P4` trading `+11.6%–+14.3%` speed over `1,792 GB/s` GDDR7; `< 128 MiB` `P5-2T` proves **`99.78%`** L2 hit). |
| **`H5`** | End-to-end `3×55=165` Kangaroo, DP `memcmp`, `ovf=0`, `CV < 2%` | **`Inconclusive`** *(Dual-GPU)* | **188-SM Max-Q sub-verdict: `Supported`** (`165/165` cal. in `5.54 min` + `15/15` disjoint 64-bit holdout in `177.9 s`, `1,920/1,920` `memcmp`, `0` overflows, `0` ECC errors across `1.594T` ops, max `CV = 1.23% < 2%`); dual-GPU capped strictly by mobile 33 W OEM boost CV (`3.98%`). |

## Repository Layout

- `CMakeLists.txt` & `Dockerfile` — Multi-arch (`sm_86;sm_89;sm_120`, C++20/CUDA 20, `-Werror`, default `-mbmi2 -madx`) build & clean-room reproducible container.
- `src/field/` — Hand-scheduled `1T` & `P5-2T` CUDA/PTX field engines (`fe_p384.cuh`, `fe_ed448.cuh`, `fe_bls381.cuh`).
- `src/kernels/` — Unified split-SoA `1T-P4` & `P5-2T` Pollard $\rho$ walk kernels, 2-hit Brent + `k_confirm_cycles`, geometry sweep, 12-perm showdown, A/B/C overhead, burn-in, and $\mathbb{Z}/2$ vs. $\mathbb{Z}/6$ cycle-law driver.
- `src/kangaroo/` — End-to-end bounded-interval GPU Kangaroo solver (`kangaroo_384_448.cu`).
- `src/cpu_baseline/` — Bit-exact C++20 CPU references (`fe_384_448_cpu.hpp`, `ec_384_448_cpu.hpp`), `-mbmi2 -madx` multi-thread benchmark (`bench_cpu_384_448.cpp`), and reproducible free-module escape-kick simulator (`sim_escape_kick.cpp`).
- `tests/` — Gate 1 & Gate 2 CPU+GPU verification suites (`test_fields_gpu.cu`, `test_walks_gpu.cu`, both supporting `--cpu-only`).
- `scripts/` — `-O`-immune verifiers & pipelines: `verify_curves_384_448.py`, `prove_primality_ecpp.py`, `verify_primality_certs.py`, `verify_kangaroo_keys.py`, `verify_independent_thirdparty.py`, `security_bounds_model.py`, `verify_prop1_4cycles.py`, `verify_cycle_censoring.py`, `verify_escape_kick_reentry.py`, `populate_phase3_results.py`, `generate_figures.py`, `verify_paper_tables.py`, `hash_results.py`, `check_privacy.py`, `build_public_release.py`, `run_workstation_campaign.sh`.
- `results/` — Complete Phase 0–3 archived deterministic JSON results (`33` JSONs, including prospective $T=3{,}008$ cycles, archived free-module escape-kick simulation `phase3_escape_kick_sim.json`, fixed-common-geometry P-384 control, and 15-key disjoint 64-bit Kangaroo holdout) + raw Stage 7/8 evidence (`results/raw_logs_stage78_maxq/`: 48 files — 36 trial logs, 713 1 Hz NVML rows, build logs, ECC audit, 7 raw `ncu` CSVs) + additive validation logs (`results/raw_logs_prospective_maxq/`: 4 files) + `results/SHA256SUMS` (`85/85` strictly LF).
- `docs/` — `PLAN_PAPER3.md`, `PHASE1_REPORT.md`, `PHASE2_REPORT.md`, `PHASE3_REPORT.md`, `CPU_BASELINE_REPORT.md`, `CERTIFICATES_AND_SECURITY_REPORT.md`, `REPRODUCIBILITY.md`, `MANUSCRIPT_DRAFT_STATUS.md`, `SUBMISSION_PACK_PAPER3.md`.
- `paper/` — IEEE TIFS (`13` pp. main) + Supplemental (`6` pp., `Tables VII–XV`) + ePrint (`19` pp.) submission-ready LaTeX manuscript (`0` `\evPending`), `references.bib` (`44` entries; `43` cited per build), `lint_latex.py`, `Makefile`, and vector PDF/PNG figures (`paper/figures/`).

## Quick Verification & Build

### 1. Zero-GPU Python Verification (`-O`-Immune, Read-Only, Win + WSL)

```bash
python3 -O scripts/verify_curves_384_448.py
python3 -O scripts/verify_primality_certs.py
python3 -O scripts/verify_kangaroo_keys.py results/phase2_kangaroo_rtx5090.json results/phase2_kangaroo_rtx5090_ext56.json
python3 -O scripts/verify_kangaroo_keys.py --profile full_165 results/phase3_kangaroo_maxq.json
python3 -O scripts/verify_kangaroo_keys.py --profile holdout64_15 results/phase3_kangaroo_holdout64_maxq.json
python3 -O scripts/verify_independent_thirdparty.py --require-holdout
python3 -O scripts/security_bounds_model.py
python3 -O scripts/verify_prop1_4cycles.py
python3 -O scripts/verify_cycle_censoring.py
python3 -O scripts/verify_escape_kick_reentry.py
python3 -O scripts/verify_paper_tables.py # add --check-tex when paper/ is present
python3 -O scripts/hash_results.py --verify
python3 scripts/check_privacy.py --strict-filenames --deep-git
```

### 2. Multi-Arch CMake/Ninja Build & CTest (`--cpu-only` or Full GPU)

```bash
cmake -S . -B /var/tmp/p384_build -G Ninja -DCMAKE_CUDA_ARCHITECTURES="86;89;120"
cmake --build /var/tmp/p384_build
ctest --test-dir /var/tmp/p384_build --output-on-failure -R "cpu_only|cpu_baseline"
# With a Blackwell / Ampere / Ada GPU:
ctest --test-dir /var/tmp/p384_build --output-on-failure
```

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) and [`docs/SUBMISSION_PACK_PAPER3.md`](docs/SUBMISSION_PACK_PAPER3.md) for full replication, Docker container rebuild, anonymous vs. `CAMERA_READY=1` LaTeX builds, and clean-room public release instructions.

> **Double-blind release sign-off:** running `check_privacy.py` without an external denylist verifies the structural rules (`scope: structural_only (extra_terms=0)`). Pre-submission sign-off requires `--require-denylist --extra-terms-file /path/outside/repo/denylist.txt` (or `P384_PRIVACY_DENYLIST`).

## License

MIT License — see [LICENSE](LICENSE).
