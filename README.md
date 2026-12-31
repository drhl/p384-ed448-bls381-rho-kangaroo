# Breaking the 384/448-Bit Register Wall on NVIDIA Blackwell: Verification & Reproducibility Artifact

This repository contains the complete, self-contained CUDA/PTX field and walk engines, bounded-interval Pollard Kangaroo solver, symmetric x86-64 BMI2/ADX CPU baselines, zero-GPU formal primality and cryptographic verification scripts, 85 SHA-256-locked archived experimental logs (including raw Nsight Compute CSVs and NVML telemetry), reproducible Docker environment, and interactive HTML/JS explainer (`docs/`) accompanying the manuscript:

> **Breaking the 384/448-Bit Register Wall on NVIDIA Blackwell: Sub-Warp Cooperative Arithmetic and Pollard $\rho$/Kangaroo for NIST P-384, Ed448 Goldilocks, and BLS12-381 $\mathbb{G}_1$**

**Authors:** Michał Glet (Military University of Technology, Warsaw, Poland; ORCID: [0000-0002-0618-9655](https://orcid.org/0000-0002-0618-9655)), Kamil Kaczyński (Military University of Technology, Warsaw, Poland; ORCID: [0000-0002-8540-5538](https://orcid.org/0000-0002-8540-5538))  
**Repository:** <https://github.com/drhl/p384-ed448-bls381-rho-kangaroo>  
**Interactive Attack Visualizer (GitHub Pages):** <https://drhl.github.io/p384-ed448-bls381-rho-kangaroo/>

Full-key classical security of all three standardized curves (**NIST P-384**, **Ed448 Goldilocks**, and **BLS12-381** $\mathbb{G}_1$) remains intact; practical Pollard Kangaroo key recovery applies strictly under severe contiguous partial-key leakage.

---

## Repository Layout

```text
.
├── CMakeLists.txt                        # Multi-arch C++20/CUDA 20 build (sm_86, sm_89, sm_120, -Werror, BMI2/ADX)
├── Dockerfile                            # Clean-room reproducible CPU/GPU build & verification container
├── RELEASE_MANIFEST.json                 # Release metadata (v1.0-tifs)
├── LICENSE                               # MIT License
├── .github/workflows/pages.yml           # GitHub Pages deployment workflow for docs/
├── src/
│   ├── field/                            # Hand-scheduled 1T & P5-2T PTX field engines (fe_p384/fe_ed448/fe_bls381.cuh)
│   ├── kernels/                          # Split-SoA 1T-P4 & P5-2T Pollard rho walks, 2-hit Brent, DP flush, benchmarks
│   ├── kangaroo/                         # End-to-end bounded-interval GPU Kangaroo solver (kangaroo_384_448.cu)
│   └── cpu_baseline/                     # Bit-exact C++20 CPU references, BMI2/ADX benchmark, escape-kick simulator
├── tests/                                # Gate 1 & Gate 2 CPU+GPU verification suites (support --cpu-only)
├── scripts/                              # Zero-GPU -O-immune Python verifiers, ECPP/BLS/Pratt checkers & campaign runners
│   ├── hash_results.py                   # SHA-256 manifest verifier (85/85 archived result & raw log files)
│   ├── verify_curves_384_448.py          # 352,346 limb-level field, birational map, and GLV invariant checks
│   ├── verify_primality_certs.py         # 77,262 checks across 11/11 formal ECPP/BLS/Pratt primality & CM proofs
│   ├── verify_prop1_4cycles.py           # 133/133 exact free-module Proposition 1 & AP jump-table trap verification
│   ├── verify_cycle_censoring.py         # 211/211 zero-parameter 15/T censoring & prospective T=3,008 audit
│   ├── verify_escape_kick_reentry.py     # 423/423 escape-kick re-entry combinatorics & C++20 simulation audit
│   ├── verify_kangaroo_keys.py           # Offline [d]G = Q verification of all 345/345 GPU Kangaroo solves
│   ├── verify_independent_thirdparty.py  # 883/883 OpenSSL 3.0 + GNU bc + minimal Python cross-checks
│   ├── security_bounds_model.py          # Calibrated full-ECDLP & partial-key-leakage cost model
│   ├── verify_paper_tables.py            # Automated JSON-to-table cross-check (2,599 assertions)
│   └── check_privacy.py                  # Structural & deep-git hygiene scanner (private_refs = 0)
├── results/                              # 33 deterministic JSON archives, 52 raw NCU/NVML/trial logs & SHA256SUMS (85/85)
└── docs/                                 # Bilingual (EN/PL) GitHub Pages visualizer (index.html) & phase reports
```

Detailed per-phase technical notes and reproduction protocols live in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md), [`docs/PLAN_PAPER3.md`](docs/PLAN_PAPER3.md), [`docs/PHASE3_REPORT.md`](docs/PHASE3_REPORT.md), and [`docs/CERTIFICATES_AND_SECURITY_REPORT.md`](docs/CERTIFICATES_AND_SECURITY_REPORT.md).

---

## Quick Verification (Any Laptop CPU, `< 30` Seconds)

All core Python verifiers use the Python 3 standard library only, contain zero `assert` statements (100% immune to `python3 -O`), and run read-only without a GPU (`openssl` and GNU `bc` are optional for `verify_independent_thirdparty.py`):

```bash
python3 -O scripts/hash_results.py --verify
python3 -O scripts/verify_curves_384_448.py
python3 -O scripts/verify_primality_certs.py
python3 -O scripts/verify_prop1_4cycles.py
python3 -O scripts/verify_cycle_censoring.py
python3 -O scripts/verify_escape_kick_reentry.py
python3 -O scripts/verify_kangaroo_keys.py results/phase2_kangaroo_rtx5090.json results/phase2_kangaroo_rtx5090_ext56.json
python3 -O scripts/verify_kangaroo_keys.py --profile full_165 results/phase3_kangaroo_maxq.json
python3 -O scripts/verify_kangaroo_keys.py --profile holdout64_15 results/phase3_kangaroo_holdout64_maxq.json
python3 -O scripts/security_bounds_model.py
python3 -O scripts/verify_paper_tables.py
python3 scripts/check_privacy.py --strict-filenames --deep-git
# Optional third-party OpenSSL 3.0 + GNU bc audit (883/883 checks on Linux/WSL):
python3 -O scripts/verify_independent_thirdparty.py --require-holdout
```

The zero-GPU suite executes six independent verification pillars (exiting with status `0` only if every check passes):
1. **Release Manifest & Hygiene (`hash_results.py`, `check_privacy.py`):** Verifies all `85/85` SHA-256 checksums across `results/SHA256SUMS` (33 JSON datasets + 48 Stage 7/8 raw NCU/NVML/trial logs + 4 prospective/control/holdout logs) and confirms `private_refs = 0`.
2. **Prime-Field Arithmetic, Birational Map & GLV (`verify_curves_384_448.py`):** Runs `352,346/352,346` limb-level checks covering Theorem 1 (P-384 radix-$2^{128}$ Montgomery `-p^{-1} ≡ 1 + 2^32 + 2^64 mod 2^128`), Theorem 2 (borrow-free Ed448 Golden-Ratio Karatsuba and zero-square-root Weierstrass map $\psi$), and BLS12-381 $\mathbb{G}_1$ $\mathbb{Z}/6$ GLV invariants.
3. **Formal Primality & CM Discriminants (`verify_primality_certs.py`):** Independently checks `77,262/77,262` steps across `11/11` formal certificates (`6` Atkin–Morain ECPP + deterministic BLS $N+1$ for $p_{448}$ + Pratt $N-1$ for $r_{255}$ + `3` CM factor ECPP proofs), unconditionally proving square-free CM discriminants and automorphism orders ($\mathbb{Z}/2$, $\mathbb{Z}/2$, $\mathbb{Z}/6$).
4. **Quotient-Walk 4-Cycle Law & AP Trap (`verify_prop1_4cycles.py`, `verify_cycle_censoring.py`, `verify_escape_kick_reentry.py`):** Exhaustively verifies Proposition 1 (`133/133` PASS) and the $\Theta(1/K)$ arithmetic-progression jump-table trap, audits the `15/T` censoring model and `196.0B`-step dual-GPU sweeps (`211/211` PASS; pooled ratios `9.0656x` / `9.0151x` / `9.0487x`), and validates the C++20 escape-kick re-entry simulation (`423/423` PASS).
5. **Live Kangaroo Key Recoveries & Third-Party Audit (`verify_kangaroo_keys.py`, `verify_independent_thirdparty.py`):** Independently confirms `[d]G = Q` across all `330/330` dual-GPU calibration solves (`165` unique keys solved on each GPU) plus `15/15` disjoint 64-bit holdout solves (`345/345` total; `883/883` checks via OpenSSL 3.0, GNU `bc`, and minimal textbook Python).
6. **Table & Security-Model Integrity (`security_bounds_model.py`, `verify_paper_tables.py`):** Recomputes all full-ECDLP and partial-key-leakage operational bounds and verifies `2,599/2,599` JSON-to-table assertions across all archived experiments.

---

## Headline Experimental Results & Formal Hypothesis Verdicts (H1–H5)

### Dual-Blackwell GPU (`82 SM 33 W` vs. `188 SM 300 W`) & Dual-CPU (`24T` vs. `48T`) Summary

| Curve (`Stage A` Champion) | Prime & CM Proof | `82 SM 33 W` Laptop (`G it/s` / `M/s/W`) | `188 SM 300 W` Max-Q (`G it/s` / `M/s/W` / `CV%`) | `188/82` Scaling | `24T` HX 370 CPU (`M it/s`) | `48T` TR 9960X CPU (`M it/s`) | Max-Q vs. `48T` CPU |
|---|---|---:|---:|---:|---:|---:|---:|
| **NIST P-384** (`p384_1t_solinas`) ★ | $p_{384}$ ECPP / $386\text{ b}$ $D_{\mathrm{CM}}$ ($\mathbb{Z}/2$) | `0.1417` / `4.31` | **`2.1499`** / **`7.18`** (`1.17%`) | **`15.17x`** | `19.48` | `68.27` | **`31.5x`** |
| **Ed448 Goldilocks** (`ed448_1t_karatsuba`) ★ | $p_{448}$ BLS $N+1$ / $448\text{ b}$ $D_{\mathrm{CM}}$ ($\mathbb{Z}/2$) | `0.1091` / `3.32` | **`1.8218`** / **`6.07`** (`0.44%`) | **`16.70x`** | `15.38` | `51.15` | **`35.6x`** |
| **BLS12-381 $\mathbb{G}_1$** (`bls381_1t_cios_w4_z6`) ★ | $p_{381}$ ECPP / $D_{\mathrm{CM}}=-3$ ($\mathbb{Z}/6$ GLV) | `0.0735` / `2.23` | **`1.0748`** / **`3.58`** (`1.02%`) | **`14.62x`** | `11.95` | `41.57` | **`25.9x`** |
| *Same-GPU 1:1 Control: `aburan28` P-384 (`W=16`)* | `8b524a03` (`2,576 B` stack, `1.436B` `ncu` loc.) | `0.0250` / `0.76` | `0.3390` / `1.13` (`0.52%`) | `13.56x` | — | — | Ours: **`6.297x`** (`6.297x` perf/W) |

### Formal Dual-GPU Hypothesis Verdicts (`results/phase3_hypothesis_verdicts.json`)

| ID | Pre-Specified Hypothesis | Final Dual-GPU Verdict | Key Evidence (`82 SM` + `188 SM`) |
|---|---|---|---|
| **`H1`** | Field arithmetic (`H1a` P-384 `Mont128`; `H1b` Ed448 Karatsuba) | **Refuted** *(Composite)* | Branchless FIPS 186-5 Solinas beats `Mont128` on P-384 (`+18.91%`/`+15.72%`; `+7.86%` at fixed `b384_k4_c1_m16`; `+87.7%`/`+93.4%` vs. CIOS); `1T` Ed448 Karatsuba beats `Mont224` (`+14.81%`/`+19.05%`) without `24 B` spill. |
| **`H2`** | Sub-warp `P5-2T` vs. `1T-P4` register wall | **Refuted** *(Throughput)* | `P5-2T` achieves `<= 127` regs, `0` local sectors, and `99.78%` P-384 L2 hit, yet `1,396–2,642` `__shfl_xor_sync` ops inflate `Stall Short Scoreboard` by `74x–112x`; `1T-P4` wins `12/12` on both GPUs (`-15.5%` to `-40.2%`). |
| **`H3`** | Same-GPU 1:1 P-384 speedup vs. `aburan28` (`>= 3.0x`) | **Supported** | **`6.297x`** on 188-SM Max-Q (`99% CI [6.268x, 6.337x]`, `2.135 G it/s`, `6.297x` steady-state perf/W at locked `299.99 W`; `3.90x` vs. `600 W` `W=32` ref.) and **`5.363x`** on 82-SM Laptop (`0` vs. `1.436B` local sectors). |
| **`H4`** | Finite-$K$ $\mathbb{Z}/2/\mathbb{Z}/6$ 4-cycle ratio (`H4a`) & L2 hit (`H4b`) | **Inconclusive** *(Composite)* | **`H4a` Supported** (`9.0656x` / `9.0151x` / `9.0487x` raw across `196.0B` executed / `151.97B` non-repeated steps); **`H4b` Inconclusive** (`78.0%–81.2%` on GDDR7-streaming `1T-P4`, which gains `+11.6%–+14.3%` over strict `<128 MiB` L2). |
| **`H5`** | End-to-end `165` Kangaroo, DP `memcmp`, `ovf=0`, `CV < 2%` | **Inconclusive** *(Dual-GPU)* | **188-SM Max-Q: Supported** (`165/165` cal. in `5.54 min` + `15/15` disjoint 64-bit holdout in `177.9 s`, `1,920/1,920` `memcmp`, `0` overflows, `0` ECC errors across `1.594T` ops, max `CV = 1.23%`); mobile 33 W OEM boost reaches `3.98%` CV. |

---

## Interactive Attack Visualizer

Launch the live bilingual (EN/PL, Dark/Light) interactive visualizer and live 384/448-bit `BigInt` cryptographic verifier directly in your browser via GitHub Pages:

- **Live URL:** <https://drhl.github.io/p384-ed448-bls381-rho-kangaroo/>
- **Offline local copy:** open [`docs/index.html`](docs/index.html) directly in any browser (100% self-contained, zero external dependencies).

The visualizer includes a 6-step interactive anatomy of the 255-register Blackwell wall and `1T-P4` vs. `P5-2T` limb allocation, live `BigInt` verifiers for Theorems 1–2, BLS12-381 GLV, and archived 64-bit Max-Q holdout keys (`[d]G = Q`), a live Proposition 1 deferred-escape 4-cycle and AP jump-table trap simulator, a live real-curve Pollard Kangaroo key-recovery engine with Montgomery batch inversion, Nsight Compute Roofline charts, and an interactive partial-key-leakage security calculator.

---

## Building and Running Native C++/CUDA Engines & Docker

### 1. Multi-Arch CMake/Ninja Build & CTest (`--cpu-only` or Full GPU)

```bash
cmake -S . -B /var/tmp/p384_build -G Ninja -DCMAKE_CUDA_ARCHITECTURES="86;89;120"
cmake --build /var/tmp/p384_build
# CPU-only verification without a GPU:
ctest --test-dir /var/tmp/p384_build --output-on-failure -R "cpu_only|cpu_baseline"
# Full Gate 1 + Gate 2 suite on Ampere / Ada / Blackwell GPUs:
ctest --test-dir /var/tmp/p384_build --output-on-failure
```

### 2. Docker (Clean-Room Reproducible Container)

```bash
docker build -t p384-ed448-bls381-rho-kangaroo .
docker run --rm --gpus all p384-ed448-bls381-rho-kangaroo
```

---

## Scope & Reproducibility Notes

Full-key generic ECDLP attacks on NIST P-384, Ed448 Goldilocks, and BLS12-381 $\mathbb{G}_1$ remain computationally infeasible (`>10^{35}`, `>10^{45}`, and `>10^{16}` years even on a 100,000-GPU Blackwell fleet); large-scale cluster projections in `results/phase3_security_bounds.json` are calibrated models derived from our 345 live 56- and 64-bit GPU Kangaroo recoveries and sustained Pollard $\rho$ walk rates. See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for full replication details, raw Nsight Compute profiling commands, and external denylist sign-off options for `scripts/check_privacy.py`.

---

## License

Released under the MIT License (see [`LICENSE`](LICENSE)).
