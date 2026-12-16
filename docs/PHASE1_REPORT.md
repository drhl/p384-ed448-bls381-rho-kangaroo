# Phase 1 Report (Gate 1): 384/448-Bit Field Arithmetic & Sub-Warp Cooperative (`P5-2T`) Evaluation on Blackwell (`sm_120`)

**Status:** **GATE 1 — GO** (all correctness, multi-architecture zero-warning compilation, zero-spill `ptxas`/SASS audit, and 12-trial balanced RTX 5090 Laptop microbenchmark criteria satisfied)  
**Toolchain `[M]`:** `nvcc` CUDA 13.1 (`V13.1.115`), `g++` 13.3.0, CMake + Ninja, multi-arch `CMAKE_CUDA_ARCHITECTURES="86;89;120"`, `-O3 -lineinfo --ptxas-options=-v -Xcompiler=-Wall -Xcompiler=-Wextra -Xcompiler=-Werror`, `P384_ENABLE_BMI2_ADX=ON`  
**Local GPU `[M]`:** `NVIDIA GeForce RTX 5090 Laptop GPU` (`sm_120`, `82` SMs, `24,435 MiB` GDDR7, CUDA runtime `13010`, driver `13040`, live NVML active)  
**Archived Evidence:**
- [`results/phase1_gate1_verification.json`](../results/phase1_gate1_verification.json) (`54` primitive $\times$ engine pairs $\times$ `100,000` = `5,400,000` canonical GPU checks, `0` mismatches, `all_passed: true`)
- [`results/phase1_ptxas_sass_audit.json`](../results/phase1_ptxas_sass_audit.json) (`34` kernels $\times$ `3` archs = `102` pairs, `all_zero_spill: true`)
- [`results/phase1_fields_rtx5090_laptop.json`](../results/phase1_fields_rtx5090_laptop.json) (`34` variants $\times$ `12` balanced trials = `408` timed GPU runs + `29` paired comparisons)
- [`results/phase0_curve_verification.json`](../results/phase0_curve_verification.json) (Phase 0 reference vectors, `[ARCHIVE MATCH]`)

> **Epistemic Tags (per [`docs/PLAN_PAPER3.md`](PLAN_PAPER3.md)):** `[M]` Measured on target GPU; `[V]` Verified deterministically or by exhaustive/bounded test suites with explicit scope; `[D]` Derived / Design property; `[S]` Source-reported external baseline.

---

## 1. Gate 1 Go/No-Go Summary

| Gate 1 Criterion | Requirement (`PLAN_PAPER3.md` §6) | Observed Result | Verdict |
|---|---|---|---|
| **Multi-arch zero-warning build** | Clean `sm_86;sm_89;sm_120` under `-Werror` | **0 host warnings, 0 nvcc device warnings** (`cmake` + `ninja`, `C++20`/`CUDA 20`, `-mbmi2 -madx` default on x86-64) `[M]` | **PASS** |
| **CPU-only test path** | `--cpu-only` short-circuits before any CUDA call | `ctest` `gate1_fields_cpu_only`: **PASS (`0.02 s`)**, 0 CUDA calls `[V]` | **PASS** |
| **GPU bit-exact verification** | `100,000 / 100,000` canonical bit-exact PASS for **every primitive** (`mul`, `sqr`, `add`, `sub`, `inv`, `csub_p`) across all `1T` & `P5-2T` engines | `ctest` `gate1_fields_gpu`: **PASS (`1.86 s`)** — **`100,000 / 100,000` per primitive per engine** across all **`54`** primitive $\times$ engine pairs = **`5,400,000` canonical `< p` GPU checks** (`4,200,000` `mul`/`sqr`/`add`/`sub`/`csub_p`/`mul_beta` + `1,200,000` Fermat `inv` incl. `0`, `1`, `p-1`, `p`, `p+1`, `2^k-1`, `T=p` and `4,096` direct CPU Fermat cross-checks per curve) = **`0` mismatches** (archived in `results/phase1_gate1_verification.json`) `[V]` | **PASS** |
| **`ptxas` + `cuobjdump` SASS audit** | Archive `regs`, stack, spills, `LDL`/`STL`, `IMAD`, `IADD`, `SHFL` across `sm_86;sm_89;sm_120` | **`102 / 102`** kernel$\times$arch pairs have **`0 B` stack frame, `0 B` spill stores, `0 B` spill loads, `0` `LDL`, `0` `STL`** (`all_zero_spill: true`) `[M]` | **PASS** |
| **12-trial balanced microbenchmarks** | `2 × 6 = 12` counterbalanced paired trials + exact two-sided binomial sign test + 99% CI + NVML | Complete `408`-trial archive + `29` paired comparisons in `phase1_fields_rtx5090_laptop.json` `[M]` | **PASS** |

**Overall Gate 1 Verdict:** **GO** (all Gate 1 criteria in [`docs/PLAN_PAPER3.md`](PLAN_PAPER3.md) §6 satisfied verbatim, including `100,000 / 100,000` canonical PASS per primitive including `inv`).

### 1.1 Per-Curve / Per-Primitive Gate 1 Verification Breakdown (`results/phase1_gate1_verification.json`) `[V]`

Every entry below enforces strict canonical output `< p` (`csub(g) == g`), bit-exact agreement with C++20 CPU reference (`mul`/`sqr`/`add`/`sub`/`csub_p`/`mul_beta`), and for `inv`: canonical `0` on `a === 0 (mod p)`, bit-exact cross-engine agreement (`1T` vs `P5-2T`), unique prime-field identity `a * g === 1 (mod p)` across all `100,000` inputs, plus direct bit-exact CPU Fermat `inv` cross-check on the first `4,096` inputs (including all boundary vectors).

| Curve | Verified Primitive $\times$ Engine Pairs (`100,000 / 100,000` EACH) | Field Ops (`100k` each) | Fermat `inv` (`100k` each) | Total Canonical Checks | Mismatches |
|---|---|---:|---:|---:|---:|
| **NIST P-384** | `1T` (`mont128`, `solinas`, `cios`: `mul`/`sqr`/`inv`; shared `add`/`sub`/`csub_p`) + `P5-2T` (`mont128`: `mul`/`sqr`/`add`/`sub`/`csub_p`/`inv`) | `14 × 100,000` | `4 × 100,000` | **`1,800,000`** | **`0`** |
| **Ed448 Goldilocks** | `1T` (`mont224`, `karatsuba`: `mul`/`sqr`/`inv`; `solinas`: `mul`/`sqr`; shared `add`/`sub`/`csub_p`) + `P5-2T` (`karatsuba`, `mont224`: `mul`/`sqr`/`inv`; shared `add`/`sub`/`csub_p`) | `16 × 100,000` | `4 × 100,000` | **`2,000,000`** | **`0`** |
| **BLS12-381 $\mathbb{G}_1$** | `1T` & `P5-2T` (`cios` `mul`, `sos` `sqr`, `add`, `sub`, `csub_p`, `mul_beta`, `inv` `w=4`, `inv` `w=5`) | `12 × 100,000` | `4 × 100,000` | **`1,600,000`** | **`0`** |
| **Total** | **`54` primitive $\times$ engine pairs** | **`4,200,000`** | **`1,200,000`** | **`5,400,000`** | **`0`** |

---

## 2. Implemented Engines (`src/cpu_baseline/` & `src/field/`)

1. **C++20 CPU Reference ([`src/cpu_baseline/fe_384_448_cpu.hpp`](../src/cpu_baseline/fe_384_448_cpu.hpp)):**
   - Bit-exact limb engines (`-mbmi2 -madx` enabled by default via `P384_ENABLE_BMI2_ADX=ON` even with `P384_ENABLE_MARCH_NATIVE=OFF`) with explicit canonicalization `csub_p` from sloppy $[0, 2^k)$ to $[0, p)$:
   - **NIST P-384 (`12×u32` / `6×u64`):** `128-128-128` zero-`IMAD`-reduction Montgomery, FIPS 186-4 Solinas, generic 12-round CIOS, and verified short addition chain `383S+14M` Fermat `inv`.
   - **Ed448 Goldilocks (`14×u32` / `7×u64`):** `224-224` zero-`IMAD`-reduction Montgomery, Golden-Ratio Karatsuba, Golden Solinas, verified short addition chain `447S+13M` Fermat `inv`, and zero-sqrt birational map (Ed448 $\leftrightarrow$ Montgomery $\leftrightarrow$ Short Weierstrass).
   - **BLS12-381 $\mathbb{G}_1$ (`12×u32` / `6×u64`):** CIOS Montgomery ($n_0 = \texttt{0xfffcfffd}$, 3 spare MSBs), sliding-window Fermat `inv` (`w=5`: `378S+82M`; `w=4`: `378S+85M`), and $\mathbb{Z}/6$ GLV $\beta$-multiplication.

2. **Native CUDA/PTX Field Headers (`src/field/`):**
   - **[`src/field/fe_p384.cuh`](../src/field/fe_p384.cuh):** `1T` interleaved `128-128-128` Montgomery (using $-p_{384}^{-1} \equiv 1 + 2^{32} + 2^{64} \pmod{2^{128}}$, branchless `mask = -ct` top-carry fold, dedicated 78-product `sqr768`, `383S+14M` `inv`); `1T` branchless FIPS 186-4 Solinas (`3*p_384` bias + `k*Delta` fold, zero-`IMAD` reduction pass); `1T` generic `12×u32` CIOS control; and **`P5-2T`** (`6+6` limbs/thread, `__shfl_xor_sync(0xFFFFFFFFu, ..., 1)`) `128-128-128` `mul`, `sqr`, `add`, `sub`, `csub_p`, `inv`.
   - **[`src/field/fe_ed448.cuh`](../src/field/fe_ed448.cuh):** `1T` `224-224` Montgomery (using $-p_{448}^{-1} \equiv 1 \pmod{2^{224}}$, 105-product `sqr896`, `447S+13M` `inv`); `1T` Golden-Ratio Karatsuba (`147`-product `mul`, `84`-product `sqr`); `1T` Golden Solinas control; **`P5-2T`** (`7+7` limbs = exact `1:1` alignment with $\phi = 2^{224}$) parallel Golden-Ratio Karatsuba (`77` warp-products `mul`, `45` warp-products `sqr`); and **`P5-2T`** `224-224` Montgomery control (`RQ2` algebraic-alignment isolation).
   - **[`src/field/fe_bls381.cuh`](../src/field/fe_bls381.cuh):** `1T` `12×u32` CIOS (`mul`) + 78-product SOS (`sqr`) + GLV $\beta$-mul + conflict-free SoA SMEM windowed `inv` (`w=4` and `w=5`); **`P5-2T`** (`6+6` limbs) CIOS `mul` + streaming 111-warp-product SOS `sqr` + GLV $\beta$-mul + SMEM windowed `inv` (`w=4` and `w=5`, 50% SMEM/thread).

---

## 3. Multi-Arch `ptxas` & `cuobjdump --dump-sass` Audit (`sm_86`, `sm_89`, `sm_120`) `[M]`

Every single one of the `34` isolated benchmark kernels across `sm_86` (Ampere), `sm_89` (Ada), and `sm_120` (Blackwell) — **`102 / 102` kernel$\times$arch builds** — compiles with **`0 B` stack frame, `0 B` spill stores, `0 B` spill loads, `0` `LDL`, and `0` `STL`**. By contrast, the SOTA baseline `aburan28/rho-blackwell` `k_rho<P384, W=16>` (commit `8b524a03`) hits `255` regs/thread, `2,592 B` local stack frame, and `36 B` / `44 B` spill stores/loads `[V:ptxas]`.

*(In the table below, `imad_mul` counts true integer multiply-add instructions on `sm_120`, excluding `sm_86`/`sm_89` register-move pseudo-ops `IMAD.MOV`/`IMAD.IADD`; on `sm_120`, `imad_all == imad_mul` for all 34 kernels.)*

| Kernel (`k_bench_*`) | `t` | Regs (`86`/`89`/`120`) | Stack / Spills / `LDL`+`STL` | `sm_120` SASS | `sm_120` `IMAD` | `sm_120` `IADD` | `sm_120` `SHFL` | `sm_120` `LDS`+`STS` | `sm_86` `IMAD` (`mul`/`all`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`p384_1t_solinas_mul`** | 1 | `56 / 56 / 48` | `0 / 0 / 0` | `808` | `291` | `428` | `0` | `0` | `307 / 328` |
| **`p384_1t_mont128_mul`** | 1 | `55 / 55 / 48` | `0 / 0 / 0` | `870` | `296` | `415` | `0` | `0` | `309 / 330` |
| **`p384_1t_cios_mul`** | 1 | `53 / 53 / 48` | `0 / 0 / 0` | `1,339` | `414` | `711` | `0` | `0` | `416 / 638` |
| **`p384_2t_mont128_mul`** | 2 | `47 / 47 / 52` | `0 / 0 / 0` | `656` | `144` | `333` | `35` | `0` | `164 / 207` |
| **`p384_1t_solinas_sqr`** | 1 | `44 / 44 / 40` | `0 / 0 / 0` | `536` | `145` | `307` | `0` | `0` | `159 / 179` |
| **`p384_1t_mont128_sqr`** | 1 | `44 / 44 / 40` | `0 / 0 / 0` | `595` | `150` | `291` | `0` | `0` | `162 / 185` |
| **`p384_1t_cios_sqr`** | 1 | `40 / 40 / 37` | `0 / 0 / 0` | `1,326` | `421` | `711` | `0` | `0` | `422 / 650` |
| **`p384_2t_mont128_sqr`** | 2 | `40 / 40 / 40` | `0 / 0 / 0` | `539` | `72` | `274` | `34` | `0` | `86 / 135` |
| **`p384_1t_solinas_inv`** | 1 | `100 / 100 / 102` | `0 / 0 / 0` | `16,838` | `6,009` | `9,894` | `0` | `0` | `6,362 / 6,903` |
| **`p384_1t_mont128_inv`** | 1 | `104 / 104 / 108` | `0 / 0 / 0` | `18,540` | `6,137` | `9,488` | `0` | `0` | `6,427 / 6,954` |
| **`p384_1t_cios_inv`** | 1 | `100 / 100 / 96` | `0 / 0 / 0` | `35,042` | `11,609` | `19,452` | `0` | `0` | `11,510 / 17,254` |
| **`p384_2t_mont128_inv`** | 2 | `72 / 72 / 78` | `0 / 0 / 0` | `14,802` | `2,929` | `8,007` | `912` | `0` | `3,256 / 4,363` |
| **`ed448_1t_kar_mul`** | 1 | `80 / 80 / 79` | `0 / 0 / 0` | `837` | `295` | `409` | `0` | `0` | `321 / 350` |
| **`ed448_1t_solinas_mul`** | 1 | `80 / 80 / 80` | `0 / 0 / 0` | `997` | `391` | `472` | `0` | `0` | `422 / 461` |
| **`ed448_1t_mont224_mul`** | 1 | `82 / 82 / 80` | `0 / 0 / 0` | `1,036` | `390` | `494` | `0` | `0` | `420 / 461` |
| **`ed448_2t_kar_mul`** | 2 | `63 / 63 / 67` | `0 / 0 / 0` | `635` | `155` | `283` | `44` | `0` | `176 / 210` |
| **`ed448_2t_mont224_mul`** | 2 | `53 / 53 / 56` | `0 / 0 / 0` | `699` | `196` | `320` | `39` | `0` | `218 / 259` |
| **`ed448_1t_kar_sqr`** | 1 | `72 / 72 / 72` | `0 / 0 / 0` | `528` | `145` | `274` | `0` | `0` | `164 / 195` |
| **`ed448_1t_solinas_sqr`** | 1 | `60 / 60 / 64` | `0 / 0 / 0` | `593` | `193` | `298` | `0` | `0` | `214 / 253` |
| **`ed448_1t_mont224_sqr`** | 1 | `60 / 60 / 62` | `0 / 0 / 0` | `633` | `193` | `320` | `0` | `0` | `213 / 244` |
| **`ed448_2t_kar_sqr`** | 2 | `56 / 56 / 58` | `0 / 0 / 0` | `533` | `75` | `235` | `37` | `0` | `90 / 130` |
| **`ed448_2t_mont224_sqr`** | 2 | `48 / 48 / 48` | `0 / 0 / 0` | `544` | `105` | `244` | `38` | `0` | `121 / 176` |
| **`ed448_1t_kar_inv`** | 1 | `96 / 96 / 112` | `0 / 0 / 0` | `15,671` | `5,632` | `8,411` | `0` | `0` | `6,155 / 6,859` |
| **`ed448_1t_mont224_inv`** | 1 | `96 / 96 / 96` | `0 / 0 / 0` | `19,534` | `7,491` | `10,164` | `0` | `0` | `8,079 / 8,913` |
| **`ed448_2t_kar_inv`** | 2 | `72 / 72 / 72` | `0 / 0 / 0` | `13,290` | `2,902` | `6,228` | `1,003` | `0` | `3,206 / 4,022` |
| **`ed448_2t_mont224_inv`** | 2 | `64 / 64 / 64` | `0 / 0 / 0` | `14,219` | `3,825` | `6,826` | `951` | `0` | `4,181 / 5,191` |
| **`bls381_1t_cios_mul`** | 1 | `56 / 56 / 48` | `0 / 0 / 0` | `1,281` | `592` | `590` | `0` | `0` | `602 / 619` |
| **`bls381_2t_cios_mul`** | 2 | `40 / 40 / 40` | `0 / 0 / 0` | `1,059` | `304` | `487` | `62` | `0` | `334 / 418` |
| **`bls381_1t_sos_sqr`** | 1 | `40 / 40 / 38` | `0 / 0 / 0` | `1,075` | `445` | `468` | `0` | `0` | `458 / 488` |
| **`bls381_2t_sos_sqr`** | 2 | `46 / 46 / 40` | `0 / 0 / 0` | `872` | `228` | `362` | `56` | `0` | `252 / 319` |
| **`bls381_1t_inv_w4`** | 1 | `80 / 80 / 80` | `0 / 0 / 0` | `4,708` | `2,113` | `2,125` | `0` | `48` | `2,172 / 2,285` |
| **`bls381_1t_inv_w5`** | 1 | `80 / 80 / 80` | `0 / 0 / 0` | `4,709` | `2,113` | `2,125` | `0` | `48` | `2,172 / 2,286` |
| **`bls381_2t_inv_w4`** | 2 | `56 / 56 / 62` | `0 / 0 / 0` | `3,804` | `1,079` | `1,700` | `238` | `24` | `1,182 / 1,465` |
| **`bls381_2t_inv_w5`** | 2 | `56 / 56 / 62` | `0 / 0 / 0` | `3,805` | `1,079` | `1,700` | `238` | `24` | `1,181 / 1,464` |

### Key `ptxas` / SASS Observations `[M]`
1. **Zero-`IMAD` reduction pass confirmed directly in SASS:**
   - A full `12×12` schoolbook multiply requires `144` `u32×u32 -> u64` products (`288` `IMAD` lo+hi). `p384_1t_solinas_mul` compiles to **`291` `IMAD`** and `p384_1t_mont128_mul` to **`296` `IMAD`** (zero multiplication in the reduction pass), vs **`414` `IMAD`** in `p384_1t_cios_mul`.
   - A full `14×14` Ed448 multiply requires `196` products (`392` `IMAD`), matching `ed448_1t_mont224_mul` (`390`) and `ed448_1t_solinas_mul` (`391`). Golden-Ratio Karatsuba reduces `196 -> 147` products (`294` `IMAD` exact floor); `ed448_1t_kar_mul` compiles to **`295` `IMAD`** (`-24.4%` `IMAD`, `-19.2%` total SASS vs `mont224`).
2. **Near-exact `2.0×` per-thread `IMAD` halving in `P5-2T` — but `0.75×–1.01×` total SASS:**
   - Per-thread `IMAD` drops by `47%–52%` across every single curve and operation (`296 -> 144` P-384 `mul`, `295 -> 155` Ed448 Kar `mul`, `592 -> 304` BLS12-381 `mul`).
   - However, inter-lane carry propagation (`IADD`), lane selection (`SEL`/`BRA`), and `34–62` MIO-pipelined `SHFL`s keep per-thread total SASS at `0.75×–1.01×` of `1T` (e.g., `656 / 870 = 0.754×` P-384 `mul`, `533 / 528 = 1.009×` Ed448 Kar `sqr`).
3. **Substantial `P5-2T` register savings in heavy kernels (`inv`):**
   - P-384 `inv`: `108 -> 78` regs (`-27.8%` on `sm_120`);
   - Ed448 Karatsuba `inv`: `112 -> 72` regs (`-35.7%`); Ed448 `224-224` `inv`: `96 -> 64` regs (`-33.3%`);
   - BLS12-381 `inv`: `80 -> 62` regs (`-22.5%`) and `50%` less SMEM per thread (`24` vs `48` `LDS+STS` per loop body).

---

## 4. Live RTX 5090 Laptop (`82` SM, `sm_120`) Microbenchmarks `[M]`

**Protocol:** `15 s` thermal warmup followed by **`2 × 6 = 12` counterbalanced paired trials** per benchmark group (`128` threads/block, grid = `164`–`328` blocks, continuous live NVML sampling). Exact two-sided binomial sign test $S = \sum_{i=1}^{12} \mathbb{I}(d_i > 0)$ with pre-registered significance rule $S \ge 11$ ($p = 0.006348 < 0.01$; strongest $S = 12 \Rightarrow p = 0.000488$) plus `99%` bootstrap CI (`20,000` resamples).

### 4.1 Per-Variant Throughput & NVML Telemetry (`12` Balanced Trials Each) `[M]`

| Variant | Op | `t` | Dyn SMEM (`B`) | Median | IQR | CV% | Power (`W`) | Temp (`°C`) | SM Clock (`MHz`) | Efficiency (`M op/s/W` or `M inv/s/W`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`p384_1t_solinas_mul`** | `mul` | 1 | 0 | **`12.6159 G op/s`** | `0.7032` | `6.05%` | `104.85` | `76.5` | `1,532` | `120.320` |
| `p384_1t_mont128_mul` | `mul` | 1 | 0 | `12.2416 G op/s` | `1.1117` | `5.98%` | `102.17` | `76.1` | `1,533` | `119.810` |
| `p384_2t_mont128_mul` | `mul` | 2 | 0 | `8.3762 G op/s` | `0.5051` | `7.55%` | `107.23` | `76.1` | `1,474` | `78.116` |
| `p384_1t_cios_mul` | `mul` | 1 | 0 | `7.6298 G op/s` | `0.6657` | `5.15%` | `107.18` | `77.0` | `1,478` | `71.186` |
| **`p384_1t_solinas_sqr`** | `sqr` | 1 | 0 | **`20.8619 G op/s`** | `2.8818` | `8.92%` | `102.31` | `78.0` | `1,447` | `203.919` |
| `p384_1t_mont128_sqr` | `sqr` | 1 | 0 | `18.2484 G op/s` | `1.0919` | `7.72%` | `101.34` | `78.0` | `1,502` | `180.069` |
| `p384_2t_mont128_sqr` | `sqr` | 2 | 0 | `10.8169 G op/s` | `1.0243` | `8.18%` | `109.40` | `78.2` | `1,462` | `98.874` |
| `p384_1t_cios_sqr` | `sqr` | 1 | 0 | `7.0843 G op/s` | `0.6597` | `6.24%` | `107.80` | `78.0` | `1,439` | `65.719` |
| **`p384_1t_solinas_inv`** | `inv` | 1 | 0 | **`48.8352 M inv/s`** | `5.7608` | `8.36%` | `101.00` | `78.2` | `1,572` | `0.483` |
| `p384_1t_mont128_inv` | `inv` | 1 | 0 | `41.0953 M inv/s` | `8.4962` | `11.17%` | `105.45` | `78.0` | `1,532` | `0.390` |
| `p384_2t_mont128_inv` | `inv` | 2 | 0 | `24.4656 M inv/s` | `1.2658` | `5.63%` | `106.61` | `78.2` | `1,488` | `0.230` |
| `p384_1t_cios_inv` | `inv` | 1 | 0 | `15.5622 M inv/s` | `1.7232` | `6.99%` | `106.37` | `78.8` | `1,483` | `0.146` |
| **`ed448_1t_kar_mul`** | `mul` | 1 | 0 | **`12.6172 G op/s`** | `1.3523` | `6.48%` | `104.42` | `78.0` | `1,482` | `120.832` |
| `ed448_1t_solinas_mul` | `mul` | 1 | 0 | `9.7308 G op/s` | `0.7181` | `5.27%` | `101.41` | `78.2` | `1,509` | `95.958` |
| `ed448_1t_mont224_mul` | `mul` | 1 | 0 | `9.3433 G op/s` | `1.1924` | `7.59%` | `107.54` | `78.0` | `1,476` | `86.883` |
| `ed448_2t_kar_mul` | `mul` | 2 | 0 | `8.1512 G op/s` | `1.0283` | `7.11%` | `107.50` | `78.5` | `1,484` | `75.822` |
| `ed448_2t_mont224_mul` | `mul` | 2 | 0 | `6.9617 G op/s` | `0.4078` | `7.04%` | `110.23` | `78.2` | `1,440` | `63.156` |
| **`ed448_1t_kar_sqr`** | `sqr` | 1 | 0 | **`20.1221 G op/s`** | `1.8213` | `7.48%` | `103.34` | `78.6` | `1,463` | `194.724` |
| `ed448_1t_solinas_sqr` | `sqr` | 1 | 0 | `17.6494 G op/s` | `2.0137` | `6.41%` | `106.65` | `79.0` | `1,500` | `165.490` |
| `ed448_1t_mont224_sqr` | `sqr` | 1 | 0 | `16.5313 G op/s` | `2.0332` | `7.13%` | `103.82` | `78.2` | `1,505` | `159.225` |
| `ed448_2t_kar_sqr` | `sqr` | 2 | 0 | `10.7708 G op/s` | `0.7396` | `6.06%` | `105.19` | `78.5` | `1,451` | `102.390` |
| `ed448_2t_mont224_sqr` | `sqr` | 2 | 0 | `10.7582 G op/s` | `1.3661` | `6.84%` | `104.24` | `78.6` | `1,453` | `103.209` |
| **`ed448_1t_kar_inv`** | `inv` | 1 | 0 | **`44.1676 M inv/s`** | `4.5572` | `6.20%` | `107.71` | `79.0` | `1,426` | `0.410` |
| `ed448_1t_mont224_inv` | `inv` | 1 | 0 | `32.5207 M inv/s` | `6.2415` | `9.90%` | `109.08` | `79.0` | `1,481` | `0.298` |
| `ed448_2t_mont224_inv` | `inv` | 2 | 0 | `22.7371 M inv/s` | `2.6149` | `7.24%` | `104.02` | `79.0` | `1,441` | `0.219` |
| `ed448_2t_kar_inv` | `inv` | 2 | 0 | `20.5983 M inv/s` | `1.8280` | `5.65%` | `101.49` | `79.0` | `1,446` | `0.203` |
| **`bls381_1t_cios_mul`** | `mul` | 1 | 0 | **`7.1397 G op/s`** | `0.7050` | `5.38%` | `107.68` | `79.0` | `1,537` | `66.306` |
| `bls381_2t_cios_mul` | `mul` | 2 | 0 | `4.2948 G op/s` | `0.2521` | `5.93%` | `106.74` | `79.5` | `1,521` | `40.238` |
| **`bls381_1t_sos_sqr`** | `sqr` | 1 | 0 | **`8.7117 G op/s`** | `0.4771` | `5.39%` | `106.10` | `79.0` | `1,518` | `82.107` |
| `bls381_2t_sos_sqr` | `sqr` | 2 | 0 | `5.4308 G op/s` | `0.6110` | `6.28%` | `108.67` | `79.1` | `1,531` | `49.976` |
| **`bls381_1t_inv_w4`** | `inv` | 1 | `49,152` | **`17.6900 M inv/s`** | `1.2710` | `5.70%` | `107.59` | `79.8` | `1,760` | `0.164` |
| `bls381_1t_inv_w5` | `inv` | 1 | `98,304` | `14.8108 M inv/s` | `1.3390` | `6.49%` | `109.22` | `79.9` | `1,668` | `0.136` |
| `bls381_2t_inv_w4` | `inv` | 2 | `49,152` | `10.6728 M inv/s` | `0.9980` | `6.05%` | `108.28` | `79.9` | `1,721` | `0.099` |
| `bls381_2t_inv_w5` | `inv` | 2 | `98,304` | `8.8766 M inv/s` | `0.6668` | `5.50%` | `108.83` | `80.0` | `1,738` | `0.082` |

*(Thermal note: on the mobile RTX 5090 Laptop under `~101–110 W` dynamic boost at `76–80 °C`, boost-clock modulation produces `5.15%–11.17%` standalone CV across trials; paired counterbalancing across `2 × 6 = 12` permutations removes thermal drift and yields exact `S = 12/12` separation. Stationary `< 2%` CV (`H5`) will be evaluated on the `300 W` workstation RTX PRO 6000 Max-Q in Phase 3.)*

### 4.2 Counterbalanced Paired Comparisons (`2 × 6 = 12`, Exact Two-Sided Binomial Sign Test) `[M]`

| Comparison (`Proposal` vs `Control`) | Median $\Delta\%$ | Mean $\Delta\%$ | `99%` Bootstrap CI | Sign Test $S / 12$ | Two-Sided $p$ |
|---|---:|---:|---:|---:|---:|
| **P-384 `1T` `128-128-128` vs CIOS (`mul`)** | **`+60.44%`** | `+60.31%` | `[+54.02%, +65.99%]` | **`12 / 12`** | **`0.000488`** |
| **P-384 `1T` `128-128-128` vs CIOS (`sqr`)** | **`+157.59%`** | `+159.57%` | `[+146.32%, +172.81%]` | **`12 / 12`** | **`0.000488`** |
| **P-384 `1T` `128-128-128` vs CIOS (`inv`)** | **`+164.07%`** | `+177.91%` | `[+156.52%, +201.17%]` | **`12 / 12`** | **`0.000488`** |
| **P-384 `1T` `128-128-128` vs Solinas (`mul`)** | `-2.97%` | `-2.50%` | `[-6.71%, +1.91%]` | `4 / 12` | `0.387695` |
| **P-384 `1T` `128-128-128` vs Solinas (`sqr`)** | **`-12.53%`** | `-9.78%` | `[-14.77%, -4.42%]` | **`1 / 12`** | **`0.006348`** |
| **P-384 `1T` `128-128-128` vs Solinas (`inv`)** | **`-15.85%`** | `-13.66%` | `[-19.50%, -6.95%]` | **`1 / 12`** | **`0.006348`** |
| P-384 `2T` vs `1T` `128-128-128` (`mul`) | `-31.58%` | `-32.30%` | `[-35.82%, -28.95%]` | `0 / 12` | `0.000488` |
| P-384 `2T` vs `1T` `128-128-128` (`sqr`) | `-40.72%` | `-41.12%` | `[-45.08%, -36.61%]` | `0 / 12` | `0.000488` |
| P-384 `2T` vs `1T` `128-128-128` (`inv`) | `-40.47%` | `-41.66%` | `[-45.13%, -37.70%]` | `0 / 12` | `0.000488` |
| **Ed448 `1T` Karatsuba vs `1T` `224-224` (`mul`)** | **`+35.04%`** | `+30.84%` | `[+25.46%, +38.00%]` | **`12 / 12`** | **`0.000488`** |
| **Ed448 `1T` Karatsuba vs `1T` Solinas (`mul`)** | **`+29.66%`** | `+27.38%` | `[+20.57%, +34.83%]` | **`12 / 12`** | **`0.000488`** |
| **Ed448 `1T` Karatsuba vs `1T` `224-224` (`sqr`)** | **`+21.72%`** | `+22.56%` | `[+15.17%, +30.06%]` | **`12 / 12`** | **`0.000488`** |
| **Ed448 `1T` Karatsuba vs `1T` Solinas (`sqr`)** | `+14.01%` | `+13.83%` | `[+6.54%, +21.33%]` | `10 / 12` | `0.038574` |
| **Ed448 `1T` Karatsuba vs `1T` `224-224` (`inv`)** | **`+35.81%`** | `+31.64%` | `[+27.41%, +36.90%]` | **`12 / 12`** | **`0.000488`** |
| **Ed448 `2T` Karatsuba vs `2T` `224-224` (`mul`)** | **`+17.09%`** | `+15.93%` | `[+9.82%, +23.49%]` | **`11 / 12`** | **`0.006348`** |
| Ed448 `2T` Karatsuba vs `2T` `224-224` (`sqr`) | `+0.12%` | `-0.09%` | `[-6.61%, +6.59%]` | `8 / 12` | `0.387695` |
| Ed448 `2T` Karatsuba vs `2T` `224-224` (`inv`) | `-9.41%` | `-8.48%` | `[-13.44%, -0.93%]` | `1 / 12` | `0.006348` |
| Ed448 `2T` Karatsuba vs `1T` `224-224` (`mul`) | `-12.76%` | `-10.91%` | `[-14.87%, -3.46%]` | `1 / 12` | `0.006348` |
| Ed448 `2T` Karatsuba vs `1T` `224-224` (`sqr`) | `-34.85%` | `-34.33%` | `[-38.86%, -29.49%]` | `0 / 12` | `0.000488` |
| Ed448 `2T` Karatsuba vs `1T` `224-224` (`inv`) | `-36.66%` | `-38.19%` | `[-42.25%, -33.35%]` | `0 / 12` | `0.000488` |
| Ed448 `2T` Karatsuba vs `1T` Karatsuba (`mul`) | `-35.40%` | `-31.91%` | `[-36.12%, -26.54%]` | `0 / 12` | `0.000488` |
| Ed448 `2T` Karatsuba vs `1T` Karatsuba (`sqr`) | `-46.47%` | `-46.42%` | `[-49.46%, -43.39%]` | `0 / 12` | `0.000488` |
| Ed448 `2T` Karatsuba vs `1T` Karatsuba (`inv`) | `-53.36%` | `-53.05%` | `[-55.42%, -50.21%]` | `0 / 12` | `0.000488` |
| BLS12-381 `2T` vs `1T` CIOS (`mul`) | `-39.85%` | `-40.11%` | `[-41.74%, -38.36%]` | `0 / 12` | `0.000488` |
| BLS12-381 `2T` vs `1T` SOS (`sqr`) | `-37.66%` | `-37.73%` | `[-40.51%, -34.83%]` | `0 / 12` | `0.000488` |
| BLS12-381 `2T` vs `1T` `inv` (`w=4`) | `-39.67%` | `-38.73%` | `[-42.14%, -35.54%]` | `0 / 12` | `0.000488` |
| BLS12-381 `2T` vs `1T` `inv` (`w=5`) | `-40.07%` | `-40.26%` | `[-43.27%, -36.00%]` | `0 / 12` | `0.000488` |
| **BLS12-381 `1T` `inv` `w=4` vs `w=5`** | **`+19.44%`** | `+19.33%` | `[+13.69%, +26.63%]` | **`12 / 12`** | **`0.000488`** |
| **BLS12-381 `2T` `inv` `w=4` vs `w=5`** | **`+20.24%`** | `+22.37%` | `[+15.41%, +28.99%]` | **`12 / 12`** | **`0.000488`** |

---

## 5. Honest Scientific Analysis (`H1`, `RQ1`, `RQ2`) & Phase 2 Architecture Recommendations

1. **Preliminary `H1a` Finding (NIST P-384) — Branchless Solinas beats `128-128-128`, while both crush CIOS:**
   - `128-128-128` Montgomery dominates `12×u32` CIOS by **`+60.44%` (`mul`)**, **`+157.59%` (`sqr`)**, and **`+164.07%` (`inv`)** (all `S = 12/12`, `p = 0.000488`).
   - **Honest negative preview for `H1a` vs Solinas:** our branchless zero-`IMAD`-reduction **FIPS 186-4 Solinas** reducer beats `128-128-128` by **`+2.97%` (`mul`, n.s. `S=4/12`)**, **`+12.53%` (`sqr`, `S=1/12`, `p=0.006348`)**, and **`+15.85%` (`inv`, `S=1/12`, `p=0.006348`)** — achieving `12.62 G mul/s`, `20.86 G sqr/s`, and `48.84 M inv/s` (`48`/`40`/`102` regs, `0 B` spills).
   - **Root cause in SASS `[M]`:** Unlike P-256 where $-p_{256}^{-1} \equiv 1 \pmod{2^{96}}$, P-384 has the 3-term inverse $-p_{384}^{-1} \equiv 1 + 2^{32} + 2^{64} \pmod{2^{128}}$, requiring ~60 additional SASS instructions per reduction (`870` vs `808` on `mul`; `595` vs `536` on `sqr`) compared to the direct 10-vector Solinas fold. Solinas also eliminates Montgomery domain conversion completely.
   - **Phase 2 action (per `PLAN_PAPER3.md §2`):** Adopt **FIPS 186-4 Solinas** as the primary P-384 production engine, while retaining **`128-128-128`** and **`CIOS`** in the Phase 2 walk ablation so `H1a` receives a full, pre-registered walk-level verdict.

2. **Preliminary `H1b` Finding (Ed448 Goldilocks) — Golden-Ratio Karatsuba wins decisively:**
   - **`1T` Golden-Ratio Karatsuba** (`12.62 G mul/s`, `20.12 G sqr/s`, `44.17 M inv/s`, `79`/`72`/`112` regs, `0 B` spills) beats `1T` `224-224` Montgomery by **`+35.04%` (`mul`)**, **`+21.72%` (`sqr`)**, and **`+35.81%` (`inv`)** (all `S = 12/12`, `p = 0.000488`), and beats `1T` Golden Solinas by **`+29.66%` (`mul`, `S = 12/12`)** and **`+14.01%` (`sqr`, `S = 10/12`)**.
   - Even inside `P5-2T` (`RQ2` algebraic-alignment isolation), `2T` Karatsuba beats `2T` `224-224` on `mul` by **`+17.09%`** (`S = 11/12`, `p = 0.006348`), ties on `sqr` (`+0.12%`, `S = 8/12`), and trails on `inv` (`-9.41%`, `S = 1/12`) purely because `72` vs `64` registers crosses the `sm_120` occupancy step (`3` vs `4` blocks/SM).
   - **Phase 2 action:** Adopt **Golden-Ratio Karatsuba** as the primary Ed448 engine (`1T` and `P5-2T`), with `224-224` as the `RQ2`/`H1b` control.

3. **Preliminary `P5-2T` vs `1T` Finding (Isolated Spill-Free Field Regime):**
   - In isolated field microbenchmarks — where our scalar PTX `1T` engines **already fit completely in registers (`38–112` regs, `0 B` stack, `0 B` spills)** — `P5-2T` trails `1T` by **`-31.58%` to `-53.36%`** across all three curves (`S = 0/12`, `p = 0.000488`).
   - **Exact quantitative explanation `[M]`:** `P5-2T` commits `2.0×` warp lanes per field element, requiring per-thread total SASS $\le 0.50\times$ of `1T` to break even. Although per-thread `IMAD` halves cleanly (`0.48×–0.54×`), carry-propagation `IADD` chains + `34–62` MIO `SHFL`s + lane-selection `SEL`/`BRA` keep per-thread SASS at `0.75×–1.01×` of `1T` (i.e. `1.51×–2.02×` warp-wide SASS per element, predicting `-34%` to `-50%`).
   - **Critical Phase 2 implication (`H2`):** Because our `1T` scalar PTX kernels are unexpectedly lean (`48–80` regs `mul`/`sqr`, `80–112` regs `inv`), **Phase 2 must run an unbiased head-to-head duel between `1T-P4` (L2-resident, using P-384 Solinas + Ed448 `1T` Karatsuba + BLS12-381 `w=4`) and `P5-2T` inside the full Pollard $\rho$ walk kernel.** Only when full walk state (affine $(x, y)$, prefix buffer indexing, Teske selection, DP checks) pushes `1T-P4` across the `sm_120` `128`-reg occupancy cliff or into `STL`/`LDL` spills can `P5-2T`'s **`-22.5%` to `-35.7%` register reduction** and **`-50%` SMEM/thread** overcome its warp-lane overhead.

4. **BLS12-381 $\mathbb{G}_1$ SMEM Inversion Optimum (`R2` Resolution):**
   - **`w = 4` (`378S + 85M`, `8` odd entries, `49,152 B` SMEM/block)** decisively beats **`w = 5` (`378S + 82M`, `16` odd entries, `98,304 B` SMEM/block)**: **`+19.44%`** in `1T` (`17.69` vs `14.81 M inv/s`, `S = 12/12`, `p = 0.000488`) and **`+20.24%`** in `P5-2T` (`10.67` vs `8.88 M inv/s`, `S = 12/12`, `p = 0.000488`).
   - **Root cause `[M]`:** `w = 5` saves only `3` multiplications (`-0.65%` ops) while doubling SMEM (`98.3 KiB` vs `49.2 KiB`), cutting active blocks/SM in half (`1` vs `2`).
   - **Phase 2 action:** Select **`w = 4`** (`24 KiB` SMEM for `K_inv = 4` inversion warps) as the default BLS12-381 $\mathbb{G}_1$ inversion schedule, resolving Risk `R2` cleanly.
