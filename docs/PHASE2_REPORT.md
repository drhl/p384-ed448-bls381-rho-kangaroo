# Phase 2 Report (Gate 2): Full Pollard $\rho$ Walk Kernels, $\mathbb{Z}/2$ vs. $\mathbb{Z}/6$ Cycle Law, End-to-End Kangaroo Solves, and 1:1 `aburan28` P-384 Benchmark

**Status:** **GATE 2 — GO** (all correctness, corner-case, `384/384` + `192/192` 32-byte `std::memcmp` DP replay, mandatory fail-loud `0`-DP rejection, `65/65` offline-verified Kangaroo solves, direct empirical $\mathbb{Z}/2$ vs. $\mathbb{Z}/6$ cycle-law verification, `12`-permutation `H1`/`H2` & A/B/C benchmarks, `5.363×` same-GPU 1:1 P-384 speedup vs. `aburan28`, and multi-architecture zero-warning `ptxas`/SASS audit criteria satisfied)  
**Toolchain `[M]`:** `nvcc` CUDA 13.1 (`V13.1.115`), `g++` 13.3.0, CMake + Ninja, multi-arch `CMAKE_CUDA_ARCHITECTURES="86;89;120"`, `-O3 -lineinfo --threads=0 --ptxas-options=-v -Xcompiler=-Wall -Xcompiler=-Wextra -Xcompiler=-Werror`, `P384_ENABLE_BMI2_ADX=ON`  
**Local GPU `[M]`:** `NVIDIA GeForce RTX 5090 Laptop GPU` (`sm_120`, `82` SMs, `64.0 MiB` L2, `24,435 MiB` GDDR7, CUDA runtime `13010`, driver `13040`, live NVML active; operating under OEM `33.0 W` SW Power Cap ceiling during steady-state Phase 2 runs — exact NVML power, SM clock, and `M it/s/W` efficiency logged for every trial)  
**Archived Evidence (`results/`):**
- [`results/phase2_gate2_verification.json`](../results/phase2_gate2_verification.json) (`300k/300k` P5-2T Solinas field check, all `11` walk engines bit-exact + injected `dbl/inv/inf > 0`, `6/6` active `k_confirm_cycles`, `384/384` `std::memcmp` DP replay, built-in `0`-DP fail-loud rejection)
- [`results/phase2_ptxas_sass_audit.json`](../results/phase2_ptxas_sass_audit.json) (`154` walk & Kangaroo kernels $\times$ `3` architectures = `462` pairs, `0` compiler warnings)
- [`results/phase2_walks_rtx5090_laptop.json`](../results/phase2_walks_rtx5090_laptop.json) (`11` engines $\times$ `12` balanced trials = `132` timed GPU runs + `11` paired `H1`/`H2` comparisons)
- [`results/phase2_abc_overhead_rtx5090.json`](../results/phase2_abc_overhead_rtx5090.json) (`3` curves $\times$ `3` stages $\times$ `12` exact $S_3$ permutations = `108` timed runs + `192/192` inline `std::memcmp` DP replay)
- [`results/phase2_cycles_z2_vs_z6_rtx5090.json`](../results/phase2_cycles_z2_vs_z6_rtx5090.json) (direct empirical $\mathbb{Z}/2$ vs. $\mathbb{Z}/6$ $K$-sweep across $K \in \{64, 128, 256, 1024, 4096, 16384\}$ + Ed448 validation, `58.49 billion` [`58,492,780,544`] group ops)
- [`results/phase2_kangaroo_rtx5090.json`](../results/phase2_kangaroo_rtx5090.json) (`65/65` live GPU bounded-interval ECDLP solves: `50×56b` + `5×64b` P-384, `5×64b` Ed448 native Edwards448, `5×64b` BLS12-381 $\mathbb{G}_1$, verified 100% offline by [`scripts/verify_kangaroo_keys.py`](../scripts/verify_kangaroo_keys.py))
- [`results/phase2_buran_p384_1to1_rtx5090.json`](../results/phase2_buran_p384_1to1_rtx5090.json) (direct same-GPU 1:1 P-384 benchmark vs. pinned `aburan28/rho-blackwell@8b524a03` `W=16`)

> **Epistemic Tags (per [`docs/PLAN_PAPER3.md`](PLAN_PAPER3.md)):** `[M]` Measured on target GPU; `[V]` Verified deterministically or by bounded/exhaustive test suites with explicit scope; `[D]` Derived / Design property; `[S]` Source-reported external baseline.

---

## 1. Gate 2 Go/No-Go Summary

| Gate 2 Criterion | Requirement (`PLAN_PAPER3.md` §6) | Observed Result | Verdict |
|---|---|---|---|
| **Multi-arch zero-warning build** | Clean `sm_86;sm_89;sm_120` under `-Werror` | **0 host warnings, 0 nvcc warnings** across all 5 Phase 1 + Phase 2 targets (`bench_fields_gpu`, `test_fields_gpu`, `bench_walks_gpu`, `test_walks_gpu`, `kangaroo_384_448`) `[M]` | **PASS** |
| **CTest full CPU + GPU suite** | `--cpu-only` (0 CUDA calls), GPU walk tests, `0`-DP fail-loud (`WILL_FAIL`), Kangaroo self-test | **`6 / 6` CTest PASS (`16.75 s`)**: `gate1_fields_cpu_only`, `gate1_fields_gpu`, `gate2_walks_cpu_only`, `gate2_walks_gpu`, `gate2_walks_zero_dp_fail` (`EXIT 1`), `gate2_kangaroo_selftest` `[V]` | **PASS** |
| **Bit-exact walk + corner cases** | Every `1T-P4` & `P5-2T` engine bit-exact vs. CPU; injected `P==Q`, `P==-Q`, `P==O` with `dbl,inv,inf > 0` | **`11 / 11` engines PASS**: `0` mismatches across `65,536–131,072` steps each; **`dbl=2, inv=2, inf=4`** on every single engine; `300,000 / 300,000` canonical PASS for `P5-2T` P-384 Solinas `[V]` | **PASS** |
| **32-byte `std::memcmp` DP replay** | `64/64` independent CPU DP replay (`malformed=0`, `dp_overflow=0`, sticky `trap_flag`) + `0`-DP fail-loud | **`384 / 384` PASS** in `test_walks_gpu` (`64/64` $\times$ `6` engines, `31–52` sticky `trap_dps` replayed bit-exact) + **`192 / 192` PASS** inline in A/B/C + `0`-DP negative test -> `dp_replay_gate_passed = false`, `EXIT 1` `[V]` | **PASS** |
| **Direct $\mathbb{Z}/2$ vs. $\mathbb{Z}/6$ cycle law (`H4a`)** | `len2 = 0`, `len3 = 0`, `suspect_overflow = 0`, $\chi^2$ GOF, empirical $\mathbb{Z}/2 / \mathbb{Z}/6$ 4-cycle ratio vs. `9.00×` | **`len2 = 0`, `len3 = 0`, `ovf = 0`** across `58.49B` (`58,492,780,544`) ops; P-384 $\chi^2 = 2.521$ (`p = 0.8661`), BLS12-381 $\chi^2 = 4.491$ (`p = 0.6105`); pooled empirical ratio = **`9.0656×` (`95% CI [8.8736×, 9.2617×]`)** (`H4b` `ncu` L2 hit rate awaits Phase 3) `[M]` | **PASS** |
| **End-to-end Kangaroo + offline verifier** | `50×56b` + `5×64b` P-384, `5×64b` Ed448 (native Edwards), `5×64b` BLS12-381; `[d]G == Q` offline | **`65 / 65` SOLVED (`dp_overflow = 0`)**; [`scripts/verify_kangaroo_keys.py`](../scripts/verify_kangaroo_keys.py) verifies `65 / 65` `[d]G == Q` (incl. native `[d]B_Ed == Q_Ed`) under `python3`, `python3 -O`, Windows `python`, and `python -O` (`50×56b` Ed448/BLS12-381 tracked for Phase 3 `H5` completeness) `[V]` | **PASS** |
| **12-perm balanced `H1`/`H2` & A/B/C** | `2 × 6 = 12` permutations + sign test + Wilcoxon + 99% CI + NVML (no Go/No-Go threshold; `H5` targets `CV < 2%` on both GPUs) | Complete `132`-trial `H1`/`H2` showdown (`CV = 0.72%–2.57%`; `2/11` variants `>= 2%` under `33 W` mobile cap) + `108`-trial $S_3$ A/B/C (`CV = 1.01%–3.98%`; `2/9` variants `>= 2%`; signed median `(Stage A − Stage C)/Stage C`: `+1.09%`, `+0.37%`, `-0.95%` — max median slowdown `0.95%`, all `p_sign >= 0.146`) `[M]` | **PASS** |
| **1:1 `aburan28` P-384 (`W=16`) speedup** | Same-GPU 1:1 comparison vs. pinned `8b524a03` (`W=16`), mandatory `ncu` diagnostic if `< 2.5×` (no Go/No-Go speedup gate) | **`5.363×` throughput (`5.416×` perf/W)** for our `1T-P4 Solinas` (`0.1341` vs. `0.0250 Gstep/s`, `4.10` vs. `0.76 M/s/W`, identical `33 W` / `314–316 MHz`); **`4.150×`** even for our `P5-2T Solinas` runner-up `[M]` | **PASS** |

**Overall Gate 2 Verdict:** **GO** — ready for Phase 3 (`300 W` `188 SM` RTX PRO 6000 Max-Q full evaluation and manuscript generation).

---

## 2. Walk Kernel Architecture & Key Engineering Findings `[D]`/`[M]`

Implemented in [`src/kernels/walk_types.cuh`](../src/kernels/walk_types.cuh), [`src/kernels/walk_384_448.cuh`](../src/kernels/walk_384_448.cuh), [`src/kernels/walk_host_helpers.cuh`](../src/kernels/walk_host_helpers.cuh), and CPU reference [`src/cpu_baseline/ec_384_448_cpu.hpp`](../src/cpu_baseline/ec_384_448_cpu.hpp):

1. **Unified Split-SoA L2-Resident Walk Kernels (`1T-P4` and `P5-2T`):**
   - Covers **11 walk engines** across all 3 curves (`1T-P4`: P-384 Solinas / Mont128 / CIOS, Ed448 Karatsuba / Mont224, BLS12-381 CIOS `w=4` $\mathbb{Z}/6$; `P5-2T`: P-384 Solinas / Mont128, Ed448 Karatsuba / Mont224, BLS12-381 CIOS `w=4` $\mathbb{Z}/6$).
   - Unified affine addition & doubling path (`rx == x` on doubling) cuts live register pressure across all engines (`P5-2T` P-384 Solinas fits in `110 regs` at `b512`; `1T-P4` P-384 Solinas squeezes into `128 regs` with `0 B` spills at `b512`).
   - Runtime batch-depth dispatch (`M = 0` template -> `p.m_batch`) enables sweeping `M ∈ {8, 12, 16, 20}` cleanly without template code bloat.
2. **2-Hit 44-Bit Effective Brent Filter + Active Off-Critical-Path `k_confirm_cycles`:**
   - Single-hit 22-bit Brent false positives (`~2.4 × 10^{-7}` per step) previously triggered unbatched 384/448-bit Fermat inversions inside `k_confirm_cycles<<<1, 64>>>`, stalling 81 idle SMs.
   - Using bit 31 of the existing 4-byte `Meta` word (`META_QUEUED_BIT`, narrowing `esc_cnt` to 5 bits `[26..30]`) promotes a walker to `suspect_buf` only upon a **second** 22-bit Brent match, preserving **100.00% recall** on all cycles of length $L < \text{period}$ while slashing false-positive dispatch rate to $\sim 10^{-9}$–$10^{-10}$ (`56` false positives cleanly rejected across all `6` Gate 2 `K=16` checks; `37` total across `58.49B` cycle-sweep ops = `6.3 × 10^{-10}`/op, with `0` at `K <= 256`; max median Stage A vs. C slowdown `0.95%`, statistically indistinguishable from `0%`).
3. **Optimal Batch-Depth Discovery (`K_INV = 2` vs. `K_INV = 4`) at 384/448 Bits:**
   - Because Fermat inversion (`383S+14M` / `447S+13M` / `378S+85M`) is $2\times$–$2.5\times$ heavier relative to EC addition than on 256-bit P-256, `K_INV = 2` (`G = 8` at `b512`, `G = 4` at `b256`, achieving $M_{\mathrm{eff}} = 48$–$64$ inside `64 MiB` L2) outperformed `K_INV = 4` by **`+15%` to `+25%`** across every curve on the `82 SM` RTX 5090 Laptop (exploratory pre-showdown geometry sweep, unarchived; e.g., `p384_1t_solinas`: `b512_k2_c1_m8` = `0.1094` vs. `b512_k4_c1_m8` = `0.0894 G it/s`; archived 12-trial showdown in §4). Both `K_INV = 2` and `K_INV = 4` remain compiled (`86` `K_INV=4` kernels audited in `phase2_ptxas_sass_audit.json`) for archived Phase 3 comparison on Max-Q (`188 SM`, `128 MiB` L2, `300 W`).
4. **Sharp L2 Capacity Cliff Observed Empirically:**
   - On RTX 5090 Laptop (`64.0 MiB` L2), in the exploratory pre-showdown sweep, `p384_1t_solinas b512_k2_c1_m8` (`47.4 MiB < 64 MiB` L2) reached `0.1094 G it/s`, whereas increasing `M` to `12` (`71.1 MiB > 64 MiB` L2) dropped throughput **`-21.7%`** to `0.0857 G it/s` despite higher inversion amortization (to be formally archived with `ncu` L2 hit-rate counters in Phase 3).

---

## 3. Multi-Arch `ptxas` & `cuobjdump --dump-sass` Audit (`sm_86`, `sm_89`, `sm_120`) `[M]`

Archived in [`results/phase2_ptxas_sass_audit.json`](../results/phase2_ptxas_sass_audit.json): **`154` kernels** compiled across `sm_86`, `sm_89`, and `sm_120` (`462` kernel$\times$arch pairs) with **`0` compiler warnings**. Every single one of the **11 showdown champions** has **`0 B` stack frame, `0 B` spill stores, `0 B` spill loads, and `0` `LDL`/`STL`** across all 3 architectures.

| Kernel (`Stage A`, `rho`) | `t` | Regs (`86`/`89`/`120`) | Stack (`86`/`89`/`120`, B) | `sm_120` SASS | `sm_120` `IMAD` | `sm_120` `IADD` | `sm_120` `SHFL` | `sm_120` `LDL+STL` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`P384Solinas1T` (`b512_k2`)** ★ | 1 | `128 / 128 / 128` | **`0 / 0 / 0`** | `24,814` | `8,659` | `14,266` | `2` | **`0`** |
| `P384Mont1281T` (`b256_k2`) | 1 | `166 / 166 / 188` | `0 / 0 / 0` | `26,993` | `8,839` | `13,724` | `2` | `0` |
| `P384Cios1T` (`b256_k2`) | 1 | `156 / 156 / 171` | `0 / 0 / 0` | `48,181` | `15,603` | `26,499` | `2` | `0` |
| `P384Solinas2T` (`b512_k2`) | 2 | `98 / 98 / 110` | `0 / 0 / 0` | `31,612` | `6,183` | `14,790` | `1,631` | `0` |
| `P384Mont1282T` (`b512_k2`) | 2 | `104 / 104 / 117` | `0 / 0 / 0` | `35,090` | `6,183` | `14,155` | `2,321` | `0` |
| **`Ed448Kar1T` (`b256_k2`)** ★ | 1 | `212 / 212 / 229` | **`0 / 0 / 0`** | `24,118` | `8,324` | `12,732` | `2` | **`0`** |
| *`Ed448Kar1T` (`b512_k2`, wall!)* | 1 | `128 / 128 / 128` | **`96 / 96 / 56`** | `24,304` | `8,342` | `12,733` | `2` | **`43`** |
| `Ed448Mont2241T` (`b256_k2`) | 1 | `204 / 204 / 233` | `0 / 0 / 0` | `29,735` | `11,039` | `15,277` | `2` | `0` |
| `Ed448Kar2T` (`b512_k2`) | 2 | `124 / 124 / 127` | **`0 / 0 / 0`** | `33,854` | `5,397` | `12,774` | `2,642` | **`0`** |
| `Ed448Mont2242T` (`b512_k2`) | 2 | `114 / 114 / 127` | `0 / 0 / 0` | `36,712` | `8,519` | `13,497` | `2,456` | `0` |
| **`Bls381Cios1T` (`b256_k2`, $\mathbb{Z}/6$)** ★ | 1 | `155 / 155 / 168` | **`0 / 0 / 0`** | `19,216` | `8,310` | `8,787` | `2` | **`0`** |
| *`Bls381Cios1T` (`b512_k2`, wall!)* | 1 | `128 / 128 / 128` | `0 / 0 / 16` | `19,265` | `8,314` | `8,786` | `2` | `6` |
| `Bls381Cios2T` (`b512_k2`, $\mathbb{Z}/6$) | 2 | `112 / 112 / 115` | **`0 / 0 / 0`** | `24,416` | `6,103` | `8,977` | `1,396` | **`0`** |
| *External: `aburan28` `k_rho<P384, W=16>`* `[M]` | 1 | `— / — / 255` | **`— / — / 2,592`** *(+36/44 B spill)* | — | — | — | — | — |

> **Direct Static Confirmation of the `b512` Register Wall (`H2` mechanism) `[M]`:** Pushing `1T-P4` to `512` threads/SM (`<= 128` regs/thread) forces spilling on both `Ed448Kar1T` (`56 B` stack, `43` `LDL+STL`) and `Bls381Cios1T` (`16 B` stack, `6` `LDL+STL`), whereas **`P5-2T` achieves `512` threads/SM with `0 B` stack and `0` `LDL+STL` across all 3 curves (`110`, `127`, `115` regs)** — and halves dynamic SMEM on BLS12-381 (`33,792 B` vs. `67,584 B` at `b512_k2`).

---

## 4. `2 × 6 = 12` Balanced Walk Showdowns (`H1` & `H2`) `[M]`

Archived in [`results/phase2_walks_rtx5090_laptop.json`](../results/phase2_walks_rtx5090_laptop.json). Every variant ran at its empirically sweep-optimal L2-resident geometry (`Stage A` full production walk: 32 B coalesced DP writes + 2-hit Brent filter + `k_confirm_cycles`, $K = 16{,}384$, `0` DP overflows across all `132` trials).

### 4.1 Per-Variant Throughput & NVML Telemetry (`12` Balanced Trials Each) `[M]`

| Curve | Engine (`Stage A`) | Geometry | `t` | Regs / Spill | L2 (`MiB`) | Median (`G it/s`) | IQR | CV% | Power (`W`) | SM Clk (`MHz`) | Efficiency (`M it/s/W`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **NIST P-384** | **`p384_1t_solinas`** ★ | `b512_k2_c1_m8` | 1 | `128 / 0 B` | `47.4` | **`0.1417`** | `0.0023` | `2.15%` | `32.9` | `366` | **`4.31`** |
| **NIST P-384** | `p384_1t_mont128` | `b256_k2_c1_m12` | 1 | `188 / 0 B` | `35.6` | `0.1192` | `0.0023` | `1.22%` | `32.9` | `439` | `3.62` |
| **NIST P-384** | `p384_2t_solinas` | `b512_k2_c1_m12` | 2 | `110 / 0 B` | `35.6` | `0.1055` | `0.0011` | `0.84%` | `32.9` | `453` | `3.21` |
| **NIST P-384** | `p384_2t_mont128` | `b512_k2_c1_m12` | 2 | `117 / 0 B` | `35.6` | `0.0974` | `0.0010` | `0.75%` | `32.7` | `471` | `2.98` |
| **NIST P-384** | `p384_1t_cios` | `b256_k2_c1_m12` | 1 | `171 / 0 B` | `35.6` | `0.0755` | `0.0007` | `0.73%` | `33.0` | `437` | `2.29` |
| **Ed448** | **`ed448_1t_karatsuba`** ★ | `b256_k2_c1_m12` | 1 | `229 / 0 B` | `41.3` | **`0.1091`** | `0.0044` | `2.57%` | `32.9` | `381` | **`3.32`** |
| **Ed448** | `ed448_1t_mont224` | `b256_k2_c1_m12` | 1 | `233 / 0 B` | `41.3` | `0.0951` | `0.0008` | `0.77%` | `32.9` | `380` | `2.89` |
| **Ed448** | `ed448_2t_karatsuba` | `b512_k2_c1_m16` | 2 | `127 / 0 B` | `55.1` | `0.0923` | `0.0013` | `0.96%` | `33.0` | `362` | `2.80` |
| **Ed448** | `ed448_2t_mont224` | `b512_k2_c1_m16` | 2 | `127 / 0 B` | `55.1` | `0.0864` | `0.0009` | `0.75%` | `32.9` | `373` | `2.63` |
| **BLS12-381** | **`bls381_1t_cios_w4_z6`** ★ | `b256_k2_c1_m16` | 1 | `168 / 0 B` | `47.4` | **`0.0735`** | `0.0007` | `0.72%` | `33.0` | `440` | **`2.23`** |
| **BLS12-381** | `bls381_2t_cios_w4_z6` | `b512_k2_c1_m16` | 2 | `115 / 0 B` | `47.4` | `0.0541` | `0.0006` | `0.76%` | `32.9` | `533` | `1.64` |

### 4.2 Paired Statistical Tests (`2 × 6 = 12` Counterbalanced) & Honest Preliminary `H1`–`H2` Verdicts `[M]`

| Paired Comparison | Median $\Delta$ | 99% Bootstrap CI | Sign Test $S/12$ ($p$) | Exact Wilcoxon $W^+$ ($p$) | Preliminary Verdict (`RTX 5090 Laptop`) |
|---|---:|---|---:|---:|---|
| `p384_1t_solinas` vs. `p384_1t_mont128` | **`+18.91%`** | `[+16.42%, +20.99%]` | `12/12` (`0.000488`) | `78.0` (`0.000488`) | **Preliminary `H1a` (Mont128 vs. Solinas): `Refuted`** (`-15.90%`, `0/12`); empirically adopting faster zero-`IMAD` FIPS 186-4 Solinas (`+18.91%`, `128` vs. `188` regs enables `b512`) |
| `p384_1t_solinas` vs. `p384_1t_cios` | **`+87.69%`** | `[+84.60%, +89.95%]` | `12/12` (`0.000488`) | `78.0` (`0.000488`) | **Preliminary `H1a` (vs. CIOS): `Supported`** (`+57.84% >= +35%` Mont128 vs. CIOS; `+87.69%` Solinas vs. CIOS, both `12/12`) |
| `p384_2t_solinas` vs. `p384_1t_solinas` | **`-25.56%`** | `[-26.57%, -24.03%]` | `0/12` (`0.000488`) | `0.0` (`0.000488`) | **Preliminary `H2-P384`: `Refuted`** on throughput (`0/12`; static `110 <= 128` regs & `0 B` spills PASS; `1T Solinas` fits `128` regs at `b512`) |
| `ed448_1t_kar` vs. `ed448_1t_mont224` | **`+14.81%`** | `[+13.33%, +17.52%]` | `12/12` (`0.000488`) | `78.0` (`0.000488`) | **Preliminary `H1b` (`1T` Kar vs. `224-224`): `Supported`** (`+14.81% >= +10%`, `12/12`) |
| `ed448_2t_kar` vs. `ed448_2t_mont224` | **`+6.74%`** | `[+5.93%, +7.69%]` | `12/12` (`0.000488`) | `78.0` (`0.000488`) | **Preliminary `H1b` (`2T` Kar vs. `224-224`): `Inconclusive`** (`+6.74% > 0%` & `12/12`, but `< +10%` walk threshold; confirms `RQ2` algebraic alignment inside `P5-2T`) |
| `ed448_2t_kar` vs. `ed448_1t_kar` | **`-15.46%`** | `[-17.80%, -14.28%]` | `0/12` (`0.000488`) | `0.0` (`0.000488`) | **Preliminary `H2-Ed448`: `Refuted`** on throughput (`0/12`; static `127 <= 128` regs & `0 B` spills PASS; gap narrowed from `-35.4%` in Phase 1 `mul` to `-15.5%` in full walk) |
| `bls381_2t` vs. `bls381_1t` (`w=4`, $\mathbb{Z}/6$) | **`-26.44%`** | `[-26.75%, -25.60%]` | `0/12` (`0.000488`) | `0.0` (`0.000488`) | **Preliminary `H2-BLS381`: `Refuted`** on throughput (`0/12`; static `115 <= 128` regs, `0 B` spills & `50%` lower SMEM PASS) |

> **Why the Ed448 `P5-2T` Gap Narrowed by `+20` Percentage Points from Phase 1 to Phase 2 `[M]`/`[D]`:** In isolated Phase 1 `mul`, `ed448_2t_kar` trailed `ed448_1t_kar` by `-35.4%`. Inside the full Pollard $\rho$ walk, `P5-2T` eliminates `1T`'s `b512` register wall (`229 -> 127` regs, `0 B` spills vs. `56 B` spills) and doubles warp occupancy (`8 -> 16 W/S`), narrowing the deficit to **`-15.46%`** (`-9.07%` for `mont224`). However, `2×` thread-issue overhead plus `2,642` `SHFL`s still exceeds the occupancy gain when `1T` can retreat spill-free to `b256`. Phase 3 will verify whether this crossover holds or shifts on the `300 W` `188 SM` Max-Q.

---

## 5. `2 × 6 = 12` $S_3$ A/B/C Production Overhead & Inline `std::memcmp` Replay (Production Rigor / `H5` Partial) `[M]`/`[V]`

Archived in [`results/phase2_abc_overhead_rtx5090.json`](../results/phase2_abc_overhead_rtx5090.json). Exact $S_3$ permutations (`{ABC, BCA, CAB, ACB, BAC, CBA} × 2`) comparing `Stage A` (32 B DP ring-buffer + `k_confirm_cycles`), `Stage B` (DP counter + `k_confirm_cycles`), and `Stage C` (bare walk). Sign convention: $\Delta_{\mathrm{med}} = 100 \cdot (\mathrm{med}_A - \mathrm{med}_C)/\mathrm{med}_C$ (positive = Stage A faster; negative = Stage A slowdown), paired 99% bootstrap CI on mean relative difference $\overline{\delta}$:

| Curve & Champion Engine | Stage A (`G it/s`, `CV%`) | Stage B (`G it/s`, `CV%`) | Stage C (`G it/s`, `CV%`) | Stage A vs. C $\Delta_{\mathrm{med}}$ / $\overline{\delta}$ (99% CI) | Sign $S/12$ ($p$) | Inline 32 B `memcmp` | `dp_overflow` |
|---|---:|---:|---:|---|---:|---:|---:|
| **NIST P-384** (`p384_1t_solinas`, `b512_k2_m8`) | `0.1383` (`1.89%`) | `0.1380` (`1.46%`) | `0.1368` (`1.61%`) | **`+1.09%`** / `+0.99%` `[-0.54%, +2.52%]` | `9/12` (`0.1460`) | **`64 / 64` PASS** | **`0`** |
| **Ed448** (`ed448_1t_karatsuba`, `b256_k2_m12`) | `0.1094` (`2.31%`) | `0.1089` (`1.01%`) | `0.1090` (`1.30%`) | **`+0.37%`** / `+0.26%` `[-1.85%, +2.14%]` | `6/12` (`1.0000`) | **`64 / 64` PASS** | **`0`** |
| **BLS12-381 $\mathbb{G}_1$** (`bls381_1t_cios_w4_z6`, `b256_k2_m16`) | `0.0728` (`1.67%`) | `0.0734` (`3.98%`) | `0.0735` (`1.48%`) | **`-0.95%`** / `-1.39%` `[-3.33%, +0.19%]` | `3/12` (`0.1460`) | **`64 / 64` PASS** | **`0`** |

**Production Overhead & `H5` Stability Finding:** Real 32-byte coalesced DP ring-buffer writes + 2-hit Brent filter + active `k_confirm_cycles` show **no statistically significant slowdown** on any curve (`p_sign >= 0.146`, all 99% CIs span `0%`): `+1.09%` on P-384 (Stage A faster), `+0.37%` on Ed448 (Stage A faster), and `-0.95%` on BLS12-381 (`0.95%` median / `1.39%` mean slowdown, 99% CI `[-3.33%, +0.19%]`, max median slowdown `< 1.0%`, $|\Delta_{\mathrm{med}}| \le 1.09\%$), with `dp_overflow = 0` and **`192/192` inline + `384/384` Gate 2 bit-exact 32-byte `std::memcmp` DP replays**. Under the `33 W` laptop power cap, `2/9` A/B/C variants (`ed448_stage_a = 2.31%`, `bls381_stage_b = 3.98%`) and `2/11` walk variants (`2.15%`, `2.57%`) exceed `H5`'s `CV < 2%` stability threshold — formally recorded as `H5: Preliminary Inconclusive` in §9.

---

## 6. Direct Empirical $\mathbb{Z}/2$ vs. $\mathbb{Z}/6$ Cycle-Law Experiment (`H4`) `[M]`

Archived in [`results/phase2_cycles_z2_vs_z6_rtx5090.json`](../results/phase2_cycles_z2_vs_z6_rtx5090.json). Using the identical `12×u32` Blackwell walk framework with 128-bit SplitMix64 independent random jump tables (`build_*_jump_table`) and unified 1-bit deferred escape (`(sigma != +1) && (next_s == s)`, eliminating both 2-cycles and $\mathbb{Z}/6$ 3-cycles):

| Curve & Symmetry | $K$ | Total Ops | `len2` | `len3` | Obs `len4` | Exp `len4` (Finite-$K$) | Exact Poisson $p$ | `len>4` | Empirical $\mathbb{Z}/2 / \mathbb{Z}/6$ Ratio (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **P-384 ($\mathbb{Z}/2$)** | `64` | `1.010e9` | `0` | `0` | `62,332` | `62,627.50` | `0.2384` | `2,047` | **`8.907×`** `[8.690×, 9.130×]` |
| **P-384 ($\mathbb{Z}/2$)** | `128` | `1.010e9` | `0` | `0` | `15,425` | `15,536.44` | `0.3736` | `264` | **`8.739×`** `[8.319×, 9.181×]` |
| **P-384 ($\mathbb{Z}/2$)** | `256` | `1.204e9` | `0` | `0` | `4,603` | `4,609.94` | `0.9264` | `27` | **`9.262×`** `[8.443×, 10.160×]` |
| **P-384 ($\mathbb{Z}/2$)** | `1,024` | `2.504e9` | `0` | `0` | `609` | `597.65` | `0.6531` | `0` | **`11.073×`** `[8.402×, 14.592×]` |
| **P-384 ($\mathbb{Z}/2$)** | `4,096` | `6.502e9` | `0` | `0` | `100` | `96.92` | `0.7810` | `0` | **`10.057×`** `[5.643×, 17.924×]` |
| **P-384 ($\mathbb{Z}/2$)** | `16,384` | `1.201e10` | `0` | `0` | `11` | `11.18` | `1.0000` | `0` | **`11.000×`** `[1.420×, 85.204×]` |
| **BLS12-381 ($\mathbb{Z}/6$)** | `64` | `1.010e9` | `0` | `0` | `6,998` | `7,101.35` | `0.2219` | `75` | *(denominator above)* |
| **BLS12-381 ($\mathbb{Z}/6$)** | `128` | `1.010e9` | `0` | `0` | `1,765` | `1,744.11` | `0.6233` | `4` | *(denominator above)* |
| **BLS12-381 ($\mathbb{Z}/6$)** | `256` | `1.204e9` | `0` | `0` | `497` | `514.87` | `0.4457` | `3` | *(denominator above)* |
| **BLS12-381 ($\mathbb{Z}/6$)** | `1,024` | `2.504e9` | `0` | `0` | `55` | `66.49` | `0.1717` | `0` | *(denominator above)* |
| **BLS12-381 ($\mathbb{Z}/6$)** | `4,096` | `8.502e9` | `0` | `0` | `13` | `14.08` | `0.9111` | `0` | *(denominator above)* |
| **BLS12-381 ($\mathbb{Z}/6$)** | `16,384` | `1.201e10` | `0` | `0` | `1` | `1.24` | `1.0000` | `0` | *(denominator above)* |
| **Ed448 ($\mathbb{Z}/2$ val.)** | `256 / 1024 / 4096` | `1.01 / 2.01 / 5.01e9` | `0` | `0` | `3641 / 453 / 84` | `3858.8 / 479.0 / 74.6` | `0.0004 / 0.2425 / 0.3037` | `29 / 0 / 0` | *(independent $\mathbb{Z}/2$ check)* |

- **Global Invariants:** `total_len2 = 0`, `total_len3 = 0`, `total_suspect_overflow = 0` across **all `15` runs (`58.49 billion` [`58,492,780,544`] ops)**, with `37` total Brent 2-hit false positives rejected (`6.3 × 10^{-10}`/op; `0` at `K <= 256`).
- **Pearson $\chi^2$ Goodness-of-Fit (`df = 6`, finite-$K$ deferred-escape law):**
  - **NIST P-384 ($\mathbb{Z}/2$):** $\chi^2 = \mathbf{2.521}$ (**$p = 0.8661$**)
  - **BLS12-381 $\mathbb{G}_1$ ($\mathbb{Z}/6$):** $\chi^2 = \mathbf{4.491}$ (**$p = 0.6105$**)
  - *(Note on Ed448 validation: `K=1024` and `K=4096` match theory cleanly with `p = 0.2425 / 0.3037`, while `K=256` showed a single downward fluctuation of `3,641` vs. `3,858.8`, `p = 0.000418`; Phase 3 will re-check Ed448 `K=256` with an independent jump-table seed.)*
- **Pooled Direct Empirical $\mathbb{Z}/2 / \mathbb{Z}/6$ 4-Cycle Ratio:** $c_{\mathbb{Z}/2} = 0.24880$ (theory `0.25000`), $c_{\mathbb{Z}/6} = 0.02744$ (theory `0.02778`), **ratio = `9.0656×` (`95% CI [8.8736×, 9.2617×]`)** — exact theory (`9.0000×`) lies right in the center of the 95% CI!
- **Engineering Diagnostic Note (`[M]`/`[D]`):** An initial run using an arithmetic-progression jump table ($R_s = P_0 + s\Delta$) immediately failed $\chi^2$ (`p = 0.0000`) because $R_a - R_b + R_c - R_d = \mathcal{O}$ whenever $d = c + a - b$, inflating 4-cycles from $\Theta(1/K^2)$ to $\Theta(1/K)$ (`3,289×` excess at $K = 16{,}384$). Replacing $R_s$ with independent 128-bit SplitMix64 random scalars immediately restored $\chi^2$ alignment (`p = 0.8661` / `0.6105`).

---

## 7. Live End-to-End GPU Pollard Kangaroo Solves (`65 / 65` Offline-Verified) `[M]`/`[V]`

Archived in [`results/phase2_kangaroo_rtx5090.json`](../results/phase2_kangaroo_rtx5090.json) and independently verified from JSON hex coordinates alone (`g_x_hex`, `g_y_hex`, `q_x_hex`, `q_y_hex`, `d_hex`) by [`scripts/verify_kangaroo_keys.py`](../scripts/verify_kangaroo_keys.py) (zero `assert` statements; verified under WSL `python3`, WSL `python3 -O`, Windows `python`, and Windows `python -O`):

| Group | Curve & Verification Domain | Engine (`MODE_KANGAROO`) | Solved / Total | Kangaroos (`m`) | `dp_bits` | Mean Ops (`× 2√W`) | Total Wall Time (Min–Max/Key) | `dp_overflow` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`nist_p384_56bit`** | NIST P-384 (`[d]G == Q`) | `p384_1t_solinas` (`b512_k2_m3`) | **`50 / 50`** | `125,952` | `9` | `6.207e8` (`1.156×`) | `146.55 s` (`0.28–9.04 s`) | **`0`** |
| **`nist_p384_64bit`** | NIST P-384 (`[d]G == Q`) | `p384_1t_solinas` (`b512_k2_m6`) | **`5 / 5`** | `251,904` | `13` | `1.527e10` (`1.778×`) | `581.96 s` (`52.95–169.37 s`) | **`0`** |
| **`ed448_64bit`** | **Native Edwards448** (`[d]B_Ed == Q_Ed` + SW birational map) | `ed448_1t_karatsuba` (`b256_k2_m8`) | **`5 / 5`** | `167,936` | `13` | `1.346e10` (`1.567×`) | `648.63 s` (`79.45–183.45 s`) | **`0`** |
| **`bls12_381_64bit`** | BLS12-381 $\mathbb{G}_1$ (`[d]G_1 == Q_1`) | `bls381_1t_cios_w4` (`b256_k2_m8`) | **`5 / 5`** | `167,936` | `13` | `1.323e10` (`1.540×`) | `1,078.67 s` (`141.74–304.67 s`) | **`0`** |

*(During trials 1–20 of `nist_p384_56bit` before thermal equilibrium settled into the `33 W` laptop power ceiling, `p384_1t_solinas` Kangaroo sustained **`0.386–0.437 G it/s`** on `82` SMs, solving 56-bit P-384 keys in `0.28–2.97 s`.)*

---

## 8. Direct Same-GPU 1:1 Benchmark vs. `aburan28/rho-blackwell` P-384 (`W=16`) `[M]`

Archived in [`results/phase2_buran_p384_1to1_rtx5090.json`](../results/phase2_buran_p384_1to1_rtx5090.json), executed via reusable pinned script [`scripts/run_phase2_aburan_p384.sh`](../scripts/run_phase2_aburan_p384.sh) (`aburan28/rho-blackwell@8b524a0315711793bfc690611a99e069f11a6a4a`, `ARCH=sm_120`, `NIST_PTX=1`, `./nist/bench 256 rho 16 384`, 1 Hz NVML sliced strictly to the pure P-384 `k_rho` window):

| Implementation (Same RTX 5090 Laptop, `82 SM`, `sm_120`) | Regs / Thr | Local Stack / Spills | Dynamic SMEM | Active Warps/SM | Sustained Rate | Mean Power / SM Clock | Efficiency | Same-GPU Speedup (Rate / Perf/W) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`aburan28/rho-blackwell` (`k_rho<P384, W=16>`)** `[M]` | `255` | `2,592 B` (`36 B` st / `44 B` ld) | `0 B` | `8` (`16.7%`) | `0.0250 Gstep/s` (`82.5 s`) | `33.03 W` / `315.6 MHz` | `0.76 M/s/W` | `1.000×` / `1.000×` |
| **Ours `P5-2T` Solinas (`b512_k2_m12`, Stage A)** `[M]` | **`110`** | **`0 B` / `0 B`** | `21,504 B` | **`16` (`33.3%`)** | **`0.1038 G it/s`** (`43.5 s`) | `32.77 W` / `427.2 MHz` | **`3.17 M/s/W`** | **`4.150×`** / **`4.183×`** |
| **Ours `1T-P4` Solinas (`b512_k2_m8`, Stage A)** ★ `[M]` | **`128`** | **`0 B` / `0 B`** | `43,008 B` | **`16` (`33.3%`)** | **`0.1341 G it/s`** (`37.2 s`) | **`32.71 W` / `313.8 MHz`** | **`4.10 M/s/W`** | **`5.363×`** / **`5.416×`** |

- Both `Ours 1T-P4 Solinas` and `Ours P5-2T Solinas` ran full `Stage A` (32 B coalesced DP writes, `dp_overflow = 0`, inline `64/64` `std::memcmp` PASS) at virtually **identical power (`32.71` vs. `33.03 W`) and SM clock (`313.8` vs. `315.6 MHz`)** as `aburan28`, delivering a **`5.363×` throughput (`5.416×` perf/W)** same-GPU advantage — more than double Gate 2's `< 2.5×` `ncu`-diagnostic trigger (`ncu` rescue diagnostic not required).
- For reference, `aburan28` reported `0.438 Gstep/s` (`W=16`) and `0.548 Gstep/s` (`W=32`) on a `600 W` `188 SM` RTX PRO 6000 Server Edition `[S]`; Phase 3 will execute the identical pinned script [`scripts/run_phase2_aburan_p384.sh`](../scripts/run_phase2_aburan_p384.sh) head-to-head in `2 × 6 = 12` permutations on our `300 W` `188 SM` RTX PRO 6000 Max-Q.

---

## 9. Preliminary Hypothesis Ledger (`H1`–`H5`, Strictly per Frozen `PLAN_PAPER3.md` §2)

> **Taxonomy & Priority Rule (`PLAN_PAPER3.md` §2):** Final verdicts are issued **only after Phase 3** from the strictly disjoint set `{Refuted, Supported, Inconclusive}` using global priority `(1) Refuted -> (2) Supported -> (3) Inconclusive`. All Phase 2 entries below are **preliminary (`82 SM`, `33 W` OEM cap)**; clock-dependent compute/L2 trade-offs will be re-evaluated at `300 W` on `188 SM` Max-Q in Phase 3.

| Hypothesis (`PLAN_PAPER3.md` §2) | Gate 2 Preliminary Verdict (`RTX 5090 Laptop`, `82 SM`, `33 W`) | Phase 3 Finalization Plan (`RTX PRO 6000 Max-Q`, `188 SM`, `300 W`) |
|---|---|---|
| **`H1` (Field arithmetic: `H1a` + `H1b`)** | **Preliminary `Refuted` (composite on `82 SM`):** `H1a` (`128-128-128` vs. Solinas) **`Refuted`** (`-15.90%`, `0/12`, empirically adopting faster zero-`IMAD` FIPS 186-4 Solinas `+18.91%`, `12/12`); `H1a` vs. CIOS **`Supported`** (`+57.84% >= +35%`, `12/12`; Solinas vs. CIOS `+87.69%`). `H1b` (Ed448 Karatsuba vs. `224-224`): `1T` **`Supported`** (`+35.04%` `mul`, `+14.81% >= +10%` walk, `12/12`), `2T` **`Inconclusive`** (`+6.74% < +10%` walk threshold, `12/12`) `[M]` | Re-run full `2 × 6 = 12` walk showdown on `300 W` Max-Q |
| **`H2` (`P5-2T` vs. `1T-P4`: `H2-P384/Ed448/BLS381`)** | **Preliminary `Refuted` (all 3 sub-hypotheses on throughput, `82 SM`, `33 W`):** `H2-P384` (`-25.56%`), `H2-Ed448` (`-15.46%`, narrowed from `-35.4%` in Phase 1 `mul`), `H2-BLS381` (`-26.44%`), all `0/12`; static `<= 128` regs (`110/127/115`) & `0 B` spill criteria **PASS** (`P5-2T` eliminates `b512` spills & halves BLS SMEM) `[M]` | Re-test at `300 W` on `188 SM` Max-Q + `ncu` warp-stall / MIO breakdown |
| **`H3` (P-384 1:1 vs. `aburan28`)** | **Preliminary `Supported` (`82 SM` single-run: `5.363× >= 3.0×`, `5.416×` perf/W):** `0.1341` vs. `0.0250 Gstep/s` at matched `33 W` / `314–316 MHz` (`P5-2T`: `4.150×`); **Pending Phase 3** `[M]` | Run `2 × 6 = 12` permutations of [`scripts/run_phase2_aburan_p384.sh`](../scripts/run_phase2_aburan_p384.sh) on `300 W` Max-Q and verify $r_{300\mathrm{W}} \ge 1.370\text{ G it/s}$ + `0.548 Gstep/s` (`W=32` `[S]`) |
| **`H4` (`H4a` 4-cycle ratio + `H4b` L2 hit rate)** | **`H4a` `Supported`** (`K=64/128/256`: `8.91×`, `8.74×`, `9.26×` all in `[7.5×, 10.5×]`; pooled `9.0656× [8.874×, 9.262×]`, `len2=len3=0`, $\chi^2$ `p=0.866/0.611`); **`H4b` Pending (Phase 3)** `[M]` | Capture mandatory `ncu` `lts__t_sector_hit_rate.pct` (`>= 90%` Supported, `< 75%` Refuted) on `188 SM` Max-Q + re-check Ed448 `K=256` with independent seed |
| **`H5` (End-to-end Kangaroo, DP `memcmp`, `dp_overflow=0`, `CV < 2%` on both GPUs)** | **Preliminary `Inconclusive` (`82 SM`):** `100%` functional rigor PASS (`65/65` offline-verified Kangaroo solves, `576/576` 32 B `memcmp` replays, `dp_overflow=0`, fail-loud `0`-DP; A/B/C overhead indistinguishable from `0%`, `p >= 0.146`), **but `CV >= 2.0%`** on `2/11` walk (`2.15%`, `2.57%`) and `2/9` A/B/C (`2.31%`, `3.98%`) variants under `33 W` mobile OEM cap + `188 SM` & `50/50` 56b Ed448/BLS12-381 Kangaroo pending `[M]`/`[V]` | Extended thermal warmup + verify `CV < 2%` on `300 W` `188 SM` Max-Q + `300 s` burn-in + `50/50` 56-bit Kangaroo on Ed448/BLS12-381 + `5/5` 64-bit on `188 SM` |

*(Note: BLS12-381 `w=4` vs. `w=5` SMEM inversion selection (`+19.44%` `1T` / `+20.24%` `2T`, `12/12`) resolves **Risk `R2`** from `PLAN_PAPER3.md` §7 rather than a separate hypothesis.)*
