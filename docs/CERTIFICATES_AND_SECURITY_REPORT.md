# Formal ECPP Primality Certificates, Exact CM Discriminants, and Cryptanalytic Security Bounds (Paper #3)

**Status:** **COMPLETE — `8 / 8` Core Curve Primes Formally Proved (`0` MR-50 Remaining), `3 / 3` Exact Fundamental CM Discriminants Unconditionally Proved, and IEEE TIFS Table VI Cryptanalytic Security Bounds Archived**  
**Archived Artifacts:**
- Certificates JSON: [`results/phase2_primality_cm_certs.json`](../results/phase2_primality_cm_certs.json) (generated single-threaded via PARI/GP `2.15.4` in `0.63 s` by [`scripts/prove_primality_ecpp.py`](../scripts/prove_primality_ecpp.py))
- Independent Zero-Dependency Verifier: [`scripts/verify_primality_certs.py`](../scripts/verify_primality_certs.py) (pure Python stdlib, `0` `ast.Assert`, **`77,262` runtime checks, `0` failed**, identical PASS under `python` and `python -O` on Windows and WSL, read-only `[ARCHIVE MATCH]`)
- Security Bounds JSON & Model: [`results/phase2_security_bounds.json`](../results/phase2_security_bounds.json) generated & verified by [`scripts/security_bounds_model.py`](../scripts/security_bounds_model.py) (`0` `ast.Assert`, `68` runtime checks, `0` failed, read-only `[ARCHIVE MATCH]`, auto-ready for Phase 3 `--maxq-walks`)

> **Epistemic Discipline (per [`docs/PLAN_PAPER3.md`](PLAN_PAPER3.md)):**
> - **`[M]`** (*Measured*) — directly measured on target GPU and read from archived Phase 2 JSON logs (`phase2_walks_rtx5090_laptop.json`, `phase2_kangaroo_rtx5090.json`);
> - **`[V]`** (*Verified*) — formally proved via deterministic algebraic / ECPP / $N \pm 1$ certificates and independently re-verified in pure Python stdlib;
> - **`[D]`** (*Derived*) — exact closed-form cryptanalytic cost derived from `[M]`/`[V]` inputs with explicit DP-tail modeling;
> - **`[E]`** (*Estimated*) — algebraic scaling brackets for the unmeasured Phase 3 `188 SM / 300 W` Max-Q slot (zero fabricated measured values).

---

## 1. Formal Primality Certificates (`8 / 8` Core Curve Primes + `3` CM Prime Factors) `[V]`

In Phase 0 ([`results/phase0_curve_verification.json`](../results/phase0_curve_verification.json)), `p_448` (BLS $N+1$) and `r_255` (recursive Pratt $N-1$) already had formal deterministic proofs, while the remaining 6 core curve primes (`p_384`, `n_384`, `twist_384`, `l_448`, `twist_448`, `p_381`) were honestly labeled `probable_prime_mr50`. We now close **100% of those gaps** with formal Atkin–Morain ECPP certificates, and additionally ECPP-certify the 3 large prime factors (`p384_cm_q2`, `p384_cm_q3`, `ed448_cm_q443`) needed to prove exact square-freeness of the fundamental CM discriminants of NIST P-384 and Ed448.

| Parameter | Curve & Role | Bits | Proof Method `[V]` | ECPP Steps | Terminal Base Proof | Verifier Status |
|---|---|---:|---|---:|---|---|
| **`p_384`** | NIST P-384 field prime | `384` | **Atkin–Morain ECPP** | `13` | `45b` recursive Pratt $N-1 \to$ trial div ($\le 10^8$) | **PASS** `[V]` |
| **`n_384`** | NIST P-384 group order | `384` | **Atkin–Morain ECPP** | `16` | `52b` recursive Pratt $N-1 \to$ trial div ($\le 10^8$) | **PASS** `[V]` |
| **`twist_384`** | NIST P-384 twist order $2(p+1)-n$ | `385` | **Atkin–Morain ECPP** | `16` | `36b` recursive Pratt $N-1 \to$ trial div ($\le 10^8$) | **PASS** `[V]` |
| **`p_448`** | Ed448 Goldilocks field prime | `448` | **Deterministic BLS $N+1$** *(Phase 0)* | — | $F_1 = 2^{224}\cdot 3 > \sqrt{p}+1$, $(P,Q,D)=(3,-1,13)$ | **PASS** `[V]` |
| **`l_448`** | Ed448 prime subgroup order | `446` | **Atkin–Morain ECPP** | `16` | `47b` recursive Pratt $N-1 \to$ trial div ($\le 10^8$) | **PASS** `[V]` |
| **`twist_448`** | Ed448 twist prime factor $q_{447}$ ($h=4$) | `447` | **Atkin–Morain ECPP** | `18` | `44b` recursive Pratt $N-1 \to$ trial div ($\le 10^8$) | **PASS** `[V]` |
| **`p_381`** | BLS12-381 $\mathbb{G}_1$ field prime | `381` | **Atkin–Morain ECPP** | `11` | `44b` recursive Pratt $N-1 \to$ trial div ($\le 10^8$) | **PASS** `[V]` |
| **`r_255`** | BLS12-381 $\mathbb{G}_1$ subgroup order | `255` | **Recursive Pratt $N-1$** *(Phase 0)* | — | Witness $a=7$, subcert for `254760293` $\to$ trial div | **PASS** `[V]` |
| *`p384_cm_q2`* | *P-384 CM discriminant factor $q_2$* | `98` | **Atkin–Morain ECPP** | `1` | Recursive Pratt $N-1 \to$ trial div ($\le 10^8$) | **PASS** `[V]` |
| *`p384_cm_q3`* | *P-384 CM discriminant factor $q_3$* | `265` | **Atkin–Morain ECPP** | `6` | Recursive Pratt $N-1 \to$ trial div ($\le 10^8$) | **PASS** `[V]` |
| *`ed448_cm_q443`* | *Ed448 CM discriminant factor $q_{443}$* | `443` | **Atkin–Morain ECPP** | `14` | `52b` recursive Pratt $N-1 \to$ trial div ($\le 10^8$) | **PASS** `[V]` |
| **TOTAL** | **`8/8` Core Primes + `3` CM Factors** | — | **`9` ECPP + `2` $N\pm 1$ = `11/11` Formal** | **`90 + 21 = 111`** | **100% grounded to exact trial division $\le 10^8$** | **`77,262/77,262` PASS** |

### Soundness of Independent Pure-Python ECPP Verification (`scripts/verify_primality_certs.py`) `[V]`
For every step $(N_i, t_i, s_i, m_i, q_i, a_i, b_i, P_i)$ across all 111 ECPP steps, the verifier checks using pure Python integer arithmetic (no PARI/GP dependency, no floating-point rounding):
1. **Chain & Curve Validity:** $N_i = q_{i-1}$, $N_i > 3$, $\gcd(N_i, 6) = 1$, $\gcd(4a_i^3 + 27b_i^2, N_i) = 1$, $P_i \in [0, N_i)^2$ lies on $y^2 \equiv x^3 + a_i x + b_i \pmod{N_i}$, $m_i = N_i + 1 - t_i = s_i q_i$, $t_i^2 < 4 N_i$, $q_i < N_i$.
2. **Exact Integer Goldwasser–Kilian Bound ($q_i > (N_i^{1/4} + 1)^2$):** Verified with zero floating point via the exact algebraic equivalence $q_i > 1 \wedge (q_i + 1)^2 > N_i \wedge ((q_i - 1)^2 + N_i)^2 > 4(q_i + 1)^2 N_i$.
3. **Strict Affine Ring Arithmetic over $\mathbb{Z}/N_i\mathbb{Z}$:** Every non-canceling inversion inside $Q_i = [s_i]P_i$ and $R_i = [q_i]Q_i$ explicitly enforces $\gcd(\text{denom}, N_i) = 1$, and doubling enforces $y_1 \equiv y_2 \pmod{N_i}$. Consequently, $Q_i$ is affine (hence $Q_i \not\equiv \mathcal{O} \pmod p$ for **every** prime factor $p \mid N_i$) while $R_i = \mathcal{O} \pmod{N_i}$ (hence $[q_i](Q_i \bmod p) = \mathcal{O}_p$ for every $p \mid N_i$), forcing $q_i \mid \#E(\mathbb{F}_p) \le (\sqrt{p} + 1)^2$ and therefore $p > \sqrt{N_i}$ for every prime divisor $p \mid N_i$.
4. **Zero-Heuristic Termination:** Unlike standard PARI verification (which stops at BPSW below $2^{64}$), every chain terminates in an embedded recursive deterministic Pratt $N-1$ certificate verified all the way down to exact trial division ($\le 10^8$).

---

## 2. Exact Fundamental CM Discriminants & Automorphism Groups (`3 / 3` Curves) `[V]`

For each ordinary curve $E/\mathbb{F}_p$ with Frobenius trace $t = p + 1 - \#E(\mathbb{F}_p)$ and Frobenius discriminant $\Delta = t^2 - 4p = D_{\mathrm{CM}} \cdot f^2 < 0$, we establish the **exact** fundamental CM discriminant $D_{\mathrm{CM}}$ and conductor $f$ with **zero unproved cofactors**:

| Curve | Frobenius Trace $t$ | $|\Delta| = 4p - t^2$ | Conductor $f$ | Exact Fundamental $D_{\mathrm{CM}}$ (`bits`) | Proven Square-Free Factorization of $|D_{\mathrm{CM}}|$ `[V]` | $j(E)$ | $\mathrm{Aut}(E)$ / GLV | SafeCurves $|D_{\mathrm{CM}}| > 2^{100}$ |
|---|---|---:|---:|---|---|---|---|---|
| **NIST P-384** (`secp384r1`) | `190b` (`+1.388e57`) | `386b` ($\Delta \equiv 1 \bmod 4$) | `1` | $D_{\mathrm{CM}} = \Delta$ (**`386b`**) | $17299349\text{ (25b, trial)} \times q_2\text{ (98b, ECPP)} \times q_3\text{ (265b, ECPP)}$ | $\notin \{0, 1728\}$ | **$\mathbb{Z}/2$** (negation only; no GLV) | **PASS** (`386b > 100b`) |
| **Ed448 Goldilocks** (RFC 7748/8032) | `225b` (`+2.831e67`) | `450b` ($\Delta/4 \equiv 1 \bmod 4$) | `2` | $D_{\mathrm{CM}} = \Delta / 4$ (**`448b`**) | $5 \times 7 \times q_{443}\text{ (443b, ECPP)}$ | $\notin \{0, 1728\}$ | **$\mathbb{Z}/2$** (negation only; no GLV) | **PASS** (`448b > 100b`) |
| **BLS12-381 $\mathbb{G}_1$** | `64b` (`-1.513e19`, $t=u+1$) | `383b` ($\Delta \equiv 1 \bmod 4$) | `191b` exact integer $\frac{(1-u)(2u^2-1)}{3}$ | $D_{\mathrm{CM}} = \mathbf{-3}$ (**`2b`**) | Exact identity $\Delta = -3 f^2$ (`3` prime) | **`0`** | **$\mathbb{Z}/6$** (full GLV $\phi(x,y)=(\beta x, y)$) | Intentionally CM ($D=-3$) |

**Cryptanalytic Consequence `[V]`/`[D]`:** Both NIST P-384 (`|D_CM| = 386` bits) and Ed448 (`|D_CM| = 448` bits) have huge, unconditionally square-free fundamental CM discriminants and non-special $j$-invariants, rigorously proving that only trivial negation ($\mathrm{Aut}(E) = \{\pm 1\} \cong \mathbb{Z}/2$, $\sqrt{2}\times$ Pollard $\rho$ speedup) is available. Conversely, BLS12-381 $\mathbb{G}_1$ has exact $j = 0, D_{\mathrm{CM}} = -3$, yielding $\mathrm{Aut}(E) \cong \mathbb{Z}/6$ ($\sqrt{6}\times$ Pollard $\rho$ orbit reduction, `1.29` bits beyond $\mathbb{Z}/2$).

---

## 3. Cryptanalytic Security Bounds (IEEE TIFS Table VI) `[M]`/`[D]`

All throughput, power, efficiency, and Kangaroo overhead constants below are extracted **directly** by [`scripts/security_bounds_model.py`](../scripts/security_bounds_model.py) from archived Phase 2 `[M]` JSONs (`results/phase2_walks_rtx5090_laptop.json` and `results/phase2_kangaroo_rtx5090.json`).

### 3.1 Archived `[M]` Hardware Baselines & Kangaroo DP-Tail Calibration

> **Hardware Power-Cap Note `[M]`:** All steady-state Phase 2 measurements ran on an **NVIDIA GeForce RTX 5090 Laptop GPU (`82 SM`, `64 MiB` L2, `sm_120`)** under its OEM **`33.0 W` SW Power Cap** (`366–440 MHz` SM clock, `65 °C`). We therefore report both raw throughput (`G it/s`) and directly NVML-measured energy efficiency (**`M it/s/W`**); pre-throttle burst Kangaroo on `nist_p384_56bit` reached **`0.43686 G it/s`** `[M]` before thermal settling.

| Curve | Champion Stage A Engine (`rho`) `[M]` | Stage A Median (`G it/s`) `[M]` | NVML Power / Clk `[M]` | Efficiency (`M it/s/W`) `[M]` | 64-Bit Kangaroo Group (`n=5`, `m`, `d=13`) `[M]` | Kangaroo Median (`G it/s`) `[M]` | Raw Ratio ($\times 2\sqrt{W}$) `[M]` | DP Tail Share (`m·2^d`) `[D]` | Calibrated $c_{\mathrm{emp}}$ (Pre-Tail) `[M]`/`[D]` |
|---|---|---:|---|---:|---|---:|---:|---:|---:|
| **NIST P-384** | `p384_1t_solinas` (`b512_k2_m8`) | **`0.141741`** | `32.91 W` / `366 MHz` | **`4.3074`** | `nist_p384_64bit` (`m=251,904`) | `0.13022` | `1.7777` | `13.51%` | **`1.5375`** *(56b `n=50`: **`1.0360`**)* |
| **Ed448** | `ed448_1t_karatsuba` (`b256_k2_m12`) | **`0.109138`** | `32.92 W` / `381 MHz` | **`3.3153`** | `ed448_64bit` (`m=167,936`) | `0.10382` | `1.5675` | `10.22%` | **`1.4074`** |
| **BLS12-381 $\mathbb{G}_1$** | `bls381_1t_cios_w4_z6` (`b256_k2_m16`) | **`0.073505`** | `33.02 W` / `440 MHz` | **`2.2264`** | `bls12_381_64bit` (`m=167,936`) | `0.06130` | `1.5405` | `10.40%` | **`1.3803`** |

*(On our high-sample `n=50` 56-bit P-384 suite `nist_p384_56bit` [`m=125,952, d=9`], subtracting the exact DP tail $m \cdot 2^9 = 64.49\text{M}$ ops (`10.39%` of mean ops) yields $c_{\mathrm{emp}} = \mathbf{1.0360}$, within `3.6%` of van Oorschot–Wiener's exact `1.000` theoretical constant!)*

### 3.2 Table VI-A: Full-ECDLP Classical Pollard $\rho$ Security Bounds `[M]`/`[D]`

Using $E[\text{ops}_\rho] = \sqrt{\pi n / (2 |G|)}$ with exact `[V]` automorphism order $|G|$ and exact `[M]` Stage A efficiency $\eta = R/P$:

| Curve | Subgroup $\log_2 n$ (Free Bits) | $|G|$ | Expected $\rho$ Ops ($\log_2$ / Sci) `[D]` | RTX 5090 Laptop (`33 W`) GPU-Years `[D]` | `100,000`-GPU Cluster Years `[D]` | Total Energy (`MWh` @ `[M]` `M/s/W`) `[D]` | Security Margin vs. BLS12-381 $\mathbb{G}_1$ `[D]` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **NIST P-384** (`secp384r1`) | `384.000` (`384`) | `2` ($\mathbb{Z}/2$) | **`2^{191.83}`** (`5.563e+57`) | `1.244e+42 yr` | `1.244e+37 yr` | `3.588e+41 MWh` | **`+65.36` bits (`4.79 × 10^{19}×`)** |
| **Ed448 Goldilocks** (full $\ell_{448}$) | `446.000` (`445`* clamped) | `2` ($\mathbb{Z}/2$) | **`2^{222.83}`** (`1.195e+67`) | `3.469e+51 yr` | `3.469e+46 yr` | `1.001e+51 MWh` | **`+96.36` bits (`1.04 × 10^{29}×`)** |
| **BLS12-381 $\mathbb{G}_1$** | `254.857` (`255`) | **`6`** ($\mathbb{Z}/6$) | **`2^{126.46}`** (`1.172e+38`) | `5.051e+22 yr` | `5.051e+17 yr` | `1.462e+22 MWh` | `0.00` bits *(baseline; **`-1.36` bits below P-256 `2^{127.83}`**)* |

**\*Explicit Ed448 RFC 8032 §5.2.5 Clamping Note `[V]`/`[D]`:** RFC 8032 clears bits `0..1` (cofactor $h=4$), sets bit `447 = 1`, and clears bits `448..455`, confining every clamped secret scalar to $s = 2^{447} + 4k$ with $k \in [0, 2^{445} - 1]$ (**`445` free secret bits**, half the `446`-bit prime subgroup $\ell_{448}$). Idealized birthday collision on a `2^{445}` space with $\mathbb{Z}/2$ symmetry would be `2^{222.33}` ops (`-0.50` bits), while actual full-subgroup Pollard $\rho$ pays **`2^{222.83}`** ops and Galbraith–Pollard–Ruprai (2010) $\mathbb{Z}/2$ interval Kangaroo on $W = 2^{445}$ pays $1.36 \sqrt{W} = \mathbf{2^{222.94}}$ ops (standard vOW Kangaroo: `2^{223.50}`). All three remain astronomically infeasible classically (`> 10^{46}` years even on `100,000` GPUs).

### 3.3 Table VI-B: Adversary-Tiered Partial-Key-Leak Kangaroo Reach (`E[ops] = c_emp·2√W + m·2^d`) `[M]`/`[D]`

For an attacker recovering a contiguous partial key leak leaving $b$ unknown bits ($W = 2^b$) with $m = N_{\text{GPU}} \cdot m_{\text{GPU}}$ parallel kangaroos and DP threshold $d = \max(8, \lfloor \log_2(0.10 \cdot c_{\mathrm{emp}} \cdot 2\sqrt{W} / m) \rfloor)$ (`32 B`/DP):

| Adversary Tier (`RTX 5090 Laptop 33 W` `[M]`) | Budget Energy (`MWh`) | **NIST P-384** $b_{\max}$ (`emp` / `opt`*) [Min Leak of `384b`] | **Ed448** $b_{\max}$ (`emp` / `opt`*) [Min Leak of `445b`] | **BLS12-381 $\mathbb{G}_1$** $b_{\max}$ (`emp` / `opt`*) [Min Leak of `255b`] | DP Table RAM @ $b_{\max}$ |
|---|---:|---|---|---|---:|
| **Single GPU, 1 day** (`1 GPU × 1 d`) | `0.0008` | **`83.3b`** (`84.7b`) [`>= 300.7b` / `78.3%`] | **`82.8b`** (`83.9b`) [`>= 362.2b` / `81.4%`] | **`81.4b`** (`82.8b`) [`>= 173.6b` / `68.1%`] | `0.06–0.16 GiB` |
| **8-GPU rig, 1 week** (`8 GPU × 7 d`) | `0.044` | **`94.9b`** (`96.3b`) [`>= 289.1b` / `75.3%`] | **`94.4b`** (`95.5b`) [`>= 350.6b` / `78.8%`] | **`93.0b`** (`94.4b`) [`>= 162.0b` / `63.5%`] | `0.45–1.12 GiB` |
| **1,000-GPU cluster, 1 month** (`1k GPU × 30 d`) | `23.7` | **`113.1b`** (`114.4b`) [`>= 270.9b` / `70.6%`] | **`112.6b`** (`113.7b`) [`>= 332.4b` / `74.7%`] | **`111.1b`** (`112.5b`) [`>= 143.9b` / `56.4%`] | `59.8–149.9 GiB` |
| **100,000-GPU state cluster, 1 year** (`100k GPU × 365.25 d`) | `28,849–28,945` | **`133.5b`** (`134.9b`) [`>= 250.5b` / `65.2%`] | **`133.2b`** (`134.1b`) [`>= 311.9b` / `70.1%`] | **`131.7b`** (`133.0b`) [`>= 123.4b` / **`48.4%`**] | `9.1–11.4 TiB` |

*\*`emp` uses each curve's directly measured 64-bit Kangaroo `c_emp` and steady-state Kangaroo rate (`0.130 / 0.104 / 0.061 G it/s`); `opt` is the attacker-favorable sensitivity bound using the `n=50` calibrated `c_emp = 1.0360` and Stage A walk rate (`0.142 / 0.109 / 0.074 G it/s`), shifting $b_{\max}$ by only `+1.0–1.4` bits.*

### 3.4 Table VI-C: Partial-Key Entropy Sweep (`56–128` Unknown Bits) & DP-Tail Parallel Saturation `[D]`

Expected wall-clock times (calibrated `emp` model on `33 W` RTX 5090 Laptop; **`*TAIL*`** marks regimes where the DP tail $m \cdot 2^d$ exceeds `25%` of total operations due to parallel walker saturation):

| Unknown Bits $b$ | **P-384** (`1 GPU` / `8 GPU` / `1k GPU` / `100k GPU`) | **Ed448** (`1 GPU` / `8 GPU` / `1k GPU` / `100k GPU`) | **BLS12-381 $\mathbb{G}_1$** (`1 GPU` / `8 GPU` / `1k GPU` / `100k GPU`) | DP-Tail Physics |
|---:|---|---|---|---|
| **`56b`** | `6.83 s` / `1.29 s`* / `0.50 s`* / `0.50 s`* | `7.69 s` / `1.32 s`* / `0.42 s`* / `0.41 s`* | `12.79 s` / `2.21 s`* / `0.71 s`* / `0.70 s`* | `98–100%` DP-tail wall on `>=1k` GPUs |
| **`64b`** | `1.82 min` / `13.67 s` / `0.60 s`* / `0.50 s`* | `2.05 min` / `15.38 s` / `0.53 s`* / `0.42 s`* | `3.41 min` / `25.58 s` / `0.89 s`* / `0.70 s`* | Matches `[M]` live `1`-GPU means (`1.94 / 2.16 / 3.60 min`) within `6%`! |
| **`72b`** | `29.16 min` / `3.64 min` / `2.12 s` / `0.51 s`* | `32.82 min` / `4.10 min` / `2.28 s` / `0.43 s`* | `54.57 min` / `6.82 min` / `3.80 s` / `0.73 s`* | `96–97%` DP-tail wall on `100k` GPUs |
| **`80b`** | **`7.78 h`** / `58.3 min` / `27.9 s` / `0.75 s`* | **`8.75 h`** / `1.09 h` / `31.5 s` / `0.71 s`* | **`14.55 h`** / `1.82 h` / `52.3 s` / `1.20 s`* | Practical `< 1 day` on **1 GPU** across all 3 curves! |
| **`96b`** | `82.9 d` / `10.4 d` / **`1.99 h`** / `1.17 min` | `93.4 d` / `11.7 d` / **`2.24 h`** / `1.38 min` | `155.2 d` / `19.4 d` / **`3.72 h`** / `2.30 min` | `5.3–8.1%` tail (`d=11..28`); practical `< 4 h` on `1k` GPUs |
| **`112b`** | `58.1 yr` / `7.27 yr` / **`21.2 d`** / `5.01 h` | `65.4 yr` / `8.18 yr` / **`23.9 d`** / `5.90 h` | `108.8 yr` / `13.6 yr` / `39.7 d` / **`9.81 h`** | Practical `< 1 month` on `1k` GPUs for P-384/Ed448 |
| **`128b`** | `14,882 yr` / `1,860 yr` / `14.9 yr` / **`53.4 d`** | `16,750 yr` / `2,094 yr` / `16.7 yr` / **`62.9 d`** | `27,853 yr` / `3,482 yr` / `27.8 yr` / **`104.7 d`** | Practical `< 4 months` on `100k` state cluster (`d=27..28`) |

### 3.5 Critical Practical Security Contrast & Phase 3 Max-Q Slot `[D]`/`[E]`

1. **Asymmetric Full-ECDLP vs. Partial-Leak Exposure:** While **NIST P-384** (`2^{191.83}` ops) and **Ed448** (`2^{222.83}` full / `2^{222.33}` clamped birthday) sit **`65.4–96.4` bits** above **BLS12-381 $\mathbb{G}_1$** (`2^{126.46}` ops, **`1.36` bits below NIST P-256** due to its `254.86`-bit subgroup and $\mathbb{Z}/6$ GLV), **bounded-interval partial-key leakage** ($\le 80$–$96$ unknown bits) is governed purely by our measured GPU throughput: even a single power-capped `33 W` laptop GPU breaks `80`-bit leaks in **`7.8–14.6` hours** on all three curves, and a `100,000`-GPU cluster breaks a BLS12-381 $\mathbb{G}_1$ key whenever **less than half (`>= 123.4` of `255` bits, `48.4%`)** of the scalar leaks!
2. **Phase 3 Workstation Slot (`RTX PRO 6000 Blackwell Max-Q`, `188 SM`, `300 W`, `128 MiB` L2) `[E:parameterized_slot]`:**
   - **Zero fabricated measured numbers** are stored prior to Phase 3 execution.
   - Algebraic `[E]` scaling brackets derived from our `[M]` `82 SM / 33 W` measurements give an iso-clock lower bound of `188/82 = 2.293×` (`0.325 / 0.250 / 0.169 G it/s`, `+2.39` bits in Kangaroo $b_{\max}$) and an iso-efficiency `300 W` upper ceiling of `~9.1×` (`1.292 / 0.995 / 0.668 G it/s`, `+6.38` bits in $b_{\max}$).
   - Once Phase 3 runs on the Max-Q workstation, executing a single command populates the exact measured `188 SM / 300 W` Table VI rows automatically:
     ```bash
     python scripts/security_bounds_model.py \
       --maxq-walks results/phase3_walks_maxq.json \
       --maxq-kangaroo results/phase3_kangaroo_maxq.json \
       --write
     ```

---

## 4. Independent Reproducibility Commands (Read-Only `[ARCHIVE MATCH]`)

```bash
# 1. Verify all 8/8 core curve primality certs + 3/3 exact CM discriminants (pure Python stdlib, 0 asserts)
python3 scripts/verify_primality_certs.py
python3 -O scripts/verify_primality_certs.py

# 2. Verify Table VI cryptanalytic security bounds byte-for-byte against archived JSON (0 asserts)
python3 scripts/security_bounds_model.py
python3 -O scripts/security_bounds_model.py
```
