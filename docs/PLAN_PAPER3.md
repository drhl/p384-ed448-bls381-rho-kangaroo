# Plan główny badań i wdrożenia — Artykuł #3 (`p384-ed448-subwarp-rho`)

**Tytuł roboczy:** *Breaking the 384/448-Bit Register Wall on NVIDIA Blackwell: Sub-Warp Cooperative Arithmetic and Block-Montgomery Pollard $\rho$ / Kangaroo for NIST P-384, Ed448 Goldilocks, and BLS12-381 $\mathbb{G}_1$*  
**Wersja planu:** 1.4 (**Faza 0.2.2** — pełne ujednolicenie protokołu `2 × 6 = 12` zrównoważonych permutacji w całym dokumencie oraz jednoznaczna definicja statystyki głównej: dokładny dwustronny test znaków $S = \sum \mathbb{I}(d_i > 0)$)  
**Docelowe czasopismo:** **IEEE Transactions on Information Forensics and Security (IEEE TIFS — 200 pkt MNiSW)** (`<= 13` stron manuskrypt główny w układzie dwukolumnowym IEEEtran + *Supplemental Material* online + pełna wersja archiwalna na IACR ePrint)  
**Ścieżki zapasowe (MNiSW 2027):** *IEEE Transactions on Parallel and Distributed Systems* (**IEEE TPDS**, `140 -> 200 pkt`) lub *IACR TCHES 2027* (`40 -> 140 pkt`).

> **Dyscyplina epistemiczna (obowiązująca rygorystycznie w całym repozytorium i manuskrypcie):**
> - **`[M]`** (*Measured*) — wynik bezpośrednio zmierzony na sprzęcie docelowym (z pełnym logiem JSON + SHA-256);
> - **`[V]`** (*Verified*) — wynik udowodniony formalnie (deterministyczny dowód algebraiczny / certyfikat pierwszości) lub zweryfikowany testem w Pythonie/CUDA na jawnie określonym zbiorze wejść (zawsze z podaniem dokładnego zakresu weryfikacji — np. nigdy nie używamy `[V]` dla nieskompilowanych liczników PTX, rejestrów ani spilli!);
> - **`[D]`** (*Derived / Design target*) — wynik wyprowadzony ścisłą algebrą/kombinatoryką z `[M]`/`[V]` lub model operacji / cel projektowy przed kompilacją `nvcc`/`ptxas`;
> - **`[E]`** (*Estimated*) — projekcja wydajności lub zasobów GPU z modelu Roofline `sm_120` sprzed kompilacji i pomiaru (zawsze z warunkiem falsyfikacji);
> - **`[S]`** (*Source-reported*) — wartość pochodząca z opublikowanej literatury zewnętrznej (np. Buran & Nguyen, IACR ePrint 2026/2469, commit `8b524a03`).

---

## 1. Teza naukowa, miejsce w trylogii badawczej i cele publikacyjne

### 1.1 Progresja trzech barier sprzętowych NVIDIA Blackwell (`sm_120`)

W nowoczesnych implementacjach GPU ataków Pollard $\rho$ i Pollard Kangaroo dla krzywych eliptycznych nad ciałami pierwszymi (ECDLP) kolejne progi szerokości bitowej ujawniają **trzy jakościowo odmienne bariery mikroarchitektoniczne**:

1. **Bariera #1 — Ściana przepustowości DRAM (małe krzywe / klasyczne układy L2-SoA):** przy pojedynczych krokach afinicznych z buforem prefiksów w pamięci globalnej przepustowość GDDR7 dławi zegar SM i ruch pamięciowy dominuje nad ALU; przełamanie wymaga eliminacji ruchu DRAM przez kooperacyjną inwersję w SMEM (*Zero-DRAM CoopSMEM*).
2. **Bariera #2 — Ściana barier synchronizacyjnych i `IMAD` (krzywe 256-bitowe, np. NIST P-256):** przy przeniesieniu stanu do pamięci L2 (`P4`, 4-SMSP kooperacyjna inwersja z `K_inv = 4` warpami inwersji po 1 na partycję SMSP, `112` rejestrów/wątek, `0 B` spilli) oraz redukcji blokowej Montgomery’ego bez `IMAD` w passie redukcji (`96-96-64`, `62` PTX) na pojedynczym GPU RTX PRO 6000 Blackwell Max-Q (300 W) osiągnięto `5,096 G it/s` w trybie produkcyjnym (`5,523 G it/s` 8 s bare) `[M]`.
3. **Bariera #3 — Ściana pliku rejestrów (krzywe 384/448-bitowe — przedmiot Artykułu #3):** przejście z `8×u32` (`256` b.) na `12×u32` (`384` b. — NIST P-384, BLS12-381 $\mathbb{G}_1$) i `14×u32` (`448` b. — Ed448 Goldilocks) zwiększa rozmiar punktu afinicznego z `64 B` (`16` rej.) do `96 B` (`24` rej.) i `112 B` (`28` rej.), a pełnego akumulatora iloczynu z `16` do `24`–`28` rejestrów `[D]`. Klasyczny model **1 wątek = 1 walker** uderza w sprzętowy limit `255` rejestrów/wątek architektury `sm_120`, wymuszając spadki occupancy do `16,7%` oraz masywne zrzuty do pamięci lokalnej (*local-memory stack spills*).

**Udokumentowany dowód ściany rejestrów w kodzie SOTA `[V:ptxas]`/`[S]`:**  
Statyczny audyt kompilacyjny `ptxas` publicznego kodu `aburan28/rho-blackwell` (commit `8b524a0315711793bfc690611a99e069f11a6a4a`, CUDA 13.1, `sm_120`) wykazał, że `k_rho<P384, W=16>` osiąga **`255` rejestrów/wątek**, **`2 592 B` lokalnej ramki stosu/wątek** oraz jawne **spille `36 B` store / `44 B` load** (`[V:ptxas]`; przy 188 SM × 256 aktywnych wątków = `48 128` wątków sama ramka stosu to `119,0 MiB`, czyli `93%` całej `128 MiB` pamięci L2 Blackwella `[D]`), podczas gdy opublikowana przepustowość na karcie **600 W** Server Edition wynosi zaledwie **`0,438 Gstep/s`** (`W=16`, Round 1) i **`0,548 Gstep/s`** (`W=32`, Round 2) `[S]`.

### 1.2 Cztery główne innowacje Artykułu #3 (z rygorystycznym podziałem dowodów `[V]` vs `[D]`/`[E]`)

1. **Nowy 3-blokowy reduktor Montgomery’ego `128-128-128` bez mnożeń w passie redukcji dla NIST P-384:**
   - *Zweryfikowane w Fazie 0.1 `[V]` (Python, 32-bitowa arytmetyka limbowa):* kongruencja $-p_{384}^{-1} \equiv 1 + 2^{32} + 2^{64} \pmod{2^{128}}$, algorytm 3-blokowej redukcji `768 -> 384` używający **wyłącznie 32-bitowych operacji `add`/`sub` z przeniesieniem (0 mnożeń w pętli redukcji)** w niezmienniku sloppy $[0, 2^{384})$ + bezgałęziowy 1-przebiegowy `csub_p` dający kanoniczny wynik bit-exact $[0, p_{384})$, oraz krótki łańcuch Fermata **`383S + 14M`** (`0` wpisów tablicowych).
   - *Cele i projekcje przed kompilacją CUDA `[D]`/`[E]` (weryfikowane przez `ptxas`/`cuobjdump` w Fazie 1):* budżet `~124–138` instrukcji PTX (`0 IMAD` w passie redukcji), dedykowane 78-iloczynowe kwadratowanie `sqr384` oraz `0 B` pamięci lokalnej.
2. **Dwuwątkowa złotopodziałowa Karatsuba ($\phi = 2^{224}$) oraz 2-blokowy reduktor `224-224` dla Ed448 Goldilocks:**
   - *Zweryfikowane w Fazie 0.1 `[V]` (Python):* deterministyczny dowód pierwszości $p_{448}$ (BLS $N+1$), kongruencja $-p_{448}^{-1} \equiv 1 \pmod{2^{224}}$, 2-blokowy reduktor `224-224` bez mnożeń w redukcji oraz 2-połówkowa złotopodziałowa Karatsuba ($\phi^2 \equiv \phi + 1$, z udowodnionym $p_2 \ge p_0$ zawsze bez pożyczki) — oba w niezmienniku sloppy $[0, 2^{448})$ + kanonicznym bit-exact `csub_p` $[0, p_{448})$, bezpierwiastkowa mapa biracjonalna Ed448 $\leftrightarrow$ Montgomery $\leftrightarrow$ Short Weierstrass (`100/100` homomorfizmów) oraz łańcuch Fermata **`447S + 13M`**.
   - *Cele i projekcje przed kompilacją CUDA `[D]`/`[E]` (Faza 1):* `~79` instrukcji PTX w passie redukcji `224-224` (`0 IMAD`), równoległe wykonanie $p_0 = a_0 b_0 \parallel p_1 = a_1 b_1$ na parze wątków `P5-2T` (`7+7` limbów = `1:1` z $\phi$), redukcja liczby iloczynów `32×32` ze `196` do `147` (`-25%`) dla `mul` i ze `105` do `84` (`-20%`) dla `sqr`.
3. **Architektura podwarpowa `P5-2T` (2-Thread Sub-Warp Cooperative) + L2-resident 4-SMSP batch inversion `[D]`/`[E]`:**
   - *Projekt i cele weryfikowane w Fazach 1–3:* para wątków `(lane 2k, lane 2k+1)` współpracująca przez rejestrowe `__shfl_xor_sync(0xFFFFFFFF, ..., 1)`, z celem projektowym `~92–116` rej./wątek, `0 B` spilli, `512` thr/SM (`33,3%` occupancy = `256` wirtualnych walkerów/SM) oraz zbiorem roboczym poniżej `128 MiB` L2 Blackwella (`82,3 MiB` P-384, `95,7 MiB` Ed448, `80,1 MiB` BLS12-381 `[D]`).
4. **Zunifikowane porównanie $\mathbb{Z}/2$ vs $\mathbb{Z}/6$ w ciele 384-bitowym na BLS12-381 $\mathbb{G}_1$ + analiza bezpieczeństwa CNSA 2.0 / RFC 8032 / Ethereum-Zcash:**
   - *Zweryfikowane w Fazie 0.1 `[V]`:* deterministyczny dowód pierwszości podgrupy $r_{255}$ (Pratt $N-1$), endomorfizm $\mathbb{Z}/6$ GLV $\phi(x, y) = (\beta x, y) = [\lambda](x, y)$ (`100/100`), CIOS `12×u32` ($n_0 = \texttt{0xfffcfffd}$) oraz okno przesuwne Fermata $w=5$ (`378S + 82M`).
   - *Eksperymenty GPU (Fazy 2–3):* bezpośrednie porównanie stopy 4-cykli $\mathbb{Z}/2$ (P-384) vs $\mathbb{Z}/6$ (BLS12-381) na wspólnym silniku `12×u32` oraz kwantyfikacja granic wycieku częściowego Kangaroo.

---

## 2. Pytania badawcze (`RQ1`–`RQ4`) i falsyfikowalne hipotezy (`H1`–`H5`)

Każda hipoteza otrzymuje po Fazie 3 jawny, niezmienialny werdykt z rozłącznego zbioru **`{Refuted, Supported, Inconclusive}`** — bez dopasowywania progów po fakcie (*no HARKing*) i **bez blokowania przejścia do kolejnych faz w razie falsyfikacji** (patrz §6).

> **Globalna reguła rozłączności dla hipotez wielokryterialnych (`H1`–`H4`):**  
> Aby wykluczyć nakładanie się przedziałów na wielu komponentach (krzywych lub GPU), każda hipoteza złożona jest oceniana w ścisłej kolejności priorytetów: **(1) `Refuted`** (jeśli warunek obalenia zachodzi na co najmniej jednym wymaganym komponencie, tj. na minimum $\min$), **(2) `Supported`** (w przeciwnym razie, jeśli spełnione są **wszystkie** wymagane warunki potwierdzenia łącznie), **(3) `Inconclusive`** (w każdym pozostałym przypadku). Reguła ta gwarantuje matematycznie rozłączny i zupełny podział całej przestrzeni wyników $\mathbb{R}^k$. Obok werdyktu zbiorczego zawsze raportujemy podwerdykty cząstkowe (per krzywa / per GPU).

### Pytania badawcze
- **`RQ1` (Arytmetyka pola 384/448 b. na `sm_120`):** Ile zysku w przepustowości pola (`mul`/`sqr`/`inv`) i zużyciu rejestrów daje bez-`IMAD` blokowa redukcja Montgomery’ego (`128-128-128` dla P-384, `224-224` dla Ed448) oraz złotopodziałowa Karatsuba wobec kontrolowanych reduktorów Solinasa i 12-rundowego CIOS?
- **`RQ2` (Przełamanie ściany rejestrów `P5-2T` vs `1T-P4` w trzech reprezentatywnych reżimach 384/448-bitowych):** Dla których z badanych standardowych reżimów (P-384 `128-128-128`, BLS12-381 CIOS, Ed448 `224-224` schoolbook oraz Ed448 Golden Karatsuba) kooperacja podwarpowa `P5-2T` przewyższa zoptymalizowane jednowątkowe `1T-P4`? *(Porównanie wewnątrz ustalonej krzywej i szerokości izoluje czyste efekty arytmetyczne: Karatsuba vs `224-224` na `14×u32` Ed448 oraz `128-128-128` vs CIOS na `12×u32` P-384; pomiędzy różnymi rodzinami krzywych szerokość limbowa współzmienia się ze strukturą liczby pierwszej, więc nie przypisujemy jej niezależnego efektu przyczynowego — opcjonalny syntetyczny mikrobenchmark generycznego CIOS `12×u32` vs `14×u32` w Fazie 1 służy wyłącznie jako oddzielnie oznaczona ablacja pomocnicza.)*
- **`RQ3` (Porównanie 1:1 z SOTA i skalowanie między GPU `sm_120`):** Jakie przyspieszenie (przepustowość oraz efektywność `M it/s/W`) osiąga nasz produkcyjny kernel P-384 (pełny zapis DP + `k_confirm_cycles`) względem publicznego, niemodyfikowanego `aburan28/rho-blackwell` (`W=16`, commit `8b524a03`) na obu układach Blackwell (`82` SM laptop i `188` SM stacja robocza)?
- **`RQ4` (Dynamika cykli $\mathbb{Z}/2$ vs $\mathbb{Z}/6$, L2 i praktyczne Kangaroo):** Czy bezpośredni pomiar na tym samym silniku `12×u32` potwierdza przewidywany teoretycznie stosunek częstości przemiennych 4-cykli (`9,00×` więcej w $\mathbb{Z}/2$ niż w $\mathbb{Z}/6$) oraz jakie są praktyczne czasy i koszty energetyczne ataków Kangaroo przy częściowym wycieku klucza dla P-384, Ed448 i BLS12-381 $\mathbb{G}_1$?

### Tabela hipotez falsyfikowalnych (`H1`–`H5`)

| ID | Hipoteza badawcza | (1) **`Refuted`** *(priorytet 1)* | (2) **`Supported`** *(priorytet 2; wymaga łącznego spełnienia)* | (3) **`Inconclusive`** *(dopełnienie)* | Status |
|---|---|---|---|---|---|
| **`H1`** | **Arytmetyka:** `H1a` (P-384 `128-128-128` vs Solinas i CIOS) oraz `H1b` (Ed448 2T Golden Karatsuba vs `224-224` schoolbook). | $\min(\delta_{\text{P384,Sol}}, \delta_{\text{P384,CIOS}}, \delta_{\text{Ed448,mul}}, \delta_{\text{Ed448,walk}}) \le 0\%$ (na co najmniej jednym porównaniu propozycja nie przewyższa kontroli). | $\delta_{\text{P384,Sol}} \ge +8\%$ (walk), $\delta_{\text{P384,CIOS}} \ge +35\%$ (walk), $\delta_{\text{Ed448,mul}} \ge +10\%$, $\delta_{\text{Ed448,walk}} \ge +10\%$ **oraz** dla każdego porównania w pre-rejestrowanej próbie **`2 × 6 = 12` zrównoważonych permutacji** (bez opcjonalnego zatrzymania) **dokładny dwustronny test znaków (*exact two-sided binomial sign test*)** na $n = 12$ sparowanych różnicach $d_i = r_{\text{prop},i} - r_{\text{ctrl},i}$ ze statystyką $S = \sum_{i=1}^{12} \mathbb{I}(d_i > 0)$ (remisy $d_i = 0$ liczone konserwatywnie jako porażka) osiąga **`p < 0,01`**, tj. dokładnie $S \ge 11$ ($p = 26/4096 = 0{,}006348 < 0{,}01$; najmniejsze osiągalne $p = 2/4096 = 0{,}000488$ przy $S = 12$) *(jako analizy uzupełniające, niezmieniające progu werdyktu, raportujemy również dokładny test permutacyjny sign-flip na średniej różnicy $T = \bar{d}$, test Wilcoxona i 99% bootstrap CI)*. | Każdy pozostały przypadek (wszystkie $\delta > 0\%$, lecz co najmniej jeden efekt poniżej progu lub $S < 11$). Zawsze raportujemy osobno `H1a` i `H1b` i wdrażamy empirycznie szybszy prymityw. | `Pending (Faza 1)` |
| **`H2`** | **Ściana rejestrów (`P5-2T` vs `1T-P4`):** `P5-2T` eliminuje spille i przewyższa `1T-P4` w 3 badanych reżimach (`P-384`, `Ed448`, `BLS12-381`). | Na co najmniej jednej z 3 krzywych `P5-2T` ma `spills > 0 B`, `local_stack > 0 B` lub `regs > 128`, **albo** $\min_c \delta_c \le 0\%$ (`1T-P4` dorównuje lub wygrywa z `P5-2T`). | Dla **wszystkich 3 krzywych** `0 B` spilli, `0 B` lokalnego stosu, `<= 128` rej./wątek (`>= 33,3%` occ) oraz $\delta_c \ge +5\%$ (walk) z tym samym pre-rejestrowanym dokładnym dwustronnym testem znaków na `2 × 6 = 12` permutacjach ($S \ge 11$, $p = 0{,}006348 < 0{,}01$). | Każdy pozostały przypadek (`0 B` spilli, `<= 128` rej., wszystkie $\delta_c > 0\%$, lecz co najmniej jedno $\delta_c < +5\%$ lub $S < 11$). Zawsze raportujemy podwerdykty `H2-P384`, `H2-Ed448`, `H2-BLS381`. | `Pending (Faza 1–2)` |
| **`H3`** | **SOTA 1:1 (P-384):** Zwycięski kernel produkcyjny P-384 (pełny zapis DP + `k_confirm_cycles`) bije publiczny `aburan28/rho-blackwell` P-384 (`W=16`, commit `8b524a03`) na obu GPU (`82` SM i `188` SM). | $s_{\min} = \min(s_{82\text{SM}}, s_{188\text{SM}}) < 1{,}5\times$ w pomiarze 1:1. | $s_{\min} \ge 3{,}0\times$ w 1:1 na obu GPU **oraz** przepustowość produkcyjna na 188 SM 300 W Max-Q $r_{300\text{W}} \ge \mathbf{1{,}370\text{ G it/s}}$ (`2,5 × 0,548 Gstep/s` Round 2 na 600 W; `[E]` projekcja `~4,0–4,5×` 1:1). | Każdy pozostały przypadek (tj. $s_{\min} \ge 1{,}5\times$, lecz $s_{\min} < 3{,}0\times$ **albo** $r_{300\text{W}} < 1{,}370\text{ G it/s}$). Przy $s_{\min} < 2{,}5\times$ obowiązkowa pełna diagnoza `ncu` (bez blokowania publikacji). | `Pending (Faza 2–3)` |
| **`H4`** | **Dynamika cykli i rezydencja L2:** `H4a` (iloraz 4-cykli $\mathbb{Z}/2$ P-384 vs $\mathbb{Z}/6$ BLS12-381 na silniku `12×u32`) oraz `H4b` (L2 hit rate w `ncu` na `188` SM). | Iloraz 4-cykli poza `[5,0×, 13,5×]` (lub 95% CI nie zawiera `9,00×` przy `N >= 10^9`) **albo** `L2 hit rate < 75%` na `188` SM. | Iloraz 4-cykli w `[7,5×, 10,5×]` z 95% CI obejmującym `9,00×` (`N >= 10^9`, $K \in \{64, 128, 256\}$) **oraz** `L2 hit rate >= 90%` w `ncu` na `188` SM. | Każdy pozostały przypadek (np. `L2 hit rate` w `[75%, 90%)` lub iloraz w `[5,0×, 7,5×) ∪ (10,5×, 13,5×]` z 95% CI zawierającym `9,00×`). Raportujemy osobno `H4a` i `H4b`. | `Pending (Faza 2–3)` |
| **`H5`** | **End-to-end Kangaroo i rygor eksperymentalny:** Żywe rozwiązania 56-bit (`50/50`) i 64-bit (`5/5`), `64/64` DP `memcmp` replay, `dp_overflow == 0` oraz stabilność termiczna (`CV < 2%`). | *(Błąd poprawności = STOP fail-loud, nie wynik naukowy)*: jakikolwiek błąd weryfikacji punktu, `dp_overflow > 0` lub `0`-DP wymaga natychmiastowej naprawy. | `50/50` (56 b.) i `5/5` (64 b.) z jawnymi `g_x/g_y/q_x/q_y` w JSON dla każdej krzywej, `64/64` DP `memcmp`, `dp_overflow == 0`, `CV < 2%` na obu GPU. | `CV >= 2%` przy 100% poprawności funkcjonalnej (wymaga udokumentowania dryfu termicznego NVML i wydłużenia rozgrzewki). | `Pending (Faza 2–3)` |

---

## 3. Lekcje z recenzji Artykułów #1 i #2 oraz audytu Fazy 0 wbudowane od Dnia 0

Każda poniższa reguła jest **twardym wymogiem inżynieryjnym** w repozytorium `p384-ed448-subwarp-rho`:

1. **Precyzyjna terminologia bez nadużyć (`Zero-IMAD` / `optimal` / `bit-exact`):**
   - Piszemy ściśle **„zero-`IMAD` Montgomery reduction pass”** (zero mnożeń `IMAD` w fazie redukcji blokowej; iloczyny cząstkowe nadal korzystają z `IMAD`).
   - Dla łańcuchów Fermata piszemy **„zweryfikowany krótki łańcuch addycyjny `383S + 14M` / `447S + 13M`”** (bez nieudowodnionego określenia „optymalny”).
   - Zawsze rozróżniamy **niezmiennik sloppy $[0, 2^k) \bmod p$** (dopuszczający reprezentanty z przedziału $[p, 2^k)$, np. $T = p \mapsto p$) od **kanonicznej równości bit-exact $[0, p)$ po bezgałęziowej korekcie `csub_p`**.
2. **Odporność weryfikatorów na `python -O` i determinizm artefaktów (wniosek z audytu Fazy 0):**
   - Zakaz używania instrukcji `assert` do testów weryfikacyjnych (zastąpione jawnym rejestrem uruchomieniowym `CheckLedger`, niewrażliwym na `-O`/`-OO`, z dynamicznie wyliczanym `all_passed`).
   - Skrypty weryfikujące są **domyślnie tylko do odczytu (*read-only*)** i porównują świeży, deterministyczny JSON (pozbawiony zmiennych pól `elapsed_seconds` i `python_version`) bajt-po-bajcie z archiwum — nigdy nie psują `results/SHA256SUMS` podczas ponownego uruchomienia.
3. **Uczciwy baseline CPU (`-mbmi2 -madx` domyślnie):**
   - Każdy cel CMake dla `src/cpu_baseline/` (P-384, Ed448, BLS12-381) włącza domyślnie `-O3 -mbmi2 -madx` (x86-64 `mulx`/`adcx`/`adox`) oraz wielowątkowy OpenMP.
4. **Bezgałęziowy fold przeniesienia `ct` (wniosek z Fazy 0 `[V]`):**
   - Ponieważ dla losowych iloczynów sloppy górne przeniesienie `top_carry == 1` zachodzi w `~25%` wywołań (`2 527 / 10 018` w P-384 `128-128-128`; `2 500 / 10 016` w Ed448 `224-224`), końcowy fold $c_t \cdot (2^k - p)$ musi być **w 100% bezgałęziowy** (`uint32_t mask = -ct;`), eliminując dywergencję warpów.
5. **Rygor zapisu DP i fail-loud (`memcmp` + `dp_overflow == 0`):**
   - Rekordy DP weryfikowane bit-exact przez `memcmp` na `64/64` losowych DP względem referencji CPU; twarde `dp_overflow == 0` oraz **fail-loud przy `dp_count == 0`**.
6. **Pełna weryfikowalność instancji Kangaroo w JSON:**
   - Każdy plik `results/*kangaroo*.json` zapisuje jawnie: `g_x`, `g_y`, `q_x`, `q_y` (kanoniczny hex), `range_bits`, `range_start`, `k_found` (weryfikowane $[k_{\text{found}}]G = Q$), `dp_bits`, `dp_count`, `dp_overflow`, `ops`, `wall_s`.
7. **Zrównoważony protokół termiczny A/B/C (`2 × 6 = 12` permutacji + 1 Hz NVML na obu GPU):**
   - Wszystkie główne porównania potwierdzające (`H1`, `H2`, 1:1 `H3`) uruchamiane w **`2 × 6 = 12` zrównoważonych permutacjach** (2 pełne bloki `{ABC, BCA, CAB, ACB, BAC, CBA}` po rozgrzewce termicznej, z niezależnym parowaniem wewnątrz każdej z 12 permutacji dla dokładnego dwustronnego testu znaków $S = \sum \mathbb{I}(d_i > 0)$) oraz z ciągłą telemetrią `NVML` 1 Hz (moc `W`, zegar SM `MHz`, temperatura `°C`), raportując medianę, IQR oraz `M it/s/W`.
8. **Formalne certyfikaty pierwszości (N±1 + ECPP) bez mieszania z MR-50:**
   - W Fazie 0.1 $p_{448}$ (BLS $N+1$) i $r_{255}$ (Pratt $N-1$) posiadają już pełne, deterministyczne dowody pierwszości w czystym Pythonie; pozostałe 6 liczb pierwszych oznaczono uczciwie jako **`probable_prime_mr50` (`pending_ecpp_phase3`)** do wygenerowania formalnych certyfikatów ECPP (np. Primo / CM-ECPP) i ich niezależnej weryfikacji w `tests/` w Fazie 3.
9. **Automatyzacja spójności manuskryptu i dwupoziomowy skan prywatności:**
   - `scripts/verify_paper_tables.py`, `scripts/hash_results.py --verify` (ściśle LF), `newtxtext` + `newtxmath` + `inconsolata`, abstrakt `<= 250` słów, manuskrypt główny `<= 13` stron (`pdfinfo`), jawny znak kontrolny `pdf_checked_by_human`.
   - `scripts/check_privacy.py` jawnie rozróżnia skan strukturalny (`scope: structural_only, extra_terms=0`, przechodzony w Fazach 0–4) od **pełnego odbioru podwójnie ślepej recenzji w Bramce 5**, który wymusza flagę **`--require-denylist`** z zewnętrzną listą `P384_PRIVACY_DENYLIST` (błąd zamknięcia, jeśli `extra_terms == 0`).

---

## 4. Wyniki weryfikacji Fazy 0.1 (Python 3, 100% deterministyczne i odporne na `-O`) `[V]`

Wszystkie kontrole matematyczne i limbowe zostały zweryfikowane skryptem [`scripts/verify_curves_384_448.py`](../scripts/verify_curves_384_448.py) (**`352 346` aktywnych sprawdzeń uruchomieniowych, `0` błędów**, `0` instrukcji `assert`, identyczny wynik pod `python` i `python -O`, deterministyczny zapis w [`results/phase0_curve_verification.json`](../results/phase0_curve_verification.json), schemat `phase0_curve_verification_v2`):

| Krzywa | Status pierwszości `[V]` | Weryfikacja grupowa i kongruencje `[V]` | Reduktory limbowe (`10 000+` losowych + brzegowe): sloppy $[0, 2^k)$ + kanoniczny `csub_p` $[0, p)$ `[V]` | Łańcuch Fermata ($p-2$) `[V]` |
|---|---|---|---|---|
| **NIST P-384** (`secp384r1`) | $p_{384}, n_{384}$, twist `385` b.: **`MR-50` probable prime** *(certyfikaty ECPP: Faza 3)* | $[n_{384}]G = \mathcal{O}$, $j \notin \{0, 1728\}$ ($\mathbb{Z}/2$), $-p_{384}^{-1} \equiv 1 + 2^{32} + 2^{64} \pmod{2^{128}}$ | **`128-128-128` (`0` mnożeń w redukcji):** `10 018 / 10 018` PASS (`0` błędów pożyczki/foldu; `top_carry`: `0 -> 7 491`, `1 -> 2 527`; `5` wyników w paśmie sloppy $[p, 2^{384})$ w tym $T=p \mapsto p \xrightarrow{\text{csub\_p}} 0$; **100% bit-exact kanonicznie po `csub_p`**) | **`383S + 14M`** (dokładny wykładnik, `0` wpisów tablicowych, `100/100` losowych + `0, p`) |
| **Ed448 Goldilocks** (RFC 7748/8032) | **$p_{448}$: FORMALNIE UDOWODNIONA PIERWSZOŚĆ** (BLS $N+1$: $F_1 = 2^{224}\cdot 3$, $P=3, Q=-1, D=13$);<br>$\ell_{448}$, twist $q_{447}$: **`MR-50`** *(ECPP: Faza 3)* | $h=4$, twist $4 \cdot q_{447}$, $[\ell]B = \mathcal{O}$, $j \notin \{0, 1728\}$ ($\mathbb{Z}/2$), $-p_{448}^{-1} \equiv 1 \pmod{2^{224}}$, bezpierwiastkowa mapa Ed448 $\leftrightarrow$ Mont $\leftrightarrow$ SW (`100/100`) | **`224-224` (`0` mnożeń w redukcji):** `10 016 / 10 016` PASS (`top_carry`: `0 -> 7 516`, `1 -> 2 500`; `5` w paśmie sloppy, $T=p \mapsto p \xrightarrow{\text{csub\_p}} 0$; **100% bit-exact po `csub_p`**)<br>**Golden Karatsuba:** `10 011 / 10 011` PASS (`p_2 \ge p_0`, `4` w paśmie sloppy, **100% bit-exact po `csub_p`**) | **`447S + 13M`** (dokładny wykładnik, `0` wpisów tablicowych, `100/100` losowych + `0, p`) |
| **BLS12-381 $\mathbb{G}_1$** | **$r_{255}$: FORMALNIE UDOWODNIONA PIERWSZOŚĆ** (rekurencyjny Pratt $N-1$, świadek $a=7$, podcertyfikat dla `254760293`);<br>$p_{381}$: **`MR-50`** *(ECPP: Faza 3)* | $p_{381}$ (`381` b.), $r_{255}$ (`254,857` b.), $y^2 = x^3 + 4$ ($j=0$), $[r]G_1 = \mathcal{O}$, $n_0 = \texttt{0xfffcfffd}$, **$\mathbb{Z}/6$ GLV** $\phi(x,y)=(\beta x, y)=[\lambda](x,y)$ oraz ślad `= 0` (`100/100`) | **`12×u32` CIOS + `csub_p`:** `10 008 / 10 008` PASS (**100% bit-exact kanonicznie $[0, p_{381})$**, wejścia `[0, 2p-1]`, 3 zapasowe bity MSB) | **Okno przesuwne $w=5$:** **`378S + 82M`** (`16` nieparzystych potęg = `768 B`, `100/100` losowych) |

*(Uwaga prywatności Fazy 0.1: `scripts/check_privacy.py --strict-filenames --deep-git` potwierdza `private_refs = 0` w zakresie `structural_only (extra_terms=0)`. Pełny odbiór podwójnie ślepy wymaga dodatkowo uruchomienia z `--require-denylist` i zewnętrzną listą `P384_PRIVACY_DENYLIST` przed publicznym wydaniem / złożeniem.)*

---

## 5. Specyfikacja projektowa architektury podwarpowej `P5-2T` `[D]`/`[E]`

*(Wszystkie parametry rejestrowe, liczby instrukcji PTX, occupancy oraz budżety SMEM/L2 w tej sekcji stanowią **cele projektowe `[D]` i projekcje sprzed kompilacji `[E]`**, podlegające weryfikacji przez `nvcc --ptxas-options=-v`, `cuobjdump` i `ncu` w Fazach 1–3.)*

### 5.1 Mapowanie limbów na parę wątków `(lane 2k, lane 2k+1)` `[D]`

W architekturze **`P5-2T`** każdy warp (32 wątki) realizuje równolegle **`16` wirtualnych linii obliczeniowych (walkerów)**. Dla każdego wątku o indeksie `lane = threadIdx.x & 31`:
- `pair_id = lane >> 1` $\in \{0, \dots, 15\}$ identyfikuje wirtualny element pola / walkera;
- `hi = lane & 1` $\in \{0, 1\}$ wyznacza połówkę elementu (Wątek `0` = połówka dolna, Wątek `1` = połówka górna);
- partnerem wymiany jest dokładnie `lane ^ 1`, osiągalny przez `__shfl_xor_sync(0xFFFFFFFFu, val, 1)`.

| Parametr projektowy `P5-2T` (`[D]`/`[E]`) | **NIST P-384 / BLS12-381 $\mathbb{G}_1$ (`12×u32`)** | **Ed448 Goldilocks (`14×u32`)** |
|---|---|---|
| Limby w Wątku `0` (`hi == 0`) `[D]` | `a[0..5]` (`6 × u32` = `192` bity) | `a_0 = a[0..6]` (`7 × u32` = `224` bity = część przy $1$) |
| Limby w Wątku `1` (`hi == 1`) `[D]` | `a[6..11]` (`6 × u32` = `192` bity) | `a_1 = a[7..13]` (`7 × u32` = `224` bity = część przy $\phi = 2^{224}$) |
| Stan punktu afinicznego $(x, y)$ / wątek `[D]` | `12` słów u32 (vs `24` w `1T`) | `14` słów u32 (vs `28` w `1T`) |
| Akumulator iloczynu / wątek `[D]` | `12` słów u32 (vs `24` w `1T`) | `14` słów u32 (vs `28` w `1T`) |
| Docelowy budżet rejestrów / wątek `[E]` | `~92–104` rej. (cel: `0 B` spilli, `0 B` stosu) | `~104–116` rej. (cel: `0 B` spilli, `0 B` stosu) |
| Docelowa konfiguracja bloku / SM (`sm_120`) `[D]`/`[E]` | `512` thr/SM (`16` warpów = `4` warpy/SMSP, cel `33,3%` occ) = `256` wirtualnych linii/SM | `512` thr/SM (`16` warpów = `4` warpy/SMSP, cel `33,3%` occ) = `256` wirtualnych linii/SM |

### 5.2 Propagacja przeniesień (`add`/`sub`) między parą wątków `[D]`

Dla dodawania $c = a + b$ (Wątek `0` liczy sumę dolnej połówki `lo[0..H-1]` + przeniesienie `c_lo`, Wątek `1` liczy sumę górnej połówki `hi[0..H-1]` + przeniesienie `c_hi`):
1. Wątek `0` wysyła `c_lo` do Wątku `1` przez `c_in = __shfl_xor_sync(0xFFFFFFFFu, c_lo, 1)` (`hi == 1` używa `c_in`, `hi == 0` używa `0`).
2. Wątek `1` dodaje `c_in` do `hi[0..H-1]` przez `add.cc`/`addc.cc`, uzyskując końcowe przeniesienie `c_top` (w `{0, 1}`).
3. Wątek `1` rozgłasza `c_top` do Wątku `0` drugim `__shfl_xor_sync(0xFFFFFFFFu, c_top, 1)` do bezgałęziowego foldu modulo $p$ (analogicznie `sub` z korekcją $+p$ przy `borrow_top == 1`, zero SMEM, zero `__syncthreads()`).

### 5.3 Przepływ mnożenia i kwadratowania w `P5-2T` `[D]`

1. **Ed448 Goldilocks — 2-wątkowa równoległa złotopodziałowa Karatsuba:**
   - Wątek `0` trzyma $(a_0, b_0)$, Wątek `1` trzyma $(a_1, b_1)$.
   - **Krok 1 (100% równoległy, `0` shuffle):** Wątek `0` liczy $p_0 = a_0 b_0$ (`49` iloczynów `32×32`, `28` dla `sqr`), Wątek `1` równolegle liczy $p_1 = a_1 b_1$.
   - **Krok 2 (wymiana sum połówek):** 7 wywołań `__shfl_xor_sync` wyznacza $s_a = a_0 + a_1$ i $s_b = b_0 + b_1$ (`7` limbów + 1-bitowe `ca, cb`).
   - **Krok 3 (podział $p_2 = s_a s_b$):** Wątek `0` liczy wiersze $s_a[0..3]\cdot s_b$ (`28` iloczynów), Wątek `1` wiersze $s_a[4..6]\cdot s_b$ (`21` iloczynów + korekta `ca, cb`), łączenie sum przez `__shfl_xor_sync` $\implies$ `~73–77` iloczynów/wątek dla 448-bitowego `mul` i `~42–45` dla `sqr` `[D]`.
   - **Krok 4 (fold $\phi^2 = \phi + 1$):** Wątek `0` składa `L[0..6]`, Wątek `1` składa `H[0..6]` z bezgałęziowym `c_f`.
2. **NIST P-384 — 2-wątkowy `mul384`/`sqr384` + 3-blokowa redukcja `128-128-128`:**
   - W `mul384` Wątek `0` mnoży `a[0..5] * b[0..11]` (`72` iloczyny), a Wątek `1` mnoży `a[6..11] * b[0..11]` (`72` iloczyny; w `sqr384` `~39` iloczynów/wątek).
   - Ponieważ bloki 128-bitowe mają szerokość `4` limbów (nie wyrównaną do `6` limbów/wątek), w Fazie 1 porównamy bezpośrednio dwa warianty redukcji `128-128-128` w `P5-2T` oraz wariant **`1T-P4`** (`0` shuffle), rozstrzygając `H2` czysto empirycznie.
3. **BLS12-381 $\mathbb{G}_1$ — 2-wątkowy CIOS `12×u32` + $\mathbb{Z}/6$ 1-mulmod:**
   - W każdej z 12 rund CIOS Wątek `0` liczy $m = t_0 \cdot \texttt{0xfffcfffd} \bmod 2^{32}$, rozgłasza $(m, b_i)$ do Wątku `1`, obaj partnerzy wykonują równolegle po 6 kroków MAC z 1-słowowym przekazaniem przeniesienia z limb `5` do limb `6`.
   - Tablica 16 nieparzystych potęg dla okna $w=5$ (`16 × 48 B = 768 B`/element) trafia do **SMEM** wyłącznie dla `K_inv = 4` warpów inwersji (`4 × 16 × 768 B = 48 KiB <= 101 376 B` opt-in SMEM `[D]`), z planem zapasowym $w=4$ (`24 KiB`).

### 5.4 Kooperacyjna inwersja wsadowa `K_INV = 4` (4-SMSP) oraz budżet SMEM i L2 `[D]`

Dla $N_{\text{SM}}$ multiprocesorów, $V = 256$ wirtualnych linii/SM, $M = 12$ kroków/batch (`M_eff = 48` przy `K_inv = 4`), rozmiaru punktu $S_{\text{pt}} = 8L\text{ B}$ i tablicy Teskego rozmiaru $K$:
$$\mathrm{WS}_{\mathrm{P5}} = (N_{\text{SM}} \cdot V \cdot M) \cdot \left(S_{\text{pt}} + \frac{S_{\text{pt}}}{2} \cdot \frac{M-1}{M} + 4\text{ B}\right) + K \cdot S_{\text{pt}}.$$

| Konfiguracja (`M=12, K_inv=4, M_eff=48`) `[D]` | `S_pt` | Tablica `K` (L2) | **RTX PRO 6000 Max-Q (`188` SM, `128 MiB` L2)** | **RTX 5090 Laptop (`82` SM)** | Budżet SMEM / SM (`<= 101,4 KiB`) |
|---|---:|---:|---:|---:|---:|
| **NIST P-384** (`12×u32`, $\mathbb{Z}/2$) | `96 B` | `3,00 MiB` (`K=32 768`) | **`82,30 MiB`** (`64,3%` L2) | **`37,59 MiB`** | `~18 KiB` (bufory `K_inv=4`, `0 B` tabeli `inv`) |
| **Ed448 Goldilocks** (`14×u32`, $\mathbb{Z}/2$) | `112 B` | `3,50 MiB` (`K=32 768`) | **`95,68 MiB`** (`74,8%` L2) | **`43,71 MiB`** | `~21 KiB` (bufory `K_inv=4`, `0 B` tabeli `inv`) |
| **BLS12-381 $\mathbb{G}_1$** (`12×u32`, $\mathbb{Z}/6$) | `96 B` | `0,75 MiB` (`K=8 192`) | **`80,05 MiB`** (`62,5%` L2) | **`35,34 MiB`** | `~67 KiB` (`48 KiB` okno $w=5$ + `~19 KiB` bufory) |

---

## 6. Mapa faz (`Faza 0.1` $\to$ `Faza 5`), podział GPU i bramki Go/No-Go

> **Zasada metodologiczna bramek (zgodność z falsyfikacją hipotez):**  
> Bramki **Go/No-Go** w poniższej tabeli weryfikują **wyłącznie poprawność matematyczną, bezbłędność inżynierską, determinizm, telemetrię i kompletność diagnostyki**. **Żadna bramka nie wymaga potwierdzenia założonego przyspieszenia ani zwycięstwa `P5-2T` (`H1`–`H4`)** — jeśli wynik okaże się negatywny (`Refuted` lub `Inconclusive`), uruchamia obowiązkową ścieżkę diagnostyczną `ncu`, ale projekt przechodzi do kolejnej fazy w celu rzetelnego pomiaru i publikacji wyniku.

### Strategia dwusprzętowa
- **Środowisko lokalne (Fazy 0.1, 1, 2 — od zaraz):** lokalny CPU + **RTX 5090 Laptop GPU (`sm_120`, `82` SM, ~150–175 W)** (`~2–3 h` łącznego czasu GPU).
- **Główna stacja robocza (Faza 3 — po przejściu Gate 2):** **RTX PRO 6000 Blackwell Max-Q (`sm_120`, GB202, `188` SM, `128 MiB` L2, `300 W`, `ECC Enabled`)** (`< 4 h` łącznego czasu GPU w jednym powtarzalnym skrypcie kampanii).

| Faza | Zakres techniczny i artefakty | Sprzęt / Czas | Twarda bramka poprawności i reprodukowalności **Go/No-Go** |
|---|---|---|---|
| **Faza 0.1** *(UKOŃCZONA)* | Czyste repo (`0` remote’ów, LF), weryfikator `-O`-odporny i domyślnie read-only (`352 346` sprawdzeń), sloppy vs kanoniczny `csub_p`, deterministyczne dowody $p_{448}$ (BLS $N+1$) i $r_{255}$ (Pratt $N-1$), `--require-denylist` w `check_privacy.py`, skorygowany plan `PLAN_PAPER3.md`. | Lokalny CPU (`< 15 s`) | `352 346/352 346` PASS pod `python` i `python -O`, byte-for-byte `[ARCHIVE MATCH]` (Windows + WSL), `SHA256SUMS 1/1 PASS`, `private_refs = 0` (`structural_only`). **[SPEŁNIONE]** |
| **Faza 1** *(Tydzień 1)* | **Prymitywy pól CUDA/PTX (`src/field/`) i referencja CPU (`src/cpu_baseline/`, `-mbmi2 -madx`):** P-384 (`128-128-128` `1T`+`P5-2T`, Solinas, CIOS), Ed448 (`2T`-Karatsuba, `224-224` `1T`+`P5-2T`, Solinas), BLS12-381 (`1T`+`P5-2T` CIOS + SMEM $w=5$/$w=4$ `inv`); testy GPU vs Python/CPU + audyt `ptxas`/`cuobjdump` + mikrobenchmarki `mul`/`sqr`/`inv`. | RTX 5090 Laptop (`82` SM) (`~1 h` GPU) | **Gate 1 (Poprawność i audyt):** `100 000 / 100 000` bit-exact kanonicznych PASS dla każdego prymitywu (`mul`, `sqr`, `add`, `sub`, `inv`, `csub_p`), zarchiwizowany audyt `ptxas`/`cuobjdump` (rej., spilles, `LDL`/`STL`, PTX/SASS) oraz kompletne logi mikrobenchmarków `H1` w JSON (niezależnie od tego, który prymityw wygrywa). |
| **Faza 2** *(Tydzień 2)* | **Kernele `P5-2T` vs `1T-P4`, DP + `k_confirm_cycles`, Kangaroo (`src/kernels/`, `src/kangaroo/`):** zunifikowane szablony dla P-384, Ed448 (jednorazowa mapa biracjonalna na CPU) i BLS12-381 ($\mathbb{Z}/6$ 1-mulmod); eksperyment 4-cykli $\mathbb{Z}/2$ vs $\mathbb{Z}/6$; pełny zapis DP + `64/64` `memcmp` replay; Kangaroo 56 b. (`50/50`) i 64 b. (`5/5`); lokalny harness 1:1 `aburan28/rho-blackwell` P-384 (`W=16`) + `2 × 6 = 12` zrównoważonych permutacji A/B/C z NVML 1 Hz. | RTX 5090 Laptop (`82` SM) (`~1,5–2 h` GPU) | **Gate 2 (Poprawność, telemetria i diagnostyka):** `64/64` DP `memcmp` replay, `dp_overflow == 0`, fail-loud `0`-DP, `50/50` (56 b.) + `5/5` (64 b.) poprawnych rozwiązań Kangaroo z jawnymi `g_x/g_y/q_x/q_y` w JSON, powtarzalne uruchomienie 12-permutacyjnego (`2 × 6`) A/B/C i 1:1 `aburan28` z czystą telemetrią NVML 1 Hz (oraz obowiązkowy profil `ncu`, jeśli P-384 speedup `< 2,5×`). *Bez warunku progowego na wynik `H2`/`H3`!* |
| **Faza 3** *(Tydzień 3)* | **Finalna kampania publikacyjna (`scripts/run_workstation_campaign.sh`):** mikrobenchmarki pól, `2 × 6 = 12` zrównoważonych permutacji A/B/C dla P-384 / Ed448 / BLS12-381, 1:1 `aburan28` P-384 (`W=16`) w `2 × 6 = 12` permutacjach, 300 s warm burn-in, profile `ncu` Roofline + `cuobjdump`, finalne 56/64-bit Kangaroo oraz formalne certyfikaty ECPP dla 6 pozostałych liczb pierwszych (`p_384, n_384, twist_384, l_448, twist_448, p_381`) i dyskryminantów CM. | RTX PRO 6000 Max-Q (`188` SM, `300 W`) (**`< 4 h` GPU**) | **Gate 3 (Kompletność dowodowa):** `SHA256SUMS` 100% PASS (Windows + Linux), `dp_overflow == 0`, wszystkie certyfikaty pierwszości zweryfikowane w `tests/`, wszystkie `H1`–`H5` opatrzone końcowym werdyktem (`Supported`/`Refuted`/`Inconclusive`), `private_refs = 0`. |
| **Faza 4** *(Tydzień 4)* | **Analiza bezpieczeństwa, generatory figur i manuskrypt IEEE TIFS (`paper/`):** tabele Kangaroo z jawnym ogonem DP $m \cdot 2^d$, `scripts/verify_paper_tables.py`, `paper/lint_latex.py`, 13-stronicowy manuskrypt główny + Supplemental Material + pełna wersja ePrint. | Lokalny CPU | **Gate 4 (Spójność manuskryptu):** `verify_paper_tables.py` `0` rozbieżności, `lint_latex.py` `0` błędów, `pdfinfo` `<= 13` stron głównych, abstrakt `<= 250` słów, `0` overfull hbox `> 1 pt`. |
| **Faza 5** *(Tydzień 5)* | **Niezależny audyt recenzencki (3 role) + clean-room release:** kontrola wzrokowa PDF (`pdf_checked_by_human`), paczka artefaktów + Dockerfile + pełny skan prywatności z zewnętrzną listą blokowaną. | Lokalny CPU + Docker | **Gate 5 (Submission Ready):** `pdf_checked_by_human = PASS`, `check_privacy.py --strict-filenames --deep-git --require-denylist` = **`private_refs = 0`** z załadowaną listą `P384_PRIVACY_DENYLIST`, `SHA256SUMS` 100% PASS. |

---

## 7. Rejestr ryzyk technicznych i plan mitygacji

| Ryzyko | Prawdopodobieństwo / Wpływ | Konkretny mechanizm mitygacji |
|---|---|---|
| **R1. Narzut `__shfl_xor_sync` w P-384 `P5-2T` niweluje zysk z occupancy względem `1T-P4`** | Średnie / Wysokie | Obowiązkowy pojedynek łeb-w-łeb `P5-2T` vs `1T-P4` w Fazach 1–2 dla wszystkich reżimów (w tym `Ed448 224-224` schoolbook vs `Ed448 Karatsuba` vs `P-384`/`BLS12-381`); brak progowego wymogu zwycięstwa `P5-2T` w Gate 2 — ewentualne zwycięstwo `1T-P4` w reżimie `12×u32` i `P5-2T` w reżimie `14×u32` stanowi pełnowartościowy wynik porównawczy. |
| **R2. Narzut SMEM tablicy $w=5$ (`48 KiB`) w BLS12-381 $\mathbb{G}_1$** | Niskie / Średnie | Opt-in SMEM (`98 304 B`) + bezkonfliktowy układ SoA (`stride = 16`) + alternatywa $w=4$ (`24 KiB`, `378S + 98M`) porównywana w Fazie 1. |
| **R3. Pułapka `W=16` i długi czas `ptxas` (`80,8 s`) w `aburan28/rho-blackwell`** | Wysokie / Niskie | Z audytu (`8b524a03`): timeout kompilacji `>= 20 min`, uruchomienie jawnie dla max obsługiwanego `W=16` (przekazanie `W=32` po cichu spada do `W=8`), jawne parsowanie `P-384 rho:` oraz izolacja okna telemetrycznego NVML wokół `k_rho<P384>`. |
| **R4. Różnice pamięci L2 i TDP między `82` SM (mobile) a `188` SM (300 W Max-Q)** | Średnie / Niskie | Dynamiczny dobór `grid = num_SMs` i `dp_bits`; wszystkie tabele główne raportują oba GPU osobno jako walidację przenośności na dwa niezależne układy `sm_120`. |
| **R5. Przekroczenie limitu `13` stron głównego manuskryptu IEEE TIFS** | Średnie / Średnie | Sztywny budżet stron (§8); pełne listingi PTX, 12-permutacyjne (`2 × 6`) rozkłady NVML, certyfikaty pierwszości i 64-bitowe logi Kangaroo w *Supplemental Material* i pełnej wersji ePrint. |

---

## 8. Planowana struktura 13-stronicowego manuskryptu IEEE TIFS + Suplementu

| Sekcja manuskryptu głównego (`IEEEtran`, `<= 13` stron) | Budżet stron | Kluczowe elementy (tabele, rysunki, twierdzenia) |
|---|---:|---|
| **Tytuł, Abstrakt (`<= 250` słów), Słowa kluczowe, I. Introduction** | `1,5 s.` | Motywacja CNSA 2.0 / RFC 8032 / BLS12-381, dowód ściany rejestrów `aburan28` (`255` rej., `2 592 B`), lista 4 wkładów i wyników `[M]`. |
| **II. Background & The 384/448-Bit Register Wall on Blackwell `sm_120`** | `1,5 s.` | Model zasobów GB202 (`65 536` rej./SM, 4 SMSP, `128 MiB` L2), dekompozycja progu `255` rej./wątek, audyt `ptxas`/SASS `aburan28`. **Tabela I**. |
| **III. Zero-`IMAD`-Reduction & Golden-Ratio Field Arithmetic** | `2,25 s.` | **Twierdzenie 1:** `128-128-128` dla P-384 (dowód braku pożyczki, bezgałęziowy fold `ct`, kanonizacja `csub_p`). **Twierdzenie 2:** `224-224` i 2-połówkowa Golden-Ratio Karatsuba dla Ed448 ($p_2 \ge p_0$) + bezpierwiastkowa mapa Ed448 $\leftrightarrow$ SW. Łańcuchy Fermata (`383S+14M`, `447S+13M`, `378S+82M`). **Algorytm 1–2**. |
| **IV. `P5-2T` Sub-Warp Cooperative Architecture & L2-Resident Inversion** | `2,0 s.` | Podział `6+6` i `7+7` limbów, propagacja przeniesień `__shfl_xor_sync`, równoległe $p_0 \parallel p_1$ w Ed448, kooperacyjna inwersja `K_inv = 4` (4 SMSP), budżet SMEM i L2 (`< 96 MiB`). **Rysunek 1**, **Tabela II** (`ptxas`/SASS/L2). |
| **V. Cycle Dynamics ($\mathbb{Z}/2$ vs $\mathbb{Z}/6$) & End-to-End Kangaroo Design** | `1,25 s.` | Bezpośredni eksperyment porównawczy 4-cykli $\mathbb{Z}/2$ (P-384) vs $\mathbb{Z}/6$ (BLS12-381) na wspólnym silniku `12×u32`, `k_confirm_cycles`, format DP + `memcmp` replay, *clamping* RFC 8032 (`445` wolnych bitów Ed448). **Rysunek 2**. |
| **VI. Experimental Evaluation (Dual-Blackwell: 82 SM & 188 SM)** | `2,75 s.` | Metodologia (`2 × 6 = 12` zrównoważonych permutacji A/B/C, dokładny test znaków, NVML 1 Hz, `ncu` Roofline, `-mbmi2 -madx` CPU). Wyniki `H1`–`H5` (w tym jawny wynik `P5-2T` vs `1T-P4`, 1:1 `aburan28`, 300 s burn-in, `ncu`, żywe 56/64-bit Kangaroo). **Tabele III–V**, **Rysunki 3–4**. |
| **VII. Cryptanalytic Security Implications (CNSA 2.0, RFC 8032, ZK)** | `0,75 s.` | Tabele graniczne pełnego ECDLP oraz częściowego wycieku klucza Kangaroo (z jawnym ogonem DP $m \cdot 2^d$) dla P-384, Ed448 (po clampingu) i BLS12-381 $\mathbb{G}_1$ (`255`-bit podgrupa). **Tabela VI**. |
| **VIII. Related Work, Limitations & Conclusion** | `0,5 s.` | Kontrast wobec Buran–Nguyen (`ePrint 2026/2469`), `gECC` (`ACM TACO 2025`), MSM ZK, ograniczenia (próg 521-bit `P5-4T`) i podsumowanie. |
| **References** | `0,5 s.` | `~35–42` precyzyjnych pozycji. |
| **SUMA MANUSKRYPTU GŁÓWNEGO** | **`13,0 s.`** | *Twardo `<= 13` stron IEEE TIFS!* |

**Zawartość *Supplemental Material* (online + aneksy pełnej wersji ePrint):**
- **Dodatek A:** Pełne wyprowadzenie limbowe i listing PTX reduktorów `128-128-128` (P-384) i `224-224` / 2T-Karatsuba (Ed448);
- **Dodatek B:** Kompletne tabele `2 × 6 = 12` zrównoważonych permutacji A/B/C z rozkładami NVML na obu GPU (`82` SM i `188` SM);
- **Dodatek C:** Pełne formalne certyfikaty pierwszości (BLS $N+1$ dla $p_{448}$, Pratt $N-1$ dla $r_{255}$ oraz ECPP dla pozostałych parametrów i dyskryminantów CM);
- **Dodatek D:** Kompletny rejestr instancji Kangaroo 64-bit (`g_x, g_y, q_x, q_y, k_found`), instrukcja reprodukcji w Dockerze + `SHA256SUMS`.
