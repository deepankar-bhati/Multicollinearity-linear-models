# Math and design notes

**Part A** summarises the key results. **Part B** is an FAQ on the design choices.
**Part C** is the detailed reference behind both. Every number comes from `results/metrics.json`, `results/diagnostics.json`,
`results/models.json` or `results/data_audit.json` (`python -m src.run_pipeline`).
The C6H6 basis comparison, the NOx fold statistics and the PCR fold breakdown are in
`metrics.json → supplementary`. All numbers are for
the **primary design**: `CO(GT)` ~ `PT08.S1`–`S5` + `T`, `RH`, `AH`, n = 7,344 hourly
rows, 5 expanding-window folds with `gap = 24` rows, mean ± SD over folds.

---

## Part A: summary

### A1. Ridge penalty scaling: HKB vs Lawless–Wang

Standardise Z = (X − x̄)/s with ddof = 0, so Z′Z = nR. sklearn solves
(Z′Z + αI)w = Z′y_c. The classical estimators live in **correlation form**
Z_u = Z/√n with (R + kI)w_u = Z_u′y_c. Substituting Z = √n·Z_u gives **α = n·k** and
w = w_u/√n.

- **HKB:** k = pσ̂²/(b_u′b_u). Since b_u = √n·b_z, applying the same formula in Z space
  gives n·k automatically, so HKB is **scale-consistent**. α = 0.848971 either way.
- **LW:** k = pσ̂²/Σ dⱼγⱼ² (with dⱼ the eigenvalues of R and γ = V′b_u). The denominator
  equals ‖Zb_z‖², the fitted sum of squares, which is the same in every scaling. Applied
  naively in Z space it gives α = 1.386715e-04 instead of **1.018403**, which is
  **n = 7,344 times too small**.
- In both, σ̂² = RSS_OLS/(n − p − 1) = 0.233016. Both are checked against SVD and sklearn
  to ≤ 2.4e-15.

### A2. sklearn `RidgeCV` is LOO, not GCV

With hat matrix H(α) = 11′/n + Z(Z′Z + αI)⁻¹Z′:

- **LOO** (sklearn's default `cv=None`, despite the parameter name `gcv_mode`) is
  Σ (eᵢ/(1 − hᵢᵢ))² / n. It is exact, using each row's own leverage.
- **GCV** (Golub–Heath–Wahba) is (RSS/n)/(1 − tr H/n)². It replaces every hᵢᵢ with the
  average, and tr H = 1 + df(α). Implemented separately and checked against the explicit
  hat matrix.
- Both assume exchangeable rows. Under autocorrelation a held-out hour's neighbours are
  in training, which rewards fitting more closely. Full-sample choices: GCV 0.4467,
  LOO 1.9953, inner time-series CV 3.9811.

### A3. Belsley condition indices: raw vs unit-length vs centred

ηₖ = μ_max/μₖ from the SVD of the design; the VDP is component k's share of Var(bⱼ).

| Scaling | Max η (primary) | What it measures |
|---|---:|---|
| Raw + intercept | 39,935.8 | Mostly **units** (sensors ~1,000 vs AH ~1). Rescaling one column can change it by > 100×. |
| Unit-length + intercept (Belsley) | 64.4 | Genuine dependence, **including the intercept**: CI 64.4 is const + S3 + S4 (S3 falls as S4 rises, so a weighted sum of the two is close to constant); CI 43.0 is T–RH–AH; CI 46.6 is S1–S2 (competing). |
| Centred + unit-length | 10.85 | √(λ_max/λ_min) of R. Blind to the intercept: centring makes it orthogonal, so that dependency then affects only b₀. |

The 0.5-VDP rule needs two variables on one component. S2's variance is split 0.477 /
0.440 between the CI 46.6 and 64.4 components, so S1–S2 is flagged as a **competing**
dependency rather than silently dropped.

### A4. Why textbook Cov(b) understates variance by 8.45×

σ̂²(Z′Z)⁻¹ assumes i.i.d. homoscedastic errors. Both assumptions fail:

- **Autocorrelation:** Durbin–Watson 0.501; residual ρ₁ = 0.7481 (pair-Pearson);
  Ljung–Box p ≈ 0 at lags 1–48.
- **Heteroscedasticity:** Breusch–Pagan LM 846.5; complete-month residual SD ranges
  2.53× (Nov 2004 0.736 vs Aug 2004 0.292).

Positively correlated errors carry less information than n independent ones. The
calendar-day block bootstrap gives an OLS coefficient-variance trace of 0.02067, against
the formula's 0.002447: **8.45×**. Other schemes give 6.2–10.6×, and the 2-day blocks
give the most, so these are probably lower bounds. Newey–West HAC SEs at the Andrews bandwidth
(L = 42) are 2.2–3.7× the OLS SEs for the slopes.

### A5. Why adding C6H6 raises R² (it is not "collinearity helping")

`C6H6(GT)` is an exact monotone function of `PT08.S2(NMHC)`: Spearman 1.0000, and
3,772 distinct S2 values each map to one C6H6 value. On identical gap-24 folds, OLS
R² is:

- primary: 0.8391
- with C6H6 added: 0.8754
- with S2² added: 0.8750 (`supplementary.c6h6_basis_comparison`)
- with log(S2) added: 0.8742 (`supplementary.c6h6_basis_comparison`)

S2 and S2² explain 0.999905 of C6H6's variance. **C6H6 helps only as a nonlinear basis
function of S2.** It adds no new chemical signal, and collinearity does nothing to help.
It also inflates max VIF from 15.15 to 61.05.

### A6. Why the NOx(GT) target collapses out of sample (regime shift, not VIF)

In-sample R² is 0.8414; out of sample it is 0.6390 ± 0.2021. X is the CO design (max VIF
15.48 on these rows). Folds 1–2 train within March–September only (mean NOx 131.7 / 136.4 ppb):

- Fold 1 tests on a more volatile July–September (mean 147.2, SD 132.9). It predicts a
  mean of 93.5 and scores R² 0.4104.
- Fold 2 tests on September–December (mean 394.7). It predicts a mean of 283.3 and scores
  R² 0.4433.

Once autumn enters training, folds 3–4 score R² 0.8266 and 0.8267. All of these are in
`metrics.json → supplementary.nox_fold_stats`.

### A7. Jolliffe's warning, out of sample

PCR's whole −0.0145 mean R² gap to OLS comes from one fold (0-based fold 1,
n_train = 2,424). Inner CV there picked k = 6, giving R² 0.7225 against 0.7952 for OLS
(k = 8). Since (0.7225 − 0.7952)/5 = −0.0145, the other four folds pick k = 8 and match
OLS exactly. k = 7 scores the same as k = 6, so the loss is entirely **PC8**: 0.16% of
training predictor variance and 0.0009 of training R², yet its test-block scores have
corr² 0.158 with CO (`supplementary.pcr_fold_breakdown`). On the full sample, PC7 (0.51% of variance)
carries R² 0.0216, more than PC5 and PC6 together.

### A8. Precision caveats

- **The paired fold t-test is descriptive.** Ridge-TSCV − PCR R² is +0.0193 (t = 1.46,
  p = 0.218). Expanding-window training sets overlap heavily, so the 5 folds are not
  independent replications.
- **The bootstrap estimates full-sample coefficient uncertainty.** It resamples the full
  primary sample with the scaler frozen and α and k fixed. It does not estimate variance
  across outer-fold training sets.
- **Partly run:** the regime extension (§7) adds hour-of-day sin/cos terms. Lag terms, and any
  effect on residual autocorrelation, are still future work.
- **Reproducibility detail.** pandas 3 stores this index at microsecond resolution, so
  `index.asi8` steps are 3.6e9 while `Timedelta(hours=1).value` is 3.6e12 nanoseconds.
  An integer comparison silently made every row its own stretch (bootstrap blocks of
  1 h). Timedeltas are now compared directly, with a regression test.

---

## Part B: FAQ

**1. Why must VIF include an intercept?**
Without a constant, the raw columns give VIFs of 17–179 instead of a maximum of 15.15,
because the auxiliary R² is then uncentred: it rewards columns for having means far from
zero, not only for depending on each other. The maximum of 15.15 is
checked against diag(R⁻¹) to < 1e-8. Across the six linear designs the largest correct VIF is
65.49, and only with the sensor-derived benzene column. The 48-column design of §7 reaches
2,006.49.

**2. How should the raw condition index of about 40,000 be read?**
It comes from the raw design, so it mostly measures units. On Belsley's unit-length scaling
it is 64.4: real, strong dependence (> 30), and it names the culprits. Centred, it is
10.85. All three are reported because each answers a different question.

**3. Why does ridge barely improve on OLS?**
Tuning is not the cause. On the full sample, five different rules (HKB, LW, GCV, LOO, nested
TS-CV) all choose α between 0.45 and 3.98, and none sits on the 1e-4 to 1e7 grid edge. With
n = 7,344 the smallest eigenvalue of Z′Z is 262.7, so these α remove 0.25–2.21% of analytical
variance. Ridge has little to fix when n ≫ p.

**4. Can ridge cut coefficient variance by 25% without hurting accuracy?**
Yes, at α = 56.91: out-of-sample R² is 0.8392, against 0.8391 for OLS. But on the full
sample no data-driven rule selects that α. The 25% is also analytical, so it assumes i.i.d.
errors; the calendar-day bootstrap gives 30.01% at the same α. A variance reduction means
little without its α, its error assumptions and its accuracy, since α → ∞ removes 100%.

**5. Why do HKB and LW scale differently?**
HKB's denominator b′b is n times smaller in standardised space, so the formula gives α = n·k
by itself. LW's denominator is the fitted sum of squares, which does not scale at all. Plug LW
into standardised data naively and α comes out 7,344× too small. This is tested.

**6. Why not trust the OLS standard errors?**
Durbin–Watson is 0.50 and Breusch–Pagan LM is 846.5. The block bootstrap says the
textbook variance is 8.45× too small; HAC SEs are 2.2–3.7× larger. Under HAC,
`PT08.S5` (t −4.0 → −1.1) and `RH` (t −2.6 → −1.2) are no longer significant.

**7. Why gap = 24 and not 58, where the ACF first reaches zero?**
Dependence does not end at 58. That is where the daily cycle crosses zero; lag 72 is back to
+0.144. No finite gap removes diurnal dependence. 24 rows (≥ 25 clock hours; sklearn
counts rows) removes the strong short-range part. The ablation barely moves OLS R²:
0.8412 at gap 0, 0.8391 at gap 24, 0.8384 at gap 72.

**8. Why not use random K-fold?**
Shuffling puts neighbouring hours (ρ₁ ≈ 0.75) in train and test, so the model is
graded on near-copies of its training rows and never has to predict a later season. Every
model gets 0.8867 there, 0.043 to 0.062 above the chronological R², and that hides
the fold-to-fold spread (SD 0.0135 vs 0.04–0.06). Not all of that gap is leakage: random folds
also train on more rows (5,875 against 1,200–6,096). It is reported only as a labelled leaky
baseline.

**9. Is Ridge-TSCV (0.8438) better than OLS (0.8391)?**
Not demonstrably. The paired difference is +0.0048 (p = 0.507, descriptive), and it
comes mostly from fold 0, the smallest training set (n_train = 1,200), where inner CV
chose α = 44.7 (+0.0305 R² there). In the other folds Ridge-TSCV is 0.0061 *below*
OLS (fold 1) and within 0.0010 of it (folds 2–4).

**10. Adding benzene improves R² by 0.036. Does that show collinear features help?**
No. Benzene is a monotone transform of S2, so it acts as a curvature term. Adding S2²
gives 0.8750 vs 0.8754 with benzene. The right fix is a nonlinear S2 term, centred before
squaring: max VIF is 20.47 in the p = 11 design (§7), against 61.05 with the benzene column.
Centring matters because raw S2 and its square are as collinear as S2 and benzene; it does not
change the OLS fit.

**11. Is adding S2² cherry-picking, given that C6H6 is a curve in S2?**
For p = 11 on its own, it could be. So p = 15 squares all five metal-oxide sensors
and picks none: their response curves are nonlinear in general, not just S2's. It does at
least as well (OLS R² 0.8838, against 0.8799 for p = 11 and 0.8391 for p = 8). The
one-square-at-a-time ablation (§7) agrees: every sensor square beats the harmonic-only
reference, by +0.0105 to +0.0441, with S2² first. No meteorological square helps by more than
0.0001, and T² costs 0.0465, because fold 0 extrapolates in temperature. What p = 15 does not
fix: these designs were specified after the primary results were known, on the same folds. The gain
is exploratory until it is confirmed on new data.

**12. When is ridge useful here?**
- **p = 8: barely.** With n ≫ p the smallest eigenvalue of Z′Z is 262.7. The median outer α
  of 7.08 removes 3.86% of analytical variance (5.12% by bootstrap) and moves median R² by
  +0.0001.
- **p = 11: for stability only.** The median α of 100 removes 40.96% (35.37% by bootstrap),
  and median R² moves by −0.0009.
- **p = 48: for damage control.** In fold 0 OLS falls to R² 0.5056; ridge holds 0.8634. The
  coefficient norm drops from 4.73 to 0.79. 566 of 1,224 test rows lie more than 5 training
  SDs out on some column, and they carry 97.7% of the OLS excess error.
- **Not only fold 0.** It supplies 87.1% of the ridge gain, but ridge also wins folds 1–3 and
  loses fold 4 (+0.0133 on average). PCR does as well on average (0.8622 against 0.8583), and
  neither reaches the p = 15 models. Ridge limits the damage of an over-wide design; leaving
  those columns out works better.

---

# Part C: detailed reference

## 1. Time dependence: what the data actually look like

### 1.1 Two ACF estimators, and why both are reported

The complete-case series lives on a 9,357-hour grid with 2,013 empty hours, in
196 contiguous stretches. A lag-k pair counts only if both ends are observed, so lag k
has n_k < n pairs.

- **Sum-ratio** (statsmodels `missing="conservative"`):
  ρ̂ₖ = [Σ_pairs (xₜ−x̄)(xₜ₊ₖ−x̄) / n] / [Σ (xₜ−x̄)² / n].
  The numerator has only n_k terms but is divided by n, so ρ̂ₖ is attenuated by roughly
  n_k/n. It is still used where a positive semi-definite sequence is needed
  (Durbin–Levinson PACF, Ljung–Box).
- **Pair-Pearson:** an ordinary Pearson correlation over the n_k valid pairs at each
  lag. This is the better descriptive estimate of dependence at that lag.

| Series | Lag | n_k | Pair-Pearson | Sum-ratio |
|---|---:|---:|---:|---:|
| CO target | 1 | 7,148 | 0.8330 | 0.8070 |
| CO target | 24 | 6,574 | 0.6015 | 0.5411 |
| CO target | 72 | 6,031 | 0.3937 | 0.3343 |
| OLS residual | 1 | 7,148 | 0.7481 | 0.7239 |
| OLS residual | 24 | 6,574 | 0.3335 | 0.2949 |
| OLS residual | 72 | 6,031 | 0.1444 | 0.1218 |

### 1.2 "Lag 58" is a zero-crossing, not a decorrelation time

The residual ACF first enters the 95% white-noise band (±1.96/√n = ±0.0229) at lag 58
because the **daily oscillation crosses zero there**. Lags 59–60 are negative (−0.045,
−0.051), lag 72 is back to +0.144, and 10 lags beyond 58 are still outside the band.
For the CO target, the first in-band lag is 31, but ρ = 0.60, 0.43 and 0.39 at 24, 48
and 72 h. With a diurnal cycle this strong there is no finite lag beyond which
observations are independent. Every choice below is therefore a trade-off, not a cure.

### 1.3 Fragmentation: the hard constraint on any "L-hour window"

| Stretch length ≥ L | Stretches | Share of rows |
|---:|---:|---:|
| 12 h | 171 | 97.85% |
| 24 h | 94 | 75.31% |
| 48 h | 71 | 64.69% |
| 58 h | 61 | 57.41% |
| 72 h | 2 | 2.29% |

The median stretch is 23 h and the longest is 95 h. A 58-hour contiguous block exists
for only 57.4% of rows. A naive "block = 58 rows" on the gap-closed series would
silently splice across gaps, and "keep only stretches of at least 58 h" would discard
42.6% of the data. Both are rejected.

### 1.4 Heteroscedasticity

Breusch–Pagan LM = 846.5 (p ≈ 2e-177) and White LM = 2846.8 (p ≈ 0). Monthly residual
SD over complete months ranges from 0.292 (Aug 2004, n = 428) to 0.736 (Nov 2004,
n = 679), a 2.53× ratio (exactly 2.525); the partial months Mar 2004 and Apr 2005 are excluded.
Residuals are larger in the colder half of the year: 0.42–0.74 from October to March, against
0.29–0.37 from April to September.

**Consequence.** The textbook ridge and OLS covariance σ̂²(·)⁻¹ assumes i.i.d.
homoscedastic errors. **Both** parts fail here: the errors are autocorrelated (DW 0.50)
and heteroscedastic. Analytical variance-reduction percentages are therefore reported
only as algebra, never as inference.

---

## 2. Evaluation design under that constraint

### 2.1 `TimeSeriesSplit` gap counts ROWS, not hours

sklearn removes `gap` *rows* between the end of training and the start of each test
block. On complete-case rows this is at least `gap + 1` clock hours, and more whenever
a data gap falls in the removed rows. `models.fold_report` measures the realised
separation for every fold:

| `gap` (rows) | Train rows (fold 0 → 4) | Test rows | Clock separation per fold | Minimum |
|---:|---|---:|---|---:|
| 0 | 1,224 → 6,120 | 1,224 | 1, 1, 1, 1, 1 h | 1 h |
| 24 | 1,200 → 6,096 | 1,224 | 27, 26, 26, 25, 25 h | 25 h |
| 72 | 1,152 → 6,048 | 1,224 | 77, 74, 74, 74, 74 h | 74 h |

**Default gap = 24 rows (≥ 25 h).** It removes the strongest short-range dependence:
residual ρ falls from 0.75 at lag 1 to 0.33 at lag 24. It also keeps the last
training hour and the first test hour at least one full diurnal cycle apart. It does
**not** remove diurnal dependence; no finite gap can. gap = 0 and gap = 72 are reported
as an ablation. Test blocks are 1,224 rows (51 days' worth of hours), so cross-boundary leakage
affects at most the first day or so of each block either way.

### 2.2 Newey–West HAC standard errors

With scores gₜ = xₜeₜ and Bartlett weights wⱼ = 1 − j/(L+1):

  S = Γ₀ + Σⱼ₌₁ᴸ wⱼ(Γⱼ + Γⱼ′),   Cov(β̂) = (X′X)⁻¹ S (X′X)⁻¹.

**Bandwidth L, reported as a sensitivity table rather than a single "right" value:**

- Newey–West (1994) rule of thumb: L = ⌊4(n/100)^{2/9}⌋ = **10**.
- Andrews (1991) AR(1) plug-in for Bartlett. Fit AR(1) to each standardised score
  series (on pairs exactly 1 h apart), then
  α̂(1) = Σₐ 4ρₐ²σₐ⁴/((1−ρₐ)⁶(1+ρₐ)²) / Σₐ σₐ⁴/(1−ρₐ)⁴ = 6.942 and
  S_T = 1.1447(α̂(1)·T)^{1/3} = 42.44. Since statsmodels weights are 1 − j/(L+1),
  L = ⌈S_T⌉ − 1 = **42**.
- Fixed L = 24, 48, 72 (one to three diurnal cycles).

**How gaps are handled.** Two versions are computed side by side:

- **Row-lag HAC** (statsmodels): lags counted in rows of the gap-closed series. It wrongly
  pairs rows across the 195 joins.
- **Clock-lag HAC** (`models.hac_cov_clock`, amplitude-modulated; Parzen 1963, Datta & Du
  2012): scores are placed on the full hourly grid with gₜ = 0 in gaps, so Γⱼ uses only
  pairs exactly j hours apart. With no gaps it equals statsmodels exactly (tested to
  1e-10).

The two agree to within 5% here, so the gap structure does not drive the conclusions.

**Result.** At L = 42, HAC SEs are **2.2–3.7×** the ordinary SEs for the slopes (1.9–4.0×
over the whole range L = 10 to 72). t-statistics fall from 62.6 to 16.9 for `PT08.S2`, and
two coefficients lose significance: `PT08.S5(O3)` (t: −4.0 → −1.1) and `RH`
(t: −2.6 → −1.2). HC3 alone (heteroscedasticity only) changes SEs by 0.90–2.29×. Autocorrelation
is the larger effect for every slope except S2, where HC3 already gives 2.29× of the 3.72×.

### 2.3 Bootstrap for coefficient variance

Requirements: respect gaps, keep the diurnal cycle, use all rows, and use a fixed seed
(42). The bootstrap measures the sampling variance of the **full-sample** coefficients,
so it resamples the full primary sample (n = 7,344). It scores nothing on held-out
rows, so there is no train/test boundary to leak across.

**Contract** (also recorded in `results/metrics.json → meta.bootstrap_contract`):

- **Scaler frozen** at the full-sample `StandardScaler`. Every replicate's coefficients
  are on identical Z coordinates, so their variances are comparable. Only the intercept
  and centring are re-estimated, through weighted means.
- **α and k fixed** at their full-sample values. This isolates estimation variance
  given the penalty. HKB and LW α are also re-estimated per replicate (closed form) as a
  comparison, which adds the penalty's own sampling noise. Inner TS-CV is **not** re-run
  per replicate: resampled days have no chronological order to cross-validate, and it
  would cost about 1,000×.
- **Implementation.** Each replicate is a vector of row weights; coefficients come from
  weighted sufficient statistics. This equals refitting on the explicitly replicated
  rows to ≤ 1e-10 (tested against sklearn `LinearRegression`, `Ridge` and PCA+OLS).

Schemes (B = 1,000 each):

1. **Primary: calendar-day blocks.** 347 calendar days, 33 of them with fewer than
   12 rows. Draw 347 days with replacement and keep every observed row of each drawn
   day. n* therefore varies: **min 7,001, mean 7,340.1, SD 95.9, max 7,626.**
2. **Sensitivity: 2-day calendar blocks.** 183 blocks; n* from 6,812 to 7,841
   (mean 7,345.2, SD 164.4).
3. **Sensitivity: within-stretch stationary blocks** (Politis–Romano style, no wrap).
   Each block starts at a random row with a geometric nominal length, and it ends early
   at its stretch boundary. **Realised** mean block lengths, after truncation:

   | Nominal mean | Realised mean | Realised median | Blocks truncated by a stretch end |
   |---:|---:|---:|---:|
   | 12 h | 8.99 h | 7 h | 25% |
   | 24 h | 13.78 h | 10 h | 42% |
   | 48 h | 18.47 h | 14 h | 61% |

   These are therefore *not* 24 h or 48 h blocks. The median stretch of 23 h caps them.
4. **Explicit limit.** Blocks of at most 1–2 days break dependence at lags of 24 h and
   more (residual ρ₂₄ = 0.33, ρ₄₈ = 0.19), so bootstrap variances are probably **lower bounds**.
   Supporting this, the 2-day blocks give a larger OLS variance than 1-day blocks
   (trace 0.02589 vs 0.02067).

---

## 3. Ridge regression

### 3.1 Space and penalty scaling

Z = (X − x̄)/s with s the population SD (ddof = 0, exactly `StandardScaler`), so
Z′Z = nR. The intercept is unpenalised and equals ȳ. sklearn `Ridge(alpha=a)` solves

  min ‖y_c − Zw‖² + a‖w‖²  ⇒  w = (Z′Z + aI)⁻¹Z′y_c = V diag(dⱼ/(dⱼ² + a)) U′y_c.

The classical estimators are defined in **correlation form** Z_u = Z/√n (Z_u′Z_u = R) with
constant k: (R + kI)w_u = Z_u′y_c. Substituting gives **a = n·k** and w = w_u/√n.
Equivalently, a (1/n)-scaled loss (1/n)‖·‖² + λ‖w‖² corresponds to a = nλ. Both
identities are tested to 1e-10.

### 3.2 The two analytical estimators

With σ̂² = RSS_OLS/(n − p − 1):

- **HKB:** k = pσ̂²/(b̂_u′b̂_u). Because b̂_u = √n·b̂_z, the same formula applied in Z space
  gives n·k directly, so HKB is **scale-consistent**.
- **Lawless–Wang:** k = pσ̂²/Σⱼ dⱼγ̂ⱼ², with dⱼ the eigenvalues of R and γ̂ = V′b̂_u.
  The denominator equals ‖Zb̂_z‖² (the fitted sum of squares) in **any** scaling, so the
  formula applied naively in Z space gives an α that is **n times too small**
  (1.39e-04 instead of 1.018). The conversion a = n·k is mandatory.

| Estimator | k (correlation form) | α (sklearn) | df(α) |
|---|---:|---:|---:|
| HKB | 1.156e-04 | 0.8490 | 7.9911 |
| LW | 1.387e-04 | 1.0184 | 7.9893 |
| GCV (true Golub–Heath–Wahba) | — | 0.4467 | 7.9953 |
| sklearn `RidgeCV` default (exact LOO) | — | 1.9953 | 7.9792 |
| Inner `TimeSeriesSplit` (gap 24) | — | 3.9811 | 7.9587 |

For each α, the closed form via SVD, the normal equations, and sklearn agree to
≤ 2.4e-15. df(α) = Σ dⱼ²/(dⱼ² + α) out of p = 8.

### 3.3 Grid and boundary check

α ∈ logspace(−4, 7, 221), in sklearn units. On the full sample the optima sit 3.6–4.6
decades above the lower edge and 6.4–7.4 decades below the upper edge. Across all 15
outer training folds (3 gaps × 5 folds), none of the TS-CV, GCV or LOO optima is pinned
to a boundary.

### 3.4 What this already says about "ridge" here

Every estimator picks **very light shrinkage** (df ≈ 7.96–7.99 of 8 on the full sample).
With n = 7,344 and κ(R) = 118, the OLS coefficients are already precise, so there is
little variance for ridge to remove. LOO and GCV choose *smaller* α than time-series CV
(0.45–2.0 vs 4.0). That is the expected direction: under positive autocorrelation,
leave-one-out validates on rows whose neighbours are in training, which rewards fitting
more closely. Across the 15 outer training folds the TS-CV α varies from 1.4 to 158. The two
smallest training sets (folds 0 and 1) pick 22 to 63. Later folds pick 1.4 to 7.1, except fold 2
at gap 72, which picks the 158 (and about 2 at the other two gaps). This instability is a
finding, not noise to hide.

---

## 4. Principal component regression

Pipeline: `StandardScaler → PCA(svd_solver="full") → LinearRegression`. k is chosen by
inner `TimeSeriesSplit` on training rows only.

- Loadings are orthonormal: max|V′V − I| = 1.6e-15.
- **Back-transform.** The prediction is ŷ = c + (Z − μ_pca)V_kγ̂, so β̂_std = V_kγ̂,
  β̂_raw = β̂_std/s and b₀ = c − μ_pca·β̂_std − β̂_raw·x̄. This reproduces the pipeline's
  predictions to 3.6e-15. Full-rank PCR equals OLS to 1.9e-16.
- **Jolliffe's warning holds in this data.** PC7 carries 0.51% of predictor variance but
  explains R² = 0.0216, more than PC5 and PC6 together (0.0039). The inner-CV RMSE is
  non-monotone in k: k4 0.6239, k5 0.6604, k7 0.6075, k8 0.5623.
- **Inner CV selects k = 8 (no reduction) on the full sample and in 12 of 15 outer
  folds.** The exceptions are all fold 1, the second-smallest training set, which picks
  k = 6, 6 and 7 for gaps 0, 24 and 72. On this design PCR mostly *is* OLS. A
  variance-threshold rule (e.g. 95% of variance → k = 4) would cost fit: inner-CV RMSE
  0.6239 vs 0.5623 at k = 8.

---

## 5. Sign reversals (a collinearity symptom worth explaining)

`PT08.S5(O3)` correlates +0.854 with CO but has a **negative** OLS coefficient
(−0.00016, t_HAC = −1.1). `PT08.S4(NO2)` correlates +0.631 but its coefficient is −0.00056.
Given the other sensors, their unique contribution is small or opposite in sign. This is
the textbook collinearity symptom. §6.4 checks whether these signs are stable across
folds and bootstrap resamples.

---

## 6. What the evaluation shows

All numbers come from `results/metrics.json` (written by `python -m src.run_pipeline`).
Primary design, n = 7,344, five expanding-window folds of 1,224 test rows. Test R² uses
the test-fold mean.

### 6.1 Why ridge removes so little variance here (n ≫ p)

In the eigenbasis of Z′Z (eigenvalues eⱼ = dⱼ²), each component's coefficient variance
is multiplied by (eⱼ/(eⱼ + α))², so

  trace Cov_ridge / trace Cov_OLS = Σ eⱼ/(eⱼ+α)² / Σ 1/eⱼ.

Here eⱼ = n·λⱼ(R). Even the smallest correlation eigenvalue, λ_min = 0.0358, becomes
**e_min = 262.7** at n = 7,344; the smallest singular value of Z is √262.7 = 16.21. The
data-driven penalties are α = 0.45–3.98, all far below e_min. Every component therefore
keeps at least (262.7/266.7)² = 97% of its variance:

| α source | α | df | Analytical trace reduction | Bootstrap (calendar-day) reduction |
|---|---:|---:|---:|---:|
| GCV | 0.4467 | 7.9953 | 0.252% | 0.340% |
| HKB | 0.8490 | 7.9911 | 0.478% | 0.644% |
| LW | 1.0184 | 7.9893 | 0.573% | 0.771% |
| LOO | 1.9953 | 7.9792 | 1.116% | 1.500% |
| TS-CV (gap 24) | 3.9811 | 7.9587 | 2.206% | 2.949% |
| **α for 25% analytical** | **56.91** | 7.4835 | **25.000%** | 30.01% |

A 25% reduction needs α ≈ 57, about a fifth of e_min. **On the full sample no data-driven
method picks an α anywhere near it**; only nested TS-CV on some smaller outer training folds
does (§3.4). At α = 56.91 the outer-CV (gap 24) score is RMSE 0.5527 and R² 0.8392, against OLS
at RMSE 0.5508 and R² 0.8391. So a 25% cut costs almost no accuracy, but only with a hand-chosen
α. The 25% is also the i.i.d. formula's figure; the calendar-day bootstrap gives 30.01% at the
same α (Figure 08).

**The analytical variance is wrong in absolute terms.** The calendar-day bootstrap OLS
trace is 0.02067 against the i.i.d. formula's 0.002447, **8.45× larger** (6.2–10.6×
across schemes). Ratios of ridge to OLS variance are nearly scheme-invariant because
they are driven by α relative to eⱼ.

### 6.2 Out-of-sample comparison (gap 24, mean ± SD over 5 folds)

| Model | R² | RMSE (mg/m³) |
|---|---|---|
| OLS | 0.8391 ± 0.0388 | 0.5508 ± 0.1264 |
| Ridge-HKB | 0.8392 ± 0.0395 | 0.5506 ± 0.1274 |
| Ridge-LW | 0.8393 ± 0.0396 | 0.5504 ± 0.1277 |
| Ridge-GCV | 0.8390 ± 0.0394 | 0.5510 ± 0.1267 |
| Ridge-LOO | 0.8382 ± 0.0401 | 0.5520 ± 0.1268 |
| Ridge-TSCV | 0.8438 ± 0.0502 | 0.5418 ± 0.1453 |
| PCR-TSCV | 0.8246 ± 0.0645 | 0.5680 ± 0.1278 |

- **No model difference exceeds fold-to-fold dispersion.** The paired Ridge-TSCV − PCR
  R² difference is +0.0193 (SD 0.0295, t = 1.46, p = 0.218); Ridge-TSCV − OLS is +0.0048
  (p = 0.507). Every |mean difference| is smaller than each model's own fold SD. The
  expanding-window training sets overlap heavily, so these t-values are descriptive, not
  formal tests on independent replications.
- Ridge-TSCV's small edge comes almost entirely from fold 0 (1,200 training rows), where
  inner CV picked α = 44.7 and R² rose from 0.8836 to 0.9141. PCR's deficit is fold 1,
  where inner CV picked k = 6 (R² 0.7225 vs OLS 0.7952). That single fold accounts for
  the entire −0.0145 mean gap (§A7).
- **Gap ablation.** OLS R² is 0.8412 at gap 0, 0.8391 at gap 24 and 0.8384 at gap 72.
  The gap costs little because each test block holds 1,224 rows (51 days' worth of hours, spread over more calendar time).
- **Leakage baseline.** Random shuffled 5-fold gives R² 0.8867 for every model
  (+0.043 to +0.062 over chronological), with fold SD 0.0135. Shuffling neighbouring
  hours into train and test inflates the score and hides the fold-to-fold instability (FAQ 8).

### 6.3 Secondary designs (gap 24; n stated per row)

| Design | n | OLS R² | Ridge-TSCV R² | PCR-TSCV R² |
|---|---:|---|---|---|
| Primary | 7,344 | 0.8391 ± 0.0388 | 0.8438 ± 0.0502 | 0.8246 ± 0.0645 |
| + C6H6 (sensor-derived redundancy; same rows as primary) | 7,344 | 0.8754 ± 0.0367 | 0.8732 ± 0.0373 | 0.8600 ± 0.0352 |
| Primary on matched rows | 6,941 | 0.8460 ± 0.0296 | 0.8483 ± 0.0422 | 0.8304 ± 0.0483 |
| + NOx, NO2 analysers (matched) | 6,941 | 0.8665 ± 0.0392 | 0.8715 ± 0.0444 | 0.8556 ± 0.0452 |
| All non-NMHC features (matched) | 6,941 | 0.8760 ± 0.0399 | 0.8779 ± 0.0387 | 0.8757 ± 0.0419 |
| NOx(GT) target (RMSE in ppb) | 7,396 | 0.6390 ± 0.2021 | 0.6373 ± 0.2063 | 0.6286 ± 0.2133 |

Adding the sensor-derived C6H6 column raises R² by 0.036 on identical rows **only
because it acts as a nonlinear basis function of S2**. Adding S2² gives 0.8750 and
log(S2) gives 0.8742, against 0.8754 with C6H6 (§A5). It is not
new chemical signal, and collinearity is not helping; a centred S2² gives the same gain without
pushing max VIF to 61 (FAQ 10). The NOx(GT) target falls from 0.8414 in-sample to 0.6390
out of sample because of a seasonal regime shift, not collinearity (§A6).
Designs with analysers choose much larger TS-CV α (median 224–282). Seven
CV-selected α values in secondary designs (six TS-CV, one LOO), and none in the
primary, sit at the lower grid edge α = 1e-4. That means "no penalty": in those folds the
test R² equals that of OLS to within 1e-6. It does not mean the grid is too narrow at the top.

### 6.4 Sign stability (all 8 predictors)

| Predictor | Marginal r with CO | OLS coefficient (std) | Sign reversed? | Bootstrap flip rate | Fold flip rate |
|---|---:|---:|:---:|---:|---:|
| S1 | +0.8793 | +0.3889 | no | 0.000 | 0.0 |
| S2 | +0.9155 | +1.3731 | no | 0.000 | 0.0 |
| S3 | −0.7034 | +0.2046 | **yes** | 0.000 | 0.0 |
| S4 | +0.6307 | −0.1960 | **yes** | 0.000 | **0.4** |
| S5 | +0.8542 | −0.0637 | **yes** | 0.108 | 0.0 |
| T | +0.0221 | −0.2516 | yes (marginal r ≈ 0) | 0.000 | 0.0 |
| RH | +0.0489 | −0.0407 | yes (marginal r ≈ 0) | 0.091 | 0.2 |
| AH | +0.0486 | +0.0995 | no | 0.006 | 0.2 |

Bootstrap flip rates are for OLS on calendar days; ridge rates are within 0.015 of them.
Fold flip rates are for OLS over the 5 outer training folds.

- **S3** reverses sign stably: its positive coefficient never flips, and its 95%
  bootstrap interval is [+0.1425, +0.2978]. Given S1 and S2, the NOx-sensor response
  carries CO information with the opposite sign to its marginal relation.
- **S4** is stable within the full sample (interval [−0.3174, −0.0792]) but flips in 2
  of 5 expanding-window training sets. Its sign depends on which months are seen, which
  is non-stationarity rather than sampling noise.
- **S5** and **RH** have 95% intervals that include 0 ([−0.1547, +0.0288] and
  [−0.0979, +0.0180]). Their signs are not identified, matching their HAC t-statistics
  (−1.1 and −1.2).
- Ridge at the data-driven α does not stabilise any sign; at df ≈ 7.96 it barely moves
  the coefficients.

---

## 7. Regime stress-test extension (p = 11, 15, 48)

Results are in `metrics.json → regime_extension`; the README has the performance and variance
tables, and Figure 09 shows every fold.

**Construction, refitted on training rows only.** (1) Standardise the 8 raw columns. (2) Add
squares, or the full degree-2 expansion, of the standardised columns, plus sin and cos of
2πh·hour/24, a fixed function of the timestamp. (3) Standardise every column again, so that one
α penalises all of them equally. With nothing added, step 3 changes nothing and the path
reproduces the p = 8 models (tested). One SVD per inner training block gives the whole α path
and every PCR k; this matches a scikit-learn `Pipeline` grid search (tested).

**Condition indices.** The unit-length index uses the 8 raw columns, the added terms before
step 3 and an intercept, so p = 8 gives the same 64.4 as §A3. The z-score index uses the final
design.

**One square at a time.** OLS on the 8 features, sin/cos(24 h) and one square:

| Added square | R² | Change vs harmonic only | Folds improved | Fold 0 R² |
|---|---|---:|---:|---:|
| none (harmonic only) | 0.8358 ± 0.0559 | – | – | 0.8967 |
| `PT08.S1(CO)`² | 0.8668 ± 0.0388 | +0.0310 | 5 of 5 | 0.9018 |
| `PT08.S2(NMHC)`² | 0.8799 ± 0.0354 | +0.0441 | 5 of 5 | 0.9032 |
| `PT08.S3(NOx)`² | 0.8464 ± 0.0510 | +0.0105 | 4 of 5 | 0.9071 |
| `PT08.S4(NO2)`² | 0.8606 ± 0.0424 | +0.0248 | 4 of 5 | 0.9100 |
| `PT08.S5(O3)`² | 0.8684 ± 0.0353 | +0.0325 | 5 of 5 | 0.9085 |
| `T`² | 0.7893 ± 0.0821 | −0.0465 | 2 of 5 | 0.6647 |
| `RH`² | 0.8309 ± 0.0535 | −0.0049 | 1 of 5 | 0.8783 |
| `AH`² | 0.8359 ± 0.0553 | +0.0001 | 3 of 5 | 0.8963 |

- **S2² leads** and helps in all 5 folds. This fits §A5: S2 has the strongest marginal relation
  with CO (r = 0.9155), and that relation is curved.
- **T² fails by extrapolation.** The whole loss comes from fold 0 (0.6647 against 0.8967), which
  trains on March–May and tests on May–July. A square grows fastest where there is no data to
  pin it down.
- The harmonic alone (0.8358) does not beat the plain p = 8 design (0.8391).

This table is descriptive: no design was selected from it.
