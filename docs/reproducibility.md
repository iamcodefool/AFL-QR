# Reproduction Guide

This guide maps every table, figure, and numerical claim in the revised
manuscript and Supplementary Material S1--S10 to its exact command, output
files, and measured runtime. It is the companion to the Data and Code
Availability statement (Section 7) and Supplementary Section S10.

Repository URL:
**<https://github.com/iamcodefool/AFL-QR>**

---

## 1. Reference Environment

| Component | Specification |
| --- | --- |
| CPU | 11th Gen Intel Core i7-11800H (8 cores / 16 threads) |
| Physical RAM | 16,800,112,640 bytes (15.65 GiB; `N* = 22,912`) |
| OS | Windows 11, build 10.0.26300 |
| Python | 3.12.10 |
| NumPy / SciPy / pandas | 1.26.4 / 1.13.0 / 2.2.2 |
| matplotlib / scikit-learn / statsmodels | 3.8.4 / 1.4.2 / 0.14.2 |
| pytest / CVXPY (validation only) | 8.2.2 / Clarabel backend |

All reported numbers run on the CPU in double precision. Hybrid memory-based
threshold: `N* = floor(sqrt(0.25 * RAM / 8)) = 22,912` primal unknowns
(`aflqr.solver.memory_based_threshold`).

---

## 2. Implemented Algorithm Convention

The unified solver (`aflqr/solver.py`) implements Section 3 and Supplementary S5:

* **Standardized-residual splitting**: `r_{i,t} = (Y_{i,t} - alpha_i - X_t' beta_t) / sigma_{i,t}`
  with uniform penalty `rho = 1.0` across all constraints.
* **Exact conditioning**: global response scaling `s_Y = 1.4826 * MAD(Y)` and
  diagonal constraint balancing `D_W = (diag(d_2, ..., d_T) kron I_q) D` with
  `d_t = clip(lambda_1_scaled * w_t^fused, 1, 300)` (an exact linear
  reparameterization of Eq. (5) preserving the block-tridiagonal structure of
  `D_W' D_W`).
* **Over-relaxation & stopping**: `alpha_or = 1.6`, `mu = 1e-6`, Boyd--OSQP
  block-normalized primal/dual tolerances `eps_rel = 1e-4`, `eps_abs = 1e-5`
  (`1e-3` / `1e-4` in the large-scale timing table).
* **Exact & matrix-free linear solves**: `mode="exact"` uses
  `scipy.linalg.cholesky_banded` on the banded `beta` sector plus an `N x N`
  Schur complement (`O(Tq^3 + Tq^2 N + Tq N^2 + N^3)` one-time factorization,
  `O(Tq^2 + TNq + N^2)` per ADMM solve); `mode="pcg"` uses matrix-free PCG with
  block-diagonal or banded preconditioner (`O(Tq^2 + NT)` memory).
* **Exact active-set RBIC**: `2 * loss + df * ln(NT)` where `df` counts nonzero
  blocks directly from the exact-zero ADMM jump vector `theta_orig` using the
  scale-equivariant threshold `1e-6 * s_Y` plus `N` unpenalized intercepts,
  with the 1% flat-region sparsity rule (`selection="band_lambda"`).
* **Pilot & local scale**: `W_sigma = min(50, floor(T/5))`, `H = min(60, floor(T/3))`
  (floor `q + 5`), fixed Gaussian smoother `h = 0.5`, `gamma = 2`, `eta = 1e-6`,
  mean-normalized adaptive weights.

---

## 3. Paper Object -> Command -> Output -> Runtime

Run from the repository root:

| Paper object | Command | Primary outputs | Measured runtime |
| --- | --- | --- | --- |
| Offline smoke test (6/6 checks) | `python experiments/run_smoke.py` | `results/smoke.json` | 4.6 s |
| Unit + CVXPY test suite (102 tests) | `python -m pytest tests -q` | 102 passed | ~35 s |
| Illustrative figures (Supp. Figs. S1, S2, S8.1) | `python experiments/run_illustrations.py --sync-paper` | `figures/fig_{sim_data,volatility_comparison,pilot_mechanism}.pdf` | ~4 s |
| External validation (S6.2, S10.4) | `python experiments/run_validation.py` | `results/validation_{cvxpy,rho_invariance,equiv}.csv` | < 10 s |
| Table 1, Figs. 1--3, Supp. S7--S8 | `python experiments/run_simulations.py --workers 8 --fresh --sync-paper` | `results/raw_mc.csv`, `headline_stats.json`, `summary_*.csv`, `tol_stability_summary.csv`, `figures/sim_*.pdf` | ~18 min |
| Table 2, Supp. Table S8.9 (S8.10) | `python experiments/run_quantile_advantage.py --workers 6 --sync-paper` | `results/raw_tail_skew.csv`, `summary_tail_skew.csv`, `tail_skew_stats.json`, `tex_tab_tail_skew*.tex` | 2.7 min |
| Table 4, Supp. Table S6.1 & Fig. S6.1 | `python experiments/run_scalability.py --sync-paper` | `results/summary_bench.csv`, `bench_equiv.csv`, `bench_meta.json`, `figures/sim_bench_crossover.pdf` | 56.1 s |
| Table 3 (TCPD 32 series) & Supp. S8.9 (40 series) | `python experiments/run_tcpd.py --tcpd-root data/TCPD --sync-paper` | `results/tcpd_results.csv`, `tcpd_sanity.csv`, `tex_tab_tcpd.tex` | 2.8 min |
| Tables 5--6, Fig. 4, Supp. S9 | `python experiments/run_fama_french.py --sync-paper` | `results/ff_results.json`, `ff_*.csv`, `figures/emp_*.png` | 80.7 s |

---

## 4. Key Verified Numbers

### 4.1 External Solver Validation (`experiments/run_validation.py`)

* **CVXPY/Clarabel (`validation_cvxpy.csv`)**: 7/7 converged, relative objective
  difference `2.59e-10` to `6.12e-9`, `max|dbeta|` `5.03e-9` to `5.06e-7`
  (covering single-series QR at `tau = 0.5, 0.25`, panel QR in natural and
  decimal units, panel Huber, panel LS, and `T=100, N=5, q=3` with real pilot
  weights at `lambda1 = 1e5`).
* **Fixed-`rho` invariance (`validation_rho_invariance.csv`)**: 4/4 converged
  across `rho in {0.5, 1.0, 2.0, 5.0}`, relative objective diff `<= 2.26e-8`.
* **Exact vs. PCG (`validation_equiv.csv` & `bench_equiv.csv`)**: identical ADMM
  iteration counts, relative objective diff `2.46e-13` to `1.90e-11`,
  `max|dbeta| <= 9.81e-8`, 100% identical break sets up to `M = 20,025`.

### 4.2 Isolated-Process Scalability (`experiments/run_scalability.py`)

Each row runs in a fresh Python subprocess with synthetic fused weights
`w_t^fused ~ Uniform(0.5, 2.0)` and unit sparse weights `w_{t,j}^sparse = 1`
(`lambda1 = 0.5`, `lambda2 = 0.01`, `eps_rel = 1e-3`, `eps_abs = 1e-4`) so OS
`PeakWorkingSetSize` is isolated per configuration:

| T | q | N | M | mode | ADMM | CG | fit (s) | peak RSS (MB) | conv |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| 200 | 5 | 5 | 1,005 | exact | 190 | -- | 0.03 | 140.2 | yes |
| 200 | 5 | 5 | 1,005 | pcg | 190 | 1,388 | 0.17 | 140.3 | yes |
| 500 | 5 | 5 | 2,505 | exact | 210 | -- | 0.06 | 141.1 | yes |
| 500 | 5 | 5 | 2,505 | pcg | 210 | 1,553 | 0.28 | 140.9 | yes |
| 1,000 | 5 | 5 | 5,005 | exact | 220 | -- | 0.09 | 142.7 | yes |
| 1,000 | 5 | 5 | 5,005 | pcg | 220 | 1,559 | 0.47 | 142.6 | yes |
| 1,500 | 5 | 5 | 7,505 | exact | 185 | -- | 0.11 | 144.1 | yes |
| 1,500 | 5 | 5 | 7,505 | pcg | 185 | 1,316 | 0.55 | 144.0 | yes |
| 2,000 | 10 | 25 | 20,025 | exact | 370 | -- | 0.83 | 164.5 | yes |
| 2,000 | 10 | 25 | 20,025 | pcg | 370 | 2,441 | 3.02 | 157.0 | yes |
| 5,000 | 10 | 25 | 50,025 | pcg | 365 | 2,101 | 8.06 | 182.0 | yes |
| 10,000 | 10 | 25 | 100,025 | pcg | 375 | 2,092 | 22.23 | 221.9 | yes |

### 4.3 Converged Monte Carlo Study (`experiments/run_simulations.py`)

* **Convergence & tolerance stability**: 99.0% selected-model convergence across
  2,707 regression grid searches (99.35% across 18,949 individual fits; 100.0%
  for AFL-QR across all 919 baseline, main, break-structure, dimension, and
  `H`-sensitivity runs; 100.0% for AFL-Huber; 99.3% for LS-fused); interior
  `lambda1` selection in 96.3% (AFL-QR), 98.8% (AFL-Huber), and 95.7%
  (LS-fused); 10/10 identical break sets under tenfold tighter tolerance
  (`1e-4 -> 1e-5`, mean Jaccard `1.000`, `max|dF1| = 0.0000`).
* **Headline F1**: Scen. I (`1.000 / 1.000 / 0.933`), Scen. II
  (`0.996 / 0.996 / 0.839`), Main 27 cells (`1.000 / 1.000 / 0.926`), Heavy
  `alpha <= 1.7` (`1.000 / 1.000 / 0.835`), Breaks 18 cells
  (`0.978 / 0.946 / 0.929`; oracle `1.000 / 0.9994 / 0.9932`), Dims 18 cells
  (`1.000 / 1.000 / 0.943`) for AFL-QR / AFL-Huber / LS-fused ($L_2$ detectors
  `< 0.08`, with exact PELT matching DynP identically).
* **CRN sensitivity & ablations**: `H` sweep (`20..100`) gives F1 `1.000` and
  `|\hat t - t|` rising from `1.40` (`H=20`) to `2.95` (`H=100`); fixed
  `rho in {0.25, 0.5, 2.0, 5.0}` and `lambda2 = 0` give identical F1 `1.000`,
  `|\hat t - t| = 2.10`, 100% conv; bandwidth `h in {0.25, 0.5, 1.0, H/8, H/4}`
  sharpens `|\hat t - t|` monotonically from `2.15` to `0.35`.

* **Tail-quantile & skewed infinite-variance study (`experiments/run_quantile_advantage.py`)**:
  15 reps/design, 300 grid searches / 2,100 fits, `100.0%` selected convergence
  (`99.67%` grid convergence): on location--scale tail breaks, AFL-QR attains
  F1 `0.529--0.558` (Oracle `0.697--0.734`) under `t3` (`tau=0.10, 0.90`) and
  `0.591--0.656` (Oracle `0.715--0.752`) under `alpha=1.5` (`tau=0.15, 0.85`)
  versus `0.000` for Huber (`c=1.345` and `c=5.0`); on skewed `alpha=1.3`
  (`beta_sk=0.95`), AFL-QR (`tau=0.50`) achieves F1 `0.920`, MAE `0.104`, RMSE
  `0.155` versus `0.864 / 0.129 / 0.176` (`c=1.345`), `0.864 / 0.192 / 0.247`
  (`c=5.0`), and `0.366 / 0.531 / 1.898` (LS-fused).

### 4.4 TCPD Benchmark (`experiments/run_tcpd.py`)

* Evaluated with the official Van den Burg & Williams (2020) multi-annotator
  F1-measure (`margin = 5`) on a uniform 21-point half-decade grid
  `10^2 .. 10^12` (`fixed rho = 1.0`, zero runtime errors on 40/40 series):
  * **32 Table 3 series**: mean Oracle F1 = `0.849`, mean RBIC F1 = `0.651`
    (`27/32` selected conv, `652/672 = 97.0%` grid conv).
  * **All 40 archived series**: mean Oracle F1 = `0.853`, mean RBIC F1 = `0.621`
    (`33/40 = 82.5%` selected conv, `812/840 = 96.7%` grid conv).

### 4.5 Fama--French Application (`experiments/run_fama_french.py`)

* **16/16 2D grid fits converged** (`lambda1 in {10, ..., 1e8} x lambda2 in {0, 0.1}`,
  0.3--4.4 s each, median `1,770` iterations; total driver runtime `80.7 s`).
* **Exact active-set RBIC** decreases monotonically to the pooled model at
  `lambda1 = 1e8` (standardized loss `3,513.02`, `df = 30`, `RBIC = 7,321.1`),
  matching exact weighted `QuantReg` identically.
* **Benchmark descriptive sensitivity (`lambda1 = 1e3, lambda2 = 0`)**: cold
  start (`1,555` iters, `0.81` s) and warm start (`1,405` iters, `0.74` s) agree
  identically (`df = 1,515` vs `1,515`, Jaccard `1.000`, `max|dbeta| = 1.90e-5`);
  tenfold tighter tolerance (`1e-5`, `2,380` iters, `1.26` s, `df = 1,520`) gives
  Jaccard `1.000` (all 19/19 dates identical, `max|dbeta| = 2.48e-5`);
  `delta` sweep `{3, 6, 9, 12, 15, 18, 24}` gives `{69, 38, 26, 20, 19, 14, 13}`
  regimes.
