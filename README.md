# aflqr: Adaptive Fused-Lasso Quantile Regression for Structural Change Detection

Reference implementation of the **AFL-QR** framework accompanying:

> Li, C., Zheng, X., Hu, A., Mei, L., Meng, X. (2026).
> *Scalable robust structural change detection with adaptive fused-Lasso quantile
> regression.* Computational Statistics (major revision).

The package implements the complete pipeline of the revised manuscript: centered
rolling-MAD local scale estimation, robust rolling-window pilot adaptive weights,
a two-block proximal ADMM solver (exact banded Cholesky + Schur complement mode
and matrix-free preconditioned conjugate-gradient mode), exact active-set RBIC
tuning with the 1% flat-region sparsity rule, jump-strength detection with
non-maximum-suppression temporal $\delta$-aggregation, factor attribution, and
self-contained $L_2$ (exact PELT, BinSeg, Window, DynP) plus robust (AFL-Huber,
LS-fused) baselines.

> **Algorithm & Reported Configuration.**
> The released code implements the **revised** uniform-penalty consistent
> two-block proximal ADMM of Section 3 and Supplementary S5 with standardized
> residuals (`r = (Y - P) / sigma`), exact global-scale coordinate
> normalization (`s_Y = 1.4826 * MAD(Y)`), diagonal constraint balancing
> (`d_max = 300`), over-relaxation (`alpha_or = 1.6`), a single **fixed**
> penalty `rho = 1.0`, proximal term `mu = 1e-6`, and Boyd--OSQP block-normalized
> primal/dual stopping (`tol = 1e-4`, `eps_abs = 1e-5` across all reported
> Monte Carlo and empirical runs; `1e-3` / `1e-4` in the scalability timing table).
> All reported experiments use fixed pilot Gaussian smoothing `h = 0.5`
> (`smoothing_mode="fixed"`), local-scale window `W_sigma = min(50, floor(T/5))`,
> exact active-set degrees of freedom (`theta_orig` with scale-equivariant
> threshold `1e-6 * s_Y`), and the 1% flat-region sparsity rule
> (`selection="band_lambda"`). Optional `rho_adapt=True` and theory-compatible
> growing bandwidth `h = max(0.5, H/4)` (`smoothing_mode="theory"`) are also
> exposed and evaluated in ablations.

## Repository layout

```text
aflqr/            installable Python package (scale, weights, solver, tuning,
                  detect, metrics, baselines, data, simulate)
data/             bundled public Fama-French CSVs + data README + TCPD script
experiments/      deterministic drivers reproducing every table and figure
tests/            pytest suite (102 tests, CPU only, no network)
docs/             reproducibility.md (paper object -> command -> output map)
README.md  LICENSE  CITATION.cff  pyproject.toml  requirements.txt  .gitignore
```

## Installation

```bash
git clone https://github.com/iamcodefool/AFL-QR.git
cd AFL-QR
python -m pip install -e .
python -m pip install pytest          # optional, for the test suite
```

Core requirements: Python >= 3.9, NumPy, SciPy, pandas, matplotlib,
scikit-learn, statsmodels. `cvxpy` (Clarabel backend) is optional and used only
for external solver-optimality validation (`experiments/run_validation.py` and
`tests/test_cvxpy_and_scale.py`). The package has **no `ruptures` dependency**.

## Quick start

```python
import numpy as np
from aflqr import fit_quantile_fused, detect_breaks, aggregate_breaks_nms

rng = np.random.default_rng(0)
T = 200
x = np.ones((T, 1))
y = np.r_[np.zeros(100), np.full(100, 1.5)] + rng.standard_normal(T) * 0.3
model = fit_quantile_fused(y, x, lambda1=1.0, tau=0.5)
detection = detect_breaks(model.beta_path_, distance=10)
breaks = aggregate_breaks_nms(
    detection["change_points"], detection["jump_strength"], delta=12
)
print(breaks)  # ~[100]
```

## Smoke test (offline, ~4.6 s)

```bash
python experiments/run_smoke.py
```

Exercises the bundled Fama-French data loader, univariate and panel pipelines,
exact-vs-PCG machine-precision equivalence (`max|dbeta| = 8.9e-16`), self-contained
$L_2$ baselines, and `fit_quantile_fused`. Exits with code 0 only if all 6/6
checks pass. Measured runtime on the reference machine: **4.6 s**.

## Reproducing the paper

All drivers use fixed seeds and write outputs to `results/` (pass `--sync-paper`
from inside the revision workspace to copy LaTeX table fragments and figures
into the manuscript build tree):

| Paper object | Command | Measured runtime (reference CPU) |
| --- | --- | --- |
| Smoke test (6 checks) | `python experiments/run_smoke.py` | 4.6 s |
| Unit + CVXPY test suite (102 tests) | `python -m pytest tests -q` | ~35 s |
| Illustrative figures (Supp. Figs. S1, S2, S8.1) | `python experiments/run_illustrations.py --sync-paper` | ~4 s |
| External validation (CVXPY, fixed-$\rho$, exact-vs-PCG; S6.2, S10.4) | `python experiments/run_validation.py` | < 10 s |
| Table 1, Figures 1--3, Supp. S7--S8 (1,049 MC tasks + CRN + 10x tolerance) | `python experiments/run_simulations.py --workers 8 --fresh --sync-paper` | ~18 min |
| Table 2, Supp. Table S8.9 (S8.10; tail-quantile & skewed $\alpha$-stable, 60 tasks) | `python experiments/run_quantile_advantage.py --workers 6 --sync-paper` | 2.7 min |
| Table 4, Supp. Table S6.1 & Fig. S6.1 (isolated scalability up to $M=100{,}025$) | `python experiments/run_scalability.py --sync-paper` | 56.1 s |
| Table 3 (TCPD 32 series, official F1) & Supp. S8.9 (40 series) | `python experiments/run_tcpd.py --tcpd-root data/TCPD --sync-paper` | 2.8 min |
| Tables 5--6, Figure 4, Supp. S9 (16-cell converged Fama-French grid + oracle + $\delta$) | `python experiments/run_fama_french.py --sync-paper` | 80.7 s |

Convenience aliases `experiments/run_simulation.py` and
`experiments/run_extended_simulation.py` delegate directly to
`experiments/run_simulations.py`.

### Data

* **Fama--French (bundled):** `data/F-F_Research_Data_5_Factors_2x3.csv` and
  `data/25_Portfolios_5x5.csv` (Kenneth R. French Data Library; 1963-07 to
  2025-10, `T = 748`, `N = 25`, `q = 5`). Runs out of the box.
* **TCPD (not redistributed):** download with `python data/download_tcpd.py`
  (or clone `https://github.com/alan-turing-institute/TCPD.git`) and pass
  `--tcpd-root <path>` (or set the `TCPD_ROOT` environment variable).
* **Synthetic data:** generated deterministically by `aflqr/simulate.py`.

## Tests and external validation

```bash
python -m pytest tests -q
python experiments/run_validation.py
```

* **102/102 pytest tests pass** (CPU only, no network), including CVXPY/Clarabel
  optimality tests, exact global-scale equivariance, univariate/panel RBIC
  broadcasting guards, exact PELT vs. DynP equivalence, and official TCPD
  multi-annotator F1 verification.
* **CVXPY/Clarabel validation (`validation_cvxpy.csv`):** 7/7 converged
  (single-series QR $\tau \in \{0.5, 0.25\}$, panel QR natural & decimal,
  panel Huber, panel LS, and $T=100, N=5, q=3$ with real pilot adaptive weights
  at $\lambda_1=10^5$): relative objective diff `2.59e-10` to `6.12e-9`,
  `max|dbeta| <= 5.06e-7`.
* **Fixed-$\rho$ invariance (`validation_rho_invariance.csv`):** 4/4 converged
  across $\rho \in \{0.5, 1.0, 2.0, 5.0\}$, relative objective diff `<= 2.26e-8`.
* **Exact-vs-PCG equivalence (`validation_equiv.csv`, `bench_equiv.csv`):**
  identical ADMM iteration counts, relative objective diff `2.46e-13` to
  `1.90e-11`, 100% identical break sets up to $M = 20{,}025$.

## Reference hardware and software

Double precision on CPU: 11th Gen Intel Core i7-11800H (8 cores / 16 threads),
16,800,112,640 bytes RAM (15.65 GiB; hybrid threshold `N* = 22,912`),
Windows 11 (10.0.26300), Python 3.12.10, NumPy 1.26.4, SciPy 1.13.0,
pandas 2.2.2, matplotlib 3.8.4, scikit-learn 1.4.2, statsmodels 0.14.2,
pytest 8.2.2.

## Citation and license

Metadata are provided in `CITATION.cff`. Repository URL:
<https://github.com/iamcodefool/AFL-QR> (permanent archived DOI
snapshot at acceptance). License: MIT (see `LICENSE`).

## Contact

Corresponding author: Chujin Li, Huazhong University of Science and Technology,
Wuhan, China (<lichujin@hust.edu.cn>).
