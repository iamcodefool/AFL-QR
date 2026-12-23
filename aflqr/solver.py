"""Two-block proximal ADMM solver for Adaptive Fused-Lasso Quantile Regression.

Minimises the standardised penalised objective (Section 2, Eq. (5) of the
manuscript)

.. math::

    \\min_{\\alpha,\\beta}\\;
    \\sum_{i=1}^{N}\\sum_{t=1}^{T}
      \\ell\\!\\left(\\frac{Y_{i,t} - \\alpha_i - x_t^\\top \\beta_t}{\\hat\\sigma_{i,t}}\\right)
    + \\lambda_1 \\sum_{t=2}^{T} w_t^{\\mathrm{fused}} \\|\\beta_t - \\beta_{t-1}\\|_2
    + \\lambda_2 \\sum_{t=1}^{T}\\sum_{j=1}^{q} w_{t,j}^{\\mathrm{sparse}} |\\beta_{t,j}|,

where :math:`\\ell` is the check loss :math:`\\rho_\\tau` (AFL-QR), the Huber
loss (AFL-Huber), or the quadratic loss :math:`\\tfrac{1}{2} r^2` (LS-fused),
:math:`\\hat\\sigma_{i,t} > 0` is the pre-computed rolling-MAD local scale, and
the individual effects :math:`\\alpha_i` are unpenalised (omitted for a single
series :math:`N = 1`).

Exact linear coordinate & constraint preconditioning (Section 3 & Supp. S5)
---------------------------------------------------------------------------
Without altering the convex optimisation problem or its solution set:

1. **Global scale normalisation:** define :math:`s_Y = 1.4826\\,\\mathrm{MAD}(Y)`
   and work internally in scaled coordinates
   :math:`\\tilde Y = Y / s_Y`, :math:`\\tilde\\sigma = \\hat\\sigma / s_Y`,
   :math:`\\tilde\\eta = \\eta / s_Y`, with
   :math:`\\tilde\\lambda_k = \\lambda_k s_Y`.  Because
   :math:`(Y - P)/\\hat\\sigma = (\\tilde Y - \\tilde P)/\\tilde\\sigma`, this
   is an exact linear reparameterisation that keeps
   :math:`\\tilde\\Sigma_\\sigma = O(1)`.
2. **Diagonal constraint balancing:** introduce fixed positive diagonal weights
   :math:`d_t = \\operatorname{clip}(\\tilde\\lambda_1 w_t^{\\mathrm{fused}}, 1, d_{\\max})`
   and :math:`e_{t,j} = \\operatorname{clip}(\\tilde\\lambda_2 w_{t,j}^{\\mathrm{sparse}}, 1, d_{\\max})`
   with weighted constraints
   :math:`\\mathbf{r} = \\tilde{\\boldsymbol\\Sigma}_\\sigma^{-1}(\\tilde{\\mathbf Y} - \\mathbf{Z}\\tilde{\\boldsymbol\\eta})`,
   :math:`\\tilde{\\boldsymbol\\theta}_t = d_t(\\tilde{\\boldsymbol\\beta}_t - \\tilde{\\boldsymbol\\beta}_{t-1})`,
   :math:`\\tilde\\xi_{t,j} = e_{t,j}\\tilde\\beta_{t,j}`.
   When :math:`\\tilde\\lambda_k w \\le 1`, :math:`d_t = e_{t,j} = 1` identically
   and the constraints reduce verbatim to unweighted
   :math:`\\boldsymbol\\theta = \\mathbf{D}\\boldsymbol\\beta`,
   :math:`\\boldsymbol\\xi = \\boldsymbol\\beta`.  For strong adaptive fusion,
   diagonal balancing preserves the exact block-tridiagonal structure of
   :math:`\\mathbf{D}_W^\\top\\mathbf{D}_W` and enables rapid convergence under
   a **single fixed penalty** :math:`\\rho = 1` (with over-relaxation
   :math:`\\alpha_{\\mathrm{or}} = 1.6`).

Hybrid linear solver (Section 3.3)
----------------------------------
* ``'exact'`` -- banded Cholesky factorisation (LAPACK ``pbtrf``/``pbtrs``) of
  the block-tridiagonal :math:`\\boldsymbol\\beta` sector combined with an
  :math:`N \\times N` Schur complement for the individual effects.
* ``'pcg'``   -- matrix-free preconditioned conjugate gradients with the
  block-diagonal preconditioner of Section 3.3 / Supp. Eq. (S59) (or a banded-:math:`\\boldsymbol\\beta`
  preconditioner when :math:`\\max_t d_t > 1.5`, both :math:`O(Tq^2 + NT)` memory).
* ``'auto'``  -- selects ``'exact'`` when :math:`M = N + Tq \\le N^\\ast` and
  ``'pcg'`` otherwise, where
  :math:`N^\\ast = \\lfloor\\sqrt{c_{\\mathrm{mem}}\\,\\mathrm{RAM}/8}\\rfloor`.
"""

from __future__ import annotations

import ctypes
import math
import os
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky_banded, cho_solve_banded

from .scale import rolling_mad
from .weights import pilot_adaptive_weights

__all__ = [
    "AFLQR",
    "fit_quantile_fused",
    "global_scale",
    "quantile_prox",
    "huber_prox",
    "quadratic_prox",
    "_soft_threshold",
    "_group_soft_threshold",
    "available_memory_bytes",
    "memory_based_threshold",
    "default_memory_threshold",
]


# ---------------------------------------------------------------------------
# System memory and hybrid threshold
# ---------------------------------------------------------------------------
def available_memory_bytes():
    """Return total physical RAM in bytes (Windows / POSIX), or 8 GiB fallback."""
    try:
        if os.name == "nt":
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullTotalPhys)
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return int(pages * page_size)
    except Exception:  # pragma: no cover
        pass
    return 8 * 1024 ** 3


def memory_based_threshold(ram_bytes=None, c_mem=0.25):
    """Memory-based hybrid threshold ``N* = floor(sqrt(c_mem * RAM / 8))``."""
    if ram_bytes is None:
        ram_bytes = available_memory_bytes()
    return int(math.floor(math.sqrt(float(c_mem) * float(ram_bytes) / 8.0)))


default_memory_threshold = memory_based_threshold


# ---------------------------------------------------------------------------
# Scale & Proximal operators
# ---------------------------------------------------------------------------
def global_scale(y):
    """Global robust scale ``s_Y = 1.4826 * MAD(y)``."""
    arr = np.asarray(y, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 1.0
    s = 1.4826 * float(np.median(np.abs(arr - np.median(arr))))
    if not np.isfinite(s) or s <= 0.0:
        s = float(np.std(arr))
    return s if (np.isfinite(s) and s > 0.0) else 1.0


def quantile_prox(a, rho, tau):
    """Proximal map of the check loss: ``argmin_r rho_tau(r) + (rho/2)(r-a)^2``."""
    a = np.asarray(a, dtype=float)
    return a - np.clip(rho * a, tau - 1.0, tau) / rho


def huber_prox(a, rho, c=1.345):
    """Proximal map of the Huber loss with threshold ``c``."""
    a = np.asarray(a, dtype=float)
    abs_a = np.abs(a)
    quad = abs_a <= c * (1.0 + rho) / rho
    return np.where(quad, (rho / (1.0 + rho)) * a, a - np.sign(a) * (c / rho))


def quadratic_prox(a, rho):
    """Proximal map of ``0.5 * r^2``."""
    a = np.asarray(a, dtype=float)
    return (rho / (1.0 + rho)) * a


def _soft_threshold(v, threshold):
    v = np.asarray(v, dtype=float)
    return np.sign(v) * np.maximum(np.abs(v) - threshold, 0.0)


def _group_soft_threshold(v, threshold):
    """Row-wise block soft-thresholding of ``v`` (shape ``(m, q)``)."""
    v = np.asarray(v, dtype=float)
    thr = np.asarray(threshold, dtype=float).reshape(-1)
    norms = np.linalg.norm(v, ord=2, axis=1)
    active = norms > thr
    shrink = np.zeros_like(norms)
    shrink[active] = 1.0 - thr[active] / norms[active]
    return v * shrink[:, None]


# ---------------------------------------------------------------------------
# Main estimator
# ---------------------------------------------------------------------------
class AFLQR:
    """Adaptive fused-Lasso regression (quantile / Huber / LS) via two-block ADMM.

    Parameters
    ----------
    tau : float, default 0.5
        Quantile level (used when ``loss='quantile'``).
    lambda1, lambda2 : float, default 0.0
        Group-fused and elementwise-sparse penalty parameters.
    rho : float, default 1.0
        Fixed ADMM penalty parameter (in global-scale-normalised coordinates).
    mu : float, default 1e-6
        Small proximal stabiliser on the coefficient update.
    relax : float, default 1.6
        Over-relaxation parameter in ``[1, 2)`` (``1.0`` = plain ADMM).
    d_cap : float, default 300.0
        Upper cap on the diagonal constraint-balancing weights ``d_t`` and
        ``e_{t,j}`` (set to ``1.0`` to disable constraint balancing).
    gamma, eta : float
        Adaptive-weight exponent and stabiliser.
    H : int, optional
        Pilot rolling-window width.
    scale_window : int, optional
        Rolling-MAD scale window (default ``min(50, max(5, T // 5))``).
    standardize : bool, default True
        Standardise residuals by the local rolling-MAD scale.
    loss : {'quantile', 'huber', 'ls'}, default 'quantile'
    huber_c : float, default 1.345
    mode : {'auto', 'exact', 'pcg'}, default 'auto'
    pcg_prec : {'auto', 'diag', 'banded'}, default 'auto'
        Preconditioner for matrix-free PCG.  ``'auto'`` uses the block-diagonal
        preconditioner of Section 3.3 / Supp. Eq. (S59) when ``max(d_t) <= 1.5`` and the
        banded-``beta`` preconditioner otherwise.
    max_iter : int, default 15000
    tol : float, default 1e-4
        Relative primal/dual stopping tolerance (Boyd/OSQP block-norm rule).
    eps_abs : float, optional
        Absolute primal/dual tolerance (default ``0.1 * tol``).
    rho_adapt : bool, default False
        Optional Boyd residual balancing of ``rho`` (disabled in all reported
        experiments, which use a fixed ``rho``).
    record_history : bool, default True
        Record per-iteration diagnostics in ``history_``.
    record_objective : bool, default True
        Evaluate objective at every iteration when ``record_history=True``
        (set ``False`` in inner tuning loops for speed).
    """

    def __init__(
        self,
        tau=0.5,
        lambda1=0.0,
        lambda2=0.0,
        rho=1.0,
        mu=1e-6,
        relax=1.6,
        d_cap=300.0,
        gamma=2.0,
        eta=1e-6,
        H=None,
        scale_window=None,
        standardize=True,
        loss="quantile",
        huber_c=1.345,
        mode="auto",
        pcg_prec="auto",
        memory_threshold=None,
        max_iter=15000,
        tol=1e-4,
        tol_dual=None,
        eps_abs=None,
        rho_adapt=False,
        rho_interval=10,
        rho_growth=2.0,
        rho_min=1e-4,
        rho_max=1e6,
        cg_tol=1e-9,
        cg_max_iter=500,
        pilot_stride=1,
        pilot_method="auto",
        smoothing_sigma=0.5,
        smoothing_mode="fixed",
        dual_rescale="boyd",
        scale_coords=True,
        check_interval=1,
        record_history=True,
        record_objective=True,
        verbose=False,
    ):
        if loss not in ("quantile", "huber", "ls"):
            raise ValueError("loss must be 'quantile', 'huber' or 'ls'")
        if mode not in ("auto", "exact", "pcg"):
            raise ValueError("mode must be 'auto', 'exact' or 'pcg'")
        if not (0.0 < tau < 1.0):
            raise ValueError("tau must lie in (0, 1)")
        if not (1.0 <= relax < 2.0):
            raise ValueError("relax must lie in [1, 2)")
        if dual_rescale not in ("boyd", "inverse", "none"):
            raise ValueError("dual_rescale must be 'boyd', 'inverse' or 'none'")
        self.tau = float(tau)
        self.lambda1 = float(lambda1)
        self.lambda2 = float(lambda2)
        self.rho = float(rho)
        self.mu = float(mu)
        self.relax = float(relax)
        self.d_cap = float(d_cap)
        self.gamma = float(gamma)
        self.eta = float(eta)
        self.H = H
        self.scale_window = scale_window
        self.standardize = bool(standardize)
        self.loss = loss
        self.huber_c = float(huber_c)
        self.mode = mode
        self.pcg_prec = pcg_prec
        self.memory_threshold = memory_threshold
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.tol_dual = float(tol) if tol_dual is None else float(tol_dual)
        self.eps_abs = float(0.1 * tol) if eps_abs is None else float(eps_abs)
        self.rho_adapt = bool(rho_adapt)
        self.rho_interval = int(rho_interval)
        self.rho_growth = float(rho_growth)
        self.rho_min = float(rho_min)
        self.rho_max = float(rho_max)
        self.cg_tol = float(cg_tol)
        self.cg_max_iter = int(cg_max_iter)
        self.pilot_stride = int(pilot_stride)
        self.pilot_method = str(pilot_method)
        self.smoothing_sigma = None if smoothing_sigma is None else float(smoothing_sigma)
        self.smoothing_mode = str(smoothing_mode)
        self.dual_rescale = dual_rescale
        self.scale_coords = bool(scale_coords)
        self.check_interval = max(1, int(check_interval))
        self.record_history = bool(record_history)
        self.record_objective = bool(record_objective)
        self.verbose = bool(verbose)

    # ------------------------------------------------------------------
    # Data setup
    # ------------------------------------------------------------------
    def _prepare(self, y, x, weights, sigma=None):
        y = np.asarray(y, dtype=float)
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        single = y.ndim == 1
        if single:
            y = y.reshape(-1, 1)
        if y.ndim != 2:
            raise ValueError("y must be (T,) or (T, N)")
        T, N = y.shape
        if x.shape[0] != T:
            raise ValueError("y and x must have the same number of time periods")
        if not np.all(np.isfinite(y)) or not np.all(np.isfinite(x)):
            raise ValueError("y and x must be finite")

        self._single = single
        self._T, self._N, self._K = T, N, x.shape[1]
        self._ie = not single
        self._n_alpha = N if self._ie else 0
        self._M = self._n_alpha + T * self._K
        self._y_orig = np.ascontiguousarray(y)
        self._x = np.ascontiguousarray(x)

        # Local scale matrix Sigma_sigma (T, N).
        if sigma is not None:
            sig = np.asarray(sigma, dtype=float)
            if sig.ndim == 1:
                sig = sig.reshape(-1, 1)
            if sig.shape != y.shape:
                sig = np.broadcast_to(sig, y.shape).copy()
        elif self.standardize:
            window = self.scale_window
            if window is None:
                window = min(50, max(5, T // 5))
            sig = rolling_mad(y, window=window, center=True)
            if sig.ndim == 1:
                sig = sig.reshape(-1, 1)
        else:
            sig = np.ones_like(y)
        sig = np.maximum(np.ascontiguousarray(sig), 1e-12)
        self.sigma_ = sig

        # Adaptive weights.
        if weights is None:
            w_fused, w_sparse, beta_pilot = pilot_adaptive_weights(
                y[:, 0] if single else y,
                x,
                H=self.H,
                tau=self.tau,
                gamma=self.gamma,
                eta=self.eta,
                smoothing_sigma=self.smoothing_sigma,
                smoothing_mode=self.smoothing_mode,
                stride=self.pilot_stride,
                method=self.pilot_method,
            )
            self.beta_pilot_ = beta_pilot
        else:
            w_fused, w_sparse = weights
            self.beta_pilot_ = None
        wf = np.asarray(w_fused, dtype=float).ravel()
        ws = np.asarray(w_sparse, dtype=float).reshape(T, self._K)
        if T > 1 and wf.size != T - 1:
            raise ValueError("fused weights must have length T-1")
        self.weights_fused_ = wf
        self.weights_sparse_ = ws

        # Exact coordinate scaling by s_Y.
        sY = global_scale(y) if self.scale_coords else 1.0
        self.s_Y_ = float(sY)
        self._Ys = self._y_orig / sY
        self._sigs = sig / sY
        self._s = 1.0 / self._sigs                 # Sigma_tilde^{-1}
        self._s2 = self._s ** 2                    # Sigma_tilde^{-2}
        self._sY_vec = self._s * self._Ys          # == Y / sigma
        self._wsum_t = self._s2.sum(axis=1)        # (T,)
        self._wsum_i = self._s2.sum(axis=0)        # (N,)
        self._XtX = np.einsum("tq,tr->tqr", self._x, self._x)

        self._l1s = self.lambda1 * sY
        self._l2s = self.lambda2 * sY

        # Exact diagonal constraint balancing weights d_t, e_{t,j} >= 1.
        cap = max(1.0, self.d_cap)
        if T > 1 and self._l1s > 0.0 and cap > 1.0:
            self._d = np.clip(self._l1s * wf, 1.0, cap)
        else:
            self._d = np.ones(max(T - 1, 0), dtype=float)
        self._d2 = self._d ** 2

        if self._l2s > 0.0 and cap > 1.0:
            self._e_sp = np.clip(self._l2s * ws, 1.0, cap)
        else:
            self._e_sp = np.ones((T, self._K), dtype=float)
        self._e_sp2 = self._e_sp ** 2

        self._lap_diag = np.zeros(T, dtype=float)
        if T > 1:
            self._lap_diag[:-1] += self._d2
            self._lap_diag[1:] += self._d2

        # Linear-solver mode selection.
        thr = (
            int(self.memory_threshold)
            if self.memory_threshold is not None
            else memory_based_threshold()
        )
        self.memory_threshold_ = thr
        if self.mode == "auto":
            self.mode_ = "exact" if self._M <= thr else "pcg"
        else:
            self.mode_ = self.mode
        if self.pcg_prec == "auto":
            max_d = float(np.max(self._d)) if self._d.size else 1.0
            self._pcg_prec = "banded" if max_d > 1.5 else "diag"
        else:
            self._pcg_prec = self.pcg_prec

        # Direct quadratic eta-step for smooth LS loss (exact same objective).
        self._direct_ls = (self.loss == "ls")

    # ------------------------------------------------------------------
    # Linear algebra (banded Cholesky + Schur complement; matrix-free PCG)
    # ------------------------------------------------------------------
    def _beta_diag_blocks(self, rho):
        T, q = self._T, self._K
        data_mult = (1.0 / rho) if self._direct_ls else 1.0
        diag = (data_mult * self._wsum_t)[:, None, None] * self._XtX
        diag = diag + (self._lap_diag + self.mu / rho)[:, None, None] * np.eye(q)[None]
        for j in range(q):
            diag[:, j, j] += self._e_sp2[:, j]
        return diag

    def _build_banded_cholesky(self, diag):
        T, q = self._T, self._K
        n = T * q
        ab = np.zeros((q + 1, n), dtype=float)
        # Vectorised fill of lower-banded storage (bandwidth q).
        idx = np.arange(T) * q
        for j in range(q):
            cols = idx + j
            for i in range(j, q):
                ab[i - j, cols] = diag[:, i, j]
            if T > 1:
                ab[q, cols[:-1]] = -self._d2
        return cholesky_banded(ab, lower=True)

    def _factorize(self, rho):
        diag = self._beta_diag_blocks(rho)
        self._cb = self._build_banded_cholesky(diag)
        if self._ie:
            T, N, q = self._T, self._N, self._K
            data_mult = (1.0 / rho) if self._direct_ls else 1.0
            Cmat = (data_mult * self._s2[:, None, :] * self._x[:, :, None]).reshape(T * q, N)
            AinvC = cho_solve_banded((self._cb, True), Cmat)
            S = np.diag(data_mult * self._wsum_i + self.mu / rho) - Cmat.T @ AinvC
            self._Cmat = Cmat
            self._AinvC = AinvC
            self._Scho = cho_factor(S)
        self._factor_rho = rho

    def _prepare_pcg(self, rho):
        diag = self._beta_diag_blocks(rho)
        data_mult = (1.0 / rho) if self._direct_ls else 1.0
        self._Pa = 1.0 / (data_mult * self._wsum_i + self.mu / rho) if self._ie else np.zeros(0)
        if self._pcg_prec == "banded":
            self._cb = self._build_banded_cholesky(diag)
        else:
            self._Pinv = np.linalg.inv(diag)
        self._pcg_rho = rho

    def _solve_exact(self, ba, bb, rho):
        if self._factor_rho != rho:
            self._factorize(rho)
        yv = cho_solve_banded((self._cb, True), bb.reshape(-1))
        if not self._ie:
            return np.zeros(0), yv.reshape(self._T, self._K)
        alpha = cho_solve(self._Scho, ba - self._Cmat.T @ yv)
        beta = (yv - self._AinvC @ alpha).reshape(self._T, self._K)
        return alpha, beta

    def _matvec(self, alpha, beta, rho):
        X, s2 = self._x, self._s2
        data_mult = (1.0 / rho) if self._direct_ls else 1.0
        xb = np.einsum("tq,tq->t", X, beta)
        if self._ie:
            pa = (data_mult * s2) * (alpha[None, :] + xb[:, None])
            oa = pa.sum(axis=0) + (self.mu / rho) * alpha
            w = pa.sum(axis=1)
        else:
            oa = np.zeros(0)
            w = (data_mult * self._wsum_t) * xb
        ob = w[:, None] * X + (self._e_sp2 + self.mu / rho) * beta
        if self._T > 1:
            df = self._d2[:, None] * (beta[1:] - beta[:-1])
            ob[:-1] -= df
            ob[1:] += df
        return oa, ob

    def _apply_prec(self, ra, rb):
        za = self._Pa * ra if self._ie else np.zeros(0)
        if self._pcg_prec == "banded":
            zb = cho_solve_banded((self._cb, True), rb.reshape(-1)).reshape(self._T, self._K)
        else:
            zb = np.einsum("tqj,tj->tq", self._Pinv, rb)
        return za, zb

    def _solve_pcg(self, ba, bb, a0, b0, rho):
        if self._pcg_rho != rho:
            self._prepare_pcg(rho)
        alpha, beta = a0.copy(), b0.copy()
        Aa, Ab = self._matvec(alpha, beta, rho)
        ra, rb = ba - Aa, bb - Ab
        bn = math.sqrt(float(ba @ ba) + float(np.sum(bb * bb))) or 1.0
        tol_abs = self.cg_tol * bn
        za, zb = self._apply_prec(ra, rb)
        pa, pb = za.copy(), zb.copy()
        rz = float(ra @ za) + float(np.sum(rb * zb))
        cg = 0
        for it in range(1, self.cg_max_iter + 1):
            if math.sqrt(float(ra @ ra) + float(np.sum(rb * rb))) <= tol_abs:
                break
            Apa, Apb = self._matvec(pa, pb, rho)
            pAp = float(pa @ Apa) + float(np.sum(pb * Apb))
            if pAp <= 0.0:
                break
            step = rz / pAp
            alpha += step * pa
            beta += step * pb
            ra -= step * Apa
            rb -= step * Apb
            cg = it
            za, zb = self._apply_prec(ra, rb)
            rz_new = float(ra @ za) + float(np.sum(rb * zb))
            if rz <= 0.0:
                break
            coef = rz_new / rz
            pa = za + coef * pa
            pb = zb + coef * pb
            rz = rz_new
        return alpha, beta, cg

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _pred_scaled(self, alpha, beta):
        xb = np.einsum("tq,tq->t", self._x, beta)[:, None]
        if self._ie:
            return alpha[None, :] + xb
        return np.repeat(xb, self._N, axis=1)

    def _AT_blocks(self, wr, wth, wxi):
        if wr is not None:
            sw = self._s * wr
            oa_r = sw.sum(axis=0) if self._ie else np.zeros(0)
            ob_r = sw.sum(axis=1)[:, None] * self._x
        else:
            oa_r = np.zeros(self._n_alpha)
            ob_r = np.zeros((self._T, self._K))
        ob_th = np.zeros((self._T, self._K))
        if self._T > 1:
            dw = self._d[:, None] * wth
            ob_th[0] -= dw[0]
            if self._T > 2:
                ob_th[1:-1] += dw[:-1] - dw[1:]
            ob_th[-1] += dw[-1]
        ob_xi = self._e_sp * wxi
        return oa_r, ob_r, ob_th, ob_xi

    def _ridge_start(self):
        s2, Ys, X = self._s2, self._Ys, self._x
        if self._ie:
            alpha = np.sum(s2 * Ys, axis=0) / np.maximum(self._wsum_i, 1e-12)
            res = Ys - alpha[None, :]
        else:
            alpha = np.zeros(0)
            res = Ys
        rhs = np.einsum("tn,tn,tq->tq", s2, res, X)
        A0 = self._wsum_t[:, None, None] * self._XtX + 1e-6 * np.eye(self._K)[None]
        beta = np.linalg.solve(A0, rhs[:, :, None])[:, :, 0]
        return alpha, beta

    def _objective_from_scaled(self, alpha, beta):
        pred = self._pred_scaled(alpha, beta)
        r = self._sY_vec - self._s * pred
        if self.loss == "quantile":
            L = float(np.sum(r * (self.tau - (r < 0.0))))
        elif self.loss == "huber":
            ar = np.abs(r)
            c = self.huber_c
            L = float(np.sum(np.where(ar <= c, 0.5 * r * r, c * (ar - 0.5 * c))))
        else:
            L = 0.5 * float(np.sum(r * r))
        P1 = 0.0
        if self._T > 1 and self._l1s > 0.0:
            P1 = self._l1s * float(np.sum(self.weights_fused_ * np.linalg.norm(np.diff(beta, axis=0), axis=1)))
        P2 = 0.0
        if self._l2s > 0.0:
            P2 = self._l2s * float(np.sum(self.weights_sparse_ * np.abs(beta)))
        return L + P1 + P2

    def objective(self, z=None, y=None, x=None):
        """Evaluate the standardised penalised objective (in original units)."""
        if z is None:
            alpha, beta = self.alpha_, self.beta_path_
        else:
            z = np.asarray(z, dtype=float).ravel()
            alpha = z[: self._n_alpha] if self._ie else np.zeros(0)
            beta = z[self._n_alpha :].reshape(self._T, self._K)
        y_arr = self._y_orig if y is None else np.asarray(y, dtype=float)
        if y_arr.ndim == 1:
            y_arr = y_arr.reshape(-1, 1)
        x_arr = self._x if x is None else np.asarray(x, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(-1, 1)
        xb = np.einsum("tq,tq->t", x_arr, beta)[:, None]
        pred = (alpha[None, :] + xb) if self._ie else np.repeat(xb, y_arr.shape[1], axis=1)
        r = (y_arr - pred) / self.sigma_
        if self.loss == "quantile":
            L = float(np.sum(r * (self.tau - (r < 0.0))))
        elif self.loss == "huber":
            ar = np.abs(r)
            c = self.huber_c
            L = float(np.sum(np.where(ar <= c, 0.5 * r * r, c * (ar - 0.5 * c))))
        else:
            L = 0.5 * float(np.sum(r * r))
        P1 = 0.0
        if beta.shape[0] > 1 and self.lambda1 > 0.0:
            P1 = self.lambda1 * float(
                np.sum(self.weights_fused_ * np.linalg.norm(np.diff(beta, axis=0), axis=1))
            )
        P2 = 0.0
        if self.lambda2 > 0.0:
            P2 = self.lambda2 * float(np.sum(self.weights_sparse_ * np.abs(beta)))
        return L + P1 + P2

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------
    def fit(self, y, x, weights=None, sigma=None, init=None):
        """Fit the model by two-block proximal ADMM.

        Parameters
        ----------
        y : array_like, shape (T,) or (T, N)
        x : array_like, shape (T, q)
        weights : tuple ``(w_fused, w_sparse)``, optional
        sigma : array_like, optional
            Pre-computed local scale matrix ``Sigma_sigma``; estimated via
            centred rolling MAD when omitted.
        init : ndarray or AFLQR, optional
            Warm start: either a stacked parameter vector ``[alpha; vec(beta)]``
            in original units or a previously fitted ``AFLQR`` instance.
        """
        t_start = time.perf_counter()
        self._prepare(y, x, weights, sigma=sigma)
        T, N, q, na = self._T, self._N, self._K, self._n_alpha
        rho = float(self.rho)
        relax = self.relax
        sY = self.s_Y_
        s = self._s
        sY_vec = self._sY_vec
        d = self._d
        e_sp = self._e_sp
        direct_ls = self._direct_ls

        self._factor_rho = None
        self._pcg_rho = None
        if self.mode_ == "exact":
            self._factorize(rho)
        else:
            self._prepare_pcg(rho)

        # Initial point (and optional warm start).
        if isinstance(init, AFLQR) and hasattr(init, "beta_path_") and init.beta_path_.shape == (T, q):
            alpha = (init.alpha_ / sY).copy() if self._ie else np.zeros(0)
            beta = (init.beta_path_ / sY).copy()
        elif init is not None:
            arr = np.asarray(init, dtype=float).ravel()
            if arr.size == self._M and np.all(np.isfinite(arr)):
                alpha = (arr[:na] / sY).copy() if self._ie else np.zeros(0)
                beta = (arr[na:].reshape(T, q) / sY).copy()
            else:
                alpha, beta = self._ridge_start()
        else:
            alpha, beta = self._ridge_start()

        r = None if direct_ls else (sY_vec - s * self._pred_scaled(alpha, beta))
        u = None if direct_ls else np.zeros_like(r)
        theta = d[:, None] * np.diff(beta, axis=0) if T > 1 else np.zeros((0, q))
        xi = e_sp * beta
        v = np.zeros_like(theta)
        z = np.zeros_like(xi)

        # Precompute LS data rhs (constant across iterations when direct_ls).
        if direct_ls:
            ls_w = self._s2 * self._Ys
            ls_ba = ls_w.sum(axis=0) if self._ie else np.zeros(0)
            ls_bb = ls_w.sum(axis=1)[:, None] * self._x
            ls_data_norm = math.sqrt(float(ls_ba @ ls_ba) + float(np.sum(ls_bb ** 2)))

        p_dim = (0 if direct_ls else N * T) + max(T - 1, 0) * q + T * q
        sq_p = math.sqrt(max(p_dim, 1))
        sq_n = math.sqrt(max(self._M, 1))
        nc = 0.0 if direct_ls else math.sqrt(float(np.sum(sY_vec ** 2)))

        history = {
            "iter": [],
            "primal_res": [],
            "dual_res": [],
            "rho": [],
            "objective": [],
            "cg_iters": [],
            "time": [],
        }

        converged = False
        n_iter = 0
        total_cg = 0
        rp = float("inf")
        sd = float("inf")
        ep = float("inf")
        ed = float("inf")

        thr1_base = (self._l1s * self.weights_fused_ / d) if T > 1 else np.zeros(0)
        thr2_base = self._l2s * self.weights_sparse_ / e_sp
        check_int = 1 if self.record_history else self.check_interval

        for k in range(1, self.max_iter + 1):
            n_iter = k
            thr1 = thr1_base / rho
            thr2 = thr2_base / rho

            # ---- 1. Coefficient (eta) update -----------------------------
            if direct_ls:
                ba = (1.0 / rho) * ls_ba
                bb = (1.0 / rho) * ls_bb
            else:
                w = s * (sY_vec - r + u)
                ba = w.sum(axis=0) if self._ie else np.zeros(0)
                bb = w.sum(axis=1)[:, None] * self._x

            if T > 1:
                g = d[:, None] * (theta - v)
                bb[0] -= g[0]
                if T > 2:
                    bb[1:-1] += g[:-1] - g[1:]
                bb[-1] += g[-1]
            bb = bb + e_sp * (xi - z)
            if self.mu > 0.0:
                bb = bb + (self.mu / rho) * beta
                if self._ie:
                    ba = ba + (self.mu / rho) * alpha

            if self.mode_ == "exact":
                alpha, beta = self._solve_exact(ba, bb, rho)
                cg_it = 0
            else:
                alpha, beta, cg_it = self._solve_pcg(ba, bb, alpha, beta, rho)
                total_cg += cg_it

            # ---- 2. Auxiliary updates (r, theta, xi) ---------------------
            Db = d[:, None] * np.diff(beta, axis=0) if T > 1 else np.zeros((0, q))
            Eb = e_sp * beta
            Db_h = relax * Db + (1.0 - relax) * theta
            Eb_h = relax * Eb + (1.0 - relax) * xi
            th_old, xi_old = theta, xi

            if not direct_ls:
                e = sY_vec - s * self._pred_scaled(alpha, beta)
                e_h = relax * e + (1.0 - relax) * r
                r_old = r
                arg = e_h + u
                if self.loss == "quantile":
                    r = quantile_prox(arg, rho, self.tau)
                elif self.loss == "huber":
                    r = huber_prox(arg, rho, self.huber_c)
                else:
                    r = quadratic_prox(arg, rho)
                u = u + e_h - r

            theta = _group_soft_threshold(Db_h + v, thr1) if T > 1 else theta
            xi = _soft_threshold(Eb_h + z, thr2)
            v = v + Db_h - theta
            z = z + Eb_h - xi

            # ---- 3. Convergence diagnostics ------------------------------
            do_check = (k % check_int == 0) or (k == self.max_iter) or (
                self.rho_adapt and k % self.rho_interval == 0
            )
            if do_check:
                rp_sq = float(np.sum((Db - theta) ** 2)) + float(np.sum((Eb - xi) ** 2))
                nAx_sq = float(np.sum(Db ** 2)) + float(np.sum(Eb ** 2))
                nBz_sq = float(np.sum(theta ** 2)) + float(np.sum(xi ** 2))
                if not direct_ls:
                    rp_sq += float(np.sum((e - r) ** 2))
                    nAx_sq += float(np.sum((sY_vec - e) ** 2))
                    nBz_sq += float(np.sum(r ** 2))
                rp = math.sqrt(rp_sq)

                dr = None if direct_ls else (r - r_old)
                oar, obr, obth, obxi = self._AT_blocks(dr, -(theta - th_old), -(xi - xi_old))
                sd = rho * math.sqrt(float(oar @ oar) + float(np.sum((obr + obth + obxi) ** 2)))

                ep = sq_p * self.eps_abs + self.tol * max(math.sqrt(nAx_sq), math.sqrt(nBz_sq), nc)
                yar, ybr, ybth, ybxi = self._AT_blocks(None if direct_ls else (-u), v, z)
                dual_blocks = [
                    rho * math.sqrt(float(np.sum(ybth ** 2))),
                    rho * math.sqrt(float(np.sum(ybxi ** 2))),
                ]
                if direct_ls:
                    dual_blocks.append(ls_data_norm)
                else:
                    dual_blocks.append(rho * math.sqrt(float(yar @ yar) + float(np.sum(ybr ** 2))))
                ed = sq_n * self.eps_abs + self.tol_dual * max(dual_blocks)

                if self.record_history:
                    history["iter"].append(k - 1)
                    history["primal_res"].append(float(rp))
                    history["dual_res"].append(float(sd))
                    history["rho"].append(float(rho))
                    history["cg_iters"].append(int(cg_it))
                    history["objective"].append(
                        self._objective_from_scaled(alpha, beta) if self.record_objective else float("nan")
                    )
                    history["time"].append(time.perf_counter() - t_start)

                if self.verbose and (k % 100 == 0 or k == 1):
                    print(
                        f"[aflqr] it={k:5d} primal={rp:.2e}/{ep:.2e} dual={sd:.2e}/{ed:.2e} rho={rho:.2e} cg={cg_it}"
                    )

                if k > 3 and rp <= ep and sd <= ed:
                    converged = True
                    break

                # Optional residual balancing (disabled in reported experiments).
                if self.rho_adapt and k % self.rho_interval == 0:
                    factor = 1.0
                    if rp > 10.0 * max(sd, 1e-300):
                        factor = self.rho_growth
                    elif sd > 10.0 * max(rp, 1e-300):
                        factor = 1.0 / self.rho_growth
                    new_rho = float(np.clip(rho * factor, self.rho_min, self.rho_max))
                    if new_rho != rho:
                        if self.dual_rescale == "boyd":
                            scale_u = rho / new_rho
                        elif self.dual_rescale == "inverse":
                            scale_u = new_rho / rho
                        else:
                            scale_u = 1.0
                        if not direct_ls:
                            u *= scale_u
                        v *= scale_u
                        z *= scale_u
                        rho = new_rho

        # Store final solution in original units.
        self.alpha_ = (alpha * sY).copy() if self._ie else np.empty(0)
        self.beta_path_ = (beta * sY).copy()
        self.beta_ = np.concatenate([self.alpha_, self.beta_path_.ravel()])
        self.theta_orig_ = ((theta / d[:, None]) * sY).copy() if T > 1 else np.zeros((0, q))
        self.xi_orig_ = ((xi / e_sp) * sY).copy()
        self.jump_strength_ = (
            np.linalg.norm(self.beta_path_[1:] - self.beta_path_[:-1], axis=1)
            if T > 1
            else np.empty(0)
        )
        self.weights_fused_final_ = self.weights_fused_
        self.weights_sparse_final_ = self.weights_sparse_
        self.n_iter_ = n_iter
        self.n_cg_iterations_ = int(total_cg)
        self.converged_ = bool(converged)
        self.primal_res_ = float(rp)
        self.dual_res_ = float(sd)
        self.eps_pri_ = float(ep)
        self.eps_dual_ = float(ed)
        self._final_rho = float(rho)
        self.runtime_ = time.perf_counter() - t_start
        self.history_ = history
        self.objective_ = self.objective()
        return self

    # ------------------------------------------------------------------
    # Prediction & summary
    # ------------------------------------------------------------------
    def predict(self, x=None, z=None, alpha=None):
        """Predicted response matrix, shape ``(T, N)``."""
        if z is not None:
            z = np.asarray(z, dtype=float).ravel()
            a = z[: self._n_alpha] if self._ie else np.empty(0)
            b = z[self._n_alpha :].reshape(self._T, self._K)
            x_arr = self._x if x is None else np.asarray(x, dtype=float)
            if x_arr.ndim == 1:
                x_arr = x_arr.reshape(-1, 1)
            common = np.sum(x_arr * b, axis=1)
            pred = np.broadcast_to(common[:, None], (x_arr.shape[0], self._N)).copy()
            if a.size:
                pred += a[None, :]
            return pred
        x_arr = self._x if x is None else np.asarray(x, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(-1, 1)
        common = np.sum(x_arr * self.beta_path_, axis=1)
        pred = np.broadcast_to(common[:, None], (x_arr.shape[0], self._N)).copy()
        a = self.alpha_ if alpha is None else np.asarray(alpha, dtype=float)
        if a.size:
            pred += a[None, :]
        return pred

    def summary(self):
        return {
            "mode": self.mode_,
            "pcg_prec": self._pcg_prec if self.mode_ == "pcg" else None,
            "n_iter": self.n_iter_,
            "n_cg_iterations": self.n_cg_iterations_,
            "runtime_s": self.runtime_,
            "converged": self.converged_,
            "final_rho": self._final_rho,
            "primal_res": self.primal_res_,
            "dual_res": self.dual_res_,
            "objective": self.objective_,
        }


# ---------------------------------------------------------------------------
# Canonical one-call API
# ---------------------------------------------------------------------------
def fit_quantile_fused(
    y,
    x,
    lambda1,
    lambda2=0.0,
    tau=0.5,
    weights=None,
    sigma=None,
    H=None,
    scale_window=None,
    mu=1e-6,
    rho=1.0,
    relax=1.6,
    mode="auto",
    tol=1e-4,
    max_iter=15000,
    standardize=True,
    smoothing_sigma=0.5,
    smoothing_mode="fixed",
    verbose=False,
    **kwargs,
):
    """Fit AFL-QR in one call using the canonical package defaults."""
    model = AFLQR(
        tau=tau,
        lambda1=lambda1,
        lambda2=lambda2,
        rho=rho,
        mu=mu,
        relax=relax,
        H=H,
        scale_window=scale_window,
        standardize=standardize,
        mode=mode,
        tol=tol,
        max_iter=max_iter,
        smoothing_sigma=smoothing_sigma,
        smoothing_mode=smoothing_mode,
        verbose=verbose,
        **kwargs,
    )
    return model.fit(y, x, weights=weights, sigma=sigma)
