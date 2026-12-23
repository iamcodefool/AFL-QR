"""Generate publication-grade reproducible illustration figures (Supp. Figs. S1, S2, S8.1).

Replaces all legacy prototype graphics with deterministic, code-reproducible
vector PDF figures using the unified ``aflqr`` pipeline and notation:

1. ``fig_sim_data.pdf``          (Supplementary Figure S8.1, Section S8.1):
   Scenario II alpha-stable (alpha = 1.6) panel realization with true breaks
   at t = 100, 300 and an 8x volatility shock on t in [181, 220], together with
   rolling-MAD local scale.
2. ``fig_volatility_comparison.pdf`` (Supplementary Figure S1, Section S3):
   Comparison of a GARCH(1,1) conditional scale recursion (red dashed) against
   centered rolling MAD (blue solid) over alpha-stable noise (alpha = 1.5),
   with raw absolute observations shown as shaded grey bars.
3. ``fig_pilot_mechanism.pdf``   (Supplementary Figure S2, Section S4):
   Centered rolling-window pilot ramp, pilot first-difference norm
   ||Delta tilde{beta}_t||_2, and adaptive fused weights log10(w_t^{fused}).

Usage::

    python experiments/run_illustrations.py --sync-paper
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import levy_stable

from aflqr.scale import rolling_mad
from aflqr.simulate import simulate_design
from aflqr.weights import pilot_adaptive_weights

RESULTS = CODE_ROOT / "results"
FIG_DIR = RESULTS / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def make_fig_sim_data(out_path: Path):
    """Supp. Figure S8.1: Scenario II simulated data and rolling-MAD scale."""
    spec = simulate_design(
        T=400, N=5, q=3, dist="stable", alpha=1.6, vol="shock",
        structure="2", jump_scale=1.0, scale_factor=100.0, seed=42,
    )
    Y = spec["Y"]
    t = np.arange(1, Y.shape[0] + 1)
    y0 = Y[:, 0]
    sig_hat = rolling_mad(y0, window=50, center=True)

    # True error scale multiplier (Scenario II shock is 8x on [180, 220])
    sig_true = np.asarray(spec["sigma_true"], dtype=float)
    if sig_true.ndim == 2:
        sig_true = sig_true[:, 0]
    shock_mask = sig_true > np.median(sig_true) * 1.5
    shock_idx = np.flatnonzero(shock_mask)
    s_lo = int(shock_idx[0] + 1) if shock_idx.size else 180
    s_hi = int(shock_idx[-1] + 1) if shock_idx.size else 220
    shock_mult = float(np.max(sig_true) / max(np.median(sig_true), 1e-12))

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8.8, 5.2), sharex=True, gridspec_kw={"height_ratios": [1.5, 1.0]}
    )
    ax1.axvspan(s_lo, s_hi, color="#fdebd0", alpha=0.80,
                label=rf"Volatility shock (${shock_mult:.0f}\times$ scale, $t\in[{s_lo},{s_hi}]$)")
    ax1.plot(t, y0, color="#1f4e79", lw=0.85, alpha=0.9, label=r"Simulated response $Y_{1,t}$")
    for k, bp in enumerate(spec["breaks"]):
        ax1.axvline(bp, color="#c0392b", ls="--", lw=1.3,
                    label="True structural breaks ($t=100, 300$)" if k == 0 else None)
    ax1.set_ylabel(r"Response $Y_{1,t}$")
    ax1.set_title(rf"Scenario II simulated panel series ($\alpha=1.6$ stable errors, ${shock_mult:.0f}\times$ scale shock)")
    ax1.legend(loc="upper right", fontsize=8.0, framealpha=0.94)
    ax1.grid(alpha=0.25)

    ax2.axvspan(s_lo, s_hi, color="#fdebd0", alpha=0.80)
    ax2.plot(t, sig_hat, color="#1f77b4", lw=1.6, label=r"Rolling MAD scale $\hat{\sigma}_{1,t}$ ($W_\sigma=50$)")
    ax2.plot(t, sig_true * (np.median(sig_hat[:100]) / max(np.median(sig_true[:100]), 1e-12)),
             color="#2c3e50", ls=":", lw=1.3,
             label=r"True error scale profile (scaled to baseline MAD)")
    for bp in spec["breaks"]:
        ax2.axvline(bp, color="#c0392b", ls="--", lw=1.1, alpha=0.75)
    ax2.set_ylabel(r"Local scale $\hat{\sigma}_{1,t}$")
    ax2.set_xlabel("Time index $t$")
    ax2.legend(loc="upper right", fontsize=8.0, framealpha=0.94)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig_volatility_comparison(out_path: Path):
    """Supp. Figure S1: GARCH(1,1) recursion vs. centered Rolling MAD on alpha=1.5 noise."""
    rng = np.random.default_rng(2026)
    T = 300
    t = np.arange(1, T + 1)
    # Symmetric alpha-stable noise (alpha=1.5, unit scale) with zero mean
    e = levy_stable.rvs(1.5, 0.0, loc=0.0, scale=1.0, size=T, random_state=rng)
    # Inject one clean extreme tail shock at t=140 to highlight squared-residual persistence
    e[139] = 28.0

    # Standard GARCH(1,1) conditional scale recursion:
    # sigma_t^2 = omega + alpha_G * e_{t-1}^2 + beta_G * sigma_{t-1}^2
    omega, alpha_g, beta_g = 0.05, 0.10, 0.85
    garch_var = np.empty(T, dtype=float)
    garch_var[0] = 1.0
    for i in range(1, T):
        garch_var[i] = omega + alpha_g * (e[i - 1] ** 2) + beta_g * garch_var[i - 1]
    garch_sd = np.sqrt(garch_var)

    # Centered rolling MAD (paper implementation)
    mad_sd = rolling_mad(e, window=30, center=True)

    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    abs_e_plot = np.minimum(np.abs(e), 14.0)
    ax.fill_between(t, 0.0, abs_e_plot, color="#cccccc", alpha=0.55,
                    label=r"Raw absolute observations $|e_t|$ (capped at 14)")
    ax.plot(t, garch_sd, color="#d62728", ls="--", lw=1.8,
            label=r"GARCH(1,1) scale ($\omega=0.05,\alpha_G=0.10,\beta_G=0.85$)")
    ax.plot(t, mad_sd, color="#1f77b4", ls="-", lw=1.8,
            label=r"Centered Rolling MAD $\hat{\sigma}_t$ ($W_\sigma=30$)")
    ax.axhline(1.0, color="#2c3e50", ls=":", lw=1.0, alpha=0.7, label="True dispersion scale (= 1)")
    ax.annotate(
        r"Extreme draw ($e_{140}=28.0$)",
        xy=(140, 13.7), xytext=(158, 12.2),
        arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0),
        fontsize=8.2, color="#333333",
    )
    ax.set_xlim(1, T)
    ax.set_ylim(0.0, 14.5)
    ax.set_xlabel("Time index $t$")
    ax.set_ylabel("Estimated local scale")
    ax.set_title(r"Scale estimation under heavy-tailed $\alpha$-stable noise ($\alpha=1.5$, infinite variance)")
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.94)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig_pilot_mechanism(out_path: Path):
    """Supp. Figure S2: Pilot estimator ramp, first differences, and adaptive fused weights."""
    spec = simulate_design(
        T=400, N=5, q=3, dist="stable", alpha=1.6, vol="shock",
        structure="2", jump_scale=1.0, scale_factor=100.0, seed=42,
    )
    Y, X, beta_true = spec["Y"], spec["X"], spec["beta_true"]
    T = Y.shape[0]
    t = np.arange(1, T + 1)
    wf, _, pilot_b = pilot_adaptive_weights(
        Y, X, H=60, tau=0.5, gamma=2.0, eta=1e-6, smoothing_sigma=0.5,
    )
    diffs = np.linalg.norm(np.diff(pilot_b, axis=0), ord=2, axis=1)
    log_wf = np.log10(np.maximum(wf, 1e-12))

    fig, axes = plt.subplots(3, 1, figsize=(8.4, 6.8), sharex=True)

    # (a) True vs pilot beta_1
    axes[0].plot(t, beta_true[:, 0], color="#2c3e50", ls="--", lw=1.6, label=r"True $\beta^*_{t,1}$")
    axes[0].plot(t, pilot_b[:, 0], color="#1f77b4", lw=1.5, label=r"Smoothed rolling pilot $\tilde{\beta}_{t,1}$ ($H=60, h=0.5$)")
    for k, bp in enumerate(spec["breaks"]):
        axes[0].axvline(bp, color="#c0392b", ls=":", lw=1.2,
                        label="True breaks ($t=100, 300$)" if k == 0 else None)
    axes[0].set_ylabel(r"Coefficient $\beta_{t,1}$")
    axes[0].set_title(r"(a) Centered rolling-window pilot exhibits a ramp of width $H=60$ across true breaks")
    axes[0].legend(loc="upper center", fontsize=8.0, framealpha=0.94)
    axes[0].grid(alpha=0.25)

    # (b) Pilot first-difference norm
    axes[1].plot(t[1:], diffs, color="#e67e22", lw=1.3, label=r"Pilot difference $\|\tilde{\beta}_t - \tilde{\beta}_{t-1}\|_2$")
    for bp in spec["breaks"]:
        axes[1].axvline(bp, color="#c0392b", ls=":", lw=1.2)
    axes[1].set_ylabel(r"$\|\Delta \tilde{\beta}_t\|_2$")
    axes[1].set_title(r"(b) Pilot first-difference norms peak sharply near $t=100$ and $t=300$")
    axes[1].legend(loc="upper center", fontsize=8.2, framealpha=0.94)
    axes[1].grid(alpha=0.25)

    # (c) Log10 adaptive fused weights
    axes[2].plot(t[1:], log_wf, color="#27ae60", lw=1.3, label=r"$\log_{10} w_t^{\mathrm{fused}}$ ($\gamma=2$)")
    for bp in spec["breaks"]:
        axes[2].axvline(bp, color="#c0392b", ls=":", lw=1.2)
    axes[2].annotate(
        "Penalty release\nat true breaks",
        xy=(100, log_wf[98]), xytext=(165, float(np.min(log_wf)) + 0.5),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.0),
        fontsize=8.2, color="#c0392b", ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#c0392b", alpha=0.92),
    )
    axes[2].annotate(
        "", xy=(300, log_wf[298]), xytext=(201, float(np.min(log_wf)) + 0.8),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.0),
    )
    axes[2].set_ylabel(r"$\log_{10} w_t^{\mathrm{fused}}$")
    axes[2].set_xlabel("Time index $t$")
    axes[2].set_title(r"(c) Adaptive fused weights $w_t^{\mathrm{fused}}$ drop by orders of magnitude at true breaks")
    axes[2].legend(loc="upper center", fontsize=8.2, framealpha=0.94)
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sync-paper", action="store_true")
    args = ap.parse_args()

    out1 = FIG_DIR / "fig_sim_data.pdf"
    out2 = FIG_DIR / "fig_volatility_comparison.pdf"
    out3 = FIG_DIR / "fig_pilot_mechanism.pdf"
    make_fig_sim_data(out1)
    make_fig_volatility_comparison(out2)
    make_fig_pilot_mechanism(out3)
    print(f"[illustrations] Generated {out1.name}, {out2.name}, {out3.name}")

    if args.sync_paper:
        rev_figs = CODE_ROOT.parent / "figures"
        rev_figs.mkdir(parents=True, exist_ok=True)
        for p in (out1, out2, out3):
            shutil.copy2(p, rev_figs / p.name)
        print(f"[illustrations] Synced 3 figures to {rev_figs}")


if __name__ == "__main__":
    main()
