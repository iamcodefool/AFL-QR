"""Simulation designs of the manuscript (Section 5) and helper generators.

Scenario I (pure heavy-tailed noise)
    ``sigma_t = 0.5`` constant, the tail index ``alpha`` of an alpha-stable
    error distribution ranges from 2.0 (Gaussian) down to 1.2.

Scenario II (volatility shock)
    A deterministic volatility shock with ``sigma_t = 4.0`` for
    ``t in [180, 220)`` and ``sigma_t = 0.5`` elsewhere, coefficients
    unchanged, so that the shock must not be mistaken for a structural break.

Both scenarios use the design of the original simulation study: ``T = 400``,
``N = 5`` units, ``q = 3`` factors drawn from ``N(0, 1)``, two breaks at
``t = 100`` and ``t = 300`` with the fixed coefficient values

    [2.0, -1.5, 1.0]  (t < 100),  [-2.0, 1.5, -1.0]  (100 <= t < 300),
    [1.0, -3.0, 3.0]  (t >= 300),

and ``Y`` divided by 100 (percent-scale returns, as in the original scripts).

The extended simulation study (Supplementary S8) additionally varies the error
distribution (Gaussian, Student-t with various degrees of freedom, alpha-stable),
the volatility process (constant, GARCH(1,1), deterministic volatility break)
and the break structure (number of breaks, jump sizes, unbalanced segments);
these options are exposed as keyword arguments so that the drivers in
``experiments/`` can generate every design.
"""

from __future__ import annotations

import numpy as np

try:
    from scipy import stats
except Exception:  # pragma: no cover - scipy is a hard dependency
    stats = None

__all__ = [
    "DEFAULT_BREAKS",
    "true_beta_three_segments",
    "simulate_noise",
    "simulate_volatility",
    "simulate_panel",
    "simulate_univariate",
    "scenario",
    "build_beta_path",
    "simulate_design",
    "simulate_tail_skew_design",
]


DEFAULT_BREAKS = (100, 300)

#: Fixed coefficient values of the three-regime design (q = 3).
TRUE_BETA_SEGMENTS = np.array(
    [
        [2.0, -1.5, 1.0],
        [-2.0, 1.5, -1.0],
        [1.0, -3.0, 3.0],
    ]
)


def true_beta_three_segments(T=400, breaks=DEFAULT_BREAKS, q=3, values=None, rng=None):
    """Piecewise-constant true coefficient matrix ``(T, q)``.

    When ``values`` is omitted and the design is the manuscript's
    three-regime/q=3 design the fixed coefficients are used; otherwise random
    segment values with jumps of magnitude ``U(1, 3)`` are drawn (this is the
    extended design used for ``q != 3`` or for a different number of breaks).
    """
    breaks = list(breaks)
    n_segments = len(breaks) + 1
    T = int(T)
    q = int(q)
    if values is None:
        if q == 3 and n_segments == 3 and T == 400:
            values = TRUE_BETA_SEGMENTS
        else:
            rng = np.random.default_rng(0) if rng is None else rng
            values = np.zeros((n_segments, q))
            values[0] = rng.standard_normal(q)
            for segment in range(1, n_segments):
                signs = rng.choice([-1.0, 1.0], size=q)
                jumps = signs * rng.uniform(1.0, 3.0, size=q)
                values[segment] = values[segment - 1] + jumps
    values = np.asarray(values, dtype=float)
    if values.shape != (n_segments, q):
        raise ValueError("values must have shape (%d, %d)" % (n_segments, q))
    beta = np.zeros((T, q))
    edges = [0] + list(breaks) + [T]
    for segment in range(n_segments):
        beta[edges[segment] : edges[segment + 1]] = values[segment]
    return beta


def simulate_noise(n, error="alpha_stable", alpha=1.6, df=5, rng=None, beta_skew=0.0):
    """Unit-scale noise draws.

    Parameters
    ----------
    n : int or tuple
        Output shape.
    error : {'alpha_stable', 'gaussian', 't', 'laplace'}
    alpha : float, default 1.6
        Stability index (``alpha = 2`` is Gaussian).
    df : float, default 5
        Degrees of freedom of the Student-t errors.
    rng : numpy.random.Generator, optional
    """
    rng = np.random.default_rng() if rng is None else rng
    if error in ("alpha_stable", "stable", "levy_stable"):
        # S(alpha, beta=0, scale=1, loc=0) via SciPy's Levy-stable sampler.
        return stats.levy_stable.rvs(alpha, beta_skew, loc=0.0, scale=1.0, size=n, random_state=rng)
    if error in ("gaussian", "normal"):
        return rng.standard_normal(n)
    if error in ("t", "student_t", "student"):
        return stats.t.rvs(df=df, size=n, random_state=rng)
    if error in ("laplace", "double_exponential"):
        return rng.laplace(size=n)
    raise ValueError("unknown error distribution: %s" % error)


def simulate_volatility(T, volatility="constant", rng=None, shock_window=(180, 220), shock_scale=8.0):
    """Local scale path ``sigma_t`` and (optionally) the standardised innovations.

    ``volatility`` choices:

    * ``'constant'`` -- ``sigma_t = 0.5``;
    * ``'shock'``    -- ``sigma_t = 0.5`` except ``4.0`` on ``shock_window``;
    * ``'garch'``    -- GARCH(1,1) path scaled to a median of 0.5;
    * ``'break'``    -- deterministic volatility break at ``T//2``
      (0.25 before, 1.0 after).

    Returns
    -------
    sigma : ndarray, shape (T,)
        Deterministic scale path (the innovations enter the data generator).
    """
    rng = np.random.default_rng() if rng is None else rng
    T = int(T)
    if volatility in ("constant", "none", None):
        return np.full(T, 0.5)
    if volatility == "shock":
        sigma = np.full(T, 0.5)
        start, end = int(shock_window[0]), int(shock_window[1])
        sigma[max(0, start) : min(T, end)] = 0.5 * float(shock_scale)
        return sigma
    if volatility == "break":
        sigma = np.full(T, 0.25)
        sigma[T // 2 :] = 1.0
        return sigma
    if volatility == "garch":
        omega, a, b = 1e-5, 0.08, 0.90
        eps = np.zeros(T)
        variance = np.zeros(T)
        variance[0] = omega / max(1e-12, 1.0 - a - b)
        innovation = rng.standard_normal(T)
        for t in range(1, T):
            variance[t] = omega + a * eps[t - 1] ** 2 + b * variance[t - 1]
            eps[t] = np.sqrt(variance[t]) * innovation[t]
        sigma = np.sqrt(variance)
        # Rescale so that the median scale equals the constant-design value 0.5.
        sigma = 0.5 * sigma / max(np.median(sigma), 1e-12)
        return sigma
    raise ValueError("unknown volatility design: %s" % volatility)


def simulate_panel(
    T=400,
    N=5,
    q=3,
    breaks=DEFAULT_BREAKS,
    beta_values=None,
    beta_true=None,
    error="alpha_stable",
    alpha=1.6,
    df=5,
    volatility="constant",
    shock_window=(180, 220),
    shock_scale=8.0,
    seed=42,
    scale=100.0,
):
    """Simulate a panel from Scenario I/II (or a generalised design).

    Parameters
    ----------
    T, N, q : int
        Time length, number of units, number of factors.
    breaks : sequence of int
        Regime-start indices (0-based), e.g. ``(100, 300)``.
    beta_values : ndarray, optional
        ``(n_segments, q)`` coefficient values; default is the fixed
        three-regime design when ``q == 3``.
    beta_true : ndarray, shape (T, q), optional
        Explicit coefficient path; overrides ``breaks``/``beta_values``.
    error : {'alpha_stable', 'gaussian', 't', 'laplace'}
    alpha : float, default 1.6
        Stability index of the alpha-stable design.
    df : float, default 5
        Degrees of freedom of the Student-t design.
    volatility : {'constant', 'shock', 'garch', 'break'}
    shock_window, shock_scale
        Volatility-shock location and multiplier (Scenario II).
    seed : int, default 42
    scale : float, default 100.0
        ``Y`` is divided by this factor (percent -> decimal returns).

    Returns
    -------
    dict with ``Y`` (T, N) standardised to the ``scale`` convention,
    ``X`` (T, q) factors, ``beta_true`` (T, q), ``sigma_true`` (T,),
    ``breaks`` (list), ``T``, ``N``, ``q``, ``seed``, ``scale``.
    """
    rng = np.random.default_rng(int(seed))
    T, N, q = int(T), int(N), int(q)
    x = rng.standard_normal((T, q))
    if beta_true is None:
        beta_true = true_beta_three_segments(T, breaks=breaks, q=q, values=beta_values)
    else:
        beta_true = np.asarray(beta_true, dtype=float)
        if beta_true.shape != (T, q):
            raise ValueError("beta_true must have shape (T, q)")
    sigma = simulate_volatility(
        T, volatility=volatility, rng=rng, shock_window=shock_window, shock_scale=shock_scale
    )
    noise = simulate_noise((T, N), error=error, alpha=alpha, df=df, rng=rng)
    signal = np.sum(x * beta_true, axis=1)  # (T,)
    y = signal[:, None] + sigma[:, None] * noise
    return {
        "Y": y / float(scale),
        "X": x,
        "beta_true": beta_true,
        "sigma_true": sigma,
        "breaks": list(breaks),
        "T": T,
        "N": N,
        "q": q,
        "seed": int(seed),
        "scale": float(scale),
        "error": error,
        "alpha": float(alpha),
        "df": float(df),
        "volatility": volatility,
    }


def simulate_univariate(
    T=200,
    breaks=(70, 130),
    jump=1.0,
    level=0.0,
    error="gaussian",
    alpha=1.6,
    df=5,
    sigma=1.0,
    seed=1,
):
    """Univariate piecewise-constant mean series (for tests and the TCPD-like
    pipeline).  ``x = ones((T, 1))`` so that the model estimates a time-varying
    intercept, i.e. the fused-Lasso quantile regression of the TCPD benchmark.
    """
    rng = np.random.default_rng(int(seed))
    T = int(T)
    beta = np.full((T, 1), float(level))
    edges = [0] + list(breaks) + [T]
    for segment in range(len(breaks) + 1):
        beta[edges[segment] : edges[segment + 1]] = float(level) + segment * float(jump)
    noise = simulate_noise(T, error=error, alpha=alpha, df=df, rng=rng)
    y = beta[:, 0] + float(sigma) * noise
    return {
        "y": y,
        "X": np.ones((T, 1)),
        "beta_true": beta,
        "breaks": list(breaks),
        "T": T,
        "seed": int(seed),
    }


def scenario(name, alpha=1.6, T=400, N=5, q=3, seed=42, **kwargs):
    """Generate one Scenario I/II realisation of the paper's baseline design.

    ``name = 'I'`` uses constant volatility, ``name = 'II'`` the volatility
    shock; ``alpha`` is the stability index of the alpha-stable errors.
    """
    key = str(name).upper()
    if key in ("I", "1", "PURE_ALPHA", "PURE"):
        volatility = "constant"
    elif key in ("II", "2", "SHOCK", "WITH_SHOCK"):
        volatility = "shock"
    else:
        raise ValueError("scenario must be 'I' or 'II'")
    return simulate_panel(
        T=T,
        N=N,
        q=q,
        error="alpha_stable",
        alpha=alpha,
        volatility=volatility,
        seed=seed,
        **kwargs
    )


_BASE_Q = np.array([2.0, -1.5, 1.0, -2.0, 1.5])
_SEG3_Q = np.array([1.0, -3.0, 3.0, 1.0, -3.0])
_JUMP_Q = np.array([1.5, -2.0, 1.5, 1.5, -2.0])


def _tile_vec(v, q):
    return np.resize(v, q).astype(float)


def build_beta_path(T, q, structure="2", jump_scale=1.0):
    """Piecewise-constant true coefficient path ``(T, q)`` and true break indices.

    Supports arbitrary ``q >= 1`` and break structures ``'0'``, ``'1'``,
    ``'1_large'``, ``'2'``, ``'2_small'``, ``'2_large'``, ``'2_unbalanced'``,
    ``'4'``, ``'4_small'``, ``'4_unbalanced'``.
    """
    if structure == "0":
        return np.tile(_tile_vec(_BASE_Q, q), (T, 1)), np.array([], dtype=int)
    if structure in ("1", "1_large"):
        positions = np.array([T // 2], dtype=int)
        n_seg = 2
    elif structure in ("2", "2_large", "2_small", "2_unbalanced"):
        positions = (
            np.array([int(0.15 * T), int(0.75 * T)], dtype=int)
            if structure == "2_unbalanced"
            else np.array([int(T / 4), int(3 * T / 4)], dtype=int)
        )
        n_seg = 3
    elif structure in ("4", "4_small", "4_unbalanced"):
        positions = (
            np.array([int(0.12 * T), int(0.30 * T), int(0.55 * T), int(0.80 * T)], dtype=int)
            if structure == "4_unbalanced"
            else np.array([int(k * T / 5) for k in (1, 2, 3, 4)], dtype=int)
        )
        n_seg = 5
    else:
        raise ValueError(f"unknown break structure {structure!r}")
    bare = {"2_small": 0.4, "4_small": 0.4, "2_large": 1.5, "1_large": 1.5}.get(structure, 1.0)
    js = float(jump_scale) * bare
    base = _tile_vec(_BASE_Q, q)
    segs = [base]
    segs.append(segs[-1] + js * (-2.0 * base))
    if n_seg >= 3:
        segs.append(_tile_vec(_SEG3_Q, q) if bare == 1.0 else segs[-1] + js * (_tile_vec(_SEG3_Q, q) - segs[-1]))
    for k in range(3, n_seg):
        jmp = _tile_vec(_JUMP_Q, q) * (1.0 if k % 2 else -1.0)
        segs.append(segs[-1] + js * jmp)
    beta = np.empty((T, q), dtype=float)
    starts = np.concatenate(([0], positions))
    for k, s in enumerate(starts):
        e = int(positions[k]) if k < len(positions) else T
        beta[int(s) : e] = segs[k]
    return beta, positions


def simulate_design(
    T=400,
    N=5,
    q=3,
    seed=42,
    dist="stable",
    alpha=1.6,
    vol="shock",
    structure="2",
    jump_scale=1.0,
    scale_factor=100.0,
    sigma_base=0.5,
):
    """Unified simulation generator for Section 5 and Supplementary S8.

    Parameters
    ----------
    dist : {'gaussian', 't5', 't3', 't2.1', 'stable', 'stable1.9', ..., 'stable1.2'}
    vol  : {'const', 'shock', 'garch', 'volbreak'}
    structure : {'0', '1', '1_large', '2', '2_small', '2_large', '2_unbalanced',
                 '4', '4_small', '4_unbalanced'}
    """
    import math as _math

    rng = np.random.RandomState(int(seed))
    X = rng.randn(T, q)
    beta_true, breaks = build_beta_path(T, q, structure=structure, jump_scale=jump_scale)

    if vol in ("const", "constant"):
        sigma = np.full(T, float(sigma_base))
    elif vol == "shock":
        sigma = np.full(T, float(sigma_base))
        lo = max(0, T // 2 - T // 20)
        hi = min(T, T // 2 + T // 20)
        sigma[lo:hi] *= 8.0
    elif vol in ("volbreak", "break"):
        sigma = np.full(T, float(sigma_base))
        sigma[T // 2 :] = 3.0 * sigma_base
    elif vol == "garch":
        omega, a1, b1 = 0.05, 0.10, 0.85
        s2 = np.empty(T)
        s2[0] = omega / (1.0 - a1 - b1)
        z = rng.standard_t(5, size=T) / _math.sqrt(5.0 / 3.0)
        for t in range(1, T):
            s2[t] = omega + a1 * (_math.sqrt(s2[t - 1]) * z[t - 1]) ** 2 + b1 * s2[t - 1]
        s = np.sqrt(s2)
        sigma = sigma_base * s / np.mean(s)
    else:
        raise ValueError(f"unknown volatility design {vol!r}")

    dname = str(dist)
    if dname == "gaussian":
        U = rng.randn(T, N)
    elif dname.startswith("t"):
        df = float(dname[1:])
        U = rng.standard_t(df, size=(T, N))
        if df > 2.0:
            U = U / _math.sqrt(df / (df - 2.0))
    elif dname.startswith("stable"):
        a = float(alpha) if dname == "stable" else float(dname[len("stable") :])
        U = np.empty((T, N))
        for t in range(T):
            U[t] = stats.levy_stable.rvs(alpha=a, beta=0, loc=0, scale=1, size=N, random_state=rng)
    else:
        raise ValueError(f"unknown error distribution {dist!r}")

    pred = np.einsum("tq,tq->t", X, beta_true)
    Y = pred[:, None] + sigma[:, None] * U
    return {
        "Y": (Y / float(scale_factor)).astype(np.float64),
        "X": X.astype(np.float64),
        "beta_true": (beta_true / float(scale_factor)).astype(np.float64),
        "sigma_true": sigma / float(scale_factor),
        "breaks": breaks,
        "dist": dname,
        "vol": vol,
        "structure": structure,
        "T": T,
        "N": N,
        "q": q,
        "scale_factor": float(scale_factor),
        "seed": int(seed),
        "alpha": float(alpha),
    }


_STABLE_Q_CACHE = {}


def _stable_ppf(q_prob, alpha, beta_skew):
    key = (float(q_prob), float(alpha), float(beta_skew))
    if key not in _STABLE_Q_CACHE:
        _STABLE_Q_CACHE[key] = float(stats.levy_stable.ppf(q_prob, alpha, beta_skew))
    return _STABLE_Q_CACHE[key]


def simulate_tail_skew_design(kind="tail_stable15", seed=42, scale_factor=100.0):
    """Tail-quantile and asymmetric infinite-variance designs (Section 5.2 & S8).

    Generates four benchmark designs distinguishing quantile regression from
    symmetric-center Huber and least-squares estimators:

    * ``'tail_t3'`` -- location-scale tail-exposure shift under Student-t(3)
      innovations (``T = 400, N = 5, q = 3``): central slope is strictly
      constant while tail quantile slopes (``tau = 0.10, 0.90``) shift at
      ``t = 100, 300``.
    * ``'tail_stable15'`` -- location-scale tail-exposure shift under
      infinite-variance symmetric alpha-stable innovations (``alpha = 1.5``,
      ``T = 400, N = 10, q = 3``): central slope is constant while tail
      quantile slopes (``tau = 0.15, 0.85``) shift at ``t = 100, 300``.
    * ``'skew_stable13'`` -- strongly right-skewed infinite-variance
      alpha-stable innovations (``alpha = 1.3, beta_skew = 0.95``, median 0)
      with covariate-dependent heteroscedasticity (``T = 400, N = 5, q = 3``),
      testing slope estimation accuracy at ``tau = 0.50``.
    * ``'skew_flip_stable14'`` -- median-zero skewed alpha-stable innovations
      (``alpha = 1.4``) whose skewness flips from ``+0.95`` to ``-0.95`` at
      ``t = 200`` (no median break at ``t = 200``; true breaks at
      ``t = 100, 300``), testing robustness to asymmetric tail shifts.
    """
    rng = np.random.default_rng(int(seed))
    T, q = 400, 3
    breaks = np.array([100, 300], dtype=int)
    sf = float(scale_factor)

    if kind == "tail_t3":
        N = 5
        alpha_i = rng.normal(0.0, 0.2, size=N)
        X = np.column_stack([
            rng.uniform(0.3, 2.3, size=T),
            rng.normal(0.0, 1.0, size=T),
            rng.normal(0.0, 1.0, size=T),
        ])
        beta_center = np.tile(np.array([1.0, -0.5, 0.5]), (T, 1))
        gamma_t = np.full(T, 0.15)
        gamma_t[100:300] = 1.80
        eps = rng.standard_t(3.0, size=(T, N)) * 0.4
        scale_mat = 0.20 + gamma_t[:, None] * X[:, [0]]
        Y = alpha_i[None, :] + (X * beta_center).sum(axis=1, keepdims=True) + scale_mat * eps
        q90 = float(stats.t.ppf(0.90, df=3.0) * 0.4)
        q10 = float(stats.t.ppf(0.10, df=3.0) * 0.4)
        b90 = beta_center.copy(); b90[:, 0] += q90 * gamma_t
        b10 = beta_center.copy(); b10[:, 0] += q10 * gamma_t
        beta_by_tau = {0.10: b10 / sf, 0.50: beta_center / sf, 0.90: b90 / sf}
        eval_taus = (0.10, 0.90, 0.50)

    elif kind == "tail_stable15":
        N = 10
        alpha_i = rng.normal(0.0, 0.2, size=N)
        X = np.column_stack([
            rng.uniform(0.5, 2.5, size=T),
            rng.normal(0.0, 1.0, size=T),
            rng.normal(0.0, 1.0, size=T),
        ])
        beta_center = np.tile(np.array([1.0, -0.5, 0.5]), (T, 1))
        gamma_t = np.full(T, 0.15)
        gamma_t[100:300] = 2.00
        eps = stats.levy_stable.rvs(1.5, 0.0, loc=0.0, scale=0.45, size=(T, N), random_state=rng)
        scale_mat = 0.15 + gamma_t[:, None] * X[:, [0]]
        Y = alpha_i[None, :] + (X * beta_center).sum(axis=1, keepdims=True) + scale_mat * eps
        q85 = _stable_ppf(0.85, 1.5, 0.0) * 0.45
        q15 = _stable_ppf(0.15, 1.5, 0.0) * 0.45
        b85 = beta_center.copy(); b85[:, 0] += q85 * gamma_t
        b15 = beta_center.copy(); b15[:, 0] += q15 * gamma_t
        beta_by_tau = {0.15: b15 / sf, 0.50: beta_center / sf, 0.85: b85 / sf}
        eval_taus = (0.15, 0.85, 0.50)

    elif kind == "skew_stable13":
        N = 5
        alpha_i = rng.normal(0.0, 0.2, size=N)
        X = np.column_stack([
            rng.uniform(0.2, 2.5, size=T),
            rng.normal(0.0, 1.0, size=T),
            rng.normal(0.0, 1.0, size=T),
        ])
        beta_true = np.zeros((T, q))
        beta_true[:100] = [1.0, -0.5, 0.5]
        beta_true[100:300] = [2.0, 0.3, -0.3]
        beta_true[300:] = [1.0, -0.5, 0.5]
        med = _stable_ppf(0.50, 1.3, 0.95)
        eps = stats.levy_stable.rvs(1.3, 0.95, loc=0.0, scale=1.0, size=(T, N), random_state=rng) - med
        scale_mat = 0.50 * (0.2 + 1.0 * X[:, [0]])
        Y = alpha_i[None, :] + (X * beta_true).sum(axis=1, keepdims=True) + scale_mat * eps
        beta_by_tau = {0.50: beta_true / sf}
        eval_taus = (0.50,)

    elif kind == "skew_flip_stable14":
        N = 5
        alpha_i = rng.normal(0.0, 0.2, size=N)
        X = np.column_stack([
            rng.uniform(0.3, 2.5, size=T),
            rng.normal(0.0, 1.0, size=T),
            rng.normal(0.0, 1.0, size=T),
        ])
        beta_true = np.zeros((T, q))
        beta_true[:100] = [1.0, -0.5, 0.5]
        beta_true[100:300] = [2.2, 0.5, -0.5]
        beta_true[300:] = [1.0, -0.5, 0.5]
        med_p = _stable_ppf(0.50, 1.4, 0.95)
        med_m = _stable_ppf(0.50, 1.4, -0.95)
        eps = np.empty((T, N))
        eps[:200] = stats.levy_stable.rvs(1.4, 0.95, loc=0.0, scale=1.0, size=(200, N), random_state=rng) - med_p
        eps[200:] = stats.levy_stable.rvs(1.4, -0.95, loc=0.0, scale=1.0, size=(200, N), random_state=rng) - med_m
        scale_mat = 0.45 * (0.2 + 1.0 * X[:, [0]])
        Y = alpha_i[None, :] + (X * beta_true).sum(axis=1, keepdims=True) + scale_mat * eps
        beta_by_tau = {0.50: beta_true / sf}
        eval_taus = (0.50,)

    else:
        raise ValueError(f"unknown tail/skew design {kind!r}")

    return {
        "Y": (Y / sf).astype(np.float64),
        "X": X.astype(np.float64),
        "breaks": breaks,
        "beta_by_tau": {k: v.astype(np.float64) for k, v in beta_by_tau.items()},
        "eval_taus": eval_taus,
        "kind": kind,
        "T": T,
        "N": N,
        "q": q,
        "scale_factor": sf,
        "seed": int(seed),
    }
