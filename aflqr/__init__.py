"""aflqr -- adaptive fused-Lasso quantile regression for structural change detection.

Reference implementation accompanying

    Li, C., Zheng, X., Hu, A., Mei, L., Meng, X. (2026).
    "Scalable robust structural change detection with adaptive fused-Lasso
    quantile regression." Computational Statistics (revision).

The package implements the complete pipeline described in the manuscript:

* :mod:`aflqr.scale`    -- centred rolling median absolute deviation (MAD) scale
* :mod:`aflqr.weights`  -- robust pilot estimator + adaptive fused/sparse weights
* :mod:`aflqr.solver`   -- proximal ADMM for the AFL-QR objective, with an exact
                           (sparse direct) and a matrix-free PCG mode
* :mod:`aflqr.tuning`   -- robust BIC (RBIC) grid search and the flat-region sparsity rule
* :mod:`aflqr.detect`   -- jump-strength peak detection and temporal aggregation
* :mod:`aflqr.metrics`  -- change-point precision/recall/F1/localisation metrics
* :mod:`aflqr.baselines` -- self-contained L2 PELT/BinSeg/Window/DynP baselines,
                           plus AFL-Huber and LS-fused competitors
* :mod:`aflqr.data`     -- Fama-French and TCPD data loaders
* :mod:`aflqr.simulate` -- simulation designs of Section 5 (Scenarios I and II)

Example
-------
>>> import numpy as np
>>> from aflqr import AFLQR, detect_breaks
>>> rng = np.random.default_rng(0)
>>> T = 120
>>> X = np.column_stack([np.ones(T), rng.normal(size=T)])
>>> beta = np.zeros((T, 2))
>>> beta[:60, 1] = 1.0
>>> beta[60:, 1] = -1.0
>>> y = np.sum(X * beta, axis=1) + rng.normal(size=T) * 0.5
>>> model = AFLQR(tau=0.5, lambda1=0.1, lambda2=0.0, mode="exact").fit(y, X)
>>> detect_breaks(model.beta_path_, distance=10)["change_points"]
"""

from __future__ import annotations

__version__ = "1.0.0"

from .scale import rolling_mad
from .weights import pilot_beta, adaptive_weights, pilot_adaptive_weights
from .solver import (
    AFLQR,
    fit_quantile_fused,
    default_memory_threshold,
    available_memory_bytes,
)
from .tuning import (
    RBICTuner,
    degrees_of_freedom,
    rbic_score,
    rbic_standard_error,
    one_se_rule,
)
from .detect import (
    jump_strength,
    detect_breaks,
    aggregate_breaks,
    aggregate_breaks_nms,
    regime_bounds,
    detect_and_aggregate,
    factor_attribution,
    attribution_table,
)
from .metrics import (
    f1_score,
    precision_recall_f1,
    localization_error,
    count_recovery,
    evaluate_detection,
    jaccard_breaks,
)
from . import baselines
from . import data
from . import simulate

__all__ = [
    "__version__",
    "rolling_mad",
    "pilot_beta",
    "adaptive_weights",
    "pilot_adaptive_weights",
    "AFLQR",
    "fit_quantile_fused",
    "default_memory_threshold",
    "available_memory_bytes",
    "RBICTuner",
    "degrees_of_freedom",
    "rbic_score",
    "rbic_standard_error",
    "one_se_rule",
    "jump_strength",
    "detect_breaks",
    "aggregate_breaks",
    "aggregate_breaks_nms",
    "regime_bounds",
    "detect_and_aggregate",
    "factor_attribution",
    "attribution_table",
    "f1_score",
    "precision_recall_f1",
    "localization_error",
    "count_recovery",
    "evaluate_detection",
    "jaccard_breaks",
    "baselines",
    "data",
    "simulate",
]
