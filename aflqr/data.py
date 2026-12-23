"""Data loaders for the Fama-French application and the TCPD benchmark.

Fama-French data
----------------
The repository redistributes the two Kenneth R. French data-library files used
in the empirical application (public data):

* ``data/F-F_Research_Data_5_Factors_2x3.csv`` -- monthly five factors
  (Mkt-RF, SMB, HML, RMW, CMA) and the risk-free rate RF, in percent;
* ``data/25_Portfolios_5x5.csv`` -- monthly value-weighted returns of the 25
  size x book-to-market portfolios, in percent.

The loaders align the two files, restrict the sample to the manuscript's window
(July 1963 -- October 2025, T = 748), convert percent to decimal returns,
subtract RF from the portfolio returns (excess returns) and standardise the five
factors (the standardisation is absorbed by the estimated loadings).  The test
assets are the 25 portfolios; the market factor Mkt-RF is a *regressor*, so the
regression is not the market portfolio regressed on itself.

TCPD data
---------
The Turing Change Point Dataset (TCPD) is **not redistributed** with this
repository.  Download it from its public repository and point the loader at the
checkout::

    git clone https://github.com/alan-turing-institute/TCPD.git
    python experiments/run_tcpd.py --tcpd-root /path/to/TCPD

Alternatively use :func:`download_tcpd`, which runs the same clone command.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "default_data_dir",
    "load_fama_french_factors",
    "load_25_portfolios",
    "load_fama_french",
    "TCPD_REPOSITORY",
    "load_tcpd_annotations",
    "list_tcpd_datasets",
    "load_tcpd_dataset",
    "load_all_tcpd",
    "download_tcpd",
]

FACTOR_COLUMNS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
SAMPLE_START = 196307
SAMPLE_END = 202510
TCPD_REPOSITORY = "https://github.com/alan-turing-institute/TCPD.git"


def default_data_dir():
    """Directory of the bundled data files (``<repo>/data``)."""
    return Path(__file__).resolve().parent.parent / "data"


def _read_kenneth_french_csv(path, skip_candidates=(0, 3, 10, 11, 15)):
    """Read a Kenneth French CSV, tolerating descriptive header lines."""
    last_error = None
    for skip in skip_candidates:
        try:
            frame = pd.read_csv(path, skiprows=skip)
            if frame.empty:
                continue
            first = str(frame.columns[0]).strip()
            if first.lower() in ("date", "unnamed: 0", ""):
                frame = frame.rename(columns={frame.columns[0]: "Date"})
                frame = frame[frame["Date"].astype(str).str.match(r"^\d{6}$")]
                if not frame.empty:
                    return frame.reset_index(drop=True)
        except Exception as exc:  # pragma: no cover - malformed files
            last_error = exc
    raise ValueError("could not parse Kenneth French file %s (%s)" % (path, last_error))


def _clean_kenneth_french(frame):
    frame = frame.copy()
    frame.rename(columns={frame.columns[0]: "Date"}, inplace=True)
    frame.columns = [str(c).strip() for c in frame.columns]
    for column in frame.columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["Date"] = frame["Date"].astype(int)
    frame = frame.dropna().drop_duplicates(subset="Date").set_index("Date").sort_index()
    return frame


def load_fama_french_factors(path=None):
    """Monthly five factors (percent) indexed by ``YYYYMM`` integer dates."""
    path = Path(path) if path is not None else default_data_dir() / "F-F_Research_Data_5_Factors_2x3.csv"
    frame = _clean_kenneth_french(_read_kenneth_french_csv(path))
    missing = [column for column in FACTOR_COLUMNS + ["RF"] if column not in frame.columns]
    if missing:
        raise ValueError("factor file is missing columns: %s" % missing)
    return frame[FACTOR_COLUMNS + ["RF"]]


def load_25_portfolios(path=None):
    """Monthly value-weighted 25 size x book-to-market portfolio returns (percent)."""
    path = Path(path) if path is not None else default_data_dir() / "25_Portfolios_5x5.csv"
    frame = _clean_kenneth_french(_read_kenneth_french_csv(path))
    # Keep only the 25 return columns (the file also contains averages sections
    # in some downloads); the first 25 numeric columns after the date are the
    # portfolio returns.
    numeric = [column for column in frame.columns if column != "Date"]
    if len(numeric) < 25:
        raise ValueError("portfolio file has fewer than 25 return columns")
    return frame[numeric[:25]]


def load_fama_french(
    factors_path=None,
    portfolios_path=None,
    start=SAMPLE_START,
    end=SAMPLE_END,
    standardize_factors=True,
    scale=100.0,
):
    """Load the Fama-French panel used in the empirical application.

    Parameters
    ----------
    factors_path, portfolios_path : str or Path, optional
        Defaults to the bundled ``data/`` files.
    start, end : int, default 196307, 202510
        Sample window in ``YYYYMM`` format.
    standardize_factors : bool, default True
        Standardise the five factors (zero mean, unit variance on the sample).
    scale : float, default 100.0
        Percent-to-decimal conversion factor.

    Returns
    -------
    dict with keys
        ``Y`` (T, 25) excess returns in decimals,
        ``X`` (T, 5) factors in decimals (standardised by default),
        ``dates`` (T,) integer ``YYYYMM``,
        ``date_labels`` (T,) strings,
        ``factor_names``, ``portfolio_names``, ``T``, ``N``, ``q``,
        ``start``, ``end``, ``rf`` (T,).
    """
    factors = load_fama_french_factors(factors_path)
    portfolios = load_25_portfolios(portfolios_path)

    common = factors.index.intersection(portfolios.index)
    common = common[(common >= int(start)) & (common <= int(end))]
    if len(common) == 0:
        raise ValueError("no overlapping observations in the requested window")
    factors = factors.loc[common].sort_index()
    portfolios = portfolios.loc[common].sort_index()

    rf = factors["RF"].to_numpy(dtype=float) / float(scale)
    x_raw = factors[FACTOR_COLUMNS].to_numpy(dtype=float) / float(scale)
    x = x_raw.copy()
    y = portfolios.to_numpy(dtype=float) / float(scale) - rf[:, None]

    if standardize_factors:
        mean = x.mean(axis=0, keepdims=True)
        std = x.std(axis=0, ddof=0, keepdims=True)
        std = np.where(std <= 0, 1.0, std)
        x = (x - mean) / std

    dates = common.to_numpy(dtype=int)
    return {
        "Y": y,
        "X": x,
        "X_raw": x_raw,
        "dates": dates,
        "date_labels": ["%04d-%02d" % (d // 100, d % 100) for d in dates],
        "factor_names": list(FACTOR_COLUMNS),
        "portfolio_names": list(portfolios.columns),
        "T": int(y.shape[0]),
        "N": int(y.shape[1]),
        "q": int(x.shape[1]),
        "start": int(start),
        "end": int(end),
        "rf": rf,
    }


# ---------------------------------------------------------------------------
# TCPD benchmark
# ---------------------------------------------------------------------------
def _tcpd_root(root=None):
    if root is not None:
        return Path(root)
    env = os.environ.get("TCPD_ROOT")
    if env:
        return Path(env)
    return default_data_dir() / "TCPD"


def load_tcpd_raw_annotations(root=None):
    """Load raw per-annotator ``annotations.json`` dict from the TCPD checkout."""
    path = _tcpd_root(root) / "annotations.json"
    if not path.exists():
        raise FileNotFoundError(
            "TCPD annotations not found at %s. The dataset is not redistributed "
            "with this repository; download it with `git clone %s` or set the "
            "TCPD_ROOT environment variable." % (path, TCPD_REPOSITORY)
        )
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_tcpd_annotations(root=None):
    """Load ``annotations.json`` from the TCPD checkout.

    Returns a dict ``dataset_name -> sorted list of annotated change points``
    (union over annotators).
    """
    raw = load_tcpd_raw_annotations(root=root)
    annotations = {}
    for name, annotators in raw.items():
        merged = []
        if isinstance(annotators, dict):
            for values in annotators.values():
                merged.extend(int(v) for v in values)
        else:  # pragma: no cover - some forks store a flat list
            merged.extend(int(v) for v in annotators)
        annotations[name] = sorted(set(merged))
    return annotations


def list_tcpd_datasets(root=None):
    """Names of the TCPD datasets present in the checkout (sorted)."""
    datasets_dir = _tcpd_root(root) / "datasets"
    if not datasets_dir.exists():
        return []
    names = []
    for path in sorted(datasets_dir.iterdir()):
        if path.is_dir() and (path / ("%s.json" % path.name)).exists():
            names.append(path.name)
    return names


def load_tcpd_dataset(name, root=None):
    """Load one TCPD dataset.

    Returns
    -------
    dict with ``name``, ``t`` (time index), ``y`` (n_obs, n_dim),
    ``columns``, ``change_points`` (sorted annotated break indices) and
    ``data`` (pandas DataFrame with the time index).
    """
    base = _tcpd_root(root)
    path = base / "datasets" / name / ("%s.json" % name)
    if not path.exists():
        raise FileNotFoundError("TCPD dataset not found: %s" % path)
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    time_index = np.squeeze(np.asarray(payload["time"]["index"]))
    n_obs = int(payload["n_obs"])
    n_dim = int(payload["n_dim"])
    y = np.zeros((n_obs, n_dim))
    columns = []
    for index, series in enumerate(payload["series"]):
        columns.append(series.get("label", "V%d" % (index + 1)))
        y[:, index] = np.asarray(series["raw"], dtype=float)
    frame = pd.DataFrame(y, index=time_index, columns=columns)
    annotations = load_tcpd_annotations(root)
    return {
        "name": name,
        "t": time_index,
        "y": y,
        "columns": columns,
        "change_points": annotations.get(name, []),
        "data": frame,
    }


def load_all_tcpd(root=None):
    """Load every TCPD dataset present in the checkout (dict name -> record)."""
    return {name: load_tcpd_dataset(name, root=root) for name in list_tcpd_datasets(root)}


def download_tcpd(dest=None, run=False):
    """Download the TCPD benchmark from its public repository.

    Parameters
    ----------
    dest : str or Path, optional
        Destination directory (default ``<repo>/data/TCPD``).
    run : bool, default False
        When ``False`` only print the command (useful in restricted
        environments); when ``True`` run ``git clone --depth 1``.

    Returns
    -------
    str
        The command that was (or would be) executed.
    """
    target = Path(dest) if dest is not None else default_data_dir() / "TCPD"
    command = "git clone --depth 1 %s %s" % (TCPD_REPOSITORY, target)
    if not run:
        print("TCPD is not redistributed with this repository. To obtain it, run:")
        print("  " + command)
        print("Then pass --tcpd-root %s to experiments/run_tcpd.py" % target)
        return command
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", TCPD_REPOSITORY, str(target)], check=True)
    return command
