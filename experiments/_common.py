"""Shared helpers for the experiment drivers (not part of the public API).

Every driver writes a CSV (and optionally a figure) under
``<repo>/results`` by default.  Custom output directories and filename prefixes
can be supplied via ``--outdir`` and ``--prefix``.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"

#: Hardware/software configuration of the reference machine, used to stamp the
#: generated result files (the manuscript's computational section reports it).
REFERENCE_ENVIRONMENT = {
    "cpu": "11th Gen Intel(R) Core(TM) i7-11800H",
    "gpu": "NVIDIA GeForce RTX 3050 Laptop GPU (4 GB)",
    "os": "Windows 11 (10.0.26300)",
    "python": "3.12.10",
}


def environment_info():
    """Actual runtime environment of the current process."""
    info = {
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "numpy": np.__version__,
    }
    try:
        import pandas

        info["pandas"] = pandas.__version__
    except Exception:  # pragma: no cover
        pass
    try:
        import scipy

        info["scipy"] = scipy.__version__
    except Exception:  # pragma: no cover
        pass
    try:  # optional
        import sklearn

        info["scikit-learn"] = sklearn.__version__
    except Exception:  # pragma: no cover
        pass
    try:  # optional
        import statsmodels

        info["statsmodels"] = statsmodels.__version__
    except Exception:  # pragma: no cover
        pass
    try:  # optional
        import matplotlib

        info["matplotlib"] = matplotlib.__version__
    except Exception:  # pragma: no cover
        pass
    return info


def add_common_args(parser, with_outdir=True):
    """Add the arguments shared by all drivers."""
    parser.add_argument(
        "--seed", type=int, default=20251201, help="master random seed"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="fast verification mode (fewer replicates/cells; not for paper numbers)",
    )
    parser.add_argument(
        "--no-plot", action="store_true", help="skip figure generation"
    )
    if with_outdir:
        parser.add_argument(
            "--outdir",
            type=str,
            default=None,
            help="output directory (default: <repo>/results)",
        )
        parser.add_argument(
            "--prefix",
            type=str,
            default="",
            help="filename prefix for the generated results",
        )
    return parser


def outdir_from_args(args):
    outdir = Path(args.outdir) if getattr(args, "outdir", None) else DEFAULT_RESULTS_DIR
    outdir.mkdir(parents=True, exist_ok=True)
    return outdir


def prefix_from_args(args):
    prefix = str(getattr(args, "prefix", "") or "")
    if prefix and not prefix.endswith("_"):
        prefix = prefix + "_"
    return prefix


def save_dataframe(rows, path):
    """Save a list of dicts as a CSV (index-free)."""
    import pandas as pd

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)
    return path


def save_json(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=float)
    return path


def use_headless_matplotlib():
    """Configure matplotlib for non-interactive figure generation."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 200,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 9,
        }
    )
    return plt


class Timer:
    """Simple wall-clock timer context manager."""

    def __init__(self):
        self.elapsed = None

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc_info):
        self.elapsed = time.perf_counter() - self._start
        return False


def peak_rss_bytes():
    """Peak resident set size of the current process (best effort).

    Uses ``psapi.GetProcessMemoryInfo`` on Windows and ``resource`` on POSIX;
    returns ``None`` when neither is available.
    """
    try:  # pragma: no cover - Windows
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        function = None
        for library_name, function_name in (
            ("kernel32", "K32GetProcessMemoryInfo"),
            ("psapi", "GetProcessMemoryInfo"),
        ):
            try:
                library = getattr(ctypes.windll, library_name)
                function = getattr(library, function_name)
                break
            except AttributeError:  # pragma: no cover
                continue
        if function is not None:
            function.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            function.restype = wintypes.BOOL
            if function(handle, ctypes.byref(counters), counters.cb):
                return int(counters.PeakWorkingSetSize)
    except Exception:
        pass
    try:  # pragma: no cover - POSIX
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        return int(usage.ru_maxrss * (1024 if sys.platform != "darwin" else 1))
    except Exception:
        return None


def print_table(rows, columns=None):
    """Print a list of dicts as a simple aligned table."""
    if not rows:
        print("(no rows)")
        return
    columns = columns or list(rows[0].keys())
    widths = {column: len(str(column)) for column in columns}
    for row in rows:
        for column in columns:
            value = row.get(column, "")
            if isinstance(value, float):
                value = "%.4g" % value
            widths[column] = max(widths[column], len(str(value)))
    header = "  ".join(str(column).ljust(widths[column]) for column in columns)
    print(header)
    print("-" * len(header))
    for row in rows:
        cells = []
        for column in columns:
            value = row.get(column, "")
            if isinstance(value, float):
                value = "%.4g" % value
            cells.append(str(value).ljust(widths[column]))
        print("  ".join(cells))
