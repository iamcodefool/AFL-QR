#!/usr/bin/env python
"""Download the Turing Change Point Dataset (TCPD).

The TCPD data is **not redistributed** with this repository (different licence
and size).  This script clones the public repository into ``data/TCPD`` (or a
destination passed on the command line)::

    python data/download_tcpd.py
    python data/download_tcpd.py --dest /path/to/TCPD

Afterwards pass ``--tcpd-root data/TCPD`` to ``experiments/run_tcpd.py``.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPOSITORY = "https://github.com/alan-turing-institute/TCPD.git"
DEFAULT_DEST = Path(__file__).resolve().parent / "TCPD"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", default=str(DEFAULT_DEST),
                        help="destination directory (default: data/TCPD)")
    parser.add_argument("--force", action="store_true",
                        help="remove an existing destination before cloning")
    parser.add_argument("--print-only", action="store_true",
                        help="only print the git command (no download)")
    args = parser.parse_args(argv)

    dest = Path(args.dest).expanduser().resolve()
    command = ["git", "clone", "--depth", "1", REPOSITORY, str(dest)]
    printable = " ".join(command)
    if args.print_only:
        print(printable)
        return 0
    if shutil.which("git") is None:
        print("git is not available on PATH. Install git or download the dataset manually:")
        print("  " + printable)
        return 2
    if dest.exists():
        if not args.force:
            print("destination already exists: %s (use --force to replace)" % dest)
            return 1
        shutil.rmtree(dest)
    print("running: " + printable)
    subprocess.run(command, check=True)
    print("TCPD downloaded to %s" % dest)
    print("Now run: python experiments/run_tcpd.py --tcpd-root %s" % dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
