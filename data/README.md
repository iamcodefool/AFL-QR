# Data

## Redistributed data (public)

Two files from the Kenneth R. French Data Library are bundled with this
repository because they are small public-domain data and make the empirical
application immediately reproducible:

| File | Content | Frequency | Source |
| --- | --- | --- | --- |
| `F-F_Research_Data_5_Factors_2x3.csv` | Monthly Fama-French five factors (Mkt-RF, SMB, HML, RMW, CMA) and the risk-free rate RF, in percent | monthly | <https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html> |
| `25_Portfolios_5x5.csv` | Monthly value-weighted returns of the 25 size x book-to-market portfolios, in percent | monthly | same |

The analysis sample is **July 1963 -- October 2025** (T = 748 months); the
loader (`aflqr.data.load_fama_french`) aligns the two files, converts percent
to decimal returns, subtracts RF from the portfolio returns (excess returns) and
standardises the five factors.  These files may be redistributed freely; they
are public data and are not a product of the authors.

## Not redistributed: the Turing Change Point Dataset (TCPD)

The TCPD benchmark (32 real-world time series, <https://github.com/alan-turing-institute/TCPD>)
is **not** included in this repository.  Its licence and size make
redistribution inappropriate; instead the repository provides a download script
and loader:

```bash
# from the repository root
python data/download_tcpd.py          # clones into data/TCPD
# or, manually:
git clone --depth 1 https://github.com/alan-turing-institute/TCPD.git data/TCPD

# then run the benchmark (Table 3 of the paper)
python experiments/run_tcpd.py --tcpd-root data/TCPD
```

Alternatively set the environment variable `TCPD_ROOT=/path/to/TCPD`.
The loader reads `annotations.json` and `datasets/<name>/<name>.json`,
retaining per-annotator ground-truth sets for the official Van den Burg and
Williams (2020) multi-annotator F1 evaluation (and providing their union via
`load_tcpd_annotations`), matching Table 3 of the manuscript.

## Synthetic data

All simulation data are generated deterministically from seeds by
`aflqr.simulate`; no files need to be downloaded for the simulation study or
for the smoke test.
