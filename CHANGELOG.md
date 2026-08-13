# Changelog / analysis provenance

A single consolidated script (`run_qml_bench_v8.py`, VERSION 8.7) reproduces all analyses. It evolved as:

- **v8.5** — primary VQC/QSVC benchmark: GATE 0/1, dimension sweep (A4→A8), noise grid, Case D, repeated-split robustness (`--split_seed`).
- **v8.6** — added calibration + decision-curve analysis (`--exp calibration`), VQC instability decomposition (`--exp instability`), internal repeated-CV of classical models (`--exp internalcv`).
- **v8.7** — added QSVC kernel diagnostics (`--exp kerneldiag`: concentration, kernel–target alignment, bandwidth scan, g_CQ, tuned classical RBF) and gradient-variance scoping (`--exp gradvar`).

The manuscript's pre-specified **ElasticNet** dimension comparator is produced by `derive_classical.py`
(training-fold-only imputation; leakage-free), not by the exploratory best-of-models selection.
