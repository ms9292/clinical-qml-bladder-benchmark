# Supplementary Code — clinical QML benchmark (Scientific Reports)

Analysis and figure-generation code for *A clinical benchmark of Qiskit-based variational quantum
classifiers and quantum kernels for bladder cancer tabular prediction*.

**No patient data are included** (single-institution, IRB EUMC 2025-04-042, waiver of informed consent;
available from the corresponding author on reasonable request, subject to institutional approval).
The package is still fully verifiable — see "How to verify without patient data" below.

## How to verify without patient data
Two layers, neither of which needs the real cohort:

1. **Regenerate every figure from the frozen, de-identified result CSVs:**
   ```bash
   python make_figures.py        # writes figures_out/Figure_1..4.png, FigS1..S8.png (300 dpi)
   ```
   These are read only from `results_data/` (numeric outputs; no patient rows) and reproduce the
   manuscript's Figures 1–4 and Supplementary Figures S1–S8. Key values to check are in `VERIFY.md`.

2. **Run the full pipeline on a synthetic cohort (fake patients, identical schema):**
   ```bash
   python smoke_test.py          # make_figures + synthetic data + classical pipeline; prints PASSED
   ```
   This confirms the code executes end-to-end. Synthetic numbers are random and do **not** reproduce
   the paper's results — they only prove the pipeline runs.

To reproduce the paper's numbers exactly you additionally need the cohort CSVs (on request); then:
```bash
python derive_classical.py --data_alb <cohort_dir>          # leakage-free pre-specified ElasticNet
python run_qml_bench_v8.py --exp <name> --data_alb <dir> --out <outdir>   # quantum + classical (needs qiskit)
```

## Files
| File | Purpose |
|---|---|
| `make_figures.py` | Regenerates all final figures from `results_data/` (CSV-driven; no hard-coded numbers). |
| `derive_classical.py` | Pre-specified **ElasticNet** comparator with **training-fold-only** median imputation (leakage-free primary for the dimension analysis) → `dimension_elasticnet.csv`. |
| `run_qml_bench_v8.py` | Quantum + classical benchmark (VQC, QSVC, calibrated classical; GATE 0/1, dimension, noise, Case D, calibration/DCA, internal CV, kernel diagnostics). Requires qiskit + cohort data. |
| `verify_report.py` | Integrity/honesty checker. |
| `make_synthetic_data.py` | Generates a synthetic cohort for the smoke test. |
| `smoke_test.py` | End-to-end no-data verification. |
| `results_data/` | Frozen de-identified result CSVs (incl. `dimension_elasticnet.csv`, `figure4_perseed.csv`). |
| `environment_reported.yml`, `requirements_reported.txt` | **Reported** environment (qiskit 1.4.6 / qiskit-machine-learning 0.8.4, Python 3.13, CPU). |
| `environment_alternate_qiskit2.yml` | Alternate environment (qiskit 2.x) — **not** used for the reported numbers. |
| `ENVIRONMENT_ACTUAL.txt`, `CHANGELOG.md`, `VERIFY.md` | Provenance and verification aids. |

## Reproduction environment
Use the **reported** files: `conda env create -f environment_reported.yml` (or `pip install -r requirements_reported.txt`).
Reported results: Python 3.13, **qiskit 1.4.6 / qiskit-machine-learning 0.8.4**, qiskit-aer (CPU), Linux (WSL2). Simulator only — no quantum hardware.

## Locked configuration
ZZFeatureMap(reps=1) + EfficientSU2(reps=1), parity readout, SPSA(lr=1.0, pert=0.2), 4,096 shots, 300 iterations,
statevector simulator (density-matrix for the noise grid), 80/20 stratified split, 10 seeded initializations,
2,000-sample bootstrap 95% CI. All scaling, orientation and calibration are fit on training data only (no leakage).

Imputation detail (precise): the original locked VQC *dimension* analysis in `run_qml_bench_v8.py::load_case_A`
used **cohort-level** median imputation for the extra clinicopathological features; a leakage-free
**training-partition-only** imputation sensitivity analysis reproduced the qualitative conclusions. The
**pre-specified primary ElasticNet comparator** (`derive_classical.py`) and the TCGA public-cohort replication
both use **training-partition-only** imputation.

## Notes
No formal equivalence or non-inferiority testing was performed; comparisons are reported as **no evidence of
superiority** when confidence intervals overlap, and **no quantum advantage** overall. No patient-identifiable
data are included or transmitted; all simulations were performed locally.
