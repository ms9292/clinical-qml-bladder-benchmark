# clinical-qml-bladder-benchmark

Reproducible code for the paper:

> **A clinical benchmark of Qiskit-based variational quantum classifiers and quantum kernels for bladder cancer tabular prediction**
> Gyuseon Song, Yeong Jo Bae, Myung Soo Kim (corresponding). *Scientific Reports* (under review).

An **honesty-first** benchmark comparing Qiskit variational quantum classifiers (VQC) and quantum-kernel classifiers (QSVC) against calibrated classical machine-learning models on a single-institution radical-cystectomy bladder-cancer cohort, plus an **external replication on the public TCGA-BLCA cohort**. The study reports an equivalence / no-quantum-advantage result with rigorous leakage control, bootstrap confidence intervals, calibration and decision-curve analysis. No superiority is claimed.

## What is (and isn't) here
- **Code**: the locked benchmark pipeline, leakage-free classical derivation, and figure-generation scripts.
- **Frozen de-identified result CSVs** (`results_data/`, `tcga_external_replication/out_tcga_formal/`) so every figure/table regenerates **without any patient data**.
- **A synthetic-data smoke test** so the pipeline can be exercised end-to-end with no real data.
- **No patient data.** The single-institution clinical data are not distributed here (IRB EUMC 2025-04-042; available from the corresponding author on reasonable request, subject to institutional approval). The external cohort is the public, de-identified TCGA-BLCA dataset (cBioPortal PanCancer Atlas 2018).

## Environment (reported)
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements_reported.txt               # qiskit 1.4.6, qiskit-machine-learning 0.8.4, Python 3.11–3.13, CPU
```
`environment_reported.yml` (conda) and `environment_alternate_qiskit2.yml` are also provided; exact versions that produced the reported numbers are in `ENVIRONMENT_ACTUAL.txt` / `CHANGELOG.md`.

## Reproduce
```bash
# 1) regenerate all main + supplementary figures from frozen result CSVs (no patient data)
python make_figures.py

# 2) end-to-end pipeline sanity on synthetic data (no patient data)
python make_synthetic_data.py && python smoke_test.py     # prints SMOKE TEST PASSED

# 3) external replication on public TCGA-BLCA (see tcga_external_replication/README_TCGA.md)
cd tcga_external_replication
python build_tcga_cohort.py <path>/data_clinical_patient.txt tcga_blca_caseA.csv   # n=285, events=144
python preflight.py            # prints PASS
python run_tcga_replication.py formal
```
Expected values for every figure are listed in `VERIFY.md`. The external-replication cohort CSV and frozen `out_tcga_formal/` outputs are included, so Table S13 / Fig. S9 regenerate offline.

## Key result (verified)
On both the single-institution cohort and the independent TCGA-BLCA cohort, neither VQC nor QSVC exceeded the pre-specified calibrated ElasticNet comparator; the VQC was unstable across seeds and the QSVC overfit. See the paper for full numbers and confidence intervals.

## Citation
See `CITATION.cff`. Please cite the *Scientific Reports* article (DOI to be added on acceptance).

## License
Code is released under the MIT License (`LICENSE`). Frozen result CSVs are de-identified summary statistics.
