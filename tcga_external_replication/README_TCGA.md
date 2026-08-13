# External replication — TCGA-BLCA (Supplementary Note, Table S13, Fig. S9)

Reproduces the manuscript's external-replication result on a public cohort.
Pipeline is identical to the primary analysis (../run_qml_bench_v8.py); this folder only
adds the cohort builder + adapter.

## Reproduce
1. Reported env: `pip install -r ../requirements_reported.txt`  (qiskit 1.4.6 / qiskit-machine-learning 0.8.4)
2. Build cohort from cBioPortal PanCancer Atlas 2018 `data_clinical_patient.txt`:
   `python3 build_tcga_cohort.py <path>/data_clinical_patient.txt tcga_blca_caseA.csv`  (expect n=285, events=144)
3. `python3 preflight.py`  → must print PASS
4. `python3 run_tcga_replication.py formal`  → writes out_tcga_formal/

`tcga_blca_caseA.csv` (de-identified derived features + 2-yr mortality label) and the frozen
`out_tcga_formal/` result CSVs are included so the figure/table regenerate without re-running.
Data source: TCGA-BLCA, cBioPortal (https://www.cbioportal.org); public, de-identified.
