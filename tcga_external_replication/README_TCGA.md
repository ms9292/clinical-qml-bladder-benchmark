# Independent public-cohort replication — TCGA-BLCA (Supplementary Note, Table S13, Fig. S9)

Reproduces the manuscript's **independent public-cohort replication** on a public cohort. This is a
replication of the benchmark *protocol* — the **same pre-specified algorithmic configuration and
evaluation protocol as the primary analysis, adapted to six TCGA clinical features** (`../run_qml_bench_v8.py`);
it is **not** an external validation of a frozen institutional model (predictor set and target population differ).
This folder only adds the cohort builder + adapter.

## Reproduce
1. Reported env: `pip install -r ../requirements_reported.txt`  (qiskit 1.4.6 / qiskit-machine-learning 0.8.4)
2. Build cohort from cBioPortal PanCancer Atlas 2018 `data_clinical_patient.txt`:
   `python build_tcga_cohort.py <path>/data_clinical_patient.txt tcga_blca_caseA.csv`  (expect n=285, events=144; prints an unknown-value audit)
3. `python preflight.py`  → must print PASS (checks env versions + root-module import + cohort sanity)
4. `python make_tcga_figure.py`  → regenerates `Figure_S9_TCGA_external.png` from frozen outputs (no re-run)
5. `python run_tcga_replication.py formal`  → re-runs the full VQC/QSVC benchmark (optional; outputs already frozen)

`tcga_blca_caseA.csv` (de-identified derived features + 2-yr mortality label) and the frozen
`out_tcga_formal/` result CSVs are included so Table S13 / Fig. S9 regenerate without re-running the quantum simulations.

## Data provenance
- **Source:** The Cancer Genome Atlas Bladder Urothelial Carcinoma (TCGA-BLCA), PanCancer Atlas 2018, via cBioPortal (https://www.cbioportal.org). Public, de-identified.
- **Clinical resource reference:** Liu, J. et al. *Cell* **173**, 400–416.e11 (2018). doi:10.1016/j.cell.2018.02.052.
- **Input file used:** `data_clinical_patient.txt` (415 lines incl. header block; 411 patients).
- **SHA-256 of the input file:** `f0a0125ccd89266f291931187f7b6132750a4bed511f5496929a12dafc3333f9`
- The raw TCGA file itself is **not** redistributed here; download it from cBioPortal and verify the checksum above.
