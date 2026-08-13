# Verification — key values reproduced by `make_figures.py` (from results_data/)

- **Figure 1 (QSVC overfitting):** median test AUC ≈ 0.515 / 0.505 / 0.524 at training subsets 200/400/604; train AUC 0.90–1.00.
- **Figure 2 (noise):** train-under-noise ensemble AUC 0.681 / 0.744 / 0.764 / 0.692 / 0.669 / 0.538 at depol 0/0.001/0.005/0.01/0.03/0.05.
- **Figure 3 (ElasticNet vs VQC):** A4 EN 0.719/0.677/0.735/0.819 vs VQC 0.744/0.551/0.606/0.713; A8 EN 0.813/0.808/0.856/0.845 vs VQC 0.682/0.733/0.771/0.764 (baseline/s1/s2/s3).
- **Figure 4 (per-seed):** VQC per-seed AUC by split; means shown as horizontal lines.
- **Figure S5 (instability SD):** across-split s.d. of VQC ensemble AUC A4 ≈ 0.091, A8 ≈ 0.041 (sample s.d., 4 splits) — computed from the dimension CSVs.
- **Figure S6 (Case D):** VQC ensemble 0.538 [0.453–0.617]; all models overlap 0.50.
- **Figure S8 (bandwidth):** QSVC test AUC peaks 0.666 (γ=0.25); tuned classical RBF 0.701.

If your regenerated figures match these values and the submission figures, the package is verified.

## TCGA-BLCA independent public-cohort replication (Table S13 / Fig. S9)
Regenerate with `python tcga_external_replication/make_tcga_figure.py`. Expected key values
(from `tcga_external_replication/out_tcga_formal/`; cohort n=285, 144 deaths, 50.5%):

| Model | Value (95% CI or range) |
|---|---|
| ElasticNet, single | 0.646 (0.495–0.785) |
| ElasticNet, bootstrap ensemble | 0.682 (0.533–0.817) |
| VQC, 10-seed ensemble | 0.408 (0.262–0.557); median seed 0.466; 0/10 seeds ≥0.60 |
| QSVC, seed 0 test | 0.458 (95% CI 0.316–0.616) |
| QSVC, median test across 10 seeds | 0.458 (range 0.455–0.459) |
| QSVC, median training | 0.935 (range 0.932–0.938) |
| Dummy (prior) | 0.500 (0.500–0.500) |

Figure S9a plots the **representative QSVC seed 0** (point + its own bootstrap CI) so the point
estimate and interval share one estimand; Table S13 additionally lists the 10-seed median with its range.
