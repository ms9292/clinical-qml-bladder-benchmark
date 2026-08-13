# Verification — key values reproduced by `make_figures.py` (from results_data/)

- **Figure 1 (QSVC overfitting):** median test AUC ≈ 0.515 / 0.505 / 0.524 at training subsets 200/400/604; train AUC 0.90–1.00.
- **Figure 2 (noise):** train-under-noise ensemble AUC 0.681 / 0.744 / 0.764 / 0.692 / 0.669 / 0.538 at depol 0/0.001/0.005/0.01/0.03/0.05.
- **Figure 3 (ElasticNet vs VQC):** A4 EN 0.719/0.677/0.735/0.819 vs VQC 0.744/0.551/0.606/0.713; A8 EN 0.813/0.808/0.856/0.845 vs VQC 0.682/0.733/0.771/0.764 (baseline/s1/s2/s3).
- **Figure 4 (per-seed):** VQC per-seed AUC by split; means shown as horizontal lines.
- **Figure S5 (instability SD):** across-split s.d. of VQC ensemble AUC A4 ≈ 0.091, A8 ≈ 0.041 (sample s.d., 4 splits) — computed from the dimension CSVs.
- **Figure S6 (Case D):** VQC ensemble 0.538 [0.453–0.617]; all models overlap 0.50.
- **Figure S8 (bandwidth):** QSVC test AUC peaks 0.666 (γ=0.25); tuned classical RBF 0.701.

If your regenerated figures match these values and the submission figures, the package is verified.
