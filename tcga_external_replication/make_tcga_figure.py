#!/usr/bin/env python3
# Regenerate Supplementary Figure S9 (TCGA-BLCA independent public-cohort replication)
# from the frozen formal outputs in ./out_tcga_formal/ — no patient data required.
#   python make_tcga_figure.py
# Writes: Figure_S9_TCGA_external.png (300 dpi)
import os, json
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
F = os.path.join(HERE, "out_tcga_formal")
cl    = pd.read_csv(os.path.join(F, "classical_caseA_results.csv"))
q     = pd.read_csv(os.path.join(F, "qsvc_caseA_results.csv"))
seeds = pd.read_csv(os.path.join(F, "gate0_full_seeds.csv"))
vs    = json.load(open(os.path.join(F, "gate0_full_summary.json")))

def row(df, name, ens):
    r = df[(df.model == name) & (df.ensemble == ens)].iloc[0]
    return r.test_auc, r.auc_ci_lo, r.auc_ci_hi

EN_s = row(cl, "ElasticNet", False); EN_e = row(cl, "ElasticNet", True)
q0 = q[q.seed == 0].iloc[0]        # representative seed 0: point estimate AND its own bootstrap CI (matched estimand)
items = [
    ("Dummy (prior)",              *row(cl, "Dummy", False),   "#999999"),
    ("VQC ensemble (quantum)",     vs["ensemble_meanprob_auc"], vs["ensemble_ci"][0], vs["ensemble_ci"][1], "#c0392b"),
    ("QSVC seed 0 (quantum)",      q0.test_auc, q0.auc_ci_lo, q0.auc_ci_hi, "#c0392b"),
    ("HistGB",                     *row(cl, "HistGB", False),  "#2c3e50"),
    ("RF",                         *row(cl, "RF", False),      "#2c3e50"),
    ("SVM-RBF",                    *row(cl, "SVM_RBF", False), "#2c3e50"),
    ("LR",                         *row(cl, "LR", False),      "#2c3e50"),
    ("MLP (calibrated)",           *row(cl, "MLP", False),     "#2c3e50"),
    ("ElasticNet single\n(pre-specified)",   *EN_s, "#1f77b4"),
    ("ElasticNet ensemble\n(pre-specified)", *EN_e, "#1f77b4"),
]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={"width_ratios": [1.55, 1]})
ys = np.arange(len(items))[::-1]
for y, (lab, a, lo, hi, c) in zip(ys, items):
    ax1.plot([lo, hi], [y, y], color=c, lw=2.2, zorder=2); ax1.plot(a, y, "o", color=c, ms=7, zorder=3)
ax1.axvline(0.5, color="#888", ls="--", lw=1)
ax1.set_yticks(ys); ax1.set_yticklabels([i[0] for i in items], fontsize=8.5)
ax1.set_xlim(0.15, 0.90); ax1.set_xlabel("Test AUROC (95% bootstrap CI)", fontsize=10)
ax1.set_title("a  TCGA-BLCA independent public-cohort replication: discrimination", fontsize=9.5, loc="left", fontweight="bold")
ax1.grid(axis="x", alpha=0.25)
sd = seeds.sort_values("seed")
ax2.errorbar(sd.seed, sd.test_auc, yerr=[sd.test_auc - sd.auc_ci_lo, sd.auc_ci_hi - sd.test_auc],
             fmt="o", color="#c0392b", ecolor="#e0a0a0", capsize=3, ms=6, lw=1)
ax2.axhline(vs["ensemble_meanprob_auc"], color="#c0392b", ls="-",  lw=1.5, label=f"ensemble {vs['ensemble_meanprob_auc']:.3f}")
ax2.axhline(vs["median_seed_test_auc"],  color="#c0392b", ls=":",  lw=1.5, label=f"median seed {vs['median_seed_test_auc']:.3f}")
ax2.axhline(0.5,      color="#888",    ls="--", lw=1,   label="chance 0.50")
ax2.axhline(EN_e[0],  color="#1f77b4", ls="-",  lw=1.5, label=f"ElasticNet ens {EN_e[0]:.3f}")
ax2.set_xticks(range(0, 10)); ax2.set_xlabel("VQC seed", fontsize=10); ax2.set_ylabel("Test AUROC", fontsize=10)
ax2.set_ylim(0.1, 0.9); ax2.set_title("b  VQC per-seed instability (0/10 seeds ≥0.60)", fontsize=9.5, loc="left", fontweight="bold")
ax2.legend(fontsize=7.2, loc="upper right", framealpha=0.9); ax2.grid(alpha=0.25)
plt.tight_layout()
out = os.path.join(HERE, "Figure_S9_TCGA_external.png")
plt.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
