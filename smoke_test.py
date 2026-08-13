#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""End-to-end smoke test WITHOUT real patient data.
1) regenerate all figures from the included de-identified result CSVs
2) generate a synthetic cohort and run the classical pipeline on it
Confirms the code executes. It does NOT reproduce the paper's numbers (those need the real cohort)."""
import subprocess, sys, os
HERE=os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
def run(cmd):
    print("»",*cmd); r=subprocess.run([sys.executable,*cmd],capture_output=True,text=True)
    print(r.stdout.strip()[-400:]); 
    if r.returncode!=0: print(r.stderr.strip()[-800:]); sys.exit(f"FAILED: {cmd}")
run(["make_figures.py"])                                   # figures from frozen CSVs (no data needed)
run(["make_synthetic_data.py"])                            # fake cohort
run(["derive_classical.py","--data_alb","synthetic_data","--out","synthetic_data/dimension_elasticnet_SYNTHETIC.csv"])
n=len(open(os.path.join(HERE,"figures_out","Figure_1.png"),"rb").read())
print("\nSMOKE TEST PASSED — figures regenerated from CSVs and classical pipeline ran on synthetic data.")
print("(Quantum run_qml_bench_v8.py requires qiskit + the real cohort; see README.)")
