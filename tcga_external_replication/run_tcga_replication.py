#!/usr/bin/env python3
# TCGA-BLCA EXTERNAL REPLICATION of the locked clinical-QML pipeline.
# Reuses run_qml_bench_v8.py functions verbatim (no methodology change).
# Stages: smoke (cheap sanity, STOP) -> formal (locked config).
#   python3 run_tcga_replication.py smoke   # seeds=2 maxiter=30 shots=1024
#   python3 run_tcga_replication.py formal  # seeds=10 maxiter=300 shots=4096  (LOCKED, reported env)
import sys, os, time, json
HERE=os.path.dirname(os.path.abspath(__file__))
ROOT=os.path.dirname(HERE)          # run_qml_bench_v8.py lives in the repository root
sys.path.insert(0,HERE); sys.path.insert(0,ROOT)
import numpy as np, pandas as pd
import run_qml_bench_v8 as rqb
from sklearn.model_selection import train_test_split

def main():
    stage=sys.argv[1] if len(sys.argv)>1 else "smoke"
    csv=os.path.join(HERE,"tcga_blca_caseA.csv")
    if not os.path.exists(csv):
        print("STOP: tcga_blca_caseA.csv missing. Run build_tcga_cohort.py first."); sys.exit(2)
    d=pd.read_csv(csv); feats=["age","sex","pT","pN","stage","neoadj"]
    y=d["event_h"].values.astype(int)
    # locked split; train-fold-only median imputation (leakage-free, same as manuscript)
    tri,tei=train_test_split(np.arange(len(d)),test_size=0.2,stratify=y,random_state=rqb.SEED0)
    med=d.iloc[tri][feats].median(); X=d[feats].fillna(med).values.astype(float)
    if int(y.sum())<10:
        print(f"STOP: event-count sanity failed (events={int(y.sum())})."); sys.exit(3)

    class A: pass
    a=A(); a.reps=1; a.optimizer="SPSA"; a.lr=1.0; a.pert=0.2; a.kernel_reps=1
    a.chunk=256; a.device="CPU"; a.sim_method="statevector"; a.split_seed=rqb.SEED0
    a.bootstrap=2000; a.train_sizes=None; a.models=None
    if stage=="smoke":
        a.seeds=2; a.maxiter=30; a.shots=1024; a.out=os.path.join(HERE,"out_tcga_smoke")
    elif stage=="formal":
        a.seeds=10; a.maxiter=300; a.shots=4096; a.out=os.path.join(HERE,"out_tcga_formal")
    else:
        print("usage: run_tcga_replication.py [smoke|formal]"); sys.exit(1)
    os.makedirs(a.out,exist_ok=True)
    logf=open(os.path.join(a.out,"run.log"),"a",encoding="utf-8")
    def log(m):
        line=f"[{time.strftime('%H:%M:%S')}] {m}"; print(line,flush=True); logf.write(line+"\n"); logf.flush()
    log(f"TCGA-BLCA external replication | stage={stage} | qiskit={__import__('qiskit').__version__} "
        f"| n={len(d)} events={int(y.sum())} ({y.mean()*100:.1f}%) | config seeds={a.seeds} maxiter={a.maxiter} shots={a.shots}")
    log("[1/3] VQC ensemble + classical (exp_full_confirm)")
    rqb.exp_full_confirm(a, X, y, log)
    log("[2/3] classical single+ensemble (exp_classical)")
    rqb.exp_classical(a, X, y, log)
    log("[3/3] QSVC (exp_qsvc)")
    rqb.exp_qsvc(a, X, y, log)
    log(f"DONE stage={stage}. Outputs in {a.out}")
if __name__=="__main__": main()
