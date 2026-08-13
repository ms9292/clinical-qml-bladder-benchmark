#!/usr/bin/env python3
# Build TCGA-BLCA external-replication cohort (2-year all-cause mortality) from cBioPortal PanCancer Atlas 2018.
# Input : data_clinical_patient.txt  (blca_tcga_pan_can_atlas_2018)
# Output: tcga_blca_caseA.csv  columns: age,sex,pT,pN,stage,neoadj,event_h
# No PHI: TCGA is de-identified public data.
import pandas as pd, numpy as np, io, re, sys, os
SRC = sys.argv[1] if len(sys.argv)>1 else "data_clinical_patient.txt"
OUT = sys.argv[2] if len(sys.argv)>2 else "tcga_blca_caseA.csv"
lines=[l for l in open(SRC) if not l.startswith("#")]
df=pd.read_csv(io.StringIO("".join(lines)),sep="\t")
tord=lambda s:(lambda m:float(m.group(1)) if m else np.nan)(re.search(r'T(\d)',str(s)))
nord=lambda s:(lambda m:float(m.group(1)) if m else np.nan)(re.search(r'N(\d)',str(s)))
sord=lambda s:{"STAGE I":1.0,"STAGE II":2.0,"STAGE III":3.0,"STAGE IV":4.0}.get(str(s).upper(),np.nan)
d=pd.DataFrame()
d["age"]=pd.to_numeric(df["AGE"],errors="coerce")
d["sex"]=(df["SEX"].str.strip().str.lower()=="male").astype(float)
d["pT"]=df["PATH_T_STAGE"].apply(tord)
d["pN"]=df["PATH_N_STAGE"].apply(nord)
d["stage"]=df["AJCC_PATHOLOGIC_TUMOR_STAGE"].apply(sord)
d["neoadj"]=(df["HISTORY_NEOADJUVANT_TRTYN"].str.strip().str.lower()=="yes").astype(float)
os_stat=df["OS_STATUS"].astype(str); os_mo=pd.to_numeric(df["OS_MONTHS"],errors="coerce"); dead=os_stat.str.startswith("1")
d["event_h"]=((dead)&(os_mo<=24)).astype(int)
evaluable=((dead)&(os_mo<=24))|(os_mo>=24)          # 2-yr status determinable (event by 24m, or known alive >=24m)
d=d[evaluable.values].copy()
d.to_csv(OUT,index=False)
print(f"[cohort] n={len(d)} events(2yr death)={int(d['event_h'].sum())} ({d['event_h'].mean()*100:.1f}%)")
print("[missing%]", {c:round(d[c].isna().mean()*100,1) for c in ['age','sex','pT','pN','stage','neoadj']})
print(f"[saved] {OUT}")
