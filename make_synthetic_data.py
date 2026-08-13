#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate a small SYNTHETIC cohort (fake patients, identical schema) so anyone can
run the pipeline end-to-end WITHOUT the real, non-distributable clinical data.
Synthetic numbers are random and do NOT reproduce the paper's results — they only
confirm the code executes. Writes synthetic_data/{periop_indices_all,cohort_covariates_all}.csv"""
import numpy as np, pandas as pd, os
rng=np.random.RandomState(0); n=300; os.makedirs("synthetic_data",exist_ok=True)
pid=[f"S{i:04d}" for i in range(n)]
periop=pd.DataFrame({"patient_id":pid,
    "NLR_norm_m3":rng.normal(0,1,n),"FIB4_preop":rng.gamma(2,1,n),
    "PNI_preop":rng.normal(48,6,n),"ALBI_preop":rng.normal(-2.6,0.4,n)})
surg=pd.to_datetime("2015-01-01")+pd.to_timedelta(rng.randint(0,2000,n),unit="D")
death_mask=rng.rand(n)<0.35
death=surg+pd.to_timedelta(rng.randint(30,1500,n),unit="D")
lastfu=surg+pd.to_timedelta(rng.randint(200,2500,n),unit="D")
cov=pd.DataFrame({"patient_id":pid,
    "surgery_date_dt":surg.astype(str),
    "last_fu":lastfu.astype(str),
    "death_dt":[str(d) if m else "" for d,m in zip(death,death_mask)],
    "age":rng.randint(45,85,n),
    "pathological_T":rng.choice(["T1","T2","T3","T4",np.nan],n,p=[.2,.3,.3,.1,.1]),
    "pathological_N":rng.choice([0,1,2,np.nan],n,p=[.55,.2,.1,.15]),
    "LVI":rng.choice([0,1,np.nan],n,p=[.6,.3,.1]),
    "surgical_margin":rng.choice([0,1],n,p=[.85,.15])})
periop.to_csv("synthetic_data/periop_indices_all.csv",index=False)
cov.to_csv("synthetic_data/cohort_covariates_all.csv",index=False)
print("wrote synthetic_data/ (n=%d fake patients)"%n)
