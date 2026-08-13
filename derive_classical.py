#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Leakage-free pre-specified ElasticNet comparator for the dimension analysis.
Reads the de-identified cohort, imputes missing pathology features using the TRAINING
partition only, and writes dimension_elasticnet.csv (AUC + bootstrap 95% CI per set/split).
Requires cohort CSVs (not distributable). Data path via --data_alb."""
import argparse, re, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as auc
SEED0=2026; MARKERS=["NLR_norm_m3","FIB4_preop","PNI_preop","ALBI_preop"]
def _num(x): return pd.to_numeric(x,errors="coerce")
def _stage(s):
    m=re.search(r'(\d)',str(s)); return float(m.group(1)) if m else np.nan
def load(data_alb, feats, horizon=730):
    periop=pd.read_csv(data_alb+"/periop_indices_all.csv"); cov=pd.read_csv(data_alb+"/cohort_covariates_all.csv")
    df=periop.merge(cov,on="patient_id",how="inner")
    for c in ["surgery_date_dt","last_fu","death_dt"]: df[c+"_p"]=pd.to_datetime(df[c],errors="coerce")
    df["os_event"]=df["death_dt_p"].notna().astype(int)
    end=df["death_dt_p"].where(df["os_event"]==1,df["last_fu_p"]); df["os_time_d"]=(end-df["surgery_date_dt_p"]).dt.days
    df["age"]=_num(df["age"]); df["pT"]=df["pathological_T"].apply(_stage); df["pN"]=_num(df["pathological_N"]); df["LVI"]=_num(df["LVI"])
    df=df[df[MARKERS].notna().all(axis=1)]; df=df[df["os_time_d"]>0]
    df["event_h"]=((df["os_event"]==1)&(df["os_time_d"]<=horizon)).astype(int)
    ev=((df["os_event"]==1)&(df["os_time_d"]<=horizon))|(df["os_time_d"]>=horizon); df=df[ev].copy()
    return df[feats].apply(_num), df["event_h"].astype(int).values
def boot(y,p,n=2000,seed=SEED0):
    rng=np.random.RandomState(seed); a=[]
    for _ in range(n):
        b=rng.choice(len(y),len(y),replace=True)
        if len(np.unique(y[b]))>1: a.append(auc(y[b],p[b]))
    return float(np.percentile(a,2.5)),float(np.percentile(a,97.5))
def en(Xtr,ytr,Xte):
    e=CalibratedClassifierCV(Pipeline([("sc",StandardScaler()),("clf",LogisticRegression(penalty="elasticnet",l1_ratio=0.5,solver="saga",max_iter=3000,random_state=SEED0))]),method="isotonic",cv=3)
    e.fit(Xtr,ytr); return e.predict_proba(Xte)[:,1]
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--data_alb",required=True); ap.add_argument("--out",default="results_data/dimension_robustness/dimension_elasticnet.csv")
    a=ap.parse_args()
    sets={"A4":MARKERS,"A5":MARKERS+["pT"],"A6":MARKERS+["pT","pN"],"A8":MARKERS+["pT","pN","age","LVI"]}
    rows=[]
    for split_name,ss in [("baseline",SEED0),("s1",1),("s2",2),("s3",3)]:
        names=["A4","A5","A6","A8"] if split_name=="baseline" else ["A4","A8"]
        for name in names:
            F,y=load(a.data_alb,sets[name]); idx=np.arange(len(y))
            itr,ite=train_test_split(idx,test_size=0.2,stratify=y,random_state=ss)
            med=F.iloc[itr].median(); X=F.fillna(med).astype(float).values      # TRAIN-only imputation
            p=en(X[itr],y[itr],X[ite]); a_=auc(y[ite],p); lo,hi=boot(y[ite],p)
            rows.append({"split":split_name,"split_seed":ss,"set":name,"n_features":len(sets[name]),
                         "elasticnet_auc":round(a_,4),"auc_ci_lo":round(lo,4),"auc_ci_hi":round(hi,4)})
    pd.DataFrame(rows).to_csv(a.out,index=False); print("wrote",a.out,"rows",len(rows))
