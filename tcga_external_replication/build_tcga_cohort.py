#!/usr/bin/env python3
# Build TCGA-BLCA independent public-cohort replication dataset (2-year all-cause mortality)
# from cBioPortal PanCancer Atlas 2018 clinical file.
# Input : data_clinical_patient.txt  (blca_tcga_pan_can_atlas_2018)
# Output: tcga_blca_caseA.csv  columns: age,sex,pT,pN,stage,neoadj,event_h
# No PHI: TCGA is de-identified public data.
#
# Missing/unknown handling (explicit, auditable): categorical values that are not
# a recognized level are preserved as NaN (NOT silently coded 0) and imputed later
# with training-partition medians inside the modelling adapter. An audit table of
# raw unknown counts is printed so a reviewer can confirm nothing was miscoded.
import pandas as pd, numpy as np, io, re, sys

SRC = sys.argv[1] if len(sys.argv) > 1 else "data_clinical_patient.txt"
OUT = sys.argv[2] if len(sys.argv) > 2 else "tcga_blca_caseA.csv"

lines = [l for l in open(SRC) if not l.startswith("#")]
df = pd.read_csv(io.StringIO("".join(lines)), sep="\t")

def t_ord(s):                      # pathological T: take Roman/ordinal digit (T3B -> 3); TX/NA -> NaN
    m = re.search(r"T(\d)", str(s)); return float(m.group(1)) if m else np.nan
def n_ord(s):                      # pathological N: N0..N3 -> 0..3; NX/NA -> NaN
    m = re.search(r"N(\d)", str(s)); return float(m.group(1)) if m else np.nan
def stage_group(value):            # robust to substages (STAGE IIIA/IVB -> 3/4); unknown -> NaN
    x = str(value).strip().upper()
    if re.search(r"STAGE\s*IV", x):  return 4.0
    if re.search(r"STAGE\s*III", x): return 3.0
    if re.search(r"STAGE\s*II", x):  return 2.0
    if re.search(r"STAGE\s*I", x):   return 1.0
    return np.nan

sex_raw = df["SEX"].astype("string").str.strip().str.lower()
neo_raw = df["HISTORY_NEOADJUVANT_TRTYN"].astype("string").str.strip().str.lower()

d = pd.DataFrame()
d["age"]    = pd.to_numeric(df["AGE"], errors="coerce")
d["sex"]    = sex_raw.map({"male": 1.0, "female": 0.0})          # unknown -> NaN (not 0)
d["pT"]     = df["PATH_T_STAGE"].apply(t_ord)
d["pN"]     = df["PATH_N_STAGE"].apply(n_ord)
d["stage"]  = df["AJCC_PATHOLOGIC_TUMOR_STAGE"].apply(stage_group)
d["neoadj"] = neo_raw.map({"yes": 1.0, "no": 0.0})              # unknown -> NaN (not 0)

os_stat = df["OS_STATUS"].astype(str)
os_mo   = pd.to_numeric(df["OS_MONTHS"], errors="coerce")
dead    = os_stat.str.startswith("1")
d["event_h"] = ((dead) & (os_mo <= 24)).astype(int)
evaluable = ((dead) & (os_mo <= 24)) | (os_mo >= 24)            # 2-yr status determinable
d = d[evaluable.values].copy()
d.to_csv(OUT, index=False)

# ---- audit: raw unknown counts BEFORE evaluable filter, so miscoding cannot hide ----
def unknown_count(series, known):
    s = series.astype("string").str.strip().str.lower()
    return int((~s.isin(known) | s.isna()).sum())
print(f"[cohort] n={len(d)} events(2yr death)={int(d['event_h'].sum())} ({d['event_h'].mean()*100:.1f}%)")
print("[audit] raw unknown/blank counts (full 411-patient file, before evaluable filter):")
print(f"    sex(non male/female)      = {unknown_count(df['SEX'], {'male','female'})}")
print(f"    neoadj(non yes/no)        = {unknown_count(df['HISTORY_NEOADJUVANT_TRTYN'], {'yes','no'})}")
print(f"    AJCC stage(non I–IV)      = {int(df['AJCC_PATHOLOGIC_TUMOR_STAGE'].apply(stage_group).isna().sum())}")
print("[derived missing% in evaluable cohort]",
      {c: round(d[c].isna().mean()*100, 1) for c in ['age','sex','pT','pN','stage','neoadj']})
print(f"[saved] {OUT}")
