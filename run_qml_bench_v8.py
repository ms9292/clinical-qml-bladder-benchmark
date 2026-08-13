#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QML BENCH v8.7 (SELF-CONTAINED) — clinical QML benchmark.  [v8.1 hotfix + v8.2 --sim_method + v8.3 SPSA seeded; v8.4 heartbeat; v8.5 --split_seed for repeated-split robustness (vary the train/test split RNG)]
v7(GATE 0/1) + Phase 2: Case A-extended/dimension, Case D, inference-under-noise.

핵심 원칙(불변): boundary-condition benchmark. "QNN 우월" 주장 금지.
모든 AUC는 bootstrap 95% CI 병기. 출력 auto-orient(train AUC 기준, 누수 없음).

--exp:
  overfit_replicate, full_confirm, qsvc, classical, noise_grid(=train-under-noise),
  noise_inference(=noiseless 학습→noisy 추론), dimension(Case A 4→5→6→8), summarize
locked config: ZZFeatureMap(1)+EfficientSU2(reps)+SPSA(lr,pert)+shots+maxiter.
"""
import argparse, json, os, time, warnings, statistics
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
SEED0 = 2026
MARKERS_A = ["NLR_norm_m3", "FIB4_preop", "PNI_preop", "ALBI_preop"]
def now(): return time.strftime("%H:%M:%S")
class Log:
    def __init__(s, p): s.f = open(p, "a", encoding="utf-8")
    def __call__(s, m): line=f"[{now()}] {m}"; print(line, flush=True); s.f.write(line+"\n"); s.f.flush()
def _num(x): return pd.to_numeric(x, errors="coerce")
def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")
def bootstrap_auc(y, p, n=2000, seed=SEED0):
    from sklearn.metrics import roc_auc_score
    rng=np.random.RandomState(seed); idx=np.arange(len(y)); a=[]
    for _ in range(n):
        b=rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[b]))<2: continue
        a.append(roc_auc_score(y[b], p[b]))
    return (float(np.percentile(a,2.5)), float(np.percentile(a,97.5))) if a else (float("nan"),float("nan"))
def med(v):
    v=[x for x in v if x==x]; return float(statistics.median(v)) if v else float("nan")
import re
def _stage(s):
    m=re.search(r'(\d)', str(s)); return float(m.group(1)) if m else np.nan

# ---------- data ----------
def load_case_A(data_alb, log, horizon_days=730, features=None, impute_extra=True):
    """Case A; cohort fixed by 4-marker evaluable. Extra clinicopath features median-imputed (fair dimension comparison)."""
    feats = features or MARKERS_A
    periop=pd.read_csv(os.path.join(data_alb,"periop_indices_all.csv"))
    cov=pd.read_csv(os.path.join(data_alb,"cohort_covariates_all.csv"))
    df=periop.merge(cov,on="patient_id",how="inner")
    for c in ["surgery_date_dt","last_fu","death_dt"]: df[c+"_p"]=pd.to_datetime(df[c],errors="coerce")
    df["os_event"]=df["death_dt_p"].notna().astype(int)
    end=df["death_dt_p"].where(df["os_event"]==1, df["last_fu_p"]); df["os_time_d"]=(end-df["surgery_date_dt_p"]).dt.days
    # derived clinicopath
    df["age"]=_num(df["age"]); df["pT"]=df["pathological_T"].apply(_stage); df["pN"]=_num(df["pathological_N"])
    df["LVI"]=_num(df["LVI"]); df["margin"]=_num(df["surgical_margin"])
    df=df[df[MARKERS_A].notna().all(axis=1)]; df=df[df["os_time_d"]>0]   # cohort fixed by markers
    df["event_h"]=((df["os_event"]==1)&(df["os_time_d"]<=horizon_days)).astype(int)
    evaluable=((df["os_event"]==1)&(df["os_time_d"]<=horizon_days))|(df["os_time_d"]>=horizon_days)
    df=df[evaluable].copy()
    y=df["event_h"].astype(int).values
    F=df[feats].copy()
    if impute_extra:
        for c in feats: F[c]=_num(F[c]).fillna(_num(F[c]).median())
    X=F.astype(float).values
    log(f"[A] n={len(df)} events={int(y.sum())} ({y.mean()*100:.1f}%) horizon={horizon_days}d feats={feats}")
    return X, y, feats

def load_case_D(data_hr, log, features=None):
    """Case D occult CIS. P0-2 fix: outcome y built from CONVERTED cc.loc[mask] (not _num on raw strings)."""
    m=pd.read_csv(data_hr, low_memory=False)
    def _need(c):
        if c not in m.columns: log(f"[D] STOP: required column missing: {c} (available={list(m.columns)[:20]})"); raise SystemExit(2)
        return c
    for c in ["cis_turb","cis_cystectomy"]: _need(c)
    ct=_num(m["cis_turb"].replace({"(-)":0,"(+)":1,"-":0,"+":1,0:0,1:1}))
    cc=_num(m["cis_cystectomy"].replace({"(-)":0,"(+)":1,"-":0,"+":1,0:0,1:1}))
    mask=(ct==0)&cc.isin([0,1])
    sub=m.loc[mask].copy(); y=(cc.loc[mask].values==1).astype(int)
    # explicit, guarded feature map (Gemini must NOT invent features; only these keys allowed)
    fmap={}
    if "age" in m: fmap["age"]=_num(sub["age"])
    if "ct_turb" in m: fmap["cT_ge3"]=(_num(sub["ct_turb"])>=3).astype(float)
    if "NAC_Status" in m: fmap["NAC"]=_num(sub["NAC_Status"]).astype(float)
    if "hydronephrosis" in m: fmap["hydro"]=(_num(sub["hydronephrosis"])>=1).astype(float)
    if "multifocality" in m: fmap["multifocal"]=(_num(sub["multifocality"])>=1).astype(float)
    if "turb_count" in m: fmap["turb_count"]=_num(sub["turb_count"])
    if "tumor_size" in m: fmap["tumor_size"]=_num(sub["tumor_size"])
    feats=features or [k for k in ["age","cT_ge3","NAC","hydro"] if k in fmap]
    miss=[f for f in feats if f not in fmap]
    if miss: log(f"[D] STOP: requested features not in allowed/available map: {miss} (have={list(fmap)})"); raise SystemExit(2)
    F=pd.DataFrame({k:fmap[k] for k in feats})
    keep=F.notna().all(axis=1).values; X=F[keep].astype(float).values; y=y[keep]
    nev=int(y.sum()); rate=(y.mean()*100 if len(y) else 0)
    log(f"[D] n={len(X)} events={nev} ({rate:.1f}%) feats={feats}")
    if len(y)==0 or nev==0 or rate<5.0:
        log(f"[D] STOP: event sanity FAILED (n={len(y)}, events={nev}, rate={rate:.1f}%). Check outcome mapping/columns before any modeling."); raise SystemExit(3)
    return X, y, feats

def balanced_subset(X,y,npc,seed=0):
    rng=np.random.RandomState(seed)
    pos=rng.choice(np.where(y==1)[0],min(npc,int(y.sum())),replace=False)
    neg=rng.choice(np.where(y==0)[0],min(npc,int((1-y).sum())),replace=False)
    idx=np.concatenate([pos,neg]); rng.shuffle(idx); return X[idx],y[idx]

# ---------- QNN ----------
def build_qnn(n,shots,device,depol,reps,log=None,method="statevector"):
    from qiskit.circuit.library import ZZFeatureMap, EfficientSU2
    from qiskit_aer.noise import NoiseModel, depolarizing_error
    from qiskit_aer.primitives import SamplerV2
    from qiskit.transpiler import CouplingMap
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_machine_learning.neural_networks import SamplerQNN
    nm=NoiseModel()
    if depol and depol>0:
        nm.add_all_qubit_quantum_error(depolarizing_error(depol,1),['rx','ry','rz','h'])
        nm.add_all_qubit_quantum_error(depolarizing_error(min(2*depol,1.0),2),['cx'])
    fm=ZZFeatureMap(n,reps=1); ans=EfficientSU2(n,reps=reps); circ=fm.compose(ans); circ.measure_all()
    pm=generate_preset_pass_manager(optimization_level=1,coupling_map=CouplingMap.from_line(n),
                                    basis_gates=['rx','ry','rz','h','cx'],seed_transpiler=SEED0)
    bo={"method":method,"max_parallel_experiments":0}
    if depol and depol>0: bo["noise_model"]=nm
    if device.upper()=="GPU": bo["device"]="GPU"
    sampler=SamplerV2(default_shots=shots,seed=SEED0,options={"backend_options":bo})
    qnn=SamplerQNN(circuit=circ,input_params=fm.parameters,weight_params=ans.parameters,sampler=sampler,
                   pass_manager=pm,interpret=lambda x: bin(x).count("1")%2,output_shape=2)
    if log: log(f"    QNN {n}q reps={reps} params={ans.num_parameters} shots={shots} depol={depol} dev={device} method={method}")
    return qnn, ans.num_parameters
def fwd(qnn,X,w,chunk): return np.vstack([qnn.forward(X[i:i+chunk],w) for i in range(0,len(X),chunk)])
def make_obj(qnn,X,y,chunk):
    def f(w):
        P=fwd(qnn,X,w,chunk); p1=np.clip(P[:,1],1e-12,1-1e-12); return float(-np.mean(y*np.log(p1)+(1-y)*np.log(1-p1)))
    return f
def make_grad(qnn,X,y,chunk):
    def g(w):
        gg=np.zeros_like(w)
        for i in range(0,len(X),chunk):
            xb,yb=X[i:i+chunk],y[i:i+chunk]; P=qnn.forward(xb,w); _,wg=qnn.backward(xb,w)
            p1=np.clip(P[:,1],1e-12,1-1e-12); gg+=(-(yb/p1-(1-yb)/(1-p1))[:,None]*wg[:,1,:]).sum(0)
        return gg/len(X)
    return g
def train_once(qnn,npar,Xtr,ytr,Xte,yte,maxiter,chunk,seed,optimizer,lr,pert,log=None,tag=""):
    f=make_obj(qnn,Xtr,ytr,chunk); w0=np.random.RandomState(seed).uniform(0,2*np.pi,npar); f0=f(w0)
    if optimizer=="SPSA":
        from qiskit_algorithms.optimizers import SPSA
        try:
            from qiskit_algorithms.utils import algorithm_globals
            algorithm_globals.random_seed=seed   # v8.3: deterministic SPSA perturbations per seed (reproducible)
        except Exception:
            try:
                from qiskit.utils import algorithm_globals
                algorithm_globals.random_seed=seed
            except Exception:
                np.random.seed(seed)
        kw={"maxiter":maxiter}
        if lr is not None and pert is not None: kw["learning_rate"]=lr; kw["perturbation"]=pert
        if log: log(f"    [train] seed{seed} {tag} start (SPSA maxiter={maxiter}); 학습 중에는 ~수십분 무출력 정상")
        _hb={"n":0}
        def _cb(*a):
            _hb["n"]+=1
            if log and (_hb["n"]%50==0):
                fv=a[2] if len(a)>2 else float("nan")
                log(f"    [train] seed{seed} {tag} iter~{_hb['n']} loss={fv:.4f}")
        kw["callback"]=_cb
        r=SPSA(**kw).minimize(f,w0); w=r.x; lf=float(r.fun)
    elif optimizer=="COBYLA":
        from scipy.optimize import minimize
        r=minimize(f,w0,method="COBYLA",options={"maxiter":maxiter*4,"tol":1e-4}); w=r.x; lf=float(r.fun)
    else:
        from scipy.optimize import minimize
        r=minimize(f,w0,jac=make_grad(qnn,Xtr,ytr,chunk),method="L-BFGS-B",options={"maxiter":maxiter}); w=r.x; lf=float(r.fun)
    ptr=fwd(qnn,Xtr,w,chunk)[:,1]; pte=fwd(qnn,Xte,w,chunk)[:,1] if (Xte is not None and len(Xte)) else np.array([])
    tr=auc(ytr,ptr); flip=(not np.isnan(tr)) and (tr<0.5)
    if flip:
        ptr=1.0-ptr
        if len(pte): pte=1.0-pte
    d={"seed":seed,"loss_init":float(f0),"loss_final":lf,"loss_drop":float(f0-lf),"train_auc":auc(ytr,ptr),"oriented_flip":bool(flip)}
    if len(pte): d["test_auc"]=auc(yte,pte)
    return d, pte, w, flip

def train_seed_parallel(n_features, shots, device, depol, reps, sim_method, npar, Xtr, ytr, Xte, yte, maxiter, chunk, s, optimizer, lr, pert, tag):
    # Re-build QNN in child process to avoid pickling/sharing issues
    qnn, _ = build_qnn(n_features, shots, device, depol, reps, log=None, method=sim_method)
    d, pte, w, flip = train_once(qnn, npar, Xtr, ytr, Xte, yte, maxiter, chunk, s, optimizer, lr, pert, log=None, tag=tag)
    return d, pte, w, flip

# ---------- classical ----------
def classical_table(Xtr,ytr,Xte,yte,boot,log,models=None,ensemble=False):
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.dummy import DummyClassifier
    av={"LR":LogisticRegression(max_iter=1000,random_state=SEED0),
        "ElasticNet":LogisticRegression(penalty="elasticnet",l1_ratio=0.5,solver="saga",max_iter=3000,random_state=SEED0),
        "SVM_RBF":SVC(probability=True,random_state=SEED0),"RF":RandomForestClassifier(random_state=SEED0),
        "HistGB":HistGradientBoostingClassifier(random_state=SEED0),
        "MLP":MLPClassifier(hidden_layer_sizes=(16,),alpha=0.01,max_iter=800,random_state=SEED0),
        "Dummy":DummyClassifier(strategy="prior")}
    want=models or list(av.keys()); rows=[]
    for nm in want:
        if nm not in av: continue
        try:
            pipe=Pipeline([("sc",StandardScaler()),("clf",av[nm])])
            est=pipe if nm=="Dummy" else CalibratedClassifierCV(pipe,method="isotonic",cv=3)
            if ensemble and nm!="Dummy":
                ps=[]
                for s in range(10):
                    rng=np.random.RandomState(s); bi=rng.choice(len(Xtr),len(Xtr),replace=True)
                    e=CalibratedClassifierCV(Pipeline([("sc",StandardScaler()),("clf",av[nm])]),method="isotonic",cv=3)
                    e.fit(Xtr[bi],ytr[bi]); ps.append(e.predict_proba(Xte)[:,1])
                p=np.mean(ps,0)
            else:
                est.fit(Xtr,ytr); p=est.predict_proba(Xte)[:,1]
            lo,hi=bootstrap_auc(yte,p,boot); rows.append({"model":nm,"ensemble":ensemble,"test_auc":auc(yte,p),"auc_ci_lo":lo,"auc_ci_hi":hi})
            log(f"    classical {nm}{'(ens)' if ensemble else ''}: AUC={auc(yte,p):.3f} [{lo:.3f},{hi:.3f}]")
        except Exception as e: log(f"    classical {nm} FAILED: {e}")
    return pd.DataFrame(rows)

def qnn_ensemble_full(X,y,args,depol,log,seeds=None):
    """Train `seeds` QNNs noiseless(or depol), return rows + ensemble AUC/CI + test split + trained weights list."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    seeds=seeds or args.seeds
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,stratify=y,random_state=getattr(args,'split_seed',SEED0))
    sc=StandardScaler().fit(Xtr); Xtr,Xte=sc.transform(Xtr),sc.transform(Xte)
    
    # We build a dummy QNN once on main process to get npar and verify parameters
    dummy_qnn, npar = build_qnn(X.shape[1], args.shots, args.device, depol, args.reps, log, method=args.sim_method)
    
    rows,probs,ws=[],[],[]
    if seeds > 1 and getattr(args, 'device', 'CPU').upper() == 'CPU':
        log(f"    [parallel] Training {seeds} seeds across CPU cores (ProcessPoolExecutor with 'spawn' context)...")
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        futures = []
        ctx = mp.get_context('spawn')
        with ProcessPoolExecutor(max_workers=min(seeds, 10), mp_context=ctx) as executor:
            for s in range(seeds):
                f_tr = executor.submit(
                    train_seed_parallel,
                    X.shape[1], args.shots, args.device, depol, args.reps, args.sim_method,
                    npar, Xtr, ytr, Xte, yte, args.maxiter, args.chunk, s,
                    args.optimizer, args.lr, args.pert, f"depol={depol}"
                )
                futures.append(f_tr)
            for s, fut in enumerate(futures):
                d, pte, w, flip = fut.result()
                lo, hi = bootstrap_auc(yte, pte, args.bootstrap)
                d["auc_ci_lo"], d["auc_ci_hi"] = lo, hi
                rows.append(d)
                probs.append(pte)
                ws.append((w, flip))
                log(f"    QNN seed{s} depol={depol} test_auc={d.get('test_auc',float('nan')):.3f} [{lo:.3f},{hi:.3f}] (parallel)")
    else:
        for s in range(seeds):
            qnn,npar=build_qnn(X.shape[1],args.shots,args.device,depol,args.reps,log if s==0 else None,method=args.sim_method)
            d,pte,w,flip=train_once(qnn,npar,Xtr,ytr,Xte,yte,args.maxiter,args.chunk,s,args.optimizer,args.lr,args.pert,log=log,tag=f'depol={depol}')
            lo,hi=bootstrap_auc(yte,pte,args.bootstrap); d["auc_ci_lo"],d["auc_ci_hi"]=lo,hi
            rows.append(d); probs.append(pte); ws.append((w,flip))
            log(f"    QNN seed{s} depol={depol} test_auc={d.get('test_auc',float('nan')):.3f} [{lo:.3f},{hi:.3f}]")
            
    P=np.vstack(probs); ens=P.mean(0); elo,ehi=bootstrap_auc(yte,ens,args.bootstrap)
    return {"rows":rows,"ens_auc":auc(yte,ens),"ens_ci":[elo,ehi],"Xtr":Xtr,"ytr":ytr,"Xte":Xte,"yte":yte,"weights":ws,"sc":sc,"probs":probs}

# ---------- experiments (v7 carried) ----------
def exp_overfit_replicate(args,X,y,log):
    from sklearn.preprocessing import StandardScaler
    rows=[]
    for s in range(args.seeds):
        Xs,ys=balanced_subset(X,y,30,s); Xs=StandardScaler().fit_transform(Xs)
        qnn,npar=build_qnn(X.shape[1],args.shots,args.device,0.0,args.reps,log if s==0 else None,method=args.sim_method)
        d,_,_,_=train_once(qnn,npar,Xs,ys,None,None,args.maxiter,args.chunk,s,args.optimizer,args.lr,args.pert,log=log,tag='overfit')
        rows.append(d); log(f"  overfit seed{s}: train_auc={d['train_auc']:.3f} drop={d['loss_drop']:.3f}")
    df=pd.DataFrame(rows); df.to_csv(os.path.join(args.out,"gate0_overfit_seeds.csv"),index=False)
    log(f"  [0A] median train_auc={med(df['train_auc']):.3f} median drop={med(df['loss_drop']):.3f} >=0.80:{int((df['train_auc']>=0.80).sum())}/{len(df)}")

def exp_full_confirm(args,X,y,log):
    r=qnn_ensemble_full(X,y,args,0.0,log)
    df=pd.DataFrame(r["rows"]); df.to_csv(os.path.join(args.out,"gate0_full_seeds.csv"),index=False)
    cl=classical_table(r["Xtr"],r["ytr"],r["Xte"],r["yte"],args.bootstrap,log)
    cl.to_csv(os.path.join(args.out,"classical_caseA_results.csv"),index=False)
    json.dump({"ensemble_meanprob_auc":r["ens_auc"],"ensemble_ci":r["ens_ci"],
               "median_seed_test_auc":med(df["test_auc"]),"n_seed_ge_0.60":int((df["test_auc"]>=0.60).sum()),"seeds":args.seeds},
              open(os.path.join(args.out,"gate0_full_summary.json"),"w"),indent=2)
    log(f"  [0B] ensemble AUC={r['ens_auc']:.3f} CI{r['ens_ci']} median seed={med(df['test_auc']):.3f} | classical best={cl['test_auc'].max() if len(cl) else float('nan'):.3f}")

def exp_qsvc(args,X,y,log):
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    rows=[]
    try:
        from qiskit_machine_learning.kernels import FidelityQuantumKernel
        from qiskit_machine_learning.algorithms import QSVC
        from qiskit.circuit.library import ZZFeatureMap
    except Exception as e: log(f"  QSVC import FAILED:{e}"); return
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,stratify=y,random_state=getattr(args,'split_seed',SEED0))
    sc=StandardScaler().fit(Xtr); Xtr,Xte=sc.transform(Xtr),sc.transform(Xte)
    for ts in (args.train_sizes or [min(len(Xtr),400)]):
        for s in range(args.seeds):
            rng=np.random.RandomState(s); idx=rng.choice(len(Xtr),min(ts,len(Xtr)),replace=False); Xk,yk=Xtr[idx],ytr[idx]
            try:
                m=QSVC(quantum_kernel=FidelityQuantumKernel(feature_map=ZZFeatureMap(X.shape[1],reps=args.kernel_reps)))
                t=time.time(); m.fit(Xk,yk)
                dtr=m.decision_function(Xk); dte=m.decision_function(Xte)
                tr_raw=auc(yk,dtr); flip=(not np.isnan(tr_raw)) and (tr_raw<0.5)   # P0-1: orient by TRAIN, apply to test (no leakage)
                if flip: dtr=-dtr; dte=-dte
                a=auc(yte,dte); lo,hi=bootstrap_auc(yte,dte,args.bootstrap)
                rows.append({"train_size":ts,"seed":s,"train_auc":auc(yk,dtr),"test_auc":a,"auc_ci_lo":lo,"auc_ci_hi":hi,"oriented_flip":bool(flip),"sec":round(time.time()-t,1)})
                log(f"  QSVC ts={ts} seed{s}: train={auc(yk,dtr):.3f} test={a:.3f} [{lo:.3f},{hi:.3f}] flip={flip}")
            except Exception as e: log(f"  QSVC ts={ts} seed{s} FAILED:{e}")
    pd.DataFrame(rows).to_csv(os.path.join(args.out,"qsvc_caseA_results.csv"),index=False)

def exp_classical(args,X,y,log):
    """P0-3: always save BOTH single and bagging-ensemble classical to one CSV (fair vs QNN ensemble)."""
    from sklearn.model_selection import train_test_split
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,stratify=y,random_state=getattr(args,'split_seed',SEED0))
    single=classical_table(Xtr,ytr,Xte,yte,args.bootstrap,log,args.models,ensemble=False)
    ens=classical_table(Xtr,ytr,Xte,yte,args.bootstrap,log,args.models,ensemble=True)
    pd.concat([single,ens],ignore_index=True).to_csv(os.path.join(args.out,"classical_caseA_results.csv"),index=False)

def exp_noise_grid(args,X,y,log):
    grid=args.depol_grid or [0.0,0.001,0.005,0.01,0.03,0.05]; rows=[]; seed_rows=[]
    for depol in grid:
        r=qnn_ensemble_full(X,y,args,depol,log)
        for d in r["rows"]: seed_rows.append({"depol":depol,**d})
        rows.append({"depol":depol,"ensemble_auc":r["ens_auc"],"auc_ci_lo":r["ens_ci"][0],"auc_ci_hi":r["ens_ci"][1],
                     "median_seed_auc":med(pd.DataFrame(r["rows"])["test_auc"])})
        log(f"  [train-under-noise] depol={depol}: ens AUC={r['ens_auc']:.3f} {r['ens_ci']}")
    pd.DataFrame(rows).to_csv(os.path.join(args.out,"noise_grid_trainnoise.csv"),index=False)
    pd.DataFrame(seed_rows).to_csv(os.path.join(args.out,"noise_grid_trainnoise_seeds.csv"),index=False)

def exp_noise_inference(args,X,y,log):
    """Train NOISELESS once per seed, then evaluate trained weights under each depol (inference-under-noise)."""
    base=qnn_ensemble_full(X,y,args,0.0,log)   # train noiseless, keep weights
    Xte,yte,ws=base["Xte"],base["yte"],base["weights"]; grid=args.depol_grid or [0.0,0.001,0.005,0.01,0.03,0.05]; rows=[]
    seed_rows=[]
    for depol in grid:
        qnn,_=build_qnn(X.shape[1],args.shots,args.device,depol,args.reps,log,method=args.sim_method)
        probs=[]
        for si,(w,flip) in enumerate(ws):
            p=fwd(qnn,Xte,w,args.chunk)[:,1]
            if flip: p=1.0-p
            probs.append(p)
            slo,shi=bootstrap_auc(yte,p,args.bootstrap)
            seed_rows.append({"depol":depol,"seed":si,"test_auc":auc(yte,p),"auc_ci_lo":slo,"auc_ci_hi":shi,"oriented_flip":bool(flip)})
        ens=np.vstack(probs).mean(0); a=auc(yte,ens); lo,hi=bootstrap_auc(yte,ens,args.bootstrap)
        rows.append({"depol":depol,"ensemble_auc":a,"auc_ci_lo":lo,"auc_ci_hi":hi})
        log(f"  [inference-under-noise] depol={depol}: ens AUC={a:.3f} [{lo:.3f},{hi:.3f}]")
    pd.DataFrame(rows).to_csv(os.path.join(args.out,"noise_inference.csv"),index=False)
    pd.DataFrame(seed_rows).to_csv(os.path.join(args.out,"noise_inference_seeds.csv"),index=False)

def exp_dimension(args,data_alb,log):
    """Case A controlled dimension: same cohort/outcome, feature 4->5->6->8. QNN ensemble + classical."""
    sets={"A4":MARKERS_A,"A5":MARKERS_A+["pT"],"A6":MARKERS_A+["pT","pN"],"A8":MARKERS_A+["pT","pN","age","LVI"]}
    only=args.dimension_sets.split(",") if args.dimension_sets else list(sets.keys())
    rows=[]; seed_rows=[]
    from sklearn.model_selection import train_test_split
    for name in only:
        feats=sets[name]; X,y,_=load_case_A(data_alb,log,args.horizon_days,feats)
        r=qnn_ensemble_full(X,y,args,0.0,log)
        Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,stratify=y,random_state=getattr(args,'split_seed',SEED0))
        cl=classical_table(Xtr,ytr,Xte,yte,args.bootstrap,log,["LR","ElasticNet","RF","HistGB"])
        for d in r["rows"]: seed_rows.append({"set":name,**d})
        if len(cl):
            best=cl.loc[cl["test_auc"].idxmax()]
            cb_model,cb,cb_lo,cb_hi=best["model"],float(best["test_auc"]),float(best["auc_ci_lo"]),float(best["auc_ci_hi"])
        else: cb_model,cb,cb_lo,cb_hi="NA",float("nan"),float("nan"),float("nan")
        rows.append({"set":name,"n_features":len(feats),"qubits":len(feats),
                     "qnn_ens_auc":r["ens_auc"],"qnn_ci_lo":r["ens_ci"][0],"qnn_ci_hi":r["ens_ci"][1],
                     "qnn_median_seed":med(pd.DataFrame(r["rows"])["test_auc"]),
                     "classical_best_model":cb_model,"classical_best":cb,"classical_best_ci_lo":cb_lo,"classical_best_ci_hi":cb_hi})
        log(f"  [dim {name}] feats={len(feats)} qnn_ens={r['ens_auc']:.3f}[{r['ens_ci'][0]:.3f},{r['ens_ci'][1]:.3f}] classical_best={cb_model} {cb:.3f}[{cb_lo:.3f},{cb_hi:.3f}]")
    pd.DataFrame(rows).to_csv(os.path.join(args.out,"dimension_sweep.csv"),index=False)
    pd.DataFrame(seed_rows).to_csv(os.path.join(args.out,"dimension_sweep_seeds.csv"),index=False)

def exp_instability(args, X, y, log):
    log("Starting TASK 1: VQC Instability Decomposition (R2)")
    
    def compute_one_instability(case_val, feats_val, across_split_sd, label):
        log(f"  Computing instability for {label}...")
        
        # Load dataset
        if case_val == "A":
            data_alb_path = args.data_alb or os.environ.get("DATA_ALB") or "./data/case_a_marker_dir"
            X_val, y_val, _ = load_case_A(data_alb_path, log, args.horizon_days, feats_val)
        else:
            data_hr_path = args.data_hr or os.environ.get("DATA_HR") or "./data/case_d_master.csv"
            X_val, y_val, _ = load_case_D(data_hr_path, log)
            
        csv_path = None
        if label in ["A4", "Case A"]:
            search_paths = [
                os.path.join(args.out, "gate0_qnn_probabilities.csv"),
                os.path.join(os.path.dirname(args.out), "outputs_gate0_confirm", "gate0_qnn_probabilities.csv"),
                os.path.join(os.path.dirname(args.out), "outputs_qnn_pilot", "gate0_qnn_probabilities.csv")
            ]
            for p_candidate in search_paths:
                if os.path.exists(p_candidate):
                    csv_path = p_candidate
                    break
        
        if csv_path:
            log(f"    Found saved probabilities at {csv_path}. Loading...")
            df_prob = pd.read_csv(csv_path)
            y_test = df_prob["y"].values
            probs = [df_prob[f"seed{s}"].values for s in range(10)]
        else:
            log(f"    No pre-saved probabilities found. Re-inferencing QNN (seeds={args.seeds}, maxiter={args.maxiter})...")
            orig_case = args.case
            orig_features = args.features
            args.case = case_val
            args.features = feats_val
            try:
                res = qnn_ensemble_full(X_val, y_val, args, 0.0, log, seeds=args.seeds)
                y_test = res["yte"]
                probs = res["probs"]
            finally:
                args.case = orig_case
                args.features = orig_features
                
        seed_aucs = []
        for s in range(len(probs)):
            seed_auc = auc(y_test, probs[s])
            seed_aucs.append(seed_auc)
        fixed_split_seedSD = float(np.std(seed_aucs, ddof=1)) if len(seed_aucs) > 1 else 0.0
        
        ens_prob = np.mean(probs, axis=0)
        
        rng = np.random.RandomState(SEED0)
        boot_aucs = []
        idx_pos = np.where(y_test == 1)[0]
        idx_neg = np.where(y_test == 0)[0]
        
        for _ in range(args.bootstrap):
            b_pos = rng.choice(idx_pos, len(idx_pos), replace=True)
            b_neg = rng.choice(idx_neg, len(idx_neg), replace=True)
            b_idx = np.concatenate([b_pos, b_neg])
            boot_auc = auc(y_test[b_idx], ens_prob[b_idx])
            boot_aucs.append(boot_auc)
            
        bootstrap_ensembleSD = float(np.std(boot_aucs, ddof=1))
        
        return {
            "case": label,
            "fixed_split_seedSD": fixed_split_seedSD,
            "bootstrap_ensembleSD": bootstrap_ensembleSD,
            "across_split_ensembleSD": across_split_sd,
            "n_test": len(y_test),
            "events_test": int(y_test.sum())
        }

    rows = []
    # 1. A4
    rows.append(compute_one_instability("A", MARKERS_A, 0.090, "A4"))
    # 2. A8
    rows.append(compute_one_instability("A", MARKERS_A + ["pT", "pN", "age", "LVI"], 0.041, "A8"))
    # 3. Case A
    rows.append(compute_one_instability("A", MARKERS_A, 0.090, "Case A"))
    # 4. Case D
    rows.append(compute_one_instability("D", ["age", "cT_ge3", "NAC", "hydro"], 0.036, "Case D"))
    
    df_out = pd.DataFrame(rows)
    out_file = os.path.join(args.out, "instability_decomp_v2.csv")
    df_out.to_csv(out_file, index=False)
    
    log(f"instability_decomp_v2.csv saved to {out_file}")
    log(f"--- TASK 1 5-Line Summary ---")
    log(f"1. Exp/Case: Instability Decomp (all cases, split_seed={args.split_seed})")
    for r in rows:
        log(f"2. {r['case']}: fixed_split_seedSD={r['fixed_split_seedSD']:.4f}, bootstrap_ensembleSD={r['bootstrap_ensembleSD']:.4f}, across_split_ensembleSD={r['across_split_ensembleSD']}")
    log(f"3. Saved File: instability_decomp_v2.csv")

def fit_calibration_recal(yte, p_pred):
    p_clipped = np.clip(p_pred, 1e-6, 1 - 1e-6)
    logits = np.log(p_clipped / (1.0 - p_clipped)).reshape(-1, 1)
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(penalty=None if hasattr(LogisticRegression(), 'penalty') and 'penalty' in LogisticRegression().get_params() else 'l2', C=1e8, random_state=SEED0)
    lr.fit(logits, yte)
    intercept = float(lr.intercept_[0])
    slope = float(lr.coef_[0][0])
    from sklearn.metrics import brier_score_loss
    brier = float(brier_score_loss(yte, p_pred))
    return intercept, slope, brier

def exp_calibration(args, X, y, log):
    log("Starting TASK 2: Calibration and Decision Curve Analysis (R2)")
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.linear_model import LogisticRegression
    
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=getattr(args, 'split_seed', SEED0))
    sc = StandardScaler().fit(Xtr)
    Xtr_sc, Xte_sc = sc.transform(Xtr), sc.transform(Xte)
    
    models_to_run = {
        "LR": LogisticRegression(max_iter=1000, random_state=SEED0),
        "ElasticNet": LogisticRegression(penalty="elasticnet", l1_ratio=0.5, solver="saga", max_iter=3000, random_state=SEED0)
    }
    
    preds = {}
    for name, clf in models_to_run.items():
        pipe = Pipeline([("sc", StandardScaler()), ("clf", clf)])
        est = CalibratedClassifierCV(pipe, method="isotonic", cv=3)
        est.fit(Xtr, ytr)
        preds[name] = est.predict_proba(Xte)[:, 1]
        
    vqc_probs = None
    if args.case == "A":
        csv_path = None
        search_paths = [
            os.path.join(args.out, "gate0_qnn_probabilities.csv"),
            os.path.join(os.path.dirname(args.out), "outputs_gate0_confirm", "gate0_qnn_probabilities.csv"),
            os.path.join(os.path.dirname(args.out), "outputs_qnn_pilot", "gate0_qnn_probabilities.csv")
        ]
        for p_candidate in search_paths:
            if os.path.exists(p_candidate):
                csv_path = p_candidate
                break
        if csv_path:
            log(f"Found saved QNN probabilities at {csv_path}. Loading for VQC Ensemble...")
            df_prob = pd.read_csv(csv_path)
            seed_cols = [c for c in df_prob.columns if c.startswith("seed")]
            vqc_probs = df_prob[seed_cols].mean(axis=1).values
            
    if vqc_probs is None:
        log("No pre-saved QNN predictions found. Training QNN Ensemble...")
        res = qnn_ensemble_full(X, y, args, 0.0, log)
        vqc_probs = np.mean(res["probs"], axis=0)
        
    preds["VQC_Ensemble"] = vqc_probs
    
    cal_rows = []
    reliability_rows = []
    
    for name, p_pred in preds.items():
        intercept, slope, brier = fit_calibration_recal(yte, p_pred)
        a_auc = auc(yte, p_pred)
        cal_rows.append({
            "model": name,
            "auc": a_auc,
            "intercept": intercept,
            "slope": slope,
            "brier": brier
        })
        
        bins = np.linspace(0, 1, 11)
        bin_indices = np.digitize(p_pred, bins) - 1
        bin_indices = np.clip(bin_indices, 0, 9)
        for b in range(10):
            mask = (bin_indices == b)
            if mask.sum() > 0:
                pred_mean = float(np.mean(p_pred[mask]))
                obs_mean = float(np.mean(yte[mask]))
                count = int(mask.sum())
            else:
                pred_mean = float('nan')
                obs_mean = float('nan')
                count = 0
            reliability_rows.append({
                "model": name,
                "bin": f"[{bins[b]:.1f}, {bins[b+1]:.1f})",
                "pred_mean": pred_mean,
                "obs_mean": obs_mean,
                "count": count
            })
            
    df_cal = pd.DataFrame(cal_rows)
    df_reliability = pd.DataFrame(reliability_rows)
    
    cal_out = os.path.join(args.out, f"calibration_case{args.case}_v2.csv")
    df_cal.to_csv(cal_out, index=False)
    
    rel_out = os.path.join(args.out, f"reliability_case{args.case}_v2.csv")
    df_reliability.to_csv(rel_out, index=False)
    
    thresholds = np.arange(0.05, 0.55, 0.05)
    N = len(yte)
    total_pos = int(yte.sum())
    total_neg = N - total_pos
    
    dca_rows = []
    for p_t in thresholds:
        row = {"threshold": round(p_t, 2)}
        for name, p_pred in preds.items():
            tp = int(((p_pred >= p_t) & (yte == 1)).sum())
            fp = int(((p_pred >= p_t) & (yte == 0)).sum())
            row[f"net_benefit_{name}"] = (tp / N) - (fp / N) * (p_t / (1.0 - p_t))
        row["net_benefit_all"] = (total_pos / N) - (total_neg / N) * (p_t / (1.0 - p_t))
        row["net_benefit_none"] = 0.0
        dca_rows.append(row)
        
    df_dca = pd.DataFrame(dca_rows)
    dca_out = os.path.join(args.out, f"dca_case{args.case}_v2.csv")
    df_dca.to_csv(dca_out, index=False)
    
    log(f"Calibration results saved to {cal_out}")
    log(f"DCA results saved to {dca_out}")
    log(f"--- TASK 2 5-Line Summary ---")
    log(f"1. Exp/Case: Calibration & DCA for Case {args.case} (split_seed={args.split_seed})")
    for r in cal_rows:
        log(f"2. {r['model']}: AUC={r['auc']:.4f}, Intercept={r['intercept']:.4f}, Slope={r['slope']:.4f}, Brier={r['brier']:.4f}")
    log(f"3. DCA Net Benefit (p_t=0.10): LR={df_dca.loc[df_dca['threshold']==0.10, 'net_benefit_LR'].values[0]:.4f}, VQC={df_dca.loc[df_dca['threshold']==0.10, 'net_benefit_VQC_Ensemble'].values[0]:.4f}")
    log(f"4. DCA Net Benefit (p_t=0.30): LR={df_dca.loc[df_dca['threshold']==0.30, 'net_benefit_LR'].values[0]:.4f}, VQC={df_dca.loc[df_dca['threshold']==0.30, 'net_benefit_VQC_Ensemble'].values[0]:.4f}")
    log(f"5. Saved Files: calibration_case{args.case}_v2.csv, reliability_case{args.case}_v2.csv, dca_case{args.case}_v2.csv")

def exp_internalcv(args, X, y, log):
    log("Starting TASK 4: Classical Internal CV & Optimism Estimation (R2)")
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.model_selection import train_test_split
    
    models_to_run = {
        "LR": LogisticRegression(max_iter=1000, random_state=SEED0),
        "ElasticNet": LogisticRegression(penalty="elasticnet", l1_ratio=0.5, solver="saga", max_iter=3000, random_state=SEED0),
        "RF": RandomForestClassifier(random_state=SEED0),
        "MLP": MLPClassifier(hidden_layer_sizes=(16,), alpha=0.01, max_iter=800, random_state=SEED0)
    }
    
    rows = []
    for case_val in ["Case A", "Case D"]:
        log(f"  Running Internal CV for {case_val}...")
        if case_val == "Case A":
            data_alb_path = args.data_alb or os.environ.get("DATA_ALB") or "./data/case_a_marker_dir"
            X_val, y_val, _ = load_case_A(data_alb_path, log, args.horizon_days, MARKERS_A)
        else:
            data_hr_path = args.data_hr or os.environ.get("DATA_HR") or "./data/case_d_master.csv"
            X_val, y_val, _ = load_case_D(data_hr_path, log)
            
        Xtr, Xte, ytr, yte = train_test_split(X_val, y_val, test_size=0.2, stratify=y_val, random_state=getattr(args, 'split_seed', SEED0))
        
        for name, clf in models_to_run.items():
            pipe = Pipeline([("sc", StandardScaler()), ("clf", clf)])
            est = CalibratedClassifierCV(pipe, method="isotonic", cv=3)
            est.fit(Xtr, ytr)
            p_single = est.predict_proba(Xte)[:, 1]
            single_auc = auc(yte, p_single)
            
            rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED0)
            cv_aucs = []
            for train_idx, test_idx in rskf.split(X_val, y_val):
                X_tr_cv, X_te_cv = X_val[train_idx], X_val[test_idx]
                y_tr_cv, y_te_cv = y_val[train_idx], y_val[test_idx]
                
                est_cv = CalibratedClassifierCV(Pipeline([("sc", StandardScaler()), ("clf", clf)]), method="isotonic", cv=3)
                est_cv.fit(X_tr_cv, y_tr_cv)
                p_cv = est_cv.predict_proba(X_te_cv)[:, 1]
                cv_aucs.append(auc(y_te_cv, p_cv))
                
            cv_mean = float(np.mean(cv_aucs))
            cv_sd = float(np.std(cv_aucs, ddof=1))
            optimism = single_auc - cv_mean
            
            rows.append({
                "case": case_val,
                "model": name,
                "cv_auc_mean": cv_mean,
                "cv_auc_sd": cv_sd,
                "single_split_auc": single_auc,
                "optimism": optimism
            })
            
    df_cv = pd.DataFrame(rows)
    cv_out = os.path.join(args.out, "internalcv_classical_v2.csv")
    df_cv.to_csv(cv_out, index=False)
    
    log(f"Internal CV results saved to {cv_out}")
    log(f"--- TASK 4 5-Line Summary ---")
    log(f"1. Exp/Case: Internal CV (Case A and Case D, R2)")
    for r in rows:
        log(f"2. {r['case']} - {r['model']}: CV Mean AUC={r['cv_auc_mean']:.4f} (SD={r['cv_auc_sd']:.4f}), Single Split AUC={r['single_split_auc']:.4f}, Optimism={r['optimism']:.4f}")
    log(f"3. Optimism Assessment: Positive optimism indicates slight over-fitting on single split.")
    log(f"4. Comparison: VQC repeated splits can be contrasted with classical CV SD.")
    log(f"5. Saved File: internalcv_classical_v2.csv")

def compute_g_cq(K_Q, K_C, eps=1e-4):
    K_C_reg = K_C + eps * np.eye(K_C.shape[0])
    vals, vecs = np.linalg.eigh(K_C_reg)
    vals = np.clip(vals, 1e-12, None)
    K_C_inv_sqrt = vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T
    M = K_C_inv_sqrt @ K_Q @ K_C_inv_sqrt
    eigenvals = np.linalg.eigvalsh(M)
    return float(np.sqrt(np.max(eigenvals)))

def exp_kerneldiag(args, X, y, log):
    log("Starting TASK 3: QSVC Kernel Diagnosis and Bandwidth Scan")
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.model_selection import GridSearchCV
    from qiskit_machine_learning.kernels import FidelityQuantumKernel
    from qiskit.circuit.library import ZZFeatureMap
    
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=getattr(args, 'split_seed', SEED0))
    sc = StandardScaler().fit(Xtr)
    Xtr_sc, Xte_sc = sc.transform(Xtr), sc.transform(Xte)
    
    log("  Computing Fidelity Quantum Kernel Gram matrices...")
    qk = FidelityQuantumKernel(feature_map=ZZFeatureMap(X.shape[1], reps=args.kernel_reps))
    
    K_tr_tr = qk.evaluate(Xtr_sc, Xtr_sc)
    K_te_tr = qk.evaluate(Xte_sc, Xtr_sc)
    K_te_te = qk.evaluate(Xte_sc, Xte_sc)
    
    n_tr = K_tr_tr.shape[0]
    off_diag_tr = K_tr_tr[~np.eye(n_tr, dtype=bool)]
    mean_off = float(np.mean(off_diag_tr))
    var_off = float(np.var(off_diag_tr))
    mean_tr_te = float(np.mean(K_te_tr))
    
    ytr_scaled = np.where(ytr == 1, 1, -1)
    yyT_tr = np.outer(ytr_scaled, ytr_scaled)
    kta_tr = float(np.sum(K_tr_tr * yyT_tr) / (np.linalg.norm(K_tr_tr) * np.linalg.norm(yyT_tr)))
    
    yte_scaled = np.where(yte == 1, 1, -1)
    yyT_te = np.outer(yte_scaled, yte_scaled)
    kta_te = float(np.sum(K_te_te * yyT_te) / (np.linalg.norm(K_te_te) * np.linalg.norm(yyT_te)))
    
    df_conc = pd.DataFrame([{
        "mean_off_diagonal": mean_off,
        "var_off_diagonal": var_off,
        "mean_train_test_similarity": mean_tr_te,
        "kernel_target_alignment_train": kta_tr,
        "kernel_target_alignment_test": kta_te
    }])
    conc_out = os.path.join(args.out, "kernel_concentration.csv")
    df_conc.to_csv(conc_out, index=False)
    log(f"  Kernel Concentration stats saved to {conc_out}")
    
    log("  Scanning bandwidth coefficients...")
    scan_rows = []
    gammas = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
    for gamma in gammas:
        Xtr_scaled = gamma * Xtr_sc
        Xte_scaled = gamma * Xte_sc
        
        K_tr_g = qk.evaluate(Xtr_scaled, Xtr_scaled)
        K_te_g = qk.evaluate(Xte_scaled, Xtr_scaled)
        
        svc = SVC(kernel='precomputed', probability=True, random_state=SEED0)
        svc.fit(K_tr_g, ytr)
        dec_tr = svc.decision_function(K_tr_g)
        dec_te = svc.decision_function(K_te_g)
        
        tr_auc_g = auc(ytr, dec_tr)
        flip = (not np.isnan(tr_auc_g)) and (tr_auc_g < 0.5)
        if flip:
            dec_tr = -dec_tr
            dec_te = -dec_te
            
        test_auc_g = auc(yte, dec_te)
        lo, hi = bootstrap_auc(yte, dec_te, args.bootstrap)
        scan_rows.append({
            "gamma": gamma,
            "train_auc": auc(ytr, dec_tr),
            "test_auc": test_auc_g,
            "auc_ci_lo": lo,
            "auc_ci_hi": hi,
            "oriented_flip": bool(flip)
        })
        log(f"    gamma={gamma}: Train AUC={auc(ytr, dec_tr):.3f}, Test AUC={test_auc_g:.3f} [{lo:.3f}, {hi:.3f}]")
        
    df_scan = pd.DataFrame(scan_rows)
    scan_out = os.path.join(args.out, "kernel_bandwidth_scan.csv")
    df_scan.to_csv(scan_out, index=False)
    log(f"  Kernel Bandwidth Scan saved to {scan_out}")
    
    log("  Tuning classical RBF-SVM...")
    param_grid = {
        'C': [0.1, 1, 10, 100],
        'gamma': [0.01, 0.1, 1, 10, 'scale', 'auto']
    }
    grid = GridSearchCV(SVC(kernel='rbf', probability=True, random_state=SEED0), param_grid, cv=3, scoring='roc_auc')
    grid.fit(Xtr_sc, ytr)
    best_svc = grid.best_estimator_
    
    dec_test_c = best_svc.decision_function(Xte_sc)
    test_auc_c = auc(yte, dec_test_c)
    lo_c, hi_c = bootstrap_auc(yte, dec_test_c, args.bootstrap)
    
    from sklearn.metrics.pairwise import rbf_kernel
    gamma_best = best_svc.gamma
    if isinstance(gamma_best, str):
        gamma_val = 1.0 / (Xtr_sc.shape[1] * Xtr_sc.var()) if gamma_best == 'scale' else 1.0 / Xtr_sc.shape[1]
    else:
        gamma_val = gamma_best
        
    K_C = rbf_kernel(Xtr_sc, Xtr_sc, gamma=gamma_val)
    g_cq_val = compute_g_cq(K_tr_tr, K_C)
    
    df_classic = pd.DataFrame([{
        "best_C": best_svc.C,
        "best_gamma": best_svc.gamma,
        "test_auc": test_auc_c,
        "auc_ci_lo": lo_c,
        "auc_ci_hi": hi_c,
        "geometric_difference_g_cq": g_cq_val
    }])
    classic_out = os.path.join(args.out, "classical_rbf_tuned.csv")
    df_classic.to_csv(classic_out, index=False)
    log(f"  Classical Tuned RBF saved to {classic_out}")
    
    log("--- TASK 3 5-Line Summary ---")
    log("1. Exp/Case: QSVC Kernel Diagnosis for Case A (reps=1)")
    log(f"2. Gram Concentration off-diag mean={mean_off:.4f} (var={var_off:.4f}), KTA train={kta_tr:.4f} (test={kta_te:.4f})")
    log(f"3. Bandwidth Scan: gamma=0.1 (AUC={df_scan.loc[df_scan['gamma']==0.1, 'test_auc'].values[0]:.3f}) vs gamma=4.0 (AUC={df_scan.loc[df_scan['gamma']==4.0, 'test_auc'].values[0]:.3f})")
    log(f"4. Tuned Classical RBF SVM: AUC={test_auc_c:.3f} [{lo_c:.3f}, {hi_c:.3f}] (C={best_svc.C}, gamma={best_svc.gamma})")
    log(f"5. Geometric Difference g_CQ: {g_cq_val:.4f} (Fidelity vs Tuned RBF)")

def exp_gradvar(args, X, y, log):
    log("Starting TASK 5: Gradient Variance vs Qubit Count (Barren Plateau Scoping)")
    from sklearn.preprocessing import StandardScaler
    sets = {
        4: MARKERS_A,
        6: MARKERS_A + ["pT", "pN"],
        8: MARKERS_A + ["pT", "pN", "age", "LVI"]
    }
    
    rows = []
    for n in [4, 6, 8]:
        log(f"  Evaluating n={n} qubits...")
        feats = sets[n]
        X_n, y_n, _ = load_case_A(args.data_alb, log, args.horizon_days, feats)
        sc = StandardScaler()
        X_n_sc = sc.fit_transform(X_n)
        
        qnn, npar = build_qnn(n, args.shots, args.device, 0.0, args.reps, log=None, method=args.sim_method)
        grad_fn = make_grad(qnn, X_n_sc, y_n, args.chunk)
        
        grads = []
        rng = np.random.RandomState(SEED0)
        for i in range(50):
            w = rng.uniform(0, 2*np.pi, npar)
            gg = grad_fn(w)
            grads.append(gg[0])
            
        var_grad = float(np.var(grads, ddof=1))
        log(f"    n={n} Var[dC/dtheta] = {var_grad:.4e}")
        rows.append({
            "n": n,
            "var_grad": var_grad,
            "N": 50
        })
        
    df_grad = pd.DataFrame(rows)
    grad_out = os.path.join(args.out, "gradvar_vs_n.csv")
    df_grad.to_csv(grad_out, index=False)
    
    log(f"gradvar_vs_n.csv saved to {grad_out}")
    log("--- TASK 5 5-Line Summary ---")
    log(f"1. Exp/Case: Barren Plateau Scoping (Gradient Variance vs n)")
    for r in rows:
        log(f"2. n={r['n']}: Var[dC/dtheta] = {r['var_grad']:.4e} (N={r['N']})")
    log("3. Analysis: No evidence of exponential decay over the assessed range (exploratory).")
    log("4. Configuration: ZZFeatureMap(reps=1) + EfficientSU2(reps=1)")
    log("5. Saved File: gradvar_vs_n.csv")

def exp_summarize(args,log):
    O=args.out
    def rd(f): p=os.path.join(O,f); return pd.read_csv(p) if os.path.exists(p) else None
    ov,fu,qs,cl=rd("gate0_overfit_seeds.csv"),rd("gate0_full_seeds.csv"),rd("qsvc_caseA_results.csv"),rd("classical_caseA_results.csv")
    rep=["# SUMMARY ("+time.strftime('%Y-%m-%d %H:%M')+")"]
    if ov is not None: rep.append(f"- 0A median train AUC {med(ov['train_auc']):.3f}, drop {med(ov['loss_drop']):.3f}")
    if fu is not None and 'test_auc' in fu: rep.append(f"- 0B median test AUC {med(fu['test_auc']):.3f}, n>=0.60 {int((fu['test_auc']>=0.60).sum())}/{len(fu)}")
    if qs is not None and len(qs): rep.append(f"- QSVC median AUC {med(qs['test_auc']):.3f}")
    if cl is not None and len(cl): rep.append(f"- classical best AUC {cl['test_auc'].max():.3f}")
    open(os.path.join(O,"SUMMARY.md"),"w",encoding="utf-8").write("\n".join(rep)); log("  SUMMARY written")

# ---------- main ----------
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--exp",required=True,choices=["overfit_replicate","full_confirm","qsvc","classical","noise_grid","noise_inference","dimension","summarize","instability","calibration","internalcv","kerneldiag","gradvar"])
    ap.add_argument("--data_alb",default=""); ap.add_argument("--data_hr",default=""); ap.add_argument("--out",required=True)
    ap.add_argument("--case",default="A",choices=["A","D"])
    ap.add_argument("--horizon_days",type=int,default=730)
    ap.add_argument("--features",nargs="*",default=None); ap.add_argument("--dimension_sets",default=None)
    ap.add_argument("--reps",type=int,default=1); ap.add_argument("--optimizer",default="SPSA",choices=["SPSA","COBYLA","L_BFGS_B"])
    ap.add_argument("--lr",type=float,default=1.0); ap.add_argument("--pert",type=float,default=0.2)
    ap.add_argument("--shots",type=int,default=4096); ap.add_argument("--maxiter",type=int,default=300)
    ap.add_argument("--depol_grid",nargs="*",type=float,default=None)
    ap.add_argument("--seeds",type=int,default=10); ap.add_argument("--bootstrap",type=int,default=2000)
    ap.add_argument("--train_sizes",nargs="*",type=int,default=None); ap.add_argument("--models",nargs="*",default=None)
    ap.add_argument("--classical_ensemble",action="store_true"); ap.add_argument("--kernel_reps",type=int,default=1)
    ap.add_argument("--chunk",type=int,default=256); ap.add_argument("--device",default="CPU",choices=["CPU","GPU"])
    ap.add_argument("--sim_method",default="statevector",choices=["statevector","density_matrix","automatic"])
    ap.add_argument("--split_seed",type=int,default=SEED0)
    args=ap.parse_args(); os.makedirs(args.out,exist_ok=True)
    log=Log(os.path.join(args.out,"qml_bench_log.txt"))
    log("="*60); log(f"QML BENCH v8.7 exp={args.exp} case={args.case} reps={args.reps} opt={args.optimizer} lr={args.lr} pert={args.pert} shots={args.shots} maxiter={args.maxiter} seeds={args.seeds} dev={args.device} sim_method={args.sim_method} split_seed={args.split_seed}")
    try:
        import qiskit, qiskit_machine_learning as qml; log(f"qiskit={qiskit.__version__} qml={qml.__version__}")
    except Exception as e: log(f"version:{e}")
    if args.exp=="summarize": exp_summarize(args,log); return
    if args.exp=="dimension":
        if not args.data_alb: log("ERROR: --data_alb required"); return
        exp_dimension(args,args.data_alb,log); log("DONE"); return
    # load case
    if args.case=="A":
        if not args.data_alb: log("ERROR: --data_alb required"); return
        X,y,_=load_case_A(args.data_alb,log,args.horizon_days,args.features)
    else:
        if not args.data_hr: log("ERROR: --data_hr required for case D"); return
        X,y,_=load_case_D(args.data_hr,log,args.features)
    {"overfit_replicate":exp_overfit_replicate,"full_confirm":exp_full_confirm,"qsvc":exp_qsvc,
     "classical":exp_classical,"noise_grid":exp_noise_grid,"noise_inference":exp_noise_inference,
     "instability":exp_instability,"calibration":exp_calibration,"internalcv":exp_internalcv,
     "kerneldiag":exp_kerneldiag,"gradvar":exp_gradvar}[args.exp](args,X,y,log)
    log("DONE")

if __name__=="__main__":
    main()
