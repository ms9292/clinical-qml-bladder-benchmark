#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Regenerate every manuscript/supplementary figure from the frozen result CSVs.
No quantum simulation is needed; this reads only the numeric outputs in results_data/.
All values are read from CSV files (no hard-coded numbers). Outputs 300-dpi PNGs to figures_out/.
Usage: python make_figures.py"""
import os, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE=os.path.dirname(os.path.abspath(__file__))
DATA=os.path.join(HERE,"results_data"); OUT=os.path.join(HERE,"figures_out"); os.makedirs(OUT,exist_ok=True)
DPI=300; plt.rcParams.update({"font.size":11,"figure.dpi":DPI})
def save(n): plt.savefig(os.path.join(OUT,n),dpi=DPI,bbox_inches="tight"); plt.close()
G1=os.path.join(DATA,"gate1"); DIM=os.path.join(DATA,"dimension_robustness")
CD=os.path.join(DATA,"caseD"); V86=os.path.join(DATA,"v8_6_calibration_instability_cv"); V87=os.path.join(DATA,"v8_7_kernel")
BLUE="#4C72B0"; RED="#C44E52"

def _dim_vqc():
    base=pd.read_csv(os.path.join(DIM,"dimension_sweep.csv")).set_index("set")
    sp={k:pd.read_csv(os.path.join(DIM,f"robust_s{k}_dimension_sweep.csv")).set_index("set") for k in (1,2,3)}
    return base,sp
def _en():
    e=pd.read_csv(os.path.join(DIM,"dimension_elasticnet.csv"))
    return {(r["split"],r["set"]):r["elasticnet_auc"] for _,r in e.iterrows()}

def figure_1():   # QSVC overfitting
    q=pd.read_csv(os.path.join(G1,"qsvc_caseA_results.csv")); g=q.groupby("train_size"); sizes=sorted(q.train_size.unique())
    tr=[g.get_group(s).train_auc.median() for s in sizes]; te=[g.get_group(s).test_auc.median() for s in sizes]
    fig,ax=plt.subplots(figsize=(5,3.6))
    ax.plot([str(s) for s in sizes],tr,"^-",color="#CCB974",label="train AUC (median)"); ax.plot([str(s) for s in sizes],te,"o-",color="#8172B3",label="test AUC (median)")
    ax.axhline(0.5,ls=":",c="grey"); ax.set_ylim(0.35,1.05); ax.set_xlabel("QSVC training subset"); ax.set_ylabel("AUC"); ax.set_title("QSVC overfitting (Case A)"); ax.legend(); save("Figure_1.png")

def figure_2():   # depolarizing-noise sensitivity
    tn=pd.read_csv(os.path.join(G1,"noise_grid_trainnoise.csv")); inf=pd.read_csv(os.path.join(G1,"noise_inference.csv"))
    fig,ax=plt.subplots(figsize=(5.2,3.8)); x=range(len(tn))
    ax.errorbar(x,tn.ensemble_auc,yerr=[tn.ensemble_auc-tn.auc_ci_lo,tn.auc_ci_hi-tn.ensemble_auc],fmt="o-",color=BLUE,capsize=3,label="train-under-noise")
    ax.errorbar(x,inf.ensemble_auc,yerr=[inf.ensemble_auc-inf.auc_ci_lo,inf.auc_ci_hi-inf.ensemble_auc],fmt="s--",color=RED,capsize=3,label="inference-under-noise")
    ax.set_xticks(list(x)); ax.set_xticklabels([str(d) for d in tn.depol]); ax.axhline(0.5,ls=":",c="grey")
    ax.set_xlabel("Depolarizing error"); ax.set_ylabel("Ensemble AUC [95% CI]"); ax.set_title("Depolarizing-noise sensitivity"); ax.legend(); save("Figure_2.png")

def figure_3():   # pre-specified ElasticNet vs VQC across splits
    base,sp=_dim_vqc(); en=_en()
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.4),sharey=True)
    for ax,s in zip(axes,["A4","A8"]):
        xs=["base","s1","s2","s3"]
        q=[base.loc[s,"qnn_ens_auc"],sp[1].loc[s,"qnn_ens_auc"],sp[2].loc[s,"qnn_ens_auc"],sp[3].loc[s,"qnn_ens_auc"]]
        c=[en[("baseline",s)],en[("s1",s)],en[("s2",s)],en[("s3",s)]]
        ax.plot(xs,c,"s-",color=RED,label="ElasticNet (pre-specified)"); ax.plot(xs,q,"o-",color=BLUE,label="VQC ensemble")
        ax.set_title(f"{s} ({s[1]}-qubit)"); ax.axhline(0.5,ls=":",c="grey"); ax.set_ylim(0.45,0.9); ax.set_xlabel("split")
    axes[0].set_ylabel("Test AUC"); axes[0].legend(loc="lower left")
    plt.suptitle("Classical (ElasticNet) vs VQC across baseline + 3 repeated splits",y=1.02,fontsize=10); save("Figure_3.png")

def figure_4():   # per-seed VQC by split (horizontal lines = mean)
    ps=pd.read_csv(os.path.join(DIM,"figure4_perseed.csv"))
    order=["baseline","s1","s2","s3"]
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.4),sharey=True)
    for ax,s in zip(axes,["A4","A8"]):
        for j,sp_ in enumerate(order):
            v=ps[(ps.set==s)&(ps.split==sp_)].test_auc.values
            xj=np.random.RandomState(j).normal(j,0.05,len(v))
            ax.scatter(xj,v,s=24,alpha=0.8,color=BLUE,edgecolor="k",lw=0.3); ax.hlines(np.mean(v),j-0.2,j+0.2,color="k",lw=1.3)
        ax.set_xticks(range(4)); ax.set_xticklabels(["base","s1","s2","s3"]); ax.set_title(s); ax.axhline(0.5,ls=":",c="grey"); ax.set_ylim(0.35,0.85)
    axes[0].set_ylabel("Per-seed test AUC"); plt.suptitle("VQC per-seed AUC by split (horizontal lines = mean)",y=1.02,fontsize=10); save("Figure_4.png")

def figS1():
    b=pd.read_csv(os.path.join(DIM,"dimension_sweep.csv")); en=_en()
    sets=list(b["set"]); enb=[en[("baseline",x)] for x in sets]
    fig,ax=plt.subplots(figsize=(5,3.8))
    ax.plot(sets,enb,"s-",color=RED,label="ElasticNet (pre-specified)"); ax.plot(sets,b.qnn_ens_auc,"o-",color=BLUE,label="VQC ensemble"); ax.plot(sets,b.qnn_median_seed,"o--",color="#7BA0D0",alpha=0.7,label="VQC median seed")
    ax.set_ylim(0.45,0.95); ax.axhline(0.5,ls=":",c="grey"); ax.set_ylabel("Test AUC"); ax.set_title("Baseline dimension curve"); ax.legend(); save("FigS1_dimension_curve_baseline.png")

def figS2():
    cl=pd.read_csv(os.path.join(G1,"classical_caseA_results.csv")); single=cl[cl.ensemble==False].set_index("model")
    ens_auc=pd.read_csv(os.path.join(DIM,"dimension_sweep.csv")).set_index("set").loc["A4","qnn_ens_auc"]
    order=[m for m in ["ElasticNet","LR","RF","MLP","HistGB","SVM_RBF","Dummy"] if m in single.index]
    fig,ax=plt.subplots(figsize=(6,3.6))
    ax.bar(range(len(order)),[single.loc[m,"test_auc"] for m in order],color=RED); ax.axhline(ens_auc,ls="--",c=BLUE,label=f"VQC ensemble {ens_auc:.3f}")
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order,rotation=30,ha="right"); ax.set_ylim(0.45,0.9); ax.set_ylabel("Test AUC"); ax.set_title("GATE 0 classical comparators"); ax.legend(); save("FigS2_classical_comparators.png")

def figS3():
    ns=pd.read_csv(os.path.join(G1,"noise_grid_trainnoise_seeds.csv"))
    fig,ax=plt.subplots(figsize=(6,3.8))
    for j,(dp,gp) in enumerate(ns.groupby("depol")):
        xj=np.random.RandomState(j).normal(j,0.06,len(gp)); ax.scatter(xj,gp.test_auc,s=20,alpha=0.8,color=BLUE,edgecolor="k",lw=0.3); ax.hlines(gp.test_auc.median(),j-0.2,j+0.2,color="k",lw=1.3)
    ax.set_xticks(range(ns.depol.nunique())); ax.set_xticklabels([str(d) for d in sorted(ns.depol.unique())]); ax.axhline(0.5,ls=":",c="grey"); ax.set_xlabel("Depolarizing error"); ax.set_ylabel("Per-seed test AUC"); ax.set_title("Train-under-noise per-seed AUC (lines = median)"); save("FigS3_noise_perseed.png")

def figS4():
    q=pd.read_csv(os.path.join(G1,"qsvc_caseA_results.csv")); g=q.groupby("train_size"); sizes=sorted(q.train_size.unique())
    fig,ax=plt.subplots(figsize=(5.2,3.8))
    for j,s in enumerate(sizes):
        gg=g.get_group(s); xj=np.random.RandomState(j).normal(j,0.05,len(gg))
        ax.scatter(xj,gg.test_auc,s=24,alpha=0.85,color="#8172B3",edgecolor="k",lw=0.3,label="test" if j==0 else None); ax.hlines(gg.test_auc.median(),j-0.2,j+0.2,color="k",lw=1.3)
        ax.scatter(xj,gg.train_auc,s=20,alpha=0.6,marker="^",color="#CCB974",edgecolor="k",lw=0.3,label="train" if j==0 else None)
    ax.set_xticks(range(len(sizes))); ax.set_xticklabels([str(s) for s in sizes]); ax.axhline(0.5,ls=":",c="grey"); ax.set_ylim(0.35,1.05); ax.set_xlabel("QSVC training subset"); ax.set_ylabel("AUC"); ax.set_title("QSVC per-seed train vs test"); ax.legend(); save("FigS4_QSVC_perseed.png")

def figS5():   # across-split SD of VQC ensemble, computed from CSVs
    base,sp=_dim_vqc(); sd=[]
    for s in ["A4","A8"]:
        vals=[base.loc[s,"qnn_ens_auc"],sp[1].loc[s,"qnn_ens_auc"],sp[2].loc[s,"qnn_ens_auc"],sp[3].loc[s,"qnn_ens_auc"]]
        sd.append(float(np.std(vals,ddof=1)))
    fig,ax=plt.subplots(figsize=(4.6,3.6)); ax.bar(["A4","A8"],sd,color=[BLUE,"#55A868"])
    for i,v in enumerate(sd): ax.text(i,v+0.002,f"{v:.3f}",ha="center")
    ax.set_ylabel("Across-split s.d. of VQC ensemble AUC"); ax.set_title("VQC ensemble instability (4 splits)"); ax.set_ylim(0,max(sd)*1.25+0.01); save("FigS5_VQC_instability_SD.png")

def figS6():
    cld=pd.read_csv(os.path.join(CD,"classical_caseA_results.csv")); summ=json.load(open(os.path.join(CD,"gate0_full_summary.json")))
    rows=[("VQC ensemble",summ["ensemble_meanprob_auc"],summ["ensemble_ci"][0],summ["ensemble_ci"][1])]+[(r["model"],r["test_auc"],r["auc_ci_lo"],r["auc_ci_hi"]) for _,r in cld.iterrows()]
    rows.sort(key=lambda x:(x[0]=="Dummy",-x[1])); y=np.arange(len(rows))[::-1]
    fig,ax=plt.subplots(figsize=(5.6,3.8))
    for yi,(l,a,lo,hi) in zip(y,rows):
        c=BLUE if l=="VQC ensemble" else ("#999" if l=="Dummy" else RED); ax.plot([lo,hi],[yi,yi],color=c,lw=2); ax.plot(a,yi,"o",color=c,ms=6)
    ax.axvline(0.5,ls=":",c="k",alpha=0.6); ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlim(0.36,0.68); ax.set_xlabel("Test AUC [95% CI]"); ax.set_title("Case D: weak discrimination across all models"); save("FigS6_caseD_forest.png")

def figS7():
    rel=pd.read_csv(os.path.join(V86,"reliability_caseA_v2.csv")); dca=pd.read_csv(os.path.join(V86,"dca_caseA_v2.csv"))
    fig,ax=plt.subplots(1,2,figsize=(8.4,3.8)); ax[0].plot([0,1],[0,1],"k:",lw=1,label="ideal")
    col={"LR":RED,"ElasticNet":"#DD8452","VQC_Ensemble":BLUE}
    for m,g in rel.groupby("model"):
        g=g.dropna(subset=["pred_mean","obs_mean"]); ax[0].plot(g.pred_mean,g.obs_mean,"o-",ms=4,color=col.get(m,"grey"),label=m.replace("_"," "))
    ax[0].set_xlim(0,1); ax[0].set_ylim(0,1); ax[0].set_xlabel("Predicted probability"); ax[0].set_ylabel("Observed frequency"); ax[0].set_title("Calibration (Case A)"); ax[0].legend(fontsize=8)
    ax[1].plot(dca.threshold,dca.net_benefit_ElasticNet,"s-",color="#DD8452",label="ElasticNet"); ax[1].plot(dca.threshold,dca.net_benefit_LR,"^-",color=RED,label="LR"); ax[1].plot(dca.threshold,dca.net_benefit_VQC_Ensemble,"o-",color=BLUE,label="VQC ensemble")
    ax[1].plot(dca.threshold,dca.net_benefit_all,"--",color="grey",lw=1,label="treat all"); ax[1].axhline(0,color="k",lw=1,label="treat none")
    ax[1].set_xlabel("Threshold probability"); ax[1].set_ylabel("Net benefit"); ax[1].set_title("Decision curve (Case A)"); ax[1].legend(fontsize=8); ax[1].set_ylim(-0.35,0.12)
    plt.tight_layout(); save("FigS7_calibration_dca_caseA.png")

def figS8():
    b=pd.read_csv(os.path.join(V87,"kernel_bandwidth_scan.csv")); rbf=pd.read_csv(os.path.join(V87,"classical_rbf_tuned.csv"))
    fig,ax=plt.subplots(figsize=(5.4,3.8)); x=range(len(b))
    ax.plot(x,b.train_auc,"^-",color="#CCB974",label="QSVC train AUC"); ax.plot(x,b.test_auc,"o-",color="#8172B3",label="QSVC test AUC")
    ax.axhline(rbf.test_auc.iloc[0],ls="--",color=RED,label=f"tuned classical RBF ({rbf.test_auc.iloc[0]:.3f})"); ax.axhline(0.5,ls=":",c="grey")
    ax.set_xticks(list(x)); ax.set_xticklabels([str(g) for g in b.gamma]); ax.set_ylim(0.4,0.95); ax.set_xlabel("Feature-scaling factor gamma"); ax.set_ylabel("AUC"); ax.set_title("QSVC bandwidth scan (Case A)"); ax.legend(fontsize=8); save("FigS8_qsvc_bandwidth.png")

if __name__=="__main__":
    figs=[figure_1,figure_2,figure_3,figure_4,figS1,figS2,figS3,figS4,figS5,figS6,figS7,figS8]
    ok=0
    for fn in figs:
        try: fn(); print("OK  ",fn.__name__); ok+=1
        except Exception as e: print("FAIL",fn.__name__,"->",e)
    print(f"{ok}/{len(figs)} figures written to {OUT}")
