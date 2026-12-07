"""Generate each S7 panel in its own directory from the released CSVs."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SPECIES=["pooled","P. pastoris","S. cerevisiae","C. glabrata","S. pombe","K. lactis"]
COLORS=["#295c89","#be6937","#468363","#825c90","#67737b"]

def save(fig,out,label):
    folder=out/label
    folder.mkdir(parents=True,exist_ok=True)
    for ext in ("png","pdf"):
        fig.savefig(folder/(label+"."+ext),dpi=300,bbox_inches="tight",pad_inches=.14)
    plt.close(fig)

def plot(results,out):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False})
    pooled=pd.read_csv(results/"metrics_by_seed.csv").query("species=='pooled'")
    fig,ax=plt.subplots(figsize=(5.3,3.7))
    for (seed,g),color in zip(pooled.groupby("seed"),COLORS):
        yy=g.set_index("model").loc[["simple","global","full"],"auc"]
        ax.plot(range(3),yy,"o-",color=color,label=str(seed),lw=1.3)
    ax.set_xticks(range(3),["Simple DNABERT-2","Global only","FungiORI"])
    ax.set_ylabel("Pooled test ROC-AUC")
    ax.legend(title="Training seed",ncol=5,fontsize=8,loc="upper center",bbox_to_anchor=(.5,1.24),frameon=False)
    save(fig,out,"S7a")
    df=pd.read_csv(results/"paired_differences.csv").query("comparison=='full_minus_global'")
    for panel,var,unit in [("S7b","auc","Change in ROC-AUC"),("S7c","recall_pp","Change in recall (percentage points)")]:
        fig,ax=plt.subplots(figsize=(5.6,3.9))
        ax.axvline(0,color="#989898",ls="--",lw=1)
        for j,sp in enumerate(SPECIES):
            g=df[df.species==sp].sort_values("seed")
            for k,r in enumerate(g.itertuples()):
                ax.scatter(getattr(r,var),j+(k-2)*.095,s=24,color=COLORS[k],label=str(r.seed) if j==0 else None)
            ax.scatter(g[var].mean(),j,s=35,color="black",marker="D",label="Mean" if j==0 else None)
        ax.set_yticks(range(len(SPECIES)),["Pooled",*SPECIES[1:]]);ax.invert_yaxis()
        ax.set_xlabel(unit+"\n(FungiORI minus global only)")
        ax.legend(ncol=6,fontsize=8,loc="upper center",bbox_to_anchor=(.5,1.14),frameon=False)
        save(fig,out,panel)
    fig,ax=plt.subplots(figsize=(5.4,2.6))
    ax.axvline(0,color="#989898",ls="--",lw=1)
    for j,stem in enumerate(("public_SC","paper_SC","paper_SP")):
        g=pd.read_csv(results/"external"/(stem+"_comparison.csv"))
        r=g.query("model=='FungiORI_minus_yORIpred' and metric=='roc_auc'").iloc[0]
        ax.errorbar(r.estimate,j,xerr=[[r.estimate-r.ci_low],[r.ci_high-r.estimate]],fmt="o",color=COLORS[0],capsize=4)
    ax.set_yticks(range(3),["Published • S. cerevisiae","Study • S. cerevisiae","Study • S. pombe"])
    ax.invert_yaxis(); ax.set_ylim(2.4,-.4)
    ax.set_xlabel("ROC-AUC difference (FungiORI minus yORIpred)\nPaired 95% bootstrap interval")
    save(fig,out,"S7d")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();plot(a.results,a.output)
