"""Summarize recorded GF-RC-LightConv predictions and draw the two S6 panels."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                            f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score)

SPECIES = dict(zip([f"GR0007000{i}" for i in range(1, 6)],
                   ["P. pastoris","S. cerevisiae","C. glabrata","S. pombe","K. lactis"]))
SPLITS = ["train", "dev", "test"]
COLORS = ["#456880", "#DBBD7F", "#277866"]
METHODS = ["Original stratified", "Chromosome holdout"]

def save_panel(fig, output, panel):
    folder = output / panel
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(folder/f"{panel}.{ext}", dpi=400, facecolor="white", bbox_inches="tight", pad_inches=.15)
    plt.close(fig)

def plot_split(chrom, output):
    fig, ax = plt.subplots(figsize=(7.15, 3.5))
    for idx,(species, name) in enumerate(SPECIES.items()):
        sub = chrom[chrom.species==species]
        cumulative = 0
        total = sub.positive.sum()+sub.negative.sum()
        for part,color in zip(SPLITS,COLORS):
            rows = sub[sub.split==part]
            n = rows.positive.sum()+rows.negative.sum()
            width = n/total
            ax.barh(idx,width,left=cumulative,height=.71,color=color,edgecolor="white",linewidth=1.2)
            ax.text(cumulative+width/2,idx,f"{n}\n({len(rows)} chr)",ha="center",va="center",
                    fontsize=8, color="#292C2E" if part=="dev" else "white")
            cumulative += width
    ax.set_yticks(range(5),SPECIES.values(),fontstyle="italic")
    ax.invert_yaxis()
    ax.set_xticks([0,.25,.5,.75,1],["0","25","50","75","100"])
    ax.set_xlabel("Windows within species (%)")
    ax.set_xlim(0,1)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
    fig.suptitle("a   Chromosome-disjoint partitions",x=.02,ha="left",fontweight="bold")
    handles=[Line2D([],[],color=c,lw=7,label=s) for c,s in zip(COLORS,["Training","Validation","Test"])]
    fig.legend(handles=handles,ncol=3,loc="upper left",bbox_to_anchor=(.18,.92),frameon=False)
    fig.subplots_adjust(left=.19,right=.99,top=.77,bottom=.17)
    save_panel(fig,output,"S6a")

def summarize(pred, method):
    if not np.isfinite(pred.y_prob).all() or not pred.y_prob.between(0,1).all():
        raise ValueError("Invalid probability")
    if pred.threshold.nunique()!=1 or not (pred.y_pred==(pred.y_prob>=pred.threshold)).all():
        raise ValueError("Invalid threshold or predicted class")
    results=[]
    for sp in [*SPECIES, "Pooled"]:
        sub=pred if sp=="Pooled" else pred[pred.species==sp]
        y,p,h=sub.y_true,sub.y_prob,sub.y_pred
        tn,fp,fn,tp=confusion_matrix(y,h,labels=[0,1]).ravel()
        results.append(dict(design=method,species=SPECIES.get(sp,sp),n=len(y),positive=int(y.sum()),
                            negative=int(len(y)-y.sum()),threshold=sub.threshold.iloc[0],
                            auc=roc_auc_score(y,p),ap=average_precision_score(y,p),
                            mcc=matthews_corrcoef(y,h),f1=f1_score(y,h),accuracy=accuracy_score(y,h),
                            precision=precision_score(y,h,zero_division=0),recall=recall_score(y,h),
                            specificity=tn/(tn+fp),tp=tp,fp=fp,tn=tn,fn=fn))
    return results

def plot_scores(metrics, output):
    fig, axes=plt.subplots(1,2,figsize=(7.2,3.65),sharey=True)
    for ax,field,name in zip(axes,["auc","ap"],["ROC-AUC","Average precision"]):
        for j,(design,color,marker) in enumerate(zip(METHODS,["#677D90","#167765"],["o","D"])):
            data=metrics[(metrics.design==design)&(metrics.species!="Pooled")].set_index("species").loc[list(SPECIES.values())]
            ax.scatter(data[field],np.arange(5)+(j-.5)*.22,s=42,marker=marker,color=color,label=design,zorder=3)
        left = min(.5, np.floor(10*metrics[field].min())/10)
        ax.set_xlim(max(0,left-.02),1.02)
        ax.set_xticks(np.arange(left,1.01,.1))
        ax.set_xlabel(name)
        ax.grid(axis="x",color="#DDE2E5",linewidth=.7)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
    axes[0].set_yticks(range(5),list(SPECIES.values()),fontstyle="italic")
    axes[0].set_ylim(4.55,-.55)
    fig.suptitle("b   Internal test performance by species",x=.02,ha="left",fontweight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,loc="upper left",bbox_to_anchor=(.18,.91),frameon=False)
    fig.subplots_adjust(left=.19,right=.98,top=.75,bottom=.18,wspace=.18)
    save_panel(fig,output,"S6b")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    p.add_argument("figures",type=Path)
    p.add_argument("--original-predictions",type=Path)
    p.add_argument("--new-predictions",type=Path)
    args=p.parse_args()
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42})
    plot_split(pd.read_csv(args.results/"chromosomes.csv"),args.figures)
    if args.new_predictions is None and args.original_predictions is None:
        return
    if not args.new_predictions or not args.original_predictions:
        p.error("Both prediction files are required for S6b.")
    manifest=pd.read_csv(args.results/"manifest.csv")
    metrics=[]
    for method,path in zip(METHODS,[args.original_predictions,args.new_predictions]):
        pred=pd.read_csv(path)
        if method==METHODS[1]:
            expected=manifest[manifest.split=="test"].reset_index(drop=True)
            if not (np.array_equal(expected.label,pred.y_true) and np.array_equal(expected.species,pred.species)):
                raise ValueError("Test prediction order differs from frozen split manifest.")
            expected.assign(y_prob=pred.y_prob,y_pred=pred.y_pred,threshold=pred.threshold).to_csv(
                args.results/"test_windows_scored.csv",index=False)
        metrics.extend(summarize(pred,method))
    scores=pd.DataFrame(metrics)
    scores.to_csv(args.results/"test_metrics.csv",index=False)
    plot_scores(scores,args.figures)

if __name__=="__main__":
    main()
