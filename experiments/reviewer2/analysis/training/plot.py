"""Panels S9a, S9b, S9d. Use completed run summaries only."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator,FuncFormatter
import numpy as np
import pandas as pd
from report import SPECIES,MODELS
BASE=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'Arial' if 'Arial' in {f.name for f in font_manager.fontManager.ttflist} else 'DejaVu Sans',
     'font.size':10,'axes.labelsize':10.5,'pdf.fonttype':42,'ps.fonttype':42,'axes.edgecolor':'#67727A',
     'axes.labelcolor':'#253543','xtick.color':'#253543','ytick.color':'#253543'})
BLUE='#24577A';ORANGE='#C56A2B';TEAL='#198375';GREY='#8797A2'
ORDER=['Pooled',*SPECIES.values()]
def horizontal(ax,items):
    ax.set_yticks(range(len(items)),items)
    for i,word in enumerate(ax.get_yticklabels()):
        if i:word.set_fontstyle('italic')
        else:word.set_fontweight('bold')
    for i in (1,3,5):ax.axhspan(i-.5,i+.5,color='#F5F7F9',zorder=0)
    ax.spines[['left','top','right']].set_visible(False)
    ax.set_ylim(len(items)-.5,-.5)
    ax.tick_params(axis='y',length=0,pad=6)
def save(fig,out,key):
    d=out/'S9'/key;d.mkdir(parents=True,exist_ok=True)
    for fmt in ('pdf','png'):
        fig.savefig(d/(key+'.'+fmt),dpi=400,facecolor='white')
    plt.close(fig)
def plot(src,out):
    runs=pd.read_csv(src/'S15c_runs.csv')
    assert len(runs)==180 and runs.groupby(['model','species']).seed.nunique().eq(5).all()
    fig,ax=plt.subplots(figsize=(6.1,3.75),layout='constrained')
    horizontal(ax,['Simple DNABERT-2','Shared head','Species heads','RC convolution','Fixed fusion','FungiORI'])
    for t in ax.get_yticklabels():
        t.set_fontstyle('normal')
        t.set_fontweight('bold' if t.get_text()=='FungiORI' else 'normal')
    for i,m in enumerate(MODELS):
        p=runs[(runs.model==m)&(runs.species=='Pooled')].sort_values('seed').auc.to_numpy()
        ax.scatter(p,i+np.linspace(-.205,.205,5),s=22,facecolors='white',edgecolors=BLUE,zorder=3,linewidths=1)
        ax.errorbar(p.mean(),i,xerr=p.std(ddof=1),fmt='D',ms=5,lw=1.55,capsize=3,color=ORANGE,zorder=4)
    ax.axvline(.5,ls='--',lw=1,color=GREY,zorder=1)
    ax.set_xlabel('Pooled test ROC-AUC')
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7,steps=[1,2,5,10]))
    ax.legend(handles=[Line2D([],[],marker='o',markerfacecolor='white',markeredgecolor=BLUE,ls='',label='Training seed'),
               Line2D([],[],marker='D',markersize=5,lw=1.45,color=ORANGE,label='Mean ± SD')],
               loc='lower center',bbox_to_anchor=(.5,1),frameon=False,ncol=2)
    save(fig,out,'S9a')
    paired=pd.read_csv(src/'paired_seeds.csv')
    fig,axes=plt.subplots(1,2,figsize=(7.65,3.95),layout='constrained')
    for ax,key,color,txt in [(axes[0],'global - shared',BLUE,'Species heads − shared head'),
                             (axes[1],'full - fixed',ORANGE,'Learned − fixed fusion')]:
        horizontal(ax,ORDER)
        if ax is axes[1]:ax.tick_params(labelleft=False)
        ax.set_title(txt,color=color,fontsize=10.5,pad=9,fontweight='bold')
        ax.axvline(0,ls='--',lw=1,color=GREY,zorder=1)
        for i,sp in enumerate(ORDER):
            g=paired[(paired.species==sp)&(paired.contrast==key)].sort_values('seed')
            assert len(g)==5
            ax.scatter(g.auc,i+np.linspace(-.23,.23,5),s=20,facecolors='none',edgecolors=color,alpha=.85,zorder=2)
            ax.plot(g.auc.mean(),i,'D',ms=6.5,color=color,markeredgewidth=.5,markeredgecolor='white',zorder=4)
        ax.set_xticks([-.45,-.30,-.15,0] if ax is axes[0] else [-.03,0,.03,.06])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:'0' if abs(v)<1e-8 else f'{v:+.2f}'.replace('-','−')))
        ax.tick_params(axis='x',labelsize=9)
    fig.supxlabel('Paired change in test ROC-AUC',fontsize=10.5)
    save(fig,out,'S9b')
    sensitivity(src,out)
def sensitivity(src,out):
    z=pd.read_csv(src/'S15e_exclusion_differences.csv')
    assert len(z)==6
    fig,ax=plt.subplots(figsize=(6.1,3.85),layout='constrained')
    horizontal(ax,ORDER)
    tick=[]
    ax.axvline(0,ls='--',lw=1,color=GREY,zorder=1)
    for i,sp in enumerate(ORDER):
        rr=z[z.species==sp].iloc[0]
        tick.append(str(rr.windows))
        x=rr.auc_change
        ax.errorbar(x,i,xerr=[[x-rr.auc_lo],[rr.auc_hi-x]],lw=1.6,capsize=3,fmt='D' if i==0 else 'o',
                    markersize=6,color=BLUE if i==0 else TEAL,zorder=3)
    ax.set_xlabel('Δ ROC-AUC (exclusion refit minus original fit)')
    ax.set_xlim(-.08,.114)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:'0' if abs(v)<1e-8 else f'{v:+.2f}'.replace('-','−')))
    ax.set_title('Matched chromosome-test windows, 95% locus-bootstrap intervals',fontsize=10,pad=10)
    ax.text(1.035,1.018,'n',transform=ax.transAxes,ha='center',va='bottom',fontweight='bold')
    for i,n in enumerate(tick):ax.text(1.035,i,n,transform=ax.get_yaxis_transform(),ha='center',va='center')
    save(fig,out,'S9d')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=BASE/'results')
    p.add_argument('--output',type=Path,default=BASE.parents[1])
    a=p.parse_args();plot(a.input,a.output)
