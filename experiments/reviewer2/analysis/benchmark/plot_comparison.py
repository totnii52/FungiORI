"""Render one S9c panel with full-window paired ROC-AUC contrasts."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib import font_manager
import pandas as pd
import numpy as np

def plot(csv,output):
    frame=pd.read_csv(csv)
    species=['P. pastoris','S. cerevisiae','C. glabrata','S. pombe','K. lactis']
    plt.rcParams.update({'font.family':'Arial' if 'Arial' in {f.name for f in font_manager.fontManager.ttflist}
                         else 'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.labelsize':10.5})
    fig,ax=plt.subplots(figsize=(6.0,3.45),layout='constrained')
    ax.set_axisbelow(True)
    ax.axvline(0,color='#90969B',ls='--',lw=1.05,zorder=1)
    for i in (1,3):ax.axhspan(i-.5,i+.5,color='#F5F7F9',zorder=0)
    for label,display,marker,color,delta in [
        ('Composition SVM','Composition SVM','o','#24577A',.16),
        ('Dao refit','iORI-Euk adaptation','D','#C56A2B',-.16)]:
        subset=frame[frame.comparison==label]
        for j,r in enumerate(subset.itertuples()):
            y=species.index(r.species)+(delta if r.species not in species[1:3] else 0)
            x=r.delta_auc
            ax.errorbar(x,y,xerr=[[x-r.auc_low],[r.auc_high-x]],fmt=marker,label=display if not j else None,
                        markersize=5.2,markeredgewidth=1.0,lw=1.45,capsize=2.6,color=color,zorder=3)
    ax.set(xlim=(-.112,.305),ylim=(4.53,-.55))
    ax.set_yticks(np.arange(5),species,fontstyle='italic')
    ax.set_xticks([-.1,0,.1,.2,.3])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda a,_:'0' if a==0 else f'{a:+.1f}'.replace('-','−')))
    ax.set_xlabel('Δ ROC-AUC (FungiORI minus comparator)',labelpad=5)
    ax.tick_params(axis='y',length=0,pad=7)
    ax.spines[['top','right','left']].set_visible(False)
    ax.spines['bottom'].set_color('#6B747B')
    ax.legend(loc='lower center',bbox_to_anchor=(.48,1.00),ncols=2,frameon=False,handlelength=1.9,
              fontsize=9.6,borderaxespad=.12,columnspacing=1.3,handletextpad=.4)
    output.mkdir(exist_ok=True,parents=True)
    for ext in ('pdf','png'):
        fig.savefig(output/f'S9c.{ext}',dpi=400,facecolor='white')
    plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    plot(args.csv,args.output)
