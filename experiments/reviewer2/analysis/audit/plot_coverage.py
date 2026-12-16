"""Draw Supplementary Figure S8d from per-annotation coverage and summary tables."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))


def plot(folder, out):
    summary = read_csv(folder/'S12e_window_coverage.csv')
    detail = read_csv(folder/'source_coverage.csv')
    font = 'Arial' if 'Arial' in {x.name for x in font_manager.fontManager.ttflist} else 'DejaVu Sans'
    dark, blue, green = '#243443', '#24577A', '#248578'
    plt.rcParams.update({'font.family':font, 'font.size':10,'pdf.fonttype':42,
                         'axes.labelcolor':dark, 'text.color':dark,
                         'xtick.color':dark,'ytick.color':dark,'axes.edgecolor':dark})
    fig, ax = plt.subplots(figsize=(5.9, 3.6))
    fig.subplots_adjust(left=.195, right=.716, top=.835, bottom=.17)
    species = [row['species'] for row in summary]
    rng = np.random.default_rng(1104)
    for i, row in enumerate(summary):
        group = [d for d in detail if d['species']==row['species']]
        x = np.array([float(d['coverage_pct']) for d in group])
        n = len(x)
        long = int(row['source_longer_n'])
        assert n==int(row['retained_positive_n']) and round(float(np.median(x)), 5)==float(row['median_covered_pct'])
        ax.scatter(x, i+rng.uniform(-.235,.235,n), s=7, color=green, alpha=.27, linewidths=0,zorder=2)
        lo, mid, hi = np.percentile(x, [25, 50, 75])
        ax.plot([lo, hi], [i,i], color=blue, lw=2.5, solid_capstyle='round', zorder=3)
        ax.scatter([mid], [i], s=45, facecolor=blue, edgecolor='white', linewidth=.8, zorder=4)
        ax.text(1.476, i, f'{long}/{n} ({100*long/n:.1f}%)',
                transform=ax.get_yaxis_transform(), ha='right',va='center', fontsize=9.5)
    ax.set_xlim(0,104)
    ax.set_xticks([0,20,40,60,80,100])
    ax.set_ylim(len(summary)-.47,-.53)
    ax.set_yticks(np.arange(len(species)),species,fontstyle='italic')
    ax.grid(axis='x', lw=.65,color='#DCE3EA',zorder=0)
    ax.tick_params(axis='y', length=0, pad=6)
    ax.set_xlabel('Annotated interval covered by input (%)')
    ax.spines[['top','right','left']].set_visible(False)
    ax.text(1.476,1.055,'Source longer than input', ha='right',va='bottom',
            transform=ax.transAxes, weight='bold',fontsize=9)
    ax.legend(handles=[Line2D([0],[0],marker='o',lw=0,ms=5,alpha=.65,color=green,label='One ORI'),
                       Line2D([0],[0],lw=2.5,color=blue,marker='o',ms=6,mec='white',label='Median and IQR')],
              frameon=False, ncol=2, loc='lower left', bbox_to_anchor=(0,1.035), fontsize=9.5,
              columnspacing=1.3,handlelength=1.7,handletextpad=.5,borderpad=0)
    out.mkdir(exist_ok=True,parents=True)
    for ext in ('pdf','png'):
        fig.savefig(out/f'S8d.{ext}',dpi=400)
    plt.close(fig)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    plot(args.results,args.output)
