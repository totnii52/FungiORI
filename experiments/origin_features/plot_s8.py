"""Render each Figure S8 panel independently from the archived estimates."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    features = pd.read_csv(args.results / "feature_models.csv").query(
        "cohort == 'chromosome_test' and metric == 'joint_minus_gc'")
    heads = pd.read_csv(args.results / "head_effects.csv")
    species = ["P. pastoris", "S. cerevisiae", "C. glabrata", "S. pombe", "K. lactis"]
    plt.rcParams.update({"font.family":"Arial", "font.size":10, "pdf.fonttype":42})
    for panel, frame, cols, label in [
        ("S8a", features, ["auc","ci_low","ci_high"], "Δ ROC-AUC (GC + features minus GC)"),
        ("S8b", heads, ["delta_auc","delta_auc_low","delta_auc_high"], "Δ ROC-AUC (species-specific minus shared head)")]:
        ordered = frame.set_index("species").loc[[f"GR0007000{i}" for i in range(1,6)]]
        v, low, high = ordered[cols].to_numpy().T
        fig, ax = plt.subplots(figsize=(5.6,3.15), layout="constrained")
        ax.axvline(0,color="#8A9096",linewidth=1,linestyle="--")
        ax.errorbar(v,np.arange(5),xerr=[v-low,high-v],fmt="o",capsize=3,color="#24577A",lw=1.5)
        ax.set_yticks(range(5),species,fontstyle="italic")
        ax.set_ylim(4.65,-.65)
        ax.set_xlabel(label)
        ax.spines[["right","top"]].set_visible(False)
        folder=args.output / panel
        folder.mkdir(exist_ok=True,parents=True)
        for ext in ["pdf","png"]:
            fig.savefig(folder/f"{panel}.{ext}",dpi=350)
        plt.close(fig)

if __name__ == "__main__":
    main()
