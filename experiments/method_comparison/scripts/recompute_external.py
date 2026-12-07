"""Pair the two frozen predictors and bootstrap the same genomic loci for both."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef, recall_score, roc_auc_score

from pathlib import Path
HERE = Path(__file__).resolve().parents[1] / 'results' / 'external'


def scores(df, model):
    y = df.label
    p = df[model + "_prob"]
    calls = df[model + "_call"]
    return np.array([roc_auc_score(y, p), average_precision_score(y, p),
                     matthews_corrcoef(y, calls), recall_score(y, calls)])


def compare(df, stem):
    df = df.sort_values(["chrom","start","end"]).reset_index(drop=True)
    df["locus"] = (df.chrom.ne(df.chrom.shift()) |
                   df.start.ge(df.groupby("chrom").end.cummax().shift())).cumsum()
    assert df.groupby("locus").label.nunique().max() == 1

    positives, negatives = [], []
    for _, group in df.groupby("locus"):
        (positives if group.label.iloc[0] else negatives).append(group.index.to_numpy())
    rng = np.random.default_rng(2026)
    def paired(sub):
        first, second = scores(sub,"fungiori"), scores(sub,"yoripred")
        return np.array([first, second, first-second])
    point = paired(df)
    draws = []
    for _ in range(2000):
        idx = np.concatenate([g[i] for g in (positives, negatives)
                              for i in rng.integers(len(g),size=len(g))])
        draws.append(paired(df.iloc[idx]))
    low, high = np.quantile(draws,[.025,.975],axis=0)
    rows = []
    for i, name in enumerate(("FungiORI","yORIpred","FungiORI_minus_yORIpred")):
        for j, metric in enumerate(("roc_auc","average_precision","mcc","recall")):
            rows.append(dict(model=name,metric=metric,estimate=point[i,j],ci_low=low[i,j],
                             ci_high=high[i,j],n=len(df),positives=int(df.label.sum()),
                             loci=df.locus.nunique(),bootstrap=2000))
    result = pd.DataFrame(rows)
    result.to_csv(HERE / (stem+"_comparison.csv"),index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    for stem in ('public_SC','paper_SC','paper_SP'):
        compare(pd.read_csv(HERE / (stem+'_paired_predictions.csv')),stem)
