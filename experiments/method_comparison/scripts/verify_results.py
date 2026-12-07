"""Recompute archived internal test metrics and paired effects from aligned predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef, recall_score, roc_auc_score

ROOT=Path(__file__).resolve().parents[1]
SPECIES=dict(zip([f"GR0007000{i}" for i in range(1,6)],
                 ["P. pastoris","S. cerevisiae","C. glabrata","S. pombe","K. lactis"]))

def main():
    results=ROOT/"results"
    pred=pd.read_csv(results/"window_predictions.csv",float_precision="round_trip")
    manifest=pd.read_csv(ROOT/"data/split_manifest.csv")
    summary=pd.read_csv(results/"metrics_by_seed.csv").set_index(["model","seed","species"])
    assert len(summary)==90
    for (model,seed,split),g in pred.groupby(["model","seed","split"]):
        ids=["species","row_in_species_split","sample_id"]
        inputs=manifest[manifest.split==split]
        match=g.merge(inputs,on=ids,validate="one_to_one")
        assert len(match)==len(g)==len(inputs)
        assert (match.y_true==match.label).all()
        assert np.array_equal(g.y_pred,g.y_prob>=g.threshold)
        if split!="test":continue
        for sp,rows in [("pooled",g),*g.groupby("species")]:
            v=summary.loc[(model,seed,SPECIES.get(sp,sp))]
            calc=[roc_auc_score(rows.y_true,rows.y_prob),average_precision_score(rows.y_true,rows.y_prob),
                  matthews_corrcoef(rows.y_true,rows.y_pred),recall_score(rows.y_true,rows.y_pred)]
            np.testing.assert_allclose(calc,v[["auc","auprc","mcc","recall"]],atol=1e-10)
    differences=pd.read_csv(results/"paired_differences.csv")
    expected=pd.read_csv(results/"paired_summary.csv").set_index(["comparison","species"])
    for (comp,sp),g in differences.groupby(["comparison","species"]):
        ref=comp.split("_minus_")[1]
        for row in g.itertuples():
            delta=summary.loc[("full",row.seed,sp)]-summary.loc[(ref,row.seed,sp)]
            np.testing.assert_allclose([delta.auc,100*delta.recall],[row.auc,row.recall_pp],atol=1e-10)
        r=expected.loc[(comp,sp)]
        assert len(g)==r.n_paired_seeds==5
        assert ((g.auc>0)&(g.recall_pp<0)).sum()==r.n_auc_up_recall_down
        for key in ("auc","auprc","mcc","recall_pp"):
            np.testing.assert_allclose([g[key].mean(),g[key].std()],[r[key+"_mean"],r[key+"_std"]],atol=1e-10)
    print(f"Verified {len(summary)} internal results and {len(differences)} paired contrasts.")

if __name__=="__main__": main()
