"""Check published estimates from anonymous scores without genome FASTAs."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
from matched_benchmark import NAMES, SEED, N_BOOT, metrics

def main(folder):
    scores=pd.read_csv(folder/'paired_predictions.csv',float_precision='round_trip')
    grid=pd.read_csv(folder/'validation_grid.csv',float_precision='round_trip')
    frame=pd.read_csv(folder/'S16a.csv')
    cfg=pd.read_csv(folder/'S16b.csv')
    screening=pd.read_csv(folder/'S16c.csv')
    assert len(frame)==len(cfg)==11 and len(grid)==1210
    assert len(screening)==8 and screening.query("test_group=='positive'").shared_50bp.sum()==223
    def pick(t,r):return t[(t.species==r.species)&(t.comparison==r.comparison)]
    for row in frame.itertuples():
        z=pick(scores,row)
        assert np.array_equal(z.manifest_test_ordinal.values,np.arange(len(z))+1)
        assert z.label.sum()==row.n_pos and len(z)-z.label.sum()==row.n_neg
        assert z.cluster.nunique()==row.loci
        rng=np.random.default_rng(SEED+NAMES.index(row.species)+1)
        mul=rng.multinomial(row.loci,[1/row.loci]*row.loci,size=N_BOOT)
        wt=np.vstack((np.ones(row.loci),mul))[:,z.cluster.values-1]
        if row.species == 'P. pastoris' and row.comparison == 'Dao 300-bp sensitivity':
            span = np.ptp(z.svm_margin.values)
            rounded = np.round(z.svm_margin.values, 12)
            assert len(z) == 124 and 0 < span < 2e-15 and np.unique(rounded).size == 1
            rounded_auc = metrics(z.label.values, rounded, wt)[0][0]
            assert np.isclose(rounded_auc, 0.5)
            print(f"Precision warning: P. pastoris, 300-bp Dao sensitivity, "
                  f"margin span {span:.3g}, ROC-AUC at 12 decimals {rounded_auc:.3f}.")
        f=metrics(z.label.values,z.fungiori_prob.values,wt)
        b=metrics(z.label.values,z.svm_margin.values,wt)
        for name,full,base in zip(['auc','ap'],f,b):
            expected=[full[0],base[0],full[0]-base[0],*np.quantile((full-base)[1:],[.025,.975])]
            actual=[getattr(row,k) for k in ['fungi_'+name,'svm_'+name,'delta_'+name,name+'_low',name+'_high']]
            assert np.allclose(expected,actual,rtol=0,atol=1e-12)
        best=pick(grid,row).sort_values(['validation_auc','C','gamma'],ascending=[False,True,True]).iloc[0]
        chosen=pick(cfg,row).iloc[0]
        assert len(pick(grid,row))==110
        for key in ['C','gamma','validation_auc']:
            assert np.isclose(best[key],chosen[key])
    x=scores[scores.comparison=='Composition SVM']
    assert len(x)==677 and x.label.sum()==339
    print('Verified 677 windows, 11 paired comparisons, 22 confidence intervals and 1,210 grid entries.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path,nargs='?',default=Path('results'))
    main(parser.parse_args().folder)
