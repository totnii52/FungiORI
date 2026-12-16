"""Recompute the original-test ablations and the chromosome sensitivity comparison from stored scores."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef, recall_score

HERE=Path(__file__).resolve().parent
SPECIES={'GR0007000'+str(i+1):s for i,s in enumerate(
    ['P. pastoris','S. cerevisiae','C. glabrata','S. pombe','K. lactis'])}
MODELS=['simple','shared','global','ungated','fixed','full']
PAIRS=[('global','shared'),('full','fixed'),('full','ungated'),('full','global'),('full','simple')]
MET=['auc','ap','mcc','recall']
def score(df):
    y,p,b=df.y_true,df.y_prob,df.y_pred
    return dict(auc=roc_auc_score(y,p),ap=average_precision_score(y,p),
                mcc=matthews_corrcoef(y,b),recall=recall_score(y,b))
def get_rows(df,model,seed,epoch,val,source):
    out=[]
    for sid,sp in [('all','Pooled')]+list(SPECIES.items()):
        d=df if sid=='all' else df[df.species==sid]
        out.append(dict(species=sp,model=model,seed=seed,source=source,n=len(d),positive=int(d.y_true.sum()),
                        epoch=int(epoch),val_auc=val,threshold=d.threshold.iloc[0],**score(d)))
    return out
def verify(val,test,history,epoch,thresh,val_auc):
    assert np.isclose(roc_auc_score(val.y_true,val.y_prob),val_auc,atol=1e-7)
    assert history.loc[history.val_auc.idxmax(),'epoch']==epoch
    for df in (val,test):
        assert df.y_prob.between(0,1).all() and np.allclose(df.threshold,thresh)
        assert np.array_equal(df.y_pred,(df.y_prob>=thresh).astype(int))
    # Same 181-point MCC grid as the training scripts. Evaluate in double precision.
    grid=np.linspace(.05,.95,181)
    pred=val.y_prob.to_numpy()[:,None]>=grid
    y=val.y_true.to_numpy()[:,None].astype(bool)
    tp=(pred&y).sum(0).astype(float);fp=(pred&~y).sum(0)
    fn=y.sum()-tp;tn=(~y).sum()-fp
    denom=np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    mcc=np.divide(tp*tn-fp*fn,denom,out=np.zeros_like(denom),where=denom>0)
    assert np.isclose(mcc.max(),mcc[np.argmin(abs(grid-thresh))],atol=1e-7)
def attach(frame,ref):
    frame=frame.sort_values('species',kind='stable').reset_index(drop=True).copy()
    ref=ref.sort_values('species',kind='stable').reset_index(drop=True)
    assert len(frame)==len(ref)
    assert frame.species.equals(ref.species) and np.array_equal(frame.y_true,ref.label)
    if 'sample_id' in frame:assert frame.sample_id.equals(ref.sample_id)
    frame['sample_id']=ref.sample_id
    return frame
def sensitivity_intervals(data):
    """Paired whole-locus draws within species on the same 641 test windows."""
    sys.path.insert(0,str(HERE.parent/'benchmark'))
    from matched_benchmark import groups,metrics
    rng=np.random.default_rng(20261216)
    sets=[];weights=[];counts=[]
    for sid in SPECIES:
        d=data[data.species==sid].reset_index(drop=True)
        group=groups(d.rename(columns={'sample_id':'origin_id'}))
        n=int(group.max()+1)
        block=rng.multinomial(n,np.repeat(1/n,n),size=2000)
        wt=np.vstack([np.ones(len(d)),block[:,group]])
        sets.append(d);weights.append(wt);counts.append(n)
    sets.insert(0,pd.concat(sets));weights.insert(0,np.hstack(weights));counts.insert(0,sum(counts))
    records=[]
    for d,w,n,sp in zip(sets,weights,counts,['Pooled',*SPECIES.values()]):
        y=d.y_true.to_numpy()
        def evaluate(model):
            p=d['y_prob_'+model].to_numpy()
            pred=d['y_pred_'+model].to_numpy()
            auc,ap=metrics(y,p,w)
            recall=(w*(y*pred)).sum(1)/(w*y).sum(1)
            return np.array([auc,ap,recall])
        differences=evaluate('refit')-evaluate('frozen')
        record=dict(species=sp,windows=len(d),loci=n)
        for metric,samples in zip(['auc','ap','recall'],differences):
            record[metric+'_change']=samples[0]
            record[metric+'_lo'],record[metric+'_hi']=np.quantile(samples[1:],[.025,.975])
        records.append(record)
    return pd.DataFrame(records)
def run(a):
    base=a.repo/'experiments/method_comparison'
    ch=a.repo/'results/chromosome_holdout'
    ref=pd.read_csv(base/'data/split_manifest.csv').sort_values(['species','row_in_species_split'])
    prior=base/'results'
    stored=pd.read_csv(prior/'window_predictions.csv')
    choices=pd.read_csv(prior/'validation_selection.csv')
    history=pd.read_csv(prior/'training_history.csv')
    out=a.output;out.mkdir(exist_ok=True,parents=True)
    def write(data,name):data.to_csv(out/(name+'.csv'),index=False,float_format='%.12g')
    rows=[]; aligned=[]
    earlier=a.repo/'experiments/origin_features/results'
    head=pd.read_csv(earlier/'original_head_scores.csv')
    def read(path):
        m=json.loads((path/'final_metrics.json').read_text())
        v,t=[pd.read_csv(path/('predictions_'+k+'.csv')) for k in ['val','test']]
        h=pd.read_csv(path/'training_history.csv')
        verify(v,t,h,m['best_epoch'],m['best_threshold'],m['val']['auc'])
        for k,value in score(t).items():
            assert abs(value-m['test']['auprc' if k=='ap' else k])<1e-6
        return v,t,h,m
    for model in MODELS:
        for seed in range(42,47):
            if model in ['full','global','simple']:
                def subset(df):return df[(df.model==model)&(df.seed==seed)]
                data=subset(stored)
                t,v=[data[data.split==s].sort_values(['species','row_in_species_split']) for s in ['test','val']]
                c=subset(choices).iloc[0]
                epoch,va=c.best_epoch,c.validation_auc
                verify(v,t,subset(history),epoch,c.threshold,va)
                source='S10'
            else:
                path=a.runs/model/str(seed)
                if not (path/'COMPLETE').is_file() and a.partial:continue
                v,t,h,m=read(path)
                assert m['seed']==seed
                if model=='fixed':assert np.allclose(h.gate_mean,0.5) and m['gate_type']=='constant_0.5'
                epoch,va=m['best_epoch'],m['val']['auc']
                source=(path/'COMPLETE').read_text().strip()
            for d,s in [(v,'val'),(t,'test')]:
                z=attach(d,ref[ref.split==s])
                if s=='test' and seed==42 and model in ('global','shared'):
                    check=z.merge(head.rename(columns={'deori_id':'species','label':'y_true'}),
                                  on=['species','sample_id','y_true'],validate='one_to_one')
                    assert len(check)==563 and np.allclose(check.y_prob,check['shared' if model=='shared' else 'aware'])
                if source!='S10':
                    z['model']=model;z['seed']=seed;aligned.append(z)
            rows.extend(get_rows(t,model,seed,epoch,va,source))
    df=pd.DataFrame(rows)
    assert len(df)==180 or a.partial
    write(df,'S15c_runs')
    if aligned:
        z=pd.concat(aligned)[['model','seed','split','species','sample_id','y_true','y_prob','y_pred','threshold']]
        write(z,'aligned_predictions')
    def stats(g):
        return {k+'_'+s:getattr(g[k],s)() for k in MET for s in ['mean','std']}
    summary=[];contrasts=[];each=[]
    for sp,g in df.groupby('species',sort=False):
        for model,d in g.groupby('model',sort=False):
            summary.append(dict(species=sp,model=model,seeds=len(d),n=int(d.n.iloc[0]),**stats(d)))
        for lhs,rhs in PAIRS:
            m=[g[g.model==k].set_index('seed')[MET] for k in [lhs,rhs]]
            diff=(m[0]-m[1]).dropna()
            if not len(diff):continue
            contrast=lhs+' - '+rhs
            contrasts.append(dict(species=sp,contrast=contrast,seeds=len(diff),
                                  auc_wins=int((diff.auc>0).sum()),auc_median=diff.auc.median(),**stats(diff)))
            each.extend(dict(species=sp,contrast=contrast,seed=s,**v) for s,v in diff.iterrows())
    write(pd.DataFrame(summary),'S15a_summary');write(pd.DataFrame(contrasts),'S15b_paired')
    write(pd.DataFrame(each),'paired_seeds')
    print(pd.DataFrame(summary).query("species=='Pooled'").round(4).to_string(index=False))
    path=a.runs/'clean'/'42'
    if a.partial and not (path/'COMPLETE').exists():return
    v,t,h,m=read(path)
    exclusions=pd.read_csv(HERE/'excluded_groups.csv')
    manifest=pd.read_csv(ch/'manifest.csv').rename(columns={'origin_id':'sample_id'})
    merge=manifest.merge(exclusions,how='left',on=['species','sample_id'],indicator=True,validate='many_to_one')
    clean=merge[merge._merge=='left_only']
    assert clean.split.value_counts().to_dict()==dict(train=1705,dev=354,test=641)
    assert len(exclusions)==47 and len(merge)-len(clean)==94
    v=attach(v,clean[clean.split=='dev']);t=attach(t,clean[clean.split=='test'])
    frozen=pd.read_csv(ch/'test_windows_scored.csv').rename(columns={'origin_id':'sample_id','label':'y_true'})
    keys=['species','sample_id','y_true']
    f=t[keys].merge(frozen,how='left',on=keys,validate='one_to_one')
    assert f.y_prob.notna().all() and len(f)==641
    frozen_meta=json.loads((ch/'final_metrics.json').read_text())
    sens=[]
    for d,name,metadata,src in [(frozen,'Original 677',frozen_meta,'S9'),(f,'Frozen 641',frozen_meta,'S9'),
                                (t,'Refit 641',m,'new')]:
        sens+=get_rows(d,name,42,metadata['best_epoch'],metadata['val']['auc'],src)
    rank={s:i for i,s in enumerate(['Pooled',*SPECIES.values()])}
    sens=pd.DataFrame(sens).sort_values('species',key=lambda sp:sp.map(rank),kind='stable')
    old=pd.read_csv(earlier/'frozen_chromosome_model_overlap_sensitivity.csv')
    for item in old.itertuples():
        frow=sens[(sens.species==SPECIES[item.species])&(sens.model=='Frozen 641')].iloc[0]
        assert item.c1_clean_n==frow.n and np.isclose(item.c1_clean_auc,frow.auc)
    write(sens,'S15d_sensitivity')
    pairs=t[keys+['y_prob','y_pred','threshold']].merge(f[keys+['y_prob','y_pred','threshold']],
          on=keys,validate='one_to_one',suffixes=('_refit','_frozen'))
    write(pairs,'sensitivity_predictions')
    intervals=sensitivity_intervals(pairs.merge(f[keys+['chromosome','start','end']],on=keys,validate='one_to_one'))
    write(intervals,'S15e_exclusion_differences')
    print(sens[sens.species=='Pooled'].round(4).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=HERE.parents[3])
    p.add_argument('--runs',type=Path,default=HERE/'runs')
    p.add_argument('--output',type=Path,default=HERE/'results')
    p.add_argument('--partial',action='store_true',help='For diagnostics only. Use a separate output directory.')
    a=p.parse_args()
    if a.partial and a.output.resolve()==(HERE/'results').resolve():p.error('Use --output for partial results')
    run(a)
