"""Paired retrospective comparison under the FungiORI chromosome split.
This is a refit of a published approach, not the original iORI-Euk executable.
See README.md for eligibility, prespecified choices and limitations.
"""
from pathlib import Path
import argparse, hashlib, json, sys, platform
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn import __version__ as skver
from threadpoolctl import threadpool_limits

NAMES = ['P. pastoris','S. cerevisiae','C. glabrata','S. pombe','K. lactis']
LENGTHS = [1000,1000,200,800,400]
# Family and subset sizes specified by Dao et al. 2021, Table 2
# and the S. pombe exception in Results. Feature indices are re-learned.
DAO = {1:('kmer+binary',380),4:('kmer',340),5:('kmer',168)}
C_GRID = [2.0**k for k in (-5,-3,-1,1,3,5,7,9,11,13,15)]
G_GRID = [2.0**k for k in (-15,-13,-11,-9,-7,-5,-3,-1,1,3)]
N_BOOT=2000
SEED=2026

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def windows(df, length, family):
    """Map unambiguous input windows into ordered oligomer frequencies and optional indicators."""
    seqs=df.sequence.to_list()
    delta=len(seqs[0])-length
    assert delta>=0 and delta%2==0
    codes=np.array([np.frombuffer(z[delta//2:delta//2+length].encode('ascii'),dtype=np.uint8) for z in seqs])
    lut=np.full(256, -1,dtype=np.int32)
    lut[list(b'ACGT')]=np.arange(4)
    codes=lut[codes]
    assert (codes>=0).all()
    cols=[]
    for k in range(1,5):
        n=length-k+1
        indices=sum(codes[:,i:i+n]*4**(k-1-i) for i in range(k))
        freq=np.array([np.bincount(a,minlength=4**k) for a in indices])/n
        assert np.allclose(freq.sum(axis=1),1.0)
        cols.append(freq)
    if family=='kmer+binary':
        cols.append(np.eye(4)[codes].reshape(len(df),-1))
    return np.hstack(cols)

def frank(x,y):
    """Two-class LIBSVM-style feature F-scores with stable ties."""
    a,b=x[y==1],x[y==0]
    mean=x.mean(0)
    numer=(a.mean(0)-mean)**2+(b.mean(0)-mean)**2
    denom=a.var(0,ddof=1)+b.var(0,ddof=1)
    return np.argsort(-np.divide(numer,denom,out=np.where(numer>0,np.inf,0.),where=denom>0),kind='stable')

def train(train_frame,dev_frame,nbp,family,nkeep):
    X=windows(train_frame,nbp,family)
    y=train_frame.label.values
    order=frank(X,y)[:nkeep]
    scaler=MinMaxScaler()
    x=scaler.fit_transform(X[:,order])
    v=scaler.transform(windows(dev_frame,nbp,family)[:,order])
    vy=dev_frame.label.values
    grid=[]
    bestscore=-1;best=None
    for c in C_GRID:
        for g in G_GRID:
            model=SVC(C=c,gamma=g,kernel='rbf',probability=False,random_state=SEED).fit(x,y)
            vs=model.decision_function(v)
            score=roc_auc_score(vy,vs)
            grid.append([c,g,score])
            if score>bestscore: # increasing C then gamma resolves exact ties
                bestscore,best=score,model
    assert best is not None
    return best,scaler,order,bestscore,grid,X.shape[1]

def groups(test):
    """Union matched source IDs and intersecting inputs. No sequence data written."""
    n=len(test);ids=np.arange(n)
    for i,rr in test.iterrows():
        same=(test.origin_id==rr.origin_id)|((test.chromosome==rr.chromosome)&(test.start<rr.end)&(test.end>rr.start))
        component=ids[same]
        ids[np.isin(ids,component)]=component.min()
    return np.unique(ids,return_inverse=True)[1]

def metrics(y,p,wt):
    """All paired cluster resamples at once, including ties and both classes."""
    idx=np.argsort(-p,kind='stable')
    take=np.r_[np.flatnonzero(np.diff(p[idx])!=0),len(p)-1]
    t=(wt[:,idx]*y[idx]).cumsum(axis=1)[:,take]
    f=(wt[:,idx]*(1-y[idx])).cumsum(axis=1)[:,take]
    dt=np.diff(t,axis=1,prepend=0.)
    df=np.diff(f,axis=1,prepend=0.)
    ttotal=t[:,-1];ftotal=f[:,-1]
    assert (ttotal>0).all() and (ftotal>0).all()
    precision=np.divide(t,t+f,out=np.zeros_like(t,dtype='float64'),where=(t+f)>0)
    auc=((t-dt*.5)*df).sum(1)/(ttotal*ftotal)
    ap=(precision*dt).sum(1)/ttotal
    assert abs(auc[0]-roc_auc_score(y,p))<1e-10
    assert abs(ap[0]-average_precision_score(y,p))<1e-10
    for j in (1,5):
        assert np.isclose(auc[j],roc_auc_score(y,p,sample_weight=wt[j]))
        assert np.isclose(ap[j],average_precision_score(y,p,sample_weight=wt[j]))
    return auc,ap

def run(args):
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    checksums={}
    def frame(f,tag):
        checksums[tag]=sha(f)
        return pd.read_csv(f)
    manifest=frame(args.holdout/'manifest.csv','manifest.csv')
    scores=frame(args.holdout/'test_windows_scored.csv','test_windows_scored.csv')
    assert len(manifest)==2794 and len(scores)==677
    assert manifest.groupby(['species','chromosome']).split.nunique().max()==1
    assert manifest.groupby(['species','origin_id']).split.nunique().max()==1
    assert manifest.groupby(['species','sequence_sha256']).split.nunique().max()==1
    assert manifest.split.value_counts().to_dict()==dict(train=1745,dev=372,test=677)
    results=[];config=[];grids=[];predictions=[]
    for i,(sp,length) in enumerate(zip(NAMES,LENGTHS),1):
        deori=f'GR0007000{i}'
        folds={}
        for split in ['train','dev','test']:
            rel=Path(deori)/f'L{length}'/'seed2026'/(split+'.csv')
            z=frame(args.data/rel,rel.as_posix())
            assert (z.sequence.str.len()==length).all()
            z['sequence_sha256']=z.sequence.map(lambda s:hashlib.sha256(s.encode()).hexdigest())
            want=manifest[(manifest.species==deori)&(manifest.split==split)]
            got=z.rename(columns={'sample_id':'origin_id','chrom_resolved':'chromosome'})
            keys=['sequence_sha256','label','start','end','origin_id','chromosome']
            aligned=want.merge(got[keys+['sequence']],on=keys,validate='one_to_one')
            assert len(want)==len(z)==len(aligned)
            folds[split]=aligned
        tr,va,te=(folds[t] for t in ['train','dev','test'])
        te=te.merge(scores[scores.species==deori][keys+['y_prob']],on=keys,validate='one_to_one')
        assert len(te)==len(folds['test'])
        y=te.label.values
        loci=groups(te)
        nloc=int(loci.max())+1
        rng=np.random.default_rng(SEED+i)
        wt=np.vstack((np.ones(nloc),rng.multinomial(nloc,[1/nloc]*nloc,size=N_BOOT)))[:,loci]
        fa,fp=metrics(y,te.y_prob.values,wt)
        candidates=[('Composition SVM',length,'kmer',340)]
        if i in DAO:
            candidates.extend([('Dao refit',length,*DAO[i]),('Dao 300-bp sensitivity',300,*DAO[i])])
        cache={}
        for name,L,family,k in candidates:
            key=(L,family,k)
            if key not in cache:cache[key]=train(tr,va,*key)
            model,scale,select,vs,grid,nraw=cache[key]
            pred=model.decision_function(scale.transform(windows(te,L,family)[:,select]))
            sa,sprec=metrics(y,pred,wt)
            info=dict(species=sp,comparison=name)
            results.append(dict(**info,n_pos=int(y.sum()),n_neg=int((1-y).sum()),loci=nloc,
                            fungi_auc=fa[0],svm_auc=sa[0],delta_auc=fa[0]-sa[0],
                            auc_low=np.quantile((fa-sa)[1:],.025),auc_high=np.quantile((fa-sa)[1:],.975),
                            fungi_ap=fp[0],svm_ap=sprec[0],delta_ap=fp[0]-sprec[0],
                            ap_low=np.quantile((fp-sprec)[1:],.025),ap_high=np.quantile((fp-sprec)[1:],.975)))
            config.append(dict(**info,train_n=len(tr),validation_n=len(va),test_n=len(te),
                               fungi_bp=length,svm_bp=L,family=family,candidates=nraw,kept=k,
                               C=model.C,gamma=model.gamma,validation_auc=vs))
            grids.extend([dict(**info,C=c,gamma=g,validation_auc=vv) for c,g,vv in grid])
            predictions.extend([dict(**info,manifest_test_ordinal=j+1,cluster=loc+1,
                             label=int(a),fungiori_prob=p,svm_margin=m) for j,(loc,a,p,m) in enumerate(zip(loci,y,te.y_prob,pred))])
    pd.DataFrame(results).to_csv(out/'S16a.csv',index=False)
    pd.DataFrame(config).to_csv(out/'S16b.csv',index=False)
    pd.DataFrame(grids).to_csv(out/'validation_grid.csv',index=False)
    pd.DataFrame(predictions).to_csv(out/'paired_predictions.csv',index=False)
    (out/'provenance.json').write_text(json.dumps(dict(Python=platform.python_version(),sklearn=skver,
               numpy=np.__version__,pandas=pd.__version__,bootstrap=N_BOOT,seed=SEED,sha256=checksums),indent=2)+'\n',encoding='utf8')
    print(pd.DataFrame(results).round(4).to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True,help='Chromosome-split near_only directory')
    p.add_argument('--holdout',type=Path,required=True,help='Folder with manifest.csv and test_windows_scored.csv')
    p.add_argument('--out',type=Path,default=Path('results'))
    args=p.parse_args()
    with threadpool_limits(limits=1):
        run(args)
