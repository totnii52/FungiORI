"""Audit the public release without invoking any of its executables.
Inputs are local RAR archives from Dao et al. and the fixed chromosome-split data.
Reads only named text members via a trusted installation of unrar.
"""
from pathlib import Path
import argparse, hashlib, subprocess
import pandas as pd

PACKAGES={'train':'c3a71697aa23bbd61272b635503cc5e5318d936f512ee1e1cfb5192eee166d43',
          'offline':'ae512672e1a2995b76e0ed68544490a4c65cce3ec65f4275523aa653a64ffca0'}
YEAST=[(1,'P. pastoris','Pp',1000),(2,'S. cerevisiae','Scer',1000),
       (4,'S. pombe','Sp',800),(5,'K. lactis','Kl',400)]
RC=str.maketrans('ACGT','TGCA')

def fetch(args,pkg,member):
    return subprocess.check_output([args.unrar,'p','-inul',str(getattr(args,pkg)),member]).decode('ascii').splitlines()

def verify_inputs(args):
    for k,want in PACKAGES.items():
        if hashlib.sha256(getattr(args,k).read_bytes()).hexdigest()!=want:
            raise ValueError(f'Archive differs from the one audited here: {k}')
    for name,nfeat in [('pp',380),('sp',340),('kl',168)]:
        rules=fetch(args,'offline','iORIEuk_OffLine\\dist\\model\\'+name+'.rule')
        pars=fetch(args,'offline','iORIEuk_OffLine\\dist\\model\\'+name+'.model')
        assert len(rules)==nfeat+2 and rules[:2]==['x','0 1']
        assert 'kernel_type rbf' in pars[:7] and 'svm_type c_svc' in pars[:7]

def screen(args):
    """Exact-word exclusion flags risk only. Passing does not imply independence."""
    records=[]
    for idx,name,short,k in YEAST:
        fa=fetch(args,'train','traning set\\'+short+'.fa')
        training=[f.strip().upper() for f in fa if f.strip() and not f.startswith('>')]
        assert all(len(s)==300 for s in training)
        index=set()
        for s in training:
            for u in [s,s.translate(RC)[::-1]]:
                index.update(u[j:j+50] for j in range(len(u)-49))
        z=pd.read_csv(args.data/f'GR0007000{idx}'/f'L{k}'/'seed2026'/'test.csv')
        z['shared']=z.sequence.map(lambda s:any(s[j:j+50] in index for j in range(len(s)-49)))
        lookup={s for f in training for s in (f,f.translate(RC)[::-1])}
        z['full300']=z.sequence.map(lambda u:u[(k-300)//2:(k+300)//2] in lookup)
        assert not (z.full300 & ~z.shared).any()
        for lab in [1,0]:
            sub=z[z.label==lab]
            records.append(dict(species=name,public_file=short+'.fa',train_n=len(training),
                          test_group='positive' if lab else 'control',n=len(sub),exact_central300=int(sub.full300.sum()),
                          shared_50bp=int(sub.shared.sum()),no_50bp_match=int((~sub.shared).sum())))
    df=pd.DataFrame(records)
    print(df.to_string(index=False))
    df.to_csv(args.out/'S16c.csv',index=False)

def previous(args):
    rows=[]
    for code,name in [('public_SC','Published S. cerevisiae'),('paper_SC','Study S. cerevisiae'),('paper_SP','Study S. pombe')]:
        a=pd.read_csv(args.yori/(code+'_comparison.csv'))
        for metric in ('roc_auc','average_precision'):
            block=a[a.metric==metric].set_index('model')
            f=block.loc['FungiORI'];b=block.loc['yORIpred'];diff=block.loc['FungiORI_minus_yORIpred']
            assert abs(diff.estimate-(f.estimate-b.estimate))<1e-10
            rows.append(dict(source='public_SC' if code=='public_SC' else 'S11a',cohort=name,metric=metric,positive=int(f.positives),
                     controls=int(f.n-f.positives),loci=int(f.loci),fungiori=f.estimate,yORIpred=b.estimate,
                     difference=diff.estimate,low=diff.ci_low,high=diff.ci_high))
    frame = pd.DataFrame(rows)
    for tag, source in [('S16d','S11a'), ('S16e','public_SC')]:
        frame.loc[frame.source == source].to_csv(args.out/(tag+'.csv'), index=False, lineterminator='\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--unrar',default='unrar')
    for key in ['train','offline','data','yori']:
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('results'))
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    verify_inputs(args)
    screen(args)
    previous(args)
