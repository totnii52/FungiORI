"""Reconstruct the clean, chromosome-disjoint sensitivity cohort from the frozen partitions."""
import argparse,csv,hashlib
from collections import Counter,defaultdict
from pathlib import Path
def rows(path):
    with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def build(original,manifest,excluded,dest):
    lookup={}
    for s in rows(manifest):
        key=(s['species'],s['origin_id'],s['label'])
        assert key not in lookup
        lookup[key]=s
    drop={(s['species'],s['sample_id']) for s in rows(excluded)}
    assert len(drop)==47
    counts=Counter()
    raw={};removed=Counter()
    for i,L in enumerate((1000,1000,200,800,400),1):
        sp='GR0007000'+str(i)
        sub=Path('near_only')/sp/('L'+str(L))/'seed2026'
        for split in ('train','dev','test'):
            for r in rows(original/sub/(split+'.csv')):
                k=(sp,r['sample_id'],r['label']);s=lookup[k]
                assert s['original_split']==split and sha(r['sequence'])==s['sequence_sha256'] and k not in raw
                raw[k]=r
    assert len(raw)==len(lookup)==2794
    for i,L in enumerate((1000,1000,200,800,400),1):
        sp='GR0007000'+str(i)
        sub=Path('near_only')/sp/('L'+str(L))/'seed2026'
        (dest/sub).mkdir(parents=True,exist_ok=True)
        for split in ('train','dev','test'):
            use=[]
            for k,s in lookup.items():
                if k[0]!=sp or s['split']!=split:continue
                if k[:2] in drop:
                    removed[split]+=1;continue
                use.append(raw[k])
                counts[split]+=1
            with open(dest/sub/(split+'.csv'),'w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=use[0].keys());w.writeheader();w.writerows(use)
    assert counts+removed==Counter(train=1745,dev=372,test=677)
    print('Verified 2794 original records. Cleaned counts',counts,'excluded',removed)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for t in ['original','manifest','excluded','dest']:p.add_argument('--'+t,type=Path,required=True)
    build(**vars(p.parse_args()))
