"""Comment 3, read-only inputs. Run with python analyze.py from any directory."""
from pathlib import Path
import argparse
import json
import re
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parent.parent
INPUT = HERE / 'inputs'
OUT = HERE / 'results'
NBOOT = 2000
RNG = np.random.default_rng(92603)
BASES = 'ACGT'
REV = str.maketrans('ACGT', 'TGCA')
IUPAC = dict(A='A', C='C', G='G', T='T', W='AT', R='AG', Y='CT')
ACS = 'WTTTAYRTTTW'
FEATURES = {
    '01': ['pp_core_per_kb','max_at_50'],
    '02': ['acs_best','acs_near_per_kb'],
    '03': ['acs_best','acs_near_per_kb','max_at_17'],
    '04': ['max_at_50','at_tract_fraction'],
    '05': ['kl_pwm_best'],
}


def write(name, rows):
    pd.DataFrame(rows).to_csv(OUT / (name + '.csv'), index=False, encoding='utf-8-sig')


def load_data(folder):
    return pd.concat([pd.read_csv(f).assign(split=f.stem) for f in sorted(folder.rglob('*.csv'))
                      if f.stem in ('train','dev','test')], ignore_index=True)


def chromosome_map(bed, species):
    headers = (INPUT / 'reference_headers.txt').read_text(encoding='utf-8-sig').splitlines()
    genus = {'01':'phaffii','03':'glabrata','04':'pombe','05':'lactis'}.get(species[-2:])
    if genus is None:
        return {c:c for c in bed['#chrom']}
    result = {}
    for h in headers:
        m = re.search(r'chromosome[: ]+([A-Za-z0-9]+)\b', h, re.I)
        if genus.lower() in h.lower() and m:
            result['chr'+m[1].upper()] = h.split()[0][1:]
    assert set(bed['#chrom']) <= result.keys(), (species,set(bed['#chrom'])-result.keys())
    return result


def audit(data, ext):
    summary, loci, negrows = [], [], []
    basic = pd.read_excel(INPUT/'basic_info.xlsx',sheet_name='basic_info').set_index('deori_id')
    for sp,g in data.groupby('deori_id'):
        bed = pd.read_csv(INPUT/f'{sp}.bed.gz',sep='\t')
        bed['chrom_ref'] = bed['#chrom'].map(chromosome_map(bed,sp))
        pos = g[g.label.eq(1)].copy()
        neg = g[g.label.eq(0)].copy()
        pos['position'] = pos.sample_id.str.split('_').str[-1].astype(int)-1
        raw = bed.iloc[pos.position].reset_index(drop=True)
        pos = pos.reset_index(drop=True)
        matched = (raw.start==pos.ori_start)&(raw.end==pos.ori_end)&(raw.chrom_ref==pos.chrom_resolved)
        assert matched.all() and pos.sample_id.is_unique
        conf = json.loads((INPUT/f'{sp}.json').read_text())
        assert len(g)==conf['n_total'] and g[g.label.eq(0)].neg_type.eq('near_origin').all()
        paired = neg.merge(pos[['sample_id','gc','chrom_resolved','start','end','split']],on='sample_id',
                           how='left',suffixes=('','_p'),validate='one_to_one')
        for r in paired.itertuples():
            intervals = bed[bed.chrom_ref.eq(r.chrom_resolved)]
            intersect = intervals[(intervals.start<r.end)&(intervals.end>r.start)]
            overlap = len(intersect)
            negrows.append(dict(species=sp,sample_id=r.sample_id,split=r.split,chrom=r.chrom_resolved,
                start=r.start,end=r.end,source_bed_overlaps=overlap,pair_present=pd.notna(r.gc_p),
                source_ids='|'.join(intersect.seq_id),max_overlap_bp=max(
                    [min(r.end,b.end)-max(r.start,b.start) for b in intersect.itertuples()] or [0]),
                overlaps_parent=bool(r.start<r.ori_end and r.ori_start<r.end),
                same_split=(r.split==r.split_p),gc_gap=abs(r.gc-r.gc_p)))
        meta = basic.loc[sp]
        for i,r in pos.iterrows():
            loci.append(dict(species=sp,sample_id=r.sample_id,bed_id=raw.seq_id[i],chrom=r.chrom_resolved,
                         start=r.ori_start,end=r.ori_end,split=r.split,coordinate_match=bool(matched[i])))
        dif = (paired.gc-paired.gc_p).abs()
        summary.append(dict(species=sp,organism=meta.organism,assay_collection=meta.main_methods,
                     pubmed=meta.pubmed,genome=meta.genome_build,raw_n=len(bed),positive_n=len(pos),
                     negative_n=len(neg),exact_bed_matches=int(matched.sum()),matched_pairs=int(dif.count()),
                     median_abs_gc_gap=dif.median(),max_abs_gc_gap=dif.max(),gc_gap_over_008=(dif>0.0800001).sum(),
                     raw_exact_duplicate_rows=bed.duplicated(['chrom_ref','start','end']).sum(),
                     sequence_label_duplicate_rows=g.duplicated(['sequence','label']).sum(),
                     raw_overlap_neg_n=sum(v['source_bed_overlaps']>0 for v in negrows if v['species']==sp)))
    write('label_sources',summary)
    write('positive_trace',loci)
    write('negative_audit',negrows)
    write('external_evidence',ext.groupby(['model_species','source','label','annotation_status','evidence'],
                                         dropna=False).size().rename('n').reset_index())


def fit_kl_pwm(train):
    # Use the 50 bp anchors only in TRAINING positives; physical locations are never supplied at inference.
    anchors = {(int(r.start),int(r.end),str(r.chromosome)):(int(r.ACS_start),int(r.ACS_end)) for r in KL.itertuples()}
    bed = pd.read_csv(INPUT/'GR00070005.bed.gz',sep='\t')
    chrom = {v:k[3:] for k,v in chromosome_map(bed,'GR00070005').items()}
    xs = []
    for r in train[train.label.eq(1)].itertuples():
        a,b = anchors[(r.ori_start,r.ori_end,chrom[r.chrom_resolved])]
        j = a-1-r.start
        if 0<=j and b-r.start<=len(r.sequence):
            seq = r.sequence[j:b-r.start]
            if len(seq)==50 and set(seq)<=set(BASES):
                xs.append([BASES.index(c) for c in seq])
    x = np.asarray(xs)
    rc = 3-x[:,::-1]
    bg = np.array([sum(s.count(c) for s in train.sequence) for c in BASES],dtype=float)
    bg = (bg+bg[::-1])/(2*bg.sum())
    idx = np.arange(50)
    # Strand orientation is unspecified in the published coordinate sheet.
    # Maximize the training alignment likelihood from fixed random initial orientations.
    best = None
    rand = np.random.default_rng(319)
    for k in range(16):
        strand = rand.integers(2,size=len(x)).astype(bool)
        for _ in range(100):
            aligned = np.where(strand[:,None],x,rc)
            counts = np.eye(4)[aligned].sum(axis=0)+1
            weights = np.log((counts/counts.sum(axis=1,keepdims=True))/bg)
            scores = weights[idx,x].sum(axis=1)
            reverse = weights[idx,rc].sum(axis=1)
            new = scores>=reverse
            if np.array_equal(new,strand):
                break
            strand = new
        objective = np.maximum(scores,reverse).sum()
        if best is None or objective>best[0]:
            best = objective,weights.copy()
    return best[1],len(x)


def features(seq, species, pwm):
    s = seq.upper()
    at = np.fromiter((c in 'AT' for c in s),dtype=int)
    def peak(w):
        return np.convolve(at,np.ones(w,dtype=int),'valid').max()/w
    result = dict(gc=(s.count('G')+s.count('C'))/len(s))
    strands = (s,s.translate(REV)[::-1])
    if species=='01':
        result.update(pp_core_per_kb=1000*sum(len(re.findall(r'(?=T[CT]GAAC)',t)) for t in strands)/len(s),
                      max_at_50=peak(50))
    if species in ('02','03'):
        scores = []
        for t in strands:
            letters = np.frombuffer(t.encode(),dtype='S1')
            width = len(t)-len(ACS)+1
            scores.append(sum(np.isin(letters[i:i+width],list(c.encode() for c in IUPAC[b])).astype(int)
                              for i,b in enumerate(ACS)))
        result.update(acs_best=max(x.max() for x in scores),
                      acs_near_per_kb=1000*sum((x>=10).sum() for x in scores)/len(s))
        if species=='03':
            result['max_at_17'] = peak(17)
    if species=='04':
        result.update(max_at_50=peak(50),at_tract_fraction=sum(len(x) for x in re.findall('A{5,}|T{5,}',s))/len(s))
    if species=='05':
        padded = np.pad(pwm,((0,0),(0,1)),constant_values=0)
        def scan(t):
            code = np.fromiter((BASES.find(c) if c in BASES else 4 for c in t),dtype=int)
            windows = np.lib.stride_tricks.sliding_window_view(code,50)
            return padded[np.arange(50),windows].sum(axis=1).max()
        result['kl_pwm_best'] = max(scan(t) for t in strands)
    return result


def fit_features(g, external, split_name):
    train = g[g.split.eq('train')]
    sp = g.deori_id.iloc[0]
    pwm,anchors = fit_kl_pwm(train) if sp.endswith('05') else (None,0)
    if pwm is not None:
        write('kl_weights_'+split_name,pd.DataFrame(pwm,columns=list(BASES)).assign(training_anchors=anchors))
    def annotate(frame):
        frame = frame.reset_index(drop=True)
        fs = pd.DataFrame([features(s,sp[-2:],pwm) for s in frame.sequence])
        return frame.drop(columns=['gc'],errors='ignore').join(fs)
    g = annotate(g)
    ext = annotate(external) if external is not None else None
    tr = g[g.split.eq('train')]
    cols = FEATURES[sp[-2:]]
    # A motif/composition-only score also defines high/low support for the original head analysis.
    for name, keys in [('gc_model',['gc']),('features_model',cols),('joint_model',['gc']+cols)]:
        model = make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000))
        model.fit(tr[keys],tr.label)
        for frame in [g,ext]:
            if frame is not None:
                frame[name] = model.predict_proba(frame[keys])[:,1]
    cutoff = g.loc[g.split.eq('dev'),'features_model'].median()
    g['high_support'] = g.features_model>=cutoff
    return g,ext


def weights(df):
    groups = pd.factorize(df.sample_id)[0]
    n = groups.max()+1
    return RNG.multinomial(n,np.full(n,1/n),size=NBOOT)[:,groups]


def auc_boot(y,score,w):
    # Empirical weighted ROC-AUC, including half credit for ties, vectorized by bootstrap replicate.
    order = np.argsort(score)
    ix = np.r_[0,np.flatnonzero(np.diff(np.asarray(score)[order]))+1]
    y = np.asarray(y)[order]
    p = np.add.reduceat(w[:,order]*y,ix,axis=1)
    n = np.add.reduceat(w[:,order]*(1-y),ix,axis=1)
    return np.divide((p*(np.cumsum(n,axis=1)-n/2)).sum(axis=1),p.sum(axis=1)*n.sum(axis=1))


def ci(x):
    return tuple(np.nanpercentile(x,[2.5,97.5]))


def eval_features(g,cohort,stats,individual):
    w = weights(g) if cohort.startswith('chrom') else None
    sp = g.deori_id.iloc[0]
    base = dict(species=sp,cohort=cohort,pos=int(g.label.sum()),neg=int((1-g.label).sum()))
    boot = {}
    scores = {}
    for k in ['gc_model','features_model','joint_model']:
        scores[k] = roc_auc_score(g.label,g[k])
        if w is not None:
            boot[k] = auc_boot(g.label,g[k],w)
        lo,hi = ci(boot[k]) if w is not None else (np.nan,np.nan)
        stats.append(dict(**base,metric=k,auc=scores[k],ci_low=lo,ci_high=hi,ap=average_precision_score(g.label,g[k])))
    lo,hi = ci(boot['joint_model']-boot['gc_model']) if w is not None else (np.nan,np.nan)
    stats.append(dict(**base,metric='joint_minus_gc',auc=scores['joint_model']-scores['gc_model'],ci_low=lo,ci_high=hi))
    for k in ['gc']+FEATURES[sp[-2:]]:
        stat = dict(**base,feature=k,pos_mean=g.loc[g.label.eq(1),k].mean(),neg_mean=g.loc[g.label.eq(0),k].mean(),
                    auc_higher_more_positive=roc_auc_score(g.label,g[k]))
        if w is not None:
            stat['ci_low'],stat['ci_high'] = ci(auc_boot(g.label,g[k],w))
            pairs=g.pivot(index='sample_id',columns='label',values=k).dropna()
            stat.update(pairs=len(pairs),positive_higher_with_half_ties=((pairs[1]>pairs[0])+.5*(pairs[1]==pairs[0])).mean())
        individual.append(stat)


def head_eval(g):
    w = weights(g)
    y = g.label.to_numpy()
    gain = (y-g.shared.to_numpy())**2-(y-g.aware.to_numpy())**2
    auc = [roc_auc_score(y,g[col]) for col in ('shared','aware')]
    b = auc_boot(y,g.aware,w)-auc_boot(y,g.shared,w)
    row = dict(species=g.deori_id.iloc[0],n=len(g),shared_auc=auc[0],aware_auc=auc[1],delta_auc=auc[1]-auc[0],
               delta_auc_low=ci(b)[0],delta_auc_high=ci(b)[1],brier_gain=gain.mean())
    row['brier_low'],row['brier_high'] = ci(w@gain/w.sum(axis=1))
    detail = []
    levels = {}
    full_w = np.vstack([np.ones(len(g)),w])
    for high in [False,True]:
        class_means = []
        for label in [0,1]:
            mask = (y==label)&(g.high_support.to_numpy()==high)
            sub = full_w[:,mask]
            num = sub@gain[mask]
            vals = np.divide(num,sub.sum(axis=1),out=np.full(num.shape,np.nan),where=sub.sum(axis=1)>0)
            class_means.append(vals)
            valid_group = mask.sum()>=2
            detail.append(dict(species=row['species'],high_support=high,label=label,n=mask.sum(),
                               brier_gain=vals[0],ci_low=ci(vals[1:])[0] if valid_group else np.nan,
                               ci_high=ci(vals[1:])[1] if valid_group else np.nan))
        levels[high] = (class_means[0]+class_means[1])/2
    difference = levels[True]-levels[False]
    row.update(high_minus_low_gain=difference[0],interaction_low=ci(difference[1:])[0],interaction_high=ci(difference[1:])[1])
    if min(e['n'] for e in detail)<2:
        row['interaction_low']=row['interaction_high']=np.nan
    return row,detail


def main():
    global INPUT, OUT, KL
    parser = argparse.ArgumentParser(description=__doc__)
    for name,default in [
        ('inputs',INPUT),('output',OUT),('chrom-data',EXP/'data/near_only'),
        ('original-data',EXP/'Comment2/data/near_only'),('kl-anchors',ROOT/'ex-data/K.lactis.csv'),
        ('external',ROOT/'.codex_work/ori_external_audit/clean_results/predictions_five_species_no_internal_overlap.csv'),
        ('chrom-scores',EXP/'results/chromosome_holdout/test_windows_scored.csv'),
        ('head-reference',ROOT/'FungiORI_reproducibility_archive_2026-09-11/results/figure_source_tables/head_upstream/joint_all_species_runs.csv')]:
        parser.add_argument('--'+name,type=Path,default=default)
    args = parser.parse_args()
    INPUT, OUT = args.inputs, args.output
    OUT.mkdir(parents=True,exist_ok=True)
    KL = pd.read_csv(args.kl_anchors).dropna(subset=['start'])
    chrdata = load_data(args.chrom_data)
    orig = load_data(args.original_data)
    keys = ['deori_id','sample_id','label','chrom_resolved','start','end','sequence']
    assert len(chrdata)==len(orig)==2794 and set(map(tuple,chrdata[keys].values))==set(map(tuple,orig[keys].values))
    assert not chrdata.groupby(['deori_id','chrom_resolved']).split.nunique().gt(1).any()
    assert not chrdata.groupby(['deori_id','sample_id']).split.nunique().gt(1).any()
    ext = pd.read_csv(args.external)
    audit(chrdata,ext)
    flags = pd.read_csv(OUT/'negative_audit.csv')
    c1 = pd.read_csv(args.chrom_scores)
    pred = {}
    for name in ['shared','aware']:
        p = pd.read_csv(INPUT/f'{name}.csv')
        o = orig[orig.split.eq('test')]
        assert np.array_equal(p.species,o.deori_id) and np.array_equal(p.y_true,o.label) and p.split.eq('test').all()
        pred[name] = p
    archived = pd.read_csv(args.head_reference)
    table,univar,heads,detail,feature_windows,head_windows,external_windows = [],[],[],[],[],[],[]
    clean_table,clean_univar,clean_heads,cohort_check,strict_pairs = [],[],[],[],[]
    for sp,g in chrdata.groupby('deori_id'):
        group_ext = ext[ext.model_species.eq(sp)].assign(deori_id=sp)
        scored,es = fit_features(g,group_ext,'chromosome')
        test = scored[scored.split.eq('test')].copy()
        eval_features(test,'chromosome_test',table,univar)
        eval_features(es,'external_descriptive',table,univar)
        feature_windows.append(test)
        external_windows.append(es)
        disputed = flags.loc[flags.species.eq(sp)&flags.source_bed_overlaps.gt(0),'sample_id']
        clean = g[~g.sample_id.isin(disputed)]
        rescored,_ = fit_features(clean,None,'chromosome_clean')
        eval_features(rescored[rescored.split.eq('test')],'chromosome_clean_pairs',clean_table,clean_univar)
        # Closely GC-matched pairs: a descriptive stress test; no fitting on test labels.
        gaps = flags[flags.species.eq(sp)&flags.split.eq('test')&flags.gc_gap.le(.0200001)&~flags.sample_id.isin(disputed)]
        for col in ['gc_model','features_model','joint_model']:
            paired = rescored[rescored.split.eq('test')&rescored.sample_id.isin(gaps.sample_id)].pivot(
                index='sample_id',columns='label',values=col).dropna()
            d = (paired[1]>paired[0]).astype(float)+.5*(paired[1]==paired[0])
            # Exact conservative limits for a concordance that counts ties as half.
            n = len(d)
            wins = int((d==1).sum())
            nonloss = int((d>0).sum())
            ci_pair = (beta.ppf(.025,wins,n-wins+1) if wins else 0.,
                       beta.ppf(.975,nonloss+1,n-nonloss) if nonloss<n else 1.)
            strict_pairs.append(dict(species=sp,metric=col,n_pairs=len(d),positive_ranked_higher=d.mean(),
                                     low=ci_pair[0],high=ci_pair[1]))
        base = c1[c1.species.eq(sp)]
        retained = base[~base.origin_id.isin(disputed)]
        assert len(base)==len(test) and len(retained)==rescored.split.eq('test').sum()
        cohort_check.append(dict(species=sp,c1_original_n=len(base),c1_clean_n=len(retained),
            c1_original_auc=roc_auc_score(base.label,base.y_prob),c1_clean_auc=roc_auc_score(retained.label,retained.y_prob)))
        original,_ = fit_features(orig[orig.deori_id.eq(sp)],None,'original')
        test = original[original.split.eq('test')].copy()
        for name,cfg in [('shared','joint_shared_residual_mlp'),('aware','joint_species_head')]:
            test[name] = pred[name].loc[pred[name].species.eq(sp),'y_prob'].values
            ref = archived.query('species==@sp and cfg==@cfg and seed==42').iloc[0]
            assert abs(roc_auc_score(test.label,test[name])-ref.test_auc)<1e-10
        row,sub = head_eval(test)
        heads.append(row)
        subhead,_ = head_eval(test[~test.sample_id.isin(disputed)])
        clean_heads.append(subhead)
        detail.extend(sub)
        head_windows.append(test)
    write('feature_models',table)
    write('feature_by_species',univar)
    write('head_effects',heads)
    write('head_by_feature_and_label',detail)
    write('feature_models_overlap_sensitivity',clean_table)
    write('features_overlap_sensitivity',clean_univar)
    write('head_overlap_sensitivity',clean_heads)
    write('frozen_chromosome_model_overlap_sensitivity',cohort_check)
    write('tight_gc_pairs',strict_pairs)
    for name,frames in [('chromosome_test_scores',feature_windows),('original_head_scores',head_windows),('external_feature_scores',external_windows)]:
        d = pd.concat(frames,ignore_index=True)
        cols = ['deori_id','sample_id','label','start','end','gc']+sorted(set(sum(FEATURES.values(),[])))+['gc_model','features_model','joint_model','high_support','shared','aware']
        write(name,d[[k for k in cols if k in d.columns]])
    files = list(INPUT.glob('*'))+list(args.chrom_data.rglob('*.csv'))+list(args.original_data.rglob('*.csv'))
    files.extend([args.kl_anchors,args.external,args.chrom_scores,args.head_reference,Path(__file__).resolve()])
    write('input_sha256',[dict(path=str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f),
                              sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in files if f.is_file()])
    print(pd.DataFrame(heads).round(3).to_string(index=False))


if __name__=='__main__':
    main()
