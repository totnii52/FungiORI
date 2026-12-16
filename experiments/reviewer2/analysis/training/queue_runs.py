"""Launch resumable matched jobs. Restrict CUDA_VISIBLE_DEVICES to allocated devices."""
import argparse,os,subprocess,sys,traceback,json,shutil,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from prepare import build
from train import configs
from queue import Queue,Empty
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
for name in ('src','original','encoder','output','manifest'):
    p.add_argument('--'+name,required=True,type=Path)
p.add_argument('--archive',type=Path,help='Optional original study directory to reuse two verified seed 42 runs')
p.add_argument('--workers',type=int,default=1)
a=p.parse_args()
a.output.mkdir(exist_ok=True,parents=True)
clean=a.output/'clean_input'
build(a.original,a.manifest,ROOT/'excluded_groups.csv',clean)
def complete(name,seed,provenance):
    d=a.output/name/str(seed)
    x=json.loads((d/'final_metrics.json').read_text())
    assert x['seed']==seed and x['cfg']==configs[name] and x['pooling']=='attention'
    assert len((d/'predictions_test.csv').read_text().splitlines())==(642 if name=='clean' else 564)
    if name=='fixed':
        x.update(gate_type='constant_0.5',fusion='fixed_mean')
    x.pop('data_root',None)
    (d/'final_metrics.json').write_text(json.dumps(x,indent=2))
    (d/'COMPLETE').write_text(provenance+'\n')
    print(time.ctime(),'DONE',name,seed,flush=True)
if a.archive:
    for model,where in [('shared','outputs_joint_species_aware_head_ablation'),('ungated','outputs_joint_species_head_token_module_ablation')]:
        src=a.archive/where/configs[model]/'seed_42'
        dst=a.output/model/'42'
        if (dst/'COMPLETE').exists() or not (src/'final_metrics.json').exists():continue
        m=json.loads((src/'final_metrics.json').read_text())
        assert abs(m['val']['auc']-({'shared':0.8567287784679091,'ungated':0.8685300207039338}[model]))<1e-7
        dst.mkdir(parents=True,exist_ok=True)
        for file in ['training_history.csv','predictions_val.csv','predictions_test.csv','final_metrics.json']:
            shutil.copyfile(src/file,dst/file)
        complete(model,42,'historical')
jobs=Queue()
for model,seed in [('fixed',42),('clean',42)]+[(m,s) for s in range(42,47) for m in ['shared','ungated','fixed'] if (m,s)!=('fixed',42)]:
    if not (a.output/model/str(seed)/'COMPLETE').exists():jobs.put((model,seed))
def worker(k):
    while True:
        try:m,s=jobs.get_nowait()
        except Empty:return
        d=a.output/m/str(s);d.mkdir(parents=True,exist_ok=True)
        print(time.ctime(),'START',k,m,s,flush=True)
        env=dict(os.environ,PYTHONHASHSEED=str(s),PYTHONUNBUFFERED='1',HF_MODULES_CACHE=str(d/'hf_modules'))
        with (d/'training.log').open('w') as f:
            subprocess.run([sys.executable,str(ROOT/'train.py'),'--model',m,'--seed',str(s),'--src',str(a.src),'--out',str(d),'--data',str(clean if m=='clean' else a.original),'--encoder',str(a.encoder)],stdout=f,stderr=subprocess.STDOUT,env=env,check=True)
        complete(m,s,'new')
with ThreadPoolExecutor(max_workers=a.workers) as pool:
    for task in [pool.submit(worker,k) for k in range(a.workers)]:task.result()
print('ALL COMPLETE',flush=True)
