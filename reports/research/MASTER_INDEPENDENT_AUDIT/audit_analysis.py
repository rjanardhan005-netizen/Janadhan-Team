from pathlib import Path as P
import os,csv,json,re,hashlib,statistics,collections,math,zipfile
import numpy as np
O=P(__file__).resolve().parent
R=O.parents[1]
os.chdir(R)
os.environ['MPLCONFIGDIR']=str(O/'render-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
F=O/'figures';F.mkdir(exist_ok=True)
def js(p):return json.loads(P(p).read_text('utf-8-sig'))
def lines(p):return [json.loads(x) for x in P(p).read_text('utf-8-sig').splitlines() if x.strip()]
def dump(p,v):(O/p).write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding='utf8')
def csvout(n,h,rows):
    with (O/n).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(h);w.writerows(rows)
def fig(n):
    plt.tight_layout();plt.savefig(F/n,dpi=135,bbox_inches='tight');plt.close()
bad=P('runs/akm-paper-v2'); good=P('runs/akm-paper-v2-stable01'); cv=P('runs/received/DINO/PhytoSim-PaperCVDDM-01')
state=js(good/'telemetry_state.json');cut=state['global_step']; failed=lines(bad/'metrics_steps.jsonl'); stable=[r for r in lines(good/'metrics_steps.jsonl') if r['step']<=cut]; ev=[r for r in lines(good/'metrics_evals.jsonl') if r['step']<=cut]
vs=lines(cv/'vision-run/metrics.jsonl')
v=js(O/'vision-measurements.json');s=js(O/'sft-measurements.json');c=js(O/'corpus-measurements.json')
T=collections.Counter()
for i in c['shards']:T.update(i['counts'])
total=collections.Counter()
for i in v['classes'].values():total.update(i)
crops=collections.Counter()
for k,n in total.items():crops[k.split('__')[0]]+=n
labels=['broad']*66
for idx in [5,9,11,13,18,20,25,26,36,39,42,45,48,50,54,55,59,61,63,64,65]:labels[idx]='unclear or peripheral'
for idx in [33]:labels[idx]='off-domain'
for idx in [38,49,53,56]:labels[idx]='plant disease or pathology'
w=collections.Counter()
for i,label in enumerate(labels):w[label]+=c['shards'][i//6]['counts']['docs']/6/T['docs']
csvout('corpus-sample-review.csv',['shard','line','document','excerpt category','sampling'],[(*r[:3],label,'six uniformly sampled per shard; excerpt only') for r,label in zip(c['samples'],labels)])
cache=collections.Counter()
for p in sorted((bad/'token_cache').glob('pretrain_train_part*.meta.json')):
    m=js(p); ls=np.load(p.parent/m['len_npy'],allow_pickle=False)
    assert len(ls)==m['docs'] and int(ls.sum())==m['raw_tokens']==(p.parent/m['bin']).stat().st_size//2
    def targets(n):return n-min(256,max(4,n//2)) if n>=8 else 0
    count=0
    for a in range(0,len(ls),2048):
        buf=0
        for n in ls[a:a+2048]:
            n=int(n)+2
            if buf+n>512:count+=targets(buf);buf=0
            if n>512:count+=256*(n//512)+targets(n%512)
            else:buf+=n
        count+=targets(buf)
    cache['independent_target_estimate']+=count
    for k in ['docs','raw_tokens','target_tokens','optimizer_steps']:cache[k]+=m[k]
g='grad_norm'; stats=dict(first={str(t):next(([r['step'],r[g]] for r in failed if r[g]>t),None) for t in [10,100,1000,1000000,1000000000]},peak=max(failed,key=lambda r:r[g]),minimum=min(failed,key=lambda r:r['train_loss']),end=failed[-1],matched_step=next(r for r in failed if r['step']==stable[-1]['step']),matched_tokens=min(failed,key=lambda r:abs(r['total_tokens_done']-stable[-1]['total_tokens_done'])),stable=stable[-1],stable_peak=max(r['raw_grad_norm'] for r in stable),step_discontinuities=[sum(b['step']!=a['step']+1 for a,b in zip(seq,seq[1:])) for seq in [failed,stable]])
tele=[r for r in lines(cv/'telemetry.jsonl') if r.get('gpu_csv')];gpu=[list(map(float,r['gpu_csv'].split(','))) for r in tele if 'N/A' not in r['gpu_csv']]
gpu_stats=dict(samples=len(gpu),peaks=list(map(max,zip(*gpu))),time_span_hours=(tele[-1]['time']-tele[0]['time'])/3600)
for name,seq,fields in [('failed',failed,['ma_loss','grad_norm','lr','inst_tok_s']),('repair',stable,['ma_loss','raw_grad_norm','lr','inst_tok_s'])]:
    f,axs=plt.subplots(2,2,figsize=(9,4.7))
    for ax,k in zip(axs.flat,fields):
        ax.plot([r['step'] for r in seq],[r[k] for r in seq],linewidth=.65,color='#126778');ax.set(xlabel='Optimizer step',ylabel=k.replace('_',' '));ax.grid(alpha=.18)
        if 'grad_norm' in k:ax.set_yscale('log')
    fig(name+'.png')
plt.figure(figsize=(8,3));plt.bar(crops.keys(),crops.values(),color='#297e77');plt.xticks(rotation=35,ha='right');plt.ylabel('Manifest rows');fig('crops.png')
plt.figure(figsize=(7.5,3));plt.plot([r['epoch'] for r in vs],[r['val']['track2_108']['accuracy'] for r in vs],label='108-class validation');plt.plot([r['epoch'] for r in vs],[r['val']['track1_39']['accuracy'] for r in vs],label='39-class slice');plt.legend();plt.xlabel('Epoch');plt.ylabel('Accuracy');fig('vision.png')
plt.figure(figsize=(7.5,3));plt.plot([x['step'] for x in ev],[x['val_loss'] for x in ev],'o-',color='#126778');plt.xlabel('Optimizer step');plt.ylabel('Bounded validation cross-entropy');fig('validation.png')
from textwrap import fill
plt.figure(figsize=(9,2.5));ax=plt.gca();ax.axis('off')
for x,y,a in [(.11,.72,'Image'),(.35,.72,'CNN + Transformer'),(.62,.72,'Diagnosis and severity'),(.88,.72,'RAG evidence'),(.11,.22,'Environment + mask'),(.35,.22,'MCCE hypotheses'),(.62,.22,'DPSM scenarios'),(.88,.22,'Grounded response')]:ax.text(x,y,fill(a,17),ha='center',va='center',bbox=dict(boxstyle='round,pad=.4',fc='#e1f0ed',ec='#267367'),fontsize=10)
for a,b in [((.18,.72),(.24,.72)),((.47,.72),(.51,.72)),((.73,.72),(.8,.72)),((.21,.22),(.25,.22)),((.88,.58),(.88,.38)),((.62,.58),(.62,.38))]:ax.annotate('',b,a,arrowprops=dict(arrowstyle='->',color='#175e6c'))
fig('system.png')
files=[*P('runs/akm-freeze01').glob('*run/eval-test.json'),P('runs/akm-freeze01/nlg_eval_report.json'),cv/'vision-run/eval-test.json',bad/'exclusive_gpu_benchmark.json',good/'stability_gate_prechecks.json',*P('runs/study-evaluation').glob('*.json'),*P('runs').glob('*probe.json'),*P('runs').glob('*candidate.json'),P('runs/vision-numerical-parity.json')]
res=[]
def flat(x,k='',p=''):
    if isinstance(x,dict):
        for a,b in x.items():flat(b,k+'.'+a if k else a,p)
    elif isinstance(x,list):
        if len(x)<=40:
            for i,y in enumerate(x):flat(y,k+'['+str(i)+']',p)
    elif type(x) in (float,int):res.append((p,k,x,'recorded artifact; no rerun'))
for p in files:flat(js(p),p=str(p))
for p,seq in [(cv/'vision-run/metrics.jsonl',vs),(good/'metrics_evals.jsonl',ev),(bad/'metrics_epochs.jsonl',lines(bad/'metrics_epochs.jsonl'))]:
    for i,r in enumerate(seq,1):flat(r,p=str(p)+':'+str(i))
csvout('ALL_EXPERIMENTAL_RESULTS.csv',['artifact and record','metric','value','evidence status'],res)
checks=[]
for p in [*good.glob('*.pt'),*bad.glob('*.pt'),*P('runs/akm-freeze01').glob('*run/*.pt'),*cv.glob('**/*.pt')]:
    try:
        with zipfile.ZipFile(p) as z:checks.append(dict(path=str(p),bytes=p.stat().st_size,entries=len(z.infolist()),pickle_metadata_present=any(i.endswith('data.pkl') for i in z.namelist())))
    except (OSError,zipfile.BadZipFile) as e:checks.append(dict(path=str(p),error=str(e)))
evidence={}
for p in [*files,cv/'vision-run/metrics.jsonl',bad/'metrics_steps.jsonl',*P('src/phytosim_v2').glob('*.py'),*P('scripts/train_v2').glob('*.py'),P('requirements.txt')]:
    if p.exists() and p.stat().st_size<30000000:evidence[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
dump('REPRODUCIBILITY_MANIFEST.json',dict(root=str(R),git_revision=None,git_reason='git rev-parse HEAD returned not a git repository',stable_cutoff=state,stable_last_included=stable[-1],evaluations=ev,prior_run=stats,cache=cache,corpus=T,corpus_weighted_sample=w,vision_crops=crops,vision_splits={k:sum(t.values()) for k,t in v['classes'].items()},small_artifact_sha256=evidence,checkpoint_zip_directory_only=checks,DINO_gpu=gpu_stats,manuscripts=js(O/'paper-sources.json'),reproduce='From project root run python reports/MASTER_INDEPENDENT_AUDIT/audit_measure.py then audit_catalog.py, audit_analysis.py and audit_publish.py. Later live telemetry will have a different cutoff.'))

