"""Verify the prior freeze without changing the original evaluator. CPU-only leakage replication."""
import ast,hashlib,json,os,sys
from pathlib import Path
from collections import Counter
os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'runs/akm-v4/recovery'
OUT.mkdir(parents=True,exist_ok=True)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,o):
    b=json.dumps(o,indent=2,ensure_ascii=False).encode()
    if p.exists() and p.read_bytes()!=b:raise ValueError(f'Frozen content changed: {p}')
    if not p.exists():p.write_bytes(b)
def freeze():
    p=Path(__file__).with_name('eval_v4_unseen_100plus.py'); prior=json.loads((ROOT/'runs/akm-v4/eval/frozen_110_sha256.json').read_text())
    if digest(p)!=prior['sha256']:raise RuntimeError('Frozen evaluator changed')
    obj={}
    for node in ast.parse(p.read_text('utf8')).body:
        if isinstance(node,(ast.AnnAssign,ast.Assign)):
            k=node.target if isinstance(node,ast.AnnAssign) else node.targets[0]
            if isinstance(k,ast.Name) and k.id in ('UNSEEN_SINGLE','MULTI_TURN_THREADS','JSON_EXPECTED'):obj[k.id]=ast.literal_eval(node.value)
    n=len(obj['UNSEEN_SINGLE'])+2*len(obj['MULTI_TURN_THREADS']);assert n==110
    obj['source_sha256']=digest(p);save(OUT/'benchmark110.json',obj);return obj
def main():
    obj=freeze()
    import numpy as np,torch
    torch.set_num_threads(2)
    sys.path.insert(0,str(ROOT/'scripts/data'))
    from bge_embedder import BgeSmallEmbedder
    train=ROOT/'data/v4_prepared/expanded_train_v2.jsonl'
    data=[json.loads(x) for x in train.open(encoding='utf8') if x.strip()]
    orig=[r['messages'][0]['content'] for r in data]
    users=[m['content'] for r in data for m in r['messages'] if m['role']=='user']
    corpus=list(dict.fromkeys(orig+users))
    model=BgeSmallEmbedder(ROOT/'data/rag/models/bge-small-en-v1.5')
    # Length sorting reduces padding; map back before nearest-neighbour selection.
    ordered=sorted(corpus,key=len);z=model.encode(ordered,batch_size=16);indices={q:i for i,q in enumerate(ordered)}
    ids=[r[0] for r in obj['UNSEEN_SINGLE']]+[f'{t[0]}_T{i}' for t in obj['MULTI_TURN_THREADS'] for i in (1,2)]
    q=[r[3] for r in obj['UNSEEN_SINGLE']]+[t[i] for t in obj['MULTI_TURN_THREADS'] for i in (2,4)]
    from reproduce_qwen3_bf16_baseline import QUESTIONS
    old=json.loads((ROOT/'runs/akm-v4/semantic_leakage_audit.json').read_text())
    out={'training_sha256':digest(train),'benchmark_sha256':digest(OUT/'benchmark110.json'),'roles_at_index_zero':Counter(r['messages'][0]['role'] for r in data)}
    for name,qs,keys in [('frozen_110',q,ids),('benchmark_40',[r[2] for r in QUESTIONS],[str(r[0]) for r in QUESTIONS])]:
        vec=model.encode(qs,batch_size=16);res={}
        for kind,bank in [('original_first_message',orig),('all_user_turns',users)]:
            sim=vec@z[[indices[s] for s in bank]].T
            near=[dict(id=i,question=s,train=bank[int(j)],cosine=float(mx)) for i,s,j,mx in zip(keys,qs,sim.argmax(1),sim.max(1))]
            res[kind]=dict(pairs_ge_085=sum(x['cosine']>=.85 for x in near),max=max(x['cosine'] for x in near),nearest=near)
        res['prior_flag_count']=old[name]['pairs_ge_085'];out[name]=res
    save(OUT/'leakage_replication.json',out)
if __name__=='__main__':main()
