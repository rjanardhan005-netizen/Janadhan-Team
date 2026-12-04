"""Read-only measurement; only this audit directory receives output. No model imports."""
import csv,json,hashlib,random,time,os,re
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path
from itertools import chain
O=Path(__file__).resolve().parent
R=O.parents[1]
os.chdir(R)
def rows(p):
    with open(p,encoding='utf-8-sig') as f:
        for s in f:
            if s.strip(): yield json.loads(s)
def out(n,obj):
    (O/n).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')
def table(n,headers,items):
    with (O/n).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(headers);w.writerows(items)
def norm(s):return ' '.join(s.casefold().split())
def key(s):return hashlib.blake2b(norm(s).encode(),digest_size=16).digest()
def main():
    vision=defaultdict(Counter); sources=defaultdict(Counter); group={};seen=set(); dup=0;over=0; env=Counter();ann=Counter();grades=Counter()
    for s in ('train','val','test'):
        with open('data/manifests/images_'+s+'.csv',encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                vision[s][r['crop']+'__'+r['disease']]+=1
                sources[r['source_dataset']][s]+=1
                g=r['dup_group_id'];over+=group.setdefault(g,s)!=s
                h=r['processed_sha256'];dup+=h in seen;seen.add(h)
                if r['severity']:ann[s]+=1;grades[r['severity']]+=1
                for k in ('temperature_c','humidity_pct','rainfall_mm_24h','soil_moisture_vwc_pct','ph','n_mg_kg','p_mg_kg','k_mg_kg'):
                    env[k]+=int(bool(r[k]))
    out('vision-measurements.json',dict(classes=vision,sources=sources,distinct_processed_hashes=len(seen),duplicate_rows=dup,group_crossings=over,groups=len(group),environment=env,severity=ann,grades=grades))
    rag=list(rows('data/rag/eval_questions.jsonl')); queries={norm(r['query']) for r in rag}
    sft={}; held=set(); sft_groups={}; overlap=0; direct=Counter(); sample=[]; rng=random.Random(417)
    for split in ('eval','val','train'):
        stats=Counter();sources=Counter();styles=Counter()
        for i,r in enumerate(rows(f'data/processed/sft_v2/sft_{split}.jsonl'),1):
            turns=r['turns']; tgt=r['tgt_text']; src=r['src_text']; prompts=[norm(t['content']) for t in turns if t['role']=='user']
            stats['rows']+=1;stats['multiturn_3plus_messages']+=len(turns)>2;stats['boxed_targets']+='\\boxed' in tgt
            stats['rag_exact_user_query_hits']+=bool(set(prompts)&queries);stats['duplicate_group_across_splits']+=sft_groups.setdefault(r['group'],split)!=split if 'group' in r else 0
            stats['contains_url_in_target']+=bool(re.search('https?://',tgt));stats['empty_target']+=not tgt.strip()
            if split!='train':held.update(prompts)
            if split=='train':stats['heldout_exact_prompt_rows']+=bool(set(prompts)&held)
            sources[r.get('source')]+=1;styles[r.get('style','unspecified')]+=1
            if split=='train':
                direct[key(tgt)]+=1
                if len(sample)<24:sample.append((r['id'],r.get('source'),prompts[-1][:140],tgt[:220]))
                else:
                    j=rng.randrange(i)
                    if j<24:sample[j]=(r['id'],r.get('source'),prompts[-1][:140],tgt[:220])
        sft[split]=dict(counts=stats,sources=sources,styles=styles)
    out('sft-measurements.json',dict(splits=sft,distinct_training_answers=len(direct),sample=sample))
    evaltexts=set(); eval_questions=queries|held
    for p in [Path('data/processed/text_v3/pretrain_val.jsonl'),Path('data/processed/text_v3/pretrain_eval.jsonl')]:
        for r in rows(p):evaltexts.add(key(r['text']))
    result=[]; samples=[]; duplicate=0; trainhash=set(); toy=[]; start=time.monotonic(); total=0
    for p in sorted(Path('data/processed/text_v3').glob('pretrain_train_part*.jsonl')):
        st=Counter(); ss=Counter(); lic=Counter(); selected=[]; rng=random.Random(417+len(result))
        for i,r in enumerate(rows(p),1):
            t=r['text'];h=key(t);st['docs']+=1;st['text_bytes']+=len(t.encode());st['heldout_document_matches']+=h in evaltexts
            st['duplicates']+=h in trainhash;trainhash.add(h)
            st['exact_question_as_whole_doc']+=norm(t) in eval_questions
            if re.search(r'\bmr\.?\s+potato\s+head\b',t,re.I):
                st['toy_phrase_docs']+=1
                if len(toy)<8:toy.append([p.name,i,str(r.get('id',''))])
            ss[r.get('source')]+=1;lic[r.get('license')]+=1
            item=[p.name,i,str(r.get('id','')),t[:360]]
            if len(selected)<6:selected.append(item)
            else:
                j=rng.randrange(i)
                if j<6:selected[j]=item
            if i%512==0:time.sleep(.035)
        result.append(dict(path=str(p),bytes=p.stat().st_size,counts=st,sources=ss,licenses=lic))
        samples.extend(selected);total+=p.stat().st_size
        time.sleep(max(0,total/(32*1024**2)-(time.monotonic()-start)))
    out('corpus-measurements.json',dict(shards=result,samples=samples,example_toy_hits=toy))
if __name__=='__main__':main()
