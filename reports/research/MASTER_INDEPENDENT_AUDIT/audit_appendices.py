from audit_supplement import *
chap[8][1][0]=chap[8][1][0].replace('masked severity regression','masked severity supervision (four-grade classification or fractional regression)')
chap[14][1].append('The machine-readable benchmark records class recall@1 of 0.9846 against exact-document recall@1 of 0.1692. Selecting the right disease family seldom guarantees selection of the expected evidence document. See data/rag/akm_rag_contract.json, eval_benchmark.')
fig,ax=plt.subplots(figsize=(8,2.8));ax.axis('off')
nodes=[(.14,.76,'Prefix tokens\n≤256'),(.49,.76,'6 encoder blocks\nbidirectional self-attention'),(.49,.25,'6 decoder blocks\ncausal self + cross-attention'),(.14,.25,'BOS + shifted\ncontinuation'),(.87,.25,'Tied projection\n16,384 logits')]
for x,y,lab in nodes:ax.text(x,y,lab,ha='center',va='center',fontsize=9,bbox=dict(boxstyle='round,pad=.4',fc='#e1f0ed',ec='#267367'))
for start,end in [((.23,.76),(.31,.76)),((.26,.25),(.30,.25)),((.67,.25),(.76,.25)),((.49,.61),(.49,.40))]:ax.annotate('',end,start,arrowprops=dict(arrowstyle='->',color='#175e6c'))
fig.tight_layout();fig.savefig(O/'figures'/'encoder-decoder.png',dpi=140,bbox_inches='tight');plt.close()
# Extend numeric result index while retaining existing source locators.
p=O/'ALL_EXPERIMENTAL_RESULTS.csv'
with p.open(encoding='utf-8-sig',newline='') as f:old=list(csv.reader(f))
seen={(x[0],x[1]) for x in old[1:]}
def metrics(value,ref,key=''):
    if isinstance(value,dict):
        for name,x in value.items():metrics(x,ref,(key+'.'+name).strip('.'))
    elif isinstance(value,list) and len(value)<=120:
        for i,x in enumerate(value):metrics(x,ref,key+'['+str(i)+']')
    elif type(value) in (float,int) and (ref,key) not in seen:
        old.append([ref,key,value,'recorded artifact; no rerun']);seen.add((ref,key))
for pth in [*P('runs').glob('akm-*/*.probe.json'),P(bad+'/gpu_feasibility.json'),P(bad+'/eval_ep1/inference_outputs.json'),P('runs/received/DINO/PhytoSim-Bench-02/probe.json')]:metrics(js(pth),str(pth))
for pth in P(base).glob('*-run/metrics.jsonl'):
    for i,x in enumerate(rows(pth),1):metrics(x,str(pth)+':'+str(i))
csvout(p.name,old[0],old[1:])
# Independent reconstruction of source counts and source-linked evidence.
source_rows=[]
for name,splits in v['sources'].items():
    source_rows.append([name,*[splits.get(a,0) for a in ('train','val','test')]])
csvout('vision-source-splits.csv',['source','train','validation','test'],source_rows)
class_rows=[]
for name in sorted(allc):
    class_rows.append([*name.split('__',1),*[v['classes'][a].get(name,0) for a in ('train','val','test')]])
csvout('vision-class-splits.csv',['crop','disease','train','validation','test'],class_rows)
# Avoid extrapolating per-example quality from a small convenience panel.
sample=[]
for i,(_,src,q,a) in enumerate(s['sample']):
    if 'manifesta' in src:ver='Arithmetic or quantitative template; overall agronomic validity ungraded.'
    elif 'Extension' in src:ver='Context-dependent follow-up; verify the original evidence and antecedent.'
    else:ver='Free response; expert adjudication required.'
    if i in [0,2]:ver+=' Arithmetic independently agrees at shown precision.'
    if i in [8,9]:ver+=' Product-specific advice without sufficient diagnostic evidence in the excerpt.'
    sample.append([i+1,src,q,ver])
csvout('sft-sample-review.csv',['sample','source','question excerpt','independent assessment'],sample)
chap[11][1].append('The saved generation probe reports greedy distinct-1 of 0.0208, trigram repetition of 0.9783 and zero average agricultural-keyword hits. Sampling raised distinct-1 to 0.8527 but still yielded zero average agricultural hits. Diversity therefore did not rescue relevance. One-epoch validation and short preflight tests allowed thousands of unstable updates to pass before held-out quality was evaluated. Source: runs/akm-paper-v2/eval_ep1/inference_outputs.json:2–9.')
chap[13][1].append('A source-level budget error exists in scripts/train_v2/conversation_format.py: max(48, remaining//2) may exceed the remaining space. With ten free tokens and at least 48 evidence tokens, the function can return 38 tokens over budget. A final length assertion and a long-question test are missing from this path.')
chap[10][1].append('V1 freeze configuration uses a 2,048-token budget, accumulation 2, LR 3×10⁻⁴ and early-stopping patience 2. Its FFN width is 2,304. In v2 the FFN width is 3,072, with up to 256 prefix and 256 continuation tokens in the packing workflow. The repaired path adds FP32 attention computation and Q/K normalization; checkpoint configuration and tokenizer identity must accompany the weights.')
qa=[('What has been achieved?','Frozen multicrop classification evaluation, local retrieval, two trained v1 language stages, empirical progression evaluation and an early repaired-v2 training trace.'),('Which original objectives are achieved?','A hybrid classifier and five-stage output, custom language-model pretraining, retrieval and executable scenario simulation. Environmental causal validation and field generalization remain open.'),('Which claims have scientific support?','Within-cohort classification and masked severity scores, two-arm retrospective forecasting comparisons, traceable retrieval outputs and bounded decreases in language-model loss.'),('What is incomplete?','Comparable baselines, grade-only evaluation, paired environmental trials, repaired-model SFT/factual evaluation and an app loader for v2.'),('What exceeds the paper comparably?','No demonstrated result meets matched-data, matched-protocol requirements for that claim.'),('Why did the 111M model fail?','Escalating raw gradients accompanied loss regression and repetitive decoding. Numerical amplification is supported; no single causal repair has been isolated.'),('Is the repaired model learning?','Yes for the bounded language objective. Validation CE declined across the recorded gates. Full-epoch stability and factual competence remain open.'),('Can it converse like ChatGPT?','No. Saved direct responses fail elementary factual and follow-up checks. Retrieved fallback answers have separate provenance.'),('What can be demonstrated by December 2?','Recorded held-out classification, indexed evidence with source and rejection, and measured progression against persistence. Use a verified loader before promising live v2 predictions.'),('What is the safest, fastest completion path?','Freeze evidence; rehearse verified routes; gate additional model promotion on a held-out factual panel, long-window stability and a successful restore.')]
chap[26][1].extend([a+' '+b for a,b in qa])
m=js(O/'REPRODUCIBILITY_MANIFEST.json');m['reproduce']='From project root use python reports/MASTER_INDEPENDENT_AUDIT/audit_measure.py, audit_catalog.py, audit_analysis.py and audit_deliver.py in that order (each script in the same directory). Export the generated DOCX using Word ExportAsFixedFormat(17). New live telemetry changes the cutoff.'
(O/'REPRODUCIBILITY_MANIFEST.json').write_text(json.dumps(m,indent=2,ensure_ascii=False),encoding='utf8')

