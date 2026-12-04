from audit_publish import *
import hashlib
def norm(t):return ' '.join(t.lower().split())
docs=lines('data/rag/documents.jsonl')
qs=lines('data/rag/eval_questions.jsonl')
expected={d for q in qs for d in q['expected_doc_ids']}
bytext=collections.defaultdict(set)
for d in docs:bytext[norm(d['evidence_text'])].add(d['doc_id'])
matches=set();hitrows=0
from audit_measure import rows
for row in rows('data/processed/sft_v2/sft_train.jsonl'):
    a=norm(row['tgt_text']);ids=bytext.get(a,set())
    if ids:matches.update(ids);hitrows+=1
study=list(csv.DictReader(open('data/manifests/dpsm_progression_studies.csv',encoding='utf-8-sig')))
extra=f"The retrieval corpus has {len(docs):,} records. Of {len(expected)} unique expected evidence IDs in registered test questions, {len(matches & expected)} have evidence text that exactly matches a normalized SFT training answer. In total {hitrows:,} training answers match a complete evidence record. This tests answer/evidence reuse, which an exact question-string comparison misses. It does not establish that the evaluation prompts themselves were trained on."
chap[6][1].append(extra)
chap[14][1].append('The packing helper defaults to 120 evidence words. The final gate scores shared answer/evidence vocabulary. A contradictory answer can reuse the same words; attached source IDs alone do not establish entailment. In the saved 11-turn chat probe the wrapper rejected nine turns and returned retrieved evidence twice. It returned zero accepted AKM-generated answers.')
chap[16][1].append('Integration defect found by tracing the live code path: app/streamlit_app.py:140–145 always constructs phytosim.inference.Predictor. Its constructor requires signature and metadata and instantiates only v1 Vision or v1 AKM (src/phytosim/inference.py:13–37). Filename discovery nevertheless offers v2 AKM paths. The v2 training checkpoint contract uses config and model state. The displayed picker therefore does not establish a usable v2 chat or hybrid-vision loader. Demonstrate the synchronized v2 result offline or provide a separately tested matching adapter.')
chap[15][1].append('The study manifest lists '+', '.join(x['crop']+' '+x['study_id'].replace('zenodo_','')+' ('+x['n_observations']+')' for x in study)+'. Counts are registry observations; denominators include repeated visits, summaries and ordinal phenotypes. Splitting arbitrary rows as independent examples would inflate precision.')
chap[19][1].append('A separate DINO benchmark on the earlier vision implementation selected batch 8 × accumulation 2, recorded 112.31 images/s and sampled peak board memory of 1,530 MiB. That value cannot predict the B3 hybrid training footprint. The failed-run benchmark used the RTX 4050 and CUDA BF16, while the stable run uses a changed attention path.')
chap[12][1].append('Static mask and encoder sensitivity checks, the 100-step overfit check and 500/1,000/2,000-step evaluation gates have records. The 5,000-step gate, 10,000-step gate and a full repaired epoch were beyond the audit cutoff. Bounded validation uses at most 120 batches. A finite loss or falling mean norm cannot exclude rare head-specific attention saturation.')
chap[28][1].append('The recorded SFT train split includes %.1f%% boxed answers. A worked check on the seed-density example gives 180,000/(0.94×0.85)≈225,282 seeds; the arithmetic agrees. Generic farm advice and unsourced product recommendations are outside a diagnostic factual pass. Source affiliation, lexical similarity and an answer containing a citation are insufficient to assign an overall factual accuracy.'%(100*11244/31522))
for k in [14,18,26]:
    pass
writepart('RAG_OVERLAP.md','Question and evidence reuse',extra)
# A measurement trace for the supported worker utilization series.
os.environ['MPLCONFIGDIR']=str(O/'render-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
tt=lines('runs/received/DINO/PhytoSim-PaperCVDDM-01/telemetry.jsonl')
pts=[(x['time'],list(map(float,x['gpu_csv'].split(',')))) for x in tt if x.get('gpu_csv') and 'N/A' not in x['gpu_csv']]
fig,ax=plt.subplots(1,2,figsize=(8,2.6))
for a,j,label in zip(ax,[1,0],['GPU utilization (%)','GPU temperature (°C)']):
    a.plot([(t-pts[0][0])/3600 for t,_ in pts],[z[j] for _,z in pts],color='#126778',linewidth=.7);a.set(xlabel='Hours in DINO sampling window',ylabel=label)
fig.tight_layout();fig.savefig(O/'figures'/'worker.png',dpi=130);plt.close()
