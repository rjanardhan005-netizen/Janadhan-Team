"""Score the original checkpoint's cached inference. Never fits or selects a model."""
from pathlib import Path
from collections import Counter
import csv
import json
import sys

import torch
from forensics import APP, HERE, sha, stage
sys.path.insert(0, str(APP / 'src'))
from phytosim_v2.losses import compute_ordinal_metrics


def score(p, y):
    pred = p.argmax(1)
    cm = torch.bincount(y*5 + pred, minlength=25).reshape(5, 5)
    support = cm.sum(1)
    f1 = 2 * cm.diag().double() / (support + cm.sum(0)).clamp_min(1)
    result = compute_ordinal_metrics(p, y)
    result.update(confusion_true_rows=cm.tolist(),
                  recall=[float(v)/int(n) if n else None for v,n in zip(cm.diag(),support)],
                  macro_f1_true_supported=float(f1[support>0].mean()),
                  hard_stage_mae=float((pred-y).double().abs().mean()))
    return result


def run(path):
    torch.set_num_threads(1)
    cache = torch.load(HERE/'training_test.pt',map_location='cpu',weights_only=True)
    assert cache['manifest'] == sha(path)
    assert cache['checkpoint'] == sha(APP/'models/cvddm/best.pt')
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    assert [r['id'] for r in rows] == cache['ids']
    assert [stage(r) if stage(r) is not None else -1 for r in rows] == cache['target'].tolist()
    assert [tuple(cache['classes'][i]) for i in cache['label'].tolist()] == [(r['crop'],r['disease']) for r in rows]
    p,y = cache['severity_probs'],cache['target']
    raw = cache['severity_cum_logits']
    # Independent reconstruction in double precision, including the trained epsilon.
    x = raw.double()
    q = torch.sigmoid(x[:,:1] - torch.cat([torch.zeros_like(x[:,:1]),
                      (torch.logaddexp(x[:,1:], torch.zeros_like(x[:,1:])) + 1e-4).cumsum(1)],1))
    reconstructed = torch.cat([1-q[:,:1],q[:,:-1]-q[:,1:],q[:,-1:]],1)
    assert torch.isfinite(p).all() and (p>=0).all()
    assert torch.allclose(reconstructed.sum(1),torch.ones(len(y),dtype=torch.double))
    archive=json.loads((APP/'research/benchmarks/cvddm_eval_test.json').read_text())
    cls = cache['disease_logits'].argmax(1)
    report = dict(checkpoint=cache['checkpoint'], test_manifest=cache['manifest'],
                  precision=cache['precision'], disease_count=len(y),
                  disease_accuracy=float((cls==cache['label']).double().mean()),
                  decoder_double_max_abs_diff=float((p.double()-reconstructed).abs().max()),
                  decoder_double_argmax_differences=int((p.argmax(1)!=reconstructed.argmax(1)).sum()))
    for name,keep in [('valid',y>=0),('graded_diseased',y>0),
                      ('cotton', (y>0)&torch.tensor([r['crop']=='cotton' for r in rows])),
                      ('rice', (y>0)&torch.tensor([r['crop']=='rice' for r in rows]))]:
        report[name]=score(p[keep],y[keep])
    report['delta_vs_archive']={k:report['valid'][k]-v for k,v in archive['severity_5stage'].items()}
    report['delta_vs_archive']['disease_accuracy']=report['disease_accuracy']-archive['track2_108']['accuracy']
    report['ungraded_diseased_prediction_counts_only']=dict(Counter(p[y<0].argmax(1).tolist()))
    report['healthy_prediction_counts']=dict(Counter(p[y==0].argmax(1).tolist()))
    return report


if __name__=='__main__':
    results=run(Path(sys.argv[1]))
    (HERE/'forensics_benchmark.json').write_text(json.dumps(results,indent=2)+'\n')
    print(results)
