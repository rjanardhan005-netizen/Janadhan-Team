"""Evaluate a trusted vision checkpoint. Fit temperature and abstention threshold on val only."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
import torch
from PIL import Image
from torch.nn import functional as F
from phytosim.data import image_batches, Manifest
from phytosim.models import Vision
from phytosim.validation import validate, file_hash


def classification(scores,labels,classes):
    k = len(classes)
    mat = torch.bincount(labels*k+scores.argmax(1),minlength=k*k).reshape(k,k)
    tp = mat.diag()
    support = mat.sum(1)
    precision = tp/mat.sum(0).clamp_min(1)
    recall = tp/support.clamp_min(1)
    f1 = 2*tp/(support+mat.sum(0)).clamp_min(1)
    per_crop = {}
    for crop in sorted({c for c,d in classes}):
        rows = [i for i,p in enumerate(classes) if p[0]==crop]
        n = int(support[rows].sum())
        per_crop[crop] = dict(n=n,joint_accuracy=float(tp[rows].sum()/n) if n else None)
    return dict(confusion=mat.tolist(),accuracy=float(tp.sum()/len(labels)),
                macro_f1_supported=float(f1[support>0].mean()),per_crop=per_crop,
                per_class=[dict(crop=c,disease=d,n=int(support[i]),precision=float(precision[i]),
                                recall=float(recall[i]),f1=float(f1[i])) for i,(c,d) in enumerate(classes)])


def gradcam(model,batch,path):
    model.zero_grad(set_to_none=True)
    activations=[]
    handle=model.cnn.features[-1].register_forward_hook(lambda m,i,o: activations.append(o))
    try:
        logits=model(*(x[:1] for x in batch[:3]))[1]
        feat=activations[0]
        grad=torch.autograd.grad(logits.max(),feat)[0]
        heat=(feat*grad.mean((2,3),keepdim=True)).sum(1,keepdim=True).relu()
        h=F.interpolate(heat,size=batch[0].shape[2:],mode='bilinear',align_corners=False)[0,0]
        h=(h/h.max().clamp_min(1e-9)).detach().cpu()
        rgb=batch[0][0].detach().cpu()*torch.tensor([.229,.224,.225])[:,None,None]+torch.tensor([.485,.456,.406])[:,None,None]
        rgb=(rgb*(1-.45*h)+torch.tensor([1.,0.,0.])[:,None,None]*.45*h).clamp(0,1)
        Image.fromarray((255*rgb.permute(1,2,0)).byte().numpy()).save(path)
    finally:
        handle.remove()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('checkpoint','manifest','taxonomy','output'):
        p.add_argument('--'+k,required=True,type=Path)
    a=p.parse_args()
    state=torch.load(a.checkpoint,weights_only=True,map_location='cpu')
    sig=state['signature']
    cfg=sig['config']
    if validate(a.manifest,'vision',cfg,a.taxonomy)!=sig.get('snapshot'):
        raise ValueError('Checkpoint and evaluation snapshot differ')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    meta=state['metadata']
    classes=meta['classes']
    model=Vision(len(classes),cfg['severity_mode']).to(device).eval()
    model.load_state_dict(state['model'])
    m=Manifest(a.manifest)
    a.output.mkdir(parents=True,exist_ok=True)
    times=[]
    def collect(split):
        records=[]
        for i,b in enumerate(image_batches(m,split,cfg,classes,meta['environment_stats'])):
            b=[x.to(device) for x in b]
            if split=='test' and i==0:
                gradcam(model,b,a.output/'gradcam-first-test.png')
            if device.type=='cuda':
                torch.cuda.synchronize()
            start=time.perf_counter()
            with torch.inference_mode():
                cnn,fused,sev=model(*b[:3])
            if device.type=='cuda':
                torch.cuda.synchronize()
            if split=='test':
                times.append((time.perf_counter()-start,len(b[3])))
            records.append(tuple(x.cpu() for x in (cnn,fused,b[3],b[2].any(-1),sev,b[4])))
        return tuple(map(torch.cat,zip(*records)))
    _,val,y,_,_,_=collect('val')
    temperatures=torch.logspace(-1,1,61)
    t=float(min(temperatures,key=lambda t:F.cross_entropy(val/t,y).item()))
    confidence=(val/t).softmax(-1).amax(-1)
    threshold=float(torch.quantile(confidence,.05))
    cnn,fused,y,paired,estimate,sev=collect('test')
    probs=(fused/t).softmax(-1)
    accepted=probs.amax(-1)>=threshold
    valid=sev.isfinite()
    result=dict(classes=classes,temperature=t,threshold=threshold,
                calibration_policy='5th percentile of known validation confidence',
                coverage=float(accepted.float().mean()),
                accepted_accuracy=float((fused.argmax(1)[accepted]==y[accepted]).float().mean()) if accepted.any() else None,
                cnn=classification(cnn,y,classes),fusion=classification(fused,y,classes),
                test_nll_before=float(F.cross_entropy(fused,y)),test_nll_after=float(F.cross_entropy(fused/t,y)),
                paired_count=int(paired.sum()),severity_count=int(valid.sum()),
                inference_ms_per_image=1000*sum(v for v,n in times)/sum(n for v,n in times))
    if valid.any():
        result['severity_accuracy' if cfg['severity_mode']=='grade' else 'severity_mae']=float(
            (estimate[valid].argmax(-1)==sev[valid]).float().mean() if cfg['severity_mode']=='grade'
            else (estimate[valid]-sev[valid]).abs().mean())
    if paired.any():
        result['paired_comparison']={k:classification(v[paired],y[paired],classes)['accuracy']
                                      for k,v in [('image_only',cnn),('fused',fused)]}
    (a.output/'evaluation.json').write_text(json.dumps(result,indent=2))
    (a.output/'calibration.json').write_text(json.dumps(dict(checkpoint=file_hash(a.checkpoint),
        temperature=t,threshold=threshold)))
    with (a.output/'confusion.csv').open('w',newline='') as f:
        w=csv.writer(f)
        names=['__'.join(pair) for pair in classes]
        w.writerow(['actual/predicted',*names])
        w.writerows([[name,*row] for name,row in zip(names,result['fusion']['confusion'])])


if __name__=='__main__':
    main()
