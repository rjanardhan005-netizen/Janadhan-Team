"""Bounded batch-size probe with whole-device memory samples. Never writes weights."""
import argparse
import gc
import itertools
import json
import subprocess
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
import torch
from tokenizers import Tokenizer
from phytosim.models import AKM, Vision
from phytosim.data import Manifest, taxonomy, fit_environment, image_batches, text_batches
from phytosim.engine import epoch
from phytosim.validation import validate


@contextmanager
def monitor():
    proc = subprocess.Popen(['nvidia-smi','-i','0','--query-gpu=memory.used,memory.total',
                             '--format=csv,noheader,nounits','-lms','100'],stdout=subprocess.PIPE,
                            text=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    samples = []
    ready = threading.Event()
    def read():
        for line in proc.stdout:
            try:
                used,total = map(int,line.split(','))
            except ValueError:
                continue
            samples.append((used,total))
            ready.set()
    thread = threading.Thread(target=read,daemon=True)
    thread.start()
    try:
        if not ready.wait(10):
            raise RuntimeError('Whole-device memory telemetry unavailable')
        yield samples
    finally:
        proc.terminate()
        proc.wait()
        thread.join()
        proc.stdout.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['vision','pretrain','sft'])
    p.add_argument('--manifest',type=Path)
    p.add_argument('--synthetic-test',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--taxonomy',type=Path)
    p.add_argument('--prior-manifest',type=Path)
    p.add_argument('--tokenizer',type=Path)
    p.add_argument('--config',type=Path,default=ROOT/'configs/prototype.json')
    args = p.parse_args()
    if bool(args.manifest)==args.synthetic_test:
        p.error('Choose a real manifest or --synthetic-test')
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        p.error('This batch probe requires the single RTX laptop GPU')
    cfg = json.loads(args.config.read_text())
    if 'tf32' in cfg:
        torch.backends.cuda.matmul.allow_tf32=cfg['tf32']
        torch.backends.cudnn.allow_tf32=cfg['tf32']
    m = Manifest(args.manifest) if args.manifest else None
    audit = validate(args.manifest,args.stage,cfg,args.taxonomy,args.prior_manifest) if m else None
    torch.manual_seed(cfg['seed'])
    vision = args.stage=='vision'
    if vision:
        classes = taxonomy(args.taxonomy) if m else list(range(26))
        stats = fit_environment(m) if m else None
    elif m:
        tok = Tokenizer.from_file(str(args.tokenizer))
    field = 'vision_batch' if vision else 'token_budget'
    base = cfg[field]
    results = []
    for size in sorted({max(1 if vision else cfg['context'],base//2),base,base*2}):
        gc.collect()
        torch.cuda.empty_cache()
        local = dict(cfg)
        local[field] = size
        local['accumulation'] = max(1,round(cfg['accumulation']*base/size))
        device = torch.device('cuda')
        def batches():
            if m:
                if vision:
                    return image_batches(m,'train',local,classes,stats,cfg['seed'])
                return text_batches(m,'train',local,tok,args.stage,cfg['seed'])
            if vision:
                batch = (torch.randn(size,3,cfg['vision_size'],cfg['vision_size']),torch.randn(size,8),
                         torch.ones(size,8,dtype=torch.bool),torch.randint(26,(size,)),torch.full((size,),float('nan')))
            else:
                shape = (size//cfg['context'],cfg['context'])
                batch = tuple(torch.randint(cfg['vocab_size'],shape) for _ in range(2))
            return itertools.repeat(batch)
        def trial():
            model = (Vision(len(classes),cfg['severity_mode']) if vision else AKM(cfg)).to(device)
            opt = torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],fused=True if cfg.get('fused_adamw') else None)
            scaler = torch.amp.GradScaler('cuda',enabled=not torch.cuda.is_bf16_supported())
            for steps in (1,6):
                metrics = epoch(model,itertools.islice(batches(),steps*local['accumulation']),
                                args.stage,device,local['accumulation'],opt,scaler)
            return metrics
        with monitor() as samples:
            free = samples[0][1]-samples[0][0]
            previous = results[-1] if results else {}
            if free < 768 + 2*previous.get('cuda_peak_reserved_mib',0):
                break
            try:
                metrics = trial()
            except torch.cuda.OutOfMemoryError:
                results.append(dict(size=size,oom=True))
                break
        peak = max(x[0] for x in samples)
        results.append(dict(size=size,accumulation=local['accumulation'],units=metrics['units'],
                            units_per_second=metrics['units_per_second'],cuda_peak_reserved_mib=metrics['cuda_peak_reserved_mib'],
                            sampled_board_peak_mib=peak,board_total_mib=samples[0][1],samples=len(samples),
                            headroom_mib=samples[0][1]-peak))
        if results[-1]['headroom_mib']<768:
            break
    safe = [r for r in results if r.get('headroom_mib',0)>=768]
    selected = max(safe,key=lambda r:r['units_per_second']) if safe else None
    result = dict(stage=args.stage,synthetic_test=args.synthetic_test,snapshot=audit,
                  field=field,candidates=results,selected=selected)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    tmp = args.output.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=2))
    tmp.replace(args.output)
    print(json.dumps(result))
    if not selected:
        raise SystemExit('No candidate with sufficient measured headroom')


if __name__=='__main__':
    main()
