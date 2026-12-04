"""One-step synthetic CUDA parity check for the optional fused AdamW/TF32 candidate."""
import argparse
import json
import sys
from pathlib import Path
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from phytosim.models import Vision


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    torch.manual_seed(417)
    initial=Vision(108).state_dict()
    x=torch.randn(4,3,224,224,device='cuda')
    env=torch.zeros(4,8,device='cuda')
    mask=torch.zeros_like(env,dtype=torch.bool)
    y=torch.arange(4,device='cuda')
    trials=[]
    for candidate in (False,True):
        torch.backends.cuda.matmul.allow_tf32=candidate
        torch.backends.cudnn.allow_tf32=candidate
        model=Vision(108).cuda()
        model.load_state_dict(initial)
        opt=torch.optim.AdamW(model.parameters(),lr=.0003,fused=candidate)
        torch.manual_seed(101)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            cnn,fused,_=model(x,env,mask)
            loss=(F.cross_entropy(cnn,y)+F.cross_entropy(fused,y))/2
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        params=torch.cat([t.detach().cpu().flatten() for t in model.parameters()])
        if not torch.isfinite(params).all():
            raise ValueError('Nonfinite parameter')
        trials.append((float(loss.detach()),params))
    delta=(trials[1][1]-trials[0][1]).abs()
    a.output.write_text(json.dumps(dict(synthetic_test=True,baseline_loss=trials[0][0],candidate_loss=trials[1][0],
                        mean_abs_parameter_difference=float(delta.mean()),max_abs_parameter_difference=float(delta.max())),indent=2))


if __name__=='__main__':
    main()
