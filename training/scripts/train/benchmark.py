"""Synthetic compute benchmark. No dataset or scientific evaluation."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
import torch
from phytosim.engine import epoch
from phytosim.models import AKM, Vision, trainable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--steps', type=int, default=3)
    parser.add_argument('--classes', type=int, default=26)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(417)
    cfg = json.loads((ROOT/'configs/prototype.json').read_text())
    device = torch.device('cpu' if args.cpu or not torch.cuda.is_available() else 'cuda')
    results = {}
    for stage in ('vision','pretrain'):
        if stage == 'vision':
            model = Vision(args.classes)
            b = cfg['vision_batch']
            batch = (torch.randn(b,3,224,224), torch.randn(b,8), torch.rand(b,8)>.2,
                     torch.randint(args.classes,(b,)), torch.full((b,),float('nan')))
        else:
            model = AKM(cfg)
            dims = (cfg['token_budget']//cfg['context'], cfg['context'])
            batch = tuple(torch.randint(cfg['vocab_size'],dims) for _ in range(2))
        model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'])
        scaler = torch.amp.GradScaler('cuda',enabled=device.type=='cuda' and not torch.cuda.is_bf16_supported())
        def run(count):
            return epoch(model, (batch for _ in range(count * cfg['accumulation'])), stage,
                         device, cfg['accumulation'], opt, scaler)
        run(1)
        metrics = run(args.steps)
        results[stage] = {key:metrics[key] for key in ('units','seconds','units_per_second',
                           'sampled_rss_mib','cuda_peak_allocated_mib','cuda_peak_reserved_mib')}
        results[stage]['trainable_parameters'] = trainable(model)
        del opt, model
        if device.type=='cuda':
            torch.cuda.empty_cache()
    result = dict(synthetic_compute_test=True, device=torch.cuda.get_device_name() if device.type=='cuda' else 'cpu',
                  torch=str(torch.__version__), vision_classes=args.classes, optimizer_steps=args.steps,
                  config=cfg, results=results)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__ == '__main__':
    main()
