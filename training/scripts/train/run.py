"""Train, resume or evaluate locally. Run with --help for arguments."""
import argparse
from collections import Counter
import math
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import torch
from tokenizers import Tokenizer
from phytosim.data import Manifest, taxonomy, fit_environment, train_tokenizer, image_batches, text_batches
from phytosim.engine import epoch
from phytosim.models import AKM, Vision, trainable
from phytosim.validation import validate


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(state, path):
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['vision','tokenizer','pretrain','sft'])
    for name in ('manifest', 'run'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/prototype.json')
    for name in ('taxonomy','tokenizer','init'):
        parser.add_argument('--'+name, type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--evaluate', choices=['val','test'])
    parser.add_argument('--synthetic-test', action='store_true')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--prior-manifest', type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding='utf8'))
    if cfg['token_budget'] < cfg['context'] or min(cfg[k] for k in
            ('epochs','context','vision_batch','accumulation','patience')) < 1:
        parser.error('Invalid training limits')
    m = Manifest(args.manifest)
    audit = None
    if not args.synthetic_test:
        audit = validate(args.manifest, 'pretrain' if args.stage=='tokenizer' else args.stage,
                         cfg,args.taxonomy,args.prior_manifest)
    path = args.run
    path.mkdir(parents=True, exist_ok=True)
    if args.stage == 'tokenizer':
        target = path/'tokenizer.json'
        if target.exists():
            parser.error('Tokenizer output exists')
        tmp = target.with_suffix('.tmp')
        train_tokenizer(m, cfg['vocab_size']).save(str(tmp))
        if audit:
            target.with_suffix('.source.json').write_text(json.dumps(dict(manifest=audit['manifest'], tokenizer=digest(tmp))))
        os.replace(tmp,target)
        return
    if not (args.resume or args.evaluate) and any(path.iterdir()):
        parser.error('New training requires an empty run directory')
    torch.manual_seed(cfg['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    if device.type=='cuda' and 'tf32' in cfg:
        torch.backends.cuda.matmul.allow_tf32 = cfg['tf32']
        torch.backends.cudnn.allow_tf32 = cfg['tf32']
    signature = dict(stage=args.stage, manifest=digest(args.manifest), config=cfg,
                     synthetic_test=args.synthetic_test)
    metadata = {}
    if audit:
        signature['snapshot'] = audit
    if args.stage == 'vision':
        classes = taxonomy(args.taxonomy)
        if not args.synthetic_test:
            represented = {(r['crop'],r['disease']) for r in m.rows('train')}
            if represented != set(classes):
                parser.error('Training classes must match the supplied 13-crop taxonomy')
        stats = fit_environment(m)
        metadata.update(classes=classes, environment_stats=stats)
        signature['taxonomy'] = digest(args.taxonomy)
        metadata['severity_classes'] = sorted({(r['crop'], r['disease']) for r in m.rows('train')
                                                if r.get('severity') is not None})
        model = Vision(len(classes), cfg['severity_mode'])
        if cfg.get('balance')=='weighted':
            counts = Counter((r['crop'],r['disease']) for r in m.rows('train'))
            model.register_buffer('training_weights',torch.tensor([
                sum(counts.values())/(len(classes)*max(1,counts[k])) for k in classes]),persistent=False)
        def batches(split, seed=None):
            return image_batches(m, split, cfg, classes, stats, seed)
    else:
        tok = Tokenizer.from_file(str(args.tokenizer))
        if tok.get_vocab_size() > cfg['vocab_size']:
            parser.error('Tokenizer exceeds embedding size')
        signature['tokenizer'] = digest(args.tokenizer)
        if audit:
            provenance = json.loads(args.tokenizer.with_suffix('.source.json').read_text())
            expected = audit['manifest'] if args.stage=='pretrain' else audit['prior_manifest']
            if provenance != dict(manifest=expected,tokenizer=signature['tokenizer']):
                parser.error('Tokenizer source differs from validated pretraining snapshot')
        metadata['tokenizer_json'] = tok.to_str()
        model = AKM(cfg)
        if args.stage == 'sft' and not (args.resume or args.evaluate):
            if not args.init:
                parser.error('SFT requires a pretrained --init checkpoint')
            state = torch.load(args.init, map_location='cpu', weights_only=True)
            source = state['signature']
            if audit and source['manifest'] != audit['prior_manifest']:
                parser.error('Pretrained weights belong to a different pretraining snapshot')
            if (source['stage'] != 'pretrain' or source['tokenizer'] != signature['tokenizer']
                    or source['synthetic_test'] != args.synthetic_test):
                parser.error('Incompatible pretraining checkpoint')
            model.load_state_dict(state['model'])
            metadata['pretrain_sha256'] = digest(args.init)
            del state
        def batches(split, seed=None):
            return text_batches(m, split, cfg, tok, args.stage, seed)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'],fused=True if cfg.get('fused_adamw') and device.type=='cuda' else None)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and not torch.cuda.is_bf16_supported())
    first, best, stale = 0, float('inf'), 0
    records = []
    if args.resume or args.evaluate:
        name = 'best.pt' if args.evaluate or not (path/'last.pt').is_file() else 'last.pt'
        state = torch.load(path/name, map_location='cpu', weights_only=True)
        if state['signature'] != signature:
            parser.error('Manifest, config, taxonomy, tokenizer or run type differs from checkpoint')
        model.load_state_dict(state['model'])
        metadata = state['metadata']
        if args.evaluate:
            metrics = epoch(model, batches(args.evaluate), args.stage, device, 1)
            result = dict(split=args.evaluate, epoch=state['epoch'], synthetic_test=args.synthetic_test, **metrics)
            (path/f'eval-{args.evaluate}.json').write_text(json.dumps(result,indent=2))
            print(json.dumps(result))
            return
        opt.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        torch.set_rng_state(state['rng'])
        if device.type == 'cuda' and state['cuda_rng'] is not None:
            torch.cuda.set_rng_state(state['cuda_rng'])
        first, best, stale = state['epoch']+1, state['best'], state['stale']
        records = state['history']
        del state
    print(f'{device} | {trainable(model):,} trainable parameters', flush=True)
    for i in range(first, cfg['epochs']):
        if stale >= cfg['patience']:
            break
        def reporter(split):
            target = os.environ.get('PHYTOSIM_PROGRESS')
            if not target:
                return None
            total = len(m.offsets[split]) if args.stage=='vision' else (records[-1][split]['units'] if records else None)
            def update(n,elapsed,loss,accuracy):
                dest = Path(target)
                tmp = dest.with_suffix('.tmp')
                tmp.write_text(json.dumps(dict(epoch=i+1,epochs=cfg['epochs'],split=split,units=n,
                    loss=loss,accuracy=accuracy,split_eta_seconds=elapsed*(total-n)/n if total else None,
                    run_eta_at_epoch_start_seconds=records[-1]['estimated_remaining_seconds'] if records else None)))
                os.replace(tmp,dest)
            return update
        if cfg.get('lr_schedule')=='cosine':
            for group in opt.param_groups:
                group['lr'] = cfg['learning_rate']*(0.1+0.9*(1+math.cos(math.pi*i/max(1,cfg['epochs']-1)))/2)
        train = epoch(model, batches('train', cfg['seed']+i), args.stage, device, cfg['accumulation'], opt, scaler, reporter('train'))
        train['learning_rate'] = opt.param_groups[0]['lr']
        val = epoch(model, batches('val'), args.stage, device, 1,progress=reporter('val'))
        improved = val['loss'] < best
        stale = 0 if improved else stale + 1
        best = min(best, val['loss'])
        records.append(dict(epoch=i, train=train, val=val, synthetic_test=args.synthetic_test,
                            trainable_parameters=trainable(model), device=str(device),
                            estimated_remaining_seconds=(cfg['epochs']-i-1)*(train['seconds']+val['seconds'])))
        state = dict(signature=signature, metadata=metadata, model=model.state_dict(), optimizer=opt.state_dict(),
                     scaler=scaler.state_dict(), rng=torch.get_rng_state(), epoch=i, best=best, stale=stale,
                     history=records, cuda_rng=torch.cuda.get_rng_state() if device.type=='cuda' else None)
        if improved:
            save(state, path/'best.pt')
        save(state, path/'last.pt')
        tmp = path/'metrics.tmp'
        tmp.write_text(''.join(json.dumps(r)+'\n' for r in records))
        os.replace(tmp, path/'metrics.jsonl')
        print(json.dumps(records[-1]), flush=True)


if __name__ == '__main__':
    main()
