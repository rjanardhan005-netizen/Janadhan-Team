"""Run or resume one real-data workflow after Antigravity publishes final splits."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def source_identity(stage):
    root=HERE.parents[1]/'data'
    paths=([root/'manifests'/f'images_{s}.csv' for s in ('train','val','test')] if stage=='vision'
           else [root/'processed/text'/f'{stage}_{s}.jsonl' for s in ('train','val','eval')])
    hashes={}
    for p in paths:
        with p.open('rb') as f:
            hashes[p.name]=hashlib.file_digest(f,'sha256').hexdigest()
    return hashes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['vision','pretrain','sft'])
    p.add_argument('--work',type=Path,required=True,help='Dedicated directory for this dataset version')
    p.add_argument('--train',action='store_true',help='Continue into full training after snapshot checks and probe')
    p.add_argument('--group-field')
    p.add_argument('--severity-csv',type=Path)
    p.add_argument('--image-field')
    p.add_argument('--config',type=Path,default=HERE.parents[1]/'configs/prototype.json')
    args = p.parse_args()
    args.work.mkdir(parents=True,exist_ok=True)
    manifest = args.work/f'{args.stage}.jsonl'
    def call(script,*flags):
        subprocess.run([sys.executable,str(HERE/script),*map(str,flags)],check=True)
    if not manifest.exists():
        before=source_identity(args.stage)
        flags = []
        for k in ('group_field','severity_csv','image_field'):
            if value := getattr(args,k):
                flags.extend(['--'+k.replace('_','-'),value])
        # Publish only after checking that the producer files stayed stable throughout adaptation.
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=args.work) as staging:
            staged=Path(staging)/manifest.name
            call('adapt.py',args.stage,'--output',staged,*flags)
            if before!=source_identity(args.stage):
                raise ValueError('Producer exports changed during adaptation; retry on the frozen snapshot')
            if args.stage=='vision':
                staged.with_suffix('.taxonomy.json').replace(manifest.with_suffix('.taxonomy.json'))
            (args.work/f'{args.stage}.sources.json').write_text(json.dumps(before,indent=2))
            staged.replace(manifest)
    common = ['--manifest',manifest,'--config',args.config]
    tokenpath = args.work/'tokenizer/tokenizer.json'
    if args.stage=='pretrain' and not tokenpath.exists():
        call('run.py','tokenizer',*common,'--run',tokenpath.parent)
    out = args.work/(args.stage+'-run')
    flags = (['--taxonomy',manifest.with_suffix('.taxonomy.json')] if args.stage=='vision'
             else ['--tokenizer',tokenpath])
    if args.stage=='sft':
        flags.extend(['--prior-manifest',args.work/'pretrain.jsonl'])
    probe = args.work/f'{args.stage}.probe.json'
    # Preserve the selected config across resume so optimizer behavior stays identical.
    tuned = args.work/f'{args.stage}.training-config.json'
    recovering = (out/'last.pt').exists() or (out/'best.pt').exists()
    if not (recovering and tuned.exists()):
        call('probe.py',args.stage,*common,*flags,'--output',probe)
        result = json.loads(probe.read_text())
        cfg = json.loads(args.config.read_text())
        cfg[result['field']] = result['selected']['size']
        cfg['accumulation'] = result['selected']['accumulation']
        tuned.write_text(json.dumps(cfg,indent=2))
    if not args.train:
        return
    if args.stage=='sft':
        flags.extend(['--init',args.work/'pretrain-run/best.pt'])
    common = ['--manifest',manifest,'--config',tuned]
    call('run.py',args.stage,*common,'--run',out,*flags,*(['--resume'] if recovering else []))
    call('run.py',args.stage,*common,'--run',out,*flags,'--evaluate','test')


if __name__ == '__main__':
    main()
