"""Prepare source-verified AKM inputs and tokenizer for the existing per-host launcher."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'src'))
from phytosim.validation import validate,file_hash


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--previous',type=Path,required=True)
    args=p.parse_args()
    work=args.work.resolve()
    work.mkdir(parents=True,exist_ok=True)
    release=ROOT/'data/manifests/SNAPSHOT_SHA256.json'
    release_hash=file_hash(release)
    snapshot=json.loads(release.read_text(encoding='utf-8-sig'))
    published={r['path']:r['sha256'].lower() for r in snapshot['files']}
    sources={f'data/processed/text/{s}_{t}.jsonl' for s in ('pretrain','sft') for t in ('train','val','eval')}
    def verify():
        if file_hash(release)!=release_hash or any(file_hash(ROOT/k)!=published[k] for k in sources):
            raise ValueError('Published snapshot does not match current text exports')
    verify()
    cfg=json.loads((ROOT/'configs/prototype.json').read_text())
    results={}
    for stage in ('pretrain','sft'):
        dest=work/(stage+'.jsonl')
        with TemporaryDirectory(dir=work) as folder:
            staged=Path(folder)/dest.name
            subprocess.run([sys.executable,str(HERE/'adapt.py'),stage,'--output',str(staged)],check=True)
            if dest.exists():
                if file_hash(staged)!=file_hash(dest):
                    raise ValueError('Existing AKM work directory belongs to different source bytes')
            else:
                staged.replace(dest)
        if file_hash(dest)!=file_hash(args.previous/dest.name):
            raise ValueError('Frozen corpus differs from preflight; use a fresh probe and tokenizer')
        results[stage]=validate(dest,stage,cfg,prior=work/'pretrain.jsonl' if stage=='sft' else None)
    tok=args.previous/'tokenizer/tokenizer.json'
    prov=tok.with_suffix('.source.json')
    if json.loads(prov.read_text())!={'manifest':results['pretrain']['manifest'],'tokenizer':file_hash(tok)}:
        raise ValueError('Tokenizer provenance mismatch')
    (work/'tokenizer').mkdir(exist_ok=True)
    for src in (tok,prov):
        dest=work/'tokenizer'/src.name
        if dest.exists() and file_hash(dest)!=file_hash(src):
            raise ValueError('Existing tokenizer differs')
        if not dest.exists():
            shutil.copyfile(src,dest)
    verify()
    receipt=dict(snapshot=snapshot['snapshot_version'],freeze_hash=release_hash,sources={k:published[k] for k in sorted(sources)},
                 stages=results,tokenizer=file_hash(tok))
    tmp=work/'frozen-akm.tmp'
    tmp.write_text(json.dumps(receipt,indent=2))
    os.replace(tmp,work/'frozen-akm.json')
    print(work,flush=True)


if __name__=='__main__':
    main()
