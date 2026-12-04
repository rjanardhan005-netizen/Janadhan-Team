"""Wait for stable split exports, run the first validated probe and exit. No full training."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT/'runs/first-probe'


def main():
    WORK.mkdir(parents=True,exist_ok=True)
    result = WORK/'completed.json'
    if result.exists():
        return
    print(f'First validated dataset probe waiting, PID {os.getpid()}',flush=True)
    seen = {}
    attempted = set()
    while True:
        for stage in ('pretrain','vision','sft'):
            if stage=='vision':
                files = [ROOT/'data/manifests'/name for name in
                         ('images_train.csv','images_val.csv','images_test.csv','taxonomy.json')]
            else:
                stages = ('pretrain','sft') if stage=='sft' else ('pretrain',)
                files = [ROOT/'data/processed/text'/f'{s}_{t}.jsonl' for s in stages for t in ('train','val','eval')]
            if not all(p.is_file() and p.stat().st_size for p in files):
                continue
            stamp = tuple((p.stat().st_size,p.stat().st_mtime_ns) for p in files)
            key = (stage,stamp)
            if seen.get(stage)!=stamp:
                seen[stage]=stamp
                continue
            if key in attempted:
                continue
            attempted.add(key)
            folder = WORK/(stage+'-'+hashlib.sha256(repr(stamp).encode()).hexdigest()[:12])
            folder.mkdir(exist_ok=True)
            def call(script,*args):
                return subprocess.run([sys.executable,str(HERE/script),*map(str,args)],cwd=ROOT,
                                      stdout=log,stderr=subprocess.STDOUT).returncode
            with (folder/'preflight.log').open('a',encoding='utf8') as log:
                if stage=='sft':
                    prior = folder/'pretrain.jsonl'
                    if not prior.exists() and call('adapt.py','pretrain','--output',prior):
                        continue
                    tok = folder/'tokenizer'
                    if not (tok/'tokenizer.json').exists() and call('run.py','tokenizer','--manifest',prior,'--run',tok):
                        continue
                code = call('pipeline.py',stage,'--work',folder)
            if code==0 and stamp==tuple((p.stat().st_size,p.stat().st_mtime_ns) for p in files):
                result.write_text(json.dumps(dict(stage=stage,report=str(folder/f'{stage}.probe.json')),indent=2))
                return
        time.sleep(60)


if __name__=='__main__':
    main()
