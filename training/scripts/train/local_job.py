"""Local-only persistent job with live hardware telemetry, logs and checkpoint recovery."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import socket
import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def atomic(path,obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj),encoding='utf8')
    os.replace(temp,path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage',choices=['vision','pretrain','sft'])
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--train',action='store_true')
    args = p.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True,exist_ok=True)
    import msvcrt
    lock = (work/'job.lock').open('ab')
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    cfg = json.loads((ROOT/'configs/prototype.json').read_text())
    out = work/(args.stage+'-run')
    if args.stage=='vision':
        snap = ROOT/'snapshot'
        audit = json.loads((snap/'validation.json').read_text())
        if audit['kind']!='final':
            raise ValueError('Benchmark-only release cannot train')
        tuned = work/'selected.json'
        if not tuned.exists():
            probe = json.loads((work/'probe.json').read_text())
            if probe['snapshot']!=audit['validation'] or probe['synthetic_test']:
                raise ValueError('Benchmark belongs to a different snapshot')
            cfg['vision_batch'] = probe['selected']['size']
            cfg['accumulation'] = probe['selected']['accumulation']
            atomic(tuned,cfg)
        base = [sys.executable,str(HERE/'run.py'),'vision','--manifest',str(snap/'vision.jsonl'),
                '--taxonomy',str(snap/'vision.taxonomy.json'),'--config',str(tuned),'--run',str(out)]
        resume = any((out/p).is_file() for p in ('best.pt','last.pt'))
        commands = [base+(['--resume'] if resume else []),base+['--evaluate','test']]
        commands.append([sys.executable,str(HERE/'vision_research.py'),'--checkpoint',str(out/'best.pt'),
                         '--manifest',str(snap/'vision.jsonl'),'--taxonomy',str(snap/'vision.taxonomy.json'),
                         '--output',str(work/'evaluation')])
    else:
        commands = [[sys.executable,str(HERE/'pipeline.py'),args.stage,'--work',str(work)]+
                    (['--train'] if args.train else [])]
    stop = threading.Event()
    atomic(work/'job-state.json',dict(stage=args.stage,state='running',time=time.time(),pid=os.getpid()))
    live = work/'progress.json'
    def monitor():
        while not stop.is_set():
            sample = dict(time=time.time(),stage=args.stage,host=socket.gethostname(),
                          system_cpu_pct=psutil.cpu_percent(),available_ram_mib=psutil.virtual_memory().available/2**20)
            try:
                values = subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw',
                    '--format=csv,noheader,nounits'],text=True,timeout=8).strip().split(', ')
                sample['gpu'] = dict(zip(('temperature_c','utilization_pct','used_mib','total_mib','power_w'),values))
                if live.exists():
                    sample['training'] = json.loads(live.read_text())
                atomic(work/'status.json',sample)
                with (work/'telemetry.jsonl').open('a') as f:
                    f.write(json.dumps(sample)+'\n')
            except (ValueError,OSError,subprocess.SubprocessError) as exc:
                print('Telemetry:',exc,flush=True)
            stop.wait(5)
    thread = threading.Thread(target=monitor,daemon=True)
    thread.start()
    result = 'interrupted'
    try:
        with (work/'training.log').open('a',encoding='utf8') as log:
            for cmd in commands:
                subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,
                               env=dict(os.environ,PHYTOSIM_PROGRESS=str(live),PYTHONUNBUFFERED='1'))
        result = 'complete'
    finally:
        stop.set()
        thread.join(timeout=10)
        atomic(work/'job-state.json',dict(stage=args.stage,state=result,time=time.time()))
        lock.close()


if __name__=='__main__':
    main()
