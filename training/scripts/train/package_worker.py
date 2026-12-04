"""Build a portable, hash-checked real vision benchmark or final training snapshot."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from phytosim.data import ENV
from phytosim.validation import validate, file_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--final-snapshot',action='store_true',help='Use only after the producer declares the final freeze')
    a = p.parse_args()
    dest = a.output.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    inputs = ROOT/'data/manifests'
    snap = dest/'snapshot'
    snap.mkdir()
    manifests = [inputs/f'images_{s}.csv' for s in ('train','val','test')]
    tax = inputs/'taxonomy.json'
    identity = {p.name:file_hash(p) for p in [*manifests,tax]}
    shutil.copy2(tax,snap/'vision.taxonomy.json')
    seen = set()
    with (snap/'vision.jsonl').open('w',encoding='utf8') as out:
        for split,manifest in zip(('train','val','test'),manifests):
            counts = Counter()
            with manifest.open(encoding='utf-8-sig',newline='') as f:
                for r in csv.DictReader(f):
                    key = (r['crop'],r['disease'],bool(r['severity']))
                    if not a.final_snapshot and counts[key] >= (4 if split=='train' else 1):
                        continue
                    counts[key] += 1
                    if r['split']!=split or r['id'] in seen:
                        raise ValueError('Bad split or repeated id: '+r['id'])
                    seen.add(r['id'])
                    original = (ROOT/r['image']).resolve(strict=True)
                    relative = original.relative_to((ROOT/'data/processed/images').resolve())
                    target = snap/'images'/relative
                    target.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(original,target)
                    if file_hash(target)!=r['processed_sha256']:
                        raise ValueError('Processed hash mismatch: '+r['id'])
                    r.update(image=target.relative_to(snap).as_posix(),group=r['dup_group_id'],
                             severity=r['severity'] or None,env={k:float(r[k]) for k in ENV if r.get(k)})
                    out.write(json.dumps(r)+'\n')
    cfg = json.loads((ROOT/'configs/prototype.json').read_text())
    audit = validate(snap/'vision.jsonl','vision',cfg,snap/'vision.taxonomy.json')
    if identity != {p.name:file_hash(p) for p in [*manifests,tax]}:
        raise ValueError('Source manifests changed during copy')
    (snap/'validation.json').write_text(json.dumps(dict(kind='final' if a.final_snapshot else 'benchmark',
        source=identity,validation=audit,images=len(seen)),indent=2))
    for pattern in ('requirements.txt','src/phytosim/*.py','scripts/train/*.py','scripts/train/worker/*.ps1',
                    'configs/prototype.json','scripts/train/worker/README.md'):
        for source in ROOT.glob(pattern):
            target = dest/source.relative_to(ROOT)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,target)
    index = {p.relative_to(dest).as_posix():file_hash(p) for p in sorted(dest.rglob('*')) if p.is_file()}
    (dest/'SHA256.json').write_text(json.dumps(index,indent=2))
    print(f'{len(seen)} validated images; {len(index)} payload files: {dest}',flush=True)


if __name__=='__main__':
    main()
