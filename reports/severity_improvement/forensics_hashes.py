"""Verify processed image hashes independently of model evaluation."""
import csv
import hashlib
import json
from pathlib import Path
import sys

def verify(path):
    changed = []
    count = 0
    with path.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            p = path.parents[2] / r['image']
            count += 1
            with p.open('rb') as data:
                if hashlib.file_digest(data,'sha256').hexdigest()!=r['processed_sha256']:
                    changed.append(r['id'])
    return {'count':count, 'mismatches':changed}

if __name__=='__main__':
    result=verify(Path(sys.argv[1]).resolve())
    Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['count'],len(result['mismatches']))
