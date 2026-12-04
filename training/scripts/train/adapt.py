"""Adapt Antigravity's split exports into immutable trainer manifests outside data/."""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from phytosim.data import ENV, Manifest, severity, taxonomy

CROPS = set('apple chilli corn cotton grape groundnut orange peach potato rice soybean strawberry tomato'.split())


def require(row, *keys):
    for k in keys:
        if row.get(k):
            return row[k]
    raise ValueError('Missing required field: ' + ' / '.join(keys))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['vision','pretrain','sft'])
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--image-field')
    p.add_argument('--group-field',help='Trusted plant/document group field in the supplied export')
    p.add_argument('--severity-csv',type=Path,help='Reviewed annotations keyed by id or image_id')
    args = p.parse_args()
    dest = args.output
    dest.parent.mkdir(parents=True,exist_ok=True)
    taxpath = dest.with_suffix('.taxonomy.json')
    if dest.exists() or (args.stage=='vision' and taxpath.exists()):
        p.error('Choose a fresh output path')
    tmp = dest.with_suffix(dest.suffix+'.partial')
    classes = set()
    observed = set()
    annotations = {}
    if args.severity_csv:
        with args.severity_csv.open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                uid = require(row,'id','image_id')
                if uid in annotations:
                    raise ValueError('Duplicate severity annotation: '+uid)
                annotations[uid] = row
    with tmp.open('w',encoding='utf8') as out:
        for split in ('train','val','test'):
            if args.stage=='vision':
                path = args.root/'data/manifests'/f'images_{split}.csv'
            else:
                suffix = 'eval' if split=='test' else split
                path = args.root/'data/processed/text'/f'{args.stage}_{suffix}.jsonl'
            with path.open(encoding='utf-8-sig',newline='') as f:
                rows = csv.DictReader(f) if args.stage=='vision' else map(json.loads,f)
                for original in rows:
                    row = dict(original)
                    if row.get('split') and row['split'] not in (split, 'eval' if split=='test' else split):
                        raise ValueError(f'Conflicting split declaration in {path}')
                    row['id'] = require(row,'id','image_id')
                    keys = ('dup_group_id',) if args.stage=='vision' else ('document_id','url')
                    row['group'] = require(row,*( [args.group_field] if args.group_field else ('group',*keys)))
                    row['split'] = split
                    if args.stage=='vision':
                        field = [args.image_field] if args.image_field else ['image','image_path','relative_path','path','filepath']
                        image = args.root / require(row,*field)
                        if not image.is_file():
                            raise FileNotFoundError(image)
                        row['image'] = str(image.resolve())
                        pair = (require(row,'crop'),require(row,'disease'))
                        observed.add(pair)
                        if split=='train':
                            classes.add(pair)
                        if row['id'] in annotations:
                            ann = annotations.pop(row['id'])
                            for k in ('crop','disease','split','severity','severity_kind','severity_source'):
                                if ann.get(k) and row.get(k) and row[k]!=ann[k]:
                                    raise ValueError(f'Conflicting annotation {k} at {row["id"]}')
                            row.update({k:ann[k] for k in ('severity','severity_kind','severity_source')})
                        if row.get('severity'):
                            kind = require(row,'severity_kind')
                            if kind != 'source_grade':
                                row['severity'] = float(row['severity'])
                            severity(row,'grade' if kind=='source_grade' else 'fraction')
                        else:
                            row['severity'] = None
                        row['env'] = {k:float(row[k]) for k in ENV if row.get(k)}
                    elif args.stage=='sft':
                        row['prompt'] = '\n'.join(filter(None,[require(row,'instruction'),row.get('input')]))
                        row['response'] = require(row,'output')
                    else:
                        require(row,'text')
                    out.write(json.dumps(row,ensure_ascii=False)+'\n')
    Manifest(tmp)
    if annotations:
        raise ValueError('Severity CSV contains unmatched image IDs')
    if args.stage=='vision':
        if {c for c,d in classes} != CROPS or observed != classes:
            raise ValueError('Verify 13-crop training coverage and classes absent from train')
        mapping = {c: sorted(d for crop,d in classes if crop==c) for c in sorted(CROPS)}
        exported = args.root/'data/manifests/taxonomy.json'
        if exported.exists() and taxonomy(exported) != sorted(classes):
            raise ValueError('Exported taxonomy disagrees with split manifests')
        taxpath.write_text(json.dumps(mapping,indent=2))
        taxonomy(taxpath)
    tmp.rename(dest)
    print(dest)


if __name__ == '__main__':
    main()
