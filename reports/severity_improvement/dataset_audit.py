"""Run from PhytoSim-AI with read-only access to the original sibling data tree."""
import csv, json, hashlib, os, zipfile
from collections import Counter, defaultdict
from pathlib import Path

data=Path('../data')
images=data/'raw/images'
out=Path(__file__).parent
def rows(name):
    with (data/'manifests'/name).open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)
def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()
annotations={a['id']: a for a in rows('severity_annotations.csv')}
seen={k:{} for k in ('id','dup_group_id','sha256','processed_sha256','dhash')}
cross={k:set() for k in seen}
totals=defaultdict(Counter)
grades=defaultdict(Counter)
bad=[]
tomato={}
for split in ['train','val','test']:
    for r in rows('images_'+split+'.csv'):
        assert r['split']==split
        for key,values in seen.items():
            v=r[key]
            if v and values.setdefault(v,split)!=split:
                cross[key].add(v)
        if r['crop']=='tomato':
            tomato[r['sha256']]=(split,r['disease'])
        if r['severity']:
            a=annotations.pop(r['id'])
            assert all(r[k]==v for k,v in a.items())
            grades['/'.join([split,r['crop'],r['disease']])][r['severity']]+=1
            path=Path('..')/r['image']
            if not path.is_file() or digest(path)!=r['processed_sha256']:
                bad.append(r['id'])
            totals[split]['graded']+=1
        else:
            totals[split]['ungraded_'+('healthy' if r['disease']=='healthy' else 'diseased')]+=1
            if r['raw_disease']=='Stage-1':
                totals[split]['of_healthy_ambiguous_rice_stage1']+=1
assert not annotations
pv=images/'plantvillage_github/raw/color'
names={p.name.lower():p for p in pv.glob('*/*') if 'tomato' in p.parent.name.lower()}
bx=next(images.glob('github_bax*/extracted/*'))
bins=Counter()
matches=Counter()
categories=Counter()
conflicts=defaultdict(set)
for p in bx.glob('*/*'):
    if p.suffix.lower() not in ('.jpg','.jpeg','.png'):continue
    bins[p.parent.name]+=1
    sha=digest(p)
    conflicts[sha].add(p.parent.name)
    if sha in tomato:
        split,disease=tomato[sha]
        matches[split]+=1
        categories[disease]+=1
    elif p.name.lower() in names:
        matches['same_name_only']+=1
    else:matches['unmatched']+=1
citrus=next(images.glob('zenodo_orange*/extracted/*/*/Masks')).parent
potato=zipfile.ZipFile(next(images.glob('zenodo_potato*/*.zip')))
report=dict(split_counts=totals,source_grade_counts=grades,missing_or_changed_graded_files=bad,
 cross_split_distinct_values={k:len(v) for k,v in cross.items()},
 baxade_tomato=dict(folder_counts=bins,exact_raw_hash_split_or_other=matches,exact_match_diseases=categories,conflicting_hashes=sum(len(v)>1 for v in conflicts.values())),
 citrusUAT={d.name:len(list(d.glob('*'))) for d in citrus.iterdir() if d.is_dir()},
 potato_jpg=sum(n.lower().endswith('.jpg') for n in potato.namelist()),
 diamos_named_files=[str(p) for d,_,files in os.walk(data) for f in files if 'diamos' in f.lower() or f.lower()=='pear.zip' for p in [Path(d)/f]])
(out/'dataset_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
