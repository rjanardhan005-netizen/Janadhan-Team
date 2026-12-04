"""Audit source manifests without modifying or reassigning any split.

Run from the app with python reports/severity_improvement/forensics.py PATH_TO_MANIFEST_DIR.
"""
from pathlib import Path
from collections import Counter
from itertools import combinations
import argparse
import csv
import hashlib
import json

HERE = Path(__file__).resolve().parent
APP = HERE.parents[1]
LEVELS = dict(mild=1, moderate=2, severe=3, critical=4)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def stage(row):
    if row['disease'] == 'healthy':
        if row['severity'].strip():
            raise ValueError('conflicting healthy and graded row: ' + row['id'])
        return 0
    return LEVELS.get(row['severity'].strip().lower())


def audit(manifests):
    records = json.loads((APP/'research/samples/samples_manifest.json').read_text())
    samples = {sha(APP/r['relative_path']): r['relative_path'] for r in records}
    matches = {path: [] for path in samples.values()}
    keys = ('id', 'sha256', 'processed_sha256', 'dup_group_id', 'dhash')
    sets = {}
    result = {}
    for split in ('train', 'val', 'test'):
        path = manifests/f'images_{split}.csv'
        sets[split] = {k: set() for k in keys}
        counts, pairs, sources, unknown = Counter(), {}, {}, Counter()
        with path.open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                if row['split'] != split:
                    raise ValueError('mismatched split: ' + row['id'])
                y = stage(row)
                key = 'masked' if y is None else str(y)
                counts[key] += 1
                if y is None and row['severity'].strip():
                    unknown[row['severity']] += 1
                if y:
                    pairs.setdefault(row['crop'] + '/' + row['disease'], Counter())[key] += 1
                sources.setdefault(row['source_dataset'], Counter())[key] += 1
                for k in keys:
                    if row[k]:
                        sets[split][k].add(row[k])
                for digest in {row['sha256'], row['processed_sha256']} & samples.keys():
                    matches[samples[digest]].append([split, row['id']])
        n = sum(counts.values())
        labeled = n - counts['masked']
        result[split] = dict(sha256=sha(path), n=n, stage_counts=counts,
                             graded_diseased=labeled-counts['0'], always_zero_accuracy=counts['0']/labeled,
                             unrecognized_nonblank=unknown, graded_by_disease=pairs, by_source=sources,
                             distinct_nonempty_keys={k: len(v) for k,v in sets[split].items()})
    result['cross_split_shared_distinct_keys'] = {
        a+' vs '+b: {k:len(sets[a][k] & sets[b][k]) for k in keys}
        for a,b in combinations(sets, 2)}
    result['audit_sample_sha_matches'] = matches
    result['audit_sample_severity'] = Counter(r['severity'] or 'missing' for r in records)
    archive = APP/'research/benchmarks/cvddm_eval_test.json'
    result['archive_sha256'] = sha(archive)
    archived = json.loads(archive.read_text())['severity_5stage']
    assert archived['count'] == result['test']['n'] - result['test']['stage_counts']['masked']
    result['archive_derived'] = dict(correct=round(archived['osl_exact']*archived['count']),
                                     within_one=round(archived['osl_within_1']*archived['count']))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('manifests', type=Path)
    report = audit(parser.parse_args().manifests)
    (HERE/'forensics.json').write_text(json.dumps(report, indent=2, sort_keys=True)+'\n', encoding='utf-8')
    for name in ['train','val','test']:
        print(name,report[name]['stage_counts'],report[name]['always_zero_accuracy'])
    print(report['cross_split_shared_distinct_keys'])
    print(Counter(m[0][0] if m else 'unmatched' for m in report['audit_sample_sha_matches'].values()))
