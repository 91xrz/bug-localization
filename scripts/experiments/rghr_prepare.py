"""Build outcome-blind, reproducible RGHR manifests and independent perspective queries."""
import argparse
from collections import defaultdict, Counter
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
CONFIG = ROOT / 'configs/experiments/rghr_v1.json'
CFG = json.loads(CONFIG.read_bytes())
OUT, REF, BUNDLE = (ROOT / CFG[k] for k in ('output', 'reference', 'bundle'))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n').encode()
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f'Conflicting record {path}')
        return
    import os
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_bytes(raw)
    os.link(tmp, path)
    tmp.unlink()


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()


def manifests():
    reference = {s['position']: s for s in read(REF / 'selection.json')['samples']}
    seen, groups = set(), set()
    manifest = read(BUNDLE / 'manifest.json')
    for split, n in [('train', 600), ('validation', 400)]:
        p = BUNDLE / f'splits/{split}.json'
        if sha(p) != manifest['files'][f'splits/{split}.json']['sha256']:
            raise ValueError('Invalid split')
        rows = []
        grouped = defaultdict(list)
        for s in read(p):
            r = reference[s['position']]
            if (s['group_id'] in groups or s['position'] in seen
                    or any(s[k] != r[k] for k in ('repository','issue_id','dataset_row','before_fix_sha'))):
                raise ValueError('Split overlap or identity mismatch')
            seen.add(s['position'])
            rows.append({k: v for k, v in r.items() if k != 'labels_sha256'})
            grouped[s['repository']].append(rows[-1])
        groups.update(s['group_id'] for s in read(p))
        if len(rows) != n:
            raise ValueError('Split size mismatch')
        save(OUT / f'{split}.json', rows)
        if split == 'train':
            count = CFG['pilot']
            quota = {k: max(1, int(len(v)*count/n)) for k, v in grouped.items()}
            while sum(quota.values()) < count:
                k = max(sorted(grouped), key=lambda k: len(grouped[k])*count/n-quota[k])
                quota[k] += 1
            rng = random.Random(CFG['seed'])
            pilot = sorted([s for k in sorted(grouped) for s in rng.sample(grouped[k],quota[k])],
                           key=lambda r:r['position'])
            if len(pilot) != count:
                raise ValueError('Incorrect pilot size')
            save(OUT / 'pilot.json',pilot)
            print('pilot',Counter(s['repository'] for s in pilot))
    save(OUT/'selection_audit.json', {s:sha(OUT/f'{s}.json') for s in ('train','pilot','validation')} |
         {'config':sha(CONFIG),'bundle_manifest':sha(BUNDLE/'manifest.json'),'reference':sha(REF/'selection.json')})


if __name__ == '__main__':
    manifests()
