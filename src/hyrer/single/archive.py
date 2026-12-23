"""Store verified, relocatable copies of this experiment's products on the data disk."""
import argparse
from contextlib import nullcontext
import hashlib
import os
from pathlib import Path
import tarfile
from time import time

from hyrer.config import ROOT, read_json
from hyrer.data.snapshot import sha256_file
from hyrer.retrieval.embeddings import digest
from .common import RUN, WORK, SPLITS, CFG, check, receipt, save
from .supervision import lock

GROUPS = ('inputs','structural','inference','analysis','ghrb-supplement','s2-supplement','rq3-supplement')


def source_paths(group):
    if group == 'inputs':
        for split in SPLITS:
            check((WORK/'audit'/f'S3-{split}.json').is_file(), split)
        paths = [WORK/p for p in ('inventory','chunks','vectors/S3','retrieval/S3',
                                   'external-reuse','fairness','smoke.json','legacy-check.json',
                                   'online-preflight.json','audit/supervision.json')]
        paths += [WORK/'audit'/f'S3-{s}.json' for s in SPLITS]
        paths += [RUN/'supervision']
        paths += [ROOT/'artifacts/smoke'/(name+ext)
                  for name in ('flask','requests') for ext in ('.txt','.json')]
    elif group == 'structural':
        paths = [WORK/base/m for m in ('S0','S1') for base in ('vectors','retrieval')]
        paths += [WORK/'audit'/f'{m}-test.json' for m in ('S0','S1')]
    elif group == 'rq3-supplement':
        from .infer import ARMS, CONTROLS, MAIN, PRED
        from .rq3_queue import CACHE, PLAN, WIDTH, preflight
        from .rq3_results import jobs
        from .rq3_verify import OUT, verify
        verify()
        preflight()
        seal = read_json(CACHE/'analysis.json')
        check(seal['manifest']==sha256_file(OUT/'manifest.json') and
              seal['inputs']=={job:sha256_file(path) for job,path in jobs()},'Changed RQ3 runs')
        # Reconstruct tables from original per-chunk scores, selected documents
        # and raw Joint extension. No precomputed AP, tests, timings tables or plots.
        paths = [WIDTH, RUN/'selection/frozen.json', RUN/'supervision/protocol.json',
                 WORK/'retrieval/S3/train/complete.json',PRED/'S3/validation'/MAIN]
        for split in ('validation','test'):
            base = WORK/'retrieval/S3'/split
            paths += [WORK/'inventory'/f'{split}.json.gz', WORK/'audit'/f'S3-{split}.json',
                      base/'inputs',base/'complete.json']
        paths += [PRED/'S3/test'/name for name in ('0.6B',*ARMS,*CONTROLS)]
        for name in (*ARMS,*CONTROLS):
            paths += [RUN/'models'/name/key for key in
                      ('protocol.json','complete.json','model.json','epoch1','epoch2','epoch3')]
        for label,_ in jobs():
            paths += [WORK/'runs'/f'{label}.json', ROOT/'artifacts/logs'/f'{label}.log',
                      ROOT/'artifacts/logs'/f'{label}.exit']
        sources = {ROOT/p for p in PLAN['input_sha256'] if p.startswith('artifacts/')}
        check(all(any(source.is_relative_to(path) for path in paths) for source in sources),
              'RQ3 archive missing a frozen input')
    elif group == 's2-supplement':
        from .s2_queue import COHORT, MAIN, SCORES, preflight
        from .s2_verify import OUT, verify
        verify()
        preflight()
        seal = read_json(WORK/group/'complete.json')
        check(seal['manifest']==sha256_file(OUT/'manifest.json') and
              seal['scores']==sha256_file(SCORES) and seal['cohort']==sha256_file(COHORT),
              'S2 inputs or tables changed')
        paths = [WORK/'inventory/test.json.gz', WORK/'vectors/S2/test', COHORT.parent,
                 WORK/'audit/S2-test.json', SCORES.parent, RUN/'selection/frozen.json',
                 RUN/'predictions/S3/validation'/MAIN/'complete.json']
        paths += [RUN/'models'/MAIN/k for k in
                  ('protocol.json','complete.json','model.json','epoch1','epoch2','epoch3')]
        # Only the original selected documents and receipts are needed to compare
        # all four inputs. No copies of old vector matrices or statistical caches.
        for mode in ('S0','S1','S3'):
            base = WORK/'retrieval'/mode/'test'
            paths += [base/'inputs', base/'complete.json', WORK/'audit'/f'{mode}-test.json']
        for label in ('index-S2','audit-S2-test','eval-S2-test-'+MAIN):
            paths += [WORK/'runs'/f'{label}.json', ROOT/'artifacts/logs'/f'{label}.log',
                      ROOT/'artifacts/logs'/f'{label}.exit']
    elif group == 'ghrb-supplement':
        from .ghrb_queue import JAVA, EXTRA, PLAN, preflight
        from .ghrb_verify import OUT, verify
        verify()
        preflight()
        seal = read_json(WORK/group/'complete.json')
        check(seal['manifest']==sha256_file(OUT/'manifest.json'), 'Unverified supplementary tables')
        main = PLAN['reference']
        # Compact, standalone CPU replay: include the frozen Java inputs, but no
        # derived tables, paired statistics, optimizer state or SWE report pool.
        paths = [WORK/p for p in ('inventory/ghrb.json.gz','retrieval/S3/ghrb','audit/S3-ghrb.json')]
        paths += [RUN/'selection/frozen.json', RUN/'predictions/S3/validation'/main/'complete.json']
        for model in (main, *EXTRA):
            check(sha256_file(JAVA/model/'complete.json') == seal['predictions'][model], model)
            paths.append(JAVA/model)
            if model.startswith(('E1-', 'E5-')):
                paths += [RUN/'models'/model/k for k in
                          ('protocol.json','complete.json','model.json','epoch1','epoch2','epoch3')]
            label = 'eval-S3-ghrb-'+model
            for path in (WORK/'runs'/(label+'.json'), ROOT/'artifacts/logs'/(label+'.log'),
                         ROOT/'artifacts/logs'/(label+'.exit')):
                if path.is_file():
                    paths.append(path)
    else:
        check((WORK/'analysis/complete.json').is_file(), 'Complete the statistical analysis first')
        if group == 'inference':
            paths = [RUN/s for s in ('selection','models','predictions')]
            paths += [WORK/p for p in ('runs','history') if (WORK/p).exists()]
        else:
            paths = [WORK/p for p in ('replay','analysis')]
            if (WORK/'verified').is_dir():
                paths.append(WORK/'verified')
            paths += [ROOT/'results/blranker', ROOT/'artifacts/logs']
    found = []
    for root in paths:
        check(root.exists() and not root.is_symlink(), root)
        for path in root.rglob('*') if root.is_dir() else [root]:
            if path.name.startswith('.') or path.name == 'run.lock' or path.is_dir():
                continue
            # A persistent launcher writes the archive's own log and exit status
            # during/after this snapshot. Only seal stable experiment logs.
            if group == 'analysis' and path.parent == ROOT/'artifacts/logs' and (
                    path.name in ('archive-analysis.log', 'archive-analysis.exit')):
                continue
            check(path.is_file() and not path.is_symlink(), path)
            found.append(path)
    check(found and len(found) == len(set(found)), 'Unexpected archive contents')
    return sorted(found)


def hashes(paths, root):
    return [(str(p.relative_to(root)), p.stat().st_size, sha256_file(p)) for p in paths]


def write_bundle(target, entries, root):
    with tarfile.open(target, 'x', format=tarfile.GNU_FORMAT) as tar:
        for name, size, _ in entries:
            info = tarfile.TarInfo(name)
            info.size, info.mode = size, 0o600
            with (root/name).open('rb') as stream:
                tar.addfile(info, stream)


def verify_bundle(path, entries, *, restore_root=None):
    with tarfile.open(path, 'r|', bufsize=2**20) as tar:
        for member, (name,size,checksum) in zip(tar, entries, strict=True):
            check(member.name == name and member.size == size and member.isfile() and
                  not Path(name).is_absolute() and '..' not in Path(name).parts, name)
            h = hashlib.sha256()
            output = nullcontext()
            if restore_root is not None:
                check(name.startswith('artifacts/'), name)
                dest = restore_root/name
                check(dest.resolve().is_relative_to(restore_root.resolve()), name)
                dest.parent.mkdir(exist_ok=True,parents=True)
                output = dest.open('xb')
            with output as dest, tar.extractfile(member) as f:
                while block := f.read(2**20):
                    h.update(block)
                    if dest is not None:
                        dest.write(block)
            check(h.hexdigest() == checksum, name)


def run(group, verify_only=False):
    started = time()
    target = RUN/'cache'/f'blranker-{group}.tar'
    manifest = RUN/'manifests'/f'{group}.json.gz'
    if manifest.is_file():
        saved = read_json(manifest)
        check(saved['config_sha256'] == digest(CFG) and saved['group'] == group and
              sha256_file(target) == saved['archive_sha256'], target)
        verify_bundle(target, saved['entries'])
        print('Read back existing archive', target, saved['success'], 'files', flush=True)
        return
    check(not verify_only and not target.exists(), 'Missing manifest or unrecognized archive')
    paths = source_paths(group)
    print('Hashing', group, len(paths), 'files', flush=True)
    entries = hashes(paths, ROOT)
    target.parent.mkdir(exist_ok=True,parents=True)
    temp = target.with_name(f'.{target.name}.{os.getpid()}.partial')
    print('Writing', target, flush=True)
    write_bundle(temp, entries, ROOT)
    print('Verifying every member', flush=True)
    verify_bundle(temp, entries)
    checksum = sha256_file(temp)
    check(not target.exists(), target)
    temp.rename(target)
    save(manifest, receipt(started, group=group, archive_sha256=checksum, entries=entries,
                           bytes=target.stat().st_size, success=len(entries), failed=0))
    print(target, checksum, target.stat().st_size, 'bytes', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('group', choices=GROUPS)
    p.add_argument('--verify-only', action='store_true')
    options = p.parse_args()
    with lock(WORK/'locks'/('archive-'+options.group)):
        run(options.group, options.verify_only)
