"""Audit frozen rows and pre-fix snapshot manifests before indexing label-free files."""
import ast
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path, PurePosixPath
from time import time

from hyrer.config import ROOT, read_json
from hyrer.data.snapshot import sha256_file
from hyrer.evaluation.protocol import SWEProtocol
from hyrer.retrieval.candidates import test_role
from hyrer.retrieval.embeddings import digest
from .common import CFG, WORK, SPLITS, SIZES, check, save, receipt, sha

DEST = WORK/'inventory'


def snapshot_root(ref):
    base = 'datasets/GHRB_sources' if ref['split']=='ghrb' else 'repos'
    return ROOT/base/ref['repository']/ref['before_fix_sha']


def inputs():
    from datasets import load_from_disk
    protocol = SWEProtocol()
    for lang, folder, name in [('python','swe_bench_formatted','swe_full'), ('java','ghrb_formatted','ghrb')]:
        manifest = read_json(ROOT/'data/splits'/f'{name}.json')
        base = ROOT/'datasets'/folder
        check(sha256_file(base/'test/dataset_info.json') == manifest['dataset_metadata_sha256'], folder)
        data = load_from_disk(str(base))['test']
        check(len(data) == len(manifest['samples']), name)
        if lang=='java':
            check(digest(manifest['samples']) == manifest['selection_sha256'], 'GHRB identity')
        for split in (SPLITS[:3] if lang=='python' else ('ghrb',)):
            refs = protocol._rows(split) if lang=='python' else manifest['samples']
            check(len(refs) == SIZES[split], split)
            for ref in refs:
                row = data[ref['dataset_row']]
                check((row['repo_name'],row['issue_id'],row['before_fix_sha']) ==
                      (ref['repository'],ref['issue_id'],ref['before_fix_sha']), ref)
                check(sha(json.dumps({'body':row['body']},sort_keys=True).encode()) == ref['query_sha256'], ref)
                check(sha(row['updated_files'].encode()) == ref['labels_sha256'], ref)
                gold = ast.literal_eval(row['updated_files'])
                check(isinstance(gold,list) and gold and all(isinstance(p,str) and p for p in gold), ref)
                check(row['body'].strip(), ref)
                if lang=='python':
                    check(sha(json.dumps(gold,sort_keys=True).encode()) == ref['labels_sha256'], ref)
                yield dict(ref, split=split, report=row['body'].strip(), gold=gold)


def manifest(row):
    folder = snapshot_root(row)
    path = folder/'snapshot.json'
    raw = path.read_bytes()
    meta = json.loads(raw)
    check(meta['repository']==row['repository'] and meta['commit']==row['before_fix_sha'], path)
    if row['split']=='ghrb':
        aliases = read_json(ROOT/'datasets/GHRB_sources/repository_aliases.json')
        check(meta['canonical_repository']==aliases[row['repository']] and
              Path(meta['source']).resolve()==(folder/'source').resolve(), path)
    return sha(raw), meta['files']


def audit(row, files, paths, excluded):
    labels = set(row['gold'])
    missing = labels - files.keys()
    filtered = labels.intersection(excluded)
    other = labels - missing - filtered - paths.keys()
    return dict(files=len(paths), excluded=len(excluded), missing=sorted(missing),
                filtered=sorted(filtered), other=sorted(other), labels=len(labels),
                unreachable=not bool(labels.intersection(paths)),
                lost_last=bool(filtered) and not bool(labels.intersection(paths)))


def main():
    started = time()
    rows = list(inputs())
    print('Verified report identities, label strings and split membership:',len(rows),flush=True)
    cfg = CFG['retrieval']
    check(cfg['exclude_tests'] is True, 'Test filtering must be active')
    sizes, unique, stats = {}, {}, {}
    with ThreadPoolExecutor(6) as pool:
        for split in SPLITS:
            selected = [row for row in rows if row['split']==split]
            for i,(row,(fingerprint,files)) in enumerate(zip(selected,pool.map(manifest,selected),strict=True),1):
                source = snapshot_root(row)/'source'
                paths,excluded = {},[]
                suffix = '.java' if split=='ghrb' else '.py'
                for path, checksum in sorted(files.items()):
                    if not path.lower().endswith(suffix):
                        continue
                    rel = PurePosixPath(path)
                    check(not rel.is_absolute() and '..' not in rel.parts and len(checksum)==64, path)
                    if rel.suffix.lower()!=suffix or set(rel.parts).intersection(cfg['exclude_directories']):
                        continue
                    if checksum not in sizes:
                        sizes[checksum]=(source/path).stat().st_size
                    if sizes[checksum]>cfg['max_file_bytes']:
                        continue
                    if test_role(path):
                        excluded.append(path)
                        continue
                    key = sha((path+'\0'+checksum).encode())
                    paths[path]=key
                    if key not in unique:
                        unique[key]=dict(file_path=path, sha256=checksum, split=split,
                                         repository=row['repository'],before_fix_sha=row['before_fix_sha'])
                row.update(snapshot_sha256=fingerprint, files=paths, excluded=excluded,
                           audit=audit(row,files,paths,excluded))
                if i%50==0 or i==len(selected):
                    print(split,i,len(selected),'unique eligible versions',len(unique),flush=True)
            save(DEST/f'{split}.json.gz',selected)
            save(DEST/f'files-{split}.json.gz',{k:v for k,v in unique.items() if v['split']==split})
            stats[split]=dict(n=len(selected),projects=len({r['repository'] for r in selected}),
                              selection=digest([(r['query_sha256'],r['labels_sha256'],r['snapshot_sha256']) for r in selected]))
            print(stats[split],flush=True)
    save(DEST/'complete.json',receipt(started,stats=stats,unique_versions=len(unique),success=len(rows),failed=0))


if __name__=='__main__':
    main()
