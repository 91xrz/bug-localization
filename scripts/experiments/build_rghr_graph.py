"""Construct verified, label-free Python graphs from pre-fix SWE snapshots."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import sqlite3
import sys
import time
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from bug_localization.rghr_graph import GRAPH_ROOT, SCHEMA, graph_path, load_graph, parse_source, resolve_snapshot

RUN = GRAPH_ROOT.parent
SOURCE = ROOT / 'results/recall_full/20261118_swe2294_v2'
LOC = ROOT / 'results/locagent/20261211_full_swe/run'
VERSION = hashlib.sha256((ROOT / 'src/bug_localization/rghr_graph.py').read_bytes() +
                         sys.version.encode()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_once(path, raw):
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.part')
    with tmp.open('xb') as handle:
        handle.write(raw)
    if path.exists():
        raise FileExistsError(path)
    tmp.rename(path)


def verified_inputs(meta):
    repo, commit = meta['repository'], meta['before_fix_sha']
    base = ROOT / 'repos' / repo / commit
    inst = repo.replace('/', '__') + '-' + str(meta['issue_id'])
    proof = read(LOC / 'cases' / inst / 'source_graph.json')
    snap = read(base / 'snapshot.json')
    if (proof['instance_id'] != inst or proof['base_commit'] != commit or
            snap['repository'] != repo or snap['commit'] != commit or
            digest(snap['files']) != proof['source_inventory_sha256']):
        raise ValueError(f'Unexpected source inventory: {inst}')
    # The snapshot asset name is the SHA of [repo, commit]. This avoids opening
    # any per-issue evaluation, generated trajectory, patch or gold artifact.
    key = digest([repo, commit])
    inventory = read(SOURCE / 'assets' / key / 'candidates.json')['files']
    if any(snap['files'].get(item['file_path']) != item['sha256'] for item in inventory):
        raise ValueError(f'Candidate SHA mismatch: {inst}')
    if len(inventory) != len({item['file_path'] for item in inventory}):
        raise ValueError('Duplicate file in candidate manifest')
    return base, inventory, proof


def parse_files(base, inventory, cache, db):
    pending = {r['sha256']: r['file_path'] for r in inventory if r['sha256'] not in cache}
    remaining = list(pending)
    for offset in range(0, len(remaining), 512):
        chunk = remaining[offset:offset+512]
        sql = 'SELECT sha, raw, checksum FROM syntax WHERE sha IN (' + ','.join('?' * len(chunk)) + ')'
        for sha, data, checksum in db.execute(sql, chunk):
            if hashlib.sha256(data).hexdigest() != checksum:
                raise ValueError(f'Parsed syntax checksum mismatch: {sha}')
            cache[sha] = json.loads(zlib.decompress(data))
            pending.pop(sha)
    archive = base / 'snapshot.zip'
    # On spinning disks read a local ZIP sequentially for a cold snapshot. Every
    # member is authenticated separately against the frozen candidate digest.
    bundle = None
    if len(pending) > 10 and archive.is_file():
        bundle = zipfile.ZipFile(io.BytesIO(archive.read_bytes()))
        top = bundle.namelist()[0].split('/')[0]
    inserts = []
    for sha, path in pending.items():
        raw = bundle.read(top + '/' + path) if bundle else (base / 'source' / path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f'Source bytes mismatch: {base}/{path}')
        cache[sha] = parse_source(raw)
        data = zlib.compress(json.dumps(cache[sha], separators=(',', ':')).encode(), 1)
        inserts.append((sha, data, hashlib.sha256(data).hexdigest()))
    if bundle:
        bundle.close()
    if inserts:
        with db:
            db.executemany('INSERT OR IGNORE INTO syntax VALUES (?,?,?)', inserts)
    return {r['file_path']: cache[r['sha256']] for r in inventory}, len(inserts)


def build_shard(metas):
    # Definitions have no object cycles. Explicitly collect resolver closures
    # after each snapshot so a long Django shard cannot retain its predecessors.
    gc.disable()
    shard = metas[0]['repository'].replace('/', '__')
    db = sqlite3.connect(GRAPH_ROOT / f'{shard}-{VERSION[:12]}.sqlite3', timeout=180)
    db.execute('PRAGMA busy_timeout = 180000')
    db.execute('CREATE TABLE IF NOT EXISTS syntax (sha TEXT PRIMARY KEY,raw BLOB,checksum TEXT)')
    cache, summaries = {}, []
    for meta in metas:
        position = meta['position']
        path = graph_path(position)
        started = time.monotonic()
        if path.exists():
            graph = load_graph(position)
            if any(graph[k] != v for k, v in meta.items()) or graph['parser'] != VERSION:
                raise ValueError(f'Graph identity changed: {position}')
            summaries.append({'position': position, 'reused': True, 'bytes': path.stat().st_size})
            del graph
            continue
        base, inventory, proof = verified_inputs(meta)
        files, fresh = parse_files(base, inventory, cache, db)
        graph = resolve_snapshot(files)
        graph.update(meta, parser=VERSION, candidate_sha256=digest(inventory),
                     source_inventory_sha256=proof['source_inventory_sha256'],
                     locagent_reference_sha256=proof['graph_sha256'])
        data = gzip.compress(json.dumps(graph, separators=(',', ':')).encode(), compresslevel=1, mtime=0)
        checksum = hashlib.sha256(data).hexdigest()
        side = path.with_suffix('.sha256')
        if not side.exists():
            write_once(side, (checksum + '\n').encode())
        if side.read_text().strip() != checksum:
            raise ValueError(f'Conflicting graph on interrupted build: {position}')
        write_once(path, data)
        row = dict(position=position, files=len(files), parsed=fresh, errors=len(graph['parse_errors']),
                   calls=len(graph['calls']), imports=len(graph['imports']), inherits=len(graph['inherits']),
                   seconds=round(time.monotonic()-started, 3), bytes=len(data))
        summaries.append(row)
        print(json.dumps(row), flush=True)
        del graph, data, files
        gc.collect()
    db.close()
    return summaries


class _GraphState:
    """Inert storage for the four NetworkX records present in the local archive."""


class _GraphReader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in {('networkx.classes.multidigraph', 'MultiDiGraph'),
                              ('networkx.classes.reportviews', 'NodeView'),
                              ('networkx.classes.reportviews', 'OutMultiEdgeView'),
                              ('networkx.classes.coreviews', 'MultiAdjacencyView')}:
            return _GraphState
        raise pickle.UnpicklingError('Unexpected object in the frozen NetworkX graph')


def compare_locagent(meta):
    """Intersect typed directed file pairs on the frozen candidate universe."""
    position = meta['position']
    graph = load_graph(position)
    _, inventory, proof = verified_inputs(meta)
    if any(graph[k] != v for k, v in meta.items()) or digest(inventory) != graph['candidate_sha256']:
        raise ValueError('Source graph and official candidate pool disagree')
    name = proof['instance_id']
    raw = (LOC / 'indexes/graph' / (name + '.pkl')).read_bytes()
    if hashlib.sha256(raw).hexdigest() != proof['graph_sha256']:
        raise ValueError('Untrusted LocAgent graph')
    original = _GraphReader(io.BytesIO(raw)).load()
    if len(original._node) != proof['graph_nodes']:
        raise ValueError('LocAgent node count differs')
    official = set(graph['modules'])
    locfiles = {n for n, value in original._node.items() if value.get('type') == 'file'}
    baseline = defaultdict(set)
    for left, edges in original._succ.items():
        src = left.partition(':')[0]
        if src not in official:
            continue
        for right, records in edges.items():
            dst = right.partition(':')[0]
            if dst not in official or src == dst:
                continue
            for edge in records.values():
                baseline[edge['type']].add((src, dst))
    result = dict(position=position, repository=meta['repository'], commit=meta['before_fix_sha'],
                  locagent_sha256=proof['graph_sha256'], candidates=len(official),
                  graph_files=len(locfiles), common_files=len(official & locfiles))
    for key, pairs in [('invokes', {(a, b) for a, _, b, _, _ in graph['calls']}),
                       ('imports', set(map(tuple, graph['imports']))),
                       ('inherits', set(map(tuple, graph['inherits'])))]:
        result[key] = dict(locagent=len(baseline[key]), bound=len(pairs), common=len(pairs & baseline[key]))
    return result


def check_graph(meta):
    """Verify serialization, split identities, endpoint coverage and line ownership."""
    position = meta['position']
    graph = load_graph(position)
    _, inventory, proof = verified_inputs(meta)
    if (any(graph[k] != v for k, v in meta.items()) or graph['parser'] != VERSION
            or graph['candidate_sha256'] != digest(inventory)
            or graph['source_inventory_sha256'] != proof['source_inventory_sha256']
            or graph['locagent_reference_sha256'] != proof['graph_sha256']):
        raise ValueError(f'Provenance mismatch at {position}')
    files = {r['file_path'] for r in inventory}
    if files != set(graph['modules']) or files != set(graph['symbols']):
        raise ValueError(f'Missing graph candidates at {position}')
    for kind in ('imports', 'inherits'):
        if any(a not in files or b not in files or a == b for a, b in graph[kind]):
            raise ValueError(f'Invalid {kind} edge at {position}')
    spans = defaultdict(list)
    for path, values in graph['symbols'].items():
        for qual, start, end, *_ in values:
            spans[path, qual].append((start, end))
    for kind in ('calls', 'local_calls'):
        for a, fn, b, callee, line in graph[kind]:
            if ((kind == 'calls') == (a == b) or a not in files or (b, callee) not in spans or
                    line < 1 or (fn != '<module>' and
                    not any(lo <= line <= hi for lo, hi in spans[a, fn]))):
                raise ValueError(f'Invalid {kind} edge at {position}: {a} {fn} {line} {b} {callee}')
    return dict(position=position, repository=meta['repository'], files=len(files),
                errors=len(graph['parse_errors']), symbols=sum(map(len, graph['symbols'].values())),
                calls=len(graph['calls']), directed_file_pairs=len({(x[0], x[2]) for x in graph['calls']}),
                imports=len(graph['imports']), inherits=len(graph['inherits']),
                **graph['resolution_counts'])


def frozen_test(lock_path, expected, extra=()):
    """Authenticate the predeclared method and code before opening confirmation data."""
    if (not lock_path or not expected or lock_path.resolve() != (RUN / 'freeze.json').resolve()
            or not lock_path.is_file()):
        raise ValueError('Missing confirmation lock')
    data = lock_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('Confirmation lock digest mismatch')
    lock = json.loads(data)
    required = {'build_rghr_graph.py', 'rghr_graph.py', 'run_rghr.py', 'rghr.py'}
    required.update(p.name for p in extra)
    if (not all(lock.get(k) for k in ('run', 'method', 'family', 'test_sha256'))
            or lock['method'] == 'B0' or not required <= lock.get('code', {}).keys()):
        raise ValueError('Incomplete confirmation lock')
    for name, checksum in lock['code'].items():
        if Path(name).name != name:
            raise ValueError('Expected basename in lock')
        roots = ('scripts/experiments', 'scripts/analysis', 'src/bug_localization', 'configs/experiments')
        matches = [ROOT / d / name for d in roots if (ROOT / d / name).is_file()]
        if len(matches) != 1 or hashlib.sha256(matches[0].read_bytes()).hexdigest() != checksum:
            raise ValueError(f'Changed confirmation implementation: {name}')
    selection = (RUN / 'test.json').read_bytes()
    if hashlib.sha256(selection).hexdigest() != lock['test_sha256']:
        raise ValueError('Confirmation selection digest differs')
    rows = json.loads(selection)
    positions = {r['position'] for r in rows}
    development = {m['position'] for split in ('train', 'validation') for m in read(RUN / (split + '.json'))}
    if (len(positions) != len(rows) or len(rows) != 1294 or development & positions
            or positions | development != set(range(1, 2295))):
        raise ValueError('Expected complete disjoint SWE confirmation split')
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('split', choices=('pilot', 'train', 'validation', 'cases', 'all', 'compare', 'check',
                                      'test', 'check-test'))
    ap.add_argument('--lock', type=Path)
    ap.add_argument('--lock-sha256')
    ap.add_argument('--workers', type=int, choices=range(1, 17), default=16)
    args = ap.parse_args()
    start = time.monotonic()
    GRAPH_ROOT.mkdir(parents=True, exist_ok=True)
    pool = defaultdict(list)
    keys = (('test',) if args.split in ('test', 'check-test') else
            ('train', 'validation') if args.split in ('all', 'cases', 'check') else
            ('pilot',) if args.split == 'compare' else (args.split,))
    for key in keys:
        if key == 'test':
            selection = frozen_test(args.lock, args.lock_sha256)
        else:
            path = RUN / (key + '.json')
            if hashlib.sha256(path.read_bytes()).hexdigest() != read(RUN / 'selection_audit.json')[key]:
                raise ValueError('Input selection changed')
            selection = read(path)
        for meta in selection:
            if args.split == 'cases' and meta['position'] not in (990, 1053, 1233, 1270, 1335):
                continue
            pool[meta['repository']].append(meta)
    shards = []
    for repo, rows in pool.items():
        rows.sort(key=lambda r: r['position'])
        partitions = min(len(rows), {'django/django': 5, 'sympy/sympy': 3, 'scikit-learn/scikit-learn': 2}.get(repo, 1))
        shards.extend(rows[len(rows)*i//partitions:len(rows)*(i+1)//partitions] for i in range(partitions))
    output = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        if args.split == 'compare':
            output = list(executor.map(compare_locagent, [rows[0] for rows in pool.values()]))
        elif args.split in ('check', 'check-test'):
            output = list(executor.map(check_graph, [m for rows in pool.values() for m in rows]))
        else:
            jobs = [executor.submit(build_shard, group) for group in sorted(shards, key=len, reverse=True)]
            for future in as_completed(jobs):
                output.extend(future.result())
    summary = {'schema': SCHEMA, 'version': VERSION, 'split': args.split, 'workers': args.workers,
               'time_seconds': time.monotonic()-start, 'count': len(output),
               'command': sys.argv, 'rows': sorted(output, key=lambda row: row['position'])}
    write_once(GRAPH_ROOT / f'{args.split}_{time.time_ns()}.json', json.dumps(summary).encode())
    print('Completed', len(output), args.split, 'in', round(summary['time_seconds'], 2), 'seconds')


if __name__ == '__main__':
    main()
