"""Transfer frozen E5 to 134 GHRB reports. Preserve the audited raw Java retrieval and labels."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import time

import numpy as np

from prepare_e5_views import OUT, FIELDS
from prepare_shared_lora import ROOT, read, require, sha, checked
from run_current_abc import BUNDLE, load_model, registration, verify, validate_c
from rghr_rerank import seal, sealed
from run_multidata_coefficients import checked_resume, fingerprint
from bug_localization.ast_chunking import ASTChunker
from bug_localization.rghr import test_role
from bug_localization.structural_matching import extract_symbols, feature_identity
from bug_localization.swe_protocol import score_ranking
from evaluate_shared_lora import forward, replay
from e5_generators import view
from e5_supplement import METRICS, write_csv, paired, summarize, cases_table, save

SOURCE = ROOT / 'results/multidata_coefficients/20261124_v1'
EXTERNAL = ROOT / 'results/ghrb_java_adaptations/20261214_v1'
HISTORICAL = ROOT / 'results/hyrer/ghrb_20261215_current/full'
FOLDER = OUT / 'ghrb'
NAMES = ('BM25', 'RRL', 'CoSIL', 'GenLoc', 'BLAgent', 'Agentless')
COLS = ('AP@10', 'RR@10', 'hit_at_1', 'hit_at_5', 'hit_at_10', 'recall_at_10')


def sources():
    verify(registration())
    plan, protocol = read(SOURCE/'selection.json'), read(SOURCE/'protocol.json')
    require(fingerprint(plan) == protocol['selection_sha256'] and len(plan['GHRB']) == 134
            and protocol['structure'] == feature_identity()
            and read(SOURCE/'analysis/verification.json')['status'] == 'passed'
            and plan['GHRB'] == read(HISTORICAL/'selection.json'), 'GHRB split changed')
    embedding = read(SOURCE/'embedding_identity.json')
    original = read(BUNDLE/'identities/embedding.json')
    require(all(embedding[k] == v for k, v in original.items() if k not in ('gpu', 'gpu_count'))
            and read(SOURCE/'generation_identity.json') == read(BUNDLE/'identities/hypothesis.json'),
            'GHRB retrieval model mismatch')
    return protocol, plan['GHRB'], embedding


def prepare(rows, protocol, embedding):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(ROOT / embedding['model_path'], local_files_only=True,
                                              trust_remote_code=False, padding_side='left')
    tokenizer.model_max_length = 10**9
    chunker = ASTChunker(tokenizer, protocol['semantic'])
    index = read(HISTORICAL/'case_index.json')
    gen_identity = read(SOURCE/'generation_identity.json')
    files = {}
    for row, old in zip(rows, index, strict=True):
        key = f"{row['position']:04d}.json"
        path = FOLDER / 'inputs' / key
        gen = SOURCE / 'GHRB/generation' / key
        generated = checked_resume(gen, fingerprint([row['body'], gen_identity]))
        source = SOURCE / 'GHRB/inputs' / key
        raw = checked_resume(source, fingerprint([row, protocol['structure'], embedding, sha(gen)]))
        require(sha(source) == old['source_input_sha256'] and raw['status'] == generated['status'] == 'ok'
                and generated['payload'] == {'original_report': row['body']}
                and generated['query'] == '\n'.join(generated['hypothesis'][k] for k in ('context','functionality','logic'))
                and raw['query'] == raw['query_info']['embedding_text'].split('\nQuery: ', 1)[1],
                'GHRB upstream identity mismatch')
        meta = {k: row[k] for k in ('position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha')}
        identity = dict(meta=meta, script=sha(Path(__file__)), raw=sha(source), generation=sha(gen),
                        snapshot=raw['snapshot_sha256'])
        if path.exists():
            require(sealed(path)['identity'] == identity, 'Stale GHRB preparation')
            files[key] = sha(path)
            continue
        folder = ROOT / 'datasets/GHRB_sources' / row['repository'] / row['before_fix_sha']
        hashes = checked(folder / 'snapshot.json', raw['snapshot_sha256'])['files']
        a, b = raw['a'], raw['b']
        require(all({r['file_path'] for r in branch} == hashes.keys() for branch in (a, b)), 'Wrong Java pool')
        union = {r['file_path'] for r in a[:50] if not test_role(r['file_path'])}
        union.update([r['file_path'] for r in b if not test_role(r['file_path'])][:50])
        symbols, sources = {}, {}
        for p in sorted(union):
            file = folder / 'source' / p
            require(sha(file) == hashes[p], 'Changed Java source')
            sources[p] = file.read_bytes().decode('utf-8', 'replace')
            symbols[p] = extract_symbols(p, sources[p]).names
        v = view(a, b, row['body'], symbols)
        known = {d['chunk_id']: d for d in raw['documents']}
        docs = []
        for p, ids in v['chunks'].items():
            if not set(ids) <= known.keys():
                extra, _ = chunker.chunks(p, sources[p], 'blagent_ast')
                known.update({d['chunk_id']: d for d in extra})
            for cid in ids:
                require(known[cid]['file_path'] == p, 'Wrong Java evidence')
                docs.append({k: known[cid][k] for k in FIELDS})
        inp = dict(status='ok', query=raw['query'], paths=list(v['chunks']), prior=v['prior'], documents=docs,
                   A=[r['file_path'] for r in a[:50]], B=v['B'], truncated=raw['query_info']['truncated'])
        validate_c(inp)
        seal(path, dict(identity=identity, data=inp))
        files[key] = sha(path)
        if row['position'] % 10 == 0:
            print('GHRB prepared', row['position'], flush=True)
    seal(FOLDER/'inputs.json', dict(files=files))


def reference(rows, values, flags):
    audit = read(HISTORICAL/'verification.json')
    require(audit['status'] == 'passed' and audit['all_predictions_audited'] and audit['seeds'] == [20261203],
            'Wrong GHRB historical audit')
    history = checked(HISTORICAL/'per_report.json', audit['artifact_sha256']['per_report.json'])
    for row, rec in zip(rows, history, strict=True):
        require(rec['status'] == 'ok' and all(row[k] == rec[k] for k in
                ('position', 'dataset_row', 'repository', 'issue_id', 'gold')), 'Unpaired B0 results')
        scored = score_ranking('ok', rec['ranking'], row['gold'])
        require(all(abs(scored[k] - rec['C'][k]) < 1e-12 for k in METRICS), 'Changed historical score')
        values['B0'].append([scored[k] for k in METRICS])
        flags['B0'].append(False)
    report = read(EXTERNAL/'report.json')
    require(report['status'] == 'completed' and all(m['audited'] for m in report['methods'].values()),
            'External audit missing')
    with (EXTERNAL/'per_case.csv').open(encoding='utf-8-sig') as stream:
        lookup = {}
        for r in csv.DictReader(stream):
            key = (r['method'], int(r['dataset_row']))
            require(key not in lookup and r['audited'] == 'True' and r['status'] in ('ok', 'failed'), 'Unfinished')
            lookup[key] = r
    require(len(lookup) == 6*134, 'Unexpected GHRB reference count')
    for n in NAMES:
        for row in rows:
            r = lookup[n, row['dataset_row']]
            require(all(row[k] == r[k] for k in ('repository', 'before_fix_sha', 'issue_id')), 'Unpaired GHRB')
            flags[n].append(r['status'] == 'failed')
            values[n].append([float(r[c]) if r['status'] == 'ok' else 0. for c in COLS])
    common = ~np.any([flags[n] for n in NAMES], axis=0)
    require(np.flatnonzero(common).tolist() == report['common_success_rows'] and common.sum() == 75,
            'Changed common success set')
    return common


def analyze(out, rows, values, flags, cases, stats, coverage):
    common = reference(rows, values, flags)
    out.mkdir(parents=True, exist_ok=False)
    values = {k: np.asarray(v) for k, v in values.items()}
    flags = {k: [np.asarray(v)] for k, v in flags.items()}
    write_csv(out/'ghrb-cases.csv', list(cases_table(rows, values, flags)))
    write_csv(out/'ghrb-coverage.csv', coverage)
    all_rows = []
    # Prior project partitions have been seen before. Report them separately without new selection.
    scopes = dict(common=common, all=np.ones(len(rows), bool))
    for split, size in [('development', 56), ('validation', 78)]:
        scopes[split] = np.array([r['partition'] == split for r in rows])
        require(scopes[split].sum() == size, 'Wrong historical project split')
    for scope in ('successful', *scopes):
        for name, matrix in values.items():
            mask = ~flags[name][0] if scope == 'successful' else scopes[scope]
            result, = summarize({name: matrix[mask]}, {name: [flags[name][0][mask]]})
            all_rows.append(dict(scope=scope, **result))
        if scope in ('common', 'all'):
            mask = scopes[scope]
            repos = [r['repository'] for r, keep in zip(rows, mask, strict=True) if keep]
            tests = paired({k: v[mask] for k, v in values.items()}, [('E5', k) for k in NAMES], repos)
            write_csv(out/f'ghrb-{scope}-paired.csv', tests)
    write_csv(out/'ghrb.csv', all_rows)
    write_csv(out/'ghrb-projects.csv', list(summarize(values, flags, [r['repository'] for r in rows])))
    save(out/'ghrb-audit.json', dict(**stats, cases=cases, external=sha(EXTERNAL/'per_case.csv'),
                                    selection=sha(SOURCE/'selection.json'), historical=sha(HISTORICAL/'per_report.json')))


def run(args):
    protocol, rows, embedding = sources()
    if args.prepare:
        return prepare(rows, protocol, embedding)
    model = None
    if not args.analyze:
        require(0 <= args.shard < args.shards, 'Invalid shard')
        model = load_model('cuda:0')
        rows = rows[args.shard::args.shards]
    files = sealed(FOLDER/'inputs.json')['files']
    values, flags, cases, coverage = defaultdict(list), defaultdict(list), {}, []
    adapter = registration()['C']['adapter_sha256']
    stats = dict(truncated=0, gold_test_files=0, reports_with_test_targets=0, test_only=0, gold_files=0)
    start = time.monotonic()
    for i, row in enumerate(rows, 1):
        key = f"{row['position']:04d}.json"
        src = FOLDER/'inputs'/key
        data = sealed(src)
        require(sha(src) == files[key] and data['identity']['script'] == sha(Path(__file__))
                and all(row[k] == v for k, v in data['identity']['meta'].items()), 'Wrong row')
        inp = data['data']
        identity = dict(input=files[key], model=adapter)
        path = FOLDER/'predictions'/key
        if not path.exists():
            require(model is not None, 'Missing GHRB prediction')
            seal(path, dict(identity=identity, **forward(model, inp, 'E3')))
        rec = sealed(path)
        ranking = replay(inp, rec, identity)
        cases[key] = sha(path)
        if args.analyze:
            targets = sum(map(test_role, row['gold']))
            stats['truncated'] += int(inp['truncated'])
            stats['gold_files'] += len(row['gold'])
            stats['gold_test_files'] += targets
            stats['reports_with_test_targets'] += int(targets > 0)
            stats['test_only'] += int(targets == len(row['gold']))
            # Measure coverage only after inference. Keep all original labels in the AP denominator.
            folder = ROOT/'datasets/GHRB_sources'/row['repository']/row['before_fix_sha']
            snapshot = checked(folder/'snapshot.json', data['identity']['snapshot'])['files']
            gold = set(row['gold'])
            require(len(gold) == len(row['gold']) and gold, 'Missing or duplicate GHRB labels')
            coverage.append(dict(position=row['position'], repository=row['repository'], partition=row['partition'],
                                 truncated=int(inp['truncated']), labels=len(gold), in_pool=len(gold & snapshot.keys()),
                                 in_A=len(gold & set(inp['A'])), in_B=len(gold & set(inp['B'])),
                                 in_AB=len(gold & set(inp['paths'])), in_top10=len(gold & set(ranking[:10]))))
            for n, order in dict(A=inp['A'], B=inp['B'], AB=inp['paths'], Max=rec['order'], E5=ranking).items():
                scores = score_ranking('ok', order, row['gold'])
                values[n].append([scores[k] for k in METRICS])
                flags[n].append(False)
        if i % 10 == 0 or i == len(rows):
            print('GHRB', i, '/', len(rows), round(time.monotonic()-start, 1), flush=True)
    if args.analyze:
        analyze(args.analyze, rows, values, flags, cases, stats, coverage)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare', action='store_true')
    group.add_argument('--shard', type=int)
    group.add_argument('--analyze', type=Path)
    p.add_argument('--shards', type=int, default=2)
    run(p.parse_args())
