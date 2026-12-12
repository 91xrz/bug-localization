"""Freeze a newABC head on all77 projects held out of this distillation round."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/retrieval')]
from run_ab_structure_c500 import extract_chunks, field, mixed_ids
from run_current_baseline import load_current, rank_fixed
from run_head_distillation import FIELDS, checked, read, save, verify
from bug_localization.bm25 import prepare_report
from bug_localization.evidence_packets import file_packets
from bug_localization.lightweight_hypothesis import normalize
from bug_localization.reranking import LocalReranker
from bug_localization.snapshot import sha256_file

OUT = ROOT / 'results/head_distillation/20261128_v1'


def prepare(out):
    from datasets import load_from_disk
    protocol = verify(out)
    samples = read(out / 'data/test_selection.json')
    data = load_from_disk(str(ROOT / 'datasets/swe_bench_formatted/test'))
    previous = {hashlib.sha256(' '.join(r['query'].casefold().split()).encode()).hexdigest()
                for split in ('train', 'validation') for r in read(out / 'data' / (split + '.json')) if r['upstream_ok']}
    seen = {}
    for sample in samples:
        body = data[sample['dataset_row']]['body'].strip()
        key = hashlib.sha256(' '.join(body.casefold().split()).encode()).hexdigest()
        if key in previous:
            raise ValueError('Final test report text overlaps training/validation')
        seen.setdefault(key, []).append({k: sample[k] for k in ('repository', 'issue_id', 'dataset_row')})
    baseline_cfg, _ = load_current()
    abroot = ROOT / 'results/baselines/20261122_ab_structure_v1'
    oldroot = ROOT / 'results/reranking_full/20261119_swe2294_gpu0'
    recall = ROOT / 'results/recall_full/20261118_swe2294_v2'
    lookup = {}
    for name, path in [('ab', abroot / 'samples.json'), ('old', oldroot / 'FULL/samples.json'),
                       ('a', recall / 'S0/samples.json'), ('b', recall / 'H0/samples.json')]:
        lookup[name] = {r['dataset_row']: r for r in read(path)}
    priors = read(abroot / 'source_checkpoints.json')
    index, labels = [], []
    for sample in samples:
        meta = dict(sample)
        raw = data[sample['dataset_row']]
        report, gold, body = prepare_report(raw, {'repository': sample['repository'], 'issue_id': sample['issue_id'], 'query_fields': ['body']})
        sources = {k: rows[sample['dataset_row']] for k, rows in lookup.items()}
        if report['before_fix_sha'] != sample['before_fix_sha'] or any(
                any(r[k] != sample[k] for k in FIELDS[1:]) for r in sources.values()):
            raise ValueError('Final test identity mismatch')
        uid = f"{sample['repository']}#{sample['issue_id']}@{sample['before_fix_sha']}"
        labels.append({**meta, 'id': uid, 'gold': gold, 'normalized_body_sha256': hashlib.sha256(' '.join(body.casefold().split()).encode()).hexdigest()})
        row = {**meta, 'id': uid, 'query': body, 'upstream_ok': all(r['status'] == 'ok' for r in sources.values())}
        hashes = {}
        if row['upstream_ok']:
            op, ap = oldroot / sources['old']['result_file'], abroot / sources['ab']['result_file']
            old, ab = checked(op, sources['old']['result_sha256']), checked(ap, sources['ab']['result_sha256'])
            if set(old['ground_truth']) != set(gold) or set(ab['ground_truth']) != set(gold):
                raise ValueError('Final labels differ from archived labels')
            paths = [r['file_path'] for r in ab['ranking']]
            af, bf = recall / sources['a']['result_file'], recall / sources['b']['result_file']
            if sha256_file(af) != sources['a']['result_sha256'] or sha256_file(bf) != sources['b']['result_sha256']:
                raise ValueError('Retrieval source checksum mismatch')
            a, b = field(af, 'ranking'), field(bf, 'ranking')
            ids = mixed_ids(paths, a, b)
            chunks = {r['chunk_id']: r for r in old['scored_chunks']}
            wanted = {cid for p in paths for cid in ids[p]} - chunks.keys()
            cp = recall / sources['a']['assets'] / 'chunks.json'
            chunks.update(extract_chunks(cp, wanted))
            documents = [{k: chunks[cid][k] for k in ('chunk_id', 'file_path', 'embedding_text')}
                         for p in paths for cid in ids[p]]
            fp = ROOT / 'results/b_lightweight/20261122_v1/inputs' / f"{sources['ab']['position']:04d}.json"
            features = checked(fp, priors[str(sources['ab']['position'])]['prepared_inputs'])
            if rank_fixed(features, baseline_cfg) != paths:
                raise ValueError('Frozen AB ranking did not reproduce')
            na, nb = normalize(features['a']), normalize(features['b'])
            prior = {p: .5 * na[p] + .5 * nb[p] + .5 * features['anchor'][p] for p in paths}
            row.update(short_query=old['query'], ab_order=paths, prior=prior, chunks=documents,
                       missing_gold=sources['ab']['missing_gold'])
            hashes = {str(p.resolve()): sha256_file(p) for p in (op, ap, af, bf, fp)}
        row['source_hashes'] = hashes
        path = out / 'test_sources' / f"{sample['position']:04d}.json"
        if path.exists() and read(path) != row:
            raise ValueError('Test source changed')
        save(path, row)
        index.append({'position': sample['position'], 'file': str(path.relative_to(out)), 'sha256': sha256_file(path)})
        if len(index) % 10 == 0:
            print('prepared final-project inputs', len(index), '/77', flush=True)
    save(out / 'test_source_index.json', index)
    save(out / 'test_labels.json', labels)
    save(out / 'test_source_protocol.json', {'reports': 77, 'selection_sha256': sha256_file(out / 'data/test_selection.json'),
         'index_sha256': sha256_file(out / 'test_source_index.json'), 'labels_sha256': sha256_file(out / 'test_labels.json'),
         'script_sha256': sha256_file(Path(__file__)), 'dataset_protocol_sha256': sha256_file(out / 'protocol.json'),
         'exact_normalized_body_overlap_with_train_validation': 0, 'labels_separate_from_inputs': True,
         'within_test_duplicate_groups': [g for g in seen.values() if len(g) > 1],
         'within_test_duplicate_policy': 'Keep all77 primary reports. Also report one representative per normalized body, choosing the smallest dataset_row before outcomes (76 reports). No training/validation duplicates permitted.'})
    print('Final77 source preparation complete; no outcome metrics computed.', flush=True)


def score(out, device):
    import torch
    torch.set_num_threads(6)
    protocol = read(out / 'test_source_protocol.json')
    if protocol['index_sha256'] != sha256_file(out / 'test_source_index.json'):
        raise ValueError('Final test sources changed')
    config = read(ROOT / 'configs/retrieval/reranker.json')
    rr = LocalReranker(ROOT, {**config, 'device': device})
    save(out / 'test_baseline_model.json', rr.identity)
    all_rows = []
    for item in read(out / 'test_source_index.json'):
        target = out / 'test_baseline' / f"{item['position']:04d}.json"
        record_path = target.with_suffix('.record.json')
        if record_path.exists():
            result = checked(target, read(record_path)['sha256'])
            if result['input_sha256'] != item['sha256']:
                raise ValueError('Final baseline checkpoint inputs differ')
        else:
            row = checked(out / item['file'], item['sha256'])
            start = time.monotonic()
            if row['upstream_ok']:
                rr.config.update(max_tokens=1536, batch_size=16)
                torch.cuda.synchronize(rr.model.device)
                begin = time.monotonic()
                values = rr.score(row['short_query'], [c['embedding_text'] for c in row['chunks']])
                best = {}
                for c, value in zip(row['chunks'], values, strict=True):
                    best[c['file_path']] = max(best.get(c['file_path'], -float('inf')), value['score'])
                order = sorted(row['ab_order'], key=lambda p: (-best[p], row['ab_order'].index(p)))
                packets = {p['file_path']: p for p in file_packets(row['chunks'])}
                rr.config.update(max_tokens=4096, batch_size=8)
                joint = rr.score(row['short_query'], [packets[p]['document'] for p in order[:10]])
                totals = {p: .75 * best[p] + .25 * score['score'] + 4 * row['prior'][p] for p, score in zip(order[:10], joint, strict=True)}
                head = sorted(order[:10], key=lambda p: (-totals[p], order.index(p)))
                torch.cuda.synchronize(rr.model.device)
                seconds = time.monotonic() - begin
                result = {**{k: row[k] for k in FIELDS}, 'id': row['id'], 'upstream_ok': True,
                          'query': row['query'], 'head': head, 'tail': order[10:],
                          'documents': [packets[p]['document'] for p in head], 'baseline_scores': [totals[p] for p in head],
                          'evidence': {p: [{'chunk_id': c['chunk_id'], 'text': c['embedding_text']} for c in row['chunks'] if c['file_path'] == p] for p in head},
                          'max_scores': best, 'max_order': order, 'joint_scores': {p: v for p, v in zip(order[:10], joint)},
                          'scored_chunks': [{'chunk_id': c['chunk_id'], 'file_path': c['file_path'], **v}
                                            for c, v in zip(row['chunks'], values, strict=True)],
                          'prior': row['prior'], 'baseline_scoring_seconds': seconds, 'teacher_ok': False, 'teacher_ranks': None}
            else:
                result = {**{k: row[k] for k in FIELDS}, 'id': row['id'], 'upstream_ok': False,
                          'query': row['query'], 'head': [], 'tail': [], 'documents': [], 'baseline_scores': [],
                          'teacher_ok': False, 'teacher_ranks': None, 'baseline_scoring_seconds': 0.}
            result.update(input_sha256=item['sha256'], elapsed_seconds=time.monotonic() - start)
            save(target, result)
            save(record_path, {'sha256': sha256_file(target)})
        all_rows.append(result)
        print('scored final baseline', len(all_rows), '/77', flush=True)
    save(out / 'test_inputs.json', all_rows)
    save(out / 'test_baseline_verification.json', {'status': 'passed', 'reports': len(all_rows),
         'inputs_sha256': sha256_file(out / 'test_inputs.json'), 'model_sha256': sha256_file(out / 'test_baseline_model.json'),
         'labels_not_opened_during_scoring': True,
         'baseline_seconds': sum(r['baseline_scoring_seconds'] for r in all_rows)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'score'))
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--device', default='cuda:1')
    args = parser.parse_args()
    (prepare if args.action == 'prepare' else lambda out: score(out, args.device))(args.output.resolve())
