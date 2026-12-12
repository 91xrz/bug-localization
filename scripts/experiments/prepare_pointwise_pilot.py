"""Freeze a bounded pointwise-teacher pilot before new scores are observed."""
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from run_head_distillation import read, save, now
from run_4b_distillation import verify
from bug_localization.head_distillation import encode_input
from bug_localization.reranking import PREFIX, SUFFIX
from bug_localization.responses_reranking import ConfiguredResponsesClient
from bug_localization.snapshot import sha256_file

CONFIG = ROOT / 'configs/experiments/pointwise_pilot_20261201.json'


def select_balanced(rows, count, seed, split):
    pools = defaultdict(list)
    for row in rows:
        pools[row['repository']].append(row)
    for values in pools.values():
        values.sort(key=lambda r: hashlib.sha256((seed + '|' + split + '|' + r['id']).encode()).hexdigest())
    if sum(map(len, pools.values())) < count:
        raise ValueError('Insufficient eligible reports')
    selected = []
    projects = sorted(pools, key=lambda p: hashlib.sha256((seed + '|' + p).encode()).hexdigest())
    while len(selected) < count:
        for project in projects:
            if pools[project] and len(selected) < count:
                selected.append(pools[project].pop(0))
    return sorted(selected, key=lambda r: r['position'])


def prepare(out):
    from transformers import AutoTokenizer
    cfg = read(CONFIG)
    if (out / 'protocol.json').exists():
        raise FileExistsError('Pilot already frozen')
    source = ROOT / cfg['source']
    prior = verify(source)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model_path'], local_files_only=True,
                                             trust_remote_code=False)
    prefix = tokenizer.encode(PREFIX, add_special_tokens=False)
    suffix = tokenizer.encode(SUFFIX, add_special_tokens=False)
    instruction = read(ROOT / 'configs/retrieval/reranker.json')['instruction']
    source_rows = {s: read(source / 'data' / (s + '.json')) for s in ('train', 'validation')}
    pools, input_meta = {}, {}
    for split, rows in source_rows.items():
        candidates = []
        for row in rows:
            if not row['upstream_ok'] or not row['teacher_ok'] or len(row['head']) != 10:
                continue
            positives = sum(p in row['gold'] for p in row['head'])
            if split == 'train' and not 0 < positives < 10:
                continue
            encoded = [encode_input(tokenizer, prefix, suffix, instruction, row['query'], doc,
                                    cfg['input_tokens']) for doc in row['documents']]
            if any(meta['query_truncated'] or meta['document_truncated'] for _, meta in encoded):
                continue
            input_meta[row['id']] = [{'tokens': meta['input_tokens'],
                'sha256': hashlib.sha256(','.join(map(str, ids)).encode()).hexdigest()}
                for ids, meta in encoded]
            candidates.append(row)
        pools[split] = candidates
    train = select_balanced(pools['train'], cfg['train_reports'], cfg['sampling_seed'], 'train')
    diagnostic = select_balanced(pools['validation'], cfg['teacher_validation_reports'],
                                 cfg['sampling_seed'], 'teacher_validation')
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [('train', train), ('validation', source_rows['validation']),
                       ('teacher_validation', diagnostic)]:
        save(out / 'data' / (name + '.json'), rows)
    inputs = []
    for split, rows in [('train', train), ('teacher_validation', diagnostic)]:
        for row in rows:
            inputs.append({'id': row['id'], 'position': row['position'], 'repository': row['repository'],
                'split': split, 'files': [{'index': i, 'path': path, 'query': row['query'],
                    'document': doc, 'input_tokens': input_meta[row['id']][i]['tokens'],
                    'input_tokens_sha256': input_meta[row['id']][i]['sha256']}
                    for i, (path, doc) in enumerate(zip(row['head'], row['documents'], strict=True))]})
    save(out / 'data/teacher_inputs.json', inputs)
    selection = {'created_at': now(), 'seed': cfg['sampling_seed'],
        'eligible_uncropped_pool': {s: len(r) for s, r in pools.items()},
        'train_ids': [r['id'] for r in train], 'teacher_validation_ids': [r['id'] for r in diagnostic],
        'train_projects': dict(Counter(r['repository'] for r in train)),
        'teacher_validation_projects': dict(Counter(r['repository'] for r in diagnostic)),
        'model_outcomes_used_for_selection': False, 'all_teacher_inputs_uncropped': True,
        'planned_file_requests': sum(len(r['files']) for r in inputs)}
    save(out / 'selection.json', selection)
    client = ConfiguredResponsesClient()
    prior_teacher = read(ROOT / 'results/astra_reranking/20261128_teacher500_v1/protocol.json')
    for key in ('provider_name', 'base_url', 'wire_api', 'is_openai_direct'):
        if client.identity[key] != prior_teacher['provider'][key]:
            raise ValueError('Teacher provider route differs from historical joint teacher')
    dependencies = [CONFIG, Path(__file__), source / 'protocol.json', source / 'independent_audit.json',
        source / 'data/train.json', source / 'data/validation.json',
        ROOT / 'configs/retrieval/reranker.json', ROOT / 'src/bug_localization/responses_reranking.py',
        ROOT / 'src/bug_localization/head_distillation.py', ROOT / 'src/bug_localization/sharded_reranking.py',
        ROOT / 'src/bug_localization/reranking.py', ROOT / 'scripts/experiments/run_head_distillation.py',
        ROOT / 'scripts/experiments/run_4b_distillation.py', ROOT / 'scripts/experiments/train_c_lora.py',
        ROOT / 'scripts/experiments/train_pointwise_pilot.py', ROOT / 'src/bug_localization/pointwise_distillation.py',
        ROOT / 'scripts/experiments/collect_pointwise_teacher.py', ROOT / 'src/bug_localization/pointwise_teacher.py',
        out / 'selection.json', *sorted((out / 'data').glob('*.json'))]
    hashes = {str(p.resolve()): sha256_file(p) for p in dependencies}
    save(out / 'protocol.json', {'config': cfg, 'created_at': now(), 'provider': client.identity,
        'files_sha256': hashes, 'model_files_sha256': prior['model_files_sha256'],
        'counts': {'train': len(train), 'eligible_training': len(train),
                   'validation': len(source_rows['validation']), 'teacher_validation': len(diagnostic)},
        'training_projects': prior['training_projects'], 'validation_projects': prior['validation_projects'],
        'historical_development_already_observed': True, 'teacher_input_has_no_labels': True,
        'primary_rule_frozen_before_new_teacher_and_training': True})
    save(out / 'status.json', {'stage': 'prepared', 'updated_at': now()})
    print(selection, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / read(CONFIG)['output'])
    args = parser.parse_args()
    prepare(args.output.resolve())
