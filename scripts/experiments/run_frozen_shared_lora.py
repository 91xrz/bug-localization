"""Package, audit or score with the one-seed UnionPlainClip reranker."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys

from prepare_shared_lora import CFG, ROOT, OUT, checked, read, save, sha, require
from bug_localization.rghr import test_role
from bug_localization.shared_lora import file_max, fuse
from bug_localization.swe_protocol import SWEProtocol
from evaluate_shared_lora import forward
from rghr_rerank import sealed
from score_shared_lora import load_scorer, score

NAME = CFG['id']
REGISTRY = ROOT / 'configs/baselines' / (NAME + '.json')
BUNDLE = ROOT / 'results/frozen_baselines' / NAME


def copy_once(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + '.tmp')
        shutil.copyfile(source, tmp)
        tmp.replace(dest)
    require(sha(source) == sha(dest), 'Conflicting package file: ' + str(dest))


def build():
    sys.path.insert(0, str(ROOT / 'scripts/analysis'))
    from run_shared_lora import verify_lock, adapter_dir, LOCK, PROTOCOL
    from analyze_shared_lora import audit
    lock = verify_lock()
    _, comparison = audit()
    require(comparison == read(OUT / 'analysis/comparison.json'), 'Unverified comparison')
    for role, trial in [('kd', lock['kd']), ('label', lock['selected'])]:
        source = adapter_dir(trial)
        for filename in ('adapter.safetensors', 'adapter_config.json'):
            copy_once(source / filename, BUNDLE / 'models' / role / filename)
        copy_once(source.parent / 'protocol.json', BUNDLE / 'models' / role / 'training.json')
    for path in ('protocol.json', 'kd_selection.json', 'selection_locked.json', 'test_inputs_locked.json',
                 'data/train.json', 'data/validation.json', 'data/test.json', 'data/pairs.json',
                 'data/teacher_scores.json', 'supervision/base/model.json', 'supervision/teacher/model.json',
                 'supervision/base/audit.json', 'supervision/teacher/audit.json'):
        copy_once(OUT / path, BUNDLE / path)
    for filename in ('comparison.json', 'scores.csv', 'paired.csv', 'selection.csv', 'cases.csv'):
        copy_once(OUT / 'analysis' / filename, BUNDLE / 'analysis' / filename)
    for row in read(OUT / 'data/test.json'):
        source = ROOT / row['input_file']
        copy_once(source, BUNDLE / 'inputs' / source.name)
    for arm in CFG['arms']:
        source = OUT / 'test' / arm
        summary = read(source / 'summary.json')
        copy_once(source / 'summary.json', BUNDLE / 'test' / arm / 'summary.json')
        for pos in summary['checksums']:
            rel = f'test/{arm}/cases/{int(pos):04d}.json'
            copy_once(OUT / rel, BUNDLE / rel)
    # Pin the exact source checkout for inference as well as training.
    files = [name for name in read(PROTOCOL)['sha256'] if not name.startswith('results/')]
    files += ['scripts/experiments/run_frozen_shared_lora.py', 'configs/experiments/rghr_v1.json',
              'src/bug_localization/rghr.py', 'src/bug_localization/lightweight_hypothesis.py',
              'src/bug_localization/nof_reference.py', 'src/bug_localization/rghr3_plain.py',
              'src/bug_localization/snapshot.py', 'src/bug_localization/max_margin_data.py']
    for name in files:
        copy_once(ROOT / name, BUNDLE / 'code' / name)
    manifest = {str(p.relative_to(BUNDLE)): sha(p) for p in sorted(BUNDLE.rglob('*'))
                if p.is_file() and p != BUNDLE / 'manifest.json'}
    save(BUNDLE / 'manifest.json', manifest)
    registry = dict(id=NAME, status='frozen', bundle=str(BUNDLE.relative_to(ROOT)),
                    entrypoint=str(Path(__file__).relative_to(ROOT)), candidate_policy=CFG['candidate_policy'],
                    seed=lock['seed'], default_arm='E3', arms=CFG['arms'], selection_sha256=sha(LOCK),
                    checkpoints={t['role']: {k: t[k] for k in ('epoch', 'learning_rate')}
                                 for t in (lock['kd'], lock['selected'])},
                    adapters={role: trial['adapter'] for role, trial in
                              [('kd', lock['kd']), ('label', lock['selected'])]},
                    manifest_sha256=sha(BUNDLE / 'manifest.json'))
    if REGISTRY.exists():
        require(read(REGISTRY) == registry, 'Registered model already exists with different weights or evidence')
    else:
        with REGISTRY.open('x') as output:
            output.write(json.dumps(registry, indent=2) + '\n')
    return registry


def verify(full=True):
    registry = read(REGISTRY)
    require(registry['id'] == NAME and ROOT / registry['bundle'] == BUNDLE
            and registry['candidate_policy'] == CFG['candidate_policy']
            and registry['arms'] == CFG['arms'] and registry['default_arm'] == 'E3',
            'Different reranking policy')
    manifest = checked(BUNDLE / 'manifest.json', registry['manifest_sha256'])
    for name, expected in manifest.items():
        if full or name.startswith(('models/', 'code/', 'supervision/')) or name == 'selection_locked.json':
            require(sha(BUNDLE / name) == expected, 'Package file changed: ' + name)
        if name.startswith('code/'):
            require(sha(ROOT / name[5:]) == expected, 'Runtime code changed: ' + name)
    lock = sealed(BUNDLE / 'selection_locked.json')
    require(sha(BUNDLE / 'selection_locked.json') == registry['selection_sha256']
            and lock['kd']['seed'] == lock['selected']['seed'] == registry['seed'], 'Wrong selected seed')
    weights = {str(p.relative_to(BUNDLE)) for p in BUNDLE.rglob('*.safetensors')}
    require(weights == {'models/kd/adapter.safetensors', 'models/label/adapter.safetensors'},
            'Expected two single-adapter arms')
    for role, trial in [('kd', lock['kd']), ('label', lock['selected'])]:
        folder = BUNDLE / 'models' / role
        conf = read(folder / 'adapter_config.json')
        require(registry['checkpoints'][role] == {k: trial[k] for k in ('epoch', 'learning_rate')},
                'Wrong training configuration')
        require(registry['adapters'][role] == trial['adapter'] == conf['adapter_sha256']
                == sha(folder / 'adapter.safetensors') and sha(folder / 'training.json') == conf['protocol_sha256'],
                'Adapter mismatch')
    if full:
        for role, key in [('base', 'student'), ('teacher', 'teacher')]:
            expected = read(BUNDLE / 'supervision' / role / 'model.json')['model']['files_sha256']
            for file, checksum in expected.items():
                require(sha(ROOT / CFG[key] / file) == checksum, f'Changed {key} weights or tokenizer')
    return registry


def replay_all():
    """Use only the packaged prediction evidence and local SWE identity manifest."""
    inventory = read(BUNDLE / 'test_inputs_locked.json')
    rows = checked(BUNDLE / 'data/test.json', inventory['inputs'])
    results = read(BUNDLE / 'analysis/comparison.json')['results']
    summaries = {a: read(BUNDLE / 'test' / a / 'summary.json') for a in CFG['arms']}
    records = {a: [] for a in CFG['arms']}
    for row in rows:
        key = f"{row['position']:04d}.json"
        inp = checked(BUNDLE / 'inputs' / key, row['input_sha256'])
        scores = {}
        for arm in CFG['arms']:
            file = BUNDLE / 'test' / arm / 'cases' / key
            require(sha(file) == summaries[arm]['checksums'][str(row['position'])], 'Changed case')
            rec = sealed(file)
            require(rec['identity']['input'] == row['input_sha256'] and rec['identity']['arm'] == arm
                    and rec['identity']['lock'] == inventory['lock'] and rec['status'] == inp['status'] == row['status'],
                    'Wrong arm, report or selection')
            order, z = file_max(inp['paths'], inp['documents'], rec['chunks'])
            final = fuse(order, z, rec['u'], inp['prior'])
            require((order, z, final) == (rec['order'], rec['z'], rec['ranking']), 'Score replay failed')
            scores[arm] = rec
            records[arm].append(dict(**row, ranking=final))
        require(scores['E2']['chunks'] == scores['E3']['chunks'], 'Shared Max mismatch')
    swe = SWEProtocol()
    for arm, cases in records.items():
        summary = swe.summarize('test', cases)
        require(all(results[arm][k] == v for k, v in summary.items()), 'Different test metrics')
        print(arm, summary['metrics'])


def validate(inp):
    paths = inp['paths']
    require(isinstance(paths, list) and len(set(paths)) == len(paths) <= 50 and
            not any(test_role(p) for p in paths) and set(paths) == inp['prior'].keys(), 'Invalid AB candidates')
    counts = Counter(doc['file_path'] for doc in inp['documents'])
    require(set(paths) == counts.keys() and all(1 <= n <= 3 for n in counts.values()) and
            len({d['chunk_id'] for d in inp['documents']}) == len(inp['documents']), 'Invalid evidence')
    require(inp['status'] in ('ok', 'failed') and (not paths if inp['status'] == 'failed' else inp['query'].strip()),
            'Invalid report status or query')


def infer(inp, arm, device):
    from train_c_lora import load_adapter
    validate(inp)
    def load(role):
        rr = load_scorer(role, device)
        base = 'teacher' if role == 'teacher' else 'base'
        expected = read(BUNDLE / 'supervision' / base / 'model.json')['model']
        require(rr.identity['files_sha256'] == expected['files_sha256'], 'Reranker files changed')
        if role in ('label', 'kd'):
            load_adapter(rr, BUNDLE / 'models' / role)
        return rr
    if arm != 'E2':
        return forward(load(CFG['arms'][arm][0]), inp, arm)
    # For a new report E2 can score Max directly without an existing E3 prediction.
    student = load('kd')
    chunks, cost = score(student, inp['query'], [d['embedding_text'] for d in inp['documents']], 'kd')
    del student
    return forward(load('base'), inp, arm, dict(chunks=chunks, cost=dict(max=cost)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument('--build', action='store_true')
    action.add_argument('--check-only', action='store_true')
    action.add_argument('--replay', action='store_true')
    action.add_argument('--input-json', type=Path)
    p.add_argument('--arm', choices=tuple(CFG['arms']), default='E3')
    p.add_argument('--output', type=Path)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    if args.build:
        build()
    reg = verify(full=not args.input_json)
    print('Verified', NAME, 'seed', reg['seed'])
    if args.replay or args.build:
        replay_all()
    if args.input_json:
        if not args.output or args.output.exists():
            p.error('Provide a new --output path')
        pred = infer(read(args.input_json), args.arm, args.device)
        save(args.output, dict(arm=args.arm, seed=reg['seed'] if args.arm in ('E1','E2','E3') else None,
                               input_sha256=sha(args.input_json), manifest=reg['manifest_sha256'], **pred))
