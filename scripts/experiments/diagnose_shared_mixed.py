"""After selection, check how the eight fixed adapters rank the teacher-conflicting train pairs."""
import argparse
from collections import defaultdict
from statistics import mean

from evaluate_shared_mixed import selected_run, verify_lock
from train_shared_mixed import ARMS, SEEDS, LOCK, OUT, ROOT, base, checked, read, require, save, sha
from analyze_shared_lora import table
from bug_localization.shared_lora import file_max
from rghr_rerank import seal, sealed
from score_shared_lora import score, selected

DEST = OUT / 'analysis/train'


def diagnose(arm, seed, device=None):
    model, ident = selected_run(verify_lock(), arm, seed)
    target = DEST / f'{arm}_{seed}'
    pin = dict(arm=arm, seed=seed, adapter=ident['max'], selection=sha(LOCK))
    pairs = read(base.OUT / 'data/pairs.json')
    teacher = read(base.OUT / 'data/teacher_scores.json')
    groups, cases = defaultdict(list), {}
    role = 'label' if arm == 'E1' else 'kd'
    rr = None
    for row in read(base.OUT / 'data/train.json'):
        k = row['id']
        if k not in pairs:
            continue
        inp = checked(ROOT / row['input_file'], row['input_sha256'])
        paths, docs = selected(inp, pairs[k])
        path = target / f"{row['position']:04d}.json"
        expected = dict(**pin, input=row['input_sha256'])
        if not path.exists() and device is not None:
            if rr is None:
                rr = base.checked_model(role, device)
                base.load_adapter(rr, model)
            raw, _ = score(rr, inp['query'], [d['embedding_text'] for d in docs], role)
            seal(path, dict(identity=expected, scores=raw))
        rec = sealed(path)
        require(rec['identity'] == expected, 'Different diagnostic model or input')
        cases[path.name] = sha(path)
        _, z = file_max(paths, docs, rec['scores'])
        for pair in pairs[k]:
            a, b = pair['left'], pair['right']
            t = teacher[k][a] - teacher[k][b]
            name = 'positive' if t > 0 else 'negative' if t < 0 else 'zero'
            groups[name].append(z[a] - z[b])
        if device is not None and len(cases) % 100 == 0:
            print(arm, seed, len(cases), flush=True)
    require(len(cases) == 592 and [len(groups[g]) for g in ('positive', 'negative', 'zero')] == [6497, 596, 11],
            'Training-pair coverage differs')
    results = []
    for name in ('positive', 'negative', 'zero'):
        margins = groups[name]
        results.append(dict(arm=arm, seed=seed, teacher=name, pairs=len(margins),
                            correct=sum(v > 0 for v in margins), ties=sum(v == 0 for v in margins),
                            accuracy=mean(int(v > 0) for v in margins), margin=mean(margins)))
    save(target / 'summary.json', dict(**pin, cases=cases, results=results))
    return results


def audit():
    rows = [r for arm in ARMS for seed in SEEDS for r in diagnose(arm, seed)]
    table(DEST / 'fit.csv', rows)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['score', 'audit'])
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.action == 'score':
        print(diagnose(args.arm, args.seed, args.device))
    else:
        audit()
