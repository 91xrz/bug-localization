"""Fit E3 fusion weights on SWE train, then compare locked choices on validation."""
import argparse
import csv
from fractions import Fraction
from itertools import product
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/experiments'))
from score_current_c_train import inventory
from evaluate_shared_lora import predict
from prepare_shared_lora import OUT, checked, require, save, sha
from run_frozen_shared_lora import BUNDLE, REGISTRY
from rghr_rerank import sealed
from bug_localization.paired_statistics import inference
from bug_localization.shared_lora import exact_ap
from bug_localization.swe_protocol import SWEProtocol, score_ranking

BETAS = [i / 20 for i in range(21)]
LAMBDAS = [0, .25, .5, .75, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 64]
GRID = list(product(BETAS, LAMBDAS))
BASE = (.25, 4)
CONTROLS = {'max': (0, 0), 'no_joint': (0, 4), 'no_prior': (.25, 0),
            'legacy_lambda': (.25, 6), 'legacy_joint': (.70, 2)}
METRICS = ('MAP@10', 'MRR@10', 'Top1', 'Top5', 'Top10', 'Recall@10')
SEED, REPS = 20261217, 20000


def write_csv(path, rows):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def rerank(order, z, u, prior, beta, lam):
    """Use the original Max order for exact ties and leave its tail intact."""
    head = sorted(order[:10], key=lambda p: -((1 - beta) * z[p] + beta * u[p] + lam * prior[p]))
    return head + order[10:]


def read_scores(split, train_scores):
    rows, identity = inventory(split)
    folder = train_scores
    trial = sealed(BUNDLE / 'selection_locked.json')['kd']
    if split == 'validation':
        name = f"seed{trial['seed']}_lr{trial['learning_rate']}"
        folder = OUT / 'trials/kd' / name / f"epoch{trial['epoch']}"
        original = checked(folder / 'summary.json', trial['summary'])
        require(original['identity'] == identity, 'Wrong E3 validation checkpoint')
    cases, checksums, baseline = [], {}, []
    # predict without a scorer is strict read-only replay of the raw chunk and Joint scores.
    for row, rec, checksum in predict(folder, rows, identity):
        inp = checked(ROOT / row['input_file'], row['input_sha256'])
        order = rec['order']
        args = (order, rec['z'], rec['u'], inp['prior'])
        require(rerank(*args, *BASE) == rec['ranking'] and rerank(*args, 0, 0) == order,
                'Failed to reconstruct default fusion or Max')
        checksums[str(row['position'])] = checksum
        baseline.append(dict(**row, ranking=rec['ranking']))
        cases.append((args, rec['ranking']))
    summary = SWEProtocol().summarize(split, baseline)
    if split == 'validation':
        require(original['checksums'] == checksums and summary['metrics'] == trial['metrics'],
                'Changed development predictions or metrics')
    summary.update(identity=identity, checksums=checksums, chunks=sum(r['chunks'] for r in rows),
                   joint=sum(len(args[2]) for args, _ in cases),
                   no_positive=sum(r['positives'] == 0 for r in rows))
    return rows, cases, summary


def evaluate(rows, cases, grid):
    values = {pair: np.zeros((len(rows), len(METRICS) + 1)) for pair in grid}
    sums = dict.fromkeys(grid, Fraction())
    for i, (row, (args, original)) in enumerate(zip(rows, cases, strict=True)):
        gold = row['gold']
        order = args[0]
        head = set(order[:10])
        for pair in grid:
            ranking = rerank(*args, *pair)
            require(set(ranking[:10]) == head and ranking[10:] == order[10:], 'Changed prefix or tail')
            metrics = score_ranking(row['status'], ranking, gold)
            ap = exact_ap(ranking, gold)
            require(abs(float(ap) - metrics['MAP@10']) < 1e-12, 'AP denominator mismatch')
            sums[pair] += ap
            values[pair][i] = [metrics[k] for k in METRICS] + [ranking != original]
    for matrix in values.values():
        require(np.array_equal(matrix[:, 4:6], values[BASE][:, 4:6]), 'Changed Top10 or Recall@10')
    return values, sums


def choose(sums, options):
    return min(options, key=lambda p: (-sums[p], p != BASE, sum(p), p))


def shortlist(sums):
    return {'default': BASE, 'beta_only': choose(sums, [(b, BASE[1]) for b in BETAS]),
            'lambda_only': choose(sums, [(BASE[0], w) for w in LAMBDAS]),
            'joint': choose(sums, GRID)}


def names(pair, choices):
    return '+'.join(k for k, p in choices.items() if p == pair)


def table(values, sums, choices):
    rows = []
    base = values[BASE]
    for pair, matrix in values.items():
        metrics = dict(zip(METRICS, matrix[:, :len(METRICS)].mean(axis=0).tolist()))
        metrics['MAP@10'] = float(sums[pair] / len(matrix))
        top1 = matrix[:, 2] - base[:, 2]
        rows.append(dict(beta=pair[0], prior_weight=pair[1], name=names(pair, choices), n=len(matrix),
                         **metrics, delta_map=float((sums[pair] - sums[BASE]) / len(matrix)),
                         corrected_top1=int((top1 > 0).sum()), broken_top1=int((top1 < 0).sum()),
                         order_changed=int(matrix[:, -1].sum())))
    return rows


def contrasts(values, choices, repos):
    tests = {}
    for pair, matrix in values.items():
        if pair != BASE:
            delta = matrix[:, 0] - values[BASE][:, 0]
            tests[names(pair, choices)] = inference(delta, repos, seed=SEED, repetitions=REPS)
    p = 'p_two_sided_paired_randomization'
    adjusted = 0.
    for i, item in enumerate(sorted(tests.values(), key=lambda x: x[p])):
        adjusted = max(adjusted, min(1., (len(tests) - i) * item[p]))
        item['p_holm'] = adjusted
    return tests


def case_table(split, rows, values, choices):
    records = []
    for pair in dict.fromkeys(choices.values()):
        for row, scores in zip(rows, values[pair], strict=True):
            records.append(dict(split=split, position=row['position'], dataset_row=row['dataset_row'],
                                repository=row['repository'], name=names(pair, choices),
                                beta=pair[0], prior_weight=pair[1],
                                **dict(zip(METRICS, scores)), order_changed=int(scores[-1])))
    return records


def run(train_scores, out):
    out.mkdir(parents=True, exist_ok=False)
    save(out / 'protocol.json', dict(
        method='UnionPlainClip + shared_lora_distillation_v1 E3', seed=SEED, repetitions=REPS,
        script=sha(Path(__file__)), registry=sha(REGISTRY), scoring_script=sha(ROOT / 'scripts/experiments/score_current_c_train.py'),
        fixed={'alpha': .5, 'gamma': .5, 'K': 10}, betas=BETAS, prior_weights=LAMBDAS,
        default=BASE, controls=CONTROLS, split='swe_600_400_1294_v1',
        train='Exact AP sum winners on both default axes and the joint grid.',
        validation='Choose by exact AP sum among default and these winners only. Controls are diagnostic.',
        tie='Prefer default, then smaller sum of coefficients, then lexicographic order.',
        inference='Holm over all distinct nondefault validation MAP comparisons to default.'))
    rows, cases, summary = read_scores('train', train_scores)
    save(out / 'train_replay.json', summary)
    train, sums = evaluate(rows, cases, GRID)
    candidates = shortlist(sums)
    choices = {**candidates, **CONTROLS}
    write_csv(out / 'train.csv', table(train, sums, choices))
    save(out / 'selection.json', dict(candidates=candidates, controls=CONTROLS,
                                      hashes={k: sha(out / k) for k in ('train.csv', 'train_replay.json', 'protocol.json')}))
    print('Locked from train', candidates, flush=True)
    case_rows = case_table('train', rows, train, choices)
    rows, cases, summary = read_scores('validation', train_scores)
    save(out / 'validation_replay.json', summary)
    val, sums = evaluate(rows, cases, list(dict.fromkeys(choices.values())))
    selected = choose(sums, candidates.values())
    write_csv(out / 'validation.csv', table(val, sums, choices))
    write_csv(out / 'cases.csv', case_rows + case_table('validation', rows, val, choices))
    save(out / 'paired.json', contrasts(val, choices, [row['repository'] for row in rows]))
    save(out / 'result.json', dict(beta=selected[0], prior_weight=selected[1], name=names(selected, choices),
                                   validation_map=float(sums[selected] / len(rows)), lock=sha(out / 'selection.json')))
    save(out / 'checksums.json', {f.name: sha(f) for f in sorted(out.iterdir())})
    print('Validation choice', selected)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-scores', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.train_scores, args.output)
