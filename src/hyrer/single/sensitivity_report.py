"""Rebuild the development sensitivity tables from checked single-route scores."""
import gzip
from itertools import product
import json
import math
from pathlib import Path
from statistics import fmean, stdev
from tempfile import TemporaryDirectory

from safetensors import safe_open

from hyrer.config import ROOT, read_json
from hyrer.data.snapshot import sha256_file
from hyrer.evaluation.protocol import score_ranking
from hyrer.reranking.inference import fuse_scores
from hyrer.retrieval.embeddings import digest
from .common import atomic, check, save
from .infer import FREEZE
from .paired import TestBank
from .public import close, verify_family
from .replay import orders
from .sensitivity_eval import development, replay_cases, preflight, verify_training
from .sensitivity_plan import (CACHE, DEFAULT, EXISTING, PLAN, POINTS, PUBLIC, RUNS, SEEDS,
                               original, prediction_folder, run_folder, run_for)
from .sensitivity_verify import (ALTERNATE, FILES, FIELDS, FROZEN, FUSIONS, SCORES,
                                 check_sources, manifest, verify)
from .tables import csv_file


def training_rows():
    for run, seed in product(RUNS, SEEDS):
        summary = verify_training(run, seed)
        previous = 0.
        for epoch, info in enumerate(summary['epochs'], 1):
            reused = run == DEFAULT and seed in EXISTING and epoch <= 3
            folder = original(seed) if reused else run_folder(run, seed)
            protocol = read_json(folder/'protocol.json')
            dest = folder/f'epoch{epoch}'
            weights, losses = dest/'adapter.safetensors', dest/'losses.json.gz'
            record = read_json(losses)
            with safe_open(weights, framework='pt', device='cpu') as archive:
                trainable = sum(math.prod(archive.get_slice(k).get_shape()) for k in archive.keys())
            values = record['losses']
            check(len(values) == len(set(record['report_order'])) == 591
                  and all(math.isfinite(v) and v >= 0 for v in values)
                  and sum(values)/len(values) == info['mean_loss'] and info['sha256'] == sha256_file(weights), dest)
            yield dict(run=run, seed=seed, epoch=epoch, step=epoch*148, reused=int(reused),
                       lr=protocol['learning_rate'], rank=protocol['rank'], alpha=protocol['alpha'],
                       eta=protocol['eta'], scale=protocol['scale'], trainable=trainable,
                       reports=protocol['eligible_reports'], pairs=protocol['pair_count'],
                       pair_seed=protocol['pair_seed'], mean_loss=info['mean_loss'],
                       seconds=info['cumulative_seconds']-previous, peak_allocated=info['peak_allocated'],
                       order_sha256=digest(record['report_order']), losses_sha256=sha256_file(losses),
                       supervision_sha256=protocol['supervision_sha256'],
                       protocol_sha256=sha256_file(folder/'protocol.json'),
                       checkpoint=str(weights.relative_to(ROOT)), sha256=info['sha256'])
            previous = info['cumulative_seconds']


def input_rows(inputs):
    for row, inp, h in inputs:
        idx = {p:i for i,p in enumerate(inp['paths'])}
        yield dict(position=row['position'], dataset_row=row['dataset_row'], repository=row['repository'],
                   input_sha256=h, paths=inp['paths'], prior=[inp['prior'][p] for p in inp['paths']],
                   chunk_file=[idx[d['file_path']] for d in inp['documents']])


def evaluate_point(name, seed, inputs, raw):
    cases = {fusion:[] for fusion in FUSIONS}
    for row, inp, pred in replay_cases(name, seed, inputs):
        ranks = orders(inp, pred)
        beta, weight = FUSIONS[ALTERNATE]
        other = fuse_scores(pred['order'], pred['z'], pred['u'], inp['prior'],
                            head=10, joint_weight=beta, prior_weight=weight)
        check(set(other[:10]) == set(ranks['Max'][:10]) and other[10:] == ranks['Max'][10:], row['position'])
        maximum = score_ranking(pred['status'], ranks['Max'], row['gold'])
        key = dict(setting=name, seed=seed, position=row['position'])
        joint = [pred['u'][p] for p in ranks['Max'][:10]]
        raw.write((json.dumps(dict(**key, chunks=pred['chunks'], joint=joint),
                              allow_nan=False, separators=(',', ':'))+'\n').encode())
        for fusion, ranking in ((FROZEN, ranks['Full']), (ALTERNATE, other)):
            metrics = score_ranking(pred['status'], ranking, row['gold'])
            check(all(metrics[k] == maximum[k] for k in ('Top10', 'Recall@10')), row['position'])
            cases[fusion].append(dict(**key, dataset_row=row['dataset_row'], **metrics,
                                      **{'Max_MAP@10':maximum['MAP@10']}))
    scores = {k:fmean(c[k] for c in cases[FROZEN]) for k in SCORES}
    path = prediction_folder(name, seed)/'complete.json'
    record = read_json(path)
    old = (name,seed) == (DEFAULT,EXISTING[0])
    ref = read_json(FREEZE)['metrics']['BLRanker']['metrics'] if old else record['metrics']
    check(len(cases[FROZEN]) == 400 and all(close(scores[k],ref[k]) for k in FIELDS), path)
    return cases, dict(n=len(cases[FROZEN]), failed=record['failed'], reused_prediction=int(old),
                       device=record['hardware']['device'], validation_sha256=sha256_file(path))


def aggregate(name, trials):
    check([t['seed'] for t in trials] == SEEDS and all(t['setting'] == name for t in trials), name)
    maps = [t['MAP@10'] for t in trials]
    return dict(setting=name, **POINTS[name], alpha=trials[0]['alpha'], trainable=trials[0]['trainable'],
                **{f"MAP_{t['seed']}":t['MAP@10'] for t in trials}, MAP_first_two=fmean(maps[:2]),
                **{key:fmean(t[key] for t in trials) for key in SCORES},
                MAP_sd=stdev(maps), mean_loss=fmean(t['mean_loss'] for t in trials))


def publish_view(folder, fusion, cases, trials, inputs):
    from .sensitivity_figure import render
    values, summary, scores, evidence = {}, [], [], []
    for name in POINTS:
        vectors, runs = [], []
        for seed in SEEDS:
            subset = cases[name,seed][fusion]
            evidence.extend(subset)
            vectors.append([c['MAP@10'] for c in subset])
            metrics = {k:fmean(c[k] for c in subset) for k in SCORES}
            runs.append(dict(**trials[name,seed], fusion=fusion, **metrics))
        scores.extend(runs)
        values[name] = [fmean(v) for v in zip(*vectors, strict=True)]
        summary.append(dict(aggregate(name, runs), fusion=fusion,
                            delta_pp=100*(fmean(values[name])-fmean(values[DEFAULT]))))
    bank = TestBank([r['repository'] for r, _, _ in inputs], root=folder/'tests', options=PLAN['statistics'])
    paired = bank.family('single_route_sensitivity_'+fusion, [(n, DEFAULT) for n in POINTS if n != DEFAULT], values)
    verify_family(paired, values)
    csv_file(folder/'sensitivity-cases.csv', evidence)
    csv_file(folder/'sensitivity-seeds.csv', scores)
    csv_file(folder/'sensitivity.csv', summary)
    csv_file(folder/'sensitivity-paired.csv', paired)
    render(summary, paired, folder)


def build(folder):
    check_sources()
    preflight()
    history = {(r['run'], r['seed'], r['epoch']):r for r in training_rows()}
    csv_file(folder/'training.csv', history.values())
    inputs = development()
    csv_file(folder/'inputs.csv', input_rows(inputs))
    trials, cases = {}, {}
    with gzip.GzipFile(filename=str(folder/'scores.jsonl.gz'), mode='wb', mtime=0, compresslevel=6) as raw:
        for name, seed in product(POINTS, SEEDS):
            params = POINTS[name]
            train = history[run_for(name), seed, params['epoch']]
            cases[name,seed], source = evaluate_point(name, seed, inputs, raw)
            trials[name,seed] = dict(setting=name, seed=seed, **params, **source,
                                      **{k:train[k] for k in ('alpha','trainable','mean_loss','checkpoint','sha256')})
            print('Replayed', name, seed, flush=True)
    for fusion in FUSIONS:
        publish_view(folder if fusion == FROZEN else folder/fusion, fusion, cases, trials, inputs)
    save(folder/'manifest.json', manifest(folder))
    verify(folder)


def main():
    CACHE.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=CACHE) as temp:
        folder = Path(temp)
        build(folder)
        for name in (*FILES, 'manifest.json'):
            atomic(PUBLIC/name, (folder/name).read_bytes())


if __name__ == '__main__':
    main()
