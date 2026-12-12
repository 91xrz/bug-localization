"""Bounded local retraining smoke for the author's DreamLoc network.

The metrics establish executable integration, not reproduction of paper scores.
All input tensors, splits, rankings and the selected checkpoint are persisted.
"""

import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch

from .dreamloc_data import prepare_data
from .dreamloc_model import build_model


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                          encoding='utf-8')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ranking_metrics(predictions):
    """Full-ranking MAP/MRR and hit rates; absent gold retains its denominator."""
    if not predictions:
        raise ValueError('Cannot evaluate an empty split')
    ap, rr, hits = [], [], {k: [] for k in (1, 5, 10)}
    for row in predictions:
        gold = set(row['gold_paths'])
        if not gold:
            raise ValueError('Empty gold labels')
        paths = [r['path'] for r in row['ranking']]
        if len(set(paths)) != len(paths):
            raise ValueError('Duplicate ranking paths')
        relevant = [i + 1 for i, path in enumerate(paths) if path in gold]
        ap.append(sum(n / rank for n, rank in enumerate(relevant, 1)) / len(gold))
        rr.append(1 / relevant[0] if relevant else 0.0)
        for k in hits:
            hits[k].append(float(bool(relevant and relevant[0] <= k)))
    return {'reports': len(predictions), 'MAP': float(np.mean(ap)), 'MRR': float(np.mean(rr)),
            **{f'Hit@{k}': float(np.mean(values)) for k, values in hits.items()}}


def predict(model, reports, device, batch_size):
    model.eval()
    predictions = []
    with torch.no_grad():
        for report in reports:
            paths = report['candidate_paths']
            scores = []
            for start in range(0, len(paths), batch_size):
                candidates = torch.arange(start, min(start + batch_size, len(paths)), device=device)
                queries = torch.full_like(candidates, report['report_idx'])
                values = model(queries, candidates).reshape(-1)
                if not torch.isfinite(values).all():
                    raise ValueError('Non-finite prediction')
                scores.extend(values.cpu().tolist())
            ranking = sorted(({'path': path, 'score': score} for path, score in zip(paths, scores)),
                             key=lambda row: (-row['score'], row['path']))
            predictions.append({key: report[key] for key in ('id', 'report_idx', 'split', 'gold_paths')}
                               | {'candidate_count': len(paths), 'ranking': ranking})
    return predictions


def mean_loss(model, triples, device, batch_size):
    model.eval()
    loss_sum = 0.0
    with torch.no_grad():
        for start in range(0, len(triples), batch_size):
            batch = triples[start:start + batch_size].to(device)
            loss = model(*batch.T).reshape(-1)
            if not torch.isfinite(loss).all():
                raise ValueError('Non-finite pairwise loss')
            loss_sum += loss.sum().item()
    return loss_sum / len(triples)


def run(project, config, output):
    project, output = Path(project), Path(output)
    if config.get('protocol') != 'dreamloc_local_retrain_smoke_v1':
        raise ValueError('Unknown DreamLoc protocol')
    if config.get('fix_version_index') is not True:
        raise ValueError('The local multiple-version protocol requires the code-length index fix')
    batch_size, epochs = int(config['batch_size']), int(config['epochs'])
    if batch_size < 1 or epochs < 1 or int(config['cpu_threads']) < 1:
        raise ValueError('batch_size, epochs and cpu_threads must be positive')
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    write_json(output / 'config.json', config)
    seed = int(config['seed'])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(int(config['cpu_threads']))
    torch.use_deterministic_algorithms(True)
    device = torch.device(config['device'])
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('Requested CUDA is unavailable')
    upstream = project / config['upstream']
    print('Preparing real reports, release snapshots, word vectors and five IR features...', flush=True)
    arrays, manifest = prepare_data(project, upstream, config)
    write_json(output / 'inputs.json', manifest)
    np.savez_compressed(output / 'arrays.npz', **arrays)
    triples = torch.tensor(manifest['train_triples'], dtype=torch.long)
    if triples.ndim != 2 or triples.shape[1] != 3 or not len(triples):
        raise ValueError('Empty or invalid training triples')
    reports = manifest['reports']
    val_reports = [r for r in reports if r['split'] == 'val']
    test_reports = [r for r in reports if r['split'] == 'test']
    if not val_reports or not test_reports:
        raise ValueError('Validation and test reports are required')
    model = build_model(upstream, arrays, config).to(device)
    trainable = {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}
    frozen = {name: p.detach().cpu().clone() for name, p in model.named_parameters() if not p.requires_grad}
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=float(config['lr']))
    loss_before = mean_loss(model, triples, device, batch_size)
    history, best_map, best_state, best_epoch = [], -1.0, None, None
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        # Author DatasetLoader shuffles once; here seeded reshuffling is explicit.
        order = torch.randperm(len(triples))
        for start in range(0, len(triples), batch_size):
            batch = triples[order[start:start + batch_size]].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = model(*batch.T).mean()
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError('Non-finite gradient')
            optimizer.step()
            if any(not torch.isfinite(p).all() for p in model.parameters()):
                raise ValueError('Non-finite model parameter')
            total += loss.item() * len(batch)
        val_metrics = ranking_metrics(predict(model, val_reports, device, batch_size))
        history.append({'epoch': epoch, 'train_loss': total / len(triples), 'validation': val_metrics})
        print(json.dumps(history[-1]), flush=True)
        if val_metrics['MAP'] >= best_map:
            best_map, best_epoch = val_metrics['MAP'], epoch
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    loss_after = mean_loss(model, triples, device, batch_size)
    checkpoint = output / 'model.pt'
    torch.save({name: value.detach().cpu() for name, value in best_state.items()}, checkpoint)
    predictions = predict(model, reports, device, batch_size)
    reloaded = build_model(upstream, arrays, config).to(device)
    reloaded.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    restored_predictions = predict(reloaded, reports, device, batch_size)
    reload_delta = max(abs(a['score'] - b['score'])
                       for x, y in zip(predictions, restored_predictions)
                       for a, b in zip(sorted(x['ranking'], key=lambda r: r['path']),
                                       sorted(y['ranking'], key=lambda r: r['path'])))
    parameters = dict(model.named_parameters())
    updated = [name for name, old in trainable.items() if not torch.equal(old, parameters[name].detach().cpu())]
    frozen_ok = all(torch.equal(old, parameters[name].detach().cpu()) for name, old in frozen.items())
    with (output / 'predictions.jsonl').open('w', encoding='utf-8') as stream:
        for prediction in predictions:
            stream.write(json.dumps(prediction, ensure_ascii=False, allow_nan=False) + '\n')
    write_json(output / 'training.json', history)
    metrics = {split: ranking_metrics([p for p in predictions if p['split'] == split])
               for split in ('train', 'val', 'test')}
    checks = {'finite_training_and_predictions': True, 'trainable_parameters_updated': bool(updated),
              'frozen_parameters_unchanged': frozen_ok, 'checkpoint_scores_identical': reload_delta == 0.0,
              'full_candidate_rankings': all(len(p['ranking']) == len(r['candidate_paths'])
                                             for p, r in zip(predictions, reports))}
    versions = {'python': platform.python_version()}
    for name in ('torch', 'numpy', 'datasets', 'gensim', 'scipy', 'scikit-learn', 'lizard', 'inflection'):
        versions[name] = importlib.metadata.version(name)
    summary = {'protocol': config['protocol'], 'identity': 'local small-corpus retraining smoke; not paper scores',
               'device': str(device), 'versions': versions, 'reports': len(reports),
               'training_pairs': len(triples), 'epochs': epochs, 'best_epoch': best_epoch,
               'train_loss_before': loss_before, 'train_loss_selected_checkpoint': loss_after,
               'checkpoint_max_score_difference': reload_delta, 'updated_parameter_tensors': len(updated),
               'metrics': metrics, 'checks': checks, 'smoke_passed': all(checks.values()),
               'elapsed_seconds': time.monotonic() - started}
    summary['artifacts_sha256'] = {name: sha256(output / name) for name in
                                   ('config.json', 'inputs.json', 'arrays.npz', 'model.pt',
                                    'predictions.jsonl', 'training.json')}
    summary['adapter_sha256'] = {str(path.relative_to(project)): sha256(path) for path in
                                 [project / 'src/bug_localization' / name for name in
                                  ('dreamloc.py', 'dreamloc_data.py', 'dreamloc_model.py')]}
    write_json(output / 'summary.json', summary)
    return summary
