"""Prepare, train and validate small head rerankers without reading final-test labels."""
import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from bug_localization.batch import write_json
from bug_localization.bm25 import ranking_metrics
from bug_localization.evidence_packets import file_packets
from bug_localization.head_distillation import batches, encode_input, objective, rank_head
from bug_localization.snapshot import sha256_file
from train_c_lora import LocalReranker, adapter_params, install, load_adapter, logits, save_adapter

CONFIG = ROOT / 'configs/experiments/head_distillation_20261128.json'
FIELDS = ('position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha', 'query_sha256', 'labels_sha256')


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, value)


def checked(path, checksum):
    if sha256_file(path) != checksum:
        raise ValueError('Changed input: ' + str(path))
    return read(path)


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def prepare(out):
    cfg = read(CONFIG)
    teacher, baseline = ROOT / cfg['teacher'], ROOT / cfg['baseline']
    audit = read(teacher / 'independent_audit.json')
    if audit['status'] != 'passed' or audit['samples_sha256'] != sha256_file(teacher / 'samples.json'):
        raise ValueError('Teacher archive is not verified')
    source_protocol = checked(teacher / 'protocol.json', audit['protocol_sha256'])
    controls = read(teacher / 'controls.json')['new_pool_new_C']
    results = read(teacher / 'samples.json')
    if len(results) != 500:
        raise ValueError('Incomplete teacher cohort')
    repos = sorted({r['repository'] for r in results},
                   key=lambda p: hashlib.sha256((cfg['split_seed'] + '|' + p).encode()).hexdigest())
    training_projects = repos[:cfg['train_project_count']]
    validation_projects = repos[cfg['train_project_count']:]
    plan = {r['position']: r for r in read(baseline / 'plan.json')}
    data = {'train': [], 'validation': []}
    hashes = {}
    for record, control, item in zip(results, controls, source_protocol['prepared'], strict=True):
        if any(record[k] != control[k] for k in FIELDS):
            raise ValueError('Unpaired teacher and baseline identity')
        entry_path = teacher / item['file']
        entry = checked(entry_path, item['sha256'])
        if any(record[k] != entry['sample'][k] for k in FIELDS):
            raise ValueError('Prepared identity differs')
        row = {k: record[k] for k in FIELDS}
        row['id'] = f"{row['repository']}#{row['issue_id']}@{row['before_fix_sha']}"
        row['upstream_ok'] = entry['status'] == 'ready'
        hashes[str(entry_path.resolve())] = item['sha256']
        if row['upstream_ok']:
            inputs = entry['inference']
            fp = baseline / plan[row['position']]['feature_file']
            feature = checked(fp, plan[row['position']]['feature_sha256'])
            ip = baseline / 'incremental_scores' / f"{row['position']:03d}.json"
            incremental = checked(ip, read(baseline / 'records' / f"{row['position']:03d}.json")['sha256'])
            joint = {**feature['cached_joint'], **{r['file_path']: r for r in incremental['scores']}}
            paths = inputs['candidates']
            bscore = [.75 * max(feature['chunks'][p]) + .25 * joint[p]['score'] + 4 * feature['prior'][p] for p in paths]
            if sorted(range(len(paths)), key=lambda i: (-bscore[i], i)) != list(range(len(paths))):
                raise ValueError('Frozen baseline score order differs')
            chunks = [{'file_path': p, 'chunk_id': c['chunk_id'], 'embedding_text': c['text']}
                      for p in paths for c in inputs['evidence'][p]]
            packets = {r['file_path']: r for r in file_packets(chunks)}
            row.update(query=inputs['query'], head=paths, tail=inputs['tail'],
                       documents=[packets[p]['document'] for p in paths], baseline_scores=bscore,
                       gold=entry['ground_truth'], baseline_metrics=control['metrics'],
                       teacher_ok=record['status'] == 'ok', teacher_ranks=None)
            if record['status'] == 'ok':
                rp = teacher / record['result_file']
                result = checked(rp, record['result_sha256'])
                order = result['ranking'][:len(paths)]
                if len(set(order)) != len(paths) or set(order) != set(paths):
                    raise ValueError('Invalid teacher permutation')
                row['teacher_ranks'] = [order.index(p) for p in paths]
                row['teacher_order'] = result['ranking']
                row['teacher_metrics'] = result['metrics']
                hashes[str(rp.resolve())] = record['result_sha256']
            hashes.update({str(fp.resolve()): sha256_file(fp), str(ip.resolve()): sha256_file(ip)})
        else:
            row.update(query='', head=[], tail=[], documents=[], baseline_scores=[], gold=[],
                       teacher_ok=False, teacher_ranks=None)
        split = 'train' if row['repository'] in training_projects else 'validation'
        data[split].append(row)
    # Split by project and reject exact normalized report duplicates across splits.
    texts = [{hashlib.sha256(' '.join(r['query'].casefold().split()).encode()).hexdigest()
              for r in data[s] if r['upstream_ok']} for s in ('train', 'validation')]
    if texts[0] & texts[1]:
        raise ValueError('Duplicate report text crosses training/validation')
    full = read(ROOT / 'results/baselines/20261122_ab_structure_v1/samples.json')
    test = [{k: r[k] for k in FIELDS} for r in full if r['repository'] in cfg['test_projects']]
    if len(test) != 77 or set(cfg['test_projects']) & set(repos):
        raise ValueError('Unexpected final holdout')
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in data.items():
        target = out / 'data' / (split + '.json')
        if target.exists() and read(target) != rows:
            raise ValueError('Existing training data changed')
        save(target, rows)
    save(out / 'data/test_selection.json', test)
    files = [CONFIG, Path(__file__), ROOT / 'src/bug_localization/head_distillation.py',
             ROOT / 'src/bug_localization/reranking.py', Path(__file__).with_name('train_c_lora.py'),
             teacher / 'independent_audit.json', teacher / 'protocol.json', teacher / 'samples.json', teacher / 'controls.json',
             baseline / 'plan.json', out / 'data/train.json', out / 'data/validation.json', out / 'data/test_selection.json']
    protocol = {'config': cfg, 'training_projects': training_projects, 'validation_projects': validation_projects,
                'final_test_projects': cfg['test_projects'], 'counts': {s: len(rows) for s, rows in data.items()},
                'test_reports': len(test), 'source_hashes': hashes,
                'files_sha256': {str(p.resolve()): sha256_file(p) for p in files},
                'no_exact_normalized_body_overlap_train_validation': True,
                'historical_scope': 'Previously observed development500; final77 projects excluded from this training/selection, but historical baselines have been observed.'}
    if (out / 'protocol.json').exists() and read(out / 'protocol.json') != protocol:
        raise ValueError('Frozen data protocol changed')
    save(out / 'protocol.json', protocol)
    save(out / 'status.json', {'stage': 'prepared', 'updated_at': now(), 'counts': protocol['counts'], 'test_reports': 77})
    print({k: v for k, v in protocol.items() if k not in ('source_hashes', 'files_sha256', 'config')}, flush=True)


def verify(out, sources=False):
    protocol = read(out / 'protocol.json')
    for path, checksum in protocol['files_sha256'].items():
        if sha256_file(Path(path)) != checksum:
            raise ValueError('Frozen dependency changed: ' + path)
    if sources:
        for path, checksum in protocol['source_hashes'].items():
            if sha256_file(Path(path)) != checksum:
                raise ValueError('Frozen source changed: ' + path)
    return protocol


def encoded(rr, rows, limit):
    result = []
    for row in rows:
        ids, lengths = [], []
        for doc in row['documents']:
            token_ids, meta = encode_input(rr.tokenizer, rr.prefix, rr.suffix, rr.config['instruction'], row['query'], doc, limit)
            ids.append(token_ids)
            lengths.append(meta)
        result.append({'row': row, 'ids': ids, 'lengths': lengths})
    return result


def predict(rr, group, budget):
    import torch
    values = [None] * len(group['ids'])
    with torch.no_grad():
        for ix in batches(group['ids'], budget):
            scores = logits(rr, [group['ids'][i] for i in ix])
            for i, value in zip(ix, scores.tolist(), strict=True):
                values[i] = value
    return values


def evaluate(rr, groups, cfg):
    import torch
    rr.model.eval()
    records = []
    start = time.monotonic()
    for group in groups:
        row = group['row']
        if torch.cuda.is_available():
            torch.cuda.synchronize(rr.model.device)
        begin = time.monotonic()
        scores = predict(rr, group, cfg['microbatch_tokens']) if row['upstream_ok'] else []
        if torch.cuda.is_available():
            torch.cuda.synchronize(rr.model.device)
        metrics = {}
        for weight in cfg['fusion_weights']:
            order = rank_head(row['head'], scores, row['baseline_scores'], weight) + row['tail'] if scores else []
            metrics[str(weight)] = ranking_metrics(order, row['gold'], 10) if row['gold'] else {
                'top_1': 0, 'top_5': 0, 'top_10': 0, 'recall_at_k': 0., 'reciprocal_rank_at_k': 0., 'average_precision_at_k': 0.}
        records.append({'position': row['position'], 'id': row['id'], 'repository': row['repository'],
                        'status': 'ok' if scores else 'upstream_failed', 'scores': scores, 'metrics': metrics,
                        'scoring_seconds': time.monotonic() - begin})
    summary = {str(w): {name: sum(r['metrics'][str(w)][key] for r in records) / len(records)
                       for name, key in [('MAP@10', 'average_precision_at_k'), ('Top1', 'top_1'), ('Top10', 'top_10')]}
               for w in cfg['fusion_weights']}
    return {'summary': summary, 'records': records, 'elapsed_seconds': time.monotonic() - start}


def update_group(rr, group, cfg, arm, divisor):
    import torch
    row = group['row']
    labels = [p in set(row['gold']) for p in row['head']]
    detached = torch.tensor(predict(rr, group, cfg['microbatch_tokens']), device=rr.model.device, requires_grad=True)
    loss = objective(detached, labels, row['teacher_ranks'], arm, cfg['teacher_weight'], cfg['protection_weight'])
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite training loss')
    grad, = torch.autograd.grad(loss / divisor, detached)
    # Exact score-gradient replay lets all10 files contribute without holding10 graphs.
    for ix in batches(group['ids'], cfg['microbatch_tokens']):
        live = logits(rr, [group['ids'][i] for i in ix])
        if not torch.allclose(live.detach(), detached[ix].detach(), atol=1e-4, rtol=0):
            raise ValueError('Gradient replay scores differ')
        live.backward(grad[ix])
    return float(loss.detach())


def train(out, name, arm, device, lr=None, epochs=None, limit=None, profile=False):
    import torch
    protocol = verify(out)
    cfg = {**protocol['config']}
    if lr is not None:
        cfg['learning_rate'] = lr
    if epochs is not None:
        cfg['epochs'] = epochs
    if limit is not None:
        cfg['input_tokens'] = limit
    target = out / ('profiles' if profile else 'trials') / name
    target.mkdir(parents=True, exist_ok=False)
    rows = read(out / 'data/train.json')
    val = read(out / 'data/validation.json')
    original = read(ROOT / 'configs/retrieval/reranker.json')
    torch.set_num_threads(6)
    torch.manual_seed(cfg['seed'])
    rr = LocalReranker(ROOT, {**original, 'device': device, 'max_tokens': cfg['input_tokens']})
    groups, validation = encoded(rr, rows, cfg['input_tokens']), encoded(rr, val, cfg['input_tokens'])
    eligible = [g for g in groups if 0 < sum(p in set(g['row']['gold']) for p in g['row']['head']) < len(g['row']['head'])]
    settings = {'arm': arm, 'name': name, 'config': cfg, 'rank': cfg['rank'], 'alpha': cfg['alpha'],
                'dataset_protocol_sha256': sha256_file(out / 'protocol.json'), 'device': device,
                'training_reports': len(rows), 'eligible_training_reports': len(eligible),
                'teacher_available_training_reports': sum(g['row']['teacher_ok'] for g in eligible),
                'validation_reports': len(val), 'final_test_opened': False,
                'training_data_sha256': sha256_file(out / 'data/train.json'),
                'validation_data_sha256': sha256_file(out / 'data/validation.json'), 'base_model': rr.identity}
    save(target / 'protocol.json', settings)
    save(target / 'input_lengths.json', {split: {'file_inputs': sum(len(g['ids']) for g in gs),
         'query_truncated_files': sum(m['query_truncated'] for g in gs for m in g['lengths']),
         'document_truncated_files': sum(m['document_truncated'] for g in gs for m in g['lengths']),
         'max_tokens': max(len(ids) for g in gs for ids in g['ids']),
         'mean_tokens': sum(len(ids) for g in gs for ids in g['ids']) / sum(len(g['ids']) for g in gs)}
         for split, gs in [('train', groups), ('validation', validation)]})
    targets = install(rr.model, cfg['rank'], cfg['alpha'])
    params = list(adapter_params(rr.model).values())
    opt = torch.optim.AdamW(params, lr=cfg['learning_rate'], weight_decay=0.)
    rng = random.Random(cfg['seed'])
    start = time.monotonic()
    if profile:
        # Exercise long and typical real inputs, without inspecting final-test examples.
        chosen = sorted(eligible, key=lambda g: max(map(len, g['ids'])), reverse=True)[:2] + eligible[:2]
        losses = []
        for group in chosen:
            begin = time.monotonic()
            opt.zero_grad(set_to_none=True)
            losses.append(update_group(rr, group, cfg, arm, 1))
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
            print({'profile_position': group['row']['position'], 'seconds': time.monotonic() - begin,
                   'loss': losses[-1], 'peak_mib': torch.cuda.max_memory_allocated(rr.model.device)/2**20}, flush=True)
        save(target / 'summary.json', {'losses': losses, 'seconds': time.monotonic() - start,
                                      'peak_mib': torch.cuda.max_memory_allocated(rr.model.device)/2**20})
        return
    base = evaluate(rr, validation, cfg)
    save(target / 'validation_epoch0.json', base)
    print('untrained_validation', base['summary'], flush=True)
    history = []
    steps = 0
    for epoch in range(1, cfg['epochs'] + 1):
        order = eligible.copy()
        rng.shuffle(order)
        save(target / f'epoch{epoch}_order.json', [g['row']['id'] for g in order])
        losses = []
        for offset in range(0, len(order), cfg['accumulate_reports']):
            mini = order[offset:offset + cfg['accumulate_reports']]
            opt.zero_grad(set_to_none=True)
            for group in mini:
                losses.append(update_group(rr, group, cfg, arm, len(mini)))
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
            steps += 1
            if steps % 5 == 0 or offset + len(mini) == len(order):
                progress = {'stage': 'training', 'epoch': epoch, 'processed': offset + len(mini), 'total': len(order),
                            'steps': steps, 'mean_loss': sum(losses) / len(losses), 'updated_at': now()}
                save(target / 'status.json', progress)
                print(progress, flush=True)
        evaluation = evaluate(rr, validation, cfg)
        save(target / f'validation_epoch{epoch}.json', evaluation)
        checkpoint = target / f'epoch{epoch}'
        save(checkpoint / 'protocol.json', {**settings, 'epoch': epoch})
        save_adapter(rr, checkpoint / 'adapter', settings, targets)
        history.append({'epoch': epoch, 'mean_loss': sum(losses) / len(losses), 'validation': evaluation['summary']})
        print('validation', epoch, evaluation['summary'], flush=True)
    save(target / 'summary.json', {'history': history, 'steps': steps, 'elapsed_seconds': time.monotonic() - start,
         'trainable_parameters': sum(p.numel() for p in params),
         'peak_mib': torch.cuda.max_memory_allocated(rr.model.device)/2**20})
    save(target / 'status.json', {'stage': 'completed', 'updated_at': now()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'train', 'profile'))
    parser.add_argument('--output', type=Path, default=ROOT / read(CONFIG)['output'])
    parser.add_argument('--name')
    parser.add_argument('--arm', choices=('supervised', 'distill_raw', 'distill_guarded'), default='distill_guarded')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--lr', type=float)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.output.resolve())
    else:
        if not args.name:
            parser.error('--name is required')
        train(args.output.resolve(), args.name, args.arm, args.device, args.lr, args.epochs, args.limit, args.action == 'profile')
