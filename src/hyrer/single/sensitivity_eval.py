"""Full single-route development scoring for the training sensitivity experiment."""
import argparse
from time import time

from hyrer.config import ROOT, read_json
from hyrer.data.snapshot import sha256_file
from hyrer.evaluation.protocol import SWEProtocol
from hyrer.reranking.model import LocalReranker
from hyrer.retrieval.embeddings import digest
from hyrer.training.adapter import load_adapter
from .common import CFG, check, receipt, reports, revision, save
from .infer import FREEZE, MAIN, measure, verify_case
from .retrieve import DEST, candidate, identity, paths
from .sensitivity_plan import (CONFIG, DEFAULT, EXISTING, POINTS, SEEDS, checkpoint, original,
                               prediction_folder, run_for, run_folder)
from .sensitivity_train import preflight, verify_training
from .supervision import gpu, lock

COHORT = DEST/'S3/validation/complete.json'


def development():
    rows = reports('validation')
    cohort = read_json(COHORT)
    check(cohort['success'] == len(rows) == 400 and cohort['failed'] == cohort['empty'] == 0
          and (cohort['mode'], cohort['split']) == ('S3', 'validation')
          and cohort['config_sha256'] == digest(CFG), COHORT)
    # Validate all labels and identities with the canonical global SWE positions.
    SWEProtocol().summarize('validation', [dict(r, status='ok', ranking=[]) for r in rows])
    inputs = []
    for row, source in zip(rows, cohort['rows'], strict=True):
        row_id = row['dataset_row']
        path = paths('S3', 'validation', row_id)[1]
        inp = candidate('S3', 'validation', row)
        check(source['row'] == row_id and sha256_file(path) == source['candidate']
              and source['input'] == digest(inp) and inp['status'] == 'ok' and inp['paths']
              and inp['mode'] == 'single_route' and inp['retrieval_backend'] == 'local_exact_cosine', path)
        inputs.append((row, inp, source['input']))
    return inputs


def spec_for(point, seed):
    adapter = checkpoint(point, seed)
    run = run_for(point)
    if adapter.parent == run_folder(run, seed):
        summary = verify_training(run, seed)
    else:
        summary = read_json(original(seed)/'complete.json')
    sha = sha256_file(adapter/'adapter.safetensors')
    check(sha == summary['epochs'][POINTS[point]['epoch']-1]['sha256'], adapter)
    reused = point == DEFAULT and seed == EXISTING[0]
    common = dict(model=MAIN if reused else f'{point}-{seed}', mode='S3', split='validation',
                  config=CFG['reranking'], adapter_sha256=sha, cohort_sha256=sha256_file(COHORT),
                  online=False, model_identity=read_json(original(EXISTING[0])/'model.json'),
                  fusion=CFG['fusion'])
    if not reused:
        common.update(point=point, seed=seed, plan_sha256=sha256_file(CONFIG),
                      lock_sha256=sha256_file(FREEZE))
    return common


def verified_run(point, seed):
    """Check the adapter and protocol binding even when the predictions already exist."""
    folder = prediction_folder(point, seed)
    record = read_json(folder/'complete.json')
    spec = read_json(folder/'protocol.json')
    required = spec_for(point, seed)
    check(all(spec[k] == v for k, v in required.items()) and
          record['protocol_sha256'] == sha256_file(folder/'protocol.json') and
          record['config_sha256'] == digest(CFG) and record['context'] == digest(spec)
          and record['model'] == spec['model'] and record['failed'] == 0
          and record['success'] == len(record['case_sha256']) == 400, folder)
    return record


def case_path(folder, row):
    return folder/'cases'/f"{row['dataset_row']:04d}.json.gz"


def replay_cases(point, seed, inputs):
    folder = prediction_folder(point, seed)
    run = verified_run(point, seed)
    for (row, inp, _), checksum in zip(inputs, run['case_sha256'], strict=True):
        path = case_path(folder, row)
        check(sha256_file(path) == checksum, path)
        pred = verify_case(row, inp, read_json(path), run['context'], run['model'])
        yield row, inp, pred


def evaluate(point, seed):
    preflight()
    folder = prediction_folder(point, seed)
    if (folder/'complete.json').is_file():
        verified_run(point, seed)
        print('Verified previous validation', point, seed, flush=True)
        return
    check((point, seed) != (DEFAULT, EXISTING[0]), 'The original validation is read-only')
    with lock(folder):
        start = time()
        hardware, code = gpu(), revision()
        spec = spec_for(point, seed)
        protocol = folder/'protocol.json'
        if protocol.exists():
            check(read_json(protocol) == spec, protocol)
        else:
            save(protocol, spec)
        context = digest(spec)
        cfg = spec['config']
        rr = load_adapter(LocalReranker(ROOT, cfg), checkpoint(point, seed))
        check(rr.identity == spec['model_identity'], 'Model identity changed')
        inputs = development()
        checksums, scored = [], []
        print('Evaluating', point, seed, hardware, flush=True)
        for i, (row, inp, h) in enumerate(inputs, 1):
            path = case_path(folder, row)
            if path.exists():
                saved = read_json(path)
            else:
                pred, times, memory = measure(inp, row['report'], None, rr, cfg)
                saved = dict(identity=identity(row), context=context, model=spec['model'],
                             candidate_sha256=h, prediction=pred, hardware=hardware, code=code,
                             chunk_ids=[d['chunk_id'] for d in inp['documents']], prior=inp['prior'],
                             timings=times, **memory)
                save(path, saved)
            pred = verify_case(row, inp, saved, context, spec['model'])
            scored.append(dict(identity(row), position=row['position'], gold=row['gold'],
                               status=pred['status'], ranking=pred['ranking']))
            checksums.append(sha256_file(path))
            if i == 1 or i % 40 == 0:
                print(spec['model'], i, '/', len(inputs), round(time()-start, 1), flush=True)
        summary = SWEProtocol().summarize('validation', scored)
        check(summary['successful'] == 400 and not summary['failed'], summary)
        save(folder/'complete.json', receipt(start, context=context, model=spec['model'],
             protocol_sha256=sha256_file(protocol), case_sha256=checksums, hardware=hardware,
             success=summary['successful'], failed=summary['failed'], metrics=summary['metrics']))
        verified_run(point, seed)
        print('Finished', point, seed, summary['metrics'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('point', choices=POINTS)
    parser.add_argument('seed', type=int, choices=SEEDS)
    args = parser.parse_args()
    evaluate(args.point, args.seed)
