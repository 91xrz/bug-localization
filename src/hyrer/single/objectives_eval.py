"""Score every S3 test case with the prespecified epoch-3 adapter of the third seed."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import os
from time import time

from hyrer.config import ROOT, read_json
from hyrer.evaluation.protocol import SWEProtocol
from hyrer.reranking.model import LocalReranker
from hyrer.retrieval.embeddings import digest
from hyrer.training.adapter import load_adapter
from .common import CFG, EXP, check, receipt, reports, revision, save
from .infer import FREEZE, MAIN, measure, settings, verify_case
from .objectives_plan import (ARMS, CONFIG, NEW, PLAN, file_hash, model_dir, prediction_dir,
                              validate)
from .objectives_train import matched
from .retrieve import DEST, candidate, identity, paths
from .supervision import gpu, lock

COHORT = DEST/'S3/test/complete.json'


def test_cases():
    rows = reports('test')
    proof = read_json(COHORT)
    check(proof['success'] == len(rows) == PLAN['reports'] and proof['failed'] == proof['empty'] == 0
          and (proof['mode'],proof['split']) == ('S3','test')
          and proof['config_sha256'] == digest(CFG), COHORT)
    SWEProtocol().summarize('test', [dict(r, status='ok', ranking=[]) for r in rows])
    return list(zip(rows, proof['rows'], strict=True))


def evidence(row, proof):
    path = paths('S3', 'test', row['dataset_row'])[1]
    inp = candidate('S3', 'test', row)
    check(proof['row'] == row['dataset_row'] and file_hash(path) == proof['candidate']
          and digest(inp) == proof['input'] and inp['mode'] == 'single_route'
          and inp['retrieval_backend'] == 'local_exact_cosine' and inp['paths'] and inp['status']=='ok', path)
    return inp


def test_spec(arm):
    validate(local=True)
    cfg, _ = settings('S3','test', MAIN)  # includes the v1 deployment/validation lock
    return dict(model=f'{arm}-{NEW}', mode='S3', split='test', config=cfg, online=False,
                adapter_sha256=matched(arm, NEW), epoch=PLAN['epoch'], seed=NEW,
                model_identity=read_json(model_dir(arm, NEW)/'model.json'), fusion=CFG['fusion'],
                cohort_sha256=file_hash(COHORT), lock_sha256=file_hash(FREEZE),
                plan_sha256=file_hash(CONFIG), warmup=[r['dataset_row'] for r in reports('test')[:EXP['warmups']]])


def case_path(folder, row):
    return folder/'cases'/f"{row['dataset_row']:04d}.json.gz"


def worker(arm, spec, device, part, parts):
    # Partition whole reports only. No change to either scoring batch or the Max head.
    os.environ['CUDA_VISIBLE_DEVICES'] = str(device)
    hardware, code = gpu(), revision()
    cfg = spec['config']
    model = spec['model']
    folder = prediction_dir(model)
    epoch = model_dir(arm, NEW)/f"epoch{PLAN['epoch']}"
    check(file_hash(epoch/'adapter.safetensors') == spec['adapter_sha256'], epoch)
    rr = load_adapter(LocalReranker(ROOT, cfg), epoch)
    check(rr.identity == spec['model_identity'], model)
    cases = test_cases()
    for row, proof in cases[:EXP['warmups']]:
        measure(evidence(row, proof), row['report'], None, rr, cfg)
    pending = cases[part::parts]
    context = digest(spec)
    start = time()
    for i, (row, proof) in enumerate(pending, 1):
        path = case_path(folder, row)
        if not path.exists():
            inp = evidence(row, proof)
            pred, times, memory = measure(inp, row['report'], None, rr, cfg)
            saved = dict(identity=identity(row), context=context, model=model, candidate_sha256=proof['input'],
                         prediction=pred, hardware=hardware, code=code, timings=times, **memory,
                         chunk_ids=[d['chunk_id'] for d in inp['documents']], prior=inp['prior'])
            verify_case(row, inp, saved, context, model)
            save(path, saved)
        if i == 1 or i % 40 == 0 or i == len(pending):
            print(model, 'GPU', device, i, '/', len(pending), round(time()-start, 1), flush=True)


def complete(folder, spec, start):
    cases = test_cases()
    files = set((folder/'cases').glob('*.json.gz'))
    check(files == {case_path(folder, r) for r, _ in cases}, 'Missing or extra cases')
    checksums, scored, devices = [], [], {}
    context = digest(spec)
    for row, proof in cases:
        path = case_path(folder, row)
        inp = evidence(row, proof)
        saved = read_json(path)
        pred = verify_case(row, inp, saved, context, spec['model'])
        scored.append(dict(identity(row), position=row['position'], gold=row['gold'],
                           status=pred['status'], ranking=pred['ranking']))
        checksums.append(file_hash(path))
        device = saved['hardware']['device']
        devices[device] = devices.get(device, 0)+1
    summary = SWEProtocol().summarize('test', scored)
    check(summary['successful'] == 1294 and summary['failed'] == 0, summary)
    path = folder/'complete.json'
    fields = dict(model=spec['model'], context=context, protocol_sha256=file_hash(folder/'protocol.json'),
                  case_sha256=checksums, devices=devices, success=summary['successful'], failed=summary['failed'],
                  metrics=summary['metrics'])
    if path.exists():
        prior = read_json(path)
        check(all(prior[k] == v for k,v in fields.items()) and prior['config_sha256'] == digest(CFG), path)
    else:
        save(path, receipt(start, **fields))
    print(spec['model'], 'verified', len(scored), 'test reports', devices, summary['metrics'], flush=True)


def evaluate(arm, devices):
    check(devices and len(devices)==len(set(devices)) and min(devices)>=0, devices)
    start = time()
    spec = test_spec(arm)
    folder = prediction_dir(spec['model'])
    with lock(folder):
        protocol = folder/'protocol.json'
        if protocol.exists():
            check(read_json(protocol) == spec, protocol)
        else:
            save(protocol, spec)
        if not (folder/'complete.json').exists():
            if len(devices) == 1:
                worker(arm, spec, devices[0], 0, 1)
            else:
                with ProcessPoolExecutor(len(devices), mp_context=get_context('spawn')) as pool:
                    jobs = [pool.submit(worker, arm, spec, device, i, len(devices))
                            for i, device in enumerate(devices)]
                    for job in jobs:
                        job.result()
        complete(folder, spec, start)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=ARMS)
    parser.add_argument('devices', type=int, nargs='+')
    args = parser.parse_args()
    evaluate(args.arm, args.devices)
