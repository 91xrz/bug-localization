"""Extract and verify the per-report evidence for each test model, including v1 baselines."""
import gzip
from itertools import product
import json
import math
from statistics import fmean

from hyrer.config import ROOT, read_json
from hyrer.evaluation.protocol import score_ranking
from hyrer.reranking.inference import fuse_scores
from hyrer.retrieval.embeddings import digest
from .common import CFG, check
from .infer import FREEZE, MAIN, settings, verify_case
from .objectives_eval import COHORT, case_path, evidence, test_cases, test_spec
from .objectives_plan import (ARMS, BASES, FIELDS, MODELS, NEW, PLAN, SEEDS, VIEWS, file_hash,
                              model_dir, prediction_dir, validate)
from .objectives_train import matched
from .public import close
from .sensitivity_report import input_rows
from .tables import csv_file


def training_rows():
    for arm, seed in product(ARMS, SEEDS):
        folder = model_dir(arm, seed)
        expected = matched(arm, seed)
        protocol = read_json(folder/'protocol.json')
        run = read_json(folder/'complete.json')
        check(expected == run['epochs'][2]['sha256'], folder)
        previous = 0.
        for i, entry in enumerate(run['epochs'][:3], 1):
            dest = folder/f'epoch{i}'
            loss_path = dest/'losses.json.gz'
            raw = read_json(loss_path)
            losses = raw['losses']
            adapter = dest/'adapter.safetensors'
            check(len(losses) == len(set(raw['report_order'])) == 591 and
                  all(v >= 0 and math.isfinite(v) for v in losses) and
                  sum(losses)/591 == entry['mean_loss'] and file_hash(adapter) == entry['sha256'], dest)
            yield dict(arm=arm, seed=seed, epoch=i, step=i*148, reused=int(arm=='E5' or seed!=NEW),
                       reports=protocol['eligible_reports'], pairs=protocol['pair_count'],
                       objective=protocol['objective'], pair_seed=protocol['pair_seed'],
                       lr=protocol['learning_rate'], rank=protocol['rank'], alpha=protocol['alpha'],
                       eta=protocol['eta'], scale=protocol['scale'], mean_loss=entry['mean_loss'],
                       seconds=entry['cumulative_seconds']-previous, order_sha256=digest(raw['report_order']),
                       losses_sha256=file_hash(loss_path), protocol_sha256=file_hash(folder/'protocol.json'),
                       checkpoint=str(adapter.relative_to(ROOT)), sha256=entry['sha256'])
            previous = entry['cumulative_seconds']


def source(name):
    folder = prediction_dir(name)
    spec = read_json(folder/'protocol.json')
    record = read_json(folder/'complete.json')
    if name.endswith(f'-{NEW}'):
        check(spec == test_spec(name.split('-')[0]), name)
    else:
        cfg, adapter = settings('S3', 'test', name)
        check(spec['config'] == cfg and spec['adapter_sha256'] == adapter
              and spec['online'] == (name in (*BASES, MAIN)), name)
    check(spec['model'] == record['model'] == name and record['protocol_sha256']==file_hash(folder/'protocol.json')
          and (spec['mode'],spec['split']) == ('S3','test') and record['context']==digest(spec)
          and record['config_sha256']==digest(CFG) and spec['fusion']==CFG['fusion']
          and spec['cohort_sha256']==file_hash(COHORT) and spec['lock_sha256']==file_hash(FREEZE)
          and record['failed']==0 and record['success']==len(record['case_sha256'])==1294, folder)
    if name not in BASES:
        arm, seed = name.split('-')
        check(spec['adapter_sha256'] == matched(arm, int(seed)) and
              spec['model_identity'] == read_json(model_dir(arm, int(seed))/'model.json'), name)
    return record, spec


def collect(folder, models=MODELS):
    validate(local=True)
    runs = {name:source(name) for name in models}
    metrics = {view:{name:[] for name in models} for view in VIEWS}
    inputs = []
    with gzip.GzipFile(filename=str(folder/'scores.jsonl.gz'), mode='wb', mtime=0) as raw:
        for i, (row, proof) in enumerate(test_cases()):
            inp = evidence(row,proof)
            ref, = input_rows([(row,inp,proof['input'])])
            inputs.append(dict(ref, issue_id=row['issue_id']))
            for name, (run, _) in runs.items():
                path = case_path(prediction_dir(name),row)
                checksum = run['case_sha256'][i]
                check(file_hash(path)==checksum,path)
                pred = verify_case(row,inp,read_json(path),run['context'],name)
                check(pred['status']=='ok',path)
                order = pred['order']
                ranks = {'max':order}
                for view,(beta,prior) in PLAN['views'].items():
                    ranks[view] = fuse_scores(order,pred['z'],pred['u'],inp['prior'],10,beta,prior)
                check(ranks['frozen']==pred['ranking'],path)
                for view, ranking in ranks.items():
                    metrics[view][name].append(score_ranking('ok',ranking,row['gold']))
                item = dict(model=name, position=row['position'], case_sha256=checksum,
                            chunks=pred['chunks'], joint=[pred['u'][p] for p in order[:10]])
                raw.write((json.dumps(item,separators=(',',':'),allow_nan=False)+'\n').encode())
            if (i+1)%100==0 or i+1==1294:
                print('Verified test cases',i+1,'/',1294,'for',len(runs),'models',flush=True)
    records = []
    for name, (run, spec) in runs.items():
        new = name.endswith(f'-{NEW}')
        if new:
            check(all(close(fmean(v[k] for v in metrics['frozen'][name]),run['metrics'][k])
                      for k in FIELDS),name)
        records.append(dict(model=name, split='test', mode='S3', n=run['success'], failed=run['failed'],
                            new_predictions=int(new), adapter_sha256=spec['adapter_sha256'],
                            cohort_sha256=spec['cohort_sha256'], protocol_sha256=run['protocol_sha256'],
                            receipt_sha256=file_hash(prediction_dir(name)/'complete.json'),
                            cases_sha256=digest(run['case_sha256'])))
    csv_file(folder/'runs.csv',records)
    csv_file(folder/'inputs.csv',inputs)
    return inputs, metrics
