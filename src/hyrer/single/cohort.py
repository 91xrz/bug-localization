"""Link the frozen report list, new replay cases and cited historical results by identity."""
import math

import numpy as np

from hyrer.config import read_json
from hyrer.data.snapshot import sha256_file
from hyrer.evaluation.protocol import FIELDS
from hyrer.retrieval.candidates import test_role
from hyrer.retrieval.embeddings import digest
from .common import SIZES, EXP, WORK, check
from .external import OUT, PUBLIC, RUNS, aligned, csv_rows
from .paired import TestBank
from .replay import METRICS, MAIN
from .retrieve import identity


def fields(row):
    return dict(position=row['position'], **identity(row), labels_sha256=row['labels_sha256'])


def mean(data):
    return math.fsum(data)/len(data)


def references(split, refs):
    """Use archived aggregate cells and per-report AP directly, without running a baseline."""
    path = OUT/f'{split}.json.gz'
    check(sha256_file(path) == read_json(OUT/'complete.json')['sources'][split], path)
    archive = read_json(path)
    check(archive['rows'] == [r['dataset_row'] for r in refs]
          and list(archive['methods']) == list(RUNS[split]), path)
    for filename, checksum in archive['sources'].items():
        check(sha256_file(PUBLIC/filename) == checksum, filename)
    checks = {(r['method'], r['location']): r for r in
              read_json(WORK/'fairness/complete.json')['checks'] if r['split'] == split}
    for method, versions in archive['methods'].items():
        original = versions['original']
        lists = []
        changed, removed = [], []
        for seed, location in enumerate(RUNS[split][method]):
            source = WORK/'fairness'/split/f'{method}-{seed}.json.gz'
            record = checks[method, location]
            check(record['sha256'] == sha256_file(source), source)
            saved = read_json(source)
            items = saved['cases']
            check(saved['location'] == location and saved['checksum'] == digest(items) and
                  len(items) == len(refs) == record['n'], source)
            for item, ref, failed in zip(items, refs, original['failed'], strict=True):
                check(item['dataset_row'] == ref['dataset_row']
                      and (item['status'] == 'failed') == bool(int(failed.split('/')[seed]))
                      and not any(test_role(p) for p in item['ranking']), source)
            lists.append(items)
            changed.append(record['changed'])
            removed.append(record['removed'])
        if any(changed):
            metrics = {k: [mean([r['metrics'][k] for r in by_seed])
                           for by_seed in zip(*lists, strict=True)] for k in FIELDS}
            for i, by_seed in enumerate(zip(*lists, strict=True)):
                if not any(r['removed'] for r in by_seed):
                    check(math.isclose(metrics['MAP@10'][i], original['ap'][i], abs_tol=1e-12),
                          (method, refs[i]['dataset_row']))
            auxiliary = dict(original, summary={k:mean(v) for k,v in metrics.items()}, ap=metrics['MAP@10'])
        else:
            auxiliary = dict(original)
        versions['filtered'] = dict(auxiliary, changed='/'.join(map(str, changed)),
                                    removed='/'.join(map(str, removed)))
    return archive['methods']


def old_routes(split, refs):
    if split == 'test':
        base = PUBLIC/'rq2/routes'
        names = ('A_filtered', 'AB', 'A_filtered+C', 'AB+C')
    else:
        base = PUBLIC/'rq4/ghrb'
        names = ('AB', 'E5')
    summaries = {r['method']:r for r in csv_rows(base.with_suffix('.csv'))
                 if r['repository'] == 'all' and r.get('scope', 'all') == 'all'}
    cases = csv_rows(base.with_name(base.name+'-cases.csv'))
    aligned(cases, refs)
    result = {}
    for name in names:
        row = summaries[name]
        check(int(row['n']) == len(refs), name)
        result['old-'+name] = dict(summary={k:float(row[k]) for k in FIELDS},
                                  failed_by_seed=row['failed_by_seed'],
                                  ap=[float(r[name+'_AP']) for r in cases])
    return result


def identity_checks(records, refs):
    for sample, row in zip(records, refs, strict=True):
        check(sample['identity'] == identity(row) and sample['labels_sha256'] == row['labels_sha256']
              and sample['position'] == row['position'], row['dataset_row'])


class Cohort:
    def __init__(self, split, refs, replayed, *, objectives=True, include_external=True):
        check(len(refs) == SIZES[split], split)
        self.refs = refs
        self.split = split
        self.repos = [r['repository'] for r in refs]
        self.bank = TestBank(self.repos)
        self.n = len(refs)
        self.cases = {}
        self.records = replayed
        for mode, data in replayed.items():
            identity_checks(data, refs)
            for raw in data[0]['cases']:
                name = (mode+'-' if mode != 'S3' else '') + raw
                self.cases[name] = [r['cases'][raw] for r in data]
        self.metrics = {name: {k:np.array([r['metrics'][k] for r in series], dtype=float)
                               for k in METRICS} for name, series in self.cases.items()}
        self.failures = {name: str(sum(r['status'] != 'ok' for r in data))
                         for name, data in self.cases.items()}
        if split == 'test' and objectives:
            self.metrics[MAIN] = self.metrics['Full']
            self.failures[MAIN] = self.failures['Full']
            for arm in EXP['objectives']:
                seeds = [f'{arm}-{s}' for s in EXP['seeds']]
                self.metrics[arm+'-mean'] = {
                    k:np.mean([self.metrics[run][k] for run in seeds], axis=0) for k in METRICS}
                self.failures[arm+'-mean'] = '/'.join(self.failures[run] for run in seeds)
        self.ap = {k:v['MAP@10'] for k,v in self.metrics.items()}
        if include_external and split in ('test', 'ghrb'):
            self.external = references(split, refs)
            self.history = old_routes(split, refs)

    def summary(self, name):
        return dict(method=name, n=self.n, failed_by_seed=self.failures[name],
                    **{k:mean(v) for k,v in self.metrics[name].items()})

    def first_changes(self, left, right):
        a, b = (self.metrics[name]['Top1'] for name in (left, right))
        gained, lost = int(sum(a>b)), int(sum(b>a))
        check(gained-lost == sum(a-b), 'Non-binary Top1 or broken identity')
        return dict(gained=gained, lost=lost, net=gained-lost)

    def rows(self):
        for i, ref in enumerate(self.refs):
            for name, series in self.cases.items():
                r = series[i]
                mode = name[:2] if name.startswith(('S0-', 'S1-', 'S2-')) else 'S3'
                yield dict(position=ref['position'], dataset_row=ref['dataset_row'], method=name,
                           status=r['status'], input_sha256=self.records[mode][i]['input_sha256'],
                           first_rank=r['first_rank'] or None, first_path=r['first_path'],
                           hit_ranks=r['hits'], **r['metrics'])

    def external_rows(self):
        for i, ref in enumerate(self.refs):
            row = fields(ref)
            for name, versions in self.external.items():
                for budget, record in versions.items():
                    row[f'{name}_{budget}_AP'] = record['ap'][i]
                    row[f'{name}_{budget}_failed'] = record['failed'][i]
            for name, record in self.history.items():
                row[f'{name}_AP'] = record['ap'][i]
            row.update(A_AP=self.ap['A'][i], Full_AP=self.ap['Full'][i])
            yield row
