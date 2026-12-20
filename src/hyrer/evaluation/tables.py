"""Build the five paper tables from versioned evidence with one metric schema."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path

from hyrer.paths import ROOT

METRICS = ('MAP@10','MRR@10','Top1','Top5','Top10','Recall@10')
COLUMNS = ('experiment','dataset','split','scope','repository','method','seed','view','n',
           'failed_by_seed',*METRICS,'source')
SOURCES = {
    'rq1': [('external.csv','external','test'),('locagent.csv','external','test')],
    'rq2': [('test-components.csv','components','test'),('validation-components.csv','components','validation'),
            ('routes.csv','routes','test'),('blocks.csv','blocks','test'),
            ('loss-test-scores.csv','loss','test'),('loss-validation-scores.csv','loss','validation'),
            ('query.csv','query','test')],
    'rq3': [('test-weights.csv','weights','test'),('validation-weights.csv','weights','validation'),
            ('bounds.csv','normalization','test'),('depth.csv','depth','test'),
            ('depth-fixed.csv','depth_fixed_scores','test'),('capacity.csv','capacity','test'),
            ('generators.csv','generators','test'),('generators-common.csv','generators_common','test'),
            ('gate.csv','joint_gate','test'),('sensitivity.csv','distillation','validation'),
            ('sensitivity-seeds.csv','distillation','validation')],
    'rq4': [('projects.csv','swe_projects','test'),('ghrb.csv','transfer','external'),
            ('ghrb-projects.csv','ghrb_projects','external')],
}
RECOVERY = 'results/rq1/recovery/summary.csv'


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def csv_text(rows, columns):
    stream = io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=columns,lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def verify_evidence(root=ROOT):
    provenance=json.loads((root/'results/provenance.json').read_text())
    for file, record in provenance['files'].items():
        if hashlib.sha256((root/file).read_bytes()).hexdigest()!=record['sha256']:
            raise ValueError('Published evidence changed: '+file)
    return len(provenance['files'])


def metric_sources(rq, root):
    for filename, experiment, split in SOURCES[rq]:
        source=f'results/{rq}/{filename}'
        for row in read_csv(root/source):
            if row.get('method')=='B0':
                continue  # Historical two-student reference is not a release comparison.
            if experiment == 'query':
                if row['method'].endswith(('_Max', '_ABC')):
                    row['seed'] = '20261203'  # Adapter seed, not the shuffled request order.
                if row['scope'] != 'all' or row['method'].endswith('_Max'):
                    row['view'] = 'diagnostic'
            if experiment == 'distillation':
                row['method'] = row['setting']
                if 'seed' not in row:
                    row.update(seed='20261203/20261204 mean', failed_by_seed='0/0')
            yield source, experiment, split, row

    # The same evidence file covers two cohorts. Keep the original full-split
    # rows and expose the higher-budget estimates only in a separate view.
    if rq in ('rq1', 'rq4'):
        dataset, split = ('swe', 'test') if rq == 'rq1' else ('ghrb', 'external')
        for row in read_csv(root / RECOVERY):
            if row['dataset'] == dataset:
                yield RECOVERY, 'recovery', split, dict(
                    method=row['method'], n=row['n'], view='post_hoc', failed_by_seed=row['failed_after'],
                    **{metric: row['after_' + metric] for metric in METRICS})


def metric_rows(rq, root=ROOT):
    output=[]
    for source, experiment, split, row in metric_sources(rq, root):
        n=int(row.get('n') or (1294 if split=='test' else 400))
        method=row.get('method',row.get('arm',row.get('name','')))
        if not method:
            method=f"beta={row['beta']},lambda={row['prior_weight']}"
        item=dict(experiment=experiment,dataset='GHRB' if split=='external' else 'SWE',
                  split=split,scope=row.get('scope','common' if experiment=='generators_common' else 'all'),
                  repository=row.get('repository','all'),method=method,
                  seed=row.get('seed',''),view=row.get('view','primary'),n=n,
                  failed_by_seed=row.get('failed_by_seed','1' if split=='test' and experiment in ('weights','loss') else '0'),
                  source=source)
        if not item['seed']:
            item['seed'] = ({'GenLoc':'42/43 mean','E5':'20261203','LocAgent':'42',
                             'Agentless':'42','BLAgent':'42'}.get(method,'')
                            if item['dataset']=='SWE' else
                            {'GenLoc':'42','E5':'20261203','Agentless':'42','BLAgent':'42'}.get(method,''))
        for metric in METRICS:
            value=float(row[metric])
            if n<1 or not math.isfinite(value) or not 0<=value<=1:
                raise ValueError('Invalid metric in '+source)
            item[metric]=value
        output.append(item)
    return output


def timing_rows(root=ROOT):
    output = []
    for name in ('inference', 'routes', 'blocks', 'capacity', 'depth', 'generators', 'online', 'matched'):
        path = 'results/rq5/inference.csv' if name == 'inference' else f'results/rq5/{name}-timing.csv'
        for row in read_csv(root / path):
            output.append(dict(
                experiment=name, split=row.get('split', 'test'), method=row.get('method', 'E5'),
                phase=row.get('phase', row.get('stage')), n=row.get('successful', row.get('reports')),
                repeats=row.get('repeats', ''), total_seconds=row['total_seconds'],
                mean_seconds=row['mean_seconds'], median_seconds=row['median_seconds'],
                p95_seconds=row['p95_seconds'], peak_mib=row.get('peak_mib', row.get('process_peak_mib')),
                source=path))
    training = json.loads((root / 'results/rq5/training.json').read_text())
    for phase, key in [('train', 'train_including_overhead_s'), ('development', 'development_s')]:
        output.append(dict(experiment='training', split='train' if phase=='train' else 'validation', method='E5',
                           phase=phase, n=592 if phase=='train' else 400, total_seconds=training[key],
                           mean_seconds='', peak_mib='', source='results/rq5/training.json'))
    return output


def grid(rows, columns):
    lines = ['| ' + ' | '.join(columns) + ' |', '| ' + ' | '.join('---' for _ in columns) + ' |']
    for row in rows:
        values = []
        for key in columns:
            value = row[key]
            if key in METRICS or key.endswith('_MAP@10') or key in ('delta', 'low', 'high', 'holm'):
                value = f'{float(value):.6f}' if value != '' else '—'
            elif key.endswith(('seconds', 'mib')) and value != '':
                value = f'{float(value):.3f}'
            values.append(str(value).replace('|', '\\|'))
        lines.append('| ' + ' | '.join(values) + ' |')
    return '\n'.join(lines) + '\n'


def recovery_section(rq, root):
    folder = 'recovery' if rq == 'rq1' else '../rq1/recovery'
    dataset = 'swe' if rq == 'rq1' else 'ghrb'
    rows = [r for r in read_csv(root / RECOVERY) if r['dataset'] == dataset]
    return (
        '\n## Post-hoc retries of failed predictions\n\n'
        'Only previously failed cases received additional inference and output constraints. '
        'Original successes and the full denominator are fixed. The primary comparison above is unchanged.\n\n'
        + grid(rows, ['method', 'n', 'failed_before', 'failed_after', 'calls', 'before_MAP@10', 'after_MAP@10'])
        + f'\n[All six metrics and added budget]({folder}/summary.csv) · '
          f'[Merged report scores]({folder}/{dataset}-cases.csv) · '
          f'[Separate paired tests]({folder}/paired.csv)\n')


def query_section(rows, root):
    primary = [r for r in rows if r['experiment'] == 'query' and r['repository'] == 'all'
               and r['view'] == 'primary']
    paired = [r for r in read_csv(root / 'results/rq2/query-paired.csv') if r['scope'] == 'all']
    return (
        '\n## Functional hypothesis versus plain rewrite\n\n'
        'Both prompts use Qwen3-8B. Each arm generates, retrieves and reranks independently.\n\n'
        + grid(primary, ['method', 'n', 'failed_by_seed', *METRICS])
        + '\nMAP@10 differences are hypothesis minus rewrite. Intervals are pointwise 95% intervals. '
          'Holm correction covers the three stages.\n\n'
        + grid(paired, ['contrast', 'delta', 'low', 'high', 'holm', 'wins', 'ties', 'losses'])
        + '\n[Max and subset diagnostics](query.csv) · [Paired tests](query-paired.csv) · '
          '[Candidate overlap](query-overlap.csv) · [Latency](../rq5/table.md)\n')


def distillation_section(root):
    folder = root / 'results/rq3'
    paired = {r['contrast'].removesuffix('-reference'): r for r in read_csv(folder / 'sensitivity-paired.csv')}
    rows = read_csv(folder / 'sensitivity.csv')
    for r in rows:
        test = paired[r['setting']] if r['setting'] != 'reference' else {}
        r.update({k: test.get(k, '') for k in ('low', 'high', 'holm')})
    return (
        '\n## E5 distillation on the validation split\n\n'
        'Each setting changes one parameter. MAP@10 averages two seeds on the same 400 reports. '
        'Differences are relative to the frozen setting. Intervals are pointwise 95% intervals. '
        'The 13 Holm-adjusted comparisons are exploratory.\n\n'
        + grid(rows, ['setting', 'lr', 'rank', 'eta', 'epoch', 'MAP@10', 'delta', 'low', 'high', 'holm'])
        + '\n[Per-seed scores](sensitivity-seeds.csv) · [Paired tests](sensitivity-paired.csv) · '
          '[Figure](sensitivity.svg) · [PDF](sensitivity.pdf)\n')


def markdown(rq, rows, root=ROOT):
    text = f'# {rq.upper()}\n\nGenerated by `python scripts/evaluate.py --tables`. '
    if rq == 'rq5':
        text += ('Time is in seconds and memory is in MiB. [Complete timing data](timing.csv).\n\n'
                 '## Training and reranking\n\n'
                 'Training includes overhead. C scoring excludes retrieval and query generation.\n\n')
        columns = ['experiment', 'split', 'method', 'phase', 'n', 'total_seconds', 'mean_seconds', 'peak_mib']
        text += grid([r for r in rows if r['experiment'] not in ('online', 'matched')], columns)
        columns = ['method', 'phase', 'n', 'repeats', 'mean_seconds', 'median_seconds', 'p95_seconds', 'peak_mib']
        text += ('\n## Online requests with a ready index\n\n'
                 'Single RTX 4090, one request at a time. Each total includes generation, retrieval and reranking. '
                 'Model loading, warm-up and index loading are excluded. Only total_all includes failures. '
                 'Subphases overlap with their parent totals.\n\n')
        text += grid([r for r in rows if r['experiment'] == 'online'], columns)
        text += ('\n[Paired latency ratio](online-ratio.csv) · [Frozen ranking replay](online-replay.csv)\n\n'
                 '## Matched reranking inputs\n\n'
                 'All four scorers use the same Max and frozen E5 Joint texts, with batches of 8 and 4. '
                 'Each report contributes the mean of its two passes. These timings measure scoring only.\n\n')
        text += grid([r for r in rows if r['experiment'] == 'matched'], columns)
        return text + '\n[Paired ratios](matched-ratios.csv) · [Figure](inference.svg) · [PDF](inference.pdf)\n'

    text += ('All metrics use [0, 1]. Full-split scores count failures as zero. '
             'Scope and sample counts must match before comparing rows.\n\n'
             '[Complete metrics, including project and development rows](metrics.csv).\n\n')
    columns = ['experiment', 'dataset', 'split', 'scope', 'method', 'seed', 'n', 'failed_by_seed', *METRICS]
    selected = [r for r in rows if r['split'] != 'validation' and r['repository'] == 'all'
                and r['view'] == 'primary' and r['experiment'] != 'query']
    if rq == 'rq4':
        selected = [r for r in selected if r['scope'] in ('all', 'common')]
        selected.sort(key=lambda r: r['scope'] != 'all')
    text += grid(selected, columns)
    if rq in ('rq1', 'rq4'):
        return text + recovery_section(rq, root)
    if rq == 'rq2':
        return text + query_section(rows, root)
    return text + distillation_section(root)


def build_tables(root=ROOT, *, check=False):
    verified=verify_evidence(root)
    count=0
    for rq in ('rq1','rq2','rq3','rq4','rq5'):
        rows=timing_rows(root) if rq=='rq5' else metric_rows(rq,root)
        name='timing.csv' if rq=='rq5' else 'metrics.csv'
        columns=list(rows[0]) if rq=='rq5' else COLUMNS
        files={name:csv_text(rows,columns),'table.md':markdown(rq,rows,root)}
        for name,text in files.items():
            path=root/'results'/rq/name
            if check:
                if not path.exists() or path.read_text()!=text:
                    raise ValueError('Stale generated table: '+str(path))
            else:
                path.write_text(text,encoding='utf-8')
        count+=len(rows)
    return dict(evidence_files=verified,table_rows=count,mode='checked' if check else 'generated')
