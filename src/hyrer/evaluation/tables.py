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
            ('loss-test-scores.csv','loss','test'),('loss-validation-scores.csv','loss','validation')],
    'rq3': [('test-weights.csv','weights','test'),('validation-weights.csv','weights','validation'),
            ('bounds.csv','normalization','test'),('depth.csv','depth','test'),
            ('depth-fixed.csv','depth_fixed_scores','test'),('capacity.csv','capacity','test'),
            ('generators.csv','generators','test'),('generators-common.csv','generators_common','test'),
            ('gate.csv','joint_gate','test')],
    'rq4': [('projects.csv','swe_projects','test'),('ghrb.csv','transfer','external'),
            ('ghrb-projects.csv','ghrb_projects','external')],
}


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


def metric_rows(rq, root=ROOT):
    output=[]
    for filename, experiment, split in SOURCES[rq]:
        source=f'results/{rq}/{filename}'
        for row in read_csv(root/source):
            if row.get('method')=='B0':
                continue  # Historical two-student reference is not a release comparison.
            n=int(row.get('n') or (1294 if split=='test' else 400))
            method=row.get('method',row.get('arm',row.get('name','')))
            if not method:
                method=f"beta={row['beta']},lambda={row['prior_weight']}"
            item=dict(experiment=experiment,dataset='GHRB' if filename.startswith('ghrb') else 'SWE',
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
    output=[]
    for row in read_csv(root/'results/rq5/inference.csv'):
        output.append(dict(experiment='inference',split=row['split'],method='E5',phase=row['stage'],
                           n=row['reports'],total_seconds=row['total_seconds'],mean_seconds=row['mean_seconds'],
                           peak_mib=row['process_peak_mib'],source='results/rq5/inference.csv'))
    for name in ['routes','blocks','capacity','depth','generators']:
        path=f'results/rq5/{name}-timing.csv'
        for row in read_csv(root/path):
            output.append(dict(experiment=name,split='test',method=row['method'],phase=row['phase'],n=row['successful'],
                               total_seconds=row['total_seconds'],mean_seconds=row['mean_seconds'],
                               peak_mib=row['process_peak_mib'],source=path))
    training=json.loads((root/'results/rq5/training.json').read_text())
    for phase,key in [('train','train_including_overhead_s'),('development','development_s')]:
        output.append(dict(experiment='training',split='train' if phase=='train' else 'validation',method='E5',
                           phase=phase,n=592 if phase=='train' else 400,total_seconds=training[key],
                           mean_seconds='',peak_mib='',source='results/rq5/training.json'))
    return output


def markdown(rq, rows):
    text=f'# {rq.upper()}\n\nGenerated by `python scripts/evaluate.py --tables`. '
    if rq=='rq5':
        text+='Time is in seconds. Training includes overhead; scoring excludes retrieval and hypothesis generation.\n\n'
        columns=['experiment','split','method','phase','n','total_seconds','mean_seconds','peak_mib']
        selected=rows
    else:
        text+='All metrics use [0, 1]. SWE uses the complete split with failures scored as zero. '
        text+='Scope and sample counts must match before comparing rows.\n\n'
        text+='[Complete metrics, including project and development rows](metrics.csv).\n\n'
        if rq=='rq1':
            text+='LocAgent passed test-scope verification; the original full-run audit remains failed. It is a descriptive addition to the original six-method comparison family.\n\n'
        columns=['experiment','dataset','split','scope','method','seed','n','failed_by_seed',*METRICS]
        selected=[r for r in rows if r['split']!='validation' and r['repository']=='all' and r['view']=='primary']
        if rq=='rq4':
            selected=[r for r in selected if r['scope'] in ('all','common')]
            selected.sort(key=lambda r:r['scope']!='all')
    text+='| '+' | '.join(columns)+' |\n| '+' | '.join('---' for _ in columns)+' |\n'
    for row in selected:
        values=[]
        for key in columns:
            value=row[key]
            if key in METRICS:
                value=f'{float(value):.6f}'
            elif key.endswith(('seconds','mib')) and value!='':
                value=f'{float(value):.3f}'
            values.append(str(value).replace('|','\\|'))
        text+='| '+' | '.join(values)+' |\n'
    return text


def build_tables(root=ROOT, *, check=False):
    verified=verify_evidence(root)
    count=0
    for rq in ('rq1','rq2','rq3','rq4','rq5'):
        rows=timing_rows(root) if rq=='rq5' else metric_rows(rq,root)
        name='timing.csv' if rq=='rq5' else 'metrics.csv'
        columns=list(rows[0]) if rq=='rq5' else COLUMNS
        files={name:csv_text(rows,columns),'table.md':markdown(rq,rows)}
        for name,text in files.items():
            path=root/'results'/rq/name
            if check:
                if not path.exists() or path.read_text()!=text:
                    raise ValueError('Stale generated table: '+str(path))
            else:
                path.write_text(text,encoding='utf-8')
        count+=len(rows)
    return dict(evidence_files=verified,table_rows=count,mode='checked' if check else 'generated')
