"""Offline verification of the E1/E3/E5 test replication from the individual scores."""
import argparse
import csv
import gzip
from hashlib import sha256
from itertools import product
import json
import math
from statistics import fmean, stdev

from .objectives_plan import (ARMS, BASES, CONFIG, FIELDS, MEANS, MODELS, NEW, PLAN, PUBLIC,
                              ROOT, SEEDS, VIEWS, contrasts, file_hash, model_dir, prediction_dir,
                              read, require, validate)
from .public import MANIFEST, close, csv_rows, scores, verify_family
from .rq3_verify import supervision, train_order

FILES = ('training.csv','runs.csv','inputs.csv','scores.jsonl.gz','summary.csv','paired.csv',
         'objectives.svg','objectives.pdf','objectives.png',
         'table7.csv','table.md',*(f'{v}-cases.csv' for v in VIEWS))
REFS = ('audit/identities.csv','audit/pairs.csv','rq4/checkpoints.csv','cases/test-metrics.csv')
RQ3 = ROOT/'results/rq3-supplement'


def manifest(folder):
    return dict(plan_sha256=file_hash(CONFIG), split='test', reports=1294, seeds=SEEDS, epoch=3,
                new_fits=2, new_predictions=3882, adapted_predictions=11646, baseline_predictions=2588,
                weights=PLAN['views'], sha256={k:file_hash(folder/k) for k in FILES})


def rows(folder, name):
    with (folder/(name+'.csv')).open(newline='',encoding='utf-8') as stream:
        yield from csv.DictReader(stream)


def check_training(folder):
    keys, pairs, rms = supervision()
    require(len(keys)==591 and pairs==7092,'Training examples')
    old = {(r['arm'],int(r['seed']),int(r['epoch'])):r for r in csv_rows('rq4/checkpoints.csv')}
    for r in rows(ROOT/'results/blranker-sensitivity','training'):
        if r['run']=='reference' and int(r['seed'])==NEW and int(r['epoch'])<=3:
            old['E5',NEW,int(r['epoch'])] = r
    require(len(old)==21, 'Missing previous epochs')
    adapters, hashes = {},set()
    for (arm,seed,e),r in zip(product(ARMS,SEEDS,range(1,4)),rows(folder,'training'),strict=True):
        point = (arm,seed,e)
        expected = model_dir(arm,seed)/f'epoch{e}/adapter.safetensors'
        require((r['arm'],int(r['seed']),int(r['epoch'])) == point
                and r['objective']==PLAN['objectives'][arm] and int(r['step'])==e*148
                and int(r['pair_seed'])==20261203 and int(r['reports'])==591 and int(r['pairs'])==7092
                and (int(r['rank']),int(r['alpha']))==(8,16) and close(r['lr'],5e-5)
                and close(r['eta'],.125 if arm=='E5' else 0.)
                and (r['scale']=='' if arm=='E1' else close(r['scale'],rms))
                and int(r['reused'])==int(point in old) and 0<=float(r['mean_loss'])<math.inf
                and r['order_sha256']==train_order(keys,seed,e)
                and r['checkpoint']==str(expected.relative_to(ROOT))
                and all(len(r[k])==64 for k in ('sha256','protocol_sha256','losses_sha256')),point)
        if point in old:
            require(all(r[k]==old[point][k] for k in ('mean_loss','sha256','losses_sha256')),point)
        hashes.add(r['sha256'])
        if e==3:
            adapters[f'{arm}-{seed}'] = r['sha256']
    require(len(hashes)==27 and len(adapters)==9, 'Repeated or incomplete weights')
    return adapters


def check_runs(folder, adapters):
    records = {}
    for name,run in zip(MODELS,rows(folder,'runs'),strict=True):
        new = name.endswith(f'-{NEW}')
        prior = str((prediction_dir(name)/'complete.json').relative_to(ROOT))
        require((run['model'],run['split'],run['mode'])==(name,'test','S3')
                and (int(run['n']),int(run['failed']),int(run['new_predictions']))==(1294,0,int(new))
                and run['adapter_sha256']==adapters.get(name,'')
                and run['cohort_sha256']==PLAN['input_sha256']['artifacts/work/retrieval/S3/test/complete.json']
                and (new or run['receipt_sha256']==PLAN['input_sha256'][prior])
                and all(len(run[k])==64 for k in ('receipt_sha256','protocol_sha256','cases_sha256')),name)
        records[name]=run
    require(len({r['cases_sha256'] for r in records.values()})==11,'Reused model scores')
    return records


def reconstruct(paths, prior, owners, chunks, joint, gold):
    """Rebuild file Max, then move only entries in that model's top ten."""
    n = len(paths)
    require(0<n<=50 and len(prior)==len(set(paths))==n and len(chunks)==len(owners)
            and set(owners)==set(range(n)) and len(joint)==min(n,10)
            and all(owners.count(i)<=3 for i in range(n)) and all(0<=p<=1 for p in prior)
            and all(map(math.isfinite, chunks+joint)), 'Invalid candidate scores')
    z = [-math.inf]*n
    for i,v in zip(owners,chunks,strict=True):
        z[i] = max(z[i],v)
    order = sorted(range(n),key=lambda i:-z[i])
    u = dict(zip(order[:10],joint,strict=True))
    rankings = {'max':order}
    for view,(b,w) in PLAN['views'].items():
        head = sorted(order[:10],key=lambda i:-((1-b)*z[i]+b*u[i]+w*prior[i]))
        rankings[view] = head+order[10:]
    return {view:scores([j+1 for j in ids],paths,gold)[1] for view,ids in rankings.items()}


def check_cases(folder, runs):
    refs = [r for r in csv_rows('audit/identities.csv') if r['split']=='test']
    positions = read(ROOT/'data/splits/protocol.json')['positions']['test']
    swe = read(ROOT/'data/splits/swe_full.json')['samples']
    require(len(set(positions))==len(positions)==1294,'Test split')
    old = {}
    for r in csv_rows('cases/test-metrics.csv'):
        name = 'E5-20261203' if r['method']=='Full' else r['method']
        if name in runs:
            old[name,int(r['position'])] = r
    require(len(old)==8*1294,'Prior test run coverage')
    series = {v:{k:[] for k in (*MODELS,*MEANS)} for v in VIEWS}
    checksums = {k:[] for k in MODELS}
    with gzip.open(folder/'scores.jsonl.gz','rt',encoding='utf-8') as stream:
        for pos, ref, inp, prior_ap in zip(positions,refs,rows(folder,'inputs'),rows(RQ3,'objective-ap'),strict=True):
            require(all(str(v)==ref[k] for k,v in swe[pos-1].items())
                    and all(inp[k]==ref[k]==prior_ap[k] for k in ('position','dataset_row','repository','issue_id'))
                    and int(inp['position'])==pos, pos)
            labels = json.loads(ref['original_gold'])
            require(labels and sha256(json.dumps(labels).encode()).hexdigest()==ref['labels_sha256'],pos)
            paths,p,owners = [json.loads(inp[k]) for k in ('paths','prior','chunk_file')]
            for name in MODELS:
                item = json.loads(next(stream))
                require(item['model']==name and item['position']==pos and len(item['case_sha256'])==64,(pos,name))
                checksums[name].append(item['case_sha256'])
                m = reconstruct(paths,p,owners,item['chunks'],item['joint'],set(labels))
                if (name,pos) in old:
                    base = old[name,pos]
                    require(base['input_sha256']==inp['input_sha256'] and base['status']=='ok'
                            and all(close(m['frozen'][k],base[k]) for k in FIELDS), (name,pos))
                    if name!='4B':
                        require(close(m['max']['MAP@10'],prior_ap['Max-'+name]),(name,'max',pos))
                for v in VIEWS:
                    series[v][name].append(m[v])
            for view in VIEWS:
                for arm in ARMS:
                    group = [series[view][f'{arm}-{s}'][-1] for s in SEEDS]
                    series[view][arm+'-mean'].append({k:fmean(g[k] for g in group) for k in FIELDS})
        require(next(stream,None) is None,'Trailing raw scores')
    for name,ids in checksums.items():
        require(len(set(ids))==1294 and sha256(json.dumps(ids).encode()).hexdigest()==runs[name]['cases_sha256'],name)
    return refs, series


def check_tables(folder, refs, series):
    index = {}
    summaries = rows(folder,'summary')
    for view in VIEWS:
        cases = rows(folder,view+'-cases')
        for method,metrics in series[view].items():
            for ref,m in zip(refs,metrics,strict=True):
                row = next(cases)
                require(row['method']==method and
                        all(row[k]==ref[k] for k in ('position','dataset_row','repository','issue_id'))
                        and all(close(row[k],m[k]) for k in FIELDS),(view,method,ref['position']))
            avg = next(summaries)
            require((avg['view'],avg['method'],int(avg['n']),int(avg['failed']))==(view,method,1294,0)
                    and all(close(avg[k],fmean(m[k] for m in metrics)) for k in FIELDS), (view,method))
            index[view,method]=avg
            if method in MEANS:
                maps = [float(index[view,method[:2]+'-'+str(s)]['MAP@10']) for s in SEEDS]
                require(avg['top1_count']=='' and close(avg['MAP_sd'],stdev(maps)) and
                        close(avg['first_two_MAP'],fmean(maps[:2])) and close(avg['change_pp'],100*(fmean(maps)-fmean(maps[:2]))),method)
            else:
                require(int(avg['top1_count'])==sum(m['Top1'] for m in metrics) and
                        avg['MAP_sd']==avg['first_two_MAP']==avg['change_pp']=='',method)
        require(next(cases,None) is None,view)
    require(next(summaries,None) is None,'Extra metrics')
    for (view,method),avg in index.items():
        require(close(avg['gap_4B_pp'],100*(float(index[view,'4B']['MAP@10'])-float(avg['MAP@10']))),(view,method))
    for old,r in zip(rows(RQ3,'table7'),rows(folder,'table7'),strict=True):
        method = old['method']
        require(r['method']==method and int(r['n'])==1294,method)
        for v in VIEWS:
            m = index[v,method]
            require(close(r[v+'_MAP'],m['MAP@10']) and close(r[v+'_gap_pp'],m['gap_4B_pp']),method)
            if v!='current':
                require(close(m['first_two_MAP'] or m['MAP@10'],old['Max_MAP@10' if v=='max' else 'Full_MAP@10']),method)


def check_tests(folder, refs, series, statistics):
    paired = list(rows(folder,'paired'))
    require(len(paired)==36, 'Wrong comparison count')
    repos = [r['repository'] for r in refs]
    for view in VIEWS:
        group = [t for t in paired if t['view']==view]
        require([(t['left'],t['right']) for t in group]==contrasts()
                and all(t['family']=='objectives_three_seeds_'+view for t in group),view)
        values = {name:[m['MAP@10'] for m in ms] for name,ms in series[view].items()}
        verify_family(group,values)
        if statistics:
            from hyrer.evaluation.statistics import inference
            for t in group:
                delta = [a-b for a,b in zip(values[t['left']],values[t['right']],strict=True)]
                res = inference(delta,repos,**PLAN['statistics'])
                lo,hi = res['ci95_project_stratified_bootstrap']
                require(close(100*lo,t['low_pp']) and close(100*hi,t['high_pp'])
                        and close(res['p_two_sided_paired_randomization'],t['p_raw']),t['left'])
            print('Recomputed all paired statistics for',view)


def verify(folder=PUBLIC, *, statistics=False):
    validate()
    for rel in REFS:
        key = 'results/blranker/'+rel
        require(file_hash(ROOT/key)==read(MANIFEST)['sha256'][key],key)
    require(file_hash(RQ3/'objective-ap.csv')==read(RQ3/'manifest.json')['sha256']['objective-ap.csv'],'Original AP')
    require(read(folder/'manifest.json')==manifest(folder),'Replication files changed')
    runs = check_runs(folder,check_training(folder))
    refs, series = check_cases(folder,runs)
    check_tables(folder,refs,series)
    check_tests(folder,refs,series,statistics)
    print('Verified 27 epochs, 11,646 adapted test predictions (3,882 new), 2,588 baseline predictions and 36 tests.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--statistics',action='store_true')
    verify(statistics=parser.parse_args().statistics)
