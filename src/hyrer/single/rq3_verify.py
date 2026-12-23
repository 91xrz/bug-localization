"""Validate published RQ3 tables, including a full recalculation with only the standard library."""
import csv
from hashlib import sha256
from itertools import product
import json
import math
import random
from statistics import fmean, median, quantiles

from .public import (ROOT, METRICS, MANIFEST, close, csv_rows, file_hash, read, require, scores,
                     verify_family)
from . import s2_verify

CONFIG = ROOT/'configs/rq3-supplement.json'
PLAN = read(CONFIG)
OUT = ROOT/'results'/PLAN['name']
SEEDS = PLAN['control']['seeds']
BASE = ('E1','E3','E5')
ARMS = (*BASE,'NoScale')
WIDTHS = (5,10,20,50)
FILES = (
    'cached.md','terms.csv','original-max-full.csv','cached-orders.csv','cached-ap.csv',
    'validation-grid.csv','validation-head.csv','validation-regions.csv',
    'validation-heatmap.svg','validation-heatmap.png','validation-heatmap.pdf',
    'width-results.md','width.csv','width-orders.csv','width-ap.csv','joint-scores.csv',
    'width-timings.csv','paired-components.csv','analysis.md','max-full.csv','training.csv',
    'runs.csv','control-orders.csv','control-timings.csv','objective-scores.csv',
    'objective-ap.csv','paired-objectives.csv','batch-check.csv','batch-lengths.csv','timing-probe.csv',
    'gold-ranks.csv','transitions.csv')


def manifest():
    return dict(plan=file_hash(CONFIG),sha256={name:file_hash(OUT/name) for name in FILES})


def rows(key):
    with (OUT/(key+'.csv')).open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))


def matches(row,ref,keys=('position','dataset_row')):
    require(all(row[k]==ref[k] for k in keys),(keys,ref['position']))


def inputs():
    for path,checksum in PLAN['input_sha256'].items():
        if not path.startswith('artifacts/'):
            require(file_hash(ROOT/path)==checksum,path)
    hashes = read(MANIFEST)['sha256']
    for name in ('cases/validation-metrics','rq3/paired-objectives','rq3/terms','rq3/objectives',
                 'audit/pairs','rq4/checkpoints'):
        rel = 'results/blranker/'+name+'.csv'
        require(file_hash(ROOT/rel)==hashes[rel],rel)
    require(read(s2_verify.OUT/'manifest.json')==s2_verify.manifest(),'S2 tables changed')
    identities,gold,groups = s2_verify.original()
    s2_verify.accuracy(identities,gold,groups)
    return identities,gold,groups


def development():
    refs = [r for r in csv_rows('audit/identities.csv') if r['split']=='validation']
    old = [r for r in csv_rows('cases/validation-metrics.csv') if r['method']=='Full']
    positions = read(ROOT/'data/splits/protocol.json')['positions']['validation']
    require(len(positions)==400 and not PLAN['validation']['allow_selection'],'Expected development cohort')
    cases = []
    for pos,ref,base,r in zip(positions,refs,old,rows('validation-head'),strict=True):
        matches(r,ref)
        matches(r,base,('position','dataset_row','input_sha256'))
        paths,z,u,p = [json.loads(r[k]) for k in ('files','z','u','p')]
        require(int(r['position'])==pos and 0<len(set(paths))==len(paths)==len(z)==len(u)==len(p)<=10
                and z==sorted(z,reverse=True) and all(0<=v<=1 for v in p)
                and all(math.isfinite(v) for v in z+u),pos)
        cases.append((paths,z,u,p,set(json.loads(ref['original_gold'])),base))
    grid = rows('validation-grid')
    coords = product(PLAN['validation']['beta'],PLAN['validation']['prior'])
    values = {}
    for (b,w),row in zip(coords,grid,strict=True):
        require((float(row['beta']),float(row['prior_weight']),int(row['n']))==(b,w,400),row)
        observed = []
        for files,z,u,p,gold,base in cases:
            order = sorted(range(len(z)),key=lambda i:-((1-b)*z[i]+b*u[i]+w*p[i]))
            _,m = scores([i+1 for i in order],files,gold)
            if (b,w)==(.25,4.):
                require(all(close(m[k],base[k]) for k in METRICS[:6]),base['position'])
            observed.append(m)
        for k in METRICS[:6]:
            require(close(fmean(m[k] for m in observed),row[k]),(b,w,k))
        values[b,w] = float(row['MAP@10'])
    default,high = values[.25,4.],max(values.values())
    local = []
    for (b,w),row in zip(values,grid,strict=True):
        near = .15<=b<=.35 and 3<=w<=5
        delta = 100*(values[b,w]-default)
        require(int(row['default'])==int((b,w)==(.25,4.)) and bool(int(row['local']))==near
                and close(row['delta_pp'],delta) and close(row['gap_to_best_pp'],100*(high-values[b,w]))
                and bool(int(row['within_default']))==(abs(delta)<=.5),(b,w))
        if near:
            local.append(values[b,w])
    require(len(grid)==357 and len(local)==25,'Sensitivity grid size')
    for (label,v),row in zip([('all',values.values()),('local',local)],rows('validation-regions'),strict=True):
        require(row['scope']==label and int(row['n'])==len(v) and close(row['default_map'],default)
                and close(row['max_map'],max(v)) and close(row['min_map'],min(v)) and close(row['mean_map'],fmean(v))
                and int(row['within_default'])==sum(100*abs(x-default)<=.5 for x in v)
                and int(row['within_best'])==sum(100*(high-x)<=.5 for x in v),label)
    print('Verified all 357 validation combinations on the frozen 400 reports.',flush=True)


def rank(order,z,u,p,weights,h):
    """All four arrays refer to Max order. The public order itself holds one-based A indices."""
    a,b,c = weights
    n = min(h,len(order))
    head = sorted(range(n),key=lambda i:-(a*z[i]+b*u[i]+c*p[i]))
    return [order[i] for i in head]+order[n:]


def width_name(h,joint):
    return ('Full' if joint else 'NoJoint') if h==10 else f'H{h}'+('' if joint else '-NoJoint')


def recompute(row,saved,wide,timer):
    order,z,u,p,probe = [json.loads(row[k]) for k in ('A_indices','z','u','p','probe_5')]
    n = len(order)
    require(n==len(z)==len(u)==len(p)==int(timer['files']) and order==saved['Max'] and
            len(probe)==min(5,n) and all(math.isfinite(v) for v in z+u+probe) and
            sorted(zip(z,order),key=lambda v:(-v[0],v[1]))==list(zip(z,order)),row['position'])
    prior = [v for _,v in sorted(zip(order,p))]
    require(prior==sorted(p,reverse=True) and all(0<=v<=1 for v in p),row['position'])
    require(saved['M']==sorted(order[:10])+order[10:] and order==saved['Max-'+PLAN['main']]
            and saved['Full']==saved[PLAN['main']],row['position'])
    for name,weights in [('Joint',(0,1,0)),('NoMax',(0,.25,4)),('NoPrior',(.75,.25,0)),
                         ('Full',(.75,.25,4)),('NoJoint',(.75,0,4))]:
        require(rank(order,z,u,p,weights,10)==saved[name],(row['position'],name))
    for h,joint in product(WIDTHS,(False,True)):
        name = width_name(h,joint)
        expected = rank(order,z,u,p,(.75,.25 if joint else 0,4),h)
        require(wide[name]==expected and (h!=10 or saved[name]==expected),(row['position'],name))
    pilot = rank(order,z,probe,p,(.75,.25,4),5)
    diff = [abs(x-y) for x,y in zip(probe,u[:5],strict=True)]
    require(int(timer['probe_changed'])==sum(d>0 for d in diff)
            and close(timer['probe_abs_max'],max(diff,default=0.))
            and int(timer['probe_order_changed'])==int(pilot!=wide['H5'])
            and int(timer['probe_first_changed'])==int(pilot[0]!=wide['H5'][0]),row['position'])
    a,b = (float(timer[k]) for k in ('extra_11_20_s','extra_21_50_s'))
    require(float(timer['h5_s'])>0 and float(timer['h10_s'])>0 and (a>0 if n>10 else a==0)
            and (b>0 if n>20 else b==0) and close(timer['h20_s'],float(timer['h10_s'])+a)
            and close(timer['h50_s'],float(timer['h20_s'])+b)
            and int(timer['peak_reserved'])>=int(timer['peak_allocated'])>0,row['position'])
    return prior,z,u[:10]


def models(arms,means=False):
    return ['0.6B']+[f'{a}-{s}' for a in arms for s in (*SEEDS,'mean') if means or s!='mean']


def check_models(raw,ref,orders,prior,z_main,u_main):
    for name in models(ARMS):
        r = next(raw)
        matches(r,ref,('position','dataset_row','input_sha256'))
        z,u = [json.loads(r[k]) for k in ('z','u')]
        order = orders['Max-'+name]
        require(r['model']==name and len(r['prediction_sha256'])==64
                and len(z)==len(order) and len(u)==min(10,len(z))
                and all(math.isfinite(x) for x in z+u)
                and sorted(zip(z,order),key=lambda x:(-x[0],x[1]))==list(zip(z,order))
                and rank(order,z,u,[prior[j-1] for j in order],(.75,.25,4),10)==orders[name],
                (name,ref['position']))
        if name==PLAN['main']:
            require(z_main==z and u_main==u,ref['position'])


def test_cases(refs,gold,groups,*,controls):
    sealed = [r for r in csv_rows('cases/test-metrics.csv') if r['method']=='A']
    sources = [refs,sealed,rows('cached-orders'),rows('cached-ap'),rows('width-orders'),rows('width-ap'),
               rows('joint-scores'),rows('width-timings'),rows('gold-ranks')]
    transitions = rows('transitions')
    require([(t['left'],t['right']) for t in transitions]==[
        ('Full','Joint'),('Full','NoMax'),('Full','NoJoint'),('Full','H5'),
        ('H20','Full'),('H50','Full'),('H50','H20')],'Transition pairs')
    changed = {tuple(t[k] for k in ('left','right')):[0,0] for t in transitions}
    if controls:
        sources.extend([rows('control-orders'),rows('objective-ap')])
        raw = iter(rows('objective-scores'))
    for ref,base,saved,ap,wide,wap,score,timer,labels,*extra in zip(*sources,strict=True):
        pos = int(ref['position'])
        for r in [base,saved,wide,score,timer,*extra[:1]]:
            matches(r,ref)
            matches(r,base,('input_sha256',))
        for r in [ap,wap,*extra[1:]]:
            matches(r,ref,('position','dataset_row','repository','issue_id'))
        paths = json.loads(saved['A'])
        require(0<len(paths)==len(set(paths))<=50,pos)
        _,a = scores(list(range(1,len(paths)+1)),paths,gold[pos])
        require(all(close(base[k],v) for k,v in a.items()),pos)
        def decoded(row):
            return {k:json.loads(v) for k,v in row.items() if k not in ('position','dataset_row','input_sha256','A')}
        cached,w = decoded(saved),decoded(wide)
        prior,z,u = recompute(score,cached,w,timer)
        orders = {**cached,**w}
        matches(labels,ref,('position','dataset_row','repository','issue_id'))
        originals = json.loads(labels['gold'])
        require(set(originals)==gold[pos] and len(originals)==len(gold[pos]),pos)
        for k in set(PLAN['terms'])|w.keys():
            ranked = [paths[j-1] for j in orders[k]]
            require(json.loads(labels[k])==[ranked.index(p)+1 if p in ranked else None for p in originals],(pos,k))
        for (a,b),counts in changed.items():
            counts[0] += orders[a][0]!=orders[b][0]
            counts[1] += sorted(orders[a][:10])!=sorted(orders[b][:10])
        if controls:
            orders.update(decoded(extra[0]))
            check_models(raw,base,orders,prior,z,u)
        arms = ARMS if controls else BASE
        expected = set(PLAN['terms'])|{width_name(h,b) for h,b in product(WIDTHS,(True,False))}
        expected.update(prefix+name for prefix in ('Max-','') for name in models(arms))
        require(set(orders)==expected,pos)
        for name,order in orders.items():
            hits,m = scores(order,paths,gold[pos])
            if name in models(arms):
                max_order = orders['Max-'+name]
                require(order[10:]==max_order[10:] and sorted(order[:10])==sorted(max_order[:10]),pos)
            if pos in groups[name]:
                require(all(close(v,prev) for v,prev in zip(m.values(),groups[name][pos],strict=True)),(pos,name))
            groups[name][pos] = list(m.values())
        for prefix,arm in product(('Max-',''),arms):
            key = prefix+arm+'-mean'
            a,b = (groups[f'{prefix}{arm}-{seed}'][pos] for seed in SEEDS)
            mean = [(x+y)/2 for x,y in zip(a,b,strict=True)]
            require(pos not in groups[key] or groups[key][pos]==mean,(pos,key))
            groups[key][pos] = mean
        cached_keys = set(PLAN['terms'])|{prefix+n for prefix in ('','Max-') for n in models(BASE,True)}
        checks = [(ap,cached_keys),(wap,set(w))]
        if controls:
            checks.append((extra[1],{prefix+n for prefix in ('','Max-') for n in models(arms,True)}))
        for row,names in checks:
            require(row.keys()==names|{'position','dataset_row','repository','issue_id'} and
                    all(close(groups[k][pos][0],row[k]) for k in names),pos)
    if controls:
        require(next(raw,None) is None,'Extra file score rows')
    for t in transitions:
        a,b = t['left'],t['right']
        require(int(t['n'])==len(refs) and changed[a,b]==[int(t[k]) for k in ('first_changed','set_changed')],(a,b))
        for k in ('Top1','Top10'):
            i = METRICS.index(k)
            delta = [groups[a][p][i]-groups[b][p][i] for p in gold]
            require(int(t[k+'_gained'])==delta.count(1) and int(t[k+'_lost'])==delta.count(-1),(a,b,k))
    print('Verified file scores, rankings, paired AP and all labels on 1,294 reports.',flush=True)


def mean_score(groups,name,k='MAP@10'):
    i = METRICS.index(k)
    return fmean(v[i] for v in groups[name].values())


def summaries(groups,*,controls):
    def match(row,name,prefix=''):
        require(int(row['n'])==1294 and all(close(row[prefix+k],mean_score(groups,name,k)) for k in METRICS),name)
    for (name,formula),r in zip(PLAN['terms'].items(),rows('terms'),strict=True):
        match(r,name)
        require(r['method']==name and r['formula']==formula
                and close(r['gap_pp'],100*(mean_score(groups,'Full')-mean_score(groups,name))),name)
    tables = [('original-max-full',BASE)]
    if controls:
        tables.append(('max-full',ARMS))
    for key,arms in tables:
        for name,r in zip(models(arms,True),rows(key),strict=True):
            match(r,'Max-'+name,'Max_')
            match(r,name,'Full_')
            require(r['method']==name and close(r['gain_pp'],
                    100*(mean_score(groups,name)-mean_score(groups,'Max-'+name))),name)
    timing = rows('width-timings')
    files = [int(r['files']) for r in timing]
    for h,r in zip(WIDTHS,rows('width'),strict=True):
        name,control = width_name(h,True),width_name(h,False)
        match(r,name)
        match(r,control,'NoJoint_')
        times = [float(row[f'h{h}_s']) for row in timing]
        require(int(r['H'])==h and r['method']==name and int(r['files'])==sum(min(h,n) for n in files)
                and int(r['short_H'])==sum(n<h for n in files)
                and close(r['Joint_pp'],100*(mean_score(groups,name)-mean_score(groups,control)))
                and close(r['vs_Max_pp'],100*(mean_score(groups,name)-mean_score(groups,'Max')))
                and close(r['mean_s'],fmean(times)) and close(r['median_s'],median(times))
                and close(r['p95_s'],quantiles(times,n=20,method='inclusive')[-1]),h)


def comparisons(groups,group):
    plan = PLAN['statistics']
    if group=='components':
        prior = s2_verify.rows('paired')
        pairs = plan['components_add']
    else:
        prior = csv_rows('rq3/paired-objectives.csv')
        pairs = []
        for key,prefix in [('max_add','Max-'),('full_add','')]:
            for (a,b),seed in product(plan[key],plan['variants']):
                pairs.append([f'{prefix}{a}-{seed}',prefix+b+('' if b=='0.6B' else '-'+seed)])
    tests = rows('paired-'+group)
    require(len(tests)==(25 if group=='components' else 24)
            and len(tests)==len({(r['left'],r['right']) for r in tests})
            and [[r['left'],r['right']] for r in tests[len(prior):]]==pairs,group)
    for before,after in zip(prior,tests[:len(prior)],strict=True):
        require(all(before[k]==after[k] for k in before if k not in ('tests','family','p_holm')),before)
    require(all(t['family']==plan[group+'_family'] and float(t['low_pp'])<=float(t['high_pp'])
                and int(t['n'])==1294 and len(t['test_id'])==64 for t in tests),group)
    verify_family(tests,{name:[v[0] for v in values.values()] for name,values in groups.items()})
    print('Verified',group,len(tests),'paired tests, W/T/L and Holm adjustments.',flush=True)


def verify_width():
    refs,gold,groups = inputs()
    test_cases(refs,gold,groups,controls=False)
    summaries(groups,controls=False)
    comparisons(groups,'components')
    check_probe(gold)


def check_probe(gold):
    buckets = {}
    measured = []
    for base,item,case in zip(rows('cached-orders'),rows('batch-lengths'),rows('joint-scores'),strict=True):
        matches(item,base,('position',))
        order,z,u,p,probe = [json.loads(case[k]) for k in ('A_indices','z','u','p','probe_5')]
        paths = json.loads(base['A'])
        trial = rank(order,z,probe,p,(.75,.25,4),5)
        measured.append(scores(trial,paths,gold[int(base['position'])])[1])
        chars,tokens = [json.loads(item[k]) for k in ('characters','tokens')]
        require(len(chars)==len(tokens)==min(len(order),10) and all(t>0 for t in chars+tokens)
                and max(tokens)<=4096,base['position'])
        def layout(width,i):
            indices = sorted(range(min(width,len(chars))),key=chars.__getitem__)
            start = (indices.index(i)//4)*4
            batch = indices[start:start+4]
            return batch,len(batch),max(tokens[j] for j in batch)
        for i,(group,s) in enumerate(zip(json.loads(item['group']),probe,strict=True)):
            a,b = layout(5,i),layout(10,i)
            kind = 'same_batch' if a[0]==b[0] else ('same_shape' if a[1:]==b[1:] else 'different_shape')
            require(group==kind,(base['position'],i))
            buckets.setdefault(group,[]).append(abs(u[i]-s))
    for key,r in zip(sorted(buckets),rows('batch-check'),strict=True):
        v = buckets[key]
        require(r['batch_group']==key and int(r['files'])==len(v) and int(r['changed_files'])==sum(x>0 for x in v)
                and close(r['mean_abs'],fmean(v)) and close(r['max_abs'],max(v)),key)
    probe, = rows('timing-probe')
    require(len(measured)==int(probe['n'])==1294 and all(close(probe[k],fmean(m[k] for m in measured))
            for k in METRICS),'H=5 timing probe')


def supervision():
    pairs = csv_rows('audit/pairs.csv')
    training = {r['dataset_row']:r for r in csv_rows('audit/identities.csv') if r['split']=='train'}
    eligible = {r['dataset_row'] for r in pairs}
    require(len(training)==600 and eligible<=training.keys() and len(eligible)>0,'Training sample IDs')
    keys = [f"{v['repository']}#{v['issue_id']}@{v['before_fix_sha']}" for i,v in training.items() if i in eligible]
    residuals = []
    for p in pairs:
        gold = json.loads(training[p['dataset_row']]['original_gold'])
        require(p['left'] in gold and p['right'] not in gold,p['position'])
        for tag in ('base','teacher'):
            require(close(p[tag+'_margin'],float(p[tag+'_pos'])-float(p[tag+'_neg'])),p['position'])
        residuals.append(float(p['base_margin'])-float(p['teacher_margin']))
    rms = math.sqrt(math.fsum(v*v for v in residuals)/len(pairs))
    return keys,len(pairs),rms


def train_order(keys,seed,epoch):
    order = list(keys)
    random.Random(seed+1000003*epoch).shuffle(order)
    return sha256(json.dumps(order,ensure_ascii=False).encode()).hexdigest()


def check_training():
    keys,n,rms = supervision()
    c = PLAN['control']
    prior = {(int(r['seed']),int(r['epoch'])):r for r in csv_rows('rq4/checkpoints.csv') if r['arm']=='E5'}
    stages = {r['stage']:r for r in rows('runs')}
    protocols = {}
    weights = set()
    for (seed,arm,e),r in zip(product(SEEDS,('E5','NoScale'),(1,2,3)),rows('training'),strict=True):
        name = f'{arm}-{seed}'
        divisor = rms if arm=='E5' else c['loss_scale']
        require((int(r['seed']),r['arm'],int(r['epoch']))==(seed,arm,e) and r['model']==name
                and int(r['reports'])==len(keys) and int(r['pairs'])==n and int(r['pair_seed'])==c['pair_seed']
                and r['teacher']=='models/Qwen3-Reranker-4B' and close(r['eta'],c['eta']) and close(r['rms'],rms)
                and close(r['divisor'],divisor) and close(r['kd_weight'],c['eta']/(divisor**2))
                and r['checkpoint']==f'artifacts/single/models/{name}/epoch{e}/adapter.safetensors'
                and r['order_sha256']==train_order(keys,seed,e)
                and r['protocol_sha256']==protocols.setdefault(name,r['protocol_sha256'])
                and r['supervision_sha256']==PLAN['input_sha256']['artifacts/single/supervision/protocol.json']
                and 0<=float(r['mean_loss'])<math.inf and len(r['loss_sha256'])==len(r['sha256'])==64
                and int(r['peak_reserved'])>=int(r['peak_allocated'])>0 and float(r['cumulative_seconds'])>0,
                (name,e))
        weights.add(r['sha256'])
        if arm=='E5':
            old = prior[seed,e]
            require(old['losses_sha256']==r['loss_sha256'] and old['sha256']==r['sha256']
                    and close(old['mean_loss'],r['mean_loss']) and close(old['sigma'],rms)
                    and r['protocol_sha256']==PLAN['input_sha256'][f'artifacts/single/models/{name}/protocol.json'],
                    (name,e))
        else:
            require(stages['fit-'+name]['protocol_sha256']==r['protocol_sha256'],name)
    require(len(weights)==12 and len(protocols)==4,'Unexpected number of distinct checkpoints')
    print('Reconstructed',len(keys),'reports,',n,'pairs, RMS',rms,'and all paired epoch orders.',flush=True)
    return len(keys)


def check_runs(train_count):
    runs = rows('runs')
    control = [f'NoScale-{seed}' for seed in SEEDS]
    tasks = {'rq3-width':1294,**{'fit-'+name:train_count for name in control},
             **{'eval-S3-test-'+name:1294 for name in control}}
    require(len(runs)==len(tasks) and {r['stage'] for r in runs}==tasks.keys(),'GPU jobs')
    for job in runs:
        stage = job['stage']
        require(int(job['success'])==tasks[stage] and int(job['failed'])==0 and float(job['seconds'])>0
                and int(job['peak_reserved'])>=int(job['peak_allocated'])>0
                and all(len(job[k])==64 for k in ('protocol_sha256','config_sha256','receipt_sha256','log_sha256'))
                and all(len(job[k])==40 for k in ('start_code','end_code'))
                and job['log']==f'artifacts/logs/{stage}.log' and job['command'],stage)
    expected = product(rows('cached-orders'),control)
    peaks = {m:[] for m in control}
    for (ref,name),r in zip(expected,rows('control-timings'),strict=True):
        matches(r,ref,('position','dataset_row','input_sha256'))
        require(r['model']==name and int(r['files'])==len(json.loads(ref['A']))
                and int(r['reserved'])>=int(r['allocated'])>0 and float(r['query'])==float(r['retrieval'])==0
                and all(float(r[k])>0 for k in ('max','joint','fusion','total'))
                and close(r['scoring'],float(r['max'])+float(r['joint']))
                and close(r['total'],float(r['scoring'])+float(r['fusion'])+float(r['other'])),r['position'])
        peaks[name].append(int(r['allocated']))
    for name,values in peaks.items():
        job, = [r for r in runs if r['stage']=='eval-S3-test-'+name]
        require(max(values)==int(job['peak_allocated']),name)


def verify():
    require(read(OUT/'manifest.json')==manifest(),'Output checksum mismatch')
    require(PLAN['main']=='E5-20261203' and PLAN['epoch']==3 and PLAN['widths']==list(WIDTHS)
            and SEEDS==[20261203,20261204] and PLAN['control']['pair_seed']==20261203 and
            PLAN['control']['loss_scale']==1 and PLAN['control']['eta']==.125,'Registered protocol')
    refs,gold,groups = inputs()
    development()
    test_cases(refs,gold,groups,controls=True)
    summaries(groups,controls=True)
    check_probe(gold)
    for group in ('components','objectives'):
        comparisons(groups,group)
    check_runs(check_training())
    print('Verified',len(FILES),'RQ3 files including score tables and plots.',flush=True)


if __name__=='__main__':
    verify()
