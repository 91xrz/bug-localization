"""Post-freeze development sensitivity. No model selection and no test-set grid search."""
from itertools import product
import math

from hyrer.config import read_json
from .common import CFG, check
from .cohort import mean
from .infer import FREEZE, MAIN
from .public import csv_rows
from .replay import scored
from .rq3_queue import PLAN
from .rq3_records import reweight


def validation_grid(records):
    settings = PLAN['validation']
    ref = CFG['fusion']
    default = ref['joint_weight'],ref['prior_weight']
    refs = [r for r in csv_rows('audit/identities.csv') if r['split']=='validation']
    check(settings['split']=='validation' and not settings['allow_selection'] and
          len(records)==len(refs)==400 and default==(.25,4.), 'Development set only')
    evidence = []
    for r,prior in zip(records,refs,strict=True):
        check(all(str(r[k])==v for k,v in prior.items() if k not in ('split','original_gold')),r['position'])
        m = r['models'][MAIN]
        head = m['order'][:10]
        evidence.append(dict(position=r['position'],dataset_row=r['dataset_row'],input_sha256=r['input_sha256'],
                             files=[r['pool'][j] for j in head],z=m['z'][:10],u=m['u'],
                             p=[r['prior'][j] for j in head]))
    grid = {}
    for beta,weight in product(settings['beta'],settings['prior']):
        metrics = []
        for r in records:
            m = r['models'][MAIN]
            order = reweight(m['order'],m['z'],m['u'],r['prior'],wz=1-beta,wu=beta,wp=weight,h=10)
            if (beta,weight)==default:
                check(order==m['full'],r['position'])
            metrics.append(scored([r['pool'][j] for j in order],r['gold'])['metrics'])
        scores = {k:mean([v[k] for v in metrics]) for k in ('MAP@10','MRR@10','Top1','Top5','Top10','Recall@10')}
        grid[beta,weight] = dict(beta=beta,prior_weight=weight,n=len(records),**scores)
    base = grid[default]
    check(all(math.isclose(base[k],v,abs_tol=1e-12) for k,v in
              read_json(FREEZE)['metrics']['BLRanker']['metrics'].items()),'Development lock drift')
    high = max(r['MAP@10'] for r in grid.values())
    for (b,w),r in grid.items():
        near = (abs(b-default[0])<=settings['neighborhood_beta']+1e-12 and
                abs(w-default[1])<=settings['neighborhood_prior']+1e-12)
        delta = 100*(r['MAP@10']-base['MAP@10'])
        r.update(default=int((b,w)==default),local=int(near),delta_pp=delta,
                 gap_to_best_pp=100*(high-r['MAP@10']),within_default=int(abs(delta)<=settings['within_pp']))
        check(r['Top10']==base['Top10'] and r['Recall@10']==base['Recall@10'],'Max head drift')
    local = [r for r in grid.values() if r['local']]
    check(len(grid)==357 and len(local)==25,'Unexpected sensitivity grid')
    summaries = []
    for scope,rows in [('all',list(grid.values())),('local',local)]:
        values = [r['MAP@10'] for r in rows]
        summaries.append(dict(scope=scope,n=len(rows),default_map=base['MAP@10'],min_map=min(values),
                              max_map=max(values),mean_map=mean(values),within_default=sum(r['within_default'] for r in rows),
                              within_best=sum(r['gap_to_best_pp']<=settings['within_pp'] for r in rows)))
    return list(grid.values()),summaries,evidence
