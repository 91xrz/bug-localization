"""Import existing paper tables verbatim, aligning saved APs for new comparisons."""
import csv
from time import time

from hyrer.config import ROOT, read_json
from hyrer.data.snapshot import sha256_file
from hyrer.evaluation.protocol import FIELDS
from .common import WORK, check, reports, save, receipt

PUBLIC=ROOT/'results'
OUT=WORK/'external-reuse'
RUNS=read_json(ROOT/'configs/blranker-external.json')


def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def aligned(data,refs):
    check(len(data)==len(refs),'Incomplete historical report list')
    for saved,row in zip(data,refs,strict=True):
        for key in ('position','dataset_row','repository','issue_id','before_fix_sha','query_sha256','labels_sha256'):
            if key in ('position','dataset_row','repository','issue_id') or key in saved:
                check(str(saved[key])==str(row[key]),(key,row['position']))


def historical(split):
    # No model imports, no recomputation of original paper scores.
    sources={}
    def table(relative):
        path=PUBLIC/relative
        sources[relative]=sha256_file(path)
        return csv_rows(path)
    refs=reports(split)
    swe=split=='test'
    dataset='swe' if swe else 'ghrb'
    if swe:
        old=table('rq1/external.csv')+table('rq1/locagent.csv')
        before=table('rq1/test-cases.csv')
        loc=table('rq1/locagent-test-cases.csv')
        aligned(loc,refs)
        for item,saved in zip(before,loc,strict=True):
            item.update(LocAgent_AP=saved['MAP@10'],LocAgent_failed=str(int(saved['status']=='failed')))
    else:
        old=[r for r in table('rq4/ghrb.csv') if r['scope']=='all' and r['repository']=='all']
        before=table('rq4/ghrb-cases.csv')
    by_name={r['method']:r for r in old if r['repository']=='all'}
    after=table(f'rq1/recovery/{dataset}-cases.csv')
    recovery={r['method']:r for r in table('rq1/recovery/summary.csv') if r['dataset']==dataset}
    aligned(before,refs)
    aligned(after,refs)
    output={}
    for method in RUNS[split]:
        summary=by_name[method]
        check(int(summary['n'])==len(refs),method)
        version={}
        for name,items in [('original',before),('recovered',after)]:
            post=name=='recovered' and method in recovery
            historical_row=recovery[method] if post else summary
            prefix='after_' if post else ''
            scores={k:float(historical_row[prefix+k]) for k in FIELDS}
            flags=historical_row['failed_after'] if post else historical_row['failed_by_seed']
            ap=[float(r[method+'_AP']) for r in items]
            failed=[r[method+'_failed'] for r in items]
            check(all(0<=x<=1 for x in ap) and all(len(x.split('/'))==len(RUNS[split][method])
                  for x in failed),method)
            if name=='recovered':
                for i,(prior,current) in enumerate(zip(before,after,strict=True)):
                    if not post or prior[method+'_failed']=='0':
                        check(ap[i]==version['original']['ap'][i] and
                              current[method+'_failed']==prior[method+'_failed'],(method,i))
            version[name]=dict(summary=scores,seed=summary.get('seed',''),failed_by_seed=flags,
                               ap=ap,failed=failed,additional_calls=int(historical_row['calls']) if post else 0)
        output[method]=version
    return dict(sources=sources,methods=output,rows=[r['dataset_row'] for r in refs])


def main():
    started=time()
    for split in RUNS:
        data=historical(split)
        print('Imported',split,len(data['rows']),list(data['methods']),flush=True)
        save(OUT/f'{split}.json.gz',data)
    save(OUT/'complete.json',receipt(started,success=sum(map(len,RUNS.values())),failed=0,
            sources={s:sha256_file(OUT/f'{s}.json.gz') for s in RUNS}))


if __name__=='__main__':
    main()
