"""New path-filter sensitivity check only. Never rescore the unfiltered baselines."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from time import time

from hyrer.config import ROOT,read_json
from hyrer.data.snapshot import sha256_file
from hyrer.evaluation.protocol import FIELDS, score_ranking
from hyrer.retrieval.candidates import test_role
from hyrer.retrieval.embeddings import digest
from .common import WORK,check,reports,receipt,save,sha
from .external import PUBLIC,RUNS,csv_rows,aligned,OUT as IMPORT

SOURCE=Path(os.environ.get('BLR_RESULTS',ROOT/'artifacts/legacy-results'))
OUT=WORK/'fairness'


def filtered(row, ranking, status, source_hash, saved):
    check(status in ('ok','failed') and isinstance(ranking,list)
          and all(isinstance(p,str) and p for p in ranking),row['issue_id'])
    reduced=[p for p in ranking if not test_role(p)]
    # Unchanged reports inherit their published metrics, including original failures.
    values=score_ranking('ok',reduced,row['gold']) if status=='ok' and reduced!=ranking else saved
    return dict(dataset_row=row['dataset_row'],status=status,removed=len(ranking)-len(reduced),
                source_sha256=source_hash,ranking=reduced,metrics=values)


def locagent(base,rows):
    path=base/'predictions.jsonl'
    audit=read_json(PUBLIC/'rq1/locagent-verification.json')
    sources={Path(k).name:v for k,v in audit['sources'].items()}
    check(audit['status']=='passed' and sources[path.name]==sha256_file(path),path)
    lines=path.read_bytes().splitlines()
    saved=csv_rows(PUBLIC/'rq1/locagent-test-cases.csv')
    aligned(saved,rows)
    result=[]
    for row,old in zip(rows,saved,strict=True):
        line=lines[row['position']-1]
        record=json.loads(line)
        check(record['instance_id']==row['repository'].replace('/','__')+'-'+str(row['issue_id'])
              and record['base_commit']==row['before_fix_sha'] and record['status']==old['status'],row['issue_id'])
        paths=record['ranked_files'] if record['status']=='ok' else []
        result.append(filtered(row,paths,old['status'],sha(line),{k:float(old[k]) for k in FIELDS}))
    return result


def cases(base,rows,split,name):
    if name=='LocAgent':
        return locagent(base,rows)
    samples=read_json(base/'samples.json')
    root=base.parent if name=='BM25' and split=='test' else base
    fixed=read_json(ROOT/'data/splits'/('swe_full.json' if split=='test' else 'ghrb.json'))
    selected=read_json(root/'selection.json')
    check(all(selected[k]==fixed[k] for k in ('selection_sha256','dataset_metadata_sha256','samples')),base)
    aligned(samples,fixed['samples'])
    def task(row):
        sample=samples[row['position']-1]
        if sample['status']=='failed':
            return filtered(row,[],'failed',digest(sample),dict.fromkeys(FIELDS,0.))
        rel=sample.get('result_file',f"cases/{row['position']:04d}/result.json")
        path=root/rel
        check(path.resolve().is_relative_to(root.resolve()),rel)
        blob=path.read_bytes()
        checksum=sha(blob)
        check(sample.get('result_sha256',checksum)==checksum,path)
        saved=json.loads(blob)
        aligned([saved],[row])
        ranking=[p['file_path'] if isinstance(p,dict) else p for p in saved['ranking']]
        return filtered(row,ranking,sample['status'],checksum,
                        {k:sample['metrics'][v] for k,v in FIELDS.items()})
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(task,rows))


def main():
    start=time()
    summary=[]
    for split,methods in RUNS.items():
        rows=reports(split)
        published=read_json(IMPORT/f'{split}.json.gz')
        for name,dirs in methods.items():
            for i,location in enumerate(dirs):
                target=OUT/split/f'{name}-{i}.json.gz'
                if target.exists():
                    artifact=read_json(target)
                    check(artifact['location']==location and artifact['checksum']==digest(artifact['cases']),target)
                    result=artifact['cases']
                else:
                    print('Checking test_role on saved lists',location,flush=True)
                    result=cases(SOURCE/location,rows,split,name)
                    save(target,dict(location=location,checksum=digest(result),cases=result))
                imported=published['methods'][name]['original']
                check([r['dataset_row'] for r in result]==published['rows'] and
                      all((r['status']=='failed')==bool(int(flag.split('/')[i]))
                          for r,flag in zip(result,imported['failed'],strict=True)),name)
                info=dict(method=name,split=split,location=location,n=len(result),
                          changed=sum(r['removed']>0 for r in result),removed=sum(r['removed'] for r in result),
                          failed=sum(r['status']=='failed' for r in result),sha256=sha256_file(target))
                print(split,name,i,info['changed'],'lists changed',info['removed'],'paths removed',flush=True)
                summary.append(info)
    save(OUT/'complete.json',receipt(start,checks=summary,success=len(summary),failed=0))


if __name__=='__main__':
    main()
