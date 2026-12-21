"""Disambiguate paths absent from a materialized, language-limited source tree."""
from collections import Counter
import csv
import json
from zipfile import ZipFile
from hyrer.config import read_json, ROOT
from hyrer.data.snapshot import sha256_file
from .common import check, save, reports, SPLITS, WORK
from .inventory import snapshot_root


def classify(row):
    audit=dict(row['audit'])
    if row['split']=='ghrb' and audit['missing']:
        base=snapshot_root(row)
        archive=base/'snapshot.zip'
        check(sha256_file(archive)==read_json(base/'snapshot.json')['archive_sha256'],archive)
        with ZipFile(archive) as z:
            all_paths={p.partition('/')[2] for p in z.namelist()}
        materialization=set(audit['missing']).intersection(all_paths)
        audit['other']=sorted(set(audit['other']).union(materialization))
        audit['missing']=sorted(set(audit['missing'])-materialization)
    check(not (set(audit['filtered']) & set(audit['missing'])),row['dataset_row'])
    return audit


def main():
    rows,counts=[],[]
    for split in SPLITS:
        total=Counter()
        for row in reports(split):
            a=classify(row)
            rows.append(dict(split=split,position=row['position'],repository=row['repository'],
                             issue_id=row['issue_id'],snapshot_sha256=row['snapshot_sha256'],**a))
            total.update(dict(reports=1,files=a['files'],excluded=a['excluded'],labels=a['labels'],
                              missing=len(a['missing']),other=len(a['other']),filtered=len(a['filtered']),
                              affected=int(bool(a['filtered'])),unreachable=int(a['unreachable']),
                              lost_last=int(a['lost_last'])))
        counts.append(dict(split=split,**total))
        print(counts[-1])
    save(WORK/'inventory/label-audit.json.gz',rows)
    out=ROOT/'results/blranker/audit'
    out.mkdir(parents=True,exist_ok=True)
    for data,filename in [(counts,'filtering.csv'),(rows,'filtering-reports.csv')]:
        with (out/filename).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0]),lineterminator='\n')
            writer.writeheader()
            for row in data:
                writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,list) else v
                                 for k,v in row.items()})


if __name__=='__main__':
    main()
