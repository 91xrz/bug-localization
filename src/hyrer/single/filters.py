"""Disambiguate paths absent from a materialized, language-limited source tree."""
from collections import Counter
import csv
from io import StringIO
import json
from zipfile import ZipFile
from hyrer.config import read_json, ROOT
from hyrer.data.snapshot import sha256_file
from .common import atomic, check, save, reports, SPLITS, WORK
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


def archived_classification(row, saved):
    audit = row['audit']
    values = {k:saved[k] for k in audit}
    if row['split'] == 'ghrb':
        # Only the archive check can reclassify missing Java paths as out of scope.
        moved = set(audit['missing']) - set(values['missing'])
        expected = dict(audit,missing=sorted(set(audit['missing'])-moved),
                        other=sorted(set(audit['other']) | moved))
    else:
        expected = audit
    check(values==expected and values['files']==len(row['files'])
          and values['excluded']==len(row['excluded']) and values['labels']==len(set(row['gold'])),
          ('Filter counts',row['dataset_row']))
    return values


def filter_tables(*, cached):
    path = WORK/'inventory/label-audit.json.gz'
    source = iter(read_json(path)) if cached else None
    rows,counts=[],[]
    for split in SPLITS:
        total=Counter()
        for row in reports(split):
            saved = next(source) if cached else None
            a=archived_classification(row,saved) if cached else classify(row)
            rows.append(dict(split=split,position=row['position'],repository=row['repository'],
                             issue_id=row['issue_id'],snapshot_sha256=row['snapshot_sha256'],**a))
            if cached:
                check(rows[-1]==saved, ('Filter identity',split,row['position']))
            total.update(dict(reports=1,files=a['files'],excluded=a['excluded'],labels=a['labels'],
                              missing=len(a['missing']),other=len(a['other']),filtered=len(a['filtered']),
                              affected=int(bool(a['filtered'])),unreachable=int(a['unreachable']),
                              lost_last=int(a['lost_last'])))
        counts.append(dict(split=split,**total))
        print(counts[-1])
    if cached:
        check(next(source,None) is None,'Extra archived labels')
    else:
        save(path,rows)
    out=ROOT/'results/blranker/audit'
    out.mkdir(parents=True,exist_ok=True)
    for data,filename in [(counts,'filtering.csv'),(rows,'filtering-reports.csv')]:
        with StringIO(newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0]),lineterminator='\n')
            writer.writeheader()
            for row in data:
                writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,list) else v
                                 for k,v in row.items()})
            atomic(out/filename,stream.getvalue().encode('utf-8'))
    return counts


if __name__=='__main__':
    filter_tables(cached=False)
