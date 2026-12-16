"""Follow-up checks on fine alignment. External roles are for offline analysis exclusively."""
import argparse
import ast
from collections import Counter
from pathlib import Path
import warnings
import numpy as np

from rghr2_inference import (ROOT, OUT, DEST, CFG, protocol, check, save, read, sha, manifest, EXTERNAL,
                             ident, load_rows, predictions, contrast, clustered, holm, test_role, IDENTITY)


def matched():
    results = {}
    for split in ('train','validation'):
        meta, rankings, gold = predictions(split, 'report1')
        rows = []
        for m, pred, target in zip(meta,rankings,gold,strict=True):
            tag = ident(split,m)
            check(all(pred[k] == v for k,v in read(OUT/'rankings/trace1'/(tag+'.json'))['methods'].items() if k in pred),
                  'Anchor differed')
            precise = max(read(OUT/'traces'/(tag+'.json'))['strength']['Exact']) > 0.
            row = {**m, 'gold': target, 'linked': precise}
            for name in pred:
                row[name] = {k:[pred[name][k]] for k in ('B','AB')}
            rows.append(row)
        output = {}
        for prefix in ('','P90_'):
            for placebo in ('Shift','Swap','Relax','NoTerms'):
                first, ref = prefix+'Trace', prefix+'Trace'+placebo
                result = contrast(rows, ref, first, 'AB', CFG)
                clustered(result)
                output[first+'-'+ref] = result
            for key, control in (('Call',''), ('Bind','Call'), ('Value','Bind'), ('Value','')):
                first = prefix+'Report'+key
                ref = prefix+'Report'+control if control else ('P90' if prefix else 'B0')
                result = contrast(rows, ref, first, 'AB', CFG)
                clustered(result)
                output[first+'-'+ref] = result
        results[split] = output
    holm([test for group in results.values() for test in group.values()])
    save(DEST/'matched.json',results)
    for split, group in results.items():
        for key, result in group.items():
            print(split,key, '%+.6f'%result['delta'],result['wins'],result['losses'],result['ranking_changed_reports'],
                  '%.4g'%result['p_holm'])


def test_body(raw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',SyntaxWarning)
        try:
            tree = ast.parse(raw.decode('utf-8-sig'))
        except (SyntaxError, UnicodeDecodeError):
            return 'unparsed'
    return ('test_def' if any(isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name.startswith('test')
                              for n in ast.walk(tree)) else 'other_py')


def at(order, path):
    return order.index(path)+1 if path in order else None


def audit(with_c):
    lock = protocol()
    datasets = {}
    for split in EXTERNAL:
        names, rows, _ = load_rows(split,lock,with_c)
        meta = manifest(split)
        prefix = 'lca/lca_py_formatted' if split=='lca' else ''
        tests, project_info = [], {}
        for m,r in zip(meta,rows,strict=True):
            base = ROOT/'repos'/prefix/m['repository']/m['before_fix_sha']
            inv = read(base/'snapshot.json')['files']
            for p in sorted(r['tests']):
                if p not in r['existing']:
                    role = 'absent'
                elif p not in r['eligible']:
                    role = 'excluded'
                elif not p.lower().endswith('.py'):
                    role = 'non_py'
                else:
                    src = base/'source'/p
                    check(sha(src)==inv[p], 'Test changed')
                    role = test_body(src.read_bytes())
                ranks = {k:{s:[at(order,p) for order in orders] for s, orders in r[k].items()} for k in names}
                tests.append(dict(**{k:m[k] for k in IDENTITY},path=p,kind=role,ranks=ranks))
        for name in names:
            project_info[name] = {}
            for stage in rows[0][name]:
                summary = {}
                for group in ('all','eligible','test_def'):
                    sub = [r for r in tests if group=='all' or group==r['kind'] or
                           (group=='eligible' and r['kind'] not in ('absent','excluded'))]
                    summary[group] = dict(n=len(sub), issues=len({r['position'] for r in sub}))
                    for k in (1,5,10,50):
                        counters = Counter()
                        for r in sub:
                            before,after = (r['ranks'][method][stage] for method in ('B0',name))
                            for a,b in zip(before,after,strict=True):
                                old = a is not None and a<=k
                                new = b is not None and b<=k
                                counters.update(hits=new/len(before),lost=(old and not new)/len(before),
                                                gained=(new and not old)/len(before))
                        summary[group][str(k)] = dict(counters)
                project_info[name][stage] = summary
        datasets[split] = dict(classes=dict(Counter(t['kind'] for t in tests)), tests=tests,summary=project_info)
        print(split, datasets[split]['classes'], 'strict tests @10')
        for k in ('B0','P90','Edge','Trace','P90_Trace','BandTrace'):
            v=project_info[k]
            print(k,[(a, v[a]['test_def']['10']) for a in v])
    save(DEST/('test_targets_abc.json' if with_c else 'test_targets.json'),datasets)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name',choices=('matched','roles','roles_c'))
    name=parser.parse_args().name
    if name=='matched':
        matched()
    else:
        audit(name=='roles_c')
