"""Seal the methods using SWE development results, ahead of all external comparisons."""
import argparse
from pathlib import Path
from rghr2_data import ROOT,OUT,EXTERNAL,manifest,read,save,check,sha,generation
from rghr2_transfer import HASH,run

LOCK=OUT/'protocol.json'
ARMS=['B0','P90','NoF','Edge','Exact','Trace','P90_Edge','P90_halfEdge','P90_Trace','BandRole','BandTrace']
ABC=['B0','P90','Edge','Trace','P90_Trace','BandTrace']

def protocol():
    scripts=Path(__file__).parent
    core=ROOT/'src/bug_localization'
    files=([scripts/('rghr2_'+name+'.py') for name in ('data','external','shard','extract','rank','guard','trace','transfer','lock','c')]
           +[core/('rghr2_'+name+'.py') for name in ('binding','literals','rank','guard','transfer')]
           +[core/(name+'.py') for name in ('rghr_graph','rghr','rghr_evidence','lightweight_hypothesis',
                                            'ast_chunking','chunk_cache','embeddings','aggregation','report_hypothesis')]
           +[scripts/'rghr_rerank.py',ROOT/'configs/experiments/rghr_v2.json', ROOT/'scripts/analysis/rghr2_metrics.py'])
    return dict(name='trace1',signature=HASH,code={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                external={k: {'manifest':sha(OUT/'manifests'/('lca_body.json' if k=='lca' else 'bb.json')),
                             'generation':[sha(generation(k,m)) for m in manifest(k)]} for k in EXTERNAL},
                selection={split:sha(OUT/'evaluation'/f'trace1_{split}.json') for split in ('train','validation')},
                arms=ARMS,abc=ABC,primary='AB MAP@10',paired=[['Trace','B0'],['Trace','Edge'],
                        ['P90_Trace','B0'],['P90_Trace','P90'],['P90_Trace','P90_Edge'],['BandTrace','BandRole']],
                holm='12 external AB comparisons across both cohorts, B and ABC secondary. Descriptive subgroups.',
                policy='No tuning on either external cohort. Python-only edges. All original candidate files and labels retained.',
                swe_test=False,main_swe='P90_Trace',main_external='Trace',role_sensitivity='BandTrace')

def load(expected):
    check(sha(LOCK)==expected and read(LOCK)==protocol(),'Protocol mismatch')
    return read(LOCK)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['seal',*EXTERNAL])
    p.add_argument('--sha')
    args=p.parse_args()
    if args.mode=='seal':
        check(LOCK.exists() or all(not (OUT/'rankings'/'trace1'/s).exists() for s in EXTERNAL),'External rankings already exist')
        save(LOCK,protocol())
        print(sha(LOCK))
    else:
        lock=load(args.sha)
        run(args.mode,lock['arms'])
