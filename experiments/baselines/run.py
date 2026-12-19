"""Run one formal local baseline adaptation with explicit data and model settings."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method',choices=['bm25','rrl','cosil','blagent','agentless','genloc','locagent'])
    parser.add_argument('--dataset',choices=['swe','ghrb'],default='swe')
    parser.add_argument('--config',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int)
    args=parser.parse_args()
    if args.method=='locagent' and args.dataset!='swe':
        parser.error('LocAgent has no formal GHRB adaptation')
    suffix='_ghrb' if args.dataset=='ghrb' else ''
    path=args.config or ROOT/f'experiments/baselines/{args.method}{suffix}.json'
    config=json.loads(path.read_text())
    if args.seed is not None:
        config['seed']=args.seed
    dep={'cosil':'igsil-deps','locagent':'locagent/deps'}.get(args.method,args.method+'-deps')
    directories=[dep] if args.method not in ('genloc','blagent','cosil') else [dep,'rrl-deps','igsil-deps']
    if args.method=='locagent':directories.append('agentless-deps')
    if args.method=='rrl':directories=['rrl-deps']
    sys.path[0:0]=[str(ROOT/'.runtime'/d) for d in directories]
    os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP','True')
    os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
    from hyrer.config import write_json
    method='igsil' if args.method=='cosil' else args.method
    if args.method=='bm25' and args.dataset=='swe':
        from hyrer.retrieval.bm25 import run
        from hyrer.retrieval.vector import select_reports
        from hyrer.data.batch import aggregate_results
        selection_config=dict(selection_manifest='data/splits/swe_full.json')
        selected,manifest=select_reports(ROOT,selection_config,config,max_samples=5000)
        records=[]
        for row,sample in zip(manifest['samples'],selected,strict=True):
            effective=dict(config,repository=row['repository'],issue_id=row['issue_id'])
            result=run(ROOT,effective,report=sample['report'],output_directory=args.output/f"{row['position']:04d}",verbose=False)
            records.append(dict(row,status='ok',metrics=result['metrics']))
            write_json(args.output/'samples.json',records)
        summary=aggregate_results(records,10,len(selected))
    elif args.method=='blagent' and suffix:
        from hyrer.baselines.blagent_java import worker
        summary=worker(config,args.output.resolve())
    else:
        module=importlib.import_module(f'hyrer.baselines.{method}{suffix}')
        runner=module.evaluate if method=='rrl' and suffix else module.run
        result=runner(ROOT,config,args.output.resolve())
        summary=result[1] if isinstance(result,tuple) else result
    write_json(args.output/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
