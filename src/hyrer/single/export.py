"""Export a sealed single report for inspection or scripts/run.py CPU replay."""
import argparse
from pathlib import Path

from hyrer.config import read_json
from hyrer.retrieval.chunking import PREFIX_MODES
from hyrer.data.snapshot import sha256_file
from hyrer.reranking.evidence import file_packets
from .common import EXP, SPLITS, check, reports, save
from .infer import PRED, ARMS, CONTROLS, case_path, verify_case, allowed
from .retrieve import DEST, candidate, paths
from .supervision import BASE, data_path


def export(mode, split, row_id, output, model=None):
    rows = reports(split)
    i = next(i for i,r in enumerate(rows) if r['dataset_row']==row_id)
    row = rows[i]
    raw, prepared = paths(mode,split,row_id)
    proof = read_json(DEST/mode/split/'complete.json')['rows'][i]
    check(proof['row']==row_id and proof['raw']==sha256_file(raw)
          and proof['candidate']==sha256_file(prepared), prepared)
    inp = candidate(mode,split,row)
    files = {'input.json':inp,'retrieval.json.gz':read_json(raw)}
    if model:
        check(model in (*ARMS,*CONTROLS,*EXP['capacity']) and allowed(mode,split,model), 'No such reranking run')
        path = case_path(mode,split,model,row)
        done = read_json(PRED/mode/split/model/'complete.json')
        check(done['case_sha256'][i] == sha256_file(path), path)
        saved = read_json(path)
        pred = verify_case(row,inp,saved,done['context'],model)
        files['scores.json'] = pred
        files['measurement.json'] = {k:v for k,v in saved.items() if k!='prediction'}
        packets = {item['file_path']:item for item in file_packets(inp['documents'])}
        files['joint.json'] = [packets[p] for p in pred['order'][:10]]
    elif split == 'train':
        check(mode=='S3','Expected only S3 for training')
        for name in ('base','teacher'):
            src = data_path(name,row)
            done = read_json(BASE/name/'complete.json')
            check(done['records'][i] == sha256_file(src), src)
            saved = read_json(src)
            check(saved['input_sha256'] == proof['input'], src)
            files[name+'.json'] = saved
    output.mkdir(exist_ok=False, parents=True)
    for name,value in files.items():
        save(output/name,value)
    print('Exported', split, row_id, mode, model, output, list(files))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('split', choices=SPLITS)
    p.add_argument('dataset_row', type=int, help='Original zero-based dataset row')
    p.add_argument('output', type=Path, help='New directory, never overwrites an existing export')
    p.add_argument('--mode', choices=PREFIX_MODES, default='S3')
    p.add_argument('--model', choices=(*ARMS,*CONTROLS,*EXP['capacity']))
    args = p.parse_args()
    export(args.mode,args.split,args.dataset_row,args.output,args.model)
