"""Build a portable run ledger and verify shared encoder, adapter, and model identities."""
from pathlib import Path

from hyrer.config import ROOT, read_json
from hyrer.data.snapshot import sha256_file
from hyrer.retrieval.embeddings import digest
from .common import CFG, WORK, RUN, EXP, SPLITS, check
from .infer import MAIN, FREEZE, PRED, ARMS
from .replay import models
from .supervision import BASE


def jobs(complete):
    rows = []
    registry = {}
    def model(identity, expected):
        key = Path(identity.get('path',identity.get('model_path'))).name
        check(key == expected and identity['dtype']=='torch.bfloat16', (key,expected))
        files = identity['files_sha256']
        check(files == registry.setdefault(key,files), 'Base weights changed: '+key)

    def record(name, stage, path, command, log, source, *, seed=None, unit='reports', runtime=None):
        done = read_json(path)
        check(done['config_sha256']==digest(CFG) and done['seconds'] >= 0, path)
        run = WORK/'runs'/f'{log}.json'
        start_code = done.get('start_code','')
        if run.exists() and read_json(run).get('status')=='ok':
            trace = read_json(run)
            start_code = trace['start_code']
            if stage not in ('vectors','retrieval','chunks'):
                # Use the original run's working tree even after an archive move.
                run_root = Path(trace['log']).parents[2]
                command = trace['command'].replace(str(run_root)+'/', '')
        hw = done.get('hardware',{})
        device = hw.get('info','') or ', '.join(done.get('encoder',{}).get('gpu',[]))
        rows.append(dict(name=name,stage=stage,seed=seed,unit=unit,success=done.get('success',1),
                         failed=done.get('failed',0),start_utc=done['started_utc'],end_utc=done['ended_utc'],
                         seconds=done['seconds'] if runtime is None else runtime,
                         allocated_bytes=done.get('peak_allocated'), reserved_bytes=done.get('peak_reserved'),
                         hardware=device, start_code=start_code, end_code=done['code'],
                         config_sha256=done['config_sha256'], input_sha256=source,
                         receipt=str(path.relative_to(ROOT)), receipt_sha256=sha256_file(path),
                         command=command, log='artifacts/logs/'+log+'.log'))
        return done

    inventory = WORK/'inventory/complete.json'
    record('sources','inventory',inventory,'python -m hyrer.single.inventory','inventory',
           digest(read_json(inventory)['stats']))
    for split in SPLITS:
        proof = WORK/'chunks'/f'{split}.json'
        token = read_json(proof)['files']
        log = 'chunks-'+split if (ROOT/'artifacts/logs'/f'chunks-{split}.log').exists() else 'chunks'
        record('chunks-'+split,'chunks',proof,'python -m hyrer.single.chunks '+split,log,
               token,unit='unique file versions')
    for mode in EXP['prefix_modes'] if complete else ('S3',):
        for split in SPLITS if mode=='S3' else ('test',):
            log = 'index-'+mode if mode!='S3' else 's3'
            if mode=='S3' and (ROOT/'artifacts/logs'/f's3-{split}.log').exists():
                log += '-'+split
            for stage, action in [('vectors','vectors'),('retrieval','retrieve')]:
                proof = WORK/stage/mode/split/'complete.json'
                done = read_json(proof)
                token = done['context']
                if stage=='vectors':
                    model(done['encoder'],'Qwen3-Embedding-0.6B')
                    token = digest([token, done['partition'], [x['sha256'] for x in done['shards']],
                                    sha256_file(WORK/'inventory'/f'{split}.json.gz')])
                record(f'{stage}-{mode}-{split}',stage,proof,
                      f'python -m hyrer.single.{action} {mode} {split}',log,token,
                      unit='unique texts' if stage=='vectors' else 'reports')
    for role,suffix in [('base','0.6B'), ('teacher','4B')]:
        proof = BASE/role/'complete.json'
        done = record(role, 'supervision', proof, 'python scripts/train.py --single-experiment --prepare',
                      'supervision', read_json(proof)['context'],seed=EXP['pair_seed'])
        model(done['model']['identity'],'Qwen3-Reranker-'+suffix)
    if complete:
        for name in ARMS:
            path = RUN/'models'/name
            protocol = read_json(path/'protocol.json')
            model(read_json(path/'model.json'),'Qwen3-Reranker-0.6B')
            proof = path/'complete.json'
            done = read_json(proof)
            record(name, 'LoRA', proof, 'python scripts/train.py --single-experiment --arm '
                   +protocol['arm']+' --seed '+str(protocol['seed']), 'fit-'+name,
                   done['protocol_sha256'],seed=protocol['seed'],unit='eligible reports per epoch',
                   runtime=done['seconds']+done['resumed_seconds'])
        record('development-lock','freeze', FREEZE,'python -m hyrer.single.infer freeze',
               'freeze',read_json(FREEZE)['validation_sha256'],seed=EXP['seeds'][0],unit='confirmations')
        for mode,split in [('S3','validation'),('S3','test'),('S3','ghrb'),('S0','test'),('S1','test')]:
            for name in models(mode, split):
                label = f'{mode}-{split}-{name}'
                path = PRED/mode/split/name
                proto = read_json(path/'protocol.json')
                if proto['encoder']:
                    model(proto['encoder'],'Qwen3-Embedding-0.6B')
                if proto['model_identity']:
                    suffix = '0.6B' if name in ARMS else name
                    model(proto['model_identity'],'Qwen3-Reranker-'+suffix)
                record(label, 'online' if proto['online'] else 'rerank', path/'complete.json',
                       f'python -m hyrer.single.infer {mode} {split} {name}', 'eval-'+label,
                       proto['cohort_sha256'],seed=int(name.split('-')[-1]) if name in ARMS else None)
        check(len(registry)==4, 'Missing model identity')
    else:
        check(len(registry)==3, 'Missing training model identity')
    hashes = [dict(model=name, file=f, sha256=h)
              for name,files in sorted(registry.items()) for f,h in sorted(files.items())]
    return rows,hashes
