"""After the confirmation runner seals a row, check its immutable input assets.

No labels or predictions are parsed. This program never writes into the original
corpus, model, retrieval or confirmation directories.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.update(TOKENIZERS_PARALLELISM='false', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'results/rghr/v1'
REF = ROOT / 'results/recall_full/20261118_swe2294_v2'
OUT = RUN / 'asset_audit'
CONFIRM = RUN / 'rankings/confirm1'
CFG = ROOT / 'configs/retrieval/cache_20261113/swe_0.6B.json'
LIMIT = 512


def require(condition, why):
    if not condition:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_bytes())


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(obj):
    return sha(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode())


def save(path, value):
    raw = (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n').encode()
    if path.exists():
        require(raw == path.read_bytes(), f'Different audit report at {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.{time.time_ns()}.tmp')
    with tmp.open('xb') as handle:
        handle.write(raw)
    tmp.rename(path)


@lru_cache(None)
def settings():
    cfg = read(CFG)
    original = read(REF / 'protocol.json')
    require(cfg == original['semantic'] and sha(CFG.read_bytes()) == original['files_sha256'][str(CFG.resolve())],
            'Historical embedding protocol mismatch')
    model = read(REF / 'paired_protocol.json')['hypothesis_query_embedding_identity']
    gen = read(REF / 'generation_identity/0.json')
    require(gen == read(REF / 'generation_identity/1.json'), 'Generator identity differs by shard')
    for name, files in [(gen['model'], gen['files']), (model['model_path'], model['files_sha256'])]:
        for key, value in files.items():
            if key in ('tokenizer.json', 'tokenizer_config.json', 'config.json'):
                require(sha((ROOT/name/key).read_bytes()) == value, f'Tokenizer drift {name}/{key}')
    from transformers import AutoTokenizer
    def tokenizer(name):
        tok = AutoTokenizer.from_pretrained(ROOT/name, local_files_only=True, trust_remote_code=False)
        tok.model_max_length = 10**9
        return tok
    return cfg, model, gen, tokenizer(model['model_path']), tokenizer(gen['model'])


def query_check(tokenizer, prompt, payload, actual):
    combined = prompt + payload
    count = len(tokenizer.encode(combined, add_special_tokens=True))
    if count > LIMIT:
        encoded = tokenizer(payload, add_special_tokens=False, return_offsets_mapping=True)
        boundary = encoded['offset_mapping'][min(LIMIT, len(encoded['input_ids'])) - 1][1]
        combined = prompt + payload[:boundary]
        while len(tokenizer.encode(combined, add_special_tokens=True)) > LIMIT:
            combined = combined[:-1]
        require(len(combined) > len(prompt), 'No room for query')
    used = len(tokenizer.encode(combined, add_special_tokens=True))
    require(actual == {'embedding_text': combined, 'original_tokens': count, 'used_tokens': used,
                       'truncated': count > LIMIT}, 'Actual query, instruction or token counts differ')
    return used


def query_assets(meta, name):
    cfg, model, identity, encoder_tokenizer, generator_tokenizer = settings()
    gp = REF/'generation'/name
    q0 = read(REF/'hypothesis_query_vectors'/name)
    raw = gp.read_bytes()
    gen = json.loads(raw)
    logic_path = RUN/'confirmation_logic'/name
    ql = read(logic_path)
    require(ql['meta'] == meta and all(gen['sample'][k] == q0['sample'][k] == v for k, v in meta.items()),
            'Generation/query position, repository, source or body mismatch')
    require(sha(raw) == ql['generation_sha256'] == q0['generation_sha256']
            and gen['identity'] == identity and set(gen['payload']) == {'original_report'}
            and digest({'identity': identity, 'payload': gen['payload']}) == gen['key']
            and sha(json.dumps({'body': gen['payload']['original_report']}, sort_keys=True).encode()) == meta['query_sha256']
            and ql['encoder'] == digest(model), 'Generator or encoder identity mismatch')
    chat = generator_tokenizer.apply_chat_template(
        [{'role':'system','content':identity['prompt']},
         {'role':'user','content':json.dumps(gen['payload'], ensure_ascii=False)}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    generation_tokens = len(generator_tokenizer(chat)['input_ids'])
    require(generation_tokens == gen['input_tokens'], 'Generation input token count differs')
    record = {'generation_sha256':sha(raw), 'logic_sha256':sha(logic_path.read_bytes()),
              'gen_input':generation_tokens, 'gen_output_recorded':gen.get('output_tokens', 0)}
    if gen['generation_error']:
        require(ql['status'] == q0['status'] == 'failed' and 'vector' not in ql and 'vector' not in q0
                and ql['reason'] == gen['generation_error'] == q0['error'], 'Inconsistent upstream failure')
        if gen.get('error_type') == 'InputTooLong':
            require(generation_tokens > identity['max_input_tokens'], 'Invalid input overflow')
        return dict(record, status='upstream_failure', error=gen['generation_error'])
    require(ql['status'] == q0['status'] == 'ok' and q0['embedding_identity'] == model
            and gen['finished'] and 0 < gen['output_tokens'] <= identity['max_new_tokens']
            and generation_tokens <= identity['max_input_tokens'], 'Inconsistent generation metadata')
    raw_output = gen['raw']
    if raw_output.startswith('```json') and raw_output.endswith('```'):
        raw_output = raw_output[7:-3].strip()
    parsed = json.loads(raw_output)
    query = '\n'.join(parsed[k] for k in ('context','functionality','logic'))
    require(set(parsed) == {'context','functionality','logic','conflict'} and parsed == gen['hypothesis']
            and query == q0['query'] == gen['query'], 'Historical Q0 mismatch')
    instruction = 'Instruct: ' + cfg['query_instruction'] + '\nQuery: '
    q0_used = query_check(encoder_tokenizer, instruction, query, q0['query_info'])
    ql_used = query_check(encoder_tokenizer, instruction, parsed['logic'], ql['info'])
    import numpy as np
    for q, key in ((q0,'vector_sha256'), (ql,'sha256')):
        vector = np.asarray(q['vector'], dtype='<f4')
        require(vector.shape == (model['dimension'],) and sha(vector.tobytes()) == q[key]
                and abs(float(np.linalg.norm(vector))-1) <= 1e-3, 'Invalid query vector')
    return dict(record, status='ok', q0_tokens=q0_used, ql_tokens=ql_used,
                q0_truncated=int(q0['query_info']['truncated']), ql_truncated=int(ql['info']['truncated']))


def chunks(meta):
    repo, commit = meta['repository'], meta['before_fix_sha']
    path = REF/'assets'/digest([repo, commit])
    inventory = read(path/'candidates.json')['files']
    snapshot = read(ROOT/'repos'/repo/commit/'snapshot.json')
    require(snapshot['repository'] == repo and snapshot['commit'] == commit, 'Snapshot mismatch')
    files = {r['file_path']:r['sha256'] for r in inventory}
    require(len(files) == len(inventory) and all(snapshot['files'][p] == key for p,key in files.items()),
            'Candidates do not match snapshot')
    pieces = {}
    seen = set()
    token_sum = 0
    raw = (path/'chunks.json').read_bytes()
    chunk_hash = sha(raw)
    data = json.loads(raw)
    del raw
    for c in data:
        p, key = c['file_path'], c['chunk_id']
        require(p in files and key not in seen and c['route'] == 'blagent_ast', 'Duplicate or foreign AST64 chunk')
        seen.add(key)
        payload = [c[k] for k in ('route','file_path','parent_id','start_byte','end_byte','embedding_text')]
        require(sha(json.dumps(payload, ensure_ascii=False).encode()) == key
                and c['embedding_text'] == c['prefix'] + '\n\n' + c['code'], 'Changed chunk text or ID')
        require(0 < c['token_count'] <= LIMIT and 0 <= c['prefix_tokens'] <= 64, 'Recorded AST64 budget exceeded')
        token_sum += c['token_count']
        buf = pieces.setdefault(p, bytearray())
        require(len(buf) == c['start_byte'], 'Non-contiguous chunk start')
        buf.extend(c['code'].encode())
        require(len(buf) == c['end_byte'], 'Wrong chunk byte length')
    require(pieces.keys() == files.keys(), 'Missing candidate content')
    bom = 0
    for p, buf in pieces.items():
        if sha(buf) != files[p]:
            require(sha(b'\xef\xbb\xbf' + buf) == files[p], f'Reconstructed source mismatch {p}')
            bom += 1
    return {'chunk_archive':chunk_hash, 'candidate_sha256':digest(inventory),
            'files':len(files), 'bom':bom, 'chunks':len(seen), 'chunk_tokens_recorded':token_sum}


def one(meta):
    pos = meta['position']
    name = f'{pos:04d}.json'
    try:
        output = CONFIRM/name
        raw = output.read_bytes()
        require(sha(raw) == output.with_suffix('.sha256').read_text().strip(), 'Unsealed report')
        # Read only the header before the methods field. No rank or score is decoded.
        part, marker, _ = raw.partition(b',"methods":')
        require(bool(marker), 'Unexpected confirmation record structure')
        header = json.loads(part + b'}')
        query = query_assets(meta, name)
        require(header['meta'] == meta and header['position'] == pos and header['logic_sha256'] == query['logic_sha256']
                and header['status'] == ('ok' if query['status'] == 'ok' else 'failed'), 'Confirmation identity mismatch')
        row = dict(meta=meta, sealed_sha256=sha(raw), **query, **chunks(meta))
        save(OUT/'cases'/name, row)
        return row
    except Exception as error:
        raise RuntimeError(f'Position {pos}: {error}') from error


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock-sha256', required=True)
    ap.add_argument('--workers', type=int, choices=(1,2,3), default=3)
    ap.add_argument('--follow', action='store_true')
    args = ap.parse_args()
    t = time.monotonic()
    lock = RUN/'freeze.json'
    require(sha(lock.read_bytes()) == args.lock_sha256, 'Freeze digest mismatch')
    frozen = read(lock)
    require(frozen['run'] == 'confirm1' and frozen['method'] == 'NoF'
            and sha((RUN/'test.json').read_bytes()) == frozen['test_sha256'], 'Wrong confirmation identity')
    selected = {m['position']:m for m in read(RUN/'test.json')}
    require(len(selected) == 1294, 'Wrong confirmation size')
    done, taken = {}, set()
    for key, meta in selected.items():
        path = OUT/'cases'/f'{key:04d}.json'
        if path.exists():
            row = read(path)
            require(row['meta'] == meta and row['sealed_sha256'] == (CONFIRM/f'{key:04d}.sha256').read_text().strip(),
                    'Stale completed audit')
            done[key] = row
            taken.add(key)
    futures = {}
    with ProcessPoolExecutor(args.workers) as executor:
        while len(done) < len(selected):
            if len(futures) < args.workers*2:
                ready = [p for p in CONFIRM.glob('*.sha256') if p.stem.isdigit() and int(p.stem) in selected
                         and int(p.stem) not in taken and p.stat().st_size >= 64]
                ready.sort(key=lambda x: x.stat().st_mtime_ns, reverse=True)
                for p in ready[:args.workers*6]:
                    key = int(p.stem)
                    taken.add(key)
                    futures[executor.submit(one, selected[key])] = key
            if not futures:
                if not args.follow:
                    break
                time.sleep(3)
                continue
            completed, _ = wait(futures, return_when=FIRST_COMPLETED)
            for f in completed:
                key = futures.pop(f)
                done[key] = f.result()
                if len(done) % 25 == 0:
                    print('verified', len(done), 'of 1294', round(time.monotonic()-t,1), flush=True)
    if len(done) < len(selected):
        print('Awaiting sealed inputs:', len(selected)-len(done), flush=True)
        return
    counts = Counter()
    for row in done.values():
        counts[row['status']] += 1
        for k, v in row.items():
            if type(v) is int:
                counts[k] += v
    save(OUT/'summary.json', {'reports':len(done), 'totals':counts, 'script':sha(Path(__file__).read_bytes()),
         'lock':args.lock_sha256, 'embedding_config':sha(CFG.read_bytes()),
         'snapshot_count':len({(m['repository'],m['before_fix_sha']) for m in selected.values()}),
         'scope':'Independent asset audit only. No rank/score fields or labels were parsed. Generation output and chunk token counts use metadata.'})
    print('complete', len(done), counts, 'wall_seconds', round(time.monotonic()-t,2), flush=True)


if __name__=='__main__':
    main()
