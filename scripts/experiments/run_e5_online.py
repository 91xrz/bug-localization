"""Paired, uncached report-to-ranking inference on one GPU with a ready AST64 index."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch

from prepare_e5_index import OUT, ROOT, SOURCE, REF, BUNDLE, load_index
from prepare_shared_lora import checked, read, require, save, sha
from run_current_abc import registration, verify, source_json, load_model
from run_direct_hypothesis import PROMPT_DIRECT
from evaluate_shared_lora import forward
from rghr_rerank import seal, sealed
from bug_localization.aggregation import aggregate_chunk_scores
from bug_localization.current_b import rank_current_b
from bug_localization.embeddings import LocalEmbedder, digest
from bug_localization.frozen_abc import validate_c
from bug_localization.report_hypothesis import parse_hypothesis
from bug_localization.swe_protocol import SWEProtocol

CONFIG = ROOT / 'configs/experiments/e5_inference_v1.json'
CFG = read(CONFIG)
ONLINE = OUT / 'online'
PROMPTS = {'hypothesis': PROMPT_DIRECT, 'rewrite': CFG['rewrite_prompt']}


def hardware():
    require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(),
            'Expose a single BF16 GPU')
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    fields = 'uuid,name,driver_version,memory.total,power.limit'
    info = subprocess.check_output(['nvidia-smi', '-i', gpu, '--query-gpu='+fields,
                                    '--format=csv,noheader,nounits'], text=True).strip()
    return dict(zip(fields.split(','), [s.strip() for s in info.split(',')], strict=True))


def check_load():
    """Identify competing compute contexts before accepting a timing."""
    data = subprocess.check_output(['nvidia-smi', '-i', os.environ['CUDA_VISIBLE_DEVICES'],
                                    '--query-compute-apps=pid,process_name,used_memory',
                                    '--format=csv,noheader,nounits'], text=True)
    for pid, name, memory in csv.reader(data.splitlines(), skipinitialspace=True):
        if int(pid) != os.getpid() and not name.endswith('/gnome-remote-desktop-daemon'):
            raise RuntimeError(f'Another process is computing on this GPU ({pid}, {memory} MiB)')


def tick():
    torch.cuda.synchronize()
    return time.perf_counter()


def schedule():
    rows = SWEProtocol().reports(CFG['split'])
    require(len(rows) == CFG['reports'], 'Incomplete test split')
    random.Random(CFG['seed']).shuffle(rows)
    return [(row, CFG['arms'][::(-1 if i%2 else 1)]) for i, row in enumerate(rows)]


def messages(arm, report):
    return [{'role': 'system', 'content': PROMPTS[arm]},
            {'role': 'user', 'content': json.dumps({'original_report': report}, ensure_ascii=False)}]


def parse_query(arm, raw, finished):
    if arm == 'hypothesis':
        fields = parse_hypothesis(raw, finished)
        return '\n'.join(fields[k] for k in ('context', 'functionality', 'logic'))
    if arm != 'rewrite' or not finished or not raw.strip():
        raise ValueError('Missing or truncated rewrite')
    return raw.strip()


class Generator:
    def __init__(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        path = ROOT / CFG['generator']
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                       dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda:0').eval()

    @torch.inference_mode()
    def generate(self, arm, report):
        text = self.tokenizer.apply_chat_template(messages(arm, report), tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False)
        inputs = self.tokenizer(text, return_tensors='pt').to('cuda:0')
        n = inputs.input_ids.shape[1]
        if n > CFG['max_input_tokens']:
            return dict(input_tokens=n, output_tokens=0, finished=False, raw='', query='',
                        error='Input exceeds limit')
        eos = self.tokenizer.eos_token_id
        output = self.model.generate(**inputs, do_sample=False,
                                     max_new_tokens=CFG['max_new_tokens'], pad_token_id=eos)
        tokens = output[0, n:]
        finished = int(tokens[-1]) == eos
        raw = self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        try:
            query, error = parse_query(arm, raw, finished), None
        except ValueError as exc:
            query, error = '', str(exc)
        return dict(input_tokens=n, output_tokens=len(tokens), finished=finished, raw=raw,
                    query=query, error=error)


class QueryEncoder:
    """Use the registered truncation and singleton pooling, without a query cache."""
    query = LocalEmbedder.query

    def __init__(self):
        from transformers import AutoModel, AutoTokenizer
        self.config = checked(REF / 'protocol.json', SOURCE)['semantic']
        require(self.config == read(ROOT / 'configs/retrieval/cache_20261113/swe_0.6B.json'),
                'Changed AST64 embedding protocol')
        path = ROOT / self.config['model_path']
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                                       padding_side='left')
        self.tokenizer.model_max_length = 10**9
        self.model = AutoModel.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                      dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda:0').eval()

    @torch.inference_mode()
    def encode(self, texts):
        inputs = self.tokenizer(texts, padding=True, truncation=False, add_special_tokens=True,
                                return_tensors='pt').to('cuda:0')
        require(len(texts) == 1 and inputs.input_ids.shape[1] <= self.config['max_tokens'],
                'Wrong singleton encoding')
        hidden = self.model(**inputs, use_cache=False).last_hidden_state[:, -1].float()
        return torch.nn.functional.normalize(hidden, p=2, dim=1).cpu().numpy()


def retrieve(index, vector):
    require(vector.shape == (1024,) and abs(np.linalg.norm(vector)-1) < 1e-3, 'Bad query vector')
    scores = (index['matrix'] @ vector) / (index['norms'] * np.linalg.norm(vector))
    chunks = (dict(file_path=d['file_path'], chunk_id=d['chunk_id'], cosine_similarity=float(s))
              for d, s in zip(index['docs'], scores, strict=True))
    rows = aggregate_chunk_scores(chunks)['max']
    for row in rows:
        row['score'] += 1.
    return rows, scores


def assemble(index, a, b, report, query):
    policy = rank_current_b(a, b, report, index['symbols'])
    first, other = ({r['file_path']: r['top_chunk_ids'] for r in rows} for rows in (a, b))
    lookup = {d['chunk_id']: d for d in index['docs']}
    docs = [lookup[cid] for p in policy['AB']
            for cid in list(dict.fromkeys(first[p][:1]+other[p]))[:3]]
    result = dict(status='ok', query=query, A=[r['file_path'] for r in a[:50]], B=policy['B'],
                  paths=policy['AB'], prior=policy['prior'], documents=docs)
    validate_c(result)
    return result


def measure(models, arm, report, index):
    generator, encoder, scorer = models
    torch.cuda.reset_peak_memory_stats()
    start = tick()
    generation = generator.generate(arm, report)
    generated = tick()
    if generation['error']:
        return dict(status='failed', generation=generation, timing=dict(generation=generated-start,
                    total=generated-start), peak_mib=torch.cuda.max_memory_allocated()/2**20)
    va, qa = encoder.query(report.strip())
    vb, qb = encoder.query(generation['query'])
    encoded = tick()
    a, _ = retrieve(index, va)
    b, _ = retrieve(index, vb)
    retrieved = tick()
    inp = assemble(index, a, b, report, qa['embedding_text'].split('\nQuery: ', 1)[1])
    prepared = tick()
    result = forward(scorer, inp, 'E3')
    end = tick()
    costs = result['cost']
    timing = dict(generation=generated-start, encoding=encoded-generated, search=retrieved-encoded,
                  assembly=prepared-retrieved, retrieval=prepared-generated, max=costs['max']['seconds'],
                  joint=costs['joint']['seconds'], reranking=end-prepared, total=end-start)
    return dict(status='ok', timing=timing, peak_mib=torch.cuda.max_memory_allocated()/2**20,
                generation=generation, vectors=[va.tolist(), vb.tolist()], queries=[qa, qb],
                prepared=digest(inp), A=inp['A'], B=inp['B'], AB=inp['paths'], result=result)


def read_report(row, manifest):
    key = f"retrieval/{row['position']:04d}.json.gz"
    path = BUNDLE / key
    require(sha(path) == manifest[key], 'Changed report archive')
    report = source_json(path)['report']
    require(hashlib.sha256(json.dumps({'body':report}, sort_keys=True).encode()).hexdigest()
            == row['query_sha256'], 'Wrong input report')
    return report


def index_key(row):
    return digest([row['repository'], row['before_fix_sha']])


def run(limit=0):
    manifest = verify(registration(), full=True)
    gpu = hardware()
    check_load()
    indices = read(OUT / 'indices.json')
    order = schedule()
    require(set(indices) == {index_key(row) for row, _ in order}, 'Incomplete prebuilt indices')
    protocol = ONLINE / 'protocol.json'
    save(protocol, dict(config=CFG, hardware=gpu, prompts=PROMPTS, order=digest(order),
                        manifest=sha(BUNDLE / 'manifest.json'), indices=sha(OUT / 'indices.json'),
                        code=sha(Path(__file__)), builder=sha(Path(__file__).with_name('prepare_e5_index.py'))))
    start = tick()
    generator = Generator()
    encoder = QueryEncoder()
    model = load_model('cuda:0')
    loaded = tick()
    models = (generator, encoder, model)
    warm = []
    for row, arms in order[:CFG['online']['warmup_per_arm']]:
        report = read_report(row, manifest)
        index = load_index(index_key(row), indices)
        for arm in arms:
            outcome = measure(models, arm, report, index)
            require(outcome['status'] == 'ok', 'Unsuccessful warmup')
            warm.append(dict(arm=arm, pos=row['position'], seconds=outcome['timing']['total']))
        del index
    session = ONLINE / 'sessions' / f'{time.time_ns()}.json'
    seal(session, dict(protocol=sha(protocol), load_s=loaded-start, warmup_s=tick()-loaded,
                       warmups=warm, torch=torch.__version__, gpu=gpu))
    print('ready', session.name, 'load', round(loaded-start, 2), flush=True)
    count = 0
    for i, (row, arms) in enumerate(order, 1):
        pos = row['position']
        path = ONLINE / 'cases' / f'{pos:04d}.json'
        key = index_key(row)
        identity = dict(protocol=sha(protocol), index=indices[key], order=arms, row=row)
        if path.exists():
            require(sealed(path)['identity'] == identity, 'Stale case')
            continue
        report = read_report(row, manifest)
        t = time.perf_counter()
        index = load_index(key, indices)
        loading = time.perf_counter()-t
        check_load()
        values = {arm: measure(models, arm, report, index) for arm in arms}
        check_load()
        del index
        seal(path, dict(identity=identity, session=session.name, session_sha256=sha(session),
                        load_index_s=loading, arms=values))
        count += 1
        print(i, pos, {k: (v['status'], round(v['timing']['total'], 3)) for k, v in values.items()},
              round(time.monotonic()-start, 1), flush=True)
        if limit and count == limit:
            break


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    ONLINE.mkdir(parents=True, exist_ok=True)
    with (ONLINE / 'worker.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.limit)
