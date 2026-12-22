"""Build Java inventories, run both LocAgent trajectories or replay every request and tool offline."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
import fcntl
import gc
from importlib.metadata import version
import multiprocessing
from pathlib import Path
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / path) for path in ('src', 'scripts/analysis', '.runtime/locagent/java-deps')]
# Only use the extra RapidFuzz installation if not available with the dependencies above.
sys.path.append(str(PROJECT / '.runtime/genloc-deps'))

import audit_locagent as audit
from run_external_top10 import server, BINARY_SHA
from bug_localization import locagent_ghrb, locagent_java_index, locagent_java_graph, locagent_java_tools
from bug_localization import complete_top10, external_top10, rghr
from bug_localization.locagent_java_tools import CFG, JavaTools, java_protocol
from bug_localization.locagent_java_index import OUT, load_report, index_version
from bug_localization.recovery import common, inference, inputs, locagent, trees
from bug_localization.recovery.common import digest, read, reports, require, sealed, sha256_file
from bug_localization.recovery.inference import Client, CONTEXT, MODELS


def manifest(index):
    require(read(index / 'manifest.json') == index_version(), 'Changed Java parser or inputs')
    receipts = read(index / 'complete.json')
    require(len(receipts) == CFG['reports'] == 134 and CFG['trajectories'] == 2 and
            CFG['context'] == CONTEXT and CFG['files'] == external_top10.K == 10 and
            CFG['ranking'] == 'mrr' and CFG['author_commit'] == audit.AUTHOR_COMMIT and
            CFG['model_sha256'] == MODELS['locagent'][1], 'Incomplete inventories or wrong experiment')
    protocol = java_protocol(audit)
    modules = (audit, locagent_ghrb, locagent_java_index, locagent_java_graph, locagent_java_tools,
               complete_top10, external_top10, rghr, common, inference, inputs, locagent, trees)
    paths = [Path(m.__file__) for m in modules] + [Path(__file__), Path(__file__).with_name('run_external_top10.py')]
    return dict(config=CFG, index_sha256=digest(receipts), model_revision=audit.MODEL_REVISION,
                server_sha256=BINARY_SHA, prompts_sha256=digest(protocol),
                code={p.name: sha256_file(p) for p in paths},
                dependencies={n: version(n) for n in ('tree-sitter', 'tree-sitter-java', 'networkx', 'numpy',
                                                     'rapidfuzz', 'bm25s', 'PyStemmer', 'scipy')})


class Ledger(Client):
    def __init__(self, path, slot, port, previous):
        super().__init__(port or 0, CFG['model'])
        self.path = path
        self.slot = slot
        self.previous = previous
        self.online = port is not None and previous is None
        self.counts = {}
        self.calls = {}

    def count(self, messages):
        key = digest(messages)
        if key not in self.counts:
            if self.online:
                self.counts[key] = super().count(messages)
            else:
                require(self.previous and key in self.previous['counts'], 'Changed prompt on offline replay')
                self.counts[key] = self.previous['counts'][key]
        return self.counts[key]

    def ask(self, name, messages, budget, **params):
        tokens = self.count(messages)
        file = self.path / 'calls' / (name + '.json')
        require(name not in self.calls and (self.online or file.is_file()), f'Missing or duplicate call: {file}')
        try:
            return self.generate(file, messages, budget, id_slot=self.slot, **params)
        finally:
            if file.is_file():
                response = read(file)['response']
                usage = response['usage']
                require(tokens == usage['prompt_tokens'] and tokens + budget <= CONTEXT,
                        'Unexpected prompt token count')
                self.calls[name] = dict(sha256=sha256_file(file), prompt_tokens=tokens,
                                        completion_tokens=usage['completion_tokens'],
                                        finish_reason=response['choices'][0]['finish_reason'])


def run_one(out, row, slot, port, checksums):
    pos = row['position']
    folder = out / 'cases' / f'{pos:04d}'
    final = folder / 'prediction.json'
    require(port is not None or final.exists(), f'Missing GHRB prediction {pos}')
    old = read(final) if final.exists() else None
    ledger = Ledger(folder, slot, port, old)
    record, docs = load_report(out, row, checksums)
    tools = JavaTools(docs)
    result = locagent_ghrb.localize(row, record['query'], tools, audit, ledger.ask, ledger.count)
    require({p.stem for p in (folder / 'calls').glob('*.json')} == set(ledger.calls), 'Unexpected calls')
    result.update(report=row, graph=tools.proof, candidates_sha256=record['candidates_sha256'],
                  input_sha256=checksums[str(pos)], calls=ledger.calls, counts=ledger.counts)
    if old is not None:
        require(result == old, f'Offline replay differs at {pos}')
    else:
        sealed(final, result)
    print(f'GHRB {pos:03d} {result["status"]} calls={len(ledger.calls)} tools={sum(result["tool_counts"].values())}'
          f' files={len(result["ranking"] or [])}', flush=True)
    return sha256_file(final)


def run_slot(out, slot, port, jobs, receipts):
    records = {}
    for row in jobs:
        records[str(row['position'])] = run_one(out, row, slot, port, receipts)
        gc.collect()
    return records


def execute(output, *, replay, positions=None, gpu=1, port=18134, wait_free=False):
    index = output / 'index'
    settings = manifest(index)
    if replay:
        require(read(output / 'manifest.json') == settings, 'Changed Java experiment or dependencies')
    else:
        sealed(output / 'manifest.json', settings)
    checks = read(index / 'complete.json')
    jobs = reports('ghrb')
    if positions:
        jobs = [r for r in jobs if r['position'] in positions]
        require(len(jobs) == len(positions), 'Unknown or duplicate report')
    slots = CFG['slots']
    start = time.monotonic()
    with (nullcontext() if replay else (output / 'run.lock').open('a')) as lock:
        if not replay:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if wait_free:
                print('Waiting for an idle GPU', gpu, flush=True)
                while subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-compute-apps=pid',
                                               '--format=csv,noheader'], text=True).strip():
                    time.sleep(20)
        records = {}
        manager = nullcontext() if replay else server(output, 'locagent', gpu, port, spec=CFG)
        with manager, ProcessPoolExecutor(slots, mp_context=multiprocessing.get_context('spawn')) as pool:
            work = []
            for slot in range(slots):
                subset = [r for r in jobs if (r['position'] - 1) % slots == slot]
                if subset:
                    work.append(pool.submit(run_slot, output, slot, None if replay else port, subset, checks))
            for future in as_completed(work):
                records.update(future.result())
    require(len(records) == len(jobs), 'Missing positions')
    if not positions:
        records = {str(i): records[str(i)] for i in range(1, 135)}
        if replay:
            require(read(output / 'complete.json') == records, 'Predictions changed after inference')
        else:
            sealed(output / 'complete.json', records)
    print('Verified' if replay else 'Completed', len(records), 'reports in', round(time.monotonic()-start, 2),
          'seconds', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    stage = p.add_mutually_exclusive_group(required=True)
    stage.add_argument('--prepare', action='store_true')
    stage.add_argument('--run', action='store_true')
    stage.add_argument('--replay', action='store_true')
    p.add_argument('--output', type=Path, default=OUT)
    p.add_argument('--positions', type=int, nargs='+')
    p.add_argument('--gpu', type=int, default=1)
    p.add_argument('--port', type=int, default=18134)
    p.add_argument('--wait-free', action='store_true')
    args = p.parse_args()
    if args.prepare:
        locagent_java_index.prepare(args.output)
    else:
        execute(args.output, replay=args.replay, positions=args.positions, gpu=args.gpu,
                port=args.port, wait_free=args.wait_free)
