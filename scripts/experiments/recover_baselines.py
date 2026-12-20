"""Recover failed frozen-test baseline predictions in a separate directory."""
import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/analysis')]

from bug_localization.recovery.common import RUNS, digest, originals, read, require, sealed, sha256_file, write
from bug_localization.recovery.inference import ModelFailure, local_server


def adapter(job):
    if job == 'swe-locagent':
        from bug_localization.recovery import locagent
        import audit_locagent_full as audit
        receipts = read(ROOT / 'docs/locagent/verification.json')['cases']
        return locagent, lambda row, *args: locagent.recover(row, *args, audit, receipts[str(row['position'])])
    if job.endswith('-rrl'):
        from bug_localization.recovery import rrl
        return rrl, rrl.recover
    if job.endswith('-cosil'):
        from bug_localization.recovery import cosil
        return cosil, cosil.recover
    if job.endswith('-agentless'):
        from bug_localization.recovery import agentless
        return agentless, agentless.generate
    raise ValueError(job)


def verify_case(case, row, saved):
    observed = evidence(case)
    if 'ranking' not in saved:
        # Recovery may have stopped after retrieval and before the final commit.
        observed.pop('routes.json', None)
        observed.pop('retrieval.json', None)
    require(saved['report'] == row and saved['status'] in ('ok', 'failed')
            and observed == saved['evidence'], f'Resume mismatch in {case}')


def evidence(case):
    return {p.name: sha256_file(p) for p in sorted(case.glob('*.json')) if p.name != 'prediction.json'}


def pending(output, rows, stage):
    """Check sealed cases before allocating GPU memory, including complete restarts."""
    for i, (row, old) in enumerate(rows, 1):
        case = output / 'cases' / f'{row["position"]:04d}'
        result = case / 'prediction.json'
        route = case / 'routes.json'
        if result.exists():
            saved = read(result)
            require('ranking' in saved, f'Incomplete final record: {result}')
            verify_case(case, row, saved)
        elif stage == 'generate' and route.exists():
            verify_case(case, row, read(route))
        else:
            require(stage != 'retrieve' or route.exists(), f'Missing generation stage: {route}')
            yield i, row, old, case


def run(args):
    job = args.job
    run = ROOT / 'results' / RUNS[job]
    output = args.output.resolve() / job
    method = job.split('-')[1]
    if method != 'agentless' and args.stage != 'all':
        raise ValueError('Only Agentless has two separate stages')
    require(args.limit is None or args.limit > 0, 'Expected a positive sample limit')
    require(args.gpu >= 0 and 1 <= args.port <= 65535, 'Invalid GPU or port')
    output.mkdir(parents=True, exist_ok=True)
    model = method if method in ('locagent', 'agentless') else 'coder'
    failed = [(r, old) for r, old in originals(job) if old['status'] == 'failed']
    with (output / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        module, recover = adapter(job)
        package = Path(module.__file__).parent
        sources = [Path(module.__file__), package / 'inference.py', package / 'common.py']
        if method != 'locagent':
            sources += [package / 'trees.py', package / 'inputs.py']
        if method == 'rrl':
            sources += [package.parent / n for n in ('rrl.py', 'rrl_ghrb.py', 'rrl_index.py')]
        if method == 'cosil':
            sources += [package.parent / 'igsil_ghrb.py']
        if method == 'agentless':
            sources += [package / 'chunks.py', package / 'vectors.py']
            sources += [package.parent / n for n in ('agentless_core.py', 'agentless_embedding.py', 'agentless_ghrb.py')]
        identity = dict(job=job, failed=[row for row, _ in failed], original_sha256=digest(failed),
                        implementation={f.name if f.parent == package else '../' + f.name: sha256_file(f)
                                        for f in sources})
        sealed(output / 'manifest.json', identity)
        work = list(pending(output, failed[:args.limit], args.stage))
        if not work:
            print(f'{job} {args.stage} already complete for this selection')
            return
        with ExitStack() as stack:
            if method != 'agentless' or any(not (case / 'routes.json').exists() for _, _, _, case in work):
                client = stack.enter_context(local_server(output, model, args.gpu, args.port))
            if method == 'agentless' and args.stage != 'generate':
                resources = module.resources(stack, output, args.gpu)
            for i, row, old, case in work:
                result = case / 'prediction.json'
                print(f'[{i}/{len(failed)}] {job} {row["position"]}', flush=True)
                try:
                    if method == 'agentless':
                        route_path = case / 'routes.json'
                        if not route_path.exists() and args.stage != 'retrieve':
                            route = recover(row, old, run, case, client)
                            write(route_path, dict(route, status='ok', evidence=evidence(case)))
                        route = read(route_path)
                        verify_case(case, row, route)
                        if args.stage == 'generate':
                            continue
                        pred = module.retrieve(row, run, case, route, *resources)
                    else:
                        pred = recover(row, old, run, case, client)
                    if not pred['ranking']:
                        raise ModelFailure('No valid file prediction')
                    require(len(pred['ranking']) == len(set(pred['ranking'])), 'Duplicate recovery ranking')
                    pred['status'] = 'ok'
                except ModelFailure as error:
                    pred = dict(status='failed', error=str(error), ranking=[])
                pred.update(report=row, evidence=evidence(case))
                write(result, pred)
                print('  ', pred['status'], pred.get('error', ''), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', choices=RUNS)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--port', type=int, default=18106)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--stage', choices=('generate', 'retrieve', 'all'), default='all')
    os.environ.update(HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false', LITELLM_LOCAL_MODEL_COST_MAP='True')
    run(parser.parse_args())
