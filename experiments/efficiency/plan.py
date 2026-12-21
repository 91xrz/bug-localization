"""Reconstruct the published query order and fixed reranking workloads without a GPU."""
import argparse
from collections import defaultdict
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))

from hyrer.config import ROOT, read_json, write_json
from hyrer.data.snapshot import sha256_file
from hyrer.evaluation.protocol import SWEProtocol
from hyrer.evaluation.tables import read_csv
from hyrer.reranking.evidence import file_packets, rerank_document_text
from hyrer.reranking.inference import replay
from hyrer.retrieval.embeddings import digest

CONFIG = read_json(Path(__file__).with_name('inference.json'))
RESULTS = ROOT / 'results/rq5'


def sample(rows, count, seed):
    """Use largest-remainder allocation across projects, with no repair labels or ranks."""
    groups = defaultdict(list)
    for row in rows:
        groups[row['repository']].append(row['position'])
    n = len(rows)
    if not 0 < count <= n:
        raise ValueError('Invalid capacity workload')
    quota = {p: count * len(g) // n for p, g in groups.items()}
    order = sorted(groups, key=lambda p: (-(count * len(groups[p]) % n), p))
    for p in order[:count - sum(quota.values())]:
        quota[p] += 1
    rng = random.Random(seed)
    positions = [i for p in sorted(groups) for i in rng.sample(groups[p], quota[p])]
    rng.shuffle(positions)
    return positions


def schedule():
    reports = SWEProtocol().reports(CONFIG['split'])
    statuses = read_csv(RESULTS / 'online-replay.csv')
    eligible = []
    for row, status in zip(reports, statuses, strict=True):
        if (row['position'] != int(status['position']) or row['repository'] != status['repository']
                or status['frozen_status'] not in ('ok', 'failed')):
            raise ValueError('Unpaired frozen reports')
        if status['frozen_status'] == 'ok':
            eligible.append(row)
    plan = CONFIG['capacity']
    positions = sample(eligible, plan['sample_size'], CONFIG['seed'])
    warmup = [r['position'] for r in eligible if r['position'] not in positions][:plan['warmup']]
    matched = read_json(RESULTS / 'matched-audit.json')['protocol']
    if positions != matched['positions'] or warmup != matched['warmup']:
        raise ValueError('Matched sample or warm-up order changed')
    passes = []
    for i in range(plan['passes']):
        step = -1 if i % 2 else 1
        passes.append(dict(models=plan['models'][::step], positions=positions[::step]))

    random.Random(CONFIG['seed']).shuffle(reports)
    order = [(row, CONFIG['arms'][::-1 if i % 2 else 1]) for i, row in enumerate(reports)]
    if digest(order) != read_json(RESULTS / 'online-audit.json')['protocol']['order']:
        raise ValueError('Online order changed')
    online = [dict(position=row['position'], arms=arms) for row, arms in order]
    return dict(online=online, online_warmup=online[:CONFIG['online']['warmup_per_arm']],
                matched=passes, matched_warmup=warmup)


def check_workloads(bundle, plan):
    """Verify the exact text of every measured and warm-up input in a frozen package."""
    audit = read_json(RESULTS / 'matched-audit.json')['protocol']
    if sha256_file(bundle / 'manifest.json') != audit['manifest']:
        raise ValueError('Different frozen package')
    manifest = read_json(bundle / 'manifest.json')

    def checked(name):
        path = bundle / name
        if sha256_file(path) != manifest[name]:
            raise ValueError('Changed frozen file: ' + name)
        return read_json(path)

    for pos in plan['matched_warmup'] + plan['matched'][0]['positions']:
        inp = checked(f'inputs/{pos:04d}.json')
        prediction = replay(inp, checked(f'predictions/test/cases/{pos:04d}.json'))
        packets = {p['file_path']: p['document'] for p in file_packets(inp['documents'])}
        task = dict(query=inp['query'], chunks=[rerank_document_text(d) for d in inp['documents']],
                    joint=[packets[p] for p in prediction['order'][:10]])
        if inp['position'] != pos or digest(task) != audit['workload'][str(pos)]:
            raise ValueError(f'Changed Max or Joint input at {pos}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, help='Also check the original E5 text inputs and Max heads')
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts/efficiency-plan.json')
    args = parser.parse_args()
    plan = schedule()
    if args.bundle:
        check_workloads(args.bundle, plan)
    write_json(args.output, plan)


if __name__ == '__main__':
    main()
