"""Single-adapter two-view inference, per-case resumption and independent score replay."""
from fractions import Fraction
from statistics import mean, median
import time

from prepare_shared_lora import CFG, ROOT, checked, require, save, sha
from rghr_rerank import seal, sealed
from score_shared_lora import score
from bug_localization.evidence_packets import file_packets
from bug_localization.shared_lora import exact_ap, file_max, fuse
from bug_localization.swe_protocol import SWEProtocol, score_ranking


def case_path(folder, row):
    return folder / 'cases' / f"{row['position']:04d}.json"


def forward(rr, inp, arm, reuse=None):
    """E2 scores only Joint. For all other arms one model instance serves both views."""
    max_role, joint_role = CFG['arms'][arm]
    if (reuse is not None) != (arm == 'E2'):
        raise ValueError('Only E2 must reuse E3 Max')
    if inp['status'] == 'failed':
        require(not inp['paths'] and not inp['documents'] and not inp['prior'], 'Nonempty failure')
        return dict(status='failed', chunks=[], z={}, order=[], u={}, ranking=[], cost={})
    if reuse is None:
        require(max_role == joint_role, 'Expected a shared scoring model')
        chunks, max_cost = score(rr, inp['query'], [d['embedding_text'] for d in inp['documents']], max_role)
    else:
        chunks, max_cost = reuse['chunks'], reuse['cost']['max']
    order, z = file_max(inp['paths'], inp['documents'], chunks)
    packets = {p['file_path']: p['document'] for p in file_packets(inp['documents'])}
    joint, joint_cost = score(rr, inp['query'], [packets[p] for p in order[:10]], joint_role, joint=True)
    u = dict(zip(order[:10], joint, strict=True))
    return dict(status='ok', chunks=chunks, z=z, order=order, u=u, ranking=fuse(order, z, u, inp['prior']),
                cost=dict(max=max_cost, joint=joint_cost, max_reused=bool(reuse)))


def replay(inp, rec, expected, reuse=None):
    require(rec['identity'] == expected and rec['status'] == inp['status'], 'Prediction lineage changed')
    order, z = file_max(inp['paths'], inp['documents'], rec['chunks'])
    final = fuse(order, z, rec['u'], inp['prior'])
    require((order, z, final) == (rec['order'], rec['z'], rec['ranking'])
            and (rec['status'] == 'ok' or not final), 'Raw score replay mismatch')
    if reuse is not None:
        require(all(rec[k] == reuse[k] for k in ('chunks', 'z', 'order', 'status'))
                and set(final[:10]) == set(reuse['ranking'][:10]) and final[10:] == reuse['ranking'][10:]
                and rec['identity']['input'] == reuse['identity']['input']
                and rec['identity']['max'] == reuse['identity']['max'], 'E2 differs from its E3 Max')
    return final


def predict(folder, rows, identity, rr=None, *, shard=0, shards=1, reuse_folder=None):
    """With rr=None require completed raw predictions. Always replay before counting a case."""
    arm = identity['arm']
    require((arm == 'E2') == (reuse_folder is not None) and 0 <= shard < shards, 'Wrong evaluation mode')
    selected = rows[shard::shards]
    start = time.monotonic()
    for n, row in enumerate(selected, 1):
        inp = checked(ROOT / row['input_file'], row['input_sha256'])
        require(all(row[k] == inp[k] for k in ('position', 'dataset_row', 'repository', 'issue_id',
                                               'before_fix_sha', 'query_sha256', 'status')), 'Unpaired input')
        source = case_path(reuse_folder, row) if reuse_folder else None
        reuse = sealed(source) if source else None
        expected = dict(**identity, input=row['input_sha256'], reused_case=sha(source) if source else None)
        case = case_path(folder, row)
        if not case.exists() and rr is not None:
            seal(case, dict(identity=expected, **forward(rr, inp, arm, reuse)))
        rec = sealed(case)
        replay(inp, rec, expected, reuse)
        if rr is not None and (n % 25 == 0 or n == len(selected)):
            print(arm, folder.name, shard, n, '/', len(selected), 'seconds', round(time.monotonic()-start, 2),
                  flush=True)
        yield row, rec, sha(case)


def summarize(folder, rows, identity, split, rr=None, reuse_folder=None):
    raw, costs, checksums = [], [], {}
    ap_sum, top1 = Fraction(), 0
    for row, rec, checksum in predict(folder, rows, identity, rr, reuse_folder=reuse_folder):
        checksums[str(row['position'])] = checksum
        raw.append(dict(**row, ranking=rec['ranking']))
        ap = exact_ap(rec['ranking'], row['gold'])
        metrics = score_ranking(rec['status'], rec['ranking'], row['gold'])
        require(abs(float(ap) - metrics['MAP@10']) < 1e-12, 'Incorrect AP denominator')
        ap_sum += ap
        top1 += metrics['Top1']
        if rec['cost']:
            costs.append(rec['cost'])
    summary = SWEProtocol().summarize(split, raw)
    require(abs(float(ap_sum / len(rows)) - summary['metrics']['MAP@10']) < 1e-12,
            'Inconsistent split metric')
    times = [c['max']['seconds'] + c['joint']['seconds'] for c in costs]
    summary.update(identity=identity, ap_sum=str(ap_sum), top1_hits=top1, checksums=checksums,
                   cost=dict(successes=len(costs), mean_seconds=mean(times), median_seconds=median(times),
                             total_seconds=sum(times), peak_mib=max(c[v]['peak_mib'] for c in costs
                                                                   for v in ('max', 'joint')),
                             reused_max=identity['arm'] == 'E2'))
    save(folder / 'summary.json', summary)
    return summary
