"""Prepare the frozen600/400/1294 Max margin study without model inference."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from bug_localization.max_margin_data import (duplicate_groups, margin_pairs,
                                             stratified_group_split, text_digest)

SOURCE = ROOT / 'results/reranker_capacity/20261202_full2294'
BASE = ROOT / 'results/bounded_c_full_swe/20261202_v1'
DEFAULT_OUTPUT = ROOT / 'results/max_margin_distillation/20261203_v1'
IDENTITY = ('position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha', 'status')


def sha256(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read_checked(path, hashes, expected=None):
    path = Path(path).resolve()
    digest = sha256(path)
    if expected is not None and digest != expected:
        raise ValueError('Source checksum mismatch: ' + str(path))
    previous = hashes.setdefault(str(path), digest)
    if previous != digest:
        raise ValueError('Source changed during preparation: ' + str(path))
    return json.loads(path.read_bytes())


def immutable_save(path, value):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_bytes()) != value:
            raise ValueError('Prepared output already exists with different contents: ' + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def teacher_file_scores(inp, case):
    docs = {r['chunk_id']: r['file_path'] for r in inp['documents']}
    if len(docs) != len(inp['documents']):
        raise ValueError('Duplicate source chunk ID')
    chunks = {r['chunk_id']: r for r in case['chunk_scores']}
    if len(chunks) != len(case['chunk_scores']) or set(chunks) != set(docs):
        raise ValueError('Teacher chunk inventory differs from frozen inputs')
    values = {}
    for key, chunk in chunks.items():
        path, score = docs[key], chunk['score']
        if chunk['file_path'] != path or not math.isfinite(score):
            raise ValueError('Invalid teacher chunk file or score')
        values[path] = max(values.get(path, -math.inf), score)
    if set(values) != set(inp['new_order']):
        raise ValueError('Incomplete teacher file scores')
    return values


def load_rows(hashes):
    from datasets import load_from_disk

    audit = read_checked(SOURCE / 'analysis/independent_audit.json', hashes)
    if audit['status'] != 'passed' or audit['reports'] != 2294:
        raise ValueError('Teacher source is not the audited complete2294')
    protocol = read_checked(SOURCE / 'protocol.json', hashes, audit['protocol_sha256'])
    plan = read_checked(SOURCE / 'plan.json', hashes, protocol['plan_sha256'])
    baseline_audit = read_checked(BASE / 'verification.json', hashes)
    if baseline_audit['status'] != 'passed' or baseline_audit['reports'] != 2294:
        raise ValueError('Original0.6B source is not fully verified')
    read_checked(BASE / 'protocol.json', hashes, baseline_audit['protocol_sha256'])
    small = {r['position']: r for r in read_checked(BASE / 'per_report.json', hashes)}
    dataset_path = ROOT / 'datasets/swe_bench_formatted'
    dataset = load_from_disk(str(dataset_path))['test']
    for path in sorted(dataset_path.rglob('*')):
        if path.is_file():
            hashes[str(path.resolve())] = sha256(path)
    if len(plan) != len(small) or len(plan) != len(dataset) or len(plan) != 2294:
        raise ValueError('Full source cohort length changed')
    rows, zero_margin_hard = [], []
    for entry in plan:
        pos = entry['position']
        inp = read_checked(SOURCE / entry['input_file'], hashes, entry['input_sha256'])
        feat = read_checked(SOURCE / entry['feature_file'], hashes, entry['feature_sha256'])
        casepath = SOURCE / 'arms/4B/cases' / f'{pos:04d}.json'
        relative = str(casepath.relative_to(SOURCE))
        case = read_checked(casepath, hashes, audit['checkpoint_sha256'][relative])
        base = small[pos]
        if any(entry[k] != other[k] for other in (inp, feat, case, base) for k in IDENTITY):
            raise ValueError('Unpaired report identity/status at position ' + str(pos))
        if case['input_sha256'] != entry['input_sha256'] or case['feature_sha256'] != entry['feature_sha256']:
            raise ValueError('Teacher input provenance differs')
        original = dataset[entry['dataset_row']]
        if (original['repo_name'] != entry['repository'] or str(original['issue_id']) != str(entry['issue_id'])
                or original['before_fix_sha'] != entry['before_fix_sha']):
            raise ValueError('Original dataset identity differs')
        gold = original['updated_files']
        if isinstance(gold, str):
            gold = json.loads(gold)
        if set(gold) != set(feat['gold']) or set(base['gold']) != set(feat['gold']):
            raise ValueError('Gold inventory differs')
        paths, base_order = inp['new_order'], base['methods']['Max']['ranking']
        base_final = base['methods']['raw']['ranking']
        if base_order != base['base'] or base['ab_order'] != paths or case['orders']['AB'] != paths:
            raise ValueError('Original Max/AB order differs')
        if set(base_order) != set(paths) or set(base_final) != set(paths):
            raise ValueError('Original0.6B ranking lacks candidates')
        teacher_scores = teacher_file_scores(inp, case)
        ab_rank = {p: i for i, p in enumerate(paths)}
        teacher_order = sorted(paths, key=lambda p: (-teacher_scores[p], ab_rank[p]))
        if teacher_order != case['orders']['Max']:
            raise ValueError('Teacher Max does not reconstruct')
        hard = bool(base_order and base_order[0] not in gold and teacher_order[0] in gold)
        tied_hard = hard and teacher_scores[teacher_order[0]] == teacher_scores[base_order[0]]
        if tied_hard:
            zero_margin_hard.append(pos)
        row = {k: entry[k] for k in IDENTITY}
        row.update(id=f"{entry['repository']}#{entry['issue_id']}@{entry['before_fix_sha']}",
                   hard=hard, gold=feat['gold'], paths=paths, base_order=base_order,
                   base_final_order=base_final, teacher_order=teacher_order,
                   teacher_scores=teacher_scores, prior=feat['prior'],
                   input_file=str((SOURCE / entry['input_file']).resolve()), input_sha256=entry['input_sha256'],
                   body_normalized_sha256=text_digest(original['body']),
                   query_normalized_sha256=text_digest(inp['query']),
                   force_test=inp['status'] != 'ok', exclude_train=tied_hard, pairs=[])
        if set(row['prior']) != set(paths):
            raise ValueError('Incomplete prior inventory')
        rows.append(row)
    if sum(r['hard'] for r in rows) != 398 or [r['position'] for r in rows if r['force_test']] != [1274]:
        raise ValueError('Frozen hard population or upstream failure changed')
    if zero_margin_hard != [487, 2250]:
        raise ValueError('Teacher zero-margin hard cases changed')
    return rows, zero_margin_hard


def prepare(output, seed=20261203, pairs_per_report=12):
    output = Path(output).resolve()
    hashes = {}
    rows, tied_hard = load_rows(hashes)
    groups = duplicate_groups(rows)
    partitions, splitting = stratified_group_split(rows, groups, seed=seed)
    group_records = []
    for j, group in enumerate(groups):
        identities = sorted(rows[i]['id'] for i in group)
        group_id = hashlib.sha256('\n'.join(identities).encode()).hexdigest()
        split = splitting['group_assignment'][j]
        group_records.append({'group_id': group_id, 'split': split,
                              'positions': [rows[i]['position'] for i in group],
                              'ids': identities,
                              'force_test': any(rows[i]['force_test'] for i in group),
                              'exclude_train': any(rows[i]['exclude_train'] for i in group)})
        for i in group:
            rows[i]['group_id'] = group_id
    counts, files = {}, {}
    for split, indices in partitions.items():
        selected = [rows[i] for i in indices]
        for row in selected:
            if split == 'train':
                if row['status'] != 'ok' or row['exclude_train']:
                    raise ValueError('An ineligible report entered training')
                row['pairs'] = margin_pairs(row, count=pairs_per_report, seed=seed)
            # Eligibility flags remain in the manifest and group archive, not the
            # model input. The only scoring text is read from the frozen input file.
        public = [{k: v for k, v in row.items() if k not in ('force_test', 'exclude_train')} for row in selected]
        target = output / 'data' / (split + '.json')
        immutable_save(target, public)
        files[split] = {'path': str(target), 'sha256': sha256(target)}
        counts[split] = {'reports': len(selected), 'hard': sum(r['hard'] for r in selected),
                         'ordinary': sum(not r['hard'] for r in selected),
                         'upstream_failed': sum(r['status'] != 'ok' for r in selected),
                         'pairs': sum(len(r['pairs']) for r in selected),
                         'projects': dict(sorted(Counter(r['repository'] for r in selected).items()))}
    if [(counts[s]['reports'], counts[s]['hard']) for s in ('train', 'validation', 'test')] != [(600, 100), (400, 70), (1294, 228)]:
        raise ValueError('Final split does not match the authorized quotas')
    groups_path, sources_path = output / 'split_groups.json', output / 'source_hashes.json'
    immutable_save(groups_path, {'normalization': 'Unicode NFKC, casefold, collapse whitespace; ignore empty text',
                                'relations': ['repository + issue_id', 'normalized original body', 'normalized inference query'],
                                'groups': group_records})
    immutable_save(sources_path, hashes)
    manifest = {
        'schema_version': 1, 'seed': seed, 'pairs_per_report': pairs_per_report,
        'counts': counts, 'data_files': files, 'source_run': str(SOURCE.resolve()),
        'base_run': str(BASE.resolve()),
        'grouping': {'groups': len(groups), 'duplicate_groups': sum(len(g) > 1 for g in groups),
                     'duplicate_group_reports': sum(len(g) for g in groups if len(g) > 1),
                     'path': str(groups_path), 'sha256': sha256(groups_path)},
        'split_strategy': {k: v for k, v in splitting.items() if k != 'group_assignment'},
        'source_hashes_file': {'path': str(sources_path), 'sha256': sha256(sources_path), 'files': len(hashes)},
        'implementation_sha256': {str(path.resolve()): sha256(path) for path in
                                  [Path(__file__), ROOT / 'src/bug_localization/max_margin_data.py']},
        'hard_definition': 'Frozen original0.6B Max Top1 is not gold, pretrained4B Max Top1 is gold; original AB tie breaks retained.',
        'hard_population': 398, 'zero_margin_hard_positions': tied_hard,
        'zero_margin_policy': 'Keep original hard labels; exclude these reports and duplicate groups from training only; validation/test remain eligible.',
        'failure_policy': 'Original upstream failure1274 and its entire duplicate group stay in test and count as zero at evaluation.',
        'pair_policy': 'Twelve distinct unordered file pairs per training report with equal loss weight. Hard reports include teacher-correct Max leader vs original-student-wrong Max leader, with a strictly positive raw teacher margin. Remaining comparisons cover high ranks, ranks8-12 across the Top10 boundary and a small deterministic broad sample. No gold filtering of other pairs; preserve negative and zero margins.',
        'target_policy': 'Teacher file score is max of cached raw chunk logits; target is teacher_scores[left]-teacher_scores[right], without normalization, clipping, pseudo-probability or label loss.',
        'report_weight_policy': 'All600 reports participate, each contributes its mean pair loss exactly once per epoch; no special hard-report multiplier.',
        'evaluation_policy': 'Validation/test pairs are empty. Full original AB candidate pools and labels are preserved; score all candidates and retain upstream failures in denominators.',
        'historical_scope': 'This is a new project-stratified report split within previously observed SWE2294, not a new blind test or project holdout. It supersedes the earlier333/167 split only for this experiment.',
        'teacher_inference_calls': 0,
    }
    immutable_save(output / 'data_manifest.json', manifest)
    print(json.dumps({'output': str(output), 'counts': counts, 'duplicate_groups': manifest['grouping']['duplicate_groups'],
                      'zero_margin_hard_positions': tied_hard}, ensure_ascii=False, indent=2))
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--seed', type=int, default=20261203)
    parser.add_argument('--pairs-per-report', type=int, default=12)
    args = parser.parse_args()
    prepare(args.output, args.seed, args.pairs_per_report)
