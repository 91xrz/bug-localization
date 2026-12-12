"""Freeze the complete local Bench4BL evaluation set for external replicas."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from bug_localization.batch import write_json
from bug_localization.embeddings import digest
from bug_localization.snapshot import sha256_file


def entry(index, row, position):
    return {
        'position': position, 'dataset_row': index, 'repository': row['repo_name'],
        'issue_id': row['issue_id'], 'before_fix_sha': row['before_fix_sha'],
        'query_sha256': hashlib.sha256(json.dumps(
            {key: row.get(key) for key in ('title', 'body')}, sort_keys=True).encode()).hexdigest(),
        'labels_sha256': hashlib.sha256(str(row['updated_files']).encode()).hexdigest(),
    }


def save_frozen(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError('Refusing to replace frozen file: ' + str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, value)


def prepare(output):
    from datasets import load_from_disk
    dataset = ROOT / 'datasets/bench4bl_formatted'
    rows = load_from_disk(str(dataset))['test']
    if len(rows) != 9459:
        raise ValueError('Expected the frozen 9,459-report local Bench4BL version')
    samples, provenance, seen = [], [], set()
    for index, row in enumerate(rows):
        key = row['repo_name'], row['issue_id']
        if key in seen:
            raise ValueError('Duplicate repository/report identity: ' + str(key))
        seen.add(key)
        if row.get('snapshot_protocol') != 'bench4bl_author_release_groups_v1':
            raise ValueError('Unexpected snapshot protocol')
        samples.append(entry(index, row, index + 1))
        provenance.append({key: row.get(key) for key in (
            'repo_name', 'issue_id', 'before_fix_sha', 'source_revision',
            'source_revision_role', 'snapshot_protocol', 'release_tag', 'release_version',
            'unresolved_gold_count')})
    metadata = sha256_file(dataset / 'test/dataset_info.json')
    selection = {
        'dataset_metadata_sha256': metadata, 'selection_sha256': digest(samples),
        'selection_rule': 'All 9459 local Bench4BL reports in dataset order; no label/outcome filtering',
        'samples': samples,
    }
    save_frozen(output / 'selection.json', selection)
    save_frozen(output / 'source_revisions.json', provenance)
    counts = Counter(row['repository'] for row in samples)
    if len(counts) != 46:
        raise ValueError('Expected all 46 converted projects')
    # Fixed small projects, chosen before model calls, exercise Java tool paths.
    smoke_repositories = ('Bench4BL/Commons_CSV', 'Bench4BL/Commons_CODEC', 'Bench4BL/Spring_AMQP')
    smoke = []
    for repo in smoke_repositories:
        item = next(item for item in samples if item['repository'] == repo)
        smoke.append({**item, 'position': len(smoke) + 1})
    save_frozen(output / 'smoke_selection.json', {
        'dataset_metadata_sha256': metadata, 'selection_sha256': digest(smoke),
        'selection_rule': 'First dataset row in each prespecified CSV, CODEC and AMQP project; implementation smoke only',
        'samples': smoke,
    })
    protocol = {
        'dataset': 'bench4bl_formatted', 'split': 'test', 'reports': len(samples),
        'projects': len(counts), 'project_counts': dict(sorted(counts.items())),
        'source_snapshots': len({(item['repository'], item['before_fix_sha']) for item in samples}),
        'selection_sha256': selection['selection_sha256'],
        'methods': ['RRL local 7B adaptation', 'IGSIL/CoSIL local 7B file-level Java adaptation',
                    'BLAgent local 8B BF16 Java tool adaptation'],
        'deferred': ['Our A+B+C with Reranker-0.6B/4B/8B, pending C/distillation changes'],
        'excluded': ['BLAZE', 'Our additional generative multi-file/head reranker', 'GenLoc pilot-only variant'],
        'query': 'Original report title and body only',
        'source_policy': 'Author release-group revisions; before_fix_sha is a compatibility field, not per-bug pre-fix',
        'labels': 'All converted labels retained, including unresolved markers; no easy-case filtering',
        'failure_policy': 'Method budget/format failures count zero; infrastructure/integrity faults stop, leaving pending',
        'comparison_policy': 'Same reports/source/candidate policy; native ranking length retained; report @5 and @10, no invented tail',
        'parameter_policy': 'Historical method model and budgets frozen; only documented Java/dataset/runtime adaptation',
        'full_results_are_not_blind': 'Prior 783-report coefficient study overlaps this full set',
        'data_sha256': {str(path.relative_to(ROOT)): sha256_file(path) for path in (
            dataset / 'test/dataset_info.json', dataset / 'conversion_report.json',
            dataset / 'bench4bl_sources.json', ROOT / 'configs/retrieval/bench4bl/bm25.json')},
    }
    save_frozen(output / 'protocol.json', protocol)
    print(json.dumps({'output': str(output), 'reports': len(samples), 'projects': len(counts),
                      'snapshots': protocol['source_snapshots'], 'smoke': smoke}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/bench4bl_external/20261203_v1')
    prepare(parser.parse_args().output.resolve())
