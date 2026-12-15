"""Audit IGSIL file-level outputs and compare with the frozen 500 baselines."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / 'src'), str(Path(__file__).resolve().parent)]
from frozen500 import controls, l0_case, load_selection, outcome, read, validate_order
from bug_localization.batch import aggregate_results, write_json
from bug_localization.bm25 import ranking_metrics

R = PROJECT / 'results'


def compare(run, output, baseline_path=None):
    run, output = Path(run), Path(output)
    selection = load_selection()
    actual = read(run / 'selection.json')
    if selection['selection_sha256'] != actual['selection_sha256'] or selection['samples'] != actual['samples']:
        raise ValueError('IGSIL selection differs from the frozen 500')
    records = read(run / 'samples.json')
    validate_order('IGSIL', records, selection['samples'])
    baseline = read(Path(baseline_path) if baseline_path else
                    R / 'external_comparison/rrl_project500/comparison.json')
    if baseline['selection_sha256'] != selection['selection_sha256']:
        raise ValueError('Comparison baseline selection differs')
    all_counts = Counter(); audited = 0
    for i, record in enumerate(records, 1):
        if record['position'] != i:
            raise ValueError('IGSIL identity mismatch at ' + str(i))
        if record['status'] == 'ok':
            case = read(run / record['result_file'])
            ref = l0_case(i)
            if case['query'] != ref['query_text'] or case['candidate_files'] != ref['candidate_files'] or case['gold_files'] != ref['ground_truth']:
                raise ValueError('IGSIL input/label mismatch at ' + str(i))
            if (not 0 < len(case['ranking']) <= 5 or len(set(case['ranking'])) != len(case['ranking']) or
                    not set(case['ranking']).issubset({x['file_path'] for x in case['candidate_files']})):
                raise ValueError('IGSIL output is not a unique valid Top-5 ranking')
            if ranking_metrics(case['ranking'], case['gold_files'], 10) != record['metrics']:
                raise ValueError('IGSIL metric mismatch at ' + str(i))
            audited += 1
        else:
            all_counts[(record['error_type'], record['error'])] += 1
    summary = aggregate_results(records, 10, 500)
    pairs = {}
    for name, rows in controls().items():
        validate_order(name, rows, selection['samples'])
        counts, common = Counter(), Counter()
        for rec, other in zip(records, rows):
            a = rec['metrics']['average_precision_at_k'] if rec['status'] == 'ok' else 0
            b = other['metrics']['average_precision_at_k'] if other['status'] == 'ok' else 0
            label = outcome(a, b)
            counts[label] += 1
            if rec['status'] == other['status'] == 'ok': common[label] += 1
        pairs['IGSIL vs ' + name] = {'all500_failed_zero': dict(counts), 'both_success': dict(common),
                                    'both_success_count': sum(common.values())}
    output.mkdir(parents=True, exist_ok=False)
    result = {'selection_sha256': selection['selection_sha256'], 'igsil': summary,
              'baseline_500': baseline['cohorts']['all500'], 'paired': pairs,
              'audited_successful_reports': audited,
              'failure_counts': [{'type': k[0], 'error': k[1], 'count': n} for k,n in all_counts.most_common()],
              'limitations': ['Author file-level Top-5 output is not padded to 10',
                              'Qwen 7B Q4_K_M llama.cpp variant; not original vLLM precision',
                              'Shared candidate protocol retains test files unlike author script',
                              '500 samples are a development set, not an independent blind test']}
    write_json(output / 'comparison.json', result)
    print(json.dumps({'IGSIL': summary, 'paired': pairs, 'audited_successful_reports': audited}, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--baseline', type=Path, help='RRL/project comparison.json from compare_external_baselines500.py')
    a = p.parse_args()
    compare(a.run, a.output, a.baseline)
