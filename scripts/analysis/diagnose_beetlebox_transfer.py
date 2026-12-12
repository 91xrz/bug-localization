"""Explain BeetleBox transfer losses without changing labels, rankings or parameters."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/analysis')]
from audit_bench4bl_coefficients import metrics


def read(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def summarize(rows,metric_key='original_metrics'):
    if not rows:return {'n':0}
    return {'n':len(rows),**{k:float(np.mean([r[metric_key][k] for r in rows])) for k in rows[0][metric_key]}}


def distribution(values):
    return {'n':len(values),'mean':float(np.mean(values)),'median':float(np.median(values)),
            'p90':float(np.quantile(values,.9)),'max':int(max(values))} if values else {'n':0}


def summarize_scope(plan,input_root):
    records=[]
    for row in plan:
        path=input_root/f"{row['position']:04d}.json"
        if sha(path)!=path.with_suffix('.sha256').read_text().strip():raise ValueError('Changed input checkpoint')
        item=read(path);gold=set(row['gold']);candidate={r['file_path'] for r in item.get('a',[])}
        records.append({'gold_count':len(gold),'ok':item['status']=='ok','candidate_count':len(candidate),
            'missing_count':len(gold-candidate),'available_gold_count':len(gold&candidate),
            'truncated':item.get('query_info',{}).get('truncated')})
    successful=[r for r in records if r['ok']]
    return {'n':len(records),'success':len(successful),'gold_count':distribution([r['gold_count'] for r in records]),
        'multi_gold_reports':sum(r['gold_count']>1 for r in records),
        'all_gold_retrievable_successes':sum(r['missing_count']==0 for r in successful),
        'any_gold_retrievable_successes':sum(r['available_gold_count']>0 for r in successful),
        'mean_candidate_recall_all_reports':float(np.mean([r['available_gold_count']/r['gold_count'] for r in records])),
        'candidate_file_count_on_successes':distribution([r['candidate_count'] for r in successful]),
        'query_truncation_recorded':sum(r['truncated'] is not None for r in successful),
        'query_truncated':sum(r['truncated'] is True for r in successful)}


def main(run,out):
    out.mkdir(parents=True,exist_ok=False)
    plan=read(run/'selection.json');p=read(run/'protocol.json');records=read(run/'analysis/per_report.json')
    source_diagnosis=read(run/'coverage_diagnosis_20261128.json');source_rows={r['position']:r for r in source_diagnosis['cases']}
    files=[run/'selection.json',run/'protocol.json',run/'analysis/per_report.json',run/'analysis/summary.json',run/'coverage_diagnosis_20261128.json']
    hashes={str(f):sha(f) for f in files}
    save(out/'protocol.json',{'scope':'Post-hoc attribution and conditional diagnostics only; original500 metrics unchanged',
        'no_model_calls':True,'no_parameter_selection':True,'no_gold_edits':True,'sources_sha256':hashes,'code_sha256':sha(Path(__file__))})
    details=[];parse=defaultdict(Counter);examples={};checks=0
    for row,saved in zip(plan,records):
        if any(row[k]!=saved[k] for k in ('position','repository','before_fix_sha','gold')):raise ValueError('Identity mismatch')
        path=run/'inputs'/f"{row['position']:04d}.json"
        if sha(path)!=path.with_suffix('.sha256').read_text().strip():raise ValueError('Changed checkpoint')
        item=read(path);order=saved['fixed']['ABC_default']['ranking'];gold=set(row['gold'])
        original=metrics(order,gold)
        if any(abs(original[k]-saved['fixed']['ABC_default']['metrics'][k])>1e-12 for k in original):raise ValueError('Original metrics differ')
        checks+=1
        candidate={r['file_path'] for r in item.get('a',[])};available=gold&candidate
        entry={k:row[k] for k in ('position','repository','issue_id','language','partition')}
        entry.update(status=item['status'],gold_count=len(gold),available_gold_count=len(available),
            original_metrics=original,diagnostic_available_label_metrics=metrics(order,available) if available else None,
            truncated=item.get('query_info',{}).get('truncated'),
            original_query_tokens=item.get('query_info',{}).get('original_tokens'),
            candidate_files=len(candidate),missing_gold=sorted(gold-candidate))
        details.append(entry)
        for file,m in item.get('matches',{}).items():
            ext=Path(file).suffix.lower();parse[ext]['file_instances']+=1;parse[ext]['parse_error_instances']+=m['parse_has_error']
            parse[ext]['gold_instances']+=file in gold;parse[ext]['gold_parse_errors']+=bool(file in gold and m['parse_has_error'])
            if ext=='.h' and m['parse_has_error'] and 'header_parse_recovery' not in examples:
                examples['header_parse_recovery']={'position':row['position'],'repository':row['repository'],'file':file,'parsed_language':m['language']}
        if item['status']!='ok':continue
        source=source_rows[row['position']]
        if source['missing_count']==len(gold) and set(source['missing_reasons'])=={'extension_outside_configured_candidates'}:
            for ext in sorted({Path(f).suffix.lower() for f in gold}):
                if ext in ('.xml','.yml','.json','.md','.svelte'):
                    examples.setdefault('excluded_'+ext,{'repository':row['repository'],'issue_id':row['issue_id'],
                        'title':row['body'].splitlines()[0],'gold':sorted(gold),'position':row['position']})
        if original['Top1'] and len(gold)==2 and len(available)==1:
            examples.setdefault('top1_correct_but_missing_label_penalty',{'repository':row['repository'],'issue_id':row['issue_id'],
                'position':row['position'],'gold':sorted(gold),'top1':order[0],'MAP@10':original['MAP@10'],
                'available_label_only_AP_diagnostic':entry['diagnostic_available_label_metrics']['MAP@10']})
        ab=saved['fixed']['AB']['ranking'];base=saved['fixed']['Max_C']['ranking']
        if gold&set(ab) and not gold&set(base[:10]):
            examples.setdefault('head10_excludes_correct_file',{'repository':row['repository'],'issue_id':row['issue_id'],
                'position':row['position'],'title':row['body'].splitlines()[0],
                'gold_with_C_rank':{f:base.index(f)+1 for f in gold if f in base},'top1':order[0]})
    ok=[r for r in details if r['status']=='ok'];any_gold=[r for r in ok if r['available_gold_count']>0]
    all_gold=[r for r in ok if r['available_gold_count']==r['gold_count']]
    conditional={'all500':summarize(details),'any_gold_retrievable_original_denominator':summarize(any_gold),
        'all_gold_retrievable_original_denominator':summarize(all_gold),
        'available_label_only_diagnostic':summarize(any_gold,'diagnostic_available_label_metrics'),
        'all_gold_retrievable_single_label':summarize([r for r in all_gold if r['gold_count']==1]),
        'all_gold_retrievable_multi_label':summarize([r for r in all_gold if r['gold_count']>1])}
    by_language={lang:{'original':summarize([r for r in details if r['language']==lang]),
        'all_gold_retrievable':summarize([r for r in all_gold if r['language']==lang]),
        'any_gold_retrievable':summarize([r for r in any_gold if r['language']==lang])} for lang in sorted({r['language'] for r in details})}
    truncation={'truncated':summarize([r for r in ok if r['truncated'] is True]),
        'not_truncated':summarize([r for r in ok if r['truncated'] is False]),
        'original_query_tokens':distribution([r['original_query_tokens'] for r in ok if r['original_query_tokens'] is not None]),
        'causality':'Descriptive association only; no full-report reranking ablation was performed'}
    # Score availability is measured on both datasets under their own candidate policies.
    hist=ROOT/'results/multidata_coefficients/20261124_v1';hist_plan=read(hist/'selection.json')['SWE']
    comparison={'BeetleBox500':summarize_scope(plan,run/'inputs'),'SWE500':summarize_scope(hist_plan,hist/'SWE/inputs'),
        'scope':'Descriptive historical cohorts; candidate filters differ, not a paired dataset effect estimate'}
    save(out/'conditional_diagnostics.json',conditional);save(out/'language_diagnostics.json',by_language)
    save(out/'truncation.json',truncation);save(out/'structure_parse_diagnostics.json',{k:dict(v) for k,v in parse.items()})
    save(out/'cohort_comparison.json',comparison);save(out/'examples.json',examples);save(out/'per_report.json',details)
    if any(sha(Path(f))!=v for f,v in hashes.items()):raise ValueError('Original results changed')
    save(out/'verification.json',{'status':'passed','original_metrics_recomputed':checks,'original_artifacts_unchanged':True,
        'diagnostic_subsets_not_new_benchmark_results':True,'model_calls':0,'coefficient_changes':0})
    print(json.dumps({'conditional':conditional,'cohorts':comparison,'truncation':truncation,
                     'parse':{k:dict(v) for k,v in parse.items()}},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();main(args.run.resolve(),args.output.resolve())
