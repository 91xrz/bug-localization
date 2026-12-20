"""Finalize just the missing LocAgent trajectories from their own audited tool histories."""
import json
import re
from pathlib import Path

from .common import check_query, instance, read, require, sha256_file
from .inference import CONTEXT, ModelFailure

# Restrict syntax, never inject a ranked answer. The last line is the author's finish action.
FORMAT = r'''root ::= "```\n" file ("\n" file){0,4} "\n```\n<function=finish>\n</function>"
file ::= [a-zA-Z0-9_./-]+ ".py"'''
FINALIZE = """
The tool budget is exhausted. Based on this report and the tool results above, finish
file localization now. Return only a single fenced block with up to five exact existing
repository-relative non-test Python file paths, one per line in decreasing importance.
Do not include line numbers or commentary. Then call the finish function."""


def compact(text, limit):
    """Keep entity headers across long tool results as well as the beginning and end."""
    if len(text) <= limit:
        return text
    anchors = '\n'.join(dict.fromkeys(line[:240] for line in text.splitlines()
                                     if line.startswith(('##Searching', 'Found ', 'File: '))))
    return (text[:limit // 2] + '\n[... omitted ...]\n' + anchors[:limit // 3]
            + '\n[... omitted ...]\n' + text[-max(1, limit // 6):])


def final_messages(history, limit, choices=()):
    # System and original task/report are never cropped. Compress each result separately.
    tools = sum(m['role'] == 'user' for m in history[2:])
    result = history[:2].copy()
    for m in history[2:]:
        cap = limit // max(tools, 1) if m['role'] == 'user' else min(limit, 2400)
        result.append(dict(m, content=compact(m['content'], cap)))
    prompt = FINALIZE
    if choices:
        prompt += '\nUse exact paths from the repository, including these observed paths:\n' + '\n'.join(choices)
    return result + [{'role': 'user', 'content': prompt}]


def finalize(history, valid, folder, sample, steps, client, parse):
    """At most two bounded finalizations per invalid trajectory, never share evidence."""
    observed = list(dict.fromkeys(p for m in history[2:] for p in
                                  re.findall(r'[\w./-]+\.py\b', m['content']) if p in valid))
    for attempt in range(2):
        examples = observed[:80] if attempt else []
        grammar = FORMAT
        if attempt:
            # Restrict invalid-path retries to the author's actual path vocabulary.
            paths = sorted(p for p in valid if '/' in p)
            grammar = FORMAT.split('file ::=')[0] + 'file ::= ' + ' | '.join(map(json.dumps, paths))
        for limit in (20000, 10000, 4000, 1000):
            messages = final_messages(history, limit, examples)
            if client.count(messages) + 512 <= CONTEXT:
                break
        else:
            raise ModelFailure('LocAgent full report does not fit after compressing observations')
        try:
            raw = client.generate(folder / f'trajectory_{sample}_{attempt}.json', messages, 512,
                                  seed=42 + 100 * sample + steps + 1000 * attempt, temperature=1.,
                                  top_p=.8, top_k=0, min_p=0, repeat_penalty=1.05,
                                  repeat_last_n=CONTEXT, grammar=grammar)
        except ModelFailure:
            continue
        if raw.strip().endswith('<function=finish>\n</function>'):
            files = parse(raw.split('<function=finish>')[0], valid)
            if files:
                return files
    raise ModelFailure('No valid LocAgent finish after two finalization attempts')


def recover(row, old, run, folder, client, audit, receipt):
    name = instance(row)
    case = run / 'cases' / name
    proof = read(case / 'audit.json', receipt['case_audit_sha256'])
    require(proof['status'] == 'passed' and proof['instance_id'] == name and len(proof['samples']) == 2
            and proof['prediction_status'] == old['status'] == 'failed', 'Wrong LocAgent case receipt')

    def verified(path):
        return read(case / path, proof['artifacts_sha256'][f'cases/{name}/{path}'])

    record = verified('input.json')
    check_query(row, record['problem_statement'])
    require(record['base_commit'] == row['before_fix_sha'] and record['instance_id'] == name,
            'Mismatched LocAgent input')
    source = Path(record['source_path'])
    manifest = read(source.parent / 'snapshot.json', proof['snapshot_manifest_sha256'])
    graph = [p for p in manifest['files'] if p.endswith('.py') and '.git' not in str(Path(p).parent)]
    valid = audit.localization_file_inventory(graph)
    samples, reasons = [], []
    for sample, prior in enumerate(proof['samples']):
        require(prior['sample'] == sample, 'Wrong LocAgent sample order')
        files = prior['parsed_files']
        if not files:
            last = verified(f'sample_{sample:02d}/call_{prior["steps"]:03d}.json')
            reason = last.get('error', 'no valid paths').split(':')[0]
            reasons.append(reason)
            files = finalize(last['payload']['messages'], valid, folder, sample, prior['steps'],
                             client, audit.parse_files)
        require(files and all(p in valid for p in files), 'Invalid LocAgent paths')
        for path in files:
            candidate = source / path
            require(not candidate.is_symlink() and sha256_file(candidate) == manifest['files'][path],
                    'LocAgent source changed')
            candidate.read_text(encoding='utf-8')
        samples.append(files)
    return dict(ranking=audit.fuse_files(samples), trajectories=samples, recovery_reasons=reasons)
