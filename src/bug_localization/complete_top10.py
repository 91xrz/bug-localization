"""Continue short nonempty lists with the original model, without any fallback retriever."""
from . import external_top10 as top
from .recovery.common import ROOT, RUNS, read, require
from .recovery.inference import ModelFailure
from .recovery.trees import pages, render, vocabulary


def retrieval_paths(dataset, row):
    # Only the pre-existing, label-free retrieval traces enter the decision to continue.
    job = dataset + '-agentless'
    key = f'{row["position"]:04d}'
    retry = ROOT / '.runtime/baseline-recovery-v1' / job / 'cases' / key / 'prediction.json'
    if retry.exists():
        pred = read(retry)
        require(pred['report'] == row and pred['status'] == 'ok', 'Wrong saved retrieval')
        return pred['retrieval_ranking']
    return read(ROOT / 'results' / RUNS[job] / 'cases' / key / 'retrieval.json')['ranking']


def continue_list(head, paths, prompt, ask, count):
    """Every turn removes all previous nominations, so even total repetition makes progress."""
    rank = list(head)
    require(0 < len(set(rank)) == len(rank) <= top.K and set(rank) <= set(paths), 'Invalid prefix')
    while len(rank) < min(top.K, len(paths)):
        remaining = [p for p in paths if p not in rank]
        missing = min(top.K - len(rank), len(remaining))

        def messages(subset):
            return prompt(subset, rank, min(missing, len(subset)))

        def select(label, subset):
            size = min(missing, len(subset))
            rule = ('root ::= "```\\n" (path "\\n"){' + str(size) + '} "```"\n' + vocabulary(subset))
            raw = ask(f'next_{len(rank):02d}_{label}', messages(subset), rule)
            lines = raw.strip().splitlines()
            require(len(lines) == size + 2 and lines[0] == lines[-1] == '```'
                    and set(lines[1:-1]) <= set(subset), 'Illegal path on continuation')
            return list(dict.fromkeys(lines[1:-1]))

        parts = pages(remaining, messages, count, reserve=top.BUDGET)
        if len(parts) > top.CFG['max_pages']:
            raise ModelFailure('Continuation exceeds page budget')
        if len(parts) > 1:
            remaining = [p for i, part in enumerate(parts) for p in select(f'page_{i:02d}', part)]
        rank.extend(select('files', remaining))
    return rank


def localize(folder, checksums, method, dataset, row, ask, count):
    key = f'{dataset}/{row["position"]:04d}'
    prior = read(folder / key / 'prediction.json', checksums[key])
    require(prior['method'] == method and prior['report'] == row, 'Incorrect initial result')
    if prior['status'] == 'failed':
        raise ModelFailure('Initial localization failed')
    head = (top.agentless_vote(prior['initial'], retrieval_paths(dataset, row))
            if method == 'agentless' else prior['ranking'])
    result = dict(head=head, ranking=head)
    if len(head) == top.K:
        return result
    query, paths, imports, fingerprint = top.inputs(dataset, row)
    require(fingerprint == prior['candidates_sha256'], 'Different source inventory')
    relation = ''
    if method == 'cosil':
        relation = '\nImport relations of initial files:\n' + ''.join(
            f'file: {p}\n {imports(p)}\n' for p in prior['initial'])

    def prompt(subset, selected, n):
        content = (f'GitHub problem description:\n{query}\n\nRemaining repository files '
                   f'(directory followed by file names):\n{render(subset)}\n{relation}\n'
                   'Already ranked in order:\n' + '\n'.join(selected)
                   + f'\nContinue this file localization ranking. Choose the next {n} distinct, most likely '
                   'files to edit from the remaining files. Do not repeat earlier choices. '
                   'Return only the exact repository-relative paths, most relevant first, one per line '
                   'in a single fenced block.')
        return [dict(role='system', content='You locate files for software bug reports.'),
                dict(role='user', content=content)]

    result['ranking'] = continue_list(head, paths, prompt, ask, count)
    return result
