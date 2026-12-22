"""LocAgent's two independent tool trajectories over one pre-fix Java repository."""
from collections import Counter
import re

from .complete_top10 import continue_list
from .locagent_java_tools import CFG, java_protocol
from .recovery.common import digest, require
from .recovery.inference import CONTEXT, ModelFailure
from .recovery.locagent import compact
from .recovery.trees import render, vocabulary


def files_in_observation(content, allowed):
    return list(dict.fromkeys(p for p in re.findall(r'[\w./-]+\.java\b', content) if p in allowed))


def cap_observation(text, limit):
    if len(text) <= limit:
        return text
    # Retain tree and entity anchors as well as the boundaries of a long tool response.
    return compact(text, limit)


def fit(messages, count, budget):
    """Keep the original instruction and report, shorten older evidence only as needed."""
    if count(messages) + budget <= CONTEXT:
        return messages
    for limit in (9000, 4000, 2000, 1000, 500):
        reduced = messages[:2] + [dict(m, content=compact(m['content'], limit)) for m in messages[2:]]
        if count(reduced) + budget <= CONTEXT:
            return reduced
    raise ModelFailure('Complete report exceeds context, even after compacting history')


def seed_params(sample, step):
    return dict(seed=CFG['seed'] + 100 * sample + step, temperature=CFG['temperature'], top_p=CFG['top_p'],
                top_k=0, min_p=0, repeat_penalty=CFG['repeat_penalty'], repeat_last_n=CONTEXT)


def repair(history, sample, steps, tools, ask, count):
    """At most two bounded closures of an otherwise unsuccessful trajectory, using only its own evidence."""
    fence = chr(96) * 3
    grammar = ('root ::= "' + fence + '\\n" (path "\\n"){' + str(CFG['files']) + '} "' +
               fence + '\\n<function=finish>\\n</function>"\n' + vocabulary(tools.docs))
    seen = list(dict.fromkeys(p for text in history[2:] if text['role'] == 'user'
                              for p in files_in_observation(text['content'], tools.docs)))
    for attempt in range(CFG['max_finalizations']):
        prompt = ('Finish now using the report and your own tool results. Rank the ten most likely distinct '
                  'non-test Java files to edit. Give repository-relative paths only, one per line in a fenced '
                  'block, followed by the finish function.')
        if seen:
            prompt += '\nPreviously observed paths:\n' + '\n'.join(seen[:60])
        try:
            messages = fit(history + [dict(role='user', content=prompt)], count, CFG['max_tokens'])
            raw = ask(f's{sample}_repair_{attempt}', messages, CFG['max_tokens'], grammar=grammar,
                      **seed_params(sample, steps + 1000 * (attempt+1)))
            require(raw.strip().endswith('<function=finish>\n</function>'), 'Missing constrained finish')
            selected = tools.files(raw.split('<function=finish>')[0])
            if selected:
                return selected
        except ModelFailure:
            continue
    return []


def trajectory(row, query, sample, tools, audit, ask, count):
    protocol = java_protocol(audit)
    # The upstream template uses the first component of the instance ID as the package name.
    # Use the actual repository name, as Java packages can span several nested modules.
    task = dict(instance_id=row['repository'].split('/')[-1] + '__ghrb', problem_statement=query)
    messages = audit.initial_messages(task, protocol)
    events, parse_errors, first = [], [], []
    reason = 'no_finish'
    for step in range(1, CFG['steps'] + 1):
        if step == CFG['steps']:
            messages.append(dict(role='user', content='The maximum number of interactions has been reached. '
                                 'Return your final ranked locations and call finish now.'))
        try:
            wire = fit(audit.wire_messages(messages, protocol), count, CFG['max_tokens'])
            raw = ask(f's{sample}_step_{step:02d}', wire, CFG['max_tokens'], stop=protocol['stop'],
                      **seed_params(sample, step))
        except ModelFailure as error:
            reason = str(error)
            break
        messages.append(dict(role='assistant', content=raw))
        try:
            kind, call = audit.parse_response(raw, protocol['tools'])
        except (ValueError, TypeError) as error:
            parse_errors.append([step, str(error)])
            messages.append(dict(role='user', content='OBSERVATION:\nInvalid function call: ' + str(error)))
            continue
        if kind == 'finish':
            first = tools.files(call)
            reason = '' if first else 'no_valid_file'
            break
        if kind == 'message':
            messages.append(dict(role='user', content=protocol['reminder']))
            continue
        name, arguments = call['name'], call['arguments']
        event = dict(step=step, name=name, arguments=arguments)
        try:
            full = tools.run(name, arguments)
            event['status'] = 'ok'
        except (ValueError, TypeError, AssertionError) as error:
            # Bad model-supplied arguments are observable. Index, I/O and server errors propagate.
            full = f'Invalid tool arguments: {error}'
            event['status'] = 'error'
        observation = cap_observation(full, CFG['observation_chars'])
        visible = files_in_observation(observation, tools.docs) if event['status'] == 'ok' else []
        event.update(observation_sha256=digest(full), visible_sha256=digest(observation),
                     abbreviated=observation != full, observed=visible)
        events.append(event)
        messages.append(dict(role='tool', name=name, content='OBSERVATION:\n' + observation))
    files = first or repair(audit.wire_messages(messages, protocol), sample, step, tools, ask, count)
    require(len(set(files)) == len(files) and set(files) <= tools.docs.keys(), 'Illegal trajectory file')
    return dict(sample=sample, steps=step, first=first, files=files, failure=reason, tools=events,
                parse_errors=parse_errors)


def localize(row, query, tools, audit, ask, count):
    samples = [trajectory(row, query, n, tools, audit, ask, count) for n in range(CFG['trajectories'])]
    limit = CFG['files']

    def rank(field):
        lists = [s[field] for s in samples]
        if not all(lists):
            return None
        order = tools.fuse(lists)
        require(order == audit.fuse_files(lists), 'Reciprocal-rank fusion changed')
        return order[:limit]

    old, head = rank('first'), rank('files')
    observations = [e['observed'] for sample in samples for e in sample['tools'] if e['status'] == 'ok']
    observed = tools.fuse(observations)
    require(observed == audit.fuse_files(observations), 'Observation path vote mismatch')
    result = dict(samples=samples, original=old, recovered=head, observed=observed[:limit],
                  tool_counts=dict(Counter(e['name'] for s in samples for e in s['tools'])))
    if not head:
        return dict(result, status='failed', continued=None, ranking=None)

    def prompt(subset, selected, n):
        content = (f'Original GitHub problem:\n{query}\n\nFiles seen in your two LocAgent searches:\n'
                   + '\n'.join(observed[:60]) + '\n\nRemaining repository tree by directory:\n' + render(subset)
                   + '\n\nAlready ranked:\n' + '\n'.join(selected)
                   + f'\nChoose the next {n} distinct existing Java files to edit, most likely first. '
                     'Return only the exact paths, one per line in one fenced block.')
        return [dict(role='system', content='You locate Java source files for issue resolution.'),
                dict(role='user', content=content)]

    def extend(label, messages, grammar):
        return ask('extend_' + label, messages, 1024, grammar=grammar, **seed_params(2, len(head)))

    try:
        continued = continue_list(head, list(tools.docs), prompt, extend, count)
    except ModelFailure as error:
        result['extension_error'] = str(error)
        continued = None
    # As in SWE, append evidence in reciprocal-rank order. A final model continuation is
    # consulted only if the original two trajectories and all observed paths still fall short.
    native = list(dict.fromkeys(head + observed + (continued or [])))[:limit]
    return dict(result, status='ok', continued=continued, ranking=native)
