"""Match parseable calls in the issue to actual, unambiguous B10→B50 witnesses.

This is only syntactic support. Report examples may describe successful or desired behaviour.
"""
import ast
from collections import defaultdict
import io
import re
import tokenize
import warnings

from . import rghr2_literals as lit
from .rghr2_binding import bind, expr

CALL = re.compile(r'(?<![\w.])([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)[ \t]*\(')


def fragment(text):
    """Parse one bounded parenthesized fragment without evaluating any issue text."""
    depth = 0
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type != tokenize.OP:
                continue
            if tok.string == '(':
                depth += 1
            if tok.string == ')':
                depth -= 1
                if depth == 0:
                    row, col = tok.end
                    lines = text.splitlines(keepends=True)
                    candidate = ''.join(lines[:row-1]) + lines[row-1][:col]
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', SyntaxWarning)
                        return ast.parse(candidate, mode='eval').body
    except (ValueError, SyntaxError, tokenize.TokenError, RecursionError, IndexError):
        return None


def calls(report):
    found = defaultdict(list)
    for k,m in enumerate(CALL.finditer(report)):
        if k >= 256:
            break
        prefix = report[max(0, m.start()-10):m.start()]
        if re.search(r'\b(?:def|class)\s+$', prefix):
            continue
        node = fragment(report[m.start():m.start()+4096])
        if not isinstance(node, ast.Call) or any(isinstance(a, ast.Starred) for a in node.args):
            continue
        if any(a.arg is None for a in node.keywords):
            continue
        chain = m.group(1)
        value = dict(chain=chain, args=[expr(a) for a in node.args],
                     keywords=[[a.arg, expr(a.value)] for a in node.keywords], dynamic=False)
        if any(a == '...' for a in value['args'] + [v for _,v in value['keywords']]):
            continue
        key = chain.split('.')[-1]
        if value not in found[key]:
            found[key].append(value)
    return found


def literal_agreement(a,b):
    x,y = (lit.value(lit.expression(s), {}) for s in (a,b))
    return type(x) in (bool, str, int, float, bytes, type(None)) and type(x) is type(y) and x == y


def match(report, rows, definition):
    snippets = calls(report)
    targets = defaultdict(set)
    viable = []
    for index, site in enumerate(rows):
        if site['i'] >= 10:
            continue
        symbol = site['chain'].split('.')[-1]
        if symbol not in snippets:
            continue
        targets[symbol].add((site['j'], site['callee']))
        viable.append((index, site, symbol))
    records = []
    for index, site, symbol in viable:
        if len(targets[symbol]) != 1:
            continue
        target = definition(site['j'], site['callee'])
        for snippet in snippets[symbol]:
            ctor = site['callee'].endswith('.__init__') and symbol != '__init__'
            bound, status = bind(snippet, target['sig'], ctor)
            if status not in ('bound', 'no_explicit'):
                continue
            common = sorted(set(bound) & set(site['params']))
            equal = [p for p in common if literal_agreement(bound[p][1], site['params'][p][1])]
            events = []
            for line, exc, phrase, guards in target['errors']:
                related = sorted({p for _,names,_ in guards for p in names if p in common})
                if not related:
                    continue
                issue = lit.classify(guards, bound)
                static = lit.classify(guards, site['params'])
                events.append(dict(line=line, exc=exc, related=related, issue=issue, static=static))
            records.append(dict(row=index, symbol=symbol, chain=snippet['chain'], args=bound, common=common,
                                equal=equal, events=events))
    return records, sum(map(len, snippets.values())), sum(len(v)>1 for v in targets.values())
