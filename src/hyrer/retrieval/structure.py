"""The frozen declaration matcher and candidate score normalization."""
import builtins
from collections import Counter
import keyword
import math
import re
WORD = re.compile(r'[A-Za-z_][A-Za-z_0-9]*')
DEFINITION = re.compile(r'^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z_0-9]*)\b', re.M)
IGNORE = set(keyword.kwlist) | set(dir(builtins)) | {'self', 'cls', 'args', 'kwargs', 'init', 'main'}


def definitions(text):
    """Lightweight declaration scanner, not an execution or full Python parser."""
    return {s for s in DEFINITION.findall(text) if len(s) >= 3 and s not in IGNORE
            and not (s.startswith('__') and s.endswith('__'))}

def clean_report(text):
    text = re.sub(r'<!--[\s\S]*?-->', ' ', text)
    return re.sub(r'https?://[^\s<>]+', ' ', text)

def anchors(report, symbols):
    """File scores in [0,1], plus auditable matches. Inputs contain no labels."""
    report = clean_report(report)
    words = {w for w in WORD.findall(report) if len(w) >= 3 and w not in IGNORE}
    df = Counter(w for ss in symbols.values() for w in ss if w in words)
    weights = {w: math.log((len(symbols) + 1) / (n + 1)) for w, n in df.items()}
    total = sum(weights.values())
    out, matches = {}, {}
    for path, ss in symbols.items():
        matched = sorted(ss & weights.keys())
        value = sum(weights[w] for w in matched) / total if total else 0.
        module = path[:-3].replace('/', '.') if path.endswith('.py') else path
        if module.endswith('.__init__'):
            module = module[:-9]
        # Require a multi-component module; bare common words are not paths.
        explicit = path in report or ('.' in module and re.search(
            r'(?<![\w.])' + re.escape(module) + r'(?![\w])', report) is not None)
        out[path] = 1. if explicit else value
        matches[path] = {'identifiers': matched, 'explicit_path_or_module': explicit}
    return out, matches

def normalize(rows):
    high = rows[0]['score']
    low = rows[min(49, len(rows)-1)]['score']
    if high <= low:
        return {r['file_path']: 0. for r in rows}
    return {r['file_path']: max(0., min(1., (r['score']-low)/(high-low))) for r in rows}
