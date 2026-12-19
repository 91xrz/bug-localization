"""Full-denominator scoring of the frozen 134-report Java transfer cohort."""
import hashlib
import json
from statistics import mean

from hyrer.paths import ROOT
from .protocol import FIELDS, _check_identity, _sample_metrics


def summarize_ghrb(records, root=ROOT):
    selection=json.loads((root/'data/splits/ghrb.json').read_text())
    expected=selection['samples']
    # The historical manifest uses UTF-8 without ASCII escapes for its identity.
    digest=hashlib.sha256(json.dumps(expected,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    if digest!=selection['selection_sha256'] or len(expected)!=134:
        raise ValueError('Changed frozen GHRB selection')
    if not isinstance(records,list) or len(records)!=len(expected):
        raise ValueError('Expected all 134 GHRB reports, including failures')
    by_row={r['dataset_row']:r for r in records}
    if len(by_row)!=134 or set(by_row)!={r['dataset_row'] for r in expected}:
        raise ValueError('Duplicate, missing or unexpected GHRB reports')
    scores=[]
    failed=0
    for ref in expected:
        row=by_row[ref['dataset_row']]
        _check_identity(row,ref)
        if row.get('status') not in ('ok','failed'):
            raise ValueError('Unfinished GHRB report')
        scores.append(_sample_metrics(row,ref))
        failed+=row['status']=='failed'
    return dict(dataset='GHRB',split='external',scope='all',reports=134,successful=134-failed,failed=failed,
                metrics={name:mean(r[name] for r in scores) for name in FIELDS})
