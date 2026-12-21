"""Validate already complete, independent tables while longer comparisons continue."""
import argparse
from time import time

from hyrer.config import read_json
from hyrer.data.snapshot import sha256_file
from .analysis import development, validate_outputs
from .cohort import Cohort
from .common import WORK, check, receipt, reports, save
from .comparisons import rq1
from .components import rq3
from .infer import FREEZE
from .replay import build, REPLAY
from .resources import java_tables
from .status import refresh
from .tables import Book


def run(stage):
    started = time()
    check(not (WORK/'analysis/complete.json').exists(), 'Use the complete analysis after all results are available')
    sources = []
    if stage in ('validation','ghrb'):
        records = build('S3',stage)
        cohort = Cohort(stage,reports(stage),{'S3':records})
        sources.append(REPLAY/'S3'/stage/'complete.json')
        if stage == 'validation':
            development(read_json(FREEZE), cohort)
            print('Verified development-only lock', read_json(FREEZE)['adapter_sha256'])
            return
        book = Book('ghrb','已核验的 Java 子表','正式汇总见最终 RQ4。',root=WORK/'verified')
        java_tables(book, cohort)
        book.finish()
    else:
        check(stage in ('rq1','rq3'),stage)
        records = {'S3':build('S3','test',stage=stage)}
        sources.append(WORK/'verified'/stage/'complete.json')
        if stage == 'rq3':
            for mode in ('S0','S1'):
                records[mode] = build(mode,'test')
                sources.append(REPLAY/mode/'test/complete.json')
        cohort = Cohort('test',reports('test'),records,objectives=stage=='rq3')
        book = (rq1 if stage=='rq1' else rq3)(cohort)
    validate_outputs(book)
    result = {p.name:sha256_file(p) for p in sorted(book.path.iterdir()) if p.is_file()}
    marker = WORK/'analysis'/f'{stage}.json'
    save(marker,receipt(started, group=stage, outputs=result, success=1, failed=0,
                        sources={str(s.relative_to(WORK)):sha256_file(s) for s in sources},
                        lock_sha256=sha256_file(FREEZE), raw_tests=sorted(cohort.bank.used)))
    save(WORK/'verified'/f'{stage}-tables.json',read_json(marker))
    refresh()
    print('Verified', stage, cohort.n, 'reports',len(result),'files',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('validation','ghrb','rq1','rq3'))
    run(p.parse_args().stage)
