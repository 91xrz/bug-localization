"""Check stored prefix texts independently of the index renderer and compare the selected evidence."""
from collections import Counter
from itertools import pairwise
from statistics import fmean

from hyrer.config import read_json
from hyrer.data.snapshot import sha256_file
from hyrer.retrieval.chunking import PREFIX_MODES, span_id
from hyrer.retrieval.embeddings import digest
from .chunks import fingerprint
from .common import WORK, check, reports
from .components import overlap
from .public import csv_rows
from .retrieve import DEST, identity, paths


def expected(doc):
    """Build literal strings, including the two newlines before the unmodified body."""
    fields = doc['structure']['clipped_fields']
    body = doc['code']
    path = 'Path: ' + fields['path']
    cls = path + '\nClass: ' + fields['class']
    sig = cls + '\nSignature: ' + fields['signature']
    return {'S0': body if body.strip() else '<empty>', 'S1': path+'\n\n'+body,
            'S2': cls+'\n\n'+body, 'S3': sig+'\n\n'+body}


def validate(doc, mode):
    texts = expected(doc)
    cid = doc['chunk_id']
    check(doc['prefix_mode'] == mode and doc['index_text'] == texts[mode]
          and doc['rerank_text'] == texts['S3'], (mode, cid, 'prefix mismatch'))
    check(span_id(doc['route'], doc['file_path'], doc['parent_id'], doc['start_byte'],
                  doc['end_byte']) == cid and doc['s3_token_count'] <= 512, cid)


def matrices(modes=PREFIX_MODES):
    """Read only key manifests. S3 also contains train/dev versions, so test is a subset."""
    from .chunks import load_chunks
    from .common import sha
    from .vectors import read_shards
    keys = {m:set(read_shards(m, 'test', arrays=False)[0]) for m in modes}
    versions = sorted({v for r in reports('test') for v in r['files'].values()})
    used = {m:set() for m in modes}
    count = 0
    for version in versions:
        for doc in load_chunks(version):
            texts = expected(doc)
            for m in modes:
                used[m].add(sha(texts[m].encode()))
            count += 1
    for m in modes:
        check(used[m] <= keys[m] if m == 'S3' else used[m] == keys[m], (m, 'index keys'))
        print(m, 'file versions', len(versions), 'physical chunks', count,
              'unique test texts', len(used[m]), 'verified', flush=True)


def inspect_inputs(refs, inputs, modes=PREFIX_MODES):
    published = {r['mode']:r['cohort_sha256'] for r in csv_rows('audit/retrieval.csv')
                 if r['split'] == 'test'}
    counts = {m:Counter() for m in modes}
    proofs, runs, audits = {}, {}, {}
    for mode in modes:
        path = DEST/mode/'test/complete.json'
        cohort = read_json(path)
        audit = read_json(WORK/'audit'/f'{mode}-test.json')
        checksum = sha256_file(path)
        if mode != 'S2':
            check(published[mode] == checksum, path)
        check(audit['cohort_sha256'] == checksum and len(cohort['rows']) == audit['success'] == len(refs)
              and not audit['failed'] and audit['max_abs_cosine_error'] < 1e-12, path)
        proofs[mode], audits[mode], runs[mode] = cohort['rows'], audit, checksum
    changes = {pair:[] for pair in pairwise(modes)}
    for i, ref in enumerate(refs):
        pos = ref['position']
        shared, query, pools = {}, set(), {}
        for mode in modes:
            path = paths(mode, 'test', ref['dataset_row'])[1]
            proof = proofs[mode][i]
            record = read_json(path)
            inp = record['input']
            check(record['partition'] == fingerprint and record['identity'] == identity(ref)
                  and record['mode'] == mode and record['split'] == 'test'
                  and proof['row'] == ref['dataset_row'] and sha256_file(path) == proof['candidate']
                  and proof['input'] == digest(inp) == record['input_sha256'] == inputs[pos, mode], path)
            query.add(inp['query'])
            files = inp['paths']
            ids = set()
            for doc in inp['documents']:
                validate(doc, mode)
                cid = doc['chunk_id']
                # For the same physical span *within this snapshot* all four inputs must
                # have byte-identical reranker text, even if their retrieval order differs.
                check(cid not in ids and shared.setdefault(cid, doc['rerank_text']) == doc['rerank_text'], cid)
                ids.add(cid)
                counts[mode].update(with_class=int(bool(doc['structure']['classes'])),
                                    with_signature=int(bool(doc['structure']['signatures'])),
                                    clipped=int(doc['prefix_truncated']))
            check(len(ids) == proof['chunks'] and len(files) == proof['files'] == min(50,len(ref['files'])), pos)
            counts[mode].update(candidates=len(files), evidence=len(ids))
            pools[mode] = files, ids
        check(len(query) == 1, (pos, 'query changed across indices'))
        for old, new in changes:
            a, b = pools[old], pools[new]
            changes[old,new].append((overlap(a[0], b[0]), overlap(a[0][:10], b[0][:10]),
                                     overlap(a[1], b[1]), int(a[0][:1] == b[0][:1])))
        if (i+1) % 300 == 0:
            print('Checked stored retrieval and S3 reranker texts', i+1, flush=True)
    profiles = []
    for mode in modes:
        a = audits[mode]
        check(all(a['counts'][k] == counts[mode][k] for k in ('candidates','evidence')), mode)
        profiles.append(dict(mode=mode, n=len(refs), versions=a['versions'], **a['counts'],
                             **{k:counts[mode][k] for k in ('with_class','with_signature','clipped')},
                             max_abs_error=a['max_abs_cosine_error'], partition=fingerprint,
                             cohort_sha256=runs[mode]))
    names = ('pool_overlap','head_overlap','evidence_overlap','same_top1')
    overlaps = [dict(mode=new, reference=old, n=len(refs),
                     **dict(zip(names, map(fmean,zip(*v, strict=True)), strict=True)))
                for (old,new),v in changes.items()]
    return profiles, overlaps


if __name__ == '__main__':
    matrices()
