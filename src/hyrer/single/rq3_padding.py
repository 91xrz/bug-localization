"""Reconstruct batch padding when the timed H=5 call differs from the retained H=10 prefix."""
from collections import defaultdict
import multiprocessing

from hyrer.config import ROOT, read_json
from hyrer.reranking.evidence import file_packets
from hyrer.reranking.model import PREFIX, SUFFIX
from hyrer.retrieval.embeddings import digest
from .common import CFG, check, save
from .retrieve import candidate
from .rq3_queue import CACHE
from .rq3_width import ORIGINAL


def start():
    from transformers import AutoTokenizer
    global tokenizer, overhead
    tokenizer = AutoTokenizer.from_pretrained(ROOT/CFG['reranking']['model_path'],local_files_only=True,
                                               trust_remote_code=False,padding_side='left')
    overhead = sum(len(tokenizer.encode(t,add_special_tokens=False)) for t in (PREFIX,SUFFIX))


def lengths(task):
    ref,paths = task
    inp = candidate('S3','test',ref)
    check(digest(inp)==ref['input_sha256'],ref['position'])
    docs = {d['file_path']:d['document'] for d in file_packets(inp['documents'])}
    data = [docs[path] for path in paths]
    texts = [f"<Instruct>: {CFG['reranking']['instruction']}\n<Query>: {inp['query']}\n<Document>: {s}" for s in data]
    ids = tokenizer(texts,add_special_tokens=False,padding=False,truncation=False)['input_ids']
    sizes = [len(seq)+overhead for seq in ids]
    check(max(sizes)<=CFG['reranking']['joint_max_tokens'],ref['position'])
    return dict(position=ref['position'],characters=list(map(len,data)),tokens=sizes)


def reconstruct(records,*,rebuild):
    path = CACHE/'batch-lengths.json.gz'
    spec = read_json(ORIGINAL/'protocol.json')
    check(spec['config']['joint_batch_size']==4 and spec['model_identity']['prompt_prefix']==PREFIX
          and spec['model_identity']['prompt_suffix']==SUFFIX,'Joint batch settings')
    tasks = [(r,[r['pool'][j] for j in r['models'][spec['model']]['order'][:10]]) for r in records]
    context = digest([spec,[(r['input_sha256'],head) for r,head in tasks]])
    if path.exists() and not rebuild:
        cached = read_json(path)
        check(cached['context']==context and digest(cached['rows'])==cached['sha256'],path)
        return cached['rows']
    with multiprocessing.get_context('fork').Pool(3,initializer=start) as workers:
        data = list(workers.imap(lengths,tasks,chunksize=4))
    save(path,dict(context=context,rows=data,sha256=digest(data)))
    return data


def batches(chars,tokens,h):
    order = sorted(range(min(h,len(chars))),key=chars.__getitem__)
    mapping = {}
    for start_at in range(0,len(order),4):
        group = order[start_at:start_at+4]
        width = max(tokens[i] for i in group)
        for ix in group:
            mapping[ix] = (group,len(group),width)
    return mapping


def diagnostics(rows,logits):
    buckets = defaultdict(list)
    details = []
    for r,m in zip(rows,logits,strict=True):
        check(r['position']==m['position'],r['position'])
        chars,tokens = r['characters'],r['tokens']
        old,new = [batches(chars,tokens,h) for h in (10,5)]
        groups = []
        for i,value in enumerate(m['probe_5']):
            if old[i][0]==new[i][0]:
                key = 'same_batch'
            elif old[i][1:]==new[i][1:]:
                key = 'same_shape'
            else:
                key = 'different_shape'
            groups.append(key)
            buckets[key].append(abs(value-m['u'][i]))
        details.append(dict(**r,group=groups))
    stats = []
    for key,items in sorted(buckets.items()):
        stats.append(dict(batch_group=key,files=len(items),changed_files=sum(v>0 for v in items),
                          mean_abs=sum(items)/len(items),max_abs=max(items)))
    return details,stats
