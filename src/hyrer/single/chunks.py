"""Build one checksummed S3 physical partition per unique eligible file version."""
import argparse
import multiprocessing
import os
from time import time

from hyrer.config import ROOT, read_json
from hyrer.data.snapshot import sha256_file
from hyrer.retrieval.ast_chunking import ASTChunker
from hyrer.retrieval.candidates import test_role
from hyrer.retrieval.chunking import format_chunk_text, format_prefix, span_id
from hyrer.retrieval.embeddings import digest
from hyrer.retrieval.languages import grammar_versions
from .common import CFG, WORK, SPLITS, check, save, receipt, sha
from .inventory import snapshot_root

settings = CFG['retrieval']
STORE = WORK/'chunks'
fingerprint = digest(dict(settings=settings, grammars=grammar_versions(),
                          tokenizer=sha256_file(ROOT/settings['model_path']/'tokenizer.json'),
                          code={name:sha256_file(ROOT/'src/hyrer/retrieval'/f'{name}.py')
                                for name in ('ast_chunking','chunking','languages')}))


def chunk_path(key):
    return STORE/fingerprint/key[:2]/f'{key}.json.gz'


def load_chunks(key):
    row = read_json(chunk_path(key))
    check(row['key']==key and digest(row['chunks'])==row['checksum'], key)
    return row['chunks']


def render(chunk, mode):
    check(mode in CFG['experiment']['prefix_modes'], mode)
    fields = chunk['structure']['clipped_fields']
    index = format_chunk_text(format_prefix(fields,mode),chunk['code'])
    rerank = format_chunk_text(format_prefix(fields,'S3'),chunk['code'])
    return dict(chunk, prefix_mode=mode, index_text=index, rerank_text=rerank)


def build(item):
    key,ref=item
    path=ref['file_path']
    check(not test_role(path) and key==sha((path+'\0'+ref['sha256']).encode()), path)
    dest=chunk_path(key)
    if dest.exists():
        return len(load_chunks(key)),1
    root=(snapshot_root(ref)/'source').resolve(strict=True)
    file=root/path
    check(file.resolve(strict=True).is_relative_to(root) and not file.is_symlink(), file)
    data=file.read_bytes()
    check(sha(data)==ref['sha256'] and len(data)<=settings['max_file_bytes'], file)
    text=data.decode('utf-8',errors='replace' if ref['split']=='ghrb' else 'strict')
    docs,_=_chunker.chunks(path,text,settings['chunk_route'])
    check(docs and ''.join(d['code'] for d in docs)==text, path)
    compact=[]
    for d in docs:
        check(d['chunk_id']==span_id(d['route'],path,d['parent_id'],d['start_byte'],d['end_byte'])
              and d['token_count']<=512 and d['prefix_tokens']<=64, path)
        unit = {k:d[k] for k in ('file_path','route','parent_id','chunk_id','start_byte','end_byte',
                'start_line','end_line','code','language','kind','parse_status','split_reason','body_tokens',
                'structure','prefix_truncated')}
        unit.update(s3_token_count=d['token_count'],s3_prefix_tokens=d['prefix_tokens'])
        check(render(unit,'S3')['index_text']==d['index_text']==d['rerank_text'],path)
        compact.append(unit)
    save(dest,dict(key=key,source_sha256=ref['sha256'],chunks=compact,checksum=digest(compact)))
    return len(docs),0


def main():
    global _chunker
    from transformers import AutoTokenizer
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('split',choices=SPLITS)
    p.add_argument('--workers',type=int,default=14)
    args=p.parse_args()
    started=time()
    files=read_json(WORK/'inventory'/f'files-{args.split}.json.gz')
    os.environ['TOKENIZERS_PARALLELISM']='false'
    tokenizer=AutoTokenizer.from_pretrained(ROOT/settings['model_path'],local_files_only=True,trust_remote_code=False)
    tokenizer.model_max_length=10**9
    _chunker=ASTChunker(tokenizer,settings)
    count=hits=0
    with multiprocessing.get_context('fork').Pool(args.workers) as pool:
        for i,(n,hit) in enumerate(pool.imap_unordered(build,files.items(),chunksize=4),1):
            count+=n
            hits+=hit
            if i%1000==0 or i==len(files):
                print(args.split,i,'/',len(files),'chunks',count,'hits',hits,round(time()-started,1),flush=True)
    save(STORE/f'{args.split}.json',receipt(started,fingerprint=fingerprint,files=digest(files),workers=args.workers,
                                         chunks=count,success=len(files),failed=0,cache_hits=hits))


if __name__=='__main__':
    main()
