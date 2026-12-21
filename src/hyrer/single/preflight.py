"""Before long evaluations, check live retrieval, reranking and memory without labels."""
from contextlib import closing
import gc
from time import time
import torch

from hyrer.config import ROOT
from hyrer.reranking.model import LocalReranker
from hyrer.retrieval.embeddings import LocalEmbedder
from .common import CFG,WORK,save,receipt,reports
from .infer import index_for,measure
from .retrieve import compact_index,candidate
from .supervision import gpu


def main():
    started=time()
    device=gpu()
    # Long validation query for memory, never chosen by relevance or test outcomes.
    rows=reports('validation')
    row=max(rows,key=lambda r:len(r['report']))
    inp=candidate('S3','validation',row)
    catalog,vecs=compact_index('S3','validation',[row])
    with closing(LocalEmbedder(ROOT,CFG['retrieval'])) as enc:
        enc.load_model()
        index=index_for(row,catalog,vecs,enc)
        results=[]
        for name in ('A','0.6B','8B'):
            config=dict(CFG['reranking'],model_path='models/Qwen3-Reranker-'+name)
            rr=None if name=='A' else LocalReranker(ROOT,config)
            pred,durations,mem=measure(inp,row['report'],index,rr,config)
            results.append(dict(model=name,timings=durations,peak=mem,files=len(pred['ranking'])))
            print(results[-1],flush=True)
            del rr
            gc.collect()
            torch.cuda.empty_cache()
    save(WORK/'online-preflight.json',receipt(started,device=device,validation_row=row['dataset_row'],
         results=results,success=len(results),failed=0))


if __name__=='__main__':
    main()
