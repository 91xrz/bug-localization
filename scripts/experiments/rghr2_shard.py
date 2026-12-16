"""Optional helpers for independent corpus preparation. Process disjoint suffixes in reverse."""
from rghr2_external import *
import os
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('split',choices=EXTERNAL)
    a.add_argument('start',type=int)
    a.add_argument('stop',type=int)
    opts=a.parse_args()
    root=OUT/'external_encoder'/f'{opts.split}_{opts.start}_{opts.stop}'
    model=root/CONFIG['model_path']
    model.parent.mkdir(parents=True,exist_ok=True)
    if not model.exists(): model.symlink_to((ROOT/CONFIG['model_path']).resolve(),target_is_directory=True)
    enc=LocalEmbedder(root,CONFIG|{'gpu_count':1})
    check(enc.fingerprint==QUERY,'Wrong query model')
    cache=RoutingChunkCache(root,enc.tokenizer,CONFIG,CODE)
    rows=manifest(opts.split)
    try:
        for x in range(opts.stop-1,opts.start-1,-1):
            # Leave a gap to the forward worker and never race on the same report.
            if any(not (folder(opts.split,z)/'receipt.json').exists() for z in rows[:max(0,x-4)]):
                m=rows[x]
                print(opts.split,x+1,m['position'],build(opts.split,m,enc,cache),flush=True)
            else:
                break
    finally:
        enc.close()
