"""Verify the no-graph implementation-only entry point on the 1,000 non-test SWE queries."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rghr3_eval import OUT, ROOT, STATS, tag, verify, checked_rank, check, sha, save, read
from rghr3_data import load, PREP
from bug_localization import rghr3_plain as model


def audit(m):
    x=load(m)
    name=tag(m)+".json"
    check(sha(PREP/name)==x["inputs"]["source"],"Original scores changed")
    raw=read(PREP/name)
    symbols=dict(zip(x["paths"],x["symbols"],strict=True))
    got=model.rank_plain_clip(raw["a"],raw["b"],x["body"],symbols)
    ref=checked_rank(OUT/"rankings/inventory/swe"/name)["methods"]["UnionPlainClip"]
    check(got["B"]==ref["B"] and got["AB"]==ref["AB"],"Control order changed")
    err=max(abs(got["prior"][k]-v) for k,v in ref["prior"].items())
    check(err<1e-12,"Control score changed")
    return err


if __name__=="__main__":
    splits=verify()
    with ProcessPoolExecutor(8) as pool:
        result=dict(api=sha(Path(model.__file__)),splits={})
        for s in ("train","validation"):
            residuals=list(pool.map(audit,splits[s],chunksize=5))
            result["splits"][s]=dict(n=len(residuals),max_abs_prior_error=max(residuals),order_mismatches=0)
    print(result)
    save(STATS/"plain_replay.json",result)
    save(ROOT/"docs/rghr/v3/plain_replay.json",result)
