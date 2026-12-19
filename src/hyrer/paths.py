"""Repository paths used by entry points and baseline source fingerprints."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def module_file(name):
    filename = Path(name).name
    candidates = [ROOT/'src/hyrer'/package/filename for package in
                  ('','retrieval','hypothesis','reranking','training','evaluation','data','baselines')]
    matches = [path for path in candidates if path.is_file()]
    if len(matches) != 1:
        raise ValueError('Expected one implementation file: '+filename)
    return matches[0]
