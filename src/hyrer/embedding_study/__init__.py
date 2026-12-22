"""Paired embedding and test-file ablation on the fixed single-route SWE test split."""
from hyrer.config import ROOT

BASE = ROOT / 'artifacts/embedding'
PUBLIC = ROOT / 'results/embedding'
MODELS = ('nomic', 'codex', 'qwen')
PARTS = ('source', 'tests')
