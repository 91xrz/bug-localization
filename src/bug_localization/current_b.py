"""Registered HyRER B stage for implementation-only localization."""
import hashlib
import json
from pathlib import Path

from .rghr3_plain import rank_plain_clip

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = Path("configs/baselines/current_b.json")


def load_current(root=ROOT):
    """Check the version and its tracked dependencies, without opening an experiment cache."""
    registry = json.loads((root / REGISTRY).read_bytes())
    definition = (root / registry["definition"]).read_bytes()
    if hashlib.sha256(definition).hexdigest() != registry["definition_sha256"]:
        raise ValueError("Changed B baseline definition")
    config = json.loads(definition)
    if (registry["id"] != config["id"] or registry["entrypoint"] != config["entrypoint"]
            or (config["id"], config["method"], config["top_n_files"]) !=
            ("union_plain_clip_v1", "UnionPlainClip", 50)):
        raise ValueError("Unsupported B baseline or entrypoint")
    for path, expected in config["files_sha256"].items():
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed B baseline dependency: {path}")
    return config


def rank_current_b(a, b, report, symbols):
    """Apply the frozen B and AB policy to complete original A and Q0 file rankings.

    Return B, AB and the corresponding priors. Symbols come from the pre-fix
    snapshot. Do not pass truncated lists or reuse an older union's anchors.
    """
    load_current()
    return rank_plain_clip(a, b, report, symbols)
