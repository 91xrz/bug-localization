"""Load the pinned author's DreamLoc network with a file-version index fix.

The upstream repository does not declare a license. Its code is read from a
separate local checkout, never copied into this project's tracked source tree.
All trainable layers and the author's pairwise hinge loss are retained.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess
import sys
import types

import numpy as np

UPSTREAM_URL = "https://github.com/qibinhang/dream_loc"
UPSTREAM_COMMIT = "bbc4ce99263cc2de0a0208a364b264090dc38517"
UPSTREAM_SHA256 = {
    "src/Model/model.py": "806daf30f5e4ba5c13dfee413bc7604b44621f55bd7b667b3bf071f45898cdcb",
    "src/Model/deep.py": "af1ec07d1472dfbe51595a783ba434b7a840d41c63169fa5eb684979e18a3af7",
    "src/Model/wide.py": "1868afca85a855739c6a650d394fa00d510ade9916350a06411cfbe2bd5dc158",
}
ARRAY_KEYS = (
    "report_embedding", "report_word_embedding", "report_word_idf_embedding",
    "code_embedding", "code_word_embedding", "code_snippet_embedding",
    "code_snippet_len_embedding", "code_len_embedding",
    "matrix_bugidx2path_idx2valid_path_idx", "report_idx2cf", "report_idx2ff",
    "report_idx2fr", "report_idx2sim", "report_idx2cc",
)


def verify_upstream(upstream: Path) -> dict[str, str]:
    """Reject the wrong revision or locally modified network source files."""
    upstream = Path(upstream).resolve()
    result = subprocess.run(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    )
    if result.returncode or result.stdout.strip() != UPSTREAM_COMMIT:
        raise ValueError(f"DreamLoc requires {UPSTREAM_URL} at {UPSTREAM_COMMIT}: {upstream}")
    hashes = {}
    for relative, expected in UPSTREAM_SHA256.items():
        path = upstream / relative
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"DreamLoc upstream SHA256 mismatch: {relative}")
        hashes[relative] = actual
    return hashes


def load_upstream_model(upstream: Path, *, fix_version_index: bool = True):
    """Return the verified upstream DreamLoc class without altering sys.path.

    The default corrects the snippet-count lookup to use the same global file
    version as the code lookup. Disable it only for numerical parity checks.
    """
    upstream = Path(upstream).resolve()
    verify_upstream(upstream)
    name = f"_dreamloc_{UPSTREAM_COMMIT}_{'fixed' if fix_version_index else 'original'}"
    if f"{name}.model" in sys.modules:
        return sys.modules[f"{name}.model"].DreamLoc
    package = types.ModuleType(name)
    package.__path__ = []
    sys.modules[name] = package
    loaded = [name]
    try:
        for stem in ("deep", "wide", "model"):
            path = upstream / f"src/Model/{stem}.py"
            source = path.read_text(encoding="utf-8")
            if stem == "deep" and fix_version_index:
                source = source.replace(
                    "self.code_len_embedding(c_idx)",
                    "self.code_len_embedding(trans_c_idx)",
                )
            if stem == "model":
                source = source.replace("sys.path.append('..')\n", "")
                source = source.replace("from Model.deep import", f"from {name}.deep import")
                source = source.replace("from Model.wide import", f"from {name}.wide import")
            module = types.ModuleType(f"{name}.{stem}")
            module.__file__ = str(path)
            module.__package__ = name
            sys.modules[module.__name__] = module
            loaded.append(module.__name__)
            exec(compile(source, str(path), "exec"), module.__dict__)
            setattr(package, stem, module)
        return package.model.DreamLoc
    except BaseException:
        for module_name in reversed(loaded):
            sys.modules.pop(module_name, None)
        raise


def _validate_arrays(arrays: dict, k: int) -> dict[str, np.ndarray]:
    missing = set(ARRAY_KEYS) - arrays.keys()
    if missing:
        raise ValueError(f"Missing DreamLoc arrays: {sorted(missing)}")
    values = {key: np.asarray(arrays[key]) for key in ARRAY_KEYS}
    for key, value in values.items():
        if value.ndim != 2 or not value.size or not np.isfinite(value).all():
            raise ValueError(f"{key} must be a nonempty finite 2-D array")
    reports = values["report_embedding"].shape[0]
    mapping = values["matrix_bugidx2path_idx2valid_path_idx"]
    if mapping.shape[0] != reports:
        raise ValueError("File-version mapping must have one row per report")
    for key in ("report_idx2cf", "report_idx2ff", "report_idx2fr", "report_idx2sim", "report_idx2cc"):
        if values[key].shape != mapping.shape:
            raise ValueError(f"{key} must match the report/candidate mapping shape")
    for key, bound in (
        ("report_embedding", len(values["report_word_embedding"])),
        ("code_embedding", len(values["code_snippet_embedding"])),
        ("code_snippet_embedding", len(values["code_word_embedding"])),
        ("matrix_bugidx2path_idx2valid_path_idx", len(values["code_embedding"])),
    ):
        array = values[key]
        # The original network stores indexes in float32 frozen embeddings.
        if (array < 0).any() or (array >= bound).any() or (array != np.floor(array)).any() or (array >= 2**24).any():
            raise ValueError(f"{key} contains an invalid or inexact float32 index")
    for key, rows, bound in (
        ("code_snippet_len_embedding", len(values["code_snippet_embedding"]), values["code_snippet_embedding"].shape[1]),
        ("code_len_embedding", len(values["code_embedding"]), values["code_embedding"].shape[1]),
    ):
        array = values[key]
        if array.shape != (rows, 1) or (array < 0).any() or (array > bound).any() or (array != np.floor(array)).any():
            raise ValueError(f"{key} has invalid lengths or shape")
    if values["report_word_idf_embedding"].shape != (len(values["report_word_embedding"]), 1):
        raise ValueError("Report IDF array must have one scalar per report vocabulary token")
    if values["report_word_embedding"].shape[1] != values["code_word_embedding"].shape[1]:
        raise ValueError("Report/code word embedding dimensions must agree")
    if not 1 <= k <= values["code_embedding"].shape[1]:
        raise ValueError("k_max_pool must fit the padded code snippet dimension")
    return values


def build_model(upstream: Path, arrays: dict, config: dict):
    """Build a CPU model from author-named 2-D arrays; callers choose device.

    Config keys: fusion_dense_dim (100), rmm_dense_dim (100), irff_dense_dim
    (20), k_max_pool (3), fix_version_index (True). The upstream ignores its
    with_bias, with_dropout, margin and report_idx2tr constructor arguments;
    these are fixed to their author's default settings here.
    """
    k = int(config.get("k_max_pool", 3))
    arrays = _validate_arrays(arrays, k)
    dimensions = {
        "dream_dim_fusion": int(config.get("fusion_dense_dim", 100)),
        "rmm_dim_dense": int(config.get("rmm_dense_dim", 100)),
        "irff_dim_dense": int(config.get("irff_dense_dim", 20)),
    }
    if dimensions["dream_dim_fusion"] < 2 or dimensions["rmm_dim_dense"] < 2 or dimensions["irff_dim_dense"] < 1:
        raise ValueError("DreamLoc hidden dimensions must be positive (fusion and RMM at least 2)")
    model_type = load_upstream_model(upstream, fix_version_index=config.get("fix_version_index", True))
    return model_type(
        **dimensions, **arrays, k_max_pool=k, report_idx2tr=None,
        with_bias=False, with_dropout=False, margin=1,
    )
