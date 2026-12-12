"""Pinned Agentless v1.5 file localization, without model or evaluation inputs.

The author prompts, Python parser, directory renderer and simple-document builder
are loaded directly from hash-checked source.  LlamaIndex performs the author's
512-token, zero-overlap, metadata-aware sentence splitting.  Deliberate local
adaptations are repository-relative paths in deterministic order, the shared
candidate pool (including tests), and stable deduplication of predicted paths.
No label, patch, repaired source or evaluation object is accepted by these APIs.
"""
from __future__ import annotations

import ast
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace


REVISION = "5ce5888b9f149beaace393957a55ea8ee46c9f71"
AUTHOR_HASHES = {
    "agentless/fl/FL.py": "5e105482389fef03689e3af42b2f6969525d56460c65c5722a84c39196f6f5fa",
    "agentless/fl/Index.py": "b73702452d376bf34e9a1769ac91afaec099dcbf1b3f50df427d7a704528958d",
    "agentless/fl/combine.py": "9b149c10b66acd7540670f66a6ecb3cef1b0a5f1cd1783b943196e22403d2120",
    "agentless/fl/retrieve.py": "e1b035f97c0349ce5a9806f45dc18a24c61d5446c3f586132ae0810c8c793097",
    "agentless/util/preprocess_data.py": "2dc278cde8773c81a417deed842af677559f58238f7355cb862f0e1e86498bbb",
    "agentless/util/api_requests.py": "aeb71fc285b2225cbe662513dfd370303d870f7f308c38095c32edf721cdecc7",
    "get_repo_structure/get_repo_structure.py": "5b3262ebf541d9a19228f11b18d4c9f2f73c6ffafb8ee17dd85f3f95407ea26d",
    "requirements.txt": "5f0dc36f364334c0724fdae64954be531104d96038327230f970436bd8469170",
}
DEFAULT_CHECKOUT = Path(__file__).resolve().parents[2] / ".runtime/external-baselines/agentless-code"
CHUNK_SIZE = 512
CHUNK_OVERLAP = 0
RETRIEVAL_DEPTH = 100
COMBINE_TOP_N = 3


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_path(path):
    return (isinstance(path, str) and bool(path) and path == path.strip()
            and not any(ord(c) < 32 for c in path) and "\\" not in path
            and ":" not in path and not path.startswith("/")
            and all(part not in ("", ".", "..") for part in path.split("/")))


def _function_namespace(tree, names, namespace):
    """Compile only named, hash-verified CPU functions, never upstream imports."""
    found = [node for node in tree.body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in found} != set(names):
        raise ValueError("Pinned author function set differs")
    module = ast.Module(body=found, type_ignores=[])
    exec(compile(module, "<pinned-agentless-cpu-functions>", "exec"), namespace)
    return namespace


class AuthorCode:
    """Validate frozen source and extract CPU definitions without model imports."""

    def __init__(self, checkout=DEFAULT_CHECKOUT):
        self.checkout = Path(checkout).resolve()
        actual = subprocess.check_output(
            ["git", "-C", str(self.checkout), "rev-parse", "HEAD"], text=True
        ).strip()
        if actual != REVISION:
            raise ValueError("Unexpected Agentless author revision")
        self._trees = {}
        hashes = {}
        for name, expected in AUTHOR_HASHES.items():
            path = self.checkout / name
            if not path.resolve().is_relative_to(self.checkout):
                raise ValueError("Agentless source escapes checkout")
            data = path.read_bytes()
            hashes[name] = _sha(data)
            if hashes[name] != expected:
                raise ValueError("Modified Agentless author source: " + name)
            if name.endswith(".py"):
                self._trees[name] = ast.parse(data.decode("utf-8"))
        self.provenance = {"commit": actual, "checkout": str(self.checkout),
                           "source_sha256": hashes}
        fl = next(node for node in self._trees["agentless/fl/FL.py"].body
                  if isinstance(node, ast.ClassDef) and node.name == "LLMFL")
        values = {target.id: ast.literal_eval(node.value)
                  for node in fl.body if isinstance(node, ast.Assign)
                  for target in node.targets if isinstance(target, ast.Name)
                  and target.id in ("obtain_relevant_files_prompt", "obtain_irrelevant_files_prompt")}
        self.file_prompt = values["obtain_relevant_files_prompt"]
        self.irrelevant_prompt = values["obtain_irrelevant_files_prompt"]
        api = self._trees["agentless/util/api_requests.py"]
        create = next(node for node in api.body if isinstance(node, ast.FunctionDef)
                      and node.name == "create_chatgpt_config")
        defaults = dict(zip([a.arg for a in create.args.args][-len(create.args.defaults):],
                            create.args.defaults))
        self.system_prompt = ast.literal_eval(defaults["system_message"])
        parser = _function_namespace(
            self._trees["get_repo_structure/get_repo_structure.py"],
            ["parse_python_file"], {"ast": ast})
        self.parse_python_file = parser["parse_python_file"]
        preprocessing = _function_namespace(
            self._trees["agentless/util/preprocess_data.py"],
            ["show_project_structure", "correct_file_paths"], {})
        self.show_project_structure = preprocessing["show_project_structure"]
        self.correct_file_paths = preprocessing["correct_file_paths"]

    def document_builder(self, chunk_size=CHUNK_SIZE):
        """Use author document and metadata functions with isolated settings."""
        import tiktoken
        from llama_index.core import Document
        from llama_index.core.schema import MetadataMode

        api = _function_namespace(self._trees["agentless/util/api_requests.py"],
                                  ["num_tokens_from_messages"], {"tiktoken": tiktoken})
        namespace = {"Document": Document, "MetadataMode": MetadataMode,
                     "Settings": SimpleNamespace(chunk_size=chunk_size),
                     "num_tokens_from_messages": api["num_tokens_from_messages"]}
        loaded = _function_namespace(self._trees["agentless/fl/Index.py"],
                                     ["construct_file_meta_data", "check_meta_data",
                                      "build_file_documents_simple"], namespace)
        return loaded["build_file_documents_simple"]


def _validated_documents(documents):
    result, seen = [], set()
    for document in documents:
        path, content = document.get("file_path"), document.get("content")
        if not _safe_path(path) or not path.endswith(".py") or path in seen:
            raise ValueError("Invalid or duplicate Agentless candidate path")
        if not isinstance(content, str):
            raise ValueError("Agentless source content must be text")
        seen.add(path)
        # Retain only source-side fields; annotations in caller objects never
        # enter prompts, parsing, retrieval or author metadata.
        result.append({"file_path": path, "content": content})
    return sorted(result, key=lambda d: d["file_path"])


def build_structure(documents, *, author=None):
    """Author-shaped parsed tree from exact shared-candidate source contents."""
    author = author or AuthorCode()
    structure = {}
    for document in _validated_documents(documents):
        classes, functions, lines = author.parse_python_file(None, document["content"])
        parts = document["file_path"].split("/")
        parent = structure
        for part in parts[:-1]:
            parent = parent.setdefault(part, {})
        parent[parts[-1]] = {"classes": classes, "functions": functions, "text": lines}
    return structure


def make_messages(report, structure, *, author=None, stage="files"):
    """Exact author's one-shot prompts; no path examples or schema additions."""
    if not isinstance(report, str) or not report.strip():
        raise ValueError("Agentless report must contain text")
    author = author or AuthorCode()
    if stage not in ("files", "irrelevant"):
        raise ValueError("Unknown Agentless generation stage")
    template = author.file_prompt if stage == "files" else author.irrelevant_prompt
    message = template.format(problem_statement=report,
                              structure=author.show_project_structure(structure).strip()).strip()
    return [{"role": "system", "content": author.system_prompt},
            {"role": "user", "content": message}]


def _candidate_paths(candidate_paths):
    paths = list(candidate_paths)
    if len(paths) != len(set(paths)) or any(not _safe_path(path) for path in paths):
        raise ValueError("Invalid or duplicate candidate paths")
    return paths


def parse_file_response(text, candidate_paths):
    """Author's exact-line matching, with stable deduplication for evaluation."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty Agentless file prediction response")
    candidates = set(_candidate_paths(candidate_paths))
    lines = text.strip().split("\n")
    found, duplicates, invalid = [], [], []
    for line in lines:
        if line in candidates:
            if line in found:
                duplicates.append(line)
            else:
                found.append(line)
        elif line and not line.startswith("```"):
            invalid.append(line)
    return found, {"raw_lines": lines, "duplicate_paths": duplicates,
                   "invalid_lines": invalid, "valid_files": len(found),
                   "policy": "author_exact_lines_then_stable_deduplication"}


def filter_irrelevant_response(text, candidate_paths):
    """Apply the author's literal prefix rule, including explicit .py outputs."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty Agentless irrelevant-folder response")
    candidates = _candidate_paths(candidate_paths)
    lines = text.strip().split("\n")
    prefixes = list(dict.fromkeys(line for line in lines
                                 if line.endswith("/") or line.endswith(".py")))
    removed = [path for path in candidates if any(path.startswith(p) for p in prefixes)]
    removed_set = set(removed)
    retained = [path for path in candidates if path not in removed_set]
    return retained, {"raw_lines": lines, "accepted_prefixes": prefixes,
                      "unmatched_prefixes": [prefix for prefix in prefixes
                                             if not any(p.startswith(prefix) for p in candidates)],
                      "removed_files": removed, "retained_files": retained,
                      "policy": "author_literal_suffix_filter_then_startswith"}


def combine_rankings(model_files, retrieval_files, top_n=COMBINE_TOP_N):
    """Author Counter merge: shared hits first; ties preserve first insertion."""
    if type(top_n) is not int or top_n < 1:
        raise ValueError("top_n must be a positive integer")
    routes = []
    for files in (model_files, retrieval_files):
        if any(not _safe_path(path) for path in files):
            raise ValueError("Invalid file in Agentless ranking")
        routes.append(list(dict.fromkeys(files))[:top_n])
    counts = Counter(routes[0] + routes[1])
    return [path for path, _ in counts.most_common()]


def build_chunks(documents, *, author=None, chunk_size=CHUNK_SIZE,
                 chunk_overlap=CHUNK_OVERLAP):
    """Author simple Documents through LlamaIndex's metadata-aware splitter.

    Invalid Python retains the author's empty parsed-source representation.
    Class/method parser quirks and metadata suppression are preserved.  Caller
    can supply only files retained by the issue-specific irrelevant filter.
    """
    if chunk_size != CHUNK_SIZE or chunk_overlap != CHUNK_OVERLAP:
        raise ValueError("Frozen Agentless protocol requires 512 tokens and zero overlap")
    import tiktoken
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.core.schema import MetadataMode

    author = author or AuthorCode()
    builder = author.document_builder(chunk_size)
    encoding = tiktoken.get_encoding("cl100k_base")
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap,
                                tokenizer=encoding.encode)
    chunks = []
    for source in _validated_documents(documents):
        path = source["file_path"]
        classes, functions, lines = author.parse_python_file(None, source["content"])
        parse_ok = isinstance(lines, list)
        # Author create_structure stores splitlines(); retrieve joins them and
        # parses again.  In particular final newlines are not retained.
        code = "\n".join(lines)
        classes, functions, _ = author.parse_python_file(None, code)
        documents_for_file = builder(classes, functions, path, code)
        nodes = splitter.get_nodes_from_documents(documents_for_file, show_progress=False)
        for index, node in enumerate(nodes):
            text = node.get_content(metadata_mode=MetadataMode.EMBED)
            chunk = {"file_path": path, "text": text, "code": node.text,
                     "metadata": deepcopy(node.metadata),
                     "excluded_embed_metadata_keys": list(node.excluded_embed_metadata_keys),
                     "chunk_index": index,
                     "chunk_id": _sha((path + "\0" + str(index) + "\0" + text).encode("utf-8")),
                     "embedding_tokens_cl100k": len(encoding.encode(text)),
                     "parser_ok": parse_ok}
            chunks.append(chunk)
    return chunks


def rank_chunks(chunks, scores, top_k=RETRIEVAL_DEPTH):
    """Exact cosine chunk ordering with stable ties and ordered unique files."""
    import math

    values = [float(score) for score in scores]
    if len(values) != len(chunks) or any(not math.isfinite(score) for score in values):
        raise ValueError("Invalid Agentless chunk scores")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    order = sorted(range(len(chunks)), key=lambda i: (-values[i], i))[:top_k]
    files, records = [], []
    for rank, index in enumerate(order, 1):
        chunk = chunks[index]
        if chunk["file_path"] not in files:
            files.append(chunk["file_path"])
        records.append({"rank": rank, "chunk_index": index,
                        "chunk_id": chunk["chunk_id"],
                        "file_path": chunk["file_path"], "score": values[index]})
    return files, records
