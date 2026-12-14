"""Java adaptation of the pinned GenLoc workflow for the complete GHRB set."""

from __future__ import annotations

import ast
from copy import deepcopy
from datetime import datetime, timezone, timedelta
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import time
import traceback
import types

from . import genloc
from .batch import aggregate_results, write_checkpoints, write_json
from .bm25 import prepare_report, ranking_metrics
from .bm25_ghrb import select_full
from .embeddings import digest
from .genloc_tools import AuthorCode, build_chunks as author_build_chunks, _safe_path
from .ghrb_inputs import collect_files, get_snapshot
from .languages import parser_for_language
from .snapshot import sha256_file


JAVA_AUTHOR_FILES = (
    "bug_report_processor.py", "file_parser.py", "file_data_processor.py", "post_processor.py",
)
JAVA_AUTHOR_HASHES = {
    "bug_report_processor.py": "60a227a37e9d532dd40bd6e7a1901c1a3c8cc3708ea68b888eaec565716f55b1",
    "file_parser.py": "b318443795888ce4f3b2e9084cdbb62d9ed037da66058e27629c40b3212cd04b",
    "file_data_processor.py": "f48f898828d768f48ca6f5e8582eec4b527029b7be52f44efdb0f4561089833e",
    "post_processor.py": "fc6f7d91dd731c23aecba0683f93c2bb6a74c0e0552d27d72b06906f9fff50b9",
}
JAVA_METHOD_TYPES = {"method_declaration", "constructor_declaration"}


def _load_python_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load the pinned GenLoc Java CPU module " + str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class JavaAuthorCode:
    """Use the author's Java prompts/tools with verified local source and parser."""

    def __init__(self, checkout: Path):
        self.checkout = Path(checkout).resolve()
        self.java_root = self.checkout / "source-code/GenLoc-Java"
        self.python = AuthorCode(self.checkout)
        self._modules = {}
        hashes = {}
        for name in JAVA_AUTHOR_FILES:
            path = self.java_root / name
            if not path.resolve().is_relative_to(self.checkout):
                raise ValueError("GenLoc Java author source escapes checkout")
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != JAVA_AUTHOR_HASHES[name]:
                raise ValueError("GenLoc Java author source changed: " + name)
            hashes[name] = actual

        tree = ast.parse((self.java_root / "bug_report_processor.py").read_text(encoding="utf-8"))
        self.tools = ast.literal_eval(next(
            node.value for node in tree.body if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "tools" for target in node.targets)
        ))
        rank = next(node for node in ast.walk(tree)
                    if isinstance(node, ast.FunctionDef) and node.name == "rank_files")
        self.system_prompt = ast.literal_eval(next(
            node.value for node in ast.walk(rank) if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "system_content" for target in node.targets)
        ))
        self.response_format = ast.literal_eval(next(
            node.value for node in ast.walk(rank)
            if isinstance(node, ast.keyword) and node.arg == "response_format"
        ))
        maximum = ast.literal_eval(next(
            node.value for node in ast.walk(rank) if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "max_iterations" for target in node.targets)
        ))
        self.iteration_policy = {
            "max_iterations": maximum,
            "first_tool_choice": "required",
            "forced_final_iteration_index": maximum - 2,
            "forced_final_tool_choice": "none",
            "other_tool_choice": "auto",
            "prompt_final_iteration": 10,
        }
        self.provenance = {
            "python_author": self.python.provenance,
            "java_author_checkout": str(self.java_root),
            "java_author_source_sha256": hashes,
            "java_author_system_prompt_sha256": hashlib.sha256(self.system_prompt.encode()).hexdigest(),
            "java_author_tools_sha256": digest(self.tools),
        }

    def module(self, name):
        if name not in ("file_parser", "file_data_processor", "post_processor"):
            raise ValueError("Unknown GenLoc Java CPU module")
        if name not in self._modules:
            if name == "file_parser":
                self._modules[name] = types.SimpleNamespace(
                    initialize_parser=lambda: parser_for_language("java"),
                    extract_functions=extract_java_methods,
                )
            else:
                path = self.java_root / (name + ".py")
                self._modules[name] = _load_python_module(path, "_genloc_java_" + name)
        return self._modules[name]


def parse_java_file(content):
    """Return Tree-sitter's root and syntax ranges without discarding partial Java."""
    parser = parser_for_language("java")
    raw = content.encode("utf-8")
    tree = parser.parse(raw)
    root = tree.root_node
    errors = []

    def visit(node):
        if node.type == "ERROR" or node.is_missing:
            errors.append({
                "kind": "ERROR" if node.type == "ERROR" else "missing_" + node.type,
                "start_byte": node.start_byte, "end_byte": node.end_byte,
                "start_line": node.start_point[0] + 1, "end_line": node.end_point[0] + 1,
                "start_column": node.start_point[1] + 1, "end_column": node.end_point[1] + 1,
            })
            return
        for child in node.children:
            if child.has_error or child.is_missing or child.type == "ERROR":
                visit(child)

    if root.has_error:
        visit(root)
    return raw, root, errors


def extract_java_methods(content):
    raw, root, errors = parse_java_file(content)
    methods = {}

    def visit(node):
        if node.type in JAVA_METHOD_TYPES:
            name = node.child_by_field_name("name")
            parameters = node.child_by_field_name("parameters")
            method_name = name.text.decode("utf-8") if name is not None else "<unknown>"
            method_parameters = parameters.text.decode("utf-8") if parameters is not None else "()"
            methods[method_name + method_parameters] = raw[node.start_byte:node.end_byte].decode("utf-8")
        for child in node.children:
            visit(child)

    visit(root)
    return methods, errors


def build_java_file_data(documents):
    result, parse_audit, seen = [], [], set()
    for document in documents:
        path, content = document.get("file_path"), document.get("content")
        if (not _safe_path(path) or not path.endswith(".java")
                or path in seen or not isinstance(content, str)):
            raise ValueError("Invalid or duplicate GenLoc Java candidate")
        seen.add(path)
        methods, errors = extract_java_methods(content)
        result.append({"filepath": path, "filename": PurePosixPath(path).name,
                       "methods": [{"signature": signature, "body": body}
                                   for signature, body in methods.items()]})
        parse_audit.append({"file_path": path, "source_sha256": document.get("sha256"),
                            "parse_error": bool(errors), "errors": errors,
                            "method_count": len(methods)})
    return result, parse_audit


class JavaToolbox:
    """Use the five original GenLoc tools over Java path/method records."""

    def __init__(self, file_data, candidates, author):
        from rapidfuzz.distance import DamerauLevenshtein

        processor_module = author.module("file_data_processor")
        base_processor = processor_module.FileDataProcessor

        class GHRBJavaProcessor(base_processor):
            @staticmethod
            def extract_filename(full_path):
                normalized = full_path.replace("\\", "/").rsplit("/", 1)[-1]
                if not normalized.lower().endswith(".java"):
                    normalized = os.path.splitext(normalized)[0] + ".java"
                return normalized

        paths = [item["filepath"] for item in file_data]
        if len(paths) != len(set(paths)) or any(path not in set(paths) for path in candidates):
            raise ValueError("GenLoc Java candidates differ from the common Java source pool")
        self.processor = GHRBJavaProcessor.__new__(GHRBJavaProcessor)
        self.processor.file_level_data = deepcopy(file_data)
        self.processor.suspicious_files = list(candidates[:50])
        self.schemas = {tool["function"]["name"]: tool["function"]["parameters"]
                        for tool in author.tools}
        # Confirm that fuzzy method recovery uses the dependency pinned in the author module.
        if DamerauLevenshtein is None:
            raise RuntimeError("GenLoc fuzzy method matching dependency is unavailable")

    def execute(self, name, args):
        if name not in self.schemas:
            return {"error": "Unknown function", "function": name}
        schema = self.schemas[name]
        if (not isinstance(args, dict) or set(args) != set(schema.get("required", []))
                or any(not isinstance(value, str) for value in args.values())):
            return {"error": "Invalid tool arguments", "function": name}
        if any(".." in PurePosixPath(value).parts or value.startswith("/") or "\\" in value
               for key, value in args.items() if key in ("filepath", "filename")):
            return {"error": "Unsafe repository-relative path"}
        result = getattr(self.processor, name)(**args)
        return json.loads(json.dumps(result, ensure_ascii=False, allow_nan=False))


def _exploration_messages(query, author):
    messages = genloc.exploration_messages(query, author)
    for message in messages:
        message["content"] = message["content"].replace(".py", ".java")
    return messages


def explore_java(query, file_data, candidates, author, generator, case, config):
    toolbox = JavaToolbox(file_data, candidates, author)
    messages = _exploration_messages(query, author)
    events = []
    allowed_tools = set(toolbox.schemas)
    final_schema = author.response_format["json_schema"]["schema"]
    for iteration in range(1, config["max_iterations"] + 1):
        choice = "required" if iteration == 1 else ("none" if iteration == config["max_iterations"] else "auto")
        assistant = generator.complete(messages, author.tools, tool_choice=choice,
                                       response_schema=final_schema if choice == "none" else None,
                                       stage=f"explore_{iteration}")
        calls = assistant.get("tool_calls") or []
        if calls:
            if choice == "none":
                raise genloc.SampleFailure("GenLoc Java model called a tool in the forced final iteration")
            ids = [call.get("id") for call in calls]
            if any(not isinstance(value, str) or not value for value in ids) or len(set(ids)) != len(ids):
                raise genloc.SampleFailure("GenLoc Java tool call IDs must be unique and nonempty")
            messages.append(assistant)
            for call in calls:
                started = time.monotonic()
                function = call.get("function") or {}
                name, raw_args = function.get("name"), function.get("arguments")
                try:
                    if name not in allowed_tools:
                        raise ValueError("Unknown exploration tool")
                    arguments = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    if not isinstance(arguments, dict):
                        raise ValueError("Tool arguments must be a JSON object")
                    response = toolbox.execute(name, arguments)
                except (ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
                    arguments = None
                    response = {"error": "Invalid tool request", "detail": str(error)}
                event = {"iteration": iteration, "call_id": call["id"], "name": name,
                         "raw_arguments": raw_args, "arguments": arguments, "response": response,
                         "success": not (isinstance(response, dict) and "error" in response),
                         "elapsed_seconds": time.monotonic() - started}
                events.append(event)
                write_json(case / "tool_calls.json", events)
                messages.append({"role": "tool", "tool_call_id": call["id"], "name": name,
                                 "content": json.dumps(response, ensure_ascii=False)})
            write_json(case / "conversation.json", messages)
            continue
        if choice == "required":
            raise genloc.SampleFailure("GenLoc Java first iteration must invoke a native tool")
        raw = assistant.get("content")
        if not isinstance(raw, str) or not raw.strip():
            raise genloc.SampleFailure("GenLoc Java final response is empty")
        write_json(case / "final_raw.json", {"content": raw, "iteration": iteration})
        try:
            ranking, normalization = genloc.normalize_ranking(raw, file_data, author=author)
        except ValueError as error:
            if isinstance(error, json.JSONDecodeError) or str(error).startswith((
                    "Invalid or empty GenLoc final response", "Invalid GenLoc final ranked-list entry",
                    "GenLoc final ranking contains no valid candidate file")):
                raise genloc.SampleFailure(str(error)) from error
            raise
        if not ranking:
            raise genloc.SampleFailure("GenLoc Java final ranking contains no valid candidate")
        messages.append(assistant)
        write_json(case / "conversation.json", messages)
        write_json(case / "normalization.json", normalization)
        return {"ranking": ranking, "iterations": iteration, "tool_calls": len(events),
                "tool_errors": sum(not event["success"] for event in events),
                "method_body_calls": sum(event["name"] == "get_method_body" for event in events),
                "ranking_outside_initial_candidates": [path for path in ranking if path not in candidates],
                "normalization": normalization}
    raise genloc.SampleFailure("GenLoc Java exploration exhausted the iteration budget")


def localize_java(query, documents, author, generator, embedder, case, config):
    started = time.monotonic()
    file_data, parse_audit = build_java_file_data(documents)
    write_json(case / "file_data.json", file_data)
    write_json(case / "java_parse_audit.json", parse_audit)
    write_json(case / "java_parse_audit.json", parse_audit)
    chunks = author_build_chunks(file_data, chunk_tokens=config["chunk_tokens"])
    if not chunks:
        raise genloc.SampleFailure("No Java method-body chunks in the GHRB snapshot")
    write_json(case / "chunks.json", chunks)
    try:
        vectors = embedder.encode([chunk["embedding_text"] for chunk in chunks])
        documents_audit = embedder.last_audit
        query_text, query_audit = genloc.first_query_chunk(query)
        vector, model_query_audit = embedder.query(query_text)
    except ValueError as error:
        if str(error).startswith("CodeXEmbed input exceeds"):
            raise genloc.SampleFailure(str(error)) from error
        raise
    candidates, top_chunks = genloc.shortlist(
        chunks, vectors @ vector, config["retrieval_chunk_limit"], config["candidate_limit"])
    retrieval = {
        "candidates": candidates, "top_chunks": top_chunks, "initial_ranking": candidates,
        "chunks": len(chunks), "files_with_methods": sum(bool(item["methods"]) for item in file_data),
        "files_without_methods": sum(not item["methods"] for item in file_data),
        "query_text": query_text, "query_audit": query_audit,
        "embedding_query_audit": model_query_audit,
        "embedding_documents_audit": documents_audit,
        "elapsed_seconds": time.monotonic() - started,
        "policy": config["retrieval_policy"],
    }
    write_json(case / "retrieval.json", retrieval)
    print(f"  Java retrieval: {len(chunks)} chunks, {len(candidates)} candidates; exploring", flush=True)
    started = time.monotonic()
    result = explore_java(query, file_data, candidates, author, generator, case, config)
    result.update(initial_ranking=candidates, chunks=len(chunks),
                  retrieval_seconds=retrieval["elapsed_seconds"],
                  exploration_seconds=time.monotonic() - started,
                  query_truncated=query_audit["truncated"])
    return result


def select_samples(project, base, config, *, smoke=False):
    selected, full = select_full(project, base, config["selection_manifest"])
    if not smoke:
        return selected, full
    smoke_manifest = json.loads((project / config["smoke_selection_manifest"]).read_text())
    if smoke_manifest["dataset_metadata_sha256"] != full["dataset_metadata_sha256"]:
        raise ValueError("GenLoc Java smoke selection belongs to another GHRB dataset")
    by_row = {sample["identity"]["dataset_row"]: sample for sample in selected}
    subset = []
    for entry in smoke_manifest["samples"]:
        row = entry["dataset_row"]
        if row not in by_row or entry != {**by_row[row]["identity"], "position": entry["position"]}:
            raise ValueError("GenLoc Java smoke report differs from the frozen full selection")
        subset.append({"identity": entry, "report": by_row[row]["report"]})
    if len(subset) != 3:
        raise ValueError("GenLoc Java smoke requires the three prespecified GHRB reports")
    return subset, smoke_manifest


def _verify_smoke(project, smoke_run, identity):
    folder = Path(smoke_run)
    summary = json.loads((folder / "summary.json").read_text())
    verification = json.loads((folder / "verification.json").read_text())
    previous = json.loads((folder / "provenance.json").read_text())
    saved_selection = json.loads((folder / "selection.json").read_text())
    if (summary["status"] != "completed" or summary["pending_samples"] != 0
            or summary["selected_samples"] != 3 or summary["successful_samples"] != 3
            or verification.get("status") != "passed" or not verification.get("complete")
            or verification.get("successful") != 3
            or previous["identity_sha256"] != digest(previous["identity"])
            or previous["identity"]["selection_sha256"] != saved_selection["selection_sha256"]):
        raise ValueError("GenLoc Java full run requires an audited 3/3 smoke")
    old, new = dict(previous["identity"]), dict(identity)
    old.pop("selection_sha256", None)
    new.pop("selection_sha256", None)
    if old != new:
        raise ValueError("GenLoc Java smoke protocol differs from the full run")
    return {"folder": str(folder.resolve()), "verification_sha256": sha256_file(folder / "verification.json"),
            "identity_sha256": previous["identity_sha256"]}


def run(project, config, output, *, check_only=False, smoke=False, smoke_run=None):
    project = Path(project).resolve()
    base = json.loads((project / config["base_config"]).read_text())
    from .bm25 import validate_config
    validate_config(base)
    if (base["dataset"], base["split"], base["query_fields"], base["extensions"], base["top_k"]) != (
            "ghrb_formatted", "test", ["body"], [".java"], 10):
        raise ValueError("GenLoc GHRB adapter requires the frozen Java/body-only/@10 protocol")
    if (config["max_iterations"], config["max_calls"], config["chunk_tokens"],
            config["retrieval_chunk_limit"], config["candidate_limit"]) != (9, 9, 300, 300, 50):
        raise ValueError("GenLoc Java run differs from the frozen author budgets")
    if config.get("final_output_transport") != "native-tools-first-call-data-example-v3":
        raise ValueError("GenLoc Java uses the audited first-call tools and final-schema transport")
    selected, selection = select_samples(project, base, config, smoke=smoke)
    expected_count = 3 if smoke else 134
    if len(selected) != expected_count:
        raise ValueError("GenLoc Java selection size is not the frozen smoke or full cohort")
    selection_manifest = {
        "dataset_metadata_sha256": selection["dataset_metadata_sha256"],
        "selection_sha256": selection["selection_sha256"],
        "selection_rule": "All 134 local GHRB reports in original dataset order",
        "samples": [sample["identity"] for sample in selected],
    }
    author = JavaAuthorCode(project / config["author_checkout"])
    if check_only:
        return {"selected_samples": len(selected), "selection_sha256": selection["selection_sha256"],
                "author": author.provenance, "configuration": config}

    from .genloc_runtime import LocalToolGenerator
    from .genloc_embedding import CodeXEmbed

    folder = (project / output).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    embedder = None
    records = []
    try:
        generator = LocalToolGenerator(project, config)
        embedder = CodeXEmbed(project, config["embedding"])
        implementation = ("genloc_ghrb.py", "genloc.py", "genloc_tools.py", "genloc_runtime.py",
                          "genloc_embedding.py", "bm25.py", "bm25_ghrb.py", "ghrb_inputs.py", "languages.py")
        identity = {
            "config": config, "base": base, "selection_sha256": selection["selection_sha256"],
            "author": author.provenance, "generation": generator.identity, "embedding": embedder.identity,
            "dependency_environment": json.loads((project / ".runtime/genloc-deps/environment.json").read_text()),
            "implementation": {name: sha256_file(Path(__file__).with_name(name)) for name in implementation},
        }
        provenance = {"identity": identity, "identity_sha256": digest(identity),
                      "variant": "GenLoc-local Qwen3-8B BF16 + CodeXEmbed-400M; Java method parsing and tools",
                      "scope": config.get("purpose", "GHRB Java adaptation; local-model reproduction, not paper score")}
        if (folder / "provenance.json").exists():
            if json.loads((folder / "provenance.json").read_text())["identity"] != identity:
                raise ValueError("GenLoc GHRB resume identity differs; use a new output folder")
        else:
            provenance["created_at"] = datetime.now(timezone(timedelta(hours=8))).isoformat()
            write_json(folder / "provenance.json", provenance)
            write_json(folder / "selection.json", selection_manifest)
            write_json(folder / "effective_config.json", {"genloc": config, "base": base})
            frozen = folder / "implementation"
            frozen.mkdir(exist_ok=True)
            for name in implementation:
                (frozen / name).write_bytes(Path(__file__).with_name(name).read_bytes())

        smoke_gate = None
        if not smoke:
            if smoke_run is None:
                raise ValueError("Full GenLoc GHRB requires an audited Java smoke run")
            smoke_gate = _verify_smoke(project, smoke_run, identity)
            write_json(folder / "smoke_gate.json", smoke_gate)

        for position, sample in enumerate(selected, 1):
            case = folder / "cases" / f"{position:04d}"
            terminal = case / "record.json"
            if terminal.exists():
                record = json.loads(terminal.read_text())
                expected = sample["identity"]
                if any(record.get(key) != value for key, value in expected.items()):
                    raise ValueError("GenLoc GHRB resume sample identity differs")
                if record["status"] == "ok" and sha256_file(folder / record["result_file"]) != record["result_sha256"]:
                    raise ValueError("GenLoc GHRB resumed result checksum differs")
                records.append(record)
        records.sort(key=lambda record: record["position"])

        def checkpoint():
            summary = aggregate_results(records, 10, len(selected))
            if summary["status"] == "completed" and summary["failed_samples"]:
                summary["status"] = "completed_with_failures"
            successes = [record for record in records if record["status"] == "ok"]
            fields = {"MAP@10": "average_precision_at_k", "MRR@10": "reciprocal_rank_at_k",
                      "Top-1": "top_1", "Top-5": "top_5", "Top-10": "top_10",
                      "MeanRecall@10": "recall_at_k"}
            summary["metrics_successful_only"] = {
                name: (sum(record["metrics"][field] for record in successes) / len(successes)
                       if successes else None) for name, field in fields.items()}
            summary.update(variant=provenance["variant"], identity_sha256=provenance["identity_sha256"],
                           smoke_gate=smoke_gate, is_final=summary["pending_samples"] == 0)
            retrieval = [record for record in successes if "initial_metrics" in record]
            summary["initial_retrieval_metrics_successful_only"] = {
                name: (sum(record["initial_metrics"][field] for record in retrieval) / len(retrieval)
                       if retrieval else None) for name, field in fields.items()}
            write_checkpoints(folder, records, summary)
            return summary

        summary = checkpoint()
        for position, sample in enumerate(selected, 1):
            if any(record["position"] == position for record in records):
                continue
            row = sample["report"]
            entry = sample["identity"]
            case = folder / "cases" / f"{position:04d}"
            case.mkdir(parents=True, exist_ok=True)
            print(f"[{position}/{len(selected)}] GenLoc Java {row['repo_name']} #{row['issue_id']}", flush=True)
            write_json(folder / "progress.json", {**entry, "status": "running",
                       "completed": len(records), "selected": len(selected),
                       "updated_at": datetime.now(timezone.utc).isoformat()})
            record = dict(entry)
            started = time.monotonic()
            generator.start_case(case)
            gold = None
            try:
                _, gold, query = prepare_report(
                    row, {**base, "repository": row["repo_name"], "issue_id": row["issue_id"]})
                source, manifest = get_snapshot(project, row["repo_name"], row["before_fix_sha"])
                documents, skipped = collect_files(source, manifest, base)
                inputs = {"query": query, "source_commit": row["before_fix_sha"],
                          "candidate_files": [{"file_path": doc["file_path"], "sha256": doc["sha256"]}
                                              for doc in documents]}
                write_json(case / "inputs.json", inputs)
                result = localize_java(query, documents, author, generator, embedder, case, config)
                pool = {document["file_path"] for document in documents}
                if not set(result["ranking"]).issubset(pool):
                    raise ValueError("GenLoc Java final ranking escaped the common candidate pool")
                result.update(**entry, **inputs, gold_files=gold,
                              metrics=ranking_metrics(result["ranking"], gold, 10),
                              initial_metrics=ranking_metrics(result["initial_ranking"], gold, 10),
                              initial_recall_at_50=len(set(gold) & set(result["initial_ranking"])) / len(set(gold)),
                              missing_gold=sorted(set(gold) - pool), skipped_files=skipped,
                              gold_outside_initial_found=sorted(set(gold) & set(result["ranking"])
                                                                - set(result["initial_ranking"])))
                result_path = case / "result.json"
                write_json(result_path, result)
                record.update(status="ok", metrics=result["metrics"], initial_metrics=result["initial_metrics"],
                              missing_gold=result["missing_gold"], indexed_files=len(documents),
                              query_truncated=result["query_truncated"],
                              result_file=result_path.relative_to(folder).as_posix(),
                              result_sha256=sha256_file(result_path))
                print("  final ranking:", result["ranking"], flush=True)
            except genloc.SampleFailure as error:
                record.update(status="failed", error_type=type(error).__name__, error=str(error))
                if gold and (case / "retrieval.json").exists():
                    initial = json.loads((case / "retrieval.json").read_text())["initial_ranking"]
                    record["initial_metrics"] = ranking_metrics(initial, gold, 10)
                write_json(case / "error.json", {**record, "traceback": traceback.format_exc()})
                print("  FAILED:", type(error).__name__, str(error), flush=True)
            except Exception as error:
                write_json(folder / "infrastructure_error.json", {
                    **entry, "error_type": type(error).__name__, "error": str(error),
                    "traceback": traceback.format_exc(),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                })
                summary["status"] = "blocked_infrastructure"
                write_checkpoints(folder, records, summary)
                raise
            record.update(elapsed_seconds=time.monotonic() - started, model_calls=generator.calls)
            write_json(terminal, record)
            records.append(record)
            records.sort(key=lambda item: item["position"])
            summary = checkpoint()

        summary = checkpoint()
        if summary["pending_samples"] == 0:
            summary["is_final"] = True
        return folder, summary
    finally:
        if embedder is not None:
            embedder.close()
        lock.close()
