"""Java adaptation of Agentless file localization for the frozen GHRB cohort."""

from __future__ import annotations

from datetime import datetime, timezone, timedelta
import fcntl
import hashlib
import json
from pathlib import Path
import time
import traceback

from . import agentless_core
from .agentless_runtime import LocalGenerator, SampleFailure
from .batch import aggregate_results, write_checkpoints, write_json
from .bm25 import prepare_report, ranking_metrics
from .bm25_ghrb import select_full, read
from .embeddings import digest
from .ghrb_inputs import collect_files, get_snapshot
from .languages import CLASS_NODES, FUNCTION_NODES, parser_for_language
from .snapshot import sha256_file


def select_samples(project, base, config, *, smoke=False):
    selected, full = select_full(project, base, config["selection_manifest"])
    if not smoke:
        return selected, full
    smoke_path = project / config["smoke_selection_manifest"]
    smoke_manifest = read(smoke_path)
    if smoke_manifest["dataset_metadata_sha256"] != full["dataset_metadata_sha256"]:
        raise ValueError("Agentless Java smoke selection comes from another GHRB dataset")
    by_row = {sample["identity"]["dataset_row"]: sample for sample in selected}
    subset = []
    for smoke_entry in smoke_manifest["samples"]:
        row = smoke_entry["dataset_row"]
        if row not in by_row:
            raise ValueError("Agentless Java smoke report is outside the frozen GHRB split")
        expected = {**by_row[row]["identity"], "position": smoke_entry["position"]}
        if smoke_entry != expected:
            raise ValueError("Agentless Java smoke report differs from the frozen full split")
        subset.append({"identity": smoke_entry, "report": by_row[row]["report"]})
    if (digest(smoke_manifest["samples"]) != smoke_manifest["selection_sha256"]
            or [s["identity"]["dataset_row"] for s in subset] != [113, 126, 0]
            or [s["identity"]["position"] for s in subset] != [1, 2, 3]):
        raise ValueError("Agentless Java smoke must contain the three prespecified reports")
    return subset, smoke_manifest


class JavaAuthorCode:
    """Retain Agentless source behavior while switching its language cues to Java."""

    def __init__(self, checkout):
        self.author = agentless_core.AuthorCode(checkout)
        self.checkout = self.author.checkout
        self.file_prompt = self.author.file_prompt.replace("Python", "Java").replace(".py", ".java")
        self.irrelevant_prompt = self.author.irrelevant_prompt.replace("Python", "Java").replace(".py", ".java")
        self.system_prompt = self.author.system_prompt.replace("Python", "Java").replace(".py", ".java")
        self.provenance = {
            **self.author.provenance,
            "language_adaptation": "GHRB Java Tree-sitter declarations and Java prompt wording",
            "adapter_implementation_sha256": sha256_file(Path(__file__)),
        }

    def document_builder(self, chunk_size=agentless_core.CHUNK_SIZE):
        return self.author.document_builder(chunk_size)

    @staticmethod
    def show_project_structure(structure, spacing=0):
        output = ""
        for key, value in structure.items():
            if isinstance(value, dict) and {"classes", "functions", "text"}.issubset(value):
                output += " " * spacing + str(key) + "\n"
            else:
                output += " " * spacing + str(key) + "/\n"
                output += JavaAuthorCode.show_project_structure(value, spacing + 4)
        return output

    @staticmethod
    def parse_java_file(content):
        raw = content.encode("utf-8")
        tree = parser_for_language("java").parse(raw)
        root = tree.root_node
        lines = content.splitlines()
        errors = []

        def collect_errors(node):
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
                    collect_errors(child)

        if root.has_error:
            collect_errors(root)

        classes = []
        functions = []

        def declarations(node, kinds, *, skip_nested_classes=False):
            stack = list(reversed(node.named_children))
            while stack:
                child = stack.pop()
                if skip_nested_classes and child.type in CLASS_NODES["java"]:
                    continue
                if child.type in kinds:
                    yield child
                stack.extend(reversed(child.named_children))

        for type_node in declarations(root, CLASS_NODES["java"]):
            name_node = type_node.child_by_field_name("name")
            name = name_node.text.decode("utf-8", errors="replace") if name_node else "<anonymous>"
            class_text = raw[type_node.start_byte:type_node.end_byte].decode("utf-8", errors="replace")
            methods = []
            for method_node in declarations(type_node, FUNCTION_NODES["java"], skip_nested_classes=True):
                method_name_node = method_node.child_by_field_name("name")
                method_name = method_name_node.text.decode("utf-8", errors="replace") if method_name_node else name
                method_text = raw[method_node.start_byte:method_node.end_byte].decode("utf-8", errors="replace")
                methods.append({"name": method_name,
                                "start_line": method_node.start_point[0] + 1,
                                "end_line": method_node.end_point[0] + 1,
                                "text": method_text.splitlines()})
            classes.append({"name": name, "start_line": type_node.start_point[0] + 1,
                            "end_line": type_node.end_point[0] + 1,
                            "text": class_text.splitlines(), "methods": methods})

        return classes, functions, lines, errors


def _safe_java_path(path):
    return (isinstance(path, str) and bool(path) and path == path.strip()
            and not any(ord(char) < 32 for char in path) and "\\" not in path
            and ":" not in path and not path.startswith("/")
            and all(part not in ("", ".", "..") for part in path.split("/")))


def build_java_structure(documents, author):
    structure = {}
    audits = []
    seen = set()
    for document in sorted(documents, key=lambda item: item["file_path"]):
        path, content = document.get("file_path"), document.get("content")
        if not _safe_java_path(path) or not path.endswith(".java") or path in seen or not isinstance(content, str):
            raise ValueError("Invalid or duplicate Agentless Java candidate")
        seen.add(path)
        classes, functions, lines, errors = author.parse_java_file(content)
        parent = structure
        parts = path.split("/")
        for part in parts[:-1]:
            parent = parent.setdefault(part, {})
        parent[parts[-1]] = {"classes": classes, "functions": functions, "text": lines}
        audits.append({"file_path": path, "source_sha256": document.get("sha256"),
                       "parse_error": bool(errors), "errors": errors,
                       "class_count": len(classes),
                       "method_count": sum(len(item["methods"]) for item in classes)})
    return structure, audits


def make_java_messages(report, structure, author, *, stage="files"):
    if not isinstance(report, str) or not report.strip() or stage not in ("files", "irrelevant"):
        raise ValueError("Invalid Agentless Java report or prompt stage")
    template = author.file_prompt if stage == "files" else author.irrelevant_prompt
    content = template.format(problem_statement=report,
                              structure=author.show_project_structure(structure).strip()).strip()
    return [{"role": "system", "content": author.system_prompt}, {"role": "user", "content": content}]


def parse_java_file_response(text, candidate_paths):
    paths = list(candidate_paths)
    if len(paths) != len(set(paths)) or any(not _safe_java_path(path) for path in paths):
        raise ValueError("Invalid Agentless Java candidate path list")
    if not isinstance(text, str) or not text.strip():
        raise SampleFailure("Empty Agentless Java file prediction response")
    candidates = set(paths)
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
    return found, {"raw_lines": lines, "duplicate_paths": duplicates, "invalid_lines": invalid,
                   "valid_files": len(found), "policy": "author_exact_lines_then_stable_deduplication"}


def filter_java_irrelevant_response(text, candidate_paths):
    if not isinstance(text, str) or not text.strip():
        raise SampleFailure("Empty Agentless Java irrelevant-folder response")
    lines = text.strip().split("\n")
    prefixes = list(dict.fromkeys(line for line in lines
                                  if line.endswith("/") or line.endswith(".java")))
    removed = [path for path in candidate_paths if any(path.startswith(prefix) for prefix in prefixes)]
    removed_set = set(removed)
    retained = [path for path in candidate_paths if path not in removed_set]
    return retained, {"raw_lines": lines, "accepted_prefixes": prefixes,
                      "unmatched_prefixes": [prefix for prefix in prefixes
                                             if not any(path.startswith(prefix) for path in candidate_paths)],
                      "removed_files": removed, "retained_files": retained,
                      "policy": "author_literal_suffix_filter_then_startswith_java"}


def build_java_chunks(documents, author, chunk_size=agentless_core.CHUNK_SIZE,
                      chunk_overlap=agentless_core.CHUNK_OVERLAP):
    if chunk_size != 512 or chunk_overlap != 0:
        raise ValueError("Agentless Java preserves the author 512-token, zero-overlap chunk policy")
    import tiktoken
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.core.schema import MetadataMode

    builder = author.document_builder(chunk_size)
    encoding = tiktoken.get_encoding("cl100k_base")
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap,
                                tokenizer=encoding.encode)
    chunks, audits = [], []
    for source in sorted(documents, key=lambda item: item["file_path"]):
        path, content = source["file_path"], source["content"]
        if not _safe_java_path(path) or not path.endswith(".java"):
            raise ValueError("Invalid Agentless Java chunk source path")
        classes, functions, lines, errors = author.parse_java_file(content)
        code = "\n".join(lines)
        metadata_documents = builder(classes, functions, path, code)
        file_chunks = 0
        for index, node in enumerate(splitter.get_nodes_from_documents(metadata_documents, show_progress=False)):
            text = node.get_content(metadata_mode=MetadataMode.EMBED)
            chunks.append({"file_path": path, "text": text, "code": node.text,
                           "metadata": dict(node.metadata),
                           "excluded_embed_metadata_keys": list(node.excluded_embed_metadata_keys),
                           "chunk_index": index,
                           "chunk_id": hashlib.sha256((path + "\0" + str(index) + "\0" + text)
                                                      .encode("utf-8")).hexdigest(),
                           "embedding_tokens_cl100k": len(encoding.encode(text)),
                           "parser_ok": not errors})
            file_chunks += 1
        audits.append({"file_path": path, "source_sha256": source.get("sha256"),
                       "parse_error": bool(errors), "errors": errors, "class_count": len(classes),
                       "method_count": sum(len(item["methods"]) for item in classes),
                       "chunk_count": file_chunks})
    return chunks, audits


def localize_java(query, documents, author, generator, embedder, case, config):
    paths = [document["file_path"] for document in documents]
    structure, structure_audit = build_java_structure(documents, author)
    write_json(case / "structure.json", structure)
    write_json(case / "java_parse_audit.json", structure_audit)
    raw_files = generator.complete(make_java_messages(query, structure, author, stage="files"), "files")
    model_ranking, parsed = parse_java_file_response(raw_files, paths)
    write_json(case / "file_localization.json", {"raw_response": raw_files,
               "ranking": model_ranking, "parse_audit": parsed})
    raw_irrelevant = generator.complete(make_java_messages(query, structure, author, stage="irrelevant"),
                                        "irrelevant")
    retained, parsed_irrelevant = filter_java_irrelevant_response(raw_irrelevant, paths)
    write_json(case / "irrelevant.json", {"raw_response": raw_irrelevant,
               "retained_files": retained, "parse_audit": parsed_irrelevant})
    retained_paths = set(retained)
    chunks, chunk_audit = build_java_chunks(
        [document for document in documents if document["file_path"] in retained_paths], author,
        chunk_size=config["chunk_tokens"], chunk_overlap=config["chunk_overlap"])
    write_json(case / "chunk_parse_audit.json", chunk_audit)
    write_json(case / "chunks.json", chunks)
    try:
        retrieval_ranking, retrieval = embedder.retrieve(query, chunks)
    except ValueError as error:
        if "exceeds" in str(error) and "tokens" in str(error):
            raise SampleFailure(str(error)) from error
        raise
    write_json(case / "retrieval.json", retrieval)
    ranking = agentless_core.combine_rankings(model_ranking, retrieval_ranking, config["combine_top_n"])
    return {"ranking": ranking, "model_ranking": model_ranking,
            "retrieval_ranking": retrieval_ranking, "retained_files": len(retained),
            "retrieval_chunks": len(chunks), "model_calls": generator.calls,
            "query_truncated": False, "java_parse_errors": sum(item["parse_error"] for item in structure_audit),
            "chunk_parse_errors": sum(item["parse_error"] for item in chunk_audit)}


def _verify_smoke(project, smoke_folder, identity):
    folder = project / smoke_folder
    summary = read(folder / "summary.json")
    previous = read(folder / "provenance.json")
    audit = read(folder / "verification.json")
    selection = read(folder / "selection.json")
    expected = read(project / identity["config"]["smoke_selection_manifest"])
    if (summary["status"] != "completed" or summary["pending_samples"] != 0
            or summary["selected_samples"] != 3 or summary["successful_samples"] != 3
            or audit.get("status") != "passed" or not audit.get("complete")
            or audit.get("successful") != 3
            or selection != expected or digest(selection["samples"]) != selection["selection_sha256"]
            or audit.get("selection_sha256") != selection["selection_sha256"]
            or audit.get("identity_sha256") != previous["identity_sha256"]
            or audit.get("summary_sha256") != sha256_file(folder / "summary.json")
            or audit.get("samples_sha256") != sha256_file(folder / "samples.json")
            or previous.get("identity_sha256") != digest(previous.get("identity"))
            or previous["identity"] != {**identity, "selection_sha256": selection["selection_sha256"]}):
        raise ValueError("Agentless Java full run requires an audited 3/3 smoke with identical protocol")
    return {"folder": str(folder.resolve()), "verification_sha256": sha256_file(folder / "verification.json"),
            "identity_sha256": previous["identity_sha256"]}


def run(project, config, output, *, smoke=False, smoke_run=None):
    project = Path(project).resolve()
    base = json.loads((project / config["base_config"]).read_text())
    from .bm25 import validate_config
    validate_config(base)
    if (base["dataset"], base["split"], base["query_fields"], base["extensions"], base["top_k"]) != (
            "ghrb_formatted", "test", ["body"], [".java"], 10):
        raise ValueError("Agentless GHRB Java adapter requires Java/body-only/@10 inputs")
    if (config["chunk_tokens"], config["chunk_overlap"], config["retrieval_chunk_limit"],
            config["combine_top_n"], config["seed"]) != (512, 0, 100, 3, 42):
        raise ValueError("Agentless Java adaptation differs from the frozen author retrieval protocol")
    if config.get("source_policy") != "GHRB unpatched buggy Java source; common Java pool includes tests and non-method files":
        raise ValueError("Agentless Java candidate policy is not the frozen GHRB policy")
    selected, selection = select_samples(project, base, config, smoke=smoke)
    expected_count = 3 if smoke else 134
    if len(selected) != expected_count:
        raise ValueError("Agentless Java run selection has an unexpected size")
    author = JavaAuthorCode(project / config["author_checkout"])
    folder = (project / output).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    embedder = None
    try:
        generator = LocalGenerator(project, config)
        from .agentless_embedding import AgentlessEmbedding
        embedder = AgentlessEmbedding(project, config["embedding"])
        modules = ("agentless_ghrb.py", "agentless_core.py", "agentless_runtime.py",
                   "agentless_embedding.py", "bm25.py", "bm25_ghrb.py", "batch.py",
                   "ghrb_inputs.py", "languages.py")
        identity = {
            "config": config, "base": base, "selection_sha256": selection["selection_sha256"],
            "author": author.provenance, "generation": generator.identity, "embedding": embedder.identity,
            "dependency_manifest_sha256": sha256_file(project / ".runtime/agentless-deps/environment.json"),
            "implementation": {name: sha256_file(Path(__file__).with_name(name)) for name in modules},
        }
        provenance = {"identity": identity, "identity_sha256": digest(identity),
                      "variant": "Agentless local Qwen3-8B Q4_K_M + Qwen3-Embedding-0.6B; Java Tree-sitter adaptation",
                      "scope": config.get("purpose", "GHRB Java adaptation; local model, not original paper scores"),
                      "created_at": datetime.now(timezone(timedelta(hours=8))).isoformat()}
        if (folder / "provenance.json").exists():
            if (read(folder / "provenance.json")["identity"] != identity
                    or read(folder / "selection.json") != selection):
                raise ValueError("Agentless GHRB resume identity differs; use a new output directory")
        else:
            write_json(folder / "provenance.json", provenance)
            write_json(folder / "selection.json", selection)
            write_json(folder / "effective_config.json", {"agentless": config, "base": base,
                       "smoke": smoke})
            frozen = folder / "implementation"
            frozen.mkdir(exist_ok=True)
            for name in modules:
                (frozen / name).write_bytes(Path(__file__).with_name(name).read_bytes())

        smoke_gate = None
        if not smoke:
            if smoke_run is None:
                raise ValueError("Full Agentless GHRB requires an audited Java smoke run")
            smoke_gate = _verify_smoke(project, smoke_run, identity)
            write_json(folder / "smoke_gate.json", smoke_gate)

        records = []
        for position, sample in enumerate(selected, 1):
            case = folder / "cases" / f"{position:04d}"
            terminal = case / "record.json"
            if not terminal.exists():
                continue
            record = read(terminal)
            if any(record.get(key) != value for key, value in sample["identity"].items()):
                raise ValueError("Agentless GHRB resume sample identity differs")
            if record["status"] == "ok" and (
                    folder / record["result_file"] != case / "result.json"
                    or sha256_file(case / "result.json") != record["result_sha256"]):
                raise ValueError("Agentless GHRB resumed result checksum differs")
            if record["status"] == "failed" and read(case / "error.json")["error"] != record["error"]:
                raise ValueError("Agentless GHRB resumed failure differs")
            records.append(record)
        records.sort(key=lambda item: item["position"])

        def checkpoint():
            summary = aggregate_results(records, 10, len(selected))
            if summary["status"] == "completed" and summary["failed_samples"]:
                summary["status"] = "completed_with_failures"
            summary.update(variant=provenance["variant"], identity_sha256=provenance["identity_sha256"],
                           smoke_gate=smoke_gate, is_final=summary["pending_samples"] == 0)
            write_checkpoints(folder, records, summary)
            return summary

        summary = checkpoint()
        for position, sample in enumerate(selected, 1):
            if any(record["position"] == position for record in records):
                continue
            row, entry = sample["report"], sample["identity"]
            case = folder / "cases" / f"{position:04d}"
            case.mkdir(parents=True, exist_ok=True)
            print(f"[{position}/{len(selected)}] Agentless Java {row['repo_name']} #{row['issue_id']}", flush=True)
            write_json(folder / "progress.json", {**entry, "status": "running",
                       "completed": len(records), "selected": len(selected),
                       "updated_at": datetime.now(timezone.utc).isoformat()})
            started = time.monotonic()
            record = dict(entry)
            generator.start_case(case)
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
                    raise RuntimeError("Agentless Java ranking escaped the common GHRB candidate pool")
                result.update(**entry, **inputs, gold_files=gold,
                              metrics=ranking_metrics(result["ranking"], gold, 10),
                              missing_gold=sorted(set(gold) - pool), skipped_files=skipped)
                result_path = case / "result.json"
                write_json(result_path, result)
                record.update(status="ok", metrics=result["metrics"], missing_gold=result["missing_gold"],
                              indexed_files=len(documents), query_truncated=False,
                              result_file=result_path.relative_to(folder).as_posix(),
                              result_sha256=sha256_file(result_path))
                print("  ranking:", result["ranking"], flush=True)
            except SampleFailure as error:
                record.update(status="failed", error_type=type(error).__name__, error=str(error))
                write_json(case / "error.json", {**record, "traceback": traceback.format_exc()})
                print("  FAILED:", str(error), flush=True)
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
            write_json(case / "record.json", record)
            records.append(record)
            records.sort(key=lambda item: item["position"])
            summary = checkpoint()
        write_json(folder / "progress.json", {"status": summary["status"], "completed": len(records),
                   "selected": len(selected), "updated_at": datetime.now(timezone.utc).isoformat()})
        return folder, summary
    finally:
        if embedder is not None:
            embedder.close()
        lock.close()
