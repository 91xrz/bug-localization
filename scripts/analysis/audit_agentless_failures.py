"""Supplement the Agentless full audit with failure and smoke-gate evidence.

This check reads existing run artifacts and counts four overlong reports using
local tokenizer files. It neither loads model weights nor calls inference or
network services. A passed supplement does not replace the complete source,
retrieval, ranking and metric audit in audit_agentless.py.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import tempfile

PROJECT = Path(__file__).resolve().parents[2]
ROOT_ARTIFACTS = ("provenance.json", "summary.json", "samples.json", "selection.json",
                  "effective_config.json")
CASE_ARTIFACTS = {"inputs.json", "structure.json", "chunks.json", "call_001.json",
                  "call_002.json", "file_localization.json", "irrelevant.json",
                  "retrieval.json", "record.json", "result.json", "error.json"}
GENERATION_ERROR = "Generation truncated or output budget exhausted"
EMBEDDING_ERROR = "Agentless embedding input exceeds 8192 tokens or is empty; no silent truncation"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class Evidence:
    def __init__(self):
        self.hashes = {}

    def bytes(self, path):
        path = Path(path).resolve()
        data = path.read_bytes()
        checksum = hashlib.sha256(data).hexdigest()
        require(self.hashes.get(str(path), checksum) == checksum,
                "Input changed while reading: " + str(path))
        self.hashes[str(path)] = checksum
        return data

    def read(self, path):
        return json.loads(self.bytes(path))

    def unchanged(self):
        for path, checksum in self.hashes.items():
            require(hashlib.sha256(Path(path).read_bytes()).hexdigest() == checksum,
                    "Input changed during supplementary verification: " + path)


def case_inventory(folder):
    """Reject extra attempts and nested artifacts under all selected cases."""
    inventory = []
    for path in sorted((folder / "cases").rglob("*")):
        relative = path.relative_to(folder / "cases")
        require(not path.is_symlink(), "Case artifact must not be a symlink: " + str(path))
        if path.is_dir():
            require(len(relative.parts) == 1 and relative.name.isdigit(),
                    "Unexpected case subdirectory or retry history: " + str(path))
        else:
            require(path.is_file() and len(relative.parts) == 2
                    and relative.name in CASE_ARTIFACTS,
                    "Unexpected case artifact or retry history: " + str(path))
            inventory.append(path.relative_to(folder).as_posix())
    return inventory


def verify_call(saved, stage, budget, generation, config, *, failed):
    """Validate the original completion, including the declared failure reason."""
    messages = saved["request"]["messages"]
    require(saved["request"] == {"messages": messages, "stage": stage,
            "max_new_tokens": budget, "temperature": 0, "identity": digest(generation)},
            "Call stage, budget or generation identity differs")
    require(saved["request_sha256"] == digest(saved["request"]), "Request checksum differs")
    require(saved["payload"] == {"model": generation["model_alias"], "messages": messages,
            "max_tokens": budget, "temperature": 0, "seed": 42, "stream": False,
            "top_k": 0, "top_p": 1, "min_p": 0, "repeat_penalty": 1.0,
            "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}},
            "Original payload differs from the frozen generation policy")
    reply = saved["server_response"]
    require(saved["response_sha256"] == digest(reply), "Original response checksum differs")
    require(reply["model"] == generation["model_alias"], "Response model differs")
    require(len(reply["choices"]) == 1, "Original response does not contain one completion")
    choice, usage = reply["choices"][0], reply["usage"]
    require(type(saved["input_tokens"]) is int and type(saved["output_tokens"]) is int
            and saved["input_tokens"] > 0 and 0 < saved["output_tokens"] <= budget
            and usage["prompt_tokens"] == saved["input_tokens"]
            and usage["completion_tokens"] == saved["output_tokens"]
            and usage["total_tokens"] == saved["input_tokens"] + saved["output_tokens"]
            and saved["input_tokens"] + budget <= config["max_context_tokens"],
            "Token counts or context/output budgets differ")
    require(math.isfinite(saved["elapsed_seconds"]) and saved["elapsed_seconds"] >= 0,
            "Invalid saved call duration")
    require(choice["message"]["role"] == "assistant"
            and not choice["message"].get("tool_calls"), "Unexpected response role or tool call")
    if failed:
        require(stage == "irrelevant" and budget == 2048 and saved["status"] == "failed"
                and saved["error_type"] == "SampleFailure" and saved["error"] == GENERATION_ERROR
                and choice["finish_reason"] == "length" and saved["output_tokens"] == budget
                and "response" not in saved,
                "Declared generation failure is not supported by the original exhausted completion")
    else:
        require(saved["status"] == "ok" and choice["finish_reason"] == "stop"
                and not reply.get("truncated")
                and isinstance(saved["response"], str) and bool(saved["response"].strip())
                and saved["response"] == choice["message"]["content"],
                "Successful preceding completion is inconsistent")


def verification_path(folder, output=None):
    folder = Path(folder).resolve()
    target = Path(output).resolve() if output is not None else folder / "failure_verification.json"
    require(target.suffix == ".json"
            and not target.is_relative_to(folder / "cases")
            and not target.is_relative_to(folder / "implementation")
            and target not in [folder / name for name in ROOT_ARTIFACTS + ("verification.json",)],
            "Supplement output cannot overwrite experiment evidence or the full verification")
    require(target.parent.is_dir(), "Supplement output directory does not exist")
    return target


def audit(project, folder, *, output=None):
    project, folder = Path(project).resolve(), Path(folder).resolve()
    output = verification_path(folder, output)
    evidence = Evidence()
    script_sha256 = hashlib.sha256(evidence.bytes(Path(__file__))).hexdigest()
    root = {name: evidence.read(folder / name) for name in ROOT_ARTIFACTS}
    provenance, summary, records = root["provenance.json"], root["summary.json"], root["samples.json"]
    identity = provenance["identity"]
    config, generation, embedding = identity["config"], identity["generation"], identity["embedding"]
    require(provenance["identity_sha256"] == digest(identity), "Run identity checksum differs")
    require(root["effective_config.json"] == {"agentless": config, "base": identity["base"]},
            "Frozen effective configuration differs")
    require(len(records) == summary["selected_samples"] == summary["attempted_samples"] == 2294
            and summary["successful_samples"] == 2160 and summary["failed_samples"] == 134
            and summary["pending_samples"] == 0 and summary["status"] == "completed_with_failures",
            "Supplement requires the completed frozen 2294-sample experiment")
    require(config["seed"] == generation["seed"] == 42
            and generation["file_max_new_tokens"] == 300
            and generation["irrelevant_max_new_tokens"] == 2048,
            "Frozen generation budgets differ")
    for name, checksum in identity["implementation"].items():
        require(hashlib.sha256(evidence.bytes(folder / "implementation" / name)).hexdigest() == checksum,
                "Historical implementation snapshot differs: " + name)
    inventory = case_inventory(folder)
    require(sorted(p.name for p in (folder / "cases").iterdir()) == [f"{p:04d}" for p in range(1, 2295)],
            "Full case directories differ from the selected sample positions")

    gate = provenance["smoke_gate"]
    smoke = Path(gate["folder"]).resolve()
    smoke_verification = evidence.read(smoke / "verification.json")
    require(hashlib.sha256(evidence.bytes(smoke / "verification.json")).hexdigest()
            == gate["verification_sha256"], "Referenced smoke verification changed")
    smoke_provenance = evidence.read(smoke / "provenance.json")
    require(gate["identity_sha256"] == smoke_provenance["identity_sha256"]
            == smoke_verification["identity_sha256"] == digest(smoke_provenance["identity"]),
            "Smoke gate identity differs")
    require(smoke_verification["status"] == "passed" and smoke_verification["complete"]
            and smoke_verification["successful"] == smoke_verification["selected_samples"] == 6
            and smoke_verification["failed"] == smoke_verification["pending"] == 0,
            "Smoke gate did not pass all six samples")
    def protocol(value):
        return {key: ({k: v for k, v in item.items() if k != "selection_manifest"}
                      if key == "config" else item)
                for key, item in value.items() if key != "selection_sha256"}
    require(protocol(smoke_provenance["identity"]) == protocol(identity),
            "Smoke and full experiment protocols differ")
    smoke_inventory = case_inventory(smoke)
    require(set(smoke_verification["artifact_sha256"]) == set(ROOT_ARTIFACTS) | set(smoke_inventory),
            "Smoke verification does not cover its full artifact inventory")
    for name, checksum in smoke_verification["artifact_sha256"].items():
        path = smoke / name
        require(path.resolve().is_relative_to(smoke), "Smoke artifact escapes its run directory")
        require(hashlib.sha256(evidence.bytes(path)).hexdigest() == checksum,
                "Audited smoke artifact changed: " + name)

    failed_records = [record for record in records if record["status"] == "failed"]
    require(Counter(record["status"] for record in records) == {"ok": 2160, "failed": 134},
            "Unexpected terminal sample statuses")
    require(summary["failures"] == [{key: record[key] for key in
            ("repository", "issue_id", "error_type", "error")} for record in failed_records],
            "Failure list in summary differs from sample records")
    details, overlong = [], []
    for position, record in enumerate(records, 1):
        require(record["position"] == position, "Sample ordering differs")
        if record["status"] != "failed":
            continue
        case = folder / "cases" / f"{position:04d}"
        artifacts = {p.name: evidence.read(p) for p in sorted(case.glob("*.json"))}
        require(artifacts["record.json"] == record and record["error_type"] == "SampleFailure"
                and record["model_calls"] == 2 and "result.json" not in artifacts
                and "retrieval.json" not in artifacts, "Failed case state is inconsistent")
        error = artifacts["error.json"]
        require(all(error.get(key) == record.get(key) for key in
                    ("position", "dataset_row", "repository", "issue_id", "before_fix_sha",
                     "status", "error_type", "error")), "Error artifact and sample record differ")
        require(error["traceback"].endswith("SampleFailure: " + record["error"] + "\n"),
                "Saved exception does not match the declared sample failure")
        require(record["error"] in (GENERATION_ERROR, EMBEDDING_ERROR), "Unrecognized failure cause")
        call1, call2 = artifacts["call_001.json"], artifacts["call_002.json"]
        verify_call(call1, "files", 300, generation, config, failed=False)
        verify_call(call2, "irrelevant", 2048, generation, config,
                    failed=record["error"] == GENERATION_ERROR)
        inputs = artifacts["inputs.json"]
        require(inputs["source_commit"] == record["before_fix_sha"], "Failed-case source identity differs")
        pool = [entry["file_path"] for entry in inputs["candidate_files"]]
        require(artifacts["file_localization.json"]["raw_response"] == call1["response"]
                and artifacts["file_localization.json"]["ranking"] ==
                list(dict.fromkeys(line for line in call1["response"].strip().split("\n") if line in set(pool))),
                "Preceding file-localization artifact differs from original response")
        detail = {key: record[key] for key in ("position", "dataset_row", "repository", "issue_id", "error")}
        if record["error"] == GENERATION_ERROR:
            require("irrelevant.json" not in artifacts, "Failed generation has a parsed success artifact")
            detail.update(category="generation_output_budget", stage="irrelevant", budget=2048,
                          completion_tokens=call2["output_tokens"], finish_reason="length",
                          original_response_sha256=call2["response_sha256"])
        else:
            irrelevant = artifacts["irrelevant.json"]
            prefixes = [line for line in call2["response"].strip().split("\n")
                        if line.endswith("/") or line.endswith(".py")]
            retained = [path for path in pool if not any(path.startswith(prefix) for prefix in prefixes)]
            require(irrelevant["raw_response"] == call2["response"]
                    and irrelevant["retained_files"] == retained and bool(retained),
                    "Embedding failure lacks a nonempty completed filtering branch")
            overlong.append((inputs["query"], detail))
        details.append(detail)
    require(len(failed_records) == 134 and len(overlong) == 4,
            "Failure counts differ from the declared 130 generation and four embedding failures")

    cache = project / config["embedding"]["cache_dir"] / digest(embedding)
    require(evidence.read(cache / "identity.json") == embedding, "Embedding cache identity differs")
    length_errors = [json.loads(line) for line in evidence.bytes(cache / "length_errors.jsonl").splitlines()]
    require(len(length_errors) == 4 and all(len(item["inputs"]) == 1 for item in length_errors),
            "Unexpected embedding length-failure evidence")
    lengths = {item["inputs"][0]["text_sha256"]: item["inputs"][0] for item in length_errors}
    require(len(lengths) == 4, "Duplicate embedding length-failure evidence")
    tokenizer_path = project / embedding["model_path"]
    tokenizer_names = ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                       "special_tokens_map.json", "added_tokens.json")
    for name in tokenizer_names:
        path = tokenizer_path / name
        if path.exists() or name in embedding["files_sha256"]:
            require(name in embedding["files_sha256"] and hashlib.sha256(evidence.bytes(path)).hexdigest()
                    == embedding["files_sha256"][name], "Frozen tokenizer asset differs: " + name)
    require(version("transformers") == embedding["transformers"]
            and version("tokenizers") == embedding["tokenizers"], "Tokenizer dependency versions differ")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True,
                                              trust_remote_code=False, padding_side="left")
    tokenizer.model_max_length = 10**9
    for query, detail in overlong:
        text = "Instruct: " + embedding["query_instruction"] + "\nQuery: " + query
        key = hashlib.sha256(text.encode()).hexdigest()
        tokens = len(tokenizer(text, padding=False, truncation=False, add_special_tokens=True)["input_ids"])
        require(tokens > embedding["max_tokens"] == 8192 and key in lengths,
                "Declared embedding overflow is not reproduced")
        require(lengths[key] == {"text_sha256": key, "original_tokens": tokens, "used_tokens": tokens,
                "max_tokens": 8192, "truncated": False, "cache_hit": False, "over_budget": True},
                "Recounted query length differs from the original embedding failure evidence")
        detail.update(category="embedding_query_token_budget", text_sha256=key,
                      independently_counted_tokens=tokens, max_tokens=8192,
                      tokenizer_recount_matches_original=True)

    evidence.unchanged()
    require(case_inventory(folder) == inventory and case_inventory(smoke) == smoke_inventory,
            "Case artifact inventory changed during supplementary verification")
    result = {"status": "passed", "scope": "supplementary failure and smoke-gate verification only",
              "does_not_replace_full_independent_audit": True,
              "verified_at": datetime.now(timezone.utc).isoformat(), "run": str(folder),
              "identity_sha256": provenance["identity_sha256"], "selected_samples": 2294,
              "failed_samples_verified": 134, "generation_output_budget_failures": 130,
              "embedding_query_token_budget_failures": 4,
              "smoke_gate_and_artifact_checksums_verified": True, "retry_artifacts": 0,
              "audit_inference_calls": 0, "network_requests": 0,
              "script_sha256": script_sha256, "input_sha256": evidence.hashes,
              "case_inventory_sha256": digest(inventory),
              "smoke_case_inventory_sha256": digest(smoke_inventory), "failures": details}
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, prefix=".failure_verification-",
                                     suffix=".tmp", delete=False, encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(output)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--output", type=Path, help="Separate supplementary verification output")
    arguments = parser.parse_args()
    result = audit(arguments.project, arguments.project / arguments.run, output=arguments.output)
    print(json.dumps({key: value for key, value in result.items() if key not in ("input_sha256", "failures")},
                     ensure_ascii=False, indent=2))
