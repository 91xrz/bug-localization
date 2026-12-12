"""Independently audit LocAgent smoke artifacts without executing model output.

Graph pickles are hashed but never unpickled. The runner's evaluator and
upstream tool dispatcher are not imported. Failed predictions retain their
place in the metric denominator. Inconsistent artifacts cause a nonzero exit.
"""

import argparse
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys


PROJECT = Path(__file__).resolve().parents[2]
AUTHOR_COMMIT = "4935b557326c154bad8e8dcf3747cc8d32d1f387"
MODEL_REPO = "czlll/Qwen2.5-Coder-7B-CL"
MODEL_REVISION = "28e5a47fc0436a8bd18999262eea7e0464341c23"
DATASET_REVISION = "97f9af8814fe7eb15dcd9b2abaa9010e1eadda63"
DATASET_SHA256 = "008ac523001de665d3f1e4f4179587dcd68dd7b2f2d5bd878a5385e3e938b59d"
INSTANCE_IDS = ["psf__requests-1963", "psf__requests-2148"]
INPUT_FIELDS = {"instance_id", "repo", "base_commit", "problem_statement", "source_path", "dataset_row_index"}
MODEL_SHARDS = {
    "model-00001-of-00004.safetensors": "7ce1fdc92ee2288d6fca24d2e40057cbde0bfaf268ecdc2f0fa6ae3f1000b5a6",
    "model-00002-of-00004.safetensors": "294c51d366ce9835d133fba01699dcdfc6caaa18b831b7f97e7c7c1c962e40a2",
    "model-00003-of-00004.safetensors": "deb06fac5682cdd90fc725975f5be1c2b1a9d97f809a641768fc29814e1457d0",
    "model-00004-of-00004.safetensors": "5aa6e5cbe642377fd441fb4e60e83cca96b2bcd9820e245b9ea06d94653f17f2",
    "tokenizer.json": "fab42efe8d17406525a9154b728cf9e957629a8ed7ce997770efdd71128c6a1a",
}
HARD_LIMIT = "The Maximum number of interation has been reached, please generate your final output with required format and use <finish></finish> to exit."


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def source_inventory(root):
    return {path.relative_to(root).as_posix(): sha256(path)
            for path in sorted(root.rglob("*")) if path.is_file()}


def static_value(node, names):
    """A tiny literal interpreter for author constants, never Python eval/exec."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return names[node.id]
    if isinstance(node, (ast.List, ast.Tuple)):
        values = [static_value(item, names) for item in node.elts]
        return tuple(values) if isinstance(node, ast.Tuple) else values
    if isinstance(node, ast.Dict):
        return {static_value(k, names): static_value(v, names) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return static_value(node.left, names) + static_value(node.right, names)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -static_value(node.operand, names)
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in {
            "ChatCompletionToolParam", "ChatCompletionToolParamFunctionChunk"
        } and not node.args:
            return {kw.arg: static_value(kw.value, names) for kw in node.keywords}
        if (isinstance(node.func, ast.Attribute) and node.func.attr in {"strip", "lstrip"}
                and not node.args and not node.keywords):
            value = static_value(node.func.value, names)
            require(isinstance(value, str), "Only literal string stripping is supported")
            return value.strip() if node.func.attr == "strip" else value.lstrip()
    raise ValueError("Nonliteral author constant")


def author_constants(path):
    names = {}
    for node in ast.parse(Path(path).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                names[node.targets[0].id] = static_value(node.value, names)
            except (KeyError, ValueError, TypeError):
                pass
    return names


def author_protocol(upstream):
    runtime = upstream / "util/runtime"
    fn = author_constants(runtime / "function_calling.py")
    converter = author_constants(runtime / "fn_call_converter.py")
    content = author_constants(runtime / "content_tools.py")
    structure = author_constants(runtime / "structure_tools.py")
    finish = author_constants(runtime / "finish.py")
    prompts = author_constants(upstream / "util/prompts/pipelines/auto_search_prompt.py")
    general = author_constants(upstream / "util/prompts/general_prompt.py")
    tools = [finish["FinishTool"], content["SearchRepoTool"], content["SearchEntityTool"], structure["ExploreTreeStructure"]]
    return {"tools": tools, "system": fn["SYSTEM_PROMPT"], "suffix": converter["SYSTEM_PROMPT_SUFFIX_TEMPLATE"],
            "task": prompts["TASK_INSTRUECTION"], "reminder": prompts["FAKE_USER_MSG_FOR_LOC"],
            "problem": general["PR_TEMPLATE"], "stop": converter["STOP_WORDS"]}


def tool_description(tools):
    result = ""
    for i, tool in enumerate(tools, 1):
        fn = tool["function"]
        if i > 1:
            result += "\n"
        result += f"---- BEGIN FUNCTION #{i}: {fn['name']} ----\nDescription: {fn['description']}\n"
        if "parameters" in fn:
            result += "Parameters:\n"
            params = fn["parameters"]
            for j, (name, info) in enumerate(params.get("properties", {}).items(), 1):
                status = "required" if name in params.get("required", []) else "optional"
                description = info.get("description", "No description provided")
                if "enum" in info:
                    description += "\nAllowed values: [" + ", ".join(chr(96) + str(x) + chr(96) for x in info["enum"]) + "]"
                result += f"  ({j}) {name} ({info.get('type', 'string')}, {status}): {description}\n"
        else:
            result += "No parameters are required for this function.\n"
        result += f"---- END FUNCTION #{i} ----\n"
    return result


def wire_messages(messages, protocol):
    suffix = protocol["suffix"].format(description=tool_description(protocol["tools"]))
    result = []
    for message in messages:
        role, content = message["role"], message["content"]
        require(isinstance(content, str), "Only author text-message protocol is expected")
        if role == "system":
            content += suffix
        elif role == "tool":
            role, content = "user", f"EXECUTION RESULT of [{message['name']}]:\n" + content
        else:
            require(role in {"user", "assistant"}, "Unexpected canonical message role")
        result.append({"role": role, "content": content})
    return result


def initial_messages(record, protocol):
    lines = record["problem_statement"].strip().split("\n")
    task = protocol["task"].format(package_name=record["instance_id"].split("_")[0])
    task += protocol["problem"].format(title=lines[0], description="\n".join(lines[1:]).strip())
    task += "IMPORTANT: You should ONLY interact with the environment provided to you AND NEVER ASK FOR HUMAN HELP.\n"
    task += "Don't include any lambda functions!\nYou should NOT modify any files!\n"
    return [{"role": "system", "content": protocol["system"]}, {"role": "user", "content": task}]


def parse_response(raw, tools):
    """Mirror the pinned author's first-call text grammar; never execute text."""
    fixed = raw
    if raw.count("<function=") == 1:
        fixed = raw.rstrip() + "function>" if raw.endswith("</") else raw + "\n</function>"
    match = re.search(r"<function=([^>]+)>\n(.*?)</function>", fixed, re.DOTALL)
    if match:
        name, body = match.groups()
        fn = next((t["function"] for t in tools if t["function"]["name"] == name), None)
        require(fn is not None, "Unknown tool in raw response")
        schema = fn.get("parameters", {})
        properties, args = schema.get("properties", {}), {}
        for item in re.finditer(r"<parameter=([^>]+)>(.*?)</parameter>", body, re.DOTALL):
            key, value = item.group(1), item.group(2).strip()
            require(key in properties, "Unknown tool parameter")
            kind = properties[key].get("type", "string")
            if kind == "integer":
                value = int(value)
            elif kind == "array":
                value = json.loads(value.replace("'", '"'))
            if "enum" in properties[key]:
                require(value in properties[key]["enum"], "Tool enum value differs")
            args[key] = value
        require(set(schema.get("required", [])) <= set(args), "Missing required tool parameter")
        if name == "finish":
            thought = next(iter(args.values()), "")
            prefix = fixed.split("<function=")[0].strip()
            return "finish", (thought + "\n" + prefix if prefix else thought)
        return "tool", {"name": name, "arguments": args}
    finish = re.search(r"<finish>.*</finish>", raw, re.DOTALL)
    if finish:
        return "finish", raw.replace(finish.group(0), "").strip()
    return "message", None


def parse_files(raw, valid_files):
    """Independent file-only implementation of author's parse_raw_loc_output."""
    top_folders = list(dict.fromkeys(name.split("/")[0] for name in valid_files))
    found = []
    for line in raw.strip(chr(96) + " \n").strip().split("\n"):
        line = line.strip().strip(":").strip()
        if not line.endswith(".py"):
            continue
        match = re.search(r"[\w\./-]+\.py", line)
        if not match:
            continue
        path = match.group(0)
        starts = [path.index(folder + "/") for folder in top_folders if folder + "/" in path]
        if not starts:
            continue
        path = path[min(starts):]
        if path in valid_files and path not in found:
            found.append(path)
    return found


def fuse_files(samples):
    weights = {}
    for sample in samples:
        for rank, name in enumerate(sample, 1):
            weights[name] = weights.get(name, 0.0) + 1.0 / rank
    return sorted(weights, key=lambda path: weights[path], reverse=True)


def independent_metrics(predictions, gold):
    expected = {row["instance_id"]: set(row["gold_files"]) for row in gold}
    require(len(expected) == len(gold) and all(expected.values()), "Duplicate or empty gold")
    ids = [p["instance_id"] for p in predictions]
    require(ids and len(ids) == len(set(ids)) and set(ids) == set(expected), "Prediction/gold identities differ")
    totals, rows = Counter(), []
    for prediction in predictions:
        require(prediction["status"] in {"ok", "failed"}, "Unfinished prediction")
        ranked = prediction["ranked_files"] if prediction["status"] == "ok" else []
        require(len(ranked) == len(set(ranked)), "Duplicate ranked file")
        labels = expected[prediction["instance_id"]]
        relevant, precision_sum, first = 0, 0.0, None
        for rank, path in enumerate(ranked, 1):
            if path in labels:
                relevant += 1
                precision_sum += relevant / rank
                first = first or rank
        metrics = {"reciprocal_rank": 0.0 if first is None else 1.0 / first,
                   "average_precision": precision_sum / len(labels)}
        for k in (1, 3, 5):
            intersection = len(labels & set(ranked[:k]))
            metrics[f"hit_at_{k}"] = int(intersection > 0)
            metrics[f"all_gold_at_{k}"] = int(intersection == len(labels))
        totals.update(metrics)
        rows.append({"instance_id": prediction["instance_id"], "gold_files": sorted(labels),
                     "ranked_files": ranked, "status": prediction["status"], **metrics})
    return {"denominator": len(ids), "metrics": {k: v / len(ids) for k, v in totals.items()}, "per_instance": rows}


def compare_values(actual, expected, label):
    if isinstance(expected, dict):
        require(isinstance(actual, dict), label + ": expected a mapping")
        for key, value in expected.items():
            require(key in actual, label + ": missing " + key)
            compare_values(actual[key], value, label + "." + key)
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        require(isinstance(actual, (int, float)) and math.isfinite(actual)
                and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12), label + ": numeric mismatch")
    else:
        require(actual == expected, label + ": value mismatch")


def audit_data(project, config, run_manifest):
    import pyarrow.parquet as pq

    data_path = project / config["data_manifest"]
    data = read_json(data_path)
    require(sha256(data_path) == run_manifest["data_manifest_sha256"], "Data manifest changed since inference")
    require(data["dataset"] == "czlll/SWE-bench_Lite" and data["dataset_revision"] == DATASET_REVISION, "Dataset identity differs")
    require(sha256(data["dataset_file"]) == data["dataset_file_sha256"] == DATASET_SHA256, "Author Parquet hash differs")
    author_rows = pq.read_table(data["dataset_file"]).to_pylist()
    require(len(author_rows) == data["dataset_rows"] == 274, "Author dataset row count differs")
    records, gold = read_jsonl(project / config["records"]), read_jsonl(project / config["gold"])
    require(sha256(project / config["records"]) == data["records_sha256"] == run_manifest["records_sha256"], "Inference records hash differs")
    require(sha256(project / config["gold"]) == data["gold_sha256"], "Gold hash differs")
    require((project / config["records"]).resolve() != (project / config["gold"]).resolve(), "Gold and inference inputs are not separate")
    require([r["instance_id"] for r in records] == INSTANCE_IDS == data["instance_ids"], "Smoke instance list differs")
    first_requests = [r["instance_id"] for r in author_rows if r["repo"] == "psf/requests"][:2]
    require(first_requests == INSTANCE_IDS, "Claimed first-two-Requests selection is false")
    gold_by_id = {g["instance_id"]: g for g in gold}
    require(len(gold_by_id) == len(gold) == 2, "Gold contains unexpected duplicate or missing rows")
    inventories, valid_files = {}, {}
    samples = {s["instance_id"]: s for s in data["samples"]}
    for record in records:
        name = record["instance_id"]
        require(set(record) == INPUT_FIELDS, name + ": inference fields include unexpected information")
        row = author_rows[record["dataset_row_index"]]
        for key in ("instance_id", "repo", "base_commit", "problem_statement"):
            require(record[key] == row[key], name + ": author " + key + " differs")
        sample = samples[name]
        raw_path = data_path.parent / sample["author_row_path"]
        require(sha256(raw_path) == sample["author_row_sha256"] and read_json(raw_path) == row, name + ": original row audit differs")
        paths = list(dict.fromkeys(re.findall(r"(?m)^--- a/(.+)$", row["patch"])))
        require(paths and gold_by_id[name]["gold_files"] == paths == sample["gold_files"], name + ": patch-derived gold differs")
        require(gold_by_id[name]["base_commit"] == record["base_commit"], name + ": gold source revision differs")
        source = Path(record["source_path"])
        inventory = source_inventory(source)
        original_manifest = read_json(source.parent / "snapshot.json")
        require(original_manifest["files"] == inventory and original_manifest["commit"] == record["base_commit"]
                and original_manifest["repository"] == record["repo"], name + ": pinned source identity/inventory differs")
        inventory_path = data_path.parent / sample["source_inventory_path"]
        require(sha256(inventory_path) == sample["source_inventory_sha256"]
                and read_json(inventory_path) == inventory, name + ": data source inventory differs")
        require(all(path in inventory for path in paths), name + ": gold does not exist before the fix")
        inventories[name] = inventory
        valid = []
        for path in inventory:
            if not path.endswith(".py") or any(skip in str(Path(path).parent) for skip in (".github", ".git")):
                continue
            if (source / path).is_symlink():
                continue
            try:
                (source / path).read_text(encoding="utf-8")
                valid.append(path)
            except UnicodeDecodeError:
                pass
        valid_files[name] = valid
    return records, gold, inventories, valid_files


def audit_model(project, config, run_manifest):
    identity = run_manifest["model"]
    server_path = project / config["server_manifest"]
    require(server_path.resolve() == Path(identity["server_manifest"]).resolve(), "Server manifest path differs")
    require(sha256(server_path) == identity["server_manifest_sha256"], "Server manifest changed")
    server = read_json(server_path)
    require(server["source_repository"] == MODEL_REPO and server["source_revision"] == identity["source_revision"] == MODEL_REVISION,
            "Expected pinned author CL 7B model")
    require(server["quantization"] == "Q4_K_M", "Model quantization identity differs")
    require(server["model_alias"] == identity["model_alias"], "Model alias differs")
    require(sha256(server["gguf_path"]) == server["gguf_sha256"] == identity["gguf_sha256"], "Inference model bytes differ")
    require(sha256(server["server_binary"]) == server["server_sha256"], "Inference server binary differs")
    source = project / ".runtime/locagent/model-hf"
    source_manifest = read_json(source / "manifest.json")
    require(source_manifest["repository"] == MODEL_REPO and source_manifest["revision"] == MODEL_REVISION, "Original model identity differs")
    require(source_manifest["files_sha256"] == server["source_files_sha256"], "Converted model source map differs")
    for filename, expected in source_manifest["files_sha256"].items():
        require(sha256(source / filename) == expected, "Author model file hash differs: " + filename)
    for filename, expected in MODEL_SHARDS.items():
        require(source_manifest["files_sha256"].get(filename) == expected, "Pinned HF model LFS checksum differs: " + filename)
    require(server["context"] == config["max_context_tokens"] and server["slots"] == 1, "Server context/slot protocol differs")
    require(server["no_context_shift"] is True, "Context shifting was not disabled")
    return {"repository": MODEL_REPO, "revision": MODEL_REVISION, "quantization": server["quantization"],
            "gguf_sha256": server["gguf_sha256"], "verified_source_files": len(source_manifest["files_sha256"])}


def audit_trajectory(folder, record, config, protocol, model_alias, valid_files):
    trajectory = read_json(folder / "trajectory.json")
    require(trajectory["tools"] == protocol["tools"], "Tool schemas differ from pinned author")
    require(trajectory["status"] in {"ok", "failed"}, "Unfinished trajectory")
    steps, sample = trajectory["steps"], trajectory["sample"]
    require(1 <= steps <= config["max_steps"], "Invalid interaction count")
    call_paths = sorted(folder.glob("call_*.json"))
    require([p.name for p in call_paths] == [f"call_{s:03d}.json" for s in range(1, steps + 1)], "Missing or extra model-call artifact")
    events, observed_events = trajectory["tool_calls"], []
    parse_errors = {error["step"]: error for error in trajectory.get("parse_errors", [])}
    require(len(parse_errors) == len(trajectory.get("parse_errors", [])), "Duplicate parser error step")
    messages = initial_messages(record, protocol)
    finished, final_output, observed_parse_errors, responses = False, "", set(), 0
    for step, path in enumerate(call_paths, 1):
        if step == config["max_steps"]:
            messages.append({"role": "user", "content": HARD_LIMIT})
        call = read_json(path)
        payload = call["payload"]
        require(call["request_sha256"] == digest(payload), f"{path.name}: request hash differs")
        compare_values(payload, {
            "model": model_alias, "messages": wire_messages(messages, protocol),
            "temperature": config["temperature"], "top_p": 0.8, "top_k": 0, "min_p": 0,
            "repeat_penalty": 1.05, "repeat_last_n": config["max_context_tokens"],
            "seed": config["seed"] + sample * 100 + step, "stop": protocol["stop"],
            "max_tokens": config["max_new_tokens"], "stream": False, "cache_prompt": True,
        }, path.name + ".payload")
        system = payload["messages"][0]["content"]
        require(system.count("You have access to the following functions:") == 1, "Tool descriptions duplicated in system prompt")
        for number, tool in enumerate(protocol["tools"], 1):
            require(system.count(f"---- BEGIN FUNCTION #{number}: {tool['function']['name']} ----") == 1,
                    "Tool definition multiplicity differs")
        if "server_response" in call:
            response = call["server_response"]
            require(call["response_sha256"] == digest(response), f"{path.name}: response hash differs")
            require(response.get("model") == model_alias, f"{path.name}: response model differs")
            require(bool(response.get("id")), f"{path.name}: missing server response identity")
            if call["status"] == "ok":
                require(response.get("usage", {}).get("completion_tokens", 0) > 0,
                        f"{path.name}: no evidence of generated tokens")
            responses += 1
        if call["status"] != "ok":
            require(call["status"] == "failed" and trajectory["status"] == "failed" and step == steps,
                    "Failed call is not the last step of a failed trajectory")
            break
        require("server_response" in call, "Successful call has no raw server response")
        require(isinstance(call.get("input_tokens"), int) and call["input_tokens"] > 0
                and call["input_tokens"] + config["max_new_tokens"] <= config["max_context_tokens"], "Context budget differs")
        require(re.fullmatch("[0-9a-f]{64}", call.get("rendered_prompt_sha256", "")) is not None, "No rendered prompt hash")
        choice = response["choices"][0]
        require(choice["finish_reason"] == "stop" and not response.get("truncated"), "Truncated call recorded successful")
        raw = choice["message"].get("content")
        require(isinstance(raw, str) and raw and not choice["message"].get("tool_calls"), "Unexpected response wire format")
        messages.append({"role": "assistant", "content": raw})
        try:
            kind, value = parse_response(raw, protocol["tools"])
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            require(step in parse_errors, "Unrecorded invalid function-call response")
            messages.append({"role": "user", "content": "OBSERVATION:\nInvalid function call: " + parse_errors[step]["error"]})
            observed_parse_errors.add(step)
            continue
        require(step not in parse_errors, "Valid response recorded as parser error")
        if kind == "finish":
            require(step == steps and trajectory["status"] == "ok", "Finish response does not terminate successful trajectory")
            finished, final_output = True, value
            break
        if kind == "message":
            messages.append({"role": "user", "content": protocol["reminder"]})
            continue
        step_events = [event for event in events if event["step"] == step]
        require(len(step_events) == 1, "Author first-call grammar requires exactly one tool event")
        event = step_events[0]
        require(event["ordinal"] == 0 and event["name"] == value["name"] and event["arguments"] == value["arguments"],
                "Tool event does not match raw response arguments")
        require(event["status"] in {"ok", "error"} and isinstance(event["observation"], str), "Incomplete tool observation")
        require(read_json(folder / f"tool_{step:03d}_00.json") == event, "Independent tool event artifact differs")
        observed_events.append(event)
        messages.append({"role": "tool", "name": event["name"], "tool_call_id": "toolu_01",
                         "content": "OBSERVATION:\n" + event["observation"]})
    require(messages == trajectory["messages"], "Canonical messages are not exactly reproducible from raw calls/events")
    require(observed_events == events and observed_parse_errors == set(parse_errors), "Extra/missing tool or parser events")
    require(len(list(folder.glob("tool_*.json"))) == len(events), "Missing or extra tool event files")
    require(final_output == trajectory["final_output"], "Saved final output differs from raw author finish parsing")
    require(finished == (trajectory["status"] == "ok"), "Trajectory finish/status mismatch")
    return {"sample": sample, "status": trajectory["status"], "final_output": final_output,
            "parsed_files": parse_files(final_output, valid_files) if finished and final_output.strip() else [],
            "steps": steps, "model_responses": responses, "tool_calls": len(events),
            "tool_errors": sum(event["status"] != "ok" for event in events), "parse_errors": len(parse_errors)}


def audit(run_dir, project=PROJECT):
    project, run_dir = Path(project).resolve(), Path(run_dir).resolve()
    report = {"status": "failed", "run_dir": str(run_dir), "checks": [], "errors": [],
              "scope": "Exactly two Requests bugs; functional smoke only, not representative or a paper-score reproduction",
              "audit_method": "Independent literal protocol parsing, source/model hashes and full-denominator metric recomputation; no model output execution or graph unpickling"}
    try:
        manifest = read_json(run_dir / "manifest.json")
        config = manifest["config"]
        require(manifest["author_commit"] == AUTHOR_COMMIT, "LocAgent author commit differs")
        require(digest(config) == manifest["config_sha256"], "Run config hash differs")
        require(sha256(project / "src/bug_localization/locagent.py") == manifest["adapter_sha256"], "Inference adapter changed since run")
        require(set(manifest["prediction_inputs"]) == INPUT_FIELDS, "Manifest input allowlist differs")
        upstream = project / config["author_checkout"]
        head = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
        require(head == AUTHOR_COMMIT and not subprocess.check_output(["git", "-C", str(upstream), "diff", "HEAD", "--"]),
                "Author source checkout is not the pinned clean revision")
        protocol = author_protocol(upstream)
        report["checks"].append("pinned author source, adapter, config and literal prompt/tool definitions")
        records, gold, inventories, valid_files = audit_data(project, config, manifest)
        report["checks"].append("original author reports, fixed commits, first-two-Requests selection, separate gold and full source inventories")
        report["model"] = audit_model(project, config, manifest)
        report["checks"].append("author 7B model revision, original source weights, tokenizer, quantized model and server binary hashes")
        predictions = read_jsonl(run_dir / "predictions.jsonl")
        require([p["instance_id"] for p in predictions] == [r["instance_id"] for r in records], "Scheduled denominator/order differs")
        sample_audits = []
        for record, prediction in zip(records, predictions):
            name = record["instance_id"]
            folder = run_dir / name
            require(read_json(folder / "prediction.json") == prediction, name + ": per-instance prediction differs")
            proof = read_json(folder / "source_graph.json")
            compare_values(proof, {"instance_id": name, "base_commit": record["base_commit"],
                "source_path": str(Path(record["source_path"]).resolve()),
                "source_inventory_sha256": digest(inventories[name]), "source_files": len(inventories[name])}, name + ".graph")
            require(proof["graph_sha256"] == sha256(run_dir / "indexes/graph" / (name + ".pkl")), name + ": graph bytes differ")
            require(proof["graph_nodes"] > 0 and proof["graph_edges"] > 0 and proof["node_types"]["file"] == len(valid_files[name]),
                    name + ": graph coverage/counts differ")
            sample_dirs = sorted(folder.glob("sample_*"))
            require([p.name for p in sample_dirs] == [f"sample_{i:02d}" for i in range(config["num_samples"])], name + ": sample count differs")
            samples = [audit_trajectory(path, record, config, protocol, manifest["model"]["model_alias"], valid_files[name]) for path in sample_dirs]
            require([s["sample"] for s in samples] == list(range(config["num_samples"])), name + ": sample identities differ")
            successful = [s for s in samples if s["status"] == "ok" and s["final_output"].strip()]
            valid = sum(bool(s["parsed_files"]) for s in successful)
            expected = {"base_commit": record["base_commit"], "status": "ok" if valid == config["num_samples"] else "failed",
                        "ranked_files": fuse_files([s["parsed_files"] for s in successful]),
                        "successful_trajectories": len(successful), "valid_trajectories": valid,
                        **{key: sum(s[key] for s in samples) for key in ("tool_calls", "tool_errors", "parse_errors")}}
            compare_values(prediction, expected, name + ".prediction")
            sample_audits.append({"instance_id": name, "samples": samples, "verified_ranked_files": expected["ranked_files"]})
        report["trajectories"] = sample_audits
        report["checks"].append("raw API request/response hashes, exact canonical history, original tool schemas, complete tool events and single insertion of tool descriptions")
        report["checks"].append("raw finish parsing, independent file parser and reciprocal-rank sample fusion")
        metrics = independent_metrics(predictions, gold)
        compare_values(read_json(run_dir / "evaluation.json"), metrics, "evaluation")
        summary_expected = {**metrics, "instances": len(records), "successful_instances": sum(p["status"] == "ok" for p in predictions),
                            "requested_trajectories": len(records) * config["num_samples"],
                            "successful_trajectories": sum(p["successful_trajectories"] for p in predictions),
                            "valid_trajectories": sum(p["valid_trajectories"] for p in predictions),
                            **{key: sum(p[key] for p in predictions) for key in ("tool_calls", "tool_errors", "parse_errors")}}
        compare_values(read_json(run_dir / "summary.json"), summary_expected, "summary")
        report["independent_evaluation"] = metrics
        report["smoke_passed"] = (
            summary_expected["successful_instances"] == len(records)
            and summary_expected["tool_errors"] == 0
            and summary_expected["tool_calls"] > 0
        )
        report["status_note"] = "passed certifies artifact consistency; smoke_passed separately reports completion of every requested trajectory"
        report["checks"].append("independently recomputed Hit@1/3/5, all-gold coverage, MRR and AP with every scheduled failure counted as zero")
        report["status"] = "passed"
    except Exception as error:
        report["errors"].append({"type": type(error).__name__, "message": str(error)})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()
    result = audit(args.run_dir)
    target = args.audit_output or args.run_dir / "audit.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)
    print(json.dumps({"status": result["status"], "audit": str(target.resolve()),
                      "checks": len(result["checks"]), "errors": result["errors"]}, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
