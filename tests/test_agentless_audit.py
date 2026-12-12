"""Audit checks reject protocol drift and preserve failed-case denominators."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
SPEC = importlib.util.spec_from_file_location(
    "audit_agentless", PROJECT / "scripts/analysis/audit_agentless.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class AgentlessAuditTests(unittest.TestCase):
    def gpu_evidence(self):
        manifest = {"model_layers": 37, "gpu_layers": 99, "gpu_only": True,
                    "cuda_visible_devices": "0", "command": ["server", "-ngl", "99", "-fa", "off",
                                                                "--cache-type-k", "f16", "--cache-type-v", "f16"],
                    "flash_attention": False, "kv_cache": "F16", "max_graph_splits": 2,
                    "gguf_sha256": "model", "server_sha256": "server"}
        generation = {"execution": "all_layers_gpu", "gpu_layers": 37,
                      "cuda_visible_devices": "0", "model_sha256": "model",
                      "server_sha256": "server", "flash_attention": False,
                      "kv_cache": "F16", "max_graph_splits": 2}
        embedding = {"device": "cuda:1"}
        proof = {"status": "verified", "pid": 99999999, "offloaded_layers": 37,
                 "total_layers": 37, "model_sha256": "model", "server_sha256": "server",
                 "flash_attention": False, "kv_cache": "F16", "graph_splits": 2,
                 "gpu_processes": ["99999999, GPU-example, 7000 MiB"]}
        process = {"pid": 99999999, "command": list(manifest["command"])}
        return manifest, generation, embedding, dict(embedding), proof, process

    def gpu_log(self, splits=2, flash="disabled"):
        return ("load_tensors: offloaded 37/37 layers to GPU\n"
                f"llama_context: flash_attn = {flash}\n"
                "llama_kv_cache: CUDA0 KV buffer size = 4608.00 MiB\n"
                "llama_kv_cache: size = 4608.00 MiB, K (f16): 2304.00 MiB, V (f16): 2304.00 MiB\n"
                f"sched_reserve: graph splits = {splits}\n")

    def test_gpu_audit_accepts_saved_evidence_after_server_has_stopped(self):
        values = self.gpu_evidence()
        result = audit.validate_gpu_evidence(*values, self.gpu_log(), 37)
        self.assertEqual(result["embedding_device"], "cuda:1")
        self.assertEqual(result["graph_splits"], 2)
        self.assertFalse(result["live_process_required_for_post_run_audit"])

    def test_gpu_audit_rejects_partial_offload_even_if_one_gpu_layer_was_requested(self):
        values = list(self.gpu_evidence())
        values[0]["gpu_layers"] = 1
        with self.assertRaisesRegex(ValueError, "all model layers"):
            audit.validate_gpu_evidence(*values, "offloaded 1/37 layers to GPU", 37)

    def test_gpu_audit_rejects_cpu_embedding_and_mismatched_cuda_identity(self):
        for device in ("cpu", "cuda:0"):
            values = list(self.gpu_evidence())
            values[2]["device"] = device
            with self.subTest(device=device), self.assertRaisesRegex(ValueError, "Embedding identity"):
                audit.validate_gpu_evidence(*values, "offloaded 37/37 layers to GPU", 37)

    def test_gpu_audit_requires_actual_offload_log_and_matching_launch_pid(self):
        values = list(self.gpu_evidence())
        with self.assertRaisesRegex(ValueError, "startup log"):
            audit.validate_gpu_evidence(*values, "offloaded 36/37 layers to GPU", 37)
        values[5]["pid"] = 99
        with self.assertRaisesRegex(ValueError, "launch identity"):
            audit.validate_gpu_evidence(*values, "offloaded 37/37 layers to GPU", 37)

    def test_gpu_audit_rejects_cpu_attention_fallback_despite_full_layer_offload(self):
        values = list(self.gpu_evidence())
        values[4]["graph_splits"] = 74
        with self.assertRaisesRegex(ValueError, "CPU attention fallback"):
            audit.validate_gpu_evidence(*values, self.gpu_log(splits=74), 37)

    def test_gpu_audit_rejects_false_graph_proof_and_stale_startup_evidence(self):
        values = self.gpu_evidence()
        with self.assertRaisesRegex(ValueError, "graph placement"):
            audit.validate_gpu_evidence(*values, self.gpu_log(splits=74), 37)
        log = self.gpu_log() + "load_tensors: offloaded 37/37 layers to GPU\n"
        with self.assertRaisesRegex(ValueError, "latest startup log"):
            audit.validate_gpu_evidence(*values, log, 37)

    def test_gpu_audit_rejects_quantized_kv_or_flash_attention_even_with_small_graph(self):
        for field, value in (("kv_cache", "Q8_0"), ("flash_attention", True), ("max_graph_splits", 74)):
            values = list(self.gpu_evidence())
            values[0][field] = value
            values[1][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "attention/KV policy"):
                audit.validate_gpu_evidence(*values, self.gpu_log(), 37)

    def test_gpu_audit_rejects_command_disagreeing_with_manifest_attention_policy(self):
        values = list(self.gpu_evidence())
        position = values[0]["command"].index("-fa") + 1
        values[0]["command"][position] = "on"
        values[5]["command"][position] = "on"
        with self.assertRaisesRegex(ValueError, "attention/KV command"):
            audit.validate_gpu_evidence(*values, self.gpu_log(), 37)

    def test_gpu_audit_rejects_enabled_flash_in_real_log(self):
        with self.assertRaisesRegex(ValueError, "latest startup log"):
            audit.validate_gpu_evidence(*self.gpu_evidence(), self.gpu_log(flash="enabled"), 37)

    def test_gpu_audit_rejects_disabled_kv_offload_flag(self):
        for option in ("--no-kv-offload", "-nkvo"):
            values = list(self.gpu_evidence())
            values[0]["command"].append(option)
            values[5]["command"].append(option)
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, "disables GPU KV"):
                audit.validate_gpu_evidence(*values, self.gpu_log(), 37)

    def test_gpu_audit_requires_gpu_f16_kv_log_in_addition_to_two_graph_splits(self):
        logs = [self.gpu_log().replace("CUDA0 KV", "CPU KV"),
                self.gpu_log().replace("K (f16)", "K (q8_0)"),
                self.gpu_log() + "llama_kv_cache: CPU KV buffer size = 128.00 MiB\n"]
        for log in logs:
            with self.subTest(log=log), self.assertRaisesRegex(ValueError, "GPU-resident F16"):
                audit.validate_gpu_evidence(*self.gpu_evidence(), log, 37)

    def generation_record(self):
        generation = {"model_alias": "agentless-local-qwen3-8b", "model_sha256": "frozen-weights"}
        messages = [{"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "Report and frozen source tree"}]
        request = {"messages": messages, "stage": "files", "max_new_tokens": 300,
                   "temperature": 0, "identity": audit.digest(generation)}
        payload = {"model": generation["model_alias"], "messages": messages,
                   "max_tokens": 300, "temperature": 0, "seed": 42, "stream": False,
                   "top_k": 0, "top_p": 1, "min_p": 0, "repeat_penalty": 1.0,
                   "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}}
        raw = "```\npkg/fix.py\n```"
        record = {"request": request, "request_sha256": audit.digest(request),
                  "payload": payload, "elapsed_seconds": 1.2, "status": "ok",
                  "input_tokens": 50, "output_tokens": 10, "response": raw,
                  "server_response": {"choices": [{"finish_reason": "stop",
                                                    "message": {"role": "assistant", "content": raw}}],
                                      "usage": {"prompt_tokens": 50, "completion_tokens": 10,
                                                "total_tokens": 60}}}
        record["response_sha256"] = audit.digest(record["server_response"])
        return record, messages, generation

    def verify(self, record, messages, generation):
        return audit.validate_generation(record, messages, "files", 300, generation,
                                         {"max_context_tokens": 32768})

    def test_original_model_call_can_be_verified_without_service_or_weights(self):
        record, messages, generation = self.generation_record()
        raw, usage = self.verify(record, messages, generation)
        self.assertEqual(raw, record["response"])
        self.assertEqual(usage["calls"], 1)

    def test_extra_gold_in_actual_payload_is_detected_even_with_untouched_request(self):
        record, messages, generation = self.generation_record()
        record = copy.deepcopy(record)
        record["payload"]["messages"] = messages + [{"role": "user", "content": "gold: pkg/fix.py"}]
        with self.assertRaisesRegex(ValueError, "payload"):
            self.verify(record, messages, generation)

    def test_changed_response_cannot_pass_by_only_rewriting_parsed_paths(self):
        record, messages, generation = self.generation_record()
        record["response"] = "other.py"
        with self.assertRaisesRegex(ValueError, "raw response"):
            self.verify(record, messages, generation)

    def test_truncated_generation_is_not_a_successful_file_list(self):
        record, messages, generation = self.generation_record()
        record["server_response"]["choices"][0]["finish_reason"] = "length"
        record["response_sha256"] = audit.digest(record["server_response"])
        with self.assertRaisesRegex(ValueError, "Truncated"):
            self.verify(record, messages, generation)

    def test_extra_output_constraint_or_sampling_drift_is_detected(self):
        for field, value in (("response_format", {"type": "json_object"}),
                             ("seed", 43), ("top_p", 0.9)):
            record, messages, generation = self.generation_record()
            record["payload"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "payload"):
                self.verify(record, messages, generation)

    def test_request_hash_does_not_replace_source_prompt_reconstruction(self):
        record, messages, generation = self.generation_record()
        record["request"] = {**record["request"], "messages": [{"role": "user", "content": "altered"}]}
        record["request_sha256"] = audit.digest(record["request"])
        with self.assertRaisesRegex(ValueError, "source-only"):
            self.verify(record, messages, generation)

    def test_author_vote_merge_preserves_llm_tie_order_and_does_not_fill_top_ten(self):
        ranking = audit.independent_combine(["b.py", "a.py", "c.py", "unused.py"],
                                            ["x.py", "a.py", "y.py", "unused.py"])
        self.assertEqual(ranking, ["a.py", "b.py", "c.py", "x.py", "y.py"])
        self.assertNotIn("unused.py", ranking)

    def test_short_rankings_and_unretrievable_labels_keep_full_ap_denominator(self):
        metrics = audit.independent_metrics(["other.py", "fix.py", "fix.py"],
                                            ["fix.py", "missing.py"])
        self.assertEqual(metrics["average_precision_at_k"], 0.25)
        self.assertEqual(metrics["recall_at_k"], 0.5)
        self.assertEqual(metrics["reciprocal_rank_at_k"], 0.5)

    def test_failed_samples_are_zero_in_full_denominator(self):
        success = {"status": "ok", "metrics": audit.independent_metrics(["fix.py"], ["fix.py"]),
                   "missing_gold": []}
        failure = {"status": "failed", "repository": "org/repo", "issue_id": 2,
                   "error_type": "ValueError", "error": "invalid response"}
        summary = audit.aggregate_results([success, failure], 10, 2)
        self.assertEqual(summary["metrics"]["MAP@10"], 0.5)
        self.assertEqual(summary["metrics_successful_only"]["MAP@10"], 1.0)
        self.assertEqual(summary["failed_samples"], 1)

    def retrieval_fixture(self, root):
        from bug_localization.agentless_embedding import format_query
        identity = {"dimension": 2, "max_tokens": 8192, "query_instruction": "Find bug code"}
        fingerprint = audit.digest(identity)
        cache = root / fingerprint
        cache.mkdir()
        audit.write_json(cache / "identity.json", identity)
        database = sqlite3.connect(cache / "vectors.sqlite3")
        database.execute("CREATE TABLE vectors (key TEXT PRIMARY KEY,data BLOB,checksum TEXT,tokens INTEGER)")
        chunks = [{"file_path": "a.py", "text": "code A", "chunk_id": "a"},
                  {"file_path": "b.py", "text": "code B", "chunk_id": "b"}]
        query = "fix the broken return"
        query_text = format_query(query, identity["query_instruction"])
        texts = [c["text"] for c in chunks] + [query_text]
        vectors = [[1, 0], [0, 1], [0, 1]]
        token_audits = []
        for text, vector in zip(texts, vectors):
            key = hashlib.sha256(text.encode()).hexdigest()
            raw = np.asarray(vector, dtype="<f4").tobytes()
            database.execute("INSERT INTO vectors VALUES (?,?,?,?)",
                             (key, raw, hashlib.sha256(raw).hexdigest(), 5))
            token_audits.append({"text_sha256": key, "original_tokens": 5, "used_tokens": 5,
                                 "max_tokens": 8192, "truncated": False, "over_budget": False,
                                 "cache_hit": False})
        database.commit()
        database.close()
        query_audit = dict(token_audits[-1], embedding_text=query_text, embedding_identity=fingerprint)
        saved = {"embedding_identity": fingerprint, "cache_dir": str(cache),
                 "candidate_chunk_count": 2, "retrieval_chunk_limit": 100,
                 "documents": token_audits[:2], "query": query_audit,
                 "ranking": ["b.py", "a.py"], "ranked_chunks": [
                     {"rank": 1, "chunk_index": 1, "chunk_id": "b", "file_path": "b.py",
                      "text_sha256": token_audits[1]["text_sha256"], "score": 1.0},
                     {"rank": 2, "chunk_index": 0, "chunk_id": "a", "file_path": "a.py",
                      "text_sha256": token_audits[0]["text_sha256"], "score": 0.0}]}
        case = root / "case"
        case.mkdir()
        audit.write_json(case / "retrieval.json", saved)
        return identity, query, chunks, case, saved

    def test_retrieval_audit_recomputes_cosine_and_detects_swapped_ranking(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            identity, query, chunks, case, saved = self.retrieval_fixture(root)
            ranking = audit.audit_retrieval(root, {}, identity, case, query, chunks)
            self.assertEqual(ranking, ["b.py", "a.py"])
            saved["ranking"] = ["a.py", "b.py"]
            audit.write_json(case / "retrieval.json", saved)
            with self.assertRaisesRegex(ValueError, "CPU cosine"):
                audit.audit_retrieval(root, {}, identity, case, query, chunks)

    def test_retrieval_audit_rejects_falsified_tokens_despite_valid_vector_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            identity, query, chunks, case, saved = self.retrieval_fixture(root)
            saved["documents"][0].update(original_tokens=6, used_tokens=6)
            audit.write_json(case / "retrieval.json", saved)
            with self.assertRaisesRegex(ValueError, "Cached token count"):
                audit.audit_retrieval(root, {}, identity, case, query, chunks)

    def test_artifact_binding_detects_changed_response_and_new_hidden_case_json(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("provenance.json", "summary.json", "samples.json",
                         "selection.json", "effective_config.json"):
                audit.write_json(root / name, {})
            case = root / "cases/0001"
            case.mkdir(parents=True)
            audit.write_json(case / "call_001.json", {"response": "a.py"})
            initial = audit.artifact_checksums(root)
            audit.write_json(case / "call_001.json", {"response": "b.py"})
            self.assertNotEqual(initial, audit.artifact_checksums(root))
            audit.write_json(case / "call_001.json", {"response": "a.py"})
            audit.write_json(case / "unexpected.json", {"response": "b.py"})
            self.assertNotEqual(initial, audit.artifact_checksums(root))
            self.assertIn("cases/0001/unexpected.json", audit.artifact_checksums(root))

    def test_empty_author_retrieval_branch_preserves_model_branch_without_embedding(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            identity = {"dimension": 2, "max_tokens": 8192, "query_instruction": "Find bug code"}
            fingerprint = audit.digest(identity)
            cache = root / fingerprint
            cache.mkdir()
            audit.write_json(cache / "identity.json", identity)
            case = root / "case"
            case.mkdir()
            saved = {"embedding_identity": fingerprint, "cache_dir": str(cache),
                     "status": "empty_candidates", "candidate_chunk_count": 0,
                     "retrieval_chunk_limit": 100, "query": None, "documents": [],
                     "ranked_chunks": [], "ranking": [], "new_embeddings": 0, "cache_hits": 0}
            audit.write_json(case / "retrieval.json", saved)
            # No vectors.sqlite3 exists: validation must not request a query vector.
            retrieved = audit.audit_retrieval(root, {}, identity, case, "the report", [])
            self.assertEqual(retrieved, [])
            self.assertEqual(audit.independent_combine(["fix.py"], retrieved), ["fix.py"])
            self.assertEqual(audit.independent_metrics([], ["fix.py"])["average_precision_at_k"], 0)
            saved["new_embeddings"] = 1
            audit.write_json(case / "retrieval.json", saved)
            with self.assertRaisesRegex(ValueError, "fabricated"):
                audit.audit_retrieval(root, {}, identity, case, "the report", [])


if __name__ == "__main__":
    unittest.main()
