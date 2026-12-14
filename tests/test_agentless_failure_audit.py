"""Failure verification requires original evidence for an exhausted completion."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "agentless_failure_audit", PROJECT / "scripts/analysis/audit_agentless_failures.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class AgentlessFailureAuditTests(unittest.TestCase):
    def setUp(self):
        self.generation = {"model_alias": "local-test-model", "model_sha256": "frozen-test-weights"}
        self.config = {"max_context_tokens": 32768}

    def call_record(self, *, stage="irrelevant", failed=True):
        budget = 2048 if stage == "irrelevant" else 300
        output_tokens = budget if failed else 12
        messages = [{"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "A bug report and repository tree."}]
        request = {"messages": messages, "stage": stage, "max_new_tokens": budget,
                   "temperature": 0, "identity": audit.digest(self.generation)}
        payload = {"model": self.generation["model_alias"], "messages": messages,
                   "max_tokens": budget, "temperature": 0, "seed": 42, "stream": False,
                   "top_k": 0, "top_p": 1, "min_p": 0, "repeat_penalty": 1.0,
                   "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}}
        response = {"model": self.generation["model_alias"],
                    "choices": [{"finish_reason": "length" if failed else "stop",
                                 "message": {"role": "assistant", "content": "pkg/source.py"}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": output_tokens,
                              "total_tokens": 100 + output_tokens}}
        record = {"request": request, "payload": payload,
                  "status": "failed" if failed else "ok", "server_response": response,
                  "input_tokens": 100, "output_tokens": output_tokens, "elapsed_seconds": 0.5}
        if failed:
            record.update(error_type="SampleFailure", error=audit.GENERATION_ERROR)
        else:
            record["response"] = "pkg/source.py"
        self.refresh_hashes(record)
        return record

    @staticmethod
    def refresh_hashes(record):
        # Recomputed checksums ensure the negative cases test semantic evidence,
        # including records whose altered contents have internally valid hashes.
        record["request_sha256"] = audit.digest(record["request"])
        record["response_sha256"] = audit.digest(record["server_response"])

    def verify_failure(self, record):
        self.refresh_hashes(record)
        audit.verify_call(record, "irrelevant", 2048, self.generation, self.config, failed=True)

    def test_original_exhausted_completion_is_accepted(self):
        self.verify_failure(self.call_record())

    def test_successful_preceding_file_call_is_accepted(self):
        record = self.call_record(stage="files", failed=False)
        audit.verify_call(record, "files", 300, self.generation, self.config, failed=False)

    def test_success_status_cannot_claim_a_failed_completion(self):
        record = self.call_record()
        record["status"] = "ok"
        with self.assertRaisesRegex(ValueError, "Declared generation failure"):
            self.verify_failure(record)

    def test_failure_cannot_be_moved_to_the_file_stage(self):
        record = self.call_record()
        record["request"]["stage"] = "files"
        with self.assertRaisesRegex(ValueError, "Call stage"):
            self.verify_failure(record)

    def test_actual_payload_budget_must_match_the_frozen_budget(self):
        record = self.call_record()
        record["payload"]["max_tokens"] = 300
        with self.assertRaisesRegex(ValueError, "Original payload"):
            self.verify_failure(record)

    def test_infrastructure_error_cannot_be_counted_as_sample_failure(self):
        record = self.call_record()
        record["error_type"] = "RuntimeError"
        with self.assertRaisesRegex(ValueError, "Declared generation failure"):
            self.verify_failure(record)

    def test_error_reason_must_describe_the_exhausted_budget(self):
        record = self.call_record()
        record["error"] = "transport failure"
        with self.assertRaisesRegex(ValueError, "Declared generation failure"):
            self.verify_failure(record)

    def test_successful_finish_reason_cannot_support_budget_failure(self):
        record = self.call_record()
        record["server_response"]["choices"][0]["finish_reason"] = "stop"
        with self.assertRaisesRegex(ValueError, "Declared generation failure"):
            self.verify_failure(record)

    def test_length_finish_reason_alone_does_not_prove_budget_exhaustion(self):
        record = self.call_record()
        record["output_tokens"] = 2047
        record["server_response"]["usage"].update(completion_tokens=2047, total_tokens=2147)
        with self.assertRaisesRegex(ValueError, "Declared generation failure"):
            self.verify_failure(record)

    def test_response_from_another_model_is_rejected(self):
        record = self.call_record()
        record["server_response"]["model"] = "other-model"
        with self.assertRaisesRegex(ValueError, "Response model"):
            self.verify_failure(record)

    def test_separate_verification_path_preserves_published_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run, recheck = root / "run", root / "recheck"
            run.mkdir()
            recheck.mkdir()
            published = run / "failure_verification.json"
            published.write_text("published receipt")
            output = audit.verification_path(run, recheck / "failures.json")
            self.assertEqual(output, recheck / "failures.json")
            self.assertEqual(published.read_text(), "published receipt")
            self.assertFalse(output.exists())

    def test_supplement_output_cannot_overwrite_experiment_or_full_verification(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            for name in ["summary.json", "provenance.json", "samples.json", "selection.json",
                         "effective_config.json", "verification.json", "cases/0001/result.json",
                         "implementation/agentless.py"]:
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "overwrite"):
                    audit.verification_path(run, run / name)


if __name__ == "__main__":
    unittest.main()
