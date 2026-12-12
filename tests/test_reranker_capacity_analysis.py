"""Meaningful independent-evaluator checks, without any model/GPU inference."""
import contextlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("capacity_analysis", ROOT / "scripts/analysis/analyze_reranker_capacity500.py")
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def score(value=0.):
    return {"score": value, "probability": 1 / (1 + math.exp(-value)), "input_tokens": 100}


def fixture(position=1, count=12, blocks=None):
    failed = position == 308
    meta = {"position": position, "dataset_row": position,
            "repository": "test/project" + str(position % 3), "issue_id": position,
            "before_fix_sha": "test-source", "query_sha256": "test-query", "labels_sha256": "test-labels"}
    paths = [f"file{i:02d}.py" for i in range(count)] if not failed else []
    docs = [{"chunk_id": f"chunk{i:03d}", "file_path": paths[i % count], "embedding_text": "test-code"}
            for i in range(blocks or count)] if paths else []
    inp = {**meta, "status": "failed" if failed else "ok", "query": "bug report" if paths else "",
           "new_order": paths, "documents": docs, "packets": analysis.independent_packets(docs)}
    feat = {**meta, "status": inp["status"], "gold": ["file00.py", "missing.py"],
            "prior": dict.fromkeys(paths, 0.)}
    chunks = [{"chunk_id": row["chunk_id"], "file_path": row["file_path"], **score()} for row in docs]
    joint = [{"file_path": path, **score()} for path in paths[:10]]
    order = paths
    metrics = analysis.independent_metrics(order, feat["gold"])
    source_metrics = {analysis.SOURCE_METRICS[key]: value for key, value in metrics.items()}
    case = {**meta, "arm": "0.6B", "status": inp["status"], "input_sha256": "input",
            "feature_sha256": "feature", "protocol_sha256": "protocol", "model_identity_sha256": "model",
            "chunk_scores": chunks, "joint_scores": joint, "orders": {k: list(order) for k in ("AB", "Max", "ABC")},
            "metrics": {k: dict(source_metrics) for k in ("AB", "Max", "ABC")},
            "timing": {"chunk_seconds": .1 if paths else 0., "joint_seconds": .02 if paths else 0.,
                       "scoring_seconds": .12 if paths else 0.}, "peak_allocated_mib": 100., "peak_reserved_mib": 120.}
    plan = {**meta, "status": inp["status"], "input_sha256": "input", "feature_sha256": "feature"}
    return plan, inp, feat, case


class CapacityAnalysisChecks(unittest.TestCase):
    def test_map_uses_all_gold_including_unretrieved_files(self):
        value = analysis.independent_metrics(["a", "x", "b"], ["a", "b", "missing"])
        self.assertAlmostEqual(value["MAP@10"], (1 + 2 / 3) / 3)
        self.assertAlmostEqual(value["Recall@10"], 2 / 3)
        with self.assertRaisesRegex(ValueError, "Duplicate ranked"):
            analysis.independent_metrics(["a", "a"], ["a"])

    def test_model_own_max_head_and_frozen_tail(self):
        _, inp, feat, case = fixture()
        case["chunk_scores"][-1].update(score(2.))
        # The fresh model promotes file11; its joint packet must replace file09.
        case["joint_scores"] = [{"file_path": path, **score()} for path in ["file11.py", *inp["new_order"][:9]]]
        feat["prior"]["file10.py"] = 1000.  # Outside this model's Max10: cannot enter.
        orders, _ = analysis.reconstruct(inp["new_order"], inp["documents"], case["chunk_scores"],
                                          case["joint_scores"], feat["prior"])
        self.assertEqual(orders["Max"][0], "file11.py")
        self.assertEqual(orders["C"][10:], ["file09.py", "file10.py"])
        self.assertEqual(set(orders["C"][:10]), set(orders["Max"][:10]))
        with self.assertRaisesRegex(ValueError, "exactly this model"):
            analysis.reconstruct(inp["new_order"], inp["documents"], case["chunk_scores"],
                                 [{"file_path": path, **score()} for path in inp["new_order"][:10]], feat["prior"])

    def test_stable_ties_follow_ab_then_max(self):
        _, inp, feat, case = fixture()
        orders, _ = analysis.reconstruct(inp["new_order"], inp["documents"], case["chunk_scores"],
                                          case["joint_scores"], feat["prior"])
        self.assertEqual(orders["Max"], inp["new_order"])
        self.assertEqual(orders["C"], inp["new_order"])

    def test_checkpoint_provenance_and_failure_zero(self):
        plan, inp, feat, case = fixture(308)
        metrics, _ = analysis.audit_worker_case(case, inp, feat, "0.6B", plan, "protocol", "model")
        self.assertTrue(all(value == 0 for row in metrics.values() for value in row.values()))
        case["status"] = "ok"
        with self.assertRaisesRegex(ValueError, "failure status"):
            analysis.audit_worker_case(case, inp, feat, "0.6B", plan, "protocol", "model")

    def test_reject_missing_or_invalid_scores(self):
        plan, inp, feat, case = fixture()
        case["chunk_scores"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete/duplicate chunk"):
            analysis.audit_worker_case(case, inp, feat, "0.6B", plan, "protocol", "model")
        with self.assertRaisesRegex(ValueError, "Probability"):
            analysis.audit_score_rows([{**score(1.), "probability": .1}], 1536)
        with self.assertRaisesRegex(ValueError, "budget"):
            analysis.audit_score_rows([{**score(), "input_tokens": 1537}], 1536)

    def test_full_synthetic500_cli_and_incomplete_refusal(self):
        # Scores are deliberately synthetic and exist only in a deleted temp
        # directory. Frozen input audit is independently exercised on real data;
        # this fixture checks complete CLI/report/checkpoint/statistics plumbing.
        with tempfile.TemporaryDirectory(prefix="capacity-analysis-test-") as temporary:
            out = Path(temporary)
            cfg = {"arms": {arm: {"model_path": f"models/TEST-{arm}", "chunk_batch_size": 1,
                                  "joint_batch_size": 1} for arm in analysis.ARMS}}
            fingerprints = {arm: {"model.safetensors": "synthetic-" + arm} for arm in analysis.ARMS}
            analysis.save(out / "protocol.json", {"config": cfg, "model_files_sha256": fingerprints})
            protocol_sha = analysis.sha(out / "protocol.json")
            model_hashes = {}
            for arm in analysis.ARMS:
                path = out / "arms" / arm / "model.json"
                analysis.save(path, {"files_sha256": fingerprints[arm], "dtype": "torch.bfloat16",
                                     "path": str((ROOT / cfg["arms"][arm]["model_path"]).resolve())})
                model_hashes[arm] = analysis.sha(path)
            audited = []
            success = 0
            for position in range(1, 501):
                blocks = 138 if success < 336 else 137
                plan, inp, feat, case = fixture(position, 50, blocks)
                if inp["status"] == "ok":
                    success += 1
                historical = {method: analysis.independent_metrics(inp["new_order"], feat["gold"])
                              for method in analysis.HISTORICAL_METHODS}
                audited.append((plan, inp, feat, historical))
                for arm in analysis.ARMS:
                    folder = out / "arms" / arm
                    value = {**case, "arm": arm, "protocol_sha256": protocol_sha,
                             "model_identity_sha256": model_hashes[arm]}
                    path = folder / "cases" / f"{position:03d}.json"
                    analysis.save(path, value)
                    analysis.save(folder / "records" / f"{position:03d}.json",
                                  {"path": str(path.relative_to(folder)), "sha256": analysis.sha(path)})
            args = ["analyze_reranker_capacity500.py", "--output", str(out), "--repetitions", "10"]
            with patch.object(analysis, "audit_inputs", return_value=audited), patch.object(sys, "argv", args):
                with contextlib.redirect_stdout(io.StringIO()):
                    analysis.main()
                summary = analysis.read(out / "analysis/summary.json")
                self.assertEqual(summary["status"], "completed")
                self.assertEqual(summary["reports"], 500)
                self.assertEqual(summary["upstream_failures_included"], 1)
                audit = analysis.read(out / "analysis/independent_audit.json")
                self.assertEqual(audit["scored_pairs"]["8B"], {"chunks": 68699, "joint": 4990})
                stats = analysis.read(out / "analysis/paired_statistics.json")
                self.assertEqual(stats["multiplicity_family_size"], 6)
                self.assertEqual(stats["contrasts"]["8B_vs_4B"]["primary"]["MAP@10"]["delta"], 0.)
                self.assertIn("10次", (out / "analysis/report.md").read_text())
                self.assertEqual(len((out / "analysis/per_report.csv").read_text().splitlines()), 4501)
                old_hash = analysis.sha(out / "analysis/summary.json")
                (out / "arms/8B/records/500.json").unlink()
                with self.assertRaisesRegex(ValueError, "Experiment incomplete"):
                    analysis.main()
                self.assertEqual(analysis.sha(out / "analysis/summary.json"), old_hash)
                with patch.object(sys, "argv", [*args, "--partial"]), contextlib.redirect_stdout(io.StringIO()):
                    analysis.main()
                partial = analysis.read(out / "analysis_partial/summary.json")
                self.assertEqual(partial["status"], "partial")
                self.assertEqual(partial["reports"], 499)
                self.assertFalse(partial["complete_inventory"])
                self.assertEqual(analysis.read(out / "analysis_partial/paired_statistics.json")["contrasts"], {})
                self.assertEqual(analysis.sha(out / "analysis/summary.json"), old_hash)


if __name__ == "__main__":
    unittest.main()
