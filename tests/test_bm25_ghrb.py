import json
from pathlib import Path
import tempfile
import unittest

from bug_localization.bm25_ghrb import _summary
from scripts.experiments.run_bm25_ghrb import finish_progress


class BM25GHRBTests(unittest.TestCase):
    def test_progress_only_publishes_final_counts_when_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            progress = folder / "progress.json"
            progress.write_text('{"status":"running","completed":133}')
            summary = {"selected_samples": 134, "attempted_samples": 133, "status": "running",
                       "pending_samples": 1, "is_final": False}
            finish_progress(folder, summary)
            self.assertEqual(json.loads(progress.read_text())["status"], "running")
            summary.update(status="completed", attempted_samples=134, pending_samples=0, is_final=True)
            finish_progress(folder, summary)
            saved = json.loads(progress.read_text())
            self.assertEqual((saved["status"], saved["completed"], saved["selected"]), ("completed", 134, 134))

    def test_summary_uses_all_successful_records_and_tracks_pending(self):
        records = [
            {"position": 1, "status": "ok", "metrics": {
                "average_precision_at_k": 0.5, "reciprocal_rank_at_k": 1.0,
                "top_1": 1, "top_5": 1, "top_10": 1, "recall_at_k": 0.5,
            }},
        ]
        summary = _summary(records, 134, "selection-hash")
        self.assertEqual(summary["successful_samples"], 1)
        self.assertEqual(summary["pending_samples"], 133)
        self.assertEqual(summary["metrics_successful_only"]["MAP@10"], 0.5)
        self.assertEqual(summary["selection_sha256"], "selection-hash")


if __name__ == "__main__":
    unittest.main()
