import unittest

from bug_localization.bm25_ghrb import _summary


class BM25GHRBTests(unittest.TestCase):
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
