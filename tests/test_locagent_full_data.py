"""Frozen cohort and report/label separation checks, without downloads or models."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


PROJECT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("locagent_full_data", PROJECT / "scripts/datasets/prepare_locagent_full_swe.py")
data = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(data)


def report():
    return {
        "repo_name": "example/project", "issue_id": 17, "before_fix_sha": "a" * 40,
        "body": " Original issue title\r\nReport body.\n ",
        "title": "Secret repair PR title that must not be an input",
        "pull_url": "https://example.invalid/example/project/pull/999",
        "updated_files": '["module.py", "new_file.py"]',
    }


class FullDataTests(unittest.TestCase):
    def make_snapshot(self, root, *, repository="example/project", commit="a" * 40):
        base = Path(root) / "repos" / repository / commit
        (base / "source").mkdir(parents=True)
        (base / "source/module.py").write_text("value = 1\n")
        manifest = {"repository": repository, "commit": commit,
                    "files": {"module.py": "b" * 64}, "archive_sha256": "c" * 64}
        (base / "snapshot.json").write_text(json.dumps(manifest))
        return base

    def test_body_is_verbatim_id_is_local_and_missing_gold_is_retained(self):
        row = report()
        entry = data.selection_entry(row, 1, 0)
        with tempfile.TemporaryDirectory() as temporary:
            base = self.make_snapshot(temporary)
            record, gold, sample = data.prepare_sample(Path(temporary), row, entry)
            self.assertEqual(tuple(record), data.INPUT_FIELDS)
            self.assertEqual(record["problem_statement"], row["body"])
            self.assertEqual(record["instance_id"], "example__project-17")
            self.assertNotIn(row["title"], json.dumps(record))
            self.assertEqual(gold["gold_files"], ["module.py", "new_file.py"])
            self.assertEqual(gold["missing_from_snapshot_manifest"], ["new_file.py"])
            self.assertEqual(sample["source_snapshot_manifest_sha256"], data.sha256_file(base / "snapshot.json"))
            self.assertEqual(Path(record["source_path"]), (base / "source").resolve())

    def test_missing_snapshot_fails_without_fetching(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch("bug_localization.snapshot.get_snapshot", side_effect=AssertionError("No download allowed")) as fetch:
                with self.assertRaisesRegex(ValueError, "no download"):
                    data.prepare_sample(Path(temporary), report(), data.selection_entry(report(), 1, 0))
                fetch.assert_not_called()
            self.assertEqual(list(Path(temporary).iterdir()), [])

    def test_wrong_snapshot_identity_fails(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = self.make_snapshot(temporary)
            value = json.loads((base / "snapshot.json").read_text())
            value["commit"] = "d" * 40
            (base / "snapshot.json").write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "identity differs"):
                data.prepare_sample(Path(temporary), report(), data.selection_entry(report(), 1, 0))

    def test_frozen_selection_rejects_reordered_changed_or_dropped_rows(self):
        rows = [report(), dict(report(), issue_id=18)]
        entries = [data.selection_entry(row, i + 1, i) for i, row in enumerate(rows)]
        checksum = data.sha256_bytes(json.dumps(entries, sort_keys=True).encode())
        selection = {"samples": entries, "selection_sha256": checksum,
                     "dataset_metadata_sha256": data.METADATA_SHA256}
        with patch.object(data, "EXPECTED_ROWS", 2), patch.object(data, "SELECTION_SHA256", checksum):
            self.assertEqual(data.validate_selection(rows, selection, data.METADATA_SHA256), entries)
            for changed in (list(reversed(rows)), rows[:1],
                            [dict(rows[0], body="Changed report"), rows[1]],
                            [dict(rows[0], updated_files='["other.py"]'), rows[1]]):
                with self.subTest(rows=changed), self.assertRaises(ValueError):
                    data.validate_selection(changed, selection, data.METADATA_SHA256)
            corrupt = deepcopy(selection)
            corrupt["selection_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                data.validate_selection(rows, corrupt, data.METADATA_SHA256)

    def test_preparation_does_not_rehash_source_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = self.make_snapshot(temporary)
            # Manifest byte hashes are frozen here; actual file-content verification
            # is deliberately deferred to the per-case runner.
            (base / "source/module.py").write_text("a changed source file\n")
            with patch("bug_localization.snapshot.snapshot_inventory", side_effect=AssertionError("Runner responsibility")):
                _, _, sample = data.prepare_sample(Path(temporary), report(), data.selection_entry(report(), 1, 0))
            self.assertEqual(sample["source_file_count"], 1)

    def test_unsafe_labels_and_overwriting_existing_artifacts_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            self.make_snapshot(temporary)
            row = dict(report(), updated_files='["../escape.py"]')
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                data.prepare_sample(Path(temporary), row, data.selection_entry(row, 1, 0))
            destination = Path(temporary) / "artifact.json"
            data.write_verified(destination, "original\n")
            data.write_verified(destination, "original\n")
            with self.assertRaisesRegex(ValueError, "differs"):
                data.write_verified(destination, "changed\n")
            self.assertEqual(destination.read_text(), "original\n")


if __name__ == "__main__":
    unittest.main()
