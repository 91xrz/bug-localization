"""Provenance-preserving handoff tests; no GPU or subprocess invocation."""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/experiments"))
from bridge_bounded_c_full_swe import digest, prepare_stage, promote, read, save, validate_stage_protocol


class FullSWEBridgeTests(unittest.TestCase):
    def fixture(self, parent, gpu=None):
        initial = {"config": {"clip_threshold": 12, "physical_gpu": 0}, "files_sha256": {"code.py": "code-hash"},
                   "sources_manifest": "sources_sha256.json", "model_identity": {"model": "same"}}
        save(parent / "protocol.json", initial)
        samples = [{"position": i, "dataset_row": i + 100, "repository": "repo", "issue_id": i,
                    "before_fix_sha": "commit"} for i in (1, 2)]
        save(parent / "selection.json", {"samples": samples})
        for sample in samples:
            item = sample | {"partition": "remaining1794", "status": "ok", "mode": "incremental",
                             "source_hashes": {"data.json": "data-hash"}}
            path = parent / "prepared" / f"{sample['position']:04d}.json"
            save(path, item)
            path.with_suffix(".sha256").write_text(digest(path) + "\n")
        stage = prepare_stage(parent, expected_reports=2, gpu=gpu)
        save(parent / "prepared_index.json", read(stage / "prepared_index.json"))
        save(parent / "sources_sha256.json", read(stage / "sources_sha256.json") | {"extra": "extra-hash"})
        final = initial | {"prepared_index_sha256": digest(parent / "prepared_index.json"),
                           "sources_manifest_sha256": digest(parent / "sources_sha256.json")}
        save(parent / "protocol.json", final)
        save(parent / "preparation.json", {"status": "passed"})
        for entry in read(stage / "prepared_index.json"):
            result = {key: entry[key] for key in ("position", "dataset_row", "partition", "status")}
            result.update(prepared_sha256=entry["sha256"], protocol_sha256=digest(stage / "protocol.json"),
                          physical_gpu=0 if gpu is None else gpu,
                          z=[3., 2.], u=[1., 4.], p=[.2, .3], base=["a.py", "b.py"],
                          nested={"score": 7.5})
            path = stage / "scored" / f"{entry['position']:04d}.json"
            save(path, result)
            path.with_suffix(".sha256").write_text(digest(path) + "\n")
        save(stage / "model_identity.json", {"identity": initial["model_identity"], "physical_gpu": 0 if gpu is None else gpu})
        save(stage / "progress.json", {"stage": "scoring_complete", "completed": 2, "expected": 2})
        return stage

    def test_readonly_hardlinks_resume_and_exact_score_promotion(self):
        with TemporaryDirectory() as folder:
            parent = Path(folder)
            stage = self.fixture(parent)
            before = {p.name: p.read_bytes() for p in (parent / "prepared").iterdir()}
            self.assertEqual(prepare_stage(parent, expected_reports=2), stage)
            for name in before:
                self.assertTrue((parent / "prepared" / name).samefile(stage / "prepared" / name))
            promote(parent, stage)
            for i in (1, 2):
                source = stage / "scored" / f"{i:04d}.json"
                result = read(parent / "scored" / source.name)
                actual = read(source)
                for key in actual:
                    if key != "protocol_sha256":
                        self.assertEqual(result[key], actual[key])
                self.assertEqual(result["scoring_result_sha256"], digest(source))
                self.assertEqual(result["scoring_result_file"], f"scoring_stage/scored/{i:04d}.json")
                self.assertEqual(result["protocol_sha256"], digest(parent / "protocol.json"))
            self.assertEqual(before, {p.name: p.read_bytes() for p in (parent / "prepared").iterdir()})
            self.assertTrue(read(parent / "bridge_verification.json")["all_score_values_preserved"])
            promote(parent, stage)  # An interrupted promotion can be resumed idempotently.

    def test_changed_scientific_configuration_is_rejected(self):
        with TemporaryDirectory() as folder:
            parent = Path(folder)
            stage = self.fixture(parent)
            final = read(parent / "protocol.json")
            final["config"]["clip_threshold"] = 6
            save(parent / "protocol.json", final)
            with self.assertRaisesRegex(ValueError, "scientific protocol"):
                promote(parent, stage)
            self.assertFalse((parent / "scored").exists())

    def test_explicit_gpu_override_preserves_parent_and_all_scientific_settings(self):
        with TemporaryDirectory() as folder:
            parent = Path(folder)
            stage = self.fixture(parent, gpu=1)
            parent_bytes = (parent / "protocol.json").read_bytes()
            stage_protocol = read(stage / "protocol.json")
            initial = read(stage / "parent_protocol_initial.json")
            execution = read(stage / "execution.json")
            self.assertEqual(stage_protocol["config"]["physical_gpu"], 1)
            self.assertEqual(read(parent / "protocol.json")["config"]["physical_gpu"], 0)
            self.assertEqual(validate_stage_protocol(initial, stage_protocol, execution), 1)
            self.assertEqual(prepare_stage(parent, expected_reports=2, gpu=1), stage)
            promote(parent, stage)
            self.assertEqual((parent / "protocol.json").read_bytes(), parent_bytes)
            self.assertEqual(read(parent / "model_identity.json")["physical_gpu"], 1)
            self.assertEqual(read(parent / "scored/0001.json")["physical_gpu"], 1)
            bad = deepcopy(stage_protocol)
            bad["config"]["clip_threshold"] = 8
            with self.assertRaisesRegex(ValueError, "scientific protocol"):
                validate_stage_protocol(initial, bad, execution)
            bad = deepcopy(stage_protocol)
            bad["execution_gpu_override"]["actual_physical_gpu"] = 0
            with self.assertRaisesRegex(ValueError, "declarations differ"):
                validate_stage_protocol(initial, bad, execution)

    def test_manifest_conflict_and_unverified_parent_block_promotion(self):
        with TemporaryDirectory() as folder:
            parent = Path(folder)
            stage = self.fixture(parent)
            save(parent / "preparation.json", {"status": "failed"})
            with self.assertRaises(ValueError):
                promote(parent, stage)
            save(parent / "preparation.json", {"status": "passed"})
            save(parent / "sources_sha256.json", {"data.json": "wrong", "code.py": "code-hash"})
            final = read(parent / "protocol.json")
            final["sources_manifest_sha256"] = digest(parent / "sources_sha256.json")
            save(parent / "protocol.json", final)
            with self.assertRaisesRegex(ValueError, "exact subset"):
                promote(parent, stage)
            self.assertFalse((parent / "scored").exists())


if __name__ == "__main__":
    unittest.main()
