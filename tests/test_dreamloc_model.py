"""Numerical and training checks against the separately downloaded author code."""
from io import BytesIO
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from bug_localization.dreamloc_model import build_model, load_upstream_model, verify_upstream

UPSTREAM = PROJECT / ".runtime/dreamloc-upstream"


def tiny_arrays():
    rng = np.random.default_rng(53)
    words = rng.uniform(-0.25, 0.25, (7, 6)).astype(np.float32)
    words[0] = 0
    arrays = {
        "report_embedding": np.array([[1, 2, 0], [3, 4, 5]]),
        "report_word_embedding": words.copy(),
        "report_word_idf_embedding": np.array([[0], [1], [2], [1], [2], [3], [2]], dtype=np.float32),
        "code_embedding": np.array([[1, 0, 0], [1, 2, 0], [1, 2, 3]]),
        "code_word_embedding": words.copy(),
        "code_snippet_embedding": np.array([[0, 0, 0], [1, 2, 0], [3, 4, 5], [1, 5, 6]]),
        "code_snippet_len_embedding": np.array([[0], [2], [3], [3]]),
        "code_len_embedding": np.array([[1], [2], [3]]),
        "matrix_bugidx2path_idx2valid_path_idx": np.array([[0, 1, 2], [0, 1, 2]]),
    }
    for key in ("report_idx2cf", "report_idx2ff", "report_idx2fr", "report_idx2sim", "report_idx2cc"):
        arrays[key] = rng.uniform(0, 1, (2, 3)).astype(np.float32)
    return arrays


class DreamLocModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (UPSTREAM / "src/Model/model.py").is_file():
            raise unittest.SkipTest("DreamLoc author checkout is required; run the DreamLoc preparation script")
        verify_upstream(UPSTREAM)
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        torch.manual_seed(19)
        self.arrays = tiny_arrays()
        self.config = {"fusion_dense_dim": 8, "rmm_dense_dim": 8, "irff_dense_dim": 4, "k_max_pool": 3}

    def test_pairwise_training_updates_layers_but_keeps_embeddings_frozen(self):
        model = build_model(UPSTREAM, self.arrays, self.config)
        before = {name: value.detach().clone() for name, value in model.named_parameters()}
        optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=0.01)
        report, positive, negative = torch.tensor([0, 1]), torch.tensor([0, 2]), torch.tensor([2, 0])
        expected = (1 - model(report, positive) + model(report, negative)).clamp(min=1e-6)
        loss = model(report, positive, negative)
        torch.testing.assert_close(loss, expected, atol=0, rtol=0)
        self.assertTrue(torch.isfinite(loss).all())
        loss.mean().backward()
        for value in model.parameters():
            if value.requires_grad:
                self.assertIsNotNone(value.grad)
                self.assertTrue(torch.isfinite(value.grad).all())
            else:
                self.assertIsNone(value.grad)
        optimizer.step()
        changed = []
        for name, value in model.named_parameters():
            if value.requires_grad:
                changed.append(not torch.equal(before[name], value))
            else:
                self.assertTrue(torch.equal(before[name], value), name)
        self.assertTrue(any(changed))
        self.assertTrue(torch.isfinite(model(report, positive)).all())

    def test_checkpoint_reload_preserves_all_scores(self):
        model = build_model(UPSTREAM, self.arrays, self.config).eval()
        report, candidates = torch.tensor([0, 0, 0, 1, 1, 1]), torch.tensor([0, 1, 2, 0, 1, 2])
        expected = model(report, candidates).detach()
        checkpoint = BytesIO()
        torch.save(model.state_dict(), checkpoint)
        checkpoint.seek(0)
        restored = build_model(UPSTREAM, self.arrays, self.config).eval()
        restored.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        torch.testing.assert_close(restored(report, candidates), expected, rtol=0, atol=0)

    def test_identity_mapping_matches_unmodified_author_network(self):
        fixed = build_model(UPSTREAM, self.arrays, self.config).eval()
        original = build_model(UPSTREAM, self.arrays, {**self.config, "fix_version_index": False}).eval()
        original.load_state_dict(fixed.state_dict())
        report, candidates = torch.tensor([0, 1, 1]), torch.tensor([2, 0, 1])
        torch.testing.assert_close(fixed(report, candidates), original(report, candidates), rtol=0, atol=0)

    def test_nonidentity_mapping_uses_version_snippet_length(self):
        self.arrays["matrix_bugidx2path_idx2valid_path_idx"][:] = [2, 1, 0]
        fixed = build_model(UPSTREAM, self.arrays, self.config)
        original = build_model(UPSTREAM, self.arrays, {**self.config, "fix_version_index": False})
        with torch.no_grad():
            for value in fixed.deep.relevance_dense.parameters():
                value.zero_()
            fixed.deep.relevance_dense[4].bias.fill_(0.5)
            fixed.deep.k_max_fusion.weight.fill_(1)
            fixed.deep.k_max_fusion.bias.zero_()
        original.load_state_dict(fixed.state_dict())
        report, candidate = torch.tensor([0]), torch.tensor([0])
        expected_one = torch.tensor([0.5]).tanh()
        torch.testing.assert_close(fixed.deep(report, candidate), expected_one * 3)
        torch.testing.assert_close(original.deep(report, candidate), expected_one)

    def test_loader_does_not_pollute_import_path_or_generic_module_names(self):
        old_path = sys.path.copy()
        old_modules = {key: value for key, value in sys.modules.items() if key == "Model" or key.startswith("Model.")}
        load_upstream_model(UPSTREAM)
        self.assertEqual(old_path, sys.path)
        self.assertEqual(old_modules, {key: value for key, value in sys.modules.items() if key == "Model" or key.startswith("Model.")})

    def test_modified_upstream_is_rejected_even_after_class_was_cached(self):
        load_upstream_model(UPSTREAM)
        with tempfile.TemporaryDirectory() as directory:
            clone = Path(directory) / "dream_loc"
            shutil.copytree(UPSTREAM, clone)
            path = clone / "src/Model/deep.py"
            path.write_text(path.read_text() + "\n# changed\n")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                load_upstream_model(clone)

    def test_invalid_version_mapping_and_nonfinite_features_fail_before_training(self):
        self.arrays["matrix_bugidx2path_idx2valid_path_idx"][0, 0] = 3
        with self.assertRaisesRegex(ValueError, "invalid.*index"):
            build_model(UPSTREAM, self.arrays, self.config)
        self.arrays = tiny_arrays()
        self.arrays["report_idx2sim"][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            build_model(UPSTREAM, self.arrays, self.config)


if __name__ == "__main__":
    unittest.main()
