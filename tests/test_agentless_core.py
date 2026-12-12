"""Behavioral checks for the frozen Agentless file-localization protocol."""
import ast
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / ".runtime/agentless-deps"))

from bug_localization.agentless_core import (
    AuthorCode, DEFAULT_CHECKOUT, REVISION, build_chunks, build_structure,
    combine_rankings, filter_irrelevant_response, make_messages,
    parse_file_response, rank_chunks,
)

CHECKOUT = Path(os.environ.get("AGENTLESS_AUTHOR_CHECKOUT", str(DEFAULT_CHECKOUT)))


class AgentlessRankingTests(unittest.TestCase):
    def test_matching_is_exact_deduplication_cannot_inflate_votes(self):
        paths = ["pkg/a.py", "pkg/b.py", "tests/test_a.py"]
        raw = "```\npkg/b.py\npkg/b.py\n pkg/a.py\n../outside.py\ntests/test_a.py\n```"
        found, audit = parse_file_response(raw, paths)
        self.assertEqual(found, ["pkg/b.py", "tests/test_a.py"])
        self.assertEqual(audit["duplicate_paths"], ["pkg/b.py"])
        self.assertIn(" pkg/a.py", audit["invalid_lines"])
        # A duplicate from one route must not outvote agreement across routes.
        self.assertEqual(combine_rankings(["pkg/a.py"] * 3 + ["pkg/b.py"],
                                         ["pkg/b.py", "tests/test_a.py"]),
                         ["pkg/b.py", "pkg/a.py", "tests/test_a.py"])

    def test_combination_uses_only_each_routes_top_three_stable_ties(self):
        result = combine_rankings(["a.py", "b.py", "c.py", "d.py"],
                                  ["c.py", "e.py", "f.py", "a.py"])
        self.assertEqual(result, ["c.py", "a.py", "b.py", "e.py", "f.py"])
        self.assertEqual(len(combine_rankings(["a.py", "b.py", "c.py"],
                                             ["d.py", "e.py", "f.py"])), 6)

    def test_irrelevant_prefixes_preserve_author_literal_semantics(self):
        candidates = ["pkg/a.py", "pkg/sub/b.py", "pkg2/c.py", "tests/test_a.py"]
        retained, audit = filter_irrelevant_response("```\npkg/\nmissing/\n```", candidates)
        self.assertEqual(retained, ["pkg2/c.py", "tests/test_a.py"])
        self.assertEqual(audit["unmatched_prefixes"], ["missing/"])
        # Original accepts explicitly named .py files in the folder response.
        retained, _ = filter_irrelevant_response("pkg2/c.py", candidates)
        self.assertEqual(retained, candidates[:2] + candidates[3:])
        retained, _ = filter_irrelevant_response("```\n```", candidates)
        self.assertEqual(retained, candidates)

    def test_chunk_limit_is_applied_before_file_deduplication(self):
        chunks = [{"file_path": p, "chunk_id": str(i)} for i, p in enumerate(
            ["a.py", "a.py", "b.py", "c.py"])]
        files, records = rank_chunks(chunks, [0.9, 0.8, 0.7, 0.7], top_k=3)
        self.assertEqual(files, ["a.py", "b.py"])
        self.assertEqual([r["chunk_index"] for r in records], [0, 1, 2])
        with self.assertRaises(ValueError):
            rank_chunks(chunks, [0.9, float("nan"), 0.7, 0.6])


@unittest.skipUnless(CHECKOUT.is_dir(), "Frozen author checkout not prepared")
class AgentlessAuthorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.author = AuthorCode(CHECKOUT)
        cls.documents = [
            {"file_path": "pkg/b.py", "content": "VALUE = 4\n"},
            {"file_path": "pkg/a.py", "content": "class Thing:\n    def method(self):\n        return 3\n\ndef helper(x):\n    return x\n"},
            {"file_path": "tests/test_a.py", "content": "def test_a():\n    assert True\n"},
            {"file_path": "setup.py", "content": "VERSION = 'one'\n"},
        ]

    def test_source_commit_and_prompts_are_the_frozen_authors(self):
        self.assertEqual(self.author.provenance["commit"], REVISION)
        tree = build_structure(self.documents, author=self.author)
        rendered = self.author.show_project_structure(tree)
        self.assertIn("tests/\n    test_a.py", rendered)
        self.assertIn("setup.py", rendered)
        self.assertEqual(list(tree), ["pkg", "setup.py", "tests"])
        messages = make_messages("An observed bug", tree, author=self.author)
        self.assertEqual(messages[0], {"role": "system", "content": "You are a helpful assistant."})
        self.assertIn("return at most 5 files", messages[1]["content"])
        self.assertNotIn("VALUE = 4", messages[1]["content"])
        irrelevant = make_messages("An observed bug", tree, author=self.author, stage="irrelevant")
        self.assertIn("irrelevant folders", irrelevant[1]["content"])
        self.assertNotEqual(messages, irrelevant)

    def test_extra_annotation_fields_do_not_enter_model_input(self):
        documents = [dict(d, gold=["secret_gold.py"], patch="hidden patch") for d in self.documents]
        structure = build_structure(documents, author=self.author)
        messages = make_messages("Observed behavior only", structure, author=self.author)
        serialized = json.dumps(messages)
        self.assertNotIn("secret_gold", serialized)
        self.assertNotIn("hidden patch", serialized)
        with self.assertRaises(ValueError):
            build_structure([{"file_path": "../a.py", "content": ""}], author=self.author)
        with self.assertRaises(ValueError):
            build_structure(self.documents + [self.documents[0]], author=self.author)

    def test_author_parser_behavior_is_preserved_and_parse_error_is_visible(self):
        tree = build_structure([{"file_path": "old.py", "content": "print old_style\n"}], author=self.author)
        self.assertEqual(tree["old.py"]["text"], "")
        self.assertIn("old.py", self.author.show_project_structure(tree))
        chunks = build_chunks([{"file_path": "old.py", "content": "print old_style\n"}], author=self.author)
        self.assertEqual(len(chunks), 1)
        self.assertFalse(chunks[0]["parser_ok"])
        self.assertEqual(chunks[0]["code"], "")
        self.assertIn("File Name: old.py", chunks[0]["text"])

    def test_embedding_metadata_and_source_follow_author_document_format(self):
        chunks = build_chunks(self.documents, author=self.author)
        by_file = {chunk["file_path"]: chunk for chunk in chunks}
        a = by_file["pkg/a.py"]
        self.assertEqual(a["metadata"], {"file_name": "pkg/a.py", "File Name": "pkg/a.py",
                                          "Classes": "Thing", "Functions": "helper"})
        self.assertEqual(a["text"], "Metadata:\n### File Name: pkg/a.py\n### Classes: Thing\n### Functions: helper\n-----\nCode:\n" + a["code"])
        self.assertNotIn("### file_name", a["text"])
        self.assertEqual(a["code"], self.documents[1]["content"].rstrip("\n"))
        self.assertIn("tests/test_a.py", by_file)
        self.assertEqual(chunks, build_chunks(list(reversed(self.documents)), author=self.author))

    def test_long_metadata_is_suppressed_and_split_text_not_truncated(self):
        code = "\n".join("def verbose_function_name_" + str(i) + "():\n    return " + str(i)
                         for i in range(100))
        chunks = build_chunks([{"file_path": "pkg/large.py", "content": code}], author=self.author)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(set(c["excluded_embed_metadata_keys"]) == set(c["metadata"]) for c in chunks))
        self.assertTrue(all("Metadata:" not in c["text"] for c in chunks))
        self.assertTrue(all(c["embedding_tokens_cl100k"] <= 512 for c in chunks))
        # Every definition survives at least once; there is no prefix truncation.
        joined = "\n".join(c["code"] for c in chunks)
        self.assertIn("verbose_function_name_0", joined)
        self.assertIn("verbose_function_name_99", joined)
        with self.assertRaises(ValueError):
            build_chunks(self.documents, author=self.author, chunk_size=256)


if __name__ == "__main__":
    unittest.main()
