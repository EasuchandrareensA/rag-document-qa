import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from search_embeddings import load_chunks, split_into_chunks, search
from answer import answer_from_results


class ChunkingTests(unittest.TestCase):
    def test_overlap_keeps_context(self):
        parts = split_into_chunks("one two three four five six", max_words=4, overlap=2)
        self.assertEqual(parts, ["one two three four", "three four five six"])

    def test_empty_text(self):
        self.assertEqual(split_into_chunks("  "), [])

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            split_into_chunks("hello", max_words=4, overlap=4)


class LoadingTests(unittest.TestCase):
    def test_load_txt_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "notes.txt").write_text("First sentence. Second sentence.", encoding="utf-8")
            chunks = load_chunks(tmp, max_words=20, overlap=2)
            self.assertEqual(chunks[0][0], "notes.txt")
            self.assertIn("First sentence.", chunks[0][1])

    def test_missing_folder(self):
        with self.assertRaises(FileNotFoundError):
            load_chunks("/this/folder/should/not/exist/rag")


class RetrievalTests(unittest.TestCase):
    def test_empty_question(self):
        with self.assertRaises(ValueError):
            search(" ", [("a.txt", "hello")])

    def test_empty_chunks(self):
        self.assertEqual(search("hello", []), [])

    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):
            search("hello", [("a.txt", "hello")], min_score=1.5)


class GroundingTests(unittest.TestCase):
    def test_no_sources_does_not_call_api(self):
        self.assertIn("couldn't find relevant", answer_from_results("unknown", []).lower())

    def test_missing_key_is_clear(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(EnvironmentError):
                answer_from_results("question", [(0.8, "a.txt", "evidence")], api_key="")


if __name__ == "__main__":
    unittest.main()
