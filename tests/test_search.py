import unittest

from search import find_best_chunk, find_best_chunks, normalize, score, split_into_chunks, tokenize


class SearchTests(unittest.TestCase):
    def test_split_handles_question_and_exclamation_marks(self):
        self.assertEqual(
            split_into_chunks("Hello world! How are you? Fine."),
            ["Hello world!", "How are you?", "Fine."],
        )

    def test_normalize_removes_punctuation_and_lowercases(self):
        self.assertEqual(normalize("VOTERS?"), "voter")

    def test_tokenize_ignores_stop_words(self):
        self.assertEqual(tokenize("Who can vote in the polls?"), {"vote", "poll"})

    def test_score_counts_shared_words(self):
        self.assertEqual(score("create a poll", "Users create polls"), 2)

    def test_returns_ranked_matches(self):
        docs = {
            "polling.txt": "Users create polls. Voters do not need an account.",
            "python.txt": "Python uses lists and dictionaries.",
        }
        results = find_best_chunks("Who can vote in polls?", docs, top_k=2)
        self.assertEqual(results[0][1], "polling.txt")
        self.assertGreater(results[0][0], 0)

    def test_no_match_returns_empty_list(self):
        self.assertEqual(find_best_chunks("space telescope", {"a.txt": "Python lists."}), [])

    def test_legacy_single_result_helper(self):
        source, chunk, points = find_best_chunk("Python lists", {"python.txt": "Python has lists."})
        self.assertEqual(source, "python.txt")
        self.assertIn("lists", chunk)
        self.assertGreater(points, 0)

    def test_empty_question_is_rejected(self):
        with self.assertRaises(ValueError):
            find_best_chunks("   ", {"a.txt": "Some text."})


if __name__ == "__main__":
    unittest.main()
