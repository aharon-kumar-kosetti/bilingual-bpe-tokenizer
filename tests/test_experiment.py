import unittest

from tokenizer import Model
from tokenizer.evaluate import interval, summarize, vocabulary


class ExperimentTests(unittest.TestCase):
    def test_token_change_uses_totals(self):
        result = summarize([(100, 90), (2, 3), (3, 3)])
        self.assertAlmostEqual(result["change_percent"], -900 / 105)
        self.assertEqual([result[k] for k in ("fewer", "tied", "more")], [1, 1, 1])

    def test_matched_resampling(self):
        self.assertEqual(interval([(2, 1), (100, 50)]), [-50, -50])

    def test_vocabulary_includes_incomplete_bytes(self):
        a, b, c = "త".encode()
        model = Model(((a, b), (256, c), (97, 98)), 264, "0" * 64)
        self.assertEqual(vocabulary(model), dict(partial_utf8=1, telugu_script=1, latin_script=1))
