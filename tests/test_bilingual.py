from collections import Counter
from fractions import Fraction
from itertools import pairwise, product
from pathlib import Path
import json
import random
import subprocess
import sys
import tempfile
import unittest

from tokenizer import Model, train, encode, decode, encode_messages, decode_messages
from tokenizer.pairs import best_pair, merge, count_pairs
from tokenizer.pretokenizer import split

ROOT = Path(__file__).resolve().parents[1]


def reference(pools, scoring, limit):
    """Recount all chunks with exact fractions after every step."""
    history = []
    for step in range(limit):
        scores = Counter()
        for pool in pools:
            counts = Counter(pair for ids in pool for pair in pairwise(ids))
            for pair, count in counts.items():
                scores[pair] += Fraction(count, counts.total()) if scoring == "balanced" else count
        if not scores:
            break
        winner = min(scores, key=lambda p: (-scores[p], p))
        history.append(winner)
        pools = [[merge(ids, winner, 256 + step) for ids in pool] for pool in pools]
    return tuple(history)


class BilingualTests(unittest.TestCase):
    def test_split(self):
        self.assertEqual(list(split("తెలుగుPython    👩‍💻\r\n")), ["తెలుగు", "Python", "    ", "👩‍💻", "\r\n"])
        self.assertEqual(list(split("a b  c", whitespace="leading")), ["a", " b", "  ", "c"])
        self.assertEqual(len(list(split("తెలుగు", splitter="legacy"))), 6)

    def test_scores(self):
        a, b, c = (1, 2), (2, 3), (3, 4)
        en = Counter({a: 50, b: 30, c: 20})
        te = Counter({b: 50, (5, 6): 90, (7, 8): 60})
        self.assertEqual(best_pair(en, te), b)
        self.assertEqual(best_pair(en, te, "raw"), (5, 6))
        self.assertEqual(best_pair(Counter({b: 2, a: 2}), Counter()), a)
        self.assertEqual(count_pairs(b"aaa")[(97, 97)], 2)
        self.assertEqual(merge(b"aaa", (97, 97), 256), (256, 97))

    def test_boundaries(self):
        self.assertEqual(train(["a", "b"], "x y").merges, ())
        self.assertEqual(train("", "abc").size, 263)
        self.assertEqual(train("hello", "తెలుగు", target_size=261).size, 261)
        self.assertEqual(train("aaaa", "").merges, ((97, 97), (256, 256)))

    def test_incremental_against_reference(self):
        rng = random.Random(42)
        words = ["ab", "abab", "aaaa", "తెలుగు", "అమ్మ", "బడి", "xyz", "క", "abc"]
        for _ in range(12):
            languages = [rng.choices(words, k=12) for _ in range(2)]
            pools = [[tuple(word.encode()) for word in docs] for docs in languages]
            for scoring in ("balanced", "raw"):
                model = train(*languages, target_size=293, scoring=scoring)
                self.assertEqual(model.merges, reference(pools, scoring, 32))
                self.assertEqual(model, train(*(docs[::-1] for docs in languages),
                                              target_size=293, scoring=scoring))

    def test_variants(self):
        text = "  తెలుగు Python! e\u0301 👩‍💻\t\r\n\x00 <user>  "
        for scoring, splitter, whitespace in product(("raw", "balanced"), ("legacy", "cluster"), ("separate", "leading")):
            model = train(" Python!", "తెలుగు", scoring=scoring, splitter=splitter, whitespace=whitespace)
            self.assertEqual(decode(encode(text, model), model), text)
            self.assertEqual(encode("", model), [])
            self.assertTrue(set(encode(text, model)).isdisjoint(model.controls.values()))
            messages = [("user", text), ("assistant", "")]
            self.assertEqual(decode_messages(encode_messages(messages, model), model), messages)

    def test_invalid(self):
        model = train("", "")
        for ids in ([-1], [True], [255], [256], [999]):
            with self.assertRaises(ValueError):
                decode(ids, model)
        for pairs in (((0, 256),), ((0, 1), (0, 1))):
            with self.assertRaises(ValueError):
                Model(pairs, 300, "0" * 64)
        with self.assertRaises(ValueError):
            decode_messages([model.controls["user"]], model)

    def test_cli(self):
        def cli(*args):
            return subprocess.check_output([sys.executable, "-m", "tokenizer", *args], cwd=ROOT)

        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder, "model.json")
            ids = Path(folder, "tokens.json")
            source = ROOT / "examples/mixed.txt"
            report = cli("train", "--english", "examples/english.txt", "--telugu",
                         "examples/telugu.txt", "--output", model)
            self.assertEqual(Model.load(model).size, json.loads(report)["size"])
            ids.write_bytes(cli("encode", model, source))
            self.assertEqual(cli("decode", model, ids), source.read_bytes())
            chunks = [json.loads(line) for line in cli("inspect", model, source).splitlines()]
            self.assertEqual([i for chunk in chunks for i in chunk["ids"]], json.loads(ids.read_bytes()))
