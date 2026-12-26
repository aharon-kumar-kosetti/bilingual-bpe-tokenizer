import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tokenizer.corpus import checksum, documents, prepare
from tokenizer.bpcc import pairs


class CorpusTests(unittest.TestCase):
    def test_bpcc_quoted_fields_and_reordered_columns(self):
        with TemporaryDirectory() as folder:
            path = Path(folder, "test.tsv")
            path.write_text('tgt\tsrc\tsrc_lang\ttgt_lang\n'
                            'తెలుగు\t"one\ntwo\tthree"\teng_Latn\ttel_Telu\n',
                            encoding="utf-8", newline="")
            self.assertEqual(list(pairs(path)), [("one\ntwo\tthree", "తెలుగు")])

    def test_existing_training_record_excludes_new_test_duplicate(self):
        rows = [dict(id="old", split="train", en="hello", te="హలో"),
                dict(id="new", split="test", en="Hello!", te="నమస్తే")]
        splits, _ = prepare(rows, frozen={"old"})
        self.assertEqual(splits["train"], rows[:1])
        self.assertFalse(splits["test"])

    def test_priority_and_preservation(self):
        rows = [
            dict(id=1, split="train", en=" Hello! ", te="నేను"),
            dict(id=2, split="test", en="HELLO", te="తెలుగు"),
            dict(id=3, split="validation", en="Hi", te="తెలుగు!"),
            dict(id=4, split="train", en="bad", te="abc"),
            dict(id=5, split="train", en="  World\t", te="భాష"),
        ]
        splits, _ = prepare(rows)
        self.assertEqual(splits["test"], [rows[1]])
        self.assertEqual(splits["train"], [rows[4]])
        self.assertEqual(splits["validation"], [])
        self.assertEqual(prepare(rows), prepare(rows[::-1]))

    def test_near_match(self):
        text = "please tell me the weather forecast for tomorrow morning"
        rows = [dict(id=1, split="test", en=text, te="రేపు"),
                dict(id=2, split="train", en=text + " now", te="ఈరోజు")]
        splits, reasons = prepare(rows)
        self.assertFalse(splits["train"])
        self.assertEqual(reasons["train"]["near_en_vs_test"], 1)

    def test_training_guard(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "train.jsonl"
            path.write_text(json.dumps(dict(split="test", en="secret")))
            manifest = {"splits": {"train": {"sha256": checksum(path)}}}
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "held-out"):
                list(documents(root, "en"))
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "manifest"):
                list(documents(root, "te"))
