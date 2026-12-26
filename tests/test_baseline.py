"""Local CLI checks for the unchanged CodeCrafters implementation."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def run_cli(*args):
    output = subprocess.check_output(
        [sys.executable, "-m", "app.main", *args], cwd=ROOT
    )
    return json.loads(output)


class BaselineTests(unittest.TestCase):
    def test_round_trips(self):
        samples = {
            "English": "Python is fun!",
            "Telugu": "తెలుగు భాష",
            "mixed": "నేను Python నేర్చుకుంటున్నాను.",
            "emoji": "👋🏽 👩‍💻",
            "whitespace": "    x\t=  1\r\n\n  ",
            "empty": "",
        }
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder, "input.txt")
            merges = Path(folder, "merges.json")
            ids = Path(folder, "ids.json")
            source.write_bytes(("Hello Python తెలుగు 👋🏽\n    " * 4).encode())
            history = run_cli("train", source, "--num-merges", "32")
            self.assertEqual(len(history), 32)
            self.assertEqual(history, run_cli("train", source, "--num-merges", "32"))
            merges.write_text(json.dumps(history), encoding="utf-8")
            for name, sample in samples.items():
                for flags in [(), ("--pretokenize",)]:
                    with self.subTest(sample=name, flags=flags):
                        source.write_bytes(sample.encode())
                        tokens = run_cli("encode", source, "--merges", merges, *flags)
                        ids.write_text(json.dumps(tokens), encoding="utf-8")
                        recovered = run_cli("decode", ids, "--merges", merges)
                        self.assertEqual(recovered.encode(), source.read_bytes())
