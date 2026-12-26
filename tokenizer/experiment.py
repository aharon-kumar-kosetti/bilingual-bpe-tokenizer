"""Train matched raw and balanced models. Never read test records."""
import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import regex

from .corpus import checksum, documents
from .trainer import train


def run(corpus, output, size):
    output.mkdir(parents=True, exist_ok=False)
    metadata = dict(python=platform.python_version(), regex=regex.__version__,
                    size=size, training_sha256=checksum(corpus / "train.jsonl"),
                    models={})
    for method in ("raw", "balanced"):
        start = perf_counter()
        model = train(documents(corpus, "en"), documents(corpus, "te"),
                      scoring=method, target_size=size,
                      splitter="cluster", whitespace="separate")
        elapsed = perf_counter() - start
        if model.size != size:
            raise ValueError("Not enough pairs for requested vocabulary")
        path = output / f"{method}.json"
        model.save(path)
        metadata["models"][method] = dict(seconds=elapsed, sha256=checksum(path),
                                         merges=len(model.merges))
        print(method, metadata["models"][method], flush=True)
        (output / "training.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/bilingual-v1"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/bpe-1024"))
    parser.add_argument("--size", type=int, default=1024)
    args = parser.parse_args()
    run(args.corpus, args.output, args.size)
