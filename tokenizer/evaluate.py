"""Paired validation comparison for tokenizer.experiment."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random
from statistics import quantiles

import regex

from . import Model, encode, decode
from .corpus import checksum


def change(raw, balanced):
    return 100 * (balanced - raw) / raw


def vocabulary(model):
    """Classify learned tokens by decoded content, not language of origin."""
    groups = Counter()
    for token in range(256, 256 + len(model.merges)):
        try:
            text = decode([token], model)
        except UnicodeDecodeError:
            groups["partial_utf8"] += 1
            continue
        if regex.search(r"\p{Telugu}", text):
            groups["telugu_script"] += 1
        elif regex.search(r"\p{Latin}", text):
            groups["latin_script"] += 1
        else:
            groups["other"] += 1
    return dict(groups)


def summarize(pairs):
    raw, balanced = map(sum, zip(*pairs))
    return dict(sentences=len(pairs), raw=raw, balanced=balanced,
                change_percent=change(raw, balanced),
                fewer=sum(b < a for a, b in pairs),
                tied=sum(b == a for a, b in pairs),
                more=sum(b > a for a, b in pairs))


def interval(pairs):
    # Draw both models' counts together so each replicate uses identical text.
    rng = Random(42)
    estimates = []
    for _ in range(2000):
        sample = rng.choices(pairs, k=len(pairs))
        estimates.append(change(*map(sum, zip(*sample))))
    cuts = quantiles(estimates, n=1000, method="inclusive")
    return [cuts[24], cuts[974]]


def evaluate(corpus, output):
    meta = json.loads((output / "training.json").read_bytes())
    manifest = json.loads((corpus / "manifest.json").read_bytes())
    path = corpus / "validation.jsonl"
    stats = manifest["splits"]["validation"]
    if (checksum(path) != stats["sha256"] or
            meta["training_sha256"] != manifest["splits"]["train"]["sha256"]):
        raise ValueError("Corpus mismatch")
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    if len(rows) != stats["pairs"] or any(r["split"] != "validation" for r in rows):
        raise ValueError("Invalid validation partition")
    models = {}
    for name in ("raw", "balanced"):
        path = output / f"{name}.json"
        if checksum(path) != meta["models"][name]["sha256"]:
            raise ValueError("Model checksum mismatch")
        model = models[name] = Model.load(path)
        if (model.scoring, model.size, model.splitter, model.whitespace) != (
                name, meta["size"], "cluster", "separate"):
            raise ValueError("Unexpected model settings")
    if models["raw"].manifest_sha256 != models["balanced"].manifest_sha256:
        raise ValueError("Different training documents")

    report = dict(validation_sha256=stats["sha256"], training=meta, languages={})
    report["learned_vocabulary"] = {k: vocabulary(v) for k, v in models.items()}
    usage = {name: set() for name in models}
    for lang in ("en", "te"):
        pairs = []
        sources = defaultdict(list)
        for row in rows:
            text = row[lang]
            counts = []
            for name, model in models.items():
                ids = encode(text, model)
                if decode(ids, model) != text:
                    raise ValueError(f"Round-trip failed for {name}, {lang}, {row['id']}")
                usage[name].update(ids)
                counts.append(len(ids))
            pairs.append(tuple(counts))
            sources[row["source"]].append(pairs[-1])
        summary = summarize(pairs)
        summary["paired_95_percent_interval"] = interval(pairs)
        summary["by_source"] = {s: summarize(p) for s, p in sources.items()}
        summary["round_trips"] = len(rows) * len(models)
        for name in models:
            summary[name + "_per_sentence"] = summary[name] / len(rows)
            summary[name + "_bytes_per_token"] = stats["utf8_bytes"][lang] / summary[name]
        report["languages"][lang] = summary
        print(lang, summary, flush=True)
    report["distinct_ids_used"] = {k: len(v) for k, v in usage.items()}
    (output / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/bilingual-v1"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/bpe-1024"))
    args = parser.parse_args()
    evaluate(args.corpus, args.output)
