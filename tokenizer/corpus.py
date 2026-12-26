"""Prepare the paired English and Telugu subset of Amazon MASSIVE 1.0."""
from collections import Counter, defaultdict
from hashlib import file_digest
from pathlib import Path
import argparse
import json
import tarfile
import unicodedata

import regex

URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz"
DIGEST = "7df623fd2d300a4d235d6ee5bd396c9a28258d3a0ccb29abdb054506eba153f8"
SPLITS = {"test": "test", "dev": "validation", "train": "train"}
LANGUAGES = {"en": "en-US", "te": "te-IN"}


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_archive(path):
    if checksum(path) != DIGEST:
        raise ValueError("Unexpected MASSIVE 1.0 checksum")
    tables = {}
    with tarfile.open(path, "r:gz") as archive:
        for lang, locale in LANGUAGES.items():
            table = tables[lang] = {}
            for line in archive.extractfile(f"1.0/data/{locale}.jsonl"):
                row = json.loads(line)
                key = int(row["id"])
                if key in table or row["locale"] != locale:
                    raise ValueError(f"Bad source ID or locale at {key}")
                table[key] = (row["partition"], row["utt"])
        license_text = archive.extractfile("1.0/LICENSE").read()
    if tables["en"].keys() != tables["te"].keys():
        raise ValueError("Unpaired source IDs")
    rows = []
    for key, (partition, en) in tables["en"].items():
        other, te = tables["te"][key]
        if partition != other:
            raise ValueError(f"Partition mismatch at {key}")
        rows.append(dict(id=key, split=SPLITS[partition], en=en, te=te))
    return rows, license_text


def comparison_key(text):
    text = unicodedata.normalize("NFC", text).casefold()
    return regex.sub(r"[\p{P}\s]+", " ", text).strip()


def shingles(key):
    return {key[i:i + 4] for i in range(max(1, len(key) - 3))}


class SimilarityIndex:
    """Exact candidate filtering for character 4-gram Jaccard >= 0.85."""
    def __init__(self, frequencies):
        self.frequencies = frequencies
        self.exact = {}
        self.postings = defaultdict(list)

    def prefix(self, grams):
        # A match must share at least ceil(0.85 * size) grams with each set.
        # Under a common sort order their first shared gram is in both prefixes.
        return sorted(grams, key=lambda g: (self.frequencies[g], g))[:1 + 15 * len(grams) // 100]

    def match(self, key, grams):
        if key in self.exact:
            return "duplicate", self.exact[key]
        for gram in self.prefix(grams):
            for other, split in self.postings.get(gram, ()):
                if min(len(grams), len(other)) * 100 < 85 * max(len(grams), len(other)):
                    continue
                if 100 * len(grams & other) >= 85 * len(grams | other):
                    return "near", split
        return None

    def add(self, key, grams, split):
        self.exact[key] = split
        for gram in self.prefix(grams):
            self.postings[gram].append((grams, split))


def prepare(rows, *, frozen=()):
    indexes = {}
    for lang in LANGUAGES:
        frequencies = Counter(g for row in rows for g in shingles(comparison_key(row[lang])))
        indexes[lang] = SimilarityIndex(frequencies)
    output = {name: [] for name in SPLITS.values()}
    rejected = {name: Counter() for name in output}
    priority = list(output)
    for row in sorted(rows, key=lambda r: (r["id"] not in frozen, priority.index(r["split"]), r["id"])):
        split = row["split"]
        if any("\ufffd" in row[lang] or "\x00" in row[lang] for lang in LANGUAGES):
            rejected[split]["invalid"] += 1
            continue
        if not regex.search(r"\p{Latin}", row["en"]) or not regex.search(r"\p{Telugu}", row["te"]):
            rejected[split]["missing_script"] += 1
            continue
        keys = {lang: comparison_key(row[lang]) for lang in LANGUAGES}
        for lang, key in keys.items():
            match = indexes[lang].match(key, shingles(key))
            if match:
                reason, previous = match
                rejected[split][f"{reason}_{lang}_vs_{previous}"] += 1
                break
        else:
            output[split].append(row)
            for lang, key in keys.items():
                indexes[lang].add(key, shingles(key), split)
    return output, rejected


def documents(directory, lang):
    if lang not in LANGUAGES:
        raise ValueError("Unknown language")
    path = directory / "train.jsonl"
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if checksum(path) != manifest["splits"]["train"]["sha256"]:
        raise ValueError("Training file differs from manifest")
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] != "train":
                raise ValueError("Unexpected held-out record")
            yield row[lang]


def build(archive, directory):
    rows, license_text = read_archive(archive)
    output, rejected = prepare(rows)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "LICENSE").write_bytes(license_text)
    manifest = dict(source=URL, source_sha256=DIGEST, source_pairs=len(rows),
                    attribution="Amazon.com Inc. or its affiliates, MASSIVE 1.0",
                    license="https://creativecommons.org/licenses/by/4.0/",
                    changes="Aligned, script-filtered, deduplicated en-US and te-IN utterances",
                    pipeline_sha256=checksum(Path(__file__)), regex_version=regex.__version__,
                    unicode_version=unicodedata.unidata_version, splits={})
    for split, records in output.items():
        path = directory / f"{split}.jsonl"
        with path.open("wb") as stream:
            for row in records:
                stream.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
        stats = {lang: sum(len(row[lang].encode()) for row in records) for lang in LANGUAGES}
        manifest["splits"][split] = dict(pairs=len(records), utf8_bytes=stats,
                                         rejected=rejected[split], sha256=checksum(path))
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/raw/massive-1.0.tar.gz"))
    parser.add_argument("--output", type=Path, default=Path("data/massive"))
    args = parser.parse_args()
    print(json.dumps(build(args.archive, args.output), indent=2))
