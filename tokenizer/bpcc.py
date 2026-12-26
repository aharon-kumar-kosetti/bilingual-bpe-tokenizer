"""Extend the frozen MASSIVE splits with verified BPCC subsets."""
import csv
import json
from hashlib import sha256
from pathlib import Path

from .corpus import LANGUAGES, SPLITS, checksum, prepare


def pairs(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t", strict=True)
        if sorted(reader.fieldnames or []) != ["src", "src_lang", "tgt", "tgt_lang"]:
            raise ValueError(f"Unexpected schema in {path}")
        for row in reader:
            if (None in row or None in row.values() or
                    (row["src_lang"], row["tgt_lang"]) != ("eng_Latn", "tel_Telu")):
                raise ValueError(f"Malformed pair at {path}:{reader.line_num}")
            yield row["src"], row["tgt"]


def partition(en):
    # Keep identical source sentences in one partition, independent of file order.
    bucket = int(sha256(en.encode()).hexdigest(), 16) % 10
    return "test" if bucket == 0 else "validation" if bucket == 1 else "train"


def build(base=Path("data/massive"), root=Path("data/raw/bpcc"),
          dest=Path("data/bilingual-v1")):
    if dest.exists():
        raise FileExistsError(dest)
    manifest = json.loads((base / "manifest.json").read_bytes())
    rows = []
    for name, stats in manifest["splits"].items():
        path = base / f"{name}.jsonl"
        if checksum(path) != stats["sha256"]:
            raise ValueError(f"Changed input {path}")
        for line in path.read_bytes().splitlines():
            row = json.loads(line)
            rows.append(dict(row, source="massive", id=f"massive:{row['id']:08}"))
    frozen = {row["id"] for row in rows}
    report = dict(massive=manifest, sources={}, splits={},
                  pipeline_sha256=checksum(Path(__file__)),
                  filter_sha256=checksum(Path(__file__).with_name("corpus.py")))
    for source in ("daily", "wiki"):
        path = root / source / "tel_Telu.tsv"
        start = len(rows)
        for n, (en, te) in enumerate(pairs(path), 1):
            rows.append(dict(id=f"{source}:{n:08}", source=source,
                             split=partition(en), en=en, te=te))
        report["sources"][source] = dict(
            pairs=len(rows) - start, sha256=checksum(path),
            url=f"https://huggingface.co/datasets/ai4bharat/BPCC/blob/main/{source}/tel_Telu.tsv",
            attribution="AI4Bharat, IndicTrans2, Gala et al. (2023)",
            license="https://creativecommons.org/licenses/by/4.0/",
            changes="Script filtered, partitioned and deduplicated with MASSIVE")
    output, rejected = prepare(rows, frozen=frozen)
    if not frozen.issubset({r["id"] for group in output.values() for r in group}):
        raise ValueError("Existing MASSIVE split changed")
    dest.mkdir(parents=True)
    (dest / "MASSIVE-LICENSE").write_bytes((base / "LICENSE").read_bytes())
    for split in SPLITS.values():
        records = output[split]
        path = dest / f"{split}.jsonl"
        with path.open("wb") as stream:
            for row in records:
                stream.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
        report["splits"][split] = dict(
            pairs=len(records), sha256=checksum(path), rejected=rejected[split],
            by_source={s: sum(r["source"] == s for r in records)
                       for s in ("massive", "wiki", "daily")},
            utf8_bytes={l: sum(len(r[l].encode()) for r in records) for l in LANGUAGES})
    (dest / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(build()["splits"], indent=2))
