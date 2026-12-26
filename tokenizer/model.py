"""A model stores merge history in rank order. No executable serialization."""
from dataclasses import dataclass, asdict
from pathlib import Path
from functools import cached_property
import json
import re

CONTROLS = ("system", "user", "assistant", "end_of_text", "padding")
MIN_SIZE = 256 + len(CONTROLS)


@dataclass(frozen=True)
class Model:
    merges: tuple[tuple[int, int], ...]
    target_size: int
    manifest_sha256: str
    splitter: str = "cluster"
    whitespace: str = "separate"
    scoring: str = "balanced"

    def __post_init__(self):
        if type(self.target_size) is not int or self.target_size < self.size:
            raise ValueError("Invalid vocabulary budget")
        if self.splitter not in ("cluster", "legacy") or self.whitespace not in ("leading", "separate"):
            raise ValueError("Invalid splitter settings")
        if self.scoring not in ("raw", "balanced"):
            raise ValueError("Invalid scoring mode")
        if not re.fullmatch("[0-9a-f]{64}", self.manifest_sha256):
            raise ValueError("Invalid manifest digest")
        lengths = [1] * 256
        seen = set()
        for pair in self.merges:
            if len(pair) != 2 or any(type(i) is not int or not 0 <= i < len(lengths) for i in pair):
                raise ValueError("Invalid merge reference")
            if pair in seen:
                raise ValueError("Duplicate merge")
            seen.add(pair)
            lengths.append(lengths[pair[0]] + lengths[pair[1]])
            if lengths[-1] > 1_048_576:
                raise ValueError("Token exceeds 1 MiB safety limit")

    @property
    def size(self):
        return MIN_SIZE + len(self.merges)

    @property
    def controls(self):
        return {name: 256 + len(self.merges) + i for i, name in enumerate(CONTROLS)}

    @cached_property
    def ranks(self):
        return {pair: i for i, pair in enumerate(self.merges, 256)}

    def save(self, path):
        data = dict(asdict(self), version=1, size=self.size, controls=self.controls)
        Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_bytes())
        try:
            if data.pop("version") != 1:
                raise ValueError("Unsupported model version")
            size, controls = data.pop("size"), data.pop("controls")
            data["merges"] = tuple(tuple(pair) for pair in data["merges"])
            model = cls(**data)
            if size != model.size or controls != model.controls:
                raise ValueError("Inconsistent vocabulary metadata")
            return model
        except (TypeError, KeyError, AttributeError) as exc:
            raise ValueError("Malformed model") from exc
