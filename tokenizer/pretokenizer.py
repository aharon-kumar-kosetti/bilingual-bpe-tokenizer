"""Lossless chunk boundaries shared by training and inference."""
import regex

CLUSTERS = regex.compile(r"\X")
LETTERS = regex.compile(r"\p{L}")
TELUGU = regex.compile(r"\p{Script=Telugu}")
LATIN = regex.compile(r"\p{Script=Latin}")


def _kind(unit):
    first = unit[0]
    if unit.isspace():
        return "space"
    if LETTERS.match(first):
        if TELUGU.match(first):
            return "telugu"
        if LATIN.match(first):
            return "latin"
        return "letter"
    if first.isdecimal():
        return "digit"
    return "other"


def _units(text, splitter):
    for match in CLUSTERS.finditer(text):
        cluster = match[0]
        if splitter == "legacy" and LETTERS.match(cluster):
            yield from cluster
        else:
            yield cluster


def split(text, *, splitter="cluster", whitespace="separate"):
    if splitter not in ("cluster", "legacy") or whitespace not in ("separate", "leading"):
        raise ValueError("Unknown splitting mode")
    previous = None
    buffer = []
    for unit in _units(text, splitter):
        kind = _kind(unit)
        attach = (whitespace == "leading" and previous == "space"
                  and buffer == [" "] and kind in ("telugu", "latin", "letter"))
        if buffer and not attach and (kind != previous or kind == "other"):
            yield "".join(buffer)
            buffer.clear()
        buffer.append(unit)
        previous = kind
    if buffer:
        yield "".join(buffer)
