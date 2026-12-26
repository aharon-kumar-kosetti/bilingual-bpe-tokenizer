from itertools import pairwise

from .pairs import merge
from .pretokenizer import split


def encode(text, model):
    result = []
    ranks = model.ranks
    for chunk in split(text, splitter=model.splitter, whitespace=model.whitespace):
        ids = tuple(chunk.encode())
        while len(ids) > 1:
            available = (pair for pair in pairwise(ids) if pair in ranks)
            winner = min(available, key=ranks.get, default=None)
            if winner is None:
                break
            ids = merge(ids, winner, ranks[winner])
        result.extend(ids)
    return result


def encode_messages(messages, model):
    """Serialize (role, text) messages. Text cannot inject control IDs."""
    result = []
    for role, text in messages:
        if role not in ("system", "user", "assistant"):
            raise ValueError("Invalid role")
        result.append(model.controls[role])
        result.extend(encode(text, model))
        result.append(model.controls["end_of_text"])
    return result
