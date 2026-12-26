from collections import Counter
from itertools import pairwise


def count_pairs(ids):
    return Counter(pairwise(ids))


def best_pair(english, telugu, scoring="balanced"):
    """Compare exact integer scores. Counter supplies zero for missing keys."""
    if scoring not in ("balanced", "raw"):
        raise ValueError("Unknown scoring mode")
    e, t = english.total(), telugu.total()
    # Multiply both normalized terms by the common denominator 2 * e * t.
    we, wt = (t, e) if scoring == "balanced" and e and t else (1, 1)

    def order(pair):
        return (-(we * english[pair] + wt * telugu[pair]), pair)

    return min(english.keys() | telugu.keys(), key=order, default=None)


def merge(ids, pair, new_id):
    result = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            result.append(new_id)
            i += 2
        else:
            result.append(ids[i])
            i += 1
    return tuple(result)
