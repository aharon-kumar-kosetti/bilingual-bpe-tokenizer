from collections import Counter, defaultdict
from hashlib import sha256

from .model import Model, MIN_SIZE
from .pairs import best_pair, count_pairs, merge
from .pretokenizer import split


def train(english, telugu, *, target_size=1024, scoring="balanced",
          splitter="cluster", whitespace="separate"):
    """Each input is an iterable of documents. A string is a single document."""
    settings = dict(splitter=splitter, whitespace=whitespace, scoring=scoring)
    Model((), target_size, "0" * 64, **settings)  # Validate before reading data.
    manifest = []
    frequencies = defaultdict(lambda: [0, 0])
    for language, documents in enumerate((english, telugu)):
        if isinstance(documents, str):
            documents = [documents]
        for document in documents:
            manifest.append(str(language) + sha256(document.encode()).hexdigest())
            for chunk in split(document, splitter=splitter, whitespace=whitespace):
                frequencies[chunk][language] += 1

    # Each distinct chunk needs only one sequence, even across languages.
    sequences = [tuple(chunk.encode()) for chunk in frequencies]
    weights = list(frequencies.values())
    counts = (Counter(), Counter())
    locations = defaultdict(set)

    def update(index, sign):
        for pair, occurrences in count_pairs(sequences[index]).items():
            if sign == 1:
                locations[pair].add(index)
            else:
                locations[pair].remove(index)
                if not locations[pair]:
                    del locations[pair]
            for totals, weight in zip(counts, weights[index]):
                if weight:
                    totals[pair] += sign * occurrences * weight
                    if not totals[pair]:
                        del totals[pair]

    for index in range(len(sequences)):
        update(index, 1)

    history = []
    for rank in range(target_size - MIN_SIZE):
        winner = best_pair(*counts, scoring=scoring)
        if winner is None:
            break
        history.append(winner)
        # Only chunks containing the winner can change their pair counts.
        for index in tuple(locations[winner]):
            update(index, -1)
            sequences[index] = merge(sequences[index], winner, 256 + rank)
            update(index, 1)

    digest = sha256("".join(sorted(manifest)).encode()).hexdigest()
    return Model(tuple(history), target_size, digest, **settings)
