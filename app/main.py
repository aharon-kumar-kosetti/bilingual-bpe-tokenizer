import json
import sys
import regex
from pathlib import Path
def top_pair(ids):
    pair_counts = {}

    for i in range(len(ids) - 1):
        pair = (ids[i], ids[i + 1])
        pair_counts[pair] = pair_counts.get(pair, 0) + 1

    return max(pair_counts, key=pair_counts.get)


def merge(ids, pair, add_id):
    first, second = pair
    res_tok = []
    pos = 0

    while pos < len(ids):
        if (pos + 1 < len(ids)
            and ids[pos] == first
            and ids[pos + 1] == second):
            res_tok.append(add_id)
            pos += 2
        else:
            res_tok.append(ids[pos])
            pos += 1

    return res_tok

GPT2_PATTERN = r"'(?:[sdmt]|ll|ve|re)| ?\p{L}++| ?\p{N}++| ?[^\s\p{L}\p{N}]++|\s++$|\s+(?!\S)|\s"


def encode_ids(ids, merges):
    while True:
        found = False
        current_pairs = set(zip(ids, ids[1:]))

        for rank, pair in enumerate(merges):
            pair = tuple(pair)

            if pair in current_pairs:
                ids = merge(ids, pair, 256 + rank)
                found = True
                break

        if not found:
            break

    return ids

def byte_to_symbol():
    mapping = {}
    next_code = 256

    for byte in range(256):
        if (33 <= byte <= 126
            or 161 <= byte <= 172
            or 174 <= byte <= 255):
            mapping[byte] = chr(byte)
        else:
            mapping[byte] = chr(next_code)
            next_code += 1

    return mapping


def encode_gpt2(text, vocab_dir):
    vocab_dir = Path(vocab_dir)

    with open(vocab_dir / "vocab.json", encoding="utf-8") as f:
        vocab = json.load(f)

    with open(vocab_dir / "merges.txt", encoding="utf-8") as f:
        next(f)  # Skip the version header
        merges = [tuple(line.split()) for line in f if line.strip()]

    ranks = {pair: rank for rank, pair in enumerate(merges)}
    mapping = byte_to_symbol()
    result = []

    for chunk in regex.findall(GPT2_PATTERN, text):
        symbols = [mapping[b] for b in chunk.encode("utf-8")]

        while len(symbols) >= 2:
            pairs = set(zip(symbols, symbols[1:]))
            available = [p for p in pairs if p in ranks]

            if not available:
                break

            pair = min(available, key=ranks.get)
            symbols = merge(symbols, pair, pair[0] + pair[1])

        result.extend(vocab[symbol] for symbol in symbols)

    return result

def main():
    command = sys.argv[1]

    if command == "bytes":
        with open(sys.argv[2], "rb") as f:
            data = f.read()
        print(json.dumps(list(data)))

    elif command == "top-pair":
        with open(sys.argv[2], "r", encoding="utf-8") as f:
            ids = json.load(f)
        print(json.dumps(list(top_pair(ids))))

    elif command == "merge":
        with open(sys.argv[2], "r", encoding="utf-8") as f:
            ids = json.load(f)

        values = sys.argv[4].split(",")
        pair = (int(values[0]), int(values[1]))
        print(json.dumps(merge(ids, pair, 256)))

    elif command == "train":
        with open(sys.argv[2], "rb") as f:
            ids = list(f.read())

        num_merges = int(sys.argv[4])
        history = []
        add_id = 256

        for _ in range(num_merges):
            if len(ids) < 2:
                break

            pair = top_pair(ids)
            history.append(list(pair))
            ids = merge(ids, pair, add_id)
            add_id += 1

        print(json.dumps(history))
    elif command == "encode":
        with open(sys.argv[2], "rb") as f:
            data = f.read()

        if "--vocab" in sys.argv:
            index = sys.argv.index("--vocab")
            vocab_dir = sys.argv[index + 1]
            result = encode_gpt2(data.decode("utf-8"), vocab_dir)

        else:
            with open(sys.argv[4], "r", encoding="utf-8") as f:
                merges = json.load(f)

            if "--pretokenize" in sys.argv:
                chunks = regex.findall(GPT2_PATTERN, data.decode("utf-8"))
                result = []

                for chunk in chunks:
                    ids = list(chunk.encode("utf-8"))
                    result.extend(encode_ids(ids, merges))
            else:
                result = encode_ids(list(data), merges)

        print(json.dumps(result))
    elif command == "decode":
        with open(sys.argv[2], "r", encoding="utf-8") as f:
            ids = json.load(f)

        with open(sys.argv[4], "r", encoding="utf-8") as f:
            merges = json.load(f)

        # Build the vocabulary
        vocab = [bytes([i]) for i in range(256)]

        for first, second in merges:
            vocab.append(vocab[first] + vocab[second])

        # Reconstruct the original byte buffer
        data = b''.join(vocab[token_id] for token_id in ids)

        # Decode once and handle invalid UTF-8
        text = data.decode("utf-8", errors="replace")
        print(json.dumps(text))
    else:
        raise RuntimeError(f"Unknown command {command}")


if __name__ == "__main__":
    main()