import argparse
import json
from pathlib import Path
import sys

from . import Model, train, encode, decode
from .pretokenizer import split
from .corpus import documents


def read(path):
    return path.read_bytes().decode("utf-8")


def main():
    parser = argparse.ArgumentParser(description="Telugu-English byte-level BPE")
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    for language in ("english", "telugu"):
        fit.add_argument("--" + language, type=Path, nargs="+")
    fit.add_argument("--corpus", type=Path)
    fit.add_argument("--size", type=int, default=1024)
    fit.add_argument("--scoring", choices=["balanced", "raw"], default="balanced")
    fit.add_argument("--splitter", choices=["cluster", "legacy"], default="cluster")
    fit.add_argument("--whitespace", choices=["separate", "leading"], default="separate")
    fit.add_argument("--output", type=Path, required=True)
    for name in ("encode", "decode", "inspect"):
        command = commands.add_parser(name)
        command.add_argument("model", type=Path)
        command.add_argument("input", type=Path)

    args = parser.parse_args()
    try:
        if args.command == "train":
            if args.output.exists():
                parser.error("Choose a new output path to avoid overwriting files")
            if args.corpus and not (args.english or args.telugu):
                pools = documents(args.corpus, "en"), documents(args.corpus, "te")
            elif args.english and args.telugu and not args.corpus:
                pools = map(read, args.english), map(read, args.telugu)
            else:
                parser.error("Choose --corpus or both --english and --telugu")
            model = train(*pools,
                          target_size=args.size, scoring=args.scoring,
                          splitter=args.splitter, whitespace=args.whitespace)
            model.save(args.output)
            print(json.dumps(dict(size=model.size, target=args.size, merges=len(model.merges))))
            return

        model = Model.load(args.model)
        text = read(args.input)
        if args.command == "decode":
            ids = json.loads(text)
            if not isinstance(ids, list):
                raise ValueError("Expected a JSON array of IDs")
            sys.stdout.buffer.write(decode(ids, model).encode())
        elif args.command == "encode":
            print(json.dumps(encode(text, model)))
        else:
            for chunk in split(text, splitter=model.splitter, whitespace=model.whitespace):
                record = dict(chunk=chunk, bytes=len(chunk.encode()), ids=encode(chunk, model))
                sys.stdout.buffer.write((json.dumps(record, ensure_ascii=False) + "\n").encode())
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
