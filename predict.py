"""Predict with training data and inputs only. No dev labels or gold file."""
import argparse
import json
from pathlib import Path

from model import Composer, Suffix


def read(name):
    return [line.split("\t") for line in Path("data", name).read_text(encoding="utf8").splitlines()]


def systems(train):
    return {
        "copy": lambda x, t: x,
        "suffix": Suffix(train),
        "back_only": Composer(harmony=False),
        "grammar": Composer(),
        "votes_only": Composer(train, memory=False),
        "stems_only": Composer(train, vote=False),
        "composer": Composer(train),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("lemma", nargs="?")
    parser.add_argument("tag", nargs="?")
    args = parser.parse_args()
    train = read("kaz_large.train")
    if args.lemma and args.tag:
        print(Composer(train)(args.lemma, args.tag))
        return
    if args.lemma or args.tag:
        parser.error("Provide both lemma and tag, or neither.")
    test = read("kaz.test")
    predictions = {name: [model(x, t) for x, t in test] for name, model in systems(train).items()}
    Path("results").mkdir(exist_ok=True)
    Path("results/predictions.json").write_text(json.dumps(predictions, ensure_ascii=False, indent=1),
                                                encoding="utf8")


if __name__ == "__main__":
    main()
