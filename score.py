"""Score saved outputs separately from prediction generation. Standard library only."""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev
from unicodedata import normalize

from fetch import verify
from predict import read, systems

OUT = Path("results")
TEAMS = {
    "CLUZH": ("cluzh_part1_kaz_large", 58.375),
    "OSU": ("osu_part1_kaz_large", 49.198),
    "TuMorph": ("tuemorph_main_kaz_large", 53.611),
    "Flexica": ("umelb_part1_kaz_large", 34.203),
    "UBC": ("ubc_part1_kaz_small", 65.747),
}


def nfc(word):
    return normalize("NFC", word.strip())


def describe(rows):
    keys = {(r[0], r[-1]) for r in rows}
    return dict(n=len(rows), keys=len(keys), lemmas=len({r[0] for r in rows}),
                tags=len({r[-1] for r in rows}), pos=dict(Counter(r[-1][0] for r in rows)))


def partitions(train, rows):
    lemmas = {x for x, _, _ in train}
    tags = {t for _, _, t in train}
    names = {(True, True): "both", (False, True): "tag", (True, False): "lemma",
             (False, False): "neither"}
    return [names[x in lemmas, t in tags] for x, _, t in rows]


def measures(rows, predictions, parts):
    assert len(rows) == len(predictions) == len(parts)
    groups = defaultdict(list)
    lemmas = defaultdict(list)
    for (x, y, t), p, part in zip(rows, predictions, parts):
        ok = int(nfc(y) == nfc(p))
        lemmas[x].append(ok)
        for group in ("all", part, t[0], "new_tag" if part in ("lemma", "neither") else "seen_tag"):
            groups[group].append(ok)
    summary = {k: dict(hits=sum(s), n=len(s), acc=mean(s)) for k, s in groups.items()}
    summary["macro_lemma"] = mean(mean(s) for s in lemmas.values())
    return summary


def bootstrap(rows, proposed, rivals, draws=5000):
    # A lemma is the resampling unit. The estimand is row-weighted accuracy.
    data = defaultdict(lambda: [0] * (2 + len(rivals)))
    wins = Counter()
    losses = Counter()
    for i, (x, y, _) in enumerate(rows):
        good = int(nfc(proposed[i]) == nfc(y))
        data[x][0] += 1
        data[x][1] += good
        for j, (name, pred) in enumerate(rivals.items()):
            diff = good - int(nfc(pred[i]) == nfc(y))
            data[x][2+j] += diff
            wins[name] += int(diff > 0)
            losses[name] += int(diff < 0)
    rng = random.Random(42)
    blocks = list(data.values())
    samples = []
    for _ in range(draws):
        totals = list(map(sum, zip(*rng.choices(blocks, k=len(blocks)))))
        samples.append([s/totals[0] for s in totals[1:]])
    result = {}
    for name, column in zip(["composer", *rivals], zip(*samples)):
        values = sorted(column)
        result[name] = dict(interval=[values[int(draws*.025)], values[int(draws*.975)-1]])
        if name in rivals:
            result[name].update(wins=wins[name], losses=losses[name],
                                delta=(wins[name]-losses[name])/len(rows))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--without-neural", action="store_true")
    args = parser.parse_args()
    Path("tmp").mkdir(exist_ok=True)
    verify()
    train, dev, inputs, test = map(read, ("kaz_large.train", "kaz.dev", "kaz.test", "kaz.gold"))
    assert inputs == [[x, t] for x, _, t in test]
    keys = [{(x, t) for x, _, t in split} for split in (train, dev, test)]
    assert not (keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2])
    preds = json.loads((OUT / "predictions.json").read_text(encoding="utf8"))
    dev_parts = partitions(train, dev)
    test_parts = partitions(train, test)
    scores = {"data": dict(train=describe(train), dev=describe(dev), test=describe(test)),
              "dev": {}, "test": {}, "neural": {}}
    for name, system in systems(train).items():
        assert preds[name] == [system(x, t) for x, t in inputs]
        scores["dev"][name] = measures(dev, [system(x, t) for x, _, t in dev], dev_parts)
    for name, (file, _) in TEAMS.items():
        team = read("predictions_" + file + ".test")
        assert inputs == [[x, t] for x, _, t in team]
        preds[name] = [y for _, y, _ in team]
    if not args.without_neural:
        for seed in (42, 43, 44):
            log = json.loads((OUT / f"neural_{seed}.json").read_text(encoding="utf8"))
            assert seed == log["seed"] and len(log["history"]) == 30
            name = f"transformer_{seed}"
            preds[name] = log["test"]
            scores["neural"][name] = max(log["history"], key=lambda row: row["dev"])
    for name, predictions in preds.items():
        m = scores["test"][name] = measures(test, predictions, test_parts)
        if name in TEAMS:
            assert round(m["all"]["acc"]*100, 3) == TEAMS[name][1]
        print(f"{name:16}", *(f"{m[k]['acc']*100:6.2f}" for k in
              ("all", "both", "lemma", "tag", "neither", "N", "V", "new_tag")))
    if scores["neural"]:
        runs = [scores["test"][name]["all"]["acc"] for name in scores["neural"]]
        scores["seed_summary"] = dict(mean=mean(runs), sd=stdev(runs))
    scores["bootstrap"] = bootstrap(test, preds["composer"],
                                    {k: preds[k] for k in ("UBC", "grammar", "stems_only")})
    # Diagnostic: withhold every training row whose lemma is in the test inputs.
    excluded = {x for x, _ in inputs}
    reduced = [r for r in train if r[0] not in excluded]
    blind = systems(reduced)["composer"]
    reduced_pred = [blind(x, t) for x, t in inputs]
    scores["stress"] = dict(train=describe(reduced), test=measures(test, reduced_pred,
                                                                  partitions(reduced, test)))
    with Path("review.tsv").open(encoding="utf8") as f:
        review = list(csv.DictReader(f, delimiter="\t"))
    errors = [i for i, (r, p) in enumerate(zip(test, preds["composer"]), 1) if nfc(r[1]) != nfc(p)]
    assert errors == [int(r["row"]) for r in review]
    scores["review"] = dict(Counter(r["category"] for r in review))
    exposed = {t for _, _, t in train + dev}
    unseen = [i for i, (_, _, t) in enumerate(test) if t not in exposed]
    scores["outside_train_dev"] = dict(n=len(unseen), tags=len({test[i][-1] for i in unseen}),
                                      hits=sum(nfc(preds["composer"][i]) == nfc(test[i][1]) for i in unseen))
    with Path("tmp").joinpath("errors.tsv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["row", "lemma", "gold", "tags", "output", "category", "note"])
        for i, reason in zip(errors, review):
            writer.writerow([i, *test[i-1], preds["composer"][i-1], reason["category"], reason["note"]])
    with (OUT / "audit.tsv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["row", "pos", "overlap", *preds, "stress"])
        for i, ((x, y, t), part) in enumerate(zip(test, test_parts)):
            writer.writerow([i+1, t[0], part, *[int(nfc(v[i]) == nfc(y)) for v in preds.values()],
                             int(nfc(reduced_pred[i]) == nfc(y))])
    (OUT / "metrics.json").write_text(json.dumps(scores, indent=2)+"\n", encoding="utf8")
    # Reconstruct a three-column file for the official scorer outside the repository outputs.
    Path("tmp/official").mkdir(parents=True, exist_ok=True)
    Path("tmp/official/kaz_large.test").write_text(
        "".join(f"{x}\t{p}\t{t}\n" for (x, t), p in zip(inputs, preds["composer"])), encoding="utf8")


if __name__ == "__main__":
    main()
