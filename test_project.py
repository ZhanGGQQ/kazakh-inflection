"""Run after python fetch.py. No PyTorch or network needed."""
import csv
import json
import unittest
from pathlib import Path

from fetch import remote, verify
from model import Composer, Suffix
from predict import read
from score import nfc, partitions, measures


class Rules(unittest.TestCase):
    def test_ending_order(self):
        gen = Composer()
        self.assertEqual(gen("үй", "N;PL;LOC"), "үйлерде")
        self.assertEqual(gen("бала", "N;DAT;PL"), "балаларға")
        self.assertEqual(gen("мұғалім", "N;DAT;PL"), gen("мұғалім", "PL;N;DAT"))

    def test_transfer(self):
        rows = [("бiлу", "бiлiп тұpсыңдap", "V;PROG;PL;2;INFM;PRS")]
        self.assertEqual(Composer(rows)("бiлу", "V;PROG;PL;1;PRS"), "бiлiп тұpмыз")
        self.assertNotEqual(Composer()("бiлу", "V;PROG;PL;1;PRS"), "бiлiп тұpмыз")

    def test_unseen_bundle(self):
        self.assertEqual(Suffix([])("үй", "N;LOC;PL"), "үй")

    def test_normalization(self):
        self.assertEqual(nfc("и\u0306"), "й")
        self.assertNotEqual(nfc("i"), nfc("і"))

    def test_paths(self):
        self.assertEqual(remote("predictions_ubc_part1_kaz_small.test"),
                         "predictions/ubc/part1/kaz_small.test")


class Benchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        verify()
        cls.train, cls.dev, cls.test = map(read, ("kaz_large.train", "kaz.dev", "kaz.gold"))

    def test_integrity(self):
        keys = [{(x, t) for x, _, t in rows} for rows in (self.train, self.dev, self.test)]
        self.assertEqual(list(map(len, keys)), [6992, 998, 1994])
        for i, j in [(0, 1), (1, 2), (0, 2)]:
            self.assertTrue(keys[i].isdisjoint(keys[j]))
        self.assertEqual(read("kaz.test"), [[x, t] for x, _, t in self.test])

    def test_saved_results(self):
        model = Composer(self.train)
        out = [model(x, t) for x, t in read("kaz.test")]
        saved = json.loads(Path("results/predictions.json").read_text(encoding="utf8"))
        self.assertEqual(out, saved["composer"])
        m = measures(self.test, out, partitions(self.train, self.test))
        self.assertEqual([m[k]["hits"] for k in ("both", "lemma", "tag", "neither")],
                         [953, 978, 28, 8])
        self.assertEqual(m["all"]["hits"], 1967)
        with Path("review.tsv").open(encoding="utf8") as f:
            review = list(csv.DictReader(f, delimiter="\t"))
        self.assertEqual([int(r["row"]) for r in review],
                         [j for j, (p, (_, y, _)) in enumerate(zip(out, self.test), 1) if nfc(p) != nfc(y)])


if __name__ == "__main__":
    unittest.main()
