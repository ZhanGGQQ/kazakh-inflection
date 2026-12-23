# Kazakh morphological inflection

**Zhanmukhamet Kozhabek · NLP Course · Autumn 2026**

[Read the eight-page report](output/pdf/kazakh-inflection.pdf) · [Inspect the scores](results/metrics.json) · [Review every error](review.tsv) · [Open the official task](https://github.com/sigmorphon/2022InflectionST)

Given a lemma and grammatical features, generate one exact word form. For instance, `мұғалім` + `N;DAT;PL` yields **мұғалімдерге** (“to the teachers”). No training item has this complete tag bundle. The model applies plural formation before dative case, so the second suffix sees the consonant introduced by the first.

The project uses the Kazakh **large** track of SIGMORPHON–UniMorph 2022, Part 1. A language-specific rule system learns vowel preferences and reusable verb bases from the 7,000 training rows. The rule inventory was designed using train and development examples. Inference needs neither gold answers nor an API.

## Results

| Method | Test accuracy | Familiar lemma, new bundle | Source |
|---|---:|---:|---|
| Copy the lemma | 3.86% | 0.00% | Local |
| Modal suffix edit | 36.41% | 0.00% | Local |
| Transformer editor, three-seed mean | 54.68% | 13.81% | Local |
| CLUZH | 58.38% | 20.87% | Released predictions |
| UBC | 65.75% | 34.38% | Released predictions |
| Abudouwaili et al. (2023) | 68.81% | 40.22% | [Table 4](https://aclanthology.org/2023.conll-1.34.pdf#page=7) |
| Grammar alone | 93.98% | 93.55% | Local |
| **Grammar + learned bases and vowel votes** | **98.65%** | **98.59%** | Local |

The full model matches **1,967 / 1,994** test forms. Its exact-match accuracy exceeds the strongest same-split result identified in the cited studies by **29.84 percentage points**. The [official scorer](https://github.com/sigmorphon/2022InflectionST/blob/e96ceb622317930741913ecf3c31604a00aa44a6/evaluation/evaluate.py) returns 98.646%. The 95% paired bootstrap interval against UBC is +30.61 to +35.11 points, resampling 1,041 lemmas in 5,000 draws. The 2023 paper supplies aggregate scores, so no paired interval is claimed for that comparison.

**Scope.** This is a retrospective experiment using an expert-designed Kazakh grammar. It is specific to the benchmark’s spelling and tag conventions. It is not an official competition submission. The public test has 1,000 rows with a bundle absent from train, but only 14 with a bundle absent from both train and development. All 36 rows with novel lemmas are nouns. The model preserves the corpus’s mixed Latin and Cyrillic spelling and some nonstandard agreement patterns. Do not use it as a general Kazakh spell checker.

## Reproduce without retraining the Transformer

Use Python 3.12 or 3.14 from the repository root. No third-party packages are required for these steps. The first command downloads nine files from a pinned public revision and checks their SHA-256 digests. Repeated runs use the local cache.

```sh
python -X utf8 fetch.py
python -X utf8 predict.py "мұғалім" "N;DAT;PL"
python -X utf8 predict.py
python -X utf8 score.py
python -X utf8 -m unittest -v
```

The single-example command expects a nonempty lemma and a supported UniMorph bundle in the benchmark orthography. Batch prediction reads only `kaz_large.train` and `kaz.test`. The scorer separately opens the answer key, checks every team’s lemma and tag order, recomputes scores and produces `tmp/errors.tsv` with all reference and predicted forms. It also creates `tmp/official/kaz_large.test` for the organizers’ evaluator. Prediction files for all three neural runs are included. If omitting neural results, run `python score.py --without-neural`, then restore the full metrics with `python score.py` before rebuilding the paper.

To independently check the headline score, save [the pinned official evaluator](https://raw.githubusercontent.com/sigmorphon/2022InflectionST/e96ceb622317930741913ecf3c31604a00aa44a6/evaluation/evaluate.py) to `tmp/evaluate.py` and run the following after scoring.

```sh
python -X utf8 tmp/evaluate.py tmp/official data
```

Expected scores for overall, both seen, lemma only, bundle only and neither are 98.646, 98.654, 98.589, 100 and 100 percent.

## Retrain and rebuild

```sh
python -m pip install -r requirements.txt
python -X utf8 neural.py
python -X utf8 score.py
python -X utf8 report.py
```

The three CPU runs use PyTorch 2.14.1+cpu on Python 3.14.8, four threads, seeds 42/43/44, 30 epochs, and first-best development accuracy per seed. Hardware and library differences can affect training. The standard-library classifier is deterministic. For a lighter setup, install only PyTorch to retrain or only ReportLab 4.4.9 to render the paper. The report was built under Python 3.12.14 with Windows Times New Roman and Segoe UI. Set `KAZ_FONTS` to a directory containing `times.ttf`, `timesbd.ttf`, `segoeui.ttf` and `segoeuib.ttf` on other systems. The checked-in PDF is self-contained.

## Audit guide

- [model.py](model.py) contains the grammar, train-only count tables and suffix-edit baseline. [neural.py](neural.py) trains a character Transformer to emit a deletion count and replacement characters.
- [predict.py](predict.py) generates [system outputs](results/predictions.json). The zero-based list index is the one-based source row minus one. The full model is named `composer`.
- [score.py](score.py) recomputes the paper’s comparisons, partitions and stability estimates. [audit.tsv](results/audit.tsv) has one correctness bit per method and row. The stress column removes every training lemma present in test, leaving only 2,230 noun rows, and is a separate diagnostic.
- [review.tsv](review.tsv) assigns a descriptive category to each of 27 errors. This single-reviewer, AI-assisted annotation was made after prediction and does not influence the model. The scorer checks coverage. [test_project.py](test_project.py) checks the split, normalization, transfer and published counts.
- The five replayed outputs match [Kodner et al. (2022), Table 17](https://aclanthology.org/2022.sigmorphon-1.19.pdf#page=25) to three decimals. UBC’s only archived Kazakh output has a `small` filename. It matches the reported UBC overall score in Tables 15 and 17. All group labels here use `kaz_large.train`.

## Data and attribution

The [shared task release](https://github.com/sigmorphon/2022InflectionST/tree/e96ceb622317930741913ecf3c31604a00aa44a6) is pinned in [fetch.py](fetch.py). Original train, development, gold and team files stay outside Git. [UniMorph Kazakh](https://github.com/unimorph/kaz) credits Eleanor Chodroff for verbs and Khuyagbaatar Batsuren for nouns. The sources are Nabiyev (2015), Turkicum (2019) and Polish Wiktionary. The resource lists [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Derived benchmark outputs and error annotations are shared under the same license. Predictions are machine-generated, and the examples retain original orthography. See the report for full citations and assistance disclosure.

The repository retains its original URL. The previous, unrelated [SMS project is preserved in Git history](https://github.com/ZhanGGQQ/nlp-sms-spam-templates/tree/7821aa49282f1fbd6ef2163fb88fc27632c5174c).
