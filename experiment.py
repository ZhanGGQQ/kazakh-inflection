"""Evaluate SMS spam classifiers with row-level and template-grouped folds."""

import argparse
import csv
import hashlib
import io
import json
import platform
import re
import unicodedata
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import scipy
import sklearn
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import Normalizer
from sklearn.svm import LinearSVC

DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
SEED = 42
FOLDS = 5
SIMILARITY = 0.75
COMPARISON_BASELINE = "word_svm"
HYBRID = "word_char_svm"
URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
NUMBER = re.compile(r"\d+")
TOKEN = re.compile(r"\w+", re.UNICODE)


def load_dataset(path):
    if not path.exists():
        with urlopen(DATA_URL, timeout=45) as response:
            payload = response.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)

    payload = path.read_bytes()
    with ZipFile(io.BytesIO(payload)) as archive:
        content = archive.read("SMSSpamCollection").decode("utf-8")
    labels, texts = zip(*(line.split("\t", 1) for line in content.splitlines() if line))
    if set(labels) != {"ham", "spam"}:
        raise ValueError("Expected ham and spam labels")
    return np.array(texts), np.array([label == "spam" for label in labels]), hashlib.sha256(payload).hexdigest()


def canonical(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def template(text):
    text = URL.sub(" urlmarker ", canonical(text))
    text = NUMBER.sub("nummarker", text)
    return " ".join(TOKEN.findall(text))


def template_groups(texts):
    """Connect identical normalized messages or high-Jaccard word-bigram pairs."""
    keys = np.array([template(text) for text in texts])
    unique_keys, inverse = np.unique(keys, return_inverse=True)
    vectorizer = CountVectorizer(
        lowercase=False, tokenizer=str.split, token_pattern=None,
        ngram_range=(2, 2), binary=True, dtype=np.int32,
    )
    bigrams = vectorizer.fit_transform(unique_keys)
    counts = bigrams.getnnz(axis=1)
    rows, cols = [], []
    for start in range(0, len(unique_keys), 256):
        intersections = (bigrams[start:start + 256] @ bigrams.T).tocoo()
        left = intersections.row + start
        right = intersections.col
        union = counts[left] + counts[right] - intersections.data
        # Short, generic messages need an identical template to be grouped.
        matches = (left < right) & (counts[left] >= 4) & (counts[right] >= 4)
        matches &= intersections.data >= SIMILARITY * union
        rows.extend(left[matches])
        cols.extend(right[matches])
    adjacency = coo_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, cols)),
        shape=(len(unique_keys), len(unique_keys)),
    )
    _, component = connected_components(adjacency, directed=False)
    return component[inverse]


def models():
    def word():
        return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)

    def char():
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)

    def svm():
        return LinearSVC(C=1.0, dual=True, random_state=SEED)
    return {
        "majority": DummyClassifier(strategy="most_frequent"),
        "word_nb": make_pipeline(word(), MultinomialNB(alpha=1.0)),
        "word_svm": make_pipeline(word(), svm()),
        "char_svm": make_pipeline(char(), svm()),
        HYBRID: make_pipeline(
            FeatureUnion([("word", word()), ("char", char())]),
            Normalizer(),
            svm(),
        ),
    }


def metrics(labels, predicted):
    tp = int(np.count_nonzero(labels & predicted))
    fp = int(np.count_nonzero(~labels & predicted))
    fn = int(np.count_nonzero(labels & ~predicted))
    tn = len(labels) - tp - fp - fn
    return {
        "accuracy": (tp + tn) / len(labels),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def describe(labels, indices):
    return {"n": len(indices), "spam": int(labels[indices].sum())}


def evaluate(texts, labels, groups, protocol):
    grouped = protocol == "grouped"
    splitter = (
        StratifiedGroupKFold(FOLDS, shuffle=True, random_state=SEED)
        if grouped else StratifiedKFold(FOLDS, shuffle=True, random_state=SEED)
    )
    folds = np.full(len(texts), -1)
    predictions, scores, fold_ap = {}, {}, {}
    crossings = np.zeros(len(texts), dtype=bool)
    fold_stats = []
    for fold, (train, test) in enumerate(splitter.split(texts, labels, groups if grouped else None), 1):
        if (folds[test] != -1).any() or len(np.unique(labels[test])) != 2:
            raise RuntimeError("Invalid fold")
        folds[test] = fold
        crossings[test] = np.isin(groups[test], groups[train])
        if grouped and crossings[test].any():
            raise RuntimeError("A template group crossed a grouped fold")
        fold_stats.append({
            "fold": fold, "train": describe(labels, train), "test": describe(labels, test),
            "test_with_train_group": int(crossings[test].sum()),
        })
        for name, model in models().items():
            model.fit(texts[train], labels[train])
            predicted = predictions.setdefault(name, np.zeros(len(texts), dtype=bool))
            score = scores.setdefault(name, np.zeros(len(texts)))
            predicted[test] = model.predict(texts[test])
            if hasattr(model, "decision_function"):
                score[test] = model.decision_function(texts[test])
            else:
                score[test] = model.predict_proba(texts[test])[:, 1]
            fold_ap.setdefault(name, []).append(float(average_precision_score(labels[test], score[test])))
    if (folds == -1).any():
        raise RuntimeError("Some messages have no out-of-fold prediction")
    results = {
        name: {**metrics(labels, predicted), "mean_ap": float(np.mean(fold_ap[name])),
               "fold_ap": fold_ap[name]}
        for name, predicted in predictions.items()
    }
    return results, fold_stats, folds, predictions, scores, crossings


def paired_interval(labels, groups, baseline, hybrid):
    """Resample whole groups of fixed out-of-fold predictions."""
    def group_counts(predictions):
        return np.array([
            np.bincount(groups, weights=mask) for mask in
            (labels & predictions, ~labels & predictions, labels & ~predictions)
        ])

    def f1(counts, indices):
        tp, fp, fn = counts[:, indices].sum(axis=1)
        return 2 * tp / (2 * tp + fp + fn)

    baseline_counts = group_counts(baseline)
    hybrid_counts = group_counts(hybrid)
    n_groups = baseline_counts.shape[1]
    rng = np.random.default_rng(SEED)
    differences = []
    for _ in range(2000):
        sample = rng.integers(n_groups, size=n_groups)
        differences.append(f1(hybrid_counts, sample) - f1(baseline_counts, sample))
    return np.quantile(differences, [0.025, 0.975]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/sms-spam-collection.zip"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()

    texts, labels, digest = load_dataset(args.archive)
    groups = template_groups(texts)
    sizes = np.bincount(groups)
    spam_groups = np.bincount(groups, weights=labels)
    result = {
        "dataset": {
            **describe(labels, np.arange(len(labels))), "archive_sha256": digest,
            "canonical_unique": len({canonical(text) for text in texts}),
            "groups": len(sizes), "multirow_groups": int(np.count_nonzero(sizes > 1)),
            "rows_in_multirow_groups": int(sizes[sizes > 1].sum()),
            "largest_group": int(sizes.max()),
            "mixed_label_groups": int(np.count_nonzero((spam_groups > 0) & (spam_groups < sizes))),
        },
        "config": {"seed": SEED, "folds": FOLDS, "jaccard_threshold": SIMILARITY,
                   "python": platform.python_version(), "numpy": np.__version__,
                   "scipy": scipy.__version__, "sklearn": sklearn.__version__},
        "protocols": {},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for protocol in ("random", "grouped"):
        model_metrics, fold_stats, folds, predictions, scores, crossing = evaluate(texts, labels, groups, protocol)
        result["protocols"][protocol] = {
            "metrics": model_metrics, "folds": fold_stats,
            "test_rows_with_train_group": int(crossing.sum()),
            "test_spam_with_train_group": int((crossing & labels).sum()),
        }
        if protocol == "grouped":
            result["paired_f1_difference_ci95"] = paired_interval(
                labels, groups, predictions[COMPARISON_BASELINE], predictions[HYBRID],
            )
        with (args.output / f"{protocol}_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["row_id", "group_id", "fold", "spam", "group_in_train",
                             *[f"{name}_{item}" for name in predictions for item in ("pred", "score")]])
            for index in range(len(texts)):
                values = [item for name in predictions for item in (int(predictions[name][index]), scores[name][index])]
                writer.writerow([index + 1, groups[index], folds[index], int(labels[index]), int(crossing[index]), *values])
        print(f"Finished {protocol} evaluation.", flush=True)
    with (args.output / "metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
