"""Build the course PDF from results/metrics.json and reviewed error examples."""

import argparse
import json
from html import escape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

OUTPUT = Path("output/pdf/sms-spam-report.pdf")
NAVY = colors.HexColor("#17283B")
TEAL = colors.HexColor("#106A6C")
GRAY = colors.HexColor("#4B5C6D")
RULE = colors.HexColor("#CEDADF")
PALE = colors.HexColor("#EDF5F5")
NAMES = {
    "majority": "Majority (ham)", "word_nb": "Word NB", "word_svm": "Word SVM",
    "char_svm": "Character SVM", "word_char_svm": "Word + character SVM",
}
styles = {
    "title": ParagraphStyle("Title", fontName="Times-Bold", fontSize=24, leading=27,
                            textColor=NAVY, spaceAfter=12),
    "section": ParagraphStyle("Section", fontName="Times-Bold", fontSize=15, leading=18,
                              textColor=NAVY, spaceBefore=11, spaceAfter=5, keepWithNext=True),
    "sub": ParagraphStyle("Subsection", fontName="Times-Bold", fontSize=11.5, leading=14,
                          textColor=TEAL, spaceBefore=6, spaceAfter=4, keepWithNext=True),
    "body": ParagraphStyle("Body", fontName="Times-Roman", fontSize=11, leading=14.4,
                           textColor=NAVY, spaceAfter=7),
    "small": ParagraphStyle("Small", fontName="Helvetica", fontSize=8.2, leading=11,
                            textColor=GRAY, spaceBefore=4, spaceAfter=7),
    "cell": ParagraphStyle("Cell", fontName="Helvetica", fontSize=8.5, leading=11, textColor=NAVY),
    "header_cell": ParagraphStyle("Header cell", fontName="Helvetica-Bold", fontSize=8.2,
                                  leading=10, textColor=colors.white),
    "number": ParagraphStyle("Number", fontName="Helvetica", fontSize=8.5, leading=11,
                             textColor=NAVY, alignment=TA_CENTER),
    "header_number": ParagraphStyle("Header number", fontName="Helvetica-Bold", fontSize=8.2,
                                    leading=10, textColor=colors.white, alignment=TA_CENTER),
}


def table(headers, rows, widths, numeric_columns=()):
    def cell(value, index, header):
        name = ("header_number" if header else "number") if index in numeric_columns else (
            "header_cell" if header else "cell"
        )
        return Paragraph(escape(str(value)), styles[name])

    data = [[cell(v, i, True) for i, v in enumerate(headers)]]
    data.extend([cell(v, i, False) for i, v in enumerate(row)] for row in rows)
    result = Table(data, colWidths=widths, hAlign="LEFT", repeatRows=1)
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [PALE, colors.white]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, -1), (-1, -1), 0.5, RULE),
    ]))
    return result


def link(url, label):
    return f'<link href="{escape(url, quote=True)}" color="#106A6C"><u>{escape(label)}</u></link>'


def page_chrome(canvas, doc):
    width, height = doc.pagesize
    canvas.setStrokeColor(RULE)
    canvas.line(50, height - 42, width - 50, height - 42)
    canvas.line(50, 42, width - 50, 42)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(GRAY)
    canvas.drawString(50, height - 33, "NLP COURSE  /  FINAL PROJECT  /  AUTUMN 2026")
    canvas.drawString(50, 29, "SMS spam filtering")
    canvas.drawRightString(width - 50, 29, str(doc.page))


def pct(value):
    return f"{100 * value:.2f}"


def build_report(results, review, repository, author, output):
    story = []

    def p(text, style="body"):
        story.append(Paragraph(text, styles[style]))

    protocols = results["protocols"]
    dataset = results["dataset"]
    random = protocols["random"]["metrics"]
    grouped = protocols["grouped"]["metrics"]
    hybrid = grouped["word_char_svm"]
    word = grouped["word_svm"]
    char = grouped["char_svm"]
    report_url = link(repository, repository) if repository else "See the accompanying Git bundle."
    p("SMS Spam Filtering Across Unseen Message Templates", "title")
    if author:
        p(escape(author), "small")
    p("Abstract", "sub")
    p(
        "Random splits can put near-duplicate SMS messages from a single template on both sides of "
        "an evaluation. We compare row-level and template-grouped five-fold cross-validation on "
        "the UCI SMS Spam Collection. A linear SVM combining word and character TF-IDF achieves "
        f"<b>{pct(hybrid['f1'])}% spam F1</b> under grouped evaluation and "
        f"{pct(random['word_char_svm']['f1'])}% under row-level evaluation. "
        f"The grouped word-only and character-only scores are {pct(word['f1'])}% and "
        f"{pct(char['f1'])}%, respectively."
    )
    p(f"<b>Project code.</b> {report_url}")

    p("1  Introduction", "section")
    p(
        "SMS filtering is a binary text classification task. Given one English-language SMS, "
        "the model predicts spam or ham using its text. Missed spam leaves unwanted messages in the "
        "inbox, and blocking legitimate messages can hide important information. Short texts make "
        "this distinction harder because an abbreviation or phrase can appear in either class."
    )
    p(
        "We ask how much the evaluation changes when variants of a message are kept together and "
        "whether combining word and character features helps on held-out groups. The main contribution "
        "is a reproducible comparison of these two split policies and an ablation of the feature sets."
    )
    p("1.1  Team", "sub")
    p(
        f"{escape(author) + ' undertook the project as an individual. ' if author else 'Individual course project. '}"
        "OpenAI Codex assisted with implementation, evaluation and report drafting."
    )

    p("2  Related Work", "section")
    p(
        "Almeida et al. [1] introduced the corpus and benchmarked statistical filters. In a later "
        "study, Almeida et al. [2] compared classifiers and tokenizers using the first 30% of messages "
        "for training. Logistic regression caught more spam than SVM at the cost of more blocked ham. "
        "Al Moubayed et al. [3] used LDA topic proportions and a stacked denoising autoencoder in "
        "ten-fold cross-validation. Their reported mean spam F1 was 90.13% (SD 3.4 pp)."
    )
    story.append(table(
        ("Published method", "Accuracy %", "Spam recall %", "Ham blocked %"),
        [("Linear SVM [2]", "97.64", "83.10", "0.18"),
         ("Logistic regression [2]", "97.59", "95.48", "2.09"),
         ("Boosted NB [2]", "97.50", "84.48", "0.53"),
         ("Topic model + autoencoder [3]", "97.51", "85.59", "0.62")],
        [222, 90, 90, 90], (1, 2, 3),
    ))
    p("Table 1. Published scores use their original evaluation protocols.", "small")

    story.append(PageBreak())
    p("3  Model Description", "section")
    p(
        "The hybrid model combines word unigrams and bigrams with within-word character 3- to 5-grams "
        "(including boundary padding). Word n-grams represent patterns such as prize claims and "
        "callback requests. Character n-grams retain partial words and recurring punctuation or digit "
        "patterns, giving the model evidence when a whole token is rare."
    )
    p(
        "Each branch uses lowercase text, a minimum document frequency of two, sublinear term "
        "frequency 1 + ln(tf), and smoothed inverse document frequency "
        "1 + ln((1 + N)/(1 + df)). Each branch is L2-normalized. The vectors are concatenated and "
        "L2-normalized again before classification. A linear SVM with C = 1 minimizes the L2-regularized "
        "squared hinge loss. A positive decision score predicts spam. The feature vocabulary, IDF "
        "and classifier are re-estimated on the training partition of every fold."
    )
    story.append(table(
        ("Input", "Sparse features", "Decision"),
        [("One raw SMS", "Word (1, 2) + character (3, 4, 5) TF-IDF", "Linear SVM score")],
        [126, 239, 127],
    ))
    p("Figure 1. The feature and classification pipeline.", "small")

    p("4  Dataset", "section")
    p(
        f"The official {link('https://doi.org/10.24432/C5CC84', 'UCI SMS Spam Collection')} "
        f"[4] archive contains {dataset['n']:,} labeled English SMS messages. Its sources include "
        "Grumbletext spam reports from the UK, legitimate SMS from the NUS corpus and Caroline Tagg's "
        "thesis, and both classes from SMS Spam Corpus v.0.1 Big. Each row has an original human-provided "
        f"ham or spam label. The experiment retains {dataset['n'] - dataset['spam']:,} ham and "
        f"{dataset['spam']:,} spam messages ({pct(dataset['spam'] / dataset['n'])}% spam). The code "
        "downloads the CC BY 4.0 archive from UCI and records its SHA-256 fingerprint."
    )
    p(
        "For grouping, we apply Unicode NFKC, case folding and whitespace normalization, replace URLs "
        "and digit runs with fixed markers, then retain word tokens. Identical normalized templates "
        "are grouped. Two remaining templates can be linked when each has at least four distinct word "
        "bigrams and the Jaccard similarity of their bigram sets is at least 0.75. Connected components "
        "define groups, so indirect links keep their members together. Grouping uses text only and "
        "does not change the text fed to the classifiers."
    )
    story.append(table(
        ("Corpus statistic", "Count"),
        [("Unique texts before template normalization", f"{dataset['canonical_unique']:,}"),
         ("Template groups", f"{dataset['groups']:,}"),
         ("Groups with multiple rows", f"{dataset['multirow_groups']:,}"),
         ("Rows in groups with multiple rows", f"{dataset['rows_in_multirow_groups']:,}"),
         ("Largest group", dataset["largest_group"]),
         ("Groups containing both labels", dataset["mixed_label_groups"])],
        [369, 123], (1,),
    ))
    p(
        "Table 2. Unique texts are counted after Unicode, case and whitespace normalization. "
        "Template memberships are derived automatically.", "small"
    )

    story.append(PageBreak())
    p("5  Experiments", "section")
    p("5.1  Metrics", "sub")
    p(
        "Spam is the positive class. Precision = TP / (TP + FP), recall = TP / (TP + FN), and "
        "F1 = 2TP / (2TP + FP + FN). Accuracy = (TP + TN) / N. These metrics are computed from all "
        "out-of-fold decisions pooled across the five folds. Precision is set to zero when a "
        "model predicts no positives. Average precision (AP) summarizes ranked scores as a sum of "
        "precision weighted by each increment in recall, then is averaged over folds."
    )
    p("5.2  Experiment Setup", "sub")
    p(
        "The row-level protocol uses stratified five-fold cross-validation. The grouped protocol uses "
        "stratified group five-fold cross-validation with entire templates assigned to a single fold. "
        "Both use shuffle and seed 42. Each message receives one out-of-fold prediction per protocol "
        "and model. Hyperparameters are fixed, with no tuning or threshold adjustment on held-out data."
    )
    fold_rows = [
        (fold["fold"], f"{fold['train']['n']:,}", fold["train"]["spam"],
         f"{fold['test']['n']:,}", fold["test"]["spam"])
        for fold in protocols["grouped"]["folds"]
    ]
    story.append(table(
        ("Fold", "Train SMS", "Train spam", "Test SMS", "Test spam"),
        fold_rows, [76, 104, 104, 104, 104], (0, 1, 2, 3, 4),
    ))
    p("Table 3. Training and evaluation partitions for the grouped protocol.", "small")
    p(
        "For the paired comparison of the hybrid and word SVM, we draw 2,000 bootstrap samples of "
        "template groups with replacement, using the same groups for both models. The 2.5th and 97.5th "
        "percentiles of the resulting F1 differences describe uncertainty conditional on the saved "
        "out-of-fold predictions. The bootstrap does not refit the models."
    )
    p("5.3  Baselines", "sub")
    p(
        "<b>Majority</b> predicts ham for all messages. <b>Word NB</b> uses the word TF-IDF branch with "
        "multinomial Naive Bayes (additive smoothing alpha = 1). <b>Word SVM</b> and "
        "<b>Character SVM</b> use the same SVM settings as the hybrid with one feature branch each. "
        "The single-branch models measure what each representation contributes under the same protocol."
    )
    p("6  Results", "section")
    rows = [
        (name, pct(random[key]["f1"]), *[pct(grouped[key][metric]) for metric in (
            "accuracy", "precision", "recall", "f1", "mean_ap",
        )])
        for key, name in NAMES.items()
    ]
    story.append(table(
        ("Model", "Row F1", "Group Acc.", "Group Prec.", "Group Rec.", "Group F1", "Group AP"),
        rows, [145, 54, 58, 62, 57, 58, 58], range(1, 7),
    ))
    p("Table 4. Out-of-fold results in percent. Group denotes template-grouped evaluation.", "small")

    story.append(PageBreak())
    p("6  Results (continued)", "section")
    overlap = protocols["random"]["test_rows_with_train_group"]
    spam_overlap = protocols["random"]["test_spam_with_train_group"]
    f1_drop = random["word_char_svm"]["f1"] - hybrid["f1"]
    low, high = results["paired_f1_difference_ci95"]
    p(
        f"In row-level cross-validation, {overlap:,} of {dataset['n']:,} held-out rows "
        f"({pct(overlap / dataset['n'])}%) share a template group with a training message. This "
        f"includes {spam_overlap:,} of {dataset['spam']:,} spam rows "
        f"({pct(spam_overlap / dataset['spam'])}%). There are zero crossings under the grouped "
        f"protocol. The hybrid's spam F1 is {pct(f1_drop)} percentage points lower with grouped folds. "
        "This split comparison also changes fold composition, so the observed gap does not identify "
        "the isolated causal effect of template overlap."
    )
    p(
        f"On held-out groups, the hybrid changes F1 by {100 * (hybrid['f1'] - word['f1']):+.2f} pp "
        f"relative to the word SVM (paired 95% percentile interval {100 * low:+.2f} to {100 * high:+.2f} pp) "
        f"and by {100 * (hybrid['f1'] - char['f1']):+.2f} pp relative to the character SVM. "
        f"It misses {hybrid['fn']} spam messages and incorrectly blocks {hybrid['fp']} legitimate messages, "
        f"compared with {word['fn']} and {word['fp']} for the word baseline. "
        f"{escape(review['comparison'])}"
    )
    story.append(table(
        ("Row", "Gold / output", "Excerpt (redacted) and observation"),
        [(item["row"], item["labels"], item["excerpt"] + " " + item["comment"]) for item in review["examples"]],
        [43, 94, 355],
    ))
    p("Table 5. Selected grouped out-of-fold predictions from the hybrid.", "small")

    p("7  Conclusion", "section")
    p(
        f"On this corpus, enforcing template-disjoint folds reduced hybrid F1 by {pct(f1_drop)} pp. "
        f"The hybrid achieved {pct(hybrid['f1'])}% spam F1 and {pct(hybrid['mean_ap'])}% mean AP on "
        "held-out groups. The historical corpus combines distinct collection sources and lacks a "
        "chronological test split. The template heuristic can miss paraphrases and can group "
        "unrelated short texts, so this experiment characterizes generalization to the derived "
        "groups within this dataset. Published scores use other partitions and cannot establish a "
        "state-of-the-art comparison with this evaluation."
    )
    p("References", "section")
    p("[1] Almeida, T. A., Gómez Hidalgo, J. M., &amp; Yamakami, A. (2011). "
      + link("https://doi.org/10.1145/2034691.2034742",
             "Contributions to the study of SMS spam filtering: New collection and results.")
      + " ACM DocEng, 259-262.", "small")
    p("[2] Almeida, T. A., Gómez Hidalgo, J. M., &amp; Silva, T. P. (2013). "
      + link("https://dergipark.org.tr/en/pub/ijiss/article/167834",
             "Towards SMS spam filtering: Results under a new dataset.")
      + " IJISS, 2(1), 1-18.", "small")
    p("[3] Al Moubayed, N., Breckon, T., Matthews, P., &amp; McGough, A. S. (2016). "
      + link("https://arxiv.org/abs/1606.05554",
             "SMS spam filtering using probabilistic topic modelling and stacked denoising autoencoder.")
      + " arXiv:1606.05554.", "small")
    p("[4] Almeida, T. &amp; Hidalgo, J. (2011). "
      + link("https://doi.org/10.24432/C5CC84", "SMS Spam Collection.")
      + " UCI Machine Learning Repository. CC BY 4.0.", "small")

    output.parent.mkdir(exist_ok=True, parents=True)
    doc = SimpleDocTemplate(
        str(output), pagesize=A4, leftMargin=50, rightMargin=50, topMargin=59, bottomMargin=55,
        title="SMS Spam Filtering Across Unseen Message Templates",
        author=author or "NLP Course Final Project",
    )
    doc.build(story, onFirstPage=page_chrome, onLaterPages=page_chrome)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=Path("results/metrics.json"))
    parser.add_argument("--review", type=Path, default=Path("results/error_review.json"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--repository", default="")
    parser.add_argument("--author", default="")
    args = parser.parse_args()
    build_report(
        json.loads(args.metrics.read_text(encoding="utf-8")),
        json.loads(args.review.read_text(encoding="utf-8")),
        args.repository, args.author, args.output,
    )


if __name__ == "__main__":
    main()
