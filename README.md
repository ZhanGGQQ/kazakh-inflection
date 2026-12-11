# SMS Spam Filtering Across Unseen Message Templates

NLP Course · Final Project · Autumn 2026

We test whether spam filters trained on English SMS generalize to held-out message templates. The experiment compares ordinary stratified five-fold cross-validation with five-fold cross-validation that holds out entire template groups.

[Read the project report](output/pdf/sms-spam-report.pdf)

## Results

| Model | Row-level spam F1 | Grouped spam F1 | Grouped mean AP |
| --- | ---: | ---: | ---: |
| Majority (ham) | 0.00% | 0.00% | 13.41% |
| Word TF-IDF + Naive Bayes | 84.81% | 80.96% | 95.81% |
| Word TF-IDF + linear SVM | 95.59% | 94.99% | 98.18% |
| Character TF-IDF + linear SVM | 96.55% | **95.78%** | 98.63% |
| Word and character TF-IDF + linear SVM | **96.70%** | 95.71% | **98.73%** |

In the row-level evaluation, 820 of 5,574 held-out messages shared a template group with a training message. Under grouped evaluation that count was zero. Grouping lowered hybrid F1 by 0.99 percentage points. Its grouped F1 difference against the word SVM was +0.71 pp (paired 95% percentile interval −0.08 to +1.48 pp).

## Reproduce

Use Python 3.12 and run these commands from the repository directory. The experiment runs on CPU.

```sh
python -m pip install -r requirements.txt
python experiment.py
```

The script downloads the [official UCI archive](https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip) to `data/sms-spam-collection.zip`. For offline runs use `python experiment.py --archive path/to/official.zip`. Use `--output path` to keep a new run separate from the committed results.

- `experiment.py` loads the data, derives template groups, and evaluates five models using both protocols.
- `results/metrics.json` records corpus statistics, fold counts, scores, bootstrap interval, software versions and archive SHA-256.
- `results/*_predictions.csv` contains out-of-fold labels, decisions, scores and fold assignments. Row IDs are one-based positions in the parsed UCI file. SVM scores are signed margins. The other scores are model probabilities.
- `results/error_review.json` contains redacted excerpts and observations for three grouped test errors.

### Rebuild the PDF

```sh
python -m pip install reportlab==5.1.3
python report.py
```

Use `--author "Full Name"` to add a name and `--repository URL` to add a published repository link. The report follows the section order in the [course template](https://www.overleaf.com/read/vyqdnhjfjnwh).

## Data and protocol

[SMS Spam Collection](https://doi.org/10.24432/C5CC84), Almeida and Hidalgo, 2011, UCI Machine Learning Repository, is provided under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This study retains all 5,574 original labels and derives 4,992 template groups without using those labels. The source archive is downloaded at run time.

The grouping step normalizes Unicode, case and whitespace, replaces URLs and digit runs with markers, and extracts word tokens. Exact normalized templates are joined. Templates with at least four distinct word bigrams are additionally joined when their bigram Jaccard similarity is at least 0.75. Connected components become group IDs. Each text pipeline learns its vocabulary and IDF only on training rows. Fixed settings and seed 42 are used throughout.

The labels and collection sources reflect a historical dataset. Groups approximate text templates and can miss paraphrases. Scores from published experiments that use other splits are reported in the PDF with their evaluation protocols.
