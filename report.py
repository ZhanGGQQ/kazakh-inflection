"""Render the paper from verified metrics. Run from repository root."""
import json
import os
from pathlib import Path
from statistics import mean

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics as fonts
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

repo = "https://github.com/ZhanGGQQ/nlp-sms-spam-templates"
data = "https://github.com/sigmorphon/2022InflectionST"
src = "https://github.com/unimorph/kaz"
acl = "https://aclanthology.org/"
path = Path("output/pdf/kazakh-inflection.pdf")
path.parent.mkdir(parents=True, exist_ok=True)
metrics = json.loads(Path("results/metrics.json").read_text())
models = metrics["test"]
assert models["composer"]["all"]["hits"] == 1967
assert metrics["outside_train_dev"]["hits"] == 14
assert metrics["dev"]["composer"]["all"]["hits"] == 975
runs = list(metrics["neural"])
assert len(runs) == 3
root = Path(os.getenv("KAZ_FONTS", "C:/Windows/Fonts"))
for name, file in zip(("Body", "Bold", "UI", "Strong"), ("times", "timesbd", "segoeui", "segoeuib")):
    fonts.registerFont(TTFont(name, str(root / (file + ".ttf"))))
fonts.registerFontFamily("Body", normal="Body", bold="Bold")
fonts.registerFontFamily("UI", normal="UI", bold="Strong")
c = Canvas(str(path), pagesize=A4, invariant=1)
c.setTitle("Composing Kazakh word forms from stems and suffixes")
c.setAuthor("Zhanmukhamet Kozhabek")
W, H = A4
L, R = 49, W-49
width = R-L
ink, teal, gray, line, pale, blue = "#152942", "#006E69", "#465B70", "#CAD6DC", "#E5F5F2", "#355E95"


def write(x, top, text, size=10, font="UI", color=ink, right=False):
    c.setFillColor(HexColor(color))
    c.setFont(font, size)
    (c.drawRightString if right else c.drawString)(x, H-top, str(text))


def rule(top, color=line, weight=.6, x=L, end=R):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(weight)
    c.line(x, H-top, end, H-top)


def box(x, top, w, h, color):
    c.setFillColor(HexColor(color))
    c.rect(x, H-top-h, w, h, stroke=0, fill=1)


def link(url, label):
    return f'<link href="{url}" color="{teal}"><u>{label}</u></link>'


def p(text, size=12, lead=16.1, after=9, font="Body", color=ink, indent=0):
    global y
    style = ParagraphStyle("p", fontName=font, fontSize=size, leading=lead,
                           textColor=HexColor(color), splitLongWords=False)
    para = Paragraph(text, style)
    _, h = para.wrap(width-indent, H)
    para.drawOn(c, L+indent, H-y-h)
    y += h+after


def small(text, after=11):
    p(text, 9.4, 13.1, after, "UI", gray)


def page(num, label):
    global y
    c.bookmarkPage(str(num))
    c.addOutlineEntry(label, str(num))
    write(L, 33, "NLP COURSE     /     AUTUMN 2026", 8.8, "Strong", teal)
    write(R, 33, "KAZAKH MORPHOLOGICAL INFLECTION", 8.8, "Strong", gray, True)
    rule(43)
    rule(795)
    write(L, 813, "Zhanmukhamet Kozhabek", 9, "UI", gray)
    write(R, 813, f"{num:02}    /    08", 9, "Strong", gray, True)
    y = 61


def end():
    print(c.getPageNumber(), round(y))
    if y > 791:
        print("OVERFLOW")
    c.showPage()


def head(title):
    global y
    write(L, y+20, title, 21, "Bold")
    y += 34


def sub(title):
    global y
    write(L, y+15, title, 13, "Strong", teal)
    y += 23


def table(headers, rows, widths, left=1, hi=(), size=10, height=23):
    global y
    assert abs(sum(widths)-497) < 1
    rule(y, ink, .9)
    for j, row in enumerate([headers]+rows):
        if j in hi:
            box(L, y, width, height, pale)
        pos = L
        for index, (s, w) in enumerate(zip(row, widths, strict=True)):
            right = index >= left
            face = "Strong" if j == 0 or j in hi else "UI"
            fs = size-.5 if j == 0 else size
            if fonts.stringWidth(str(s), face, fs) > w-11:
                print("WIDE", s, w, fonts.stringWidth(str(s), face, fs))
            write(pos+w-6 if right else pos+6, y+height*.5+fs*.34, s, fs, face,
                  teal if j in hi else ink, right)
            pos += w
        y += height
        rule(y, ink if j == 0 else line)
    y += 7


def pct(key, group="all"):
    return f"{100*models[key][group]['acc']:.2f}"


def neural(group="all"):
    return f"{100*mean(models[k][group]['acc'] for k in runs):.2f}"


def interval(name):
    a, b = metrics["bootstrap"][name]["interval"]
    return f"{a*100:.2f} to {b*100:.2f}"


page(1, "Abstract and introduction")
write(L, 86, "Composing Kazakh word forms", 29, "Bold")
write(L, 119, "from stems and suffixes", 29, "Bold")
write(L, 148, "Zhanmukhamet Kozhabek", 12, "Strong", teal)
write(R, 148, "SIGMORPHON–UniMorph 2022  /  Kazakh, large", 10, "UI", gray, True)
y = 171
sub("Abstract")
p("Can an inflection system produce a form when it has never seen the requested combination of grammatical features in training? We test this question on Kazakh. A language-specific generator learns vowel preferences and reusable verb bases from 7,000 annotated forms. Handwritten rules then compose the remaining suffixes. The system matches 1,967 of 1,994 official test targets (98.65%), including 986 of 1,000 rows with a feature bundle absent from training. A published Transformer scores 68.81% on the same test [8]. The result depends on linguistic knowledge and development examples. Only 14 test rows have bundles absent from both training and development.")
p("<b>Code and results</b>   " + link(repo, "github.com/ZhanGGQQ/nlp-sms-spam-templates"), 10.2, 14, 17, "UI")
head("1   Introduction")
p("A translation system may know the Kazakh word for teacher, мұғалім, yet need the form meaning “to the teachers”. Training examples include мұғалімдерді, the accusative plural, and many singular datives. No training row asks for a plural dative. Reusing an entire ending can therefore select a familiar but incorrect case.")
box(L, y, width, 72, pale)
for start, title, val in [(13, "LEMMA", "мұғалім"), (144, "PLURAL", "мұғалімдер"), (303, "DATIVE", "мұғалімдерге")]:
    write(L+start, y+20, title, 8.7, "Strong", teal)
    write(L+start, y+49, val, 18, "Bold")
for x in (106, 266):
    write(L+x, y+48, "→", 17, "UI", teal)
y += 80
small("Figure 1. Official test row 1,017. The plural suffix changes the final consonant that the case rule sees.")
p("We separate two decisions. The first selects a reusable base for the lemma. The second realizes one grammatical feature at a time. This separation lets the model transfer an observed verb base across persons and make a new noun ending from familiar pieces. We measure each contribution and replay five teams’ released predictions on the same rows.")
sub("1.1   Team")
p("<b>Zhanmukhamet Kozhabek</b> is the sole project participant, responsible for the research question, implementation, evaluation and report. OpenAI Codex assisted with the literature search, code, experiments, error annotation and writing.", 11.5, 15)
end()

page(2, "Related work")
head("2   Related Work")
sub("2.1   Inflection as a test of generalization")
p("Kessikbayeva and Cicekli [1] formalized Kazakh morphotactics and sound alternations in a two-level analyzer. Their approach motivates our use of vowel harmony and suffix ordering. We study generation from a supplied lemma and feature bundle. Analysis starts with the surface word, so its scores cannot serve as generation baselines.")
p("Goldman et al. [2] showed how sharing lemmas across splits can inflate apparent generalization. The 2022 shared task [3] distinguishes familiar lemmas from familiar feature bundles. Payne and Kodner [10] found an average 11% drop for unseen lemmas and showed that reducing training vocabulary can magnify it. We report all four overlap categories and the vocabulary size left after removing overlapping lemmas.")
sub("2.2   Competing models on the same Kazakh split")
p("CLUZH [4] learns character edits. OSU [5] conditions a Transformer on an analogous example and falls back to the lemma when the requested cell is absent. This explains the gap in Table 1. TüMorph [6] predicts state distributions with a neural model. Its separate hand-built transducers covered three other languages, so only the neural submission enters our Kazakh comparison.")
table(["System", "Main mechanism", "Both", "Lemma only", "All"],
      [["Flexica [11]", "Alignment rules", "67.70", "0.81", "34.20"],
       ["OSU [5]", "Analogical exemplar", "98.76", "0.00", "49.20"],
       ["TüMorph [6]", "State prediction", "89.96", "17.44", "53.61"],
       ["CLUZH [4]", "Neural transducer", "96.17", "20.87", "58.38"],
       ["UBC [7]", "Reverse positions", "97.52", "34.38", "65.75"],
       ["Abudouwaili et al. [8]", "Syllable features", "97.72", "40.22", "68.81"]],
      [132, 145, 62, 92, 66], 2, (6,), 10, 22)
small("Table 1. Exact match (%). Both means that lemma and bundle occur separately in training. Lemma only means a familiar lemma with a new bundle. First five systems recomputed from [3], Table 17. Last row transcribed from [8], Table 4.")
p("UBC [7] uses reverse positions, type embeddings and data augmentation to help the model copy stems. Abudouwaili et al. [8] use convolutional features, change the input representation and exploit common substrings. Their gain over UBC is 3.06 points overall and 5.84 points on familiar lemmas with new bundles. Even this stronger system misses most forms in that second group.")
p("Kural and Yuret [9] explore separate latent codes for Turkish morphology, including unseen suffixation. We make the separation explicit with named slots in Kazakh. This buys interpretability at the cost of language-specific engineering. Turkish scores would answer a different question.")
end()

page(3, "Model description")
head("3   Model Description")
p("The generator accepts a lemma x and a semicolon-separated bundle t. It treats tags as a set, preserves the original script and emits one string. Two tables fitted on the training split store vowel preferences and verb bases. Neither table indexes an entire target bundle.")
sub("3.1   Learning vowel preferences")
p("For each noun example we try the front and back variants of the rule cascade. A variant gets one vote if it reproduces the full training form. A nominative singular votes equally for both. For verbs, a vote requires a compatible agreement ending. Present progressives are excluded from this vote because the auxiliary can control harmony. A tie falls back to the last recognized vowel in the lemma, with back harmony as the final default.")
p("For example, the front vowel і in мұғалім selects е in the plural and dative suffixes. The nasal м selects д in the plural. Once дер is attached, the base ends in р, so the dative selects ге. The case module only needs the current base and the harmony decision.")
sub("3.2   Nouns and verbs use different decompositions")
p("<b>Nouns.</b> Apply number first. Select the plural onset л, д or т by the final segment and append the low vowel and р. Next realize the requested case or possessive suffix. Before vowel-initial possessives, the implementation voices final қ, к and п in stems with more than one recognized vowel. Short stems and internal vowel deletion remain difficult.")
p("<b>Verbs.</b> Map the tags to imperative, simple past, present, future, perfect, habitual or present progressive. For each training target, remove a compatible agreement suffix. Count candidate bases by lemma, family and polarity. The progressive shares its base across polarities after removal of the auxiliary’s negative marker.")
box(L, y, width, 92, pale)
for j, (title, s) in enumerate([("Training row 4,678", "бiлiп тұpсыңдap   →   бiлiп тұp   +   сыңдap"),
                                ("Test row 1,852", "бiлiп тұp   +   мыз   →   бiлiп тұpмыз"),
                                ("Without memory", "бiлiп жaтыpмыз   (different auxiliary)")]):
    write(L+12, y+22+25*j, title, 10.2, "Strong", teal)
    write(L+151, y+22+25*j, s, 12, "UI")
y += 100
small("Figure 2. A second-person training form supplies the progressive base for a first-person plural prediction. Latin lookalikes in the released strings are retained for exact matching.")
sub("3.3   Resolving ambiguity")
p("Choose the most frequent compatible base. Break ties in favor of the regular rule output and then by descending Unicode order. If the table is empty, strip the infinitive ending and generate the base by rule. Finally append agreement. Some negative present plurals in training exhibit shifted person endings. The generator models that convention explicitly, which limits its use as a normative grammar.")
end()

page(4, "Dataset")
head("4   Dataset")
p("We use Part 1 of the SIGMORPHON–UniMorph 2022 shared task [3]. Each row asks for a Kazakh surface form given a lemma and morphological features. The "+link(src, "UniMorph Kazakh collection")+" credits Chodroff and Batsuren. It draws nouns from Polish Wiktionary and verbs from guides by Nabiyev (2015) and Turkicum (2019). The resource lists "+link("https://creativecommons.org/licenses/by-sa/3.0/", "CC BY-SA 3.0")+".")
table(["Official file", "Rows", "Lemmas", "Bundles", "Nouns", "Verbs"],
      [["kaz_large.train", "7,000", "1,688", "60", "5,366", "1,634"],
       ["kaz.dev", "998", "628", "110", "642", "356"],
       ["kaz.test / kaz.gold", "1,994", "1,041", "119", "1,418", "576"]],
      [137, 70, 80, 76, 67, 67], height=24)
small("Table 2. Counts computed from the pinned release. Lemmas and complete tag strings are counted separately within each split. All 113 training verb lemmas recur in the test set.")
sub("4.1   Real examples and notation")
table(["Split and row", "Lemma", "Bundle", "Reference"],
      [["Train 1,893", "мұғалім", "N;ACC;PL", "мұғалімдерді"],
       ["Train 4,678", "бiлу", "V;PROG;PL;2;INFM;PRS", "бiлiп тұpсыңдap"],
       ["Dev 12", "етікші", "N;ABL;PL", "етікшілерден"],
       ["Test 995", "құс", "N;ABL;SG", "құстан"],
       ["Test 1,017", "мұғалім", "N;DAT;PL", "мұғалімдерге"]],
      [96, 85, 179, 137], 4, (), 10, 23)
small("Table 3. One-based file positions. N and V indicate part of speech. ACC, ABL and DAT mean accusative, ablative and dative. PL and SG indicate number. The verb is an informal second-person plural present progressive.")
sub("4.2   Split audit")
p("The 7,000 training rows contain 6,992 distinct lemma–bundle pairs. Eight pairs have two surface realizations. We keep both and count both votes. No pair crosses train, development or test boundaries. The labels are supplied by the organizers. Our added annotation assigns one descriptive category to each model error after scoring.")
p("Of the 1,000 test rows with bundles absent from training, 986 have a bundle represented in development. Only 14 rows, covering three bundles, fall outside both splits. Handwritten rules reflect development examples, including possessive and ablative forms. A claim of fully unseen grammar would therefore overstate what the split measures.")
sub("4.3   Access and preprocessing")
p("Run <b>python fetch.py</b> to download the "+link(data+"/tree/main/part1/surprise_languages","official files")+" and team outputs. The script verifies SHA-256 digests. UTF-8 tabs separate columns. Internal spaces and Latin letters resembling Cyrillic stay intact. The scorer trims outer whitespace and normalizes Unicode to NFC. We use the large condition only.",11.6,15.4)
end()

page(5, "Experiments")
head("5   Experiments")
sub("5.1   Metrics")
p("The primary metric is exact-match accuracy. For row i, compare the complete prediction with the reference after the organizers’ normalization. A single wrong character counts as an error. All rows receive equal weight.")
box(L, y, width, 42, pale)
write(L+17, y+26, "Accuracy  =  (100 / n)  ×  Σᵢ  1 [ NFC(predictionᵢ) = NFC(referenceᵢ) ]", 13, "Bold", teal)
y += 54
p("We also average each lemma’s accuracy with equal weight. Paired uncertainty uses 5,000 bootstrap draws with seed 42. Each draw samples 1,041 test lemmas with replacement, keeps all their rows together and recomputes row-weighted accuracy differences. Intervals use the 2.5th and 97.5th percentiles. They condition on fixed predictions and omit training variability.")
sub("5.2   Experiment setup")
p("The official split is fixed. We designed the rules with train and development examples, fitted the counts on train alone, and generated the proposed system’s predictions from kaz.test before scoring against kaz.gold. The neural training process reads train, development and the unlabeled test file. A separate scorer verifies input order against all five teams and rejects any mismatch.")
p("We reproduce Table 17 of Kodner et al. [3] using the released files. UBC’s file is named kaz_small.test. Its 1,311 matches reproduce the UBC value in both tables 15 and 17. We use the large training split to define all overlap groups and make no inference about UBC’s training size from that filename.")
sub("5.3   Baselines")
p("<b>Copy and suffix edits.</b> The simplest baseline returns the lemma. The second extracts a deletion count and appended tail from the longest common prefix of each training pair. It looks up the modal edit for a bundle and final character, then backs off to the bundle, then to copying.")
p("<b>Transformer editor.</b> The encoder reads individual tags, a separator and reversed lemma characters. The decoder emits a deletion token, replacement characters and an end token. Greedy decoding reconstructs the word. This trains an independent neural baseline with the same tail-edit representation, avoiding a need to regenerate the whole stem.")
p("Each of two encoder and two decoder layers has four attention heads, width 64, feed-forward width 128 and dropout 0.1. We use learned positions, teacher forcing, cross-entropy, AdamW, batch size 128 and gradient clipping at 1. The learning rate follows a cosine schedule from 0.002 to 0.0002 over 30 epochs. For seeds 42, 43 and 44, we keep the first epoch maximizing development accuracy.")
p("<b>Ablations.</b> We test regular rules alone, add each learned table independently and combine both. A separate control forces the back-vowel default in the rule generator while preserving auxiliary-conditioned progressive agreement.", 11.6, 15.4)
end()

page(6, "Results")
head("6   Results")
sub("6.1   Exact match on the official test")
p("The full system makes 27 errors, compared with 683 for UBC. Its accuracy exceeds the 68.81% reported by Abudouwaili et al. [8] by 29.84 percentage points. The difference is concentrated in requests for feature bundles missing from the training set.")
groups = ["all", "both", "lemma", "tag", "neither"]
table(["Model", "Overall", "Both", "Lemma only", "Tags only", "Neither"],
      [[label]+[neural(g) if key == "nn" else pct(key,g) for g in groups]
       for label, key in [("Copy lemma", "copy"), ("Suffix edits", "suffix"),
                          ("Transformer, mean", "nn"), ("UBC [7]", "UBC")]] +
      [["CoNLL 2023 [8]", "68.81", "97.72", "40.22", "96.43", "25.00"],
       ["Rules alone"]+[pct("grammar",g) for g in groups],
       ["Full system"]+[pct("composer",g) for g in groups],
       ["Test rows", "1,994", "966", "992", "28", "8"]],
      [139, 67, 63, 87, 74, 67], 1, (7,), 10, 22)
small("Table 4. Accuracy (%) by training overlap. The final two columns contain only nouns. Each error changes the last column by 12.5 points. The official evaluator returned 98.646% overall for the full system.")
sub("6.2   Where the gain comes from")
for j, (name, key) in enumerate([("Transformer", "nn"), ("UBC", "UBC"), ("Full system", "composer")]):
    start = y + j*46
    write(L, start+24, name, 10.2, "Strong")
    for k, (group, color) in enumerate([("seen_tag", blue), ("new_tag", teal)]):
        v = float(neural(group) if key=="nn" else pct(key, group))
        top = start+5+16*k
        box(L+101, top, 310, 10, "#EDF1F5")
        box(L+101, top, 3.1*v, 10, color)
        write(R-4, top+9, f"{v:.2f}%", 9.7, "Strong", color, True)
y += 143
for off, color, s in [(0,blue,"Bundle in train (994 rows)"), (241,teal,"Bundle absent from train (1,000 rows)")]:
    box(L+off, y, 10, 10, color)
    write(L+off+16, y+9, s, 9.5, "UI")
y += 23
small("Figure 3. Each bar spans 0–100%. UBC and the full model differ by 643 correct answers on the 1,000 new-bundle rows alone. The corresponding difference is 13 on the remaining 994.")
p(f"The full system corrects 662 UBC errors and loses six correct answers. The paired 95% interval for the gain is {interval('UBC')} points. The full system’s accuracy interval is {interval('composer')}%. Equal weighting by lemma gives 99.27%. We cannot estimate a paired interval for [8] from their aggregate scores.")
sd = metrics["seed_summary"]["sd"]*100
epochs = ", ".join(str(metrics["neural"][key]["epoch"]) for key in runs)
p(f"The three Transformer runs scored {', '.join(pct(k) for k in runs)}% in seed order (sample SD {sd:.2f} points). Development selected epochs {epochs}. The comparison with the published systems matters because our small neural editor is a weaker baseline.")
end()

page(7, "Ablations and error analysis")
head("6   Results continued")
sub("6.3   Which components matter?")
ablation = [("Back default, no tables","back_only"), ("Harmony rules only","grammar"),
            ("Rules + vowel votes","votes_only"), ("Rules + verb bases","stems_only"),
            ("Rules + both tables","composer")]
table(["Configuration", "Dev", "Test", "Nouns", "Verbs", "Errors"],
      [[label, f"{metrics['dev'][k]['all']['acc']*100:.2f}", pct(k), pct(k,"N"), pct(k,"V"),
        str(1994-models[k]["all"]["hits"])] for label,k in ablation],
      [175, 60, 68, 68, 65, 61], 1, (5,), 10.1, 23)
small("Table 5. Percent correct and total test errors. Noun and verb columns cover 1,418 and 576 test rows respectively. All variants use the same handwritten suffix inventory.")
p(f"Compared with rules alone, storing verb bases raises verb accuracy from 80.90% to 96.01%. Adding both tables corrects 93 errors without losing a correct form (95% interval for the overall gain, {interval('grammar')} points). The last six corrections from vowel votes alone are less certain. Their paired interval includes zero.")
p("When all training rows sharing a test lemma are removed, only 2,230 noun rows remain. Test accuracy falls to 93.98%, exactly the rule-only result. This diagnostic removes the learned verb inventory and shrinks the training sample simultaneously. It cannot isolate the effect of lexical novelty [10].")
sub("6.4   Reading individual predictions")
table(["Test row", "Lemma", "Reference", "Full system", "Outcome"],
      [["995", "құс", "құстан", "құстан", "Correct"],
       ["1,017", "мұғалім", "мұғалімдерге", "мұғалімдерге", "Correct"],
       ["1,113", "орын", "орнымыз", "орынымыз", "Vowel deletion"],
       ["381", "шeшу", "шeшiп тұpсың", "шeшiп жaтыpсың", "Auxiliary"],
       ["1,084", "баға", "бағадан", "бағалардан", "Number"]],
      [61, 76, 119, 132, 109], 5, (), 9.9, 23)
small("Table 6. Exact file spellings. For row 1,017 UBC predicts мұғалімдерде, the locative plural. The requested dative is мұғалімдерге. Row 995 requires an ablative, a case absent from training.")
p("Of 27 errors, seven involve a stem boundary, six a lexical stem choice, six negation, four agreement, three an auxiliary and one number. The review assigns one descriptive label per mismatch. Row 1,084 requests a plural but the reference lacks a visible plural marker. We retain it as an error. These post hoc labels have no second annotator and never enter prediction.")
end()

page(8, "Conclusion and references")
head("7   Conclusion")
p("A Kazakh generator that separates agreement from verb bases and attaches noun suffixes in order reached 98.65% exact match. It outperformed all five replayed submissions and the strongest same-split result identified in the literature [8]. Ordered rules alone reached 93.98%. Learning reusable verb bases then removed most of the remaining mistakes.")
p("The evidence is strongest for new combinations on familiar lemmas. Only 36 test rows contain a new lemma, all nouns. The system also matches all 14 rows with bundles absent from both train and development, a sample too small for broad claims. A stronger follow-up would hold out complete verb paradigms before rule development and obtain independent judgments for disputed forms.")
p("The comparison is specific to this public benchmark. The system encodes knowledge of Kazakh and of the release’s spelling conventions. Its score does not establish a general multilingual lead or measure correctness on unrestricted Kazakh text.")
head("References")
refs = [
("Kessikbayeva, G. &amp; Cicekli, I. (2014).", "Rule Based Morphological Analyzer of Kazakh Language.", "SIGMORPHON.", "W14-2806"),
("Goldman, O., Guriel, D. &amp; Tsarfaty, R. (2022).", "(Un)solving Morphological Inflection: Lemma Overlap Artificially Inflates Models’ Performance.", "ACL, 864–870.", "2022.acl-short.96"),
("Kodner, J. et al. (2022).", "SIGMORPHON–UniMorph 2022 Shared Task 0: Generalization and Typologically Diverse Morphological Inflection.", "SIGMORPHON, 176–203. Tables 15 and 17.", "2022.sigmorphon-1.19"),
("Wehrli, S., Clematide, S. &amp; Makarov, P. (2022).", "CLUZH at SIGMORPHON 2022 Shared Tasks on Morpheme Segmentation and Inflection Generation.", "SIGMORPHON, 212–219.", "2022.sigmorphon-1.21"),
("Elsner, M. &amp; Court, S. (2022).", "OSU at SigMorphon 2022: Analogical Inflection With Rule Features.", "SIGMORPHON, 220–225.", "2022.sigmorphon-1.22"),
("Merzhevich, T. et al. (2022).", "SIGMORPHON 2022 Task 0 Submission Description: Modelling Morphological Inflection with Data-Driven and Rule-Based Approaches.", "SIGMORPHON, 204–211.", "2022.sigmorphon-1.20"),
("Yang, C. et al. (2022).", "Generalizing Morphological Inflection Systems to Unseen Lemmas.", "SIGMORPHON, 226–235.", "2022.sigmorphon-1.23"),
("Abudouwaili, G. et al. (2023).", "Strategies to Improve Low-Resource Agglutinative Languages Morphological Inflection.", "CoNLL, 508–520. Tables 3 and 4.", "2023.conll-1.34"),
("Kural, M. &amp; Yuret, D. (2024).", "Unsupervised Learning of Turkish Morphology with Multiple Codebook VQ-VAE.", "SIGTURK, 1–17.", "2024.sigturk-1.1"),
("Payne, S. &amp; Kodner, J. (2025).", "Lemmas Matter, But Not Like That: Predictors of Lemma-Based Generalization in Morphological Inflection.", "Findings of ACL, 25270–25286.", "2025.findings-acl.1296"),
("Sherbakov, A. &amp; Vylomova, E. (2022).", "Morphology is not just a naive Bayes – UniMelb Submission to SIGMORPHON 2022 ST on Morphological Inflection.", "SIGMORPHON, 240–246.", "2022.sigmorphon-1.25"),
]
for i, (author, title, venue, slug) in enumerate(refs, 1):
    write(L, y+10, f"[{i}]", 9.5, "Strong", teal)
    p(f"{author} {link(acl+slug+'/',title)} {venue}", 10.5, 13.3, 6.5, indent=26)
end()
c.save()
