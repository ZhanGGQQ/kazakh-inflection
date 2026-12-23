"""Kazakh inflection for the SIGMORPHON 2022 orthography.

Input tags are sets. The verbal spelling conventions here model this release,
including its Latin lookalikes and nonstandard agreement in negative cells.
"""
from collections import Counter, defaultdict

VOWELS = "аәеёоөұүыіяэaeio"
FRONT = "еәіөүei"
HARD = "кқпстшфхцчщһx"


def front(word):
    return next((c in FRONT for c in reversed(word) if c in VOWELS), False)


def noun(x, tags, soft):
    a, i = ("е", "і") if soft else ("а", "ы")
    if "PL" in tags:
        onset = "л" if x[-1] in VOWELS + "рйуию" else ("т" if x[-1] in HARD else "д")
        x += onset + a + "р"
    last = x[-1]
    vow = last in VOWELS
    d = "т" if last in HARD else "д"
    g = ("к" if soft else "қ") if last in HARD else ("г" if soft else "ғ")
    if "NOM" in tags:
        return x
    if "ACC" in tags:
        return x + ("н" if vow else d) + i
    if "GEN" in tags:
        return x + ("н" if vow or last in "мнң" else d) + i + "ң"
    if "DAT" in tags:
        return x + g + a
    if "LOC" in tags:
        return x + d + a
    if "ABL" in tags:
        return x + ("н" if last in "мнң" else d) + a + "н"
    if "INS" in tags:
        return x + ("п" if last in HARD else "б" if last in "жз" else "м") + "ен"
    if sum(c in VOWELS for c in x) > 1:
        x = x[:-1] + {"қ": "ғ", "к": "г", "п": "б"}.get(last, last)
    if "PSS3S" in tags:
        return x + ("с" if vow else "") + i
    x += "" if vow else i
    if "PSS1S" in tags:
        return x + "м"
    if "PSS1P" in tags:
        return x + "м" + i + "з"
    if "PSS2S" in tags:
        return x + "ң" + (i + "з" if "LGSPEC02" in tags else "")
    raise ValueError(tags)


def family(t):
    if "IMP" in t:
        return "imperative"
    if "PROG" in t:
        return "continuous" if "PRS" in t else "habitual"
    if "PRF" in t:
        return "perfect"
    if "FUT" in t:
        return "future"
    return "present" if "PRS" in t else "past"


def agreement(t, soft):
    """Return the part removed to pool training forms across persons."""
    f = family(t)
    a, i = ("e", "i") if soft else ("a", "ы")
    plural = "PL" in t
    pl = "д" + a + "p" if plural else ""
    neg = "NEG" in t
    if f == "imperative":
        if not plural and "FRML" not in t:
            return ""
        return ("" if neg else i) + "ң" + (i + "з" if "FRML" in t else "") + pl
    if f == "past" or (f == "perfect" and neg):
        if "1" in t:
            return i + (("к" if soft else "қ") if plural else "м")
        if "2" in t:
            return ("ы" if neg else i) + "ң" + (i + "з" if "FRML" in t else "") + pl
        return i
    # The negative present plural in this corpus shifts agreement one slot.
    if neg and f == "present" and plural:
        if "1" in t:
            return "с" + i + "ң" + pl
        if "FRML" in t:
            return "д" + i
        if "2" in t:
            return "с" + i + "з" + pl
        return "м" + i + "з"
    if "1" in t:
        return "м" + i + ("з" if plural else "н")
    if "2" in t:
        return "с" + i + ("з" if "FRML" in t else "ң") + pl
    return "д" + i if f == "present" else ""


def regular(x, t, soft):
    """Generate a verbal base ending just before agreement."""
    f = family(t)
    a, i = ("e", "i") if soft else ("a", "ы")
    root = x[:-1] if x.endswith(("у", "ю")) else x
    neg = "NEG" in t
    if x.endswith("ю") and f == "past" and not neg:
        root += "й"
    if root.endswith("ғ") and (f == "perfect" or (neg and f != "present")):
        root = root[:-1] + "қ"
    if f == "continuous":
        return root + ("" if root[-1] in VOWELS else i) + "п жaтыp"
    if f in ("past", "habitual", "imperative", "perfect") and neg:
        root = root.removesuffix("б") + "п" if root.endswith("б") else root
        root += ("п" if root[-1] in HARD else "б" if root[-1] in "мнңзж" else "м") + a
    if f == "imperative":
        return root
    if f == "past":
        if root[-1] in "бғ":
            root = root[:-1] + {"б": "п", "ғ": "қ"}[root[-1]]
        return root + ("т" if root[-1] in HARD else "д")
    if f == "perfect":
        g = ("к" if soft else "қ") if root[-1] in HARD + "бғ" else ("г" if soft else "ғ")
        return root + g + a + "н" + ("д" if neg else "")
    if f == "future":
        return root + ("" if root[-1] in VOWELS else a) + "p"
    if not neg or f == "present":
        if x.endswith("ю"):
            root += "йe" if soft else "я"
        else:
            root += "й" if root[-1] in VOWELS else a
    if f == "habitual":
        return root + "т" + i + "н"
    return root + ("м" + a + "й" if neg else "")


def stem_key(x, t):
    f = family(t)
    return x, f, "NEG" in t and f != "continuous"


def surface(base, t, soft):
    if family(t) == "continuous":
        soft = front(base)
        if "NEG" in t:
            base += "мeй" if soft else "мaй"
    return base + agreement(t, soft)


class Composer:
    def __init__(self, train=(), harmony=True, memory=True, vote=True):
        self.harmony = harmony
        self.memory = memory
        self.vote = vote
        self.stems = defaultdict(Counter)
        self.votes = defaultdict(Counter)
        for x, y, tag in train:
            t = set(tag.split(";"))
            if "N" in t:
                for h in (False, True):
                    if noun(x, t, h) == y:
                        self.votes[x][h] += 1
            else:
                f = family(t)
                for h in (False, True):
                    end = agreement(t, h)
                    if f == "continuous" and "NEG" in t:
                        end = ("мeй" if h else "мaй") + end
                    if y.endswith(end):
                        base = y.removesuffix(end)
                        if f == "continuous" and front(base) != h:
                            continue
                        self.stems[stem_key(x, t)][base] += 1
                        if f != "continuous":
                            self.votes[x][h] += 1

    def __call__(self, x, tag):
        t = set(tag.split(";"))
        votes = self.votes.get(x, Counter()) if self.vote else Counter()
        soft = self.harmony and max((False, True), key=lambda h: (votes[h], h == front(x)))
        if "N" in t:
            return noun(x, t, soft)
        default = regular(x, t, soft)
        counts = self.stems.get(stem_key(x, t), {}) if self.memory else {}
        base = max(counts, key=lambda b: (counts[b], b == default, b), default=default)
        return surface(base, t, soft)


class Suffix:
    """Learn the modal tail edit per tag and final character, backing off to tag."""
    def __init__(self, train):
        self.rules = defaultdict(Counter)
        for x, y, t in train:
            k = 0
            for a, b in zip(x, y):
                if a != b:
                    break
                k += 1
            for key in ((t, x[-1]), t):
                self.rules[key][len(x)-k, y[k:]] += 1

    def __call__(self, x, t):
        counts = self.rules.get((t, x[-1])) or self.rules.get(t)
        if not counts:
            return x
        cut, tail = counts.most_common(1)[0][0]
        return x[:max(0, len(x)-cut)] + tail
