import os
import re 
from collections import Counter

import pandas as pd
from sklearn.model_selection import train_test_split

from config import SEED

DATA_DIR = "data_raw"
MIN_WORDS = 50   #drop articles shorter then MIN_WORDS, making sure that's it not just random sentences
TEST_SIZE = 0.2

# set automatic boilerplate detection
BP_MIN_COUNT = 20
BP_MIN_WORDS = 3
BP_MIN_SKEW = 0.8
BP_EXCLUDE = {"He did not elaborate."}
# After cue removal, drop articles with fewer than this many words left (they were almost entirely cues)
MIN_CLEAN_WORDS = 20

def load_isot():
    fake = pd.read_csv(f"{DATA_DIR}/Fake.csv")
    true = pd.read_csv(f"{DATA_DIR}/True.csv")
    fake["label"], true["label"] = 1, 0

    df = pd.concat([fake, true], ignore_index=True)[["title", "text", "label"]]
    df = df.dropna(subset=["title", "text"])

    n_start = len(df)
    df = df[df["text"].str.split().str.len() >= MIN_WORDS] # drop empty or short articles

    n_short = len(df)
    #drop exact duplicate BEFORE splitting, preventing duplicate articles laning in both train and test
    df = df.drop_duplicates(subset=["title", "text"]).reset_index(drop=True)
    print(f"ISOT: {n_start} rows -> {n_short} after dropping short -> {len(df)} after removing duplicates")
    print(df["label"].map({1: "fake", 0: "real"}).value_counts().to_string())

    return df

DATELINE = re.compile(r"^\s*(?:[A-Z][A-Za-z.,'\- ]*(?:/[A-Z][A-Za-z.,'\- ]*)*\s*)?\(Reuters\)\s*[-\u2013\u2014]\s*")
OUTLET_SENTENCE = re.compile(r"\bReuters\b|21WIRE", re.I)

# remove cue
CUE_PATTERNS = [
    # Outlet names and sign-offs (these must come BEFORE the generic @handle pattern)
    re.compile(r"\b(?:[A-Z]+ ){0,6}A MEMBER\s*@?\s*21WIRE\S*"),   # "... A MEMBER @21WIRE.TV" sign-offs
    re.compile(r"@?21WIRE\S*", re.I),                              # 21WIRE.TV / @21WIRE
    re.compile(r"\b21st Century Wire(?: says)?\b", re.I),          # outlet name
    re.compile(r"\bReuters\b"),                                    # any remaining mention of the outlet
    # Variants of boilerplate found by the detector, where the exact wording differs per article
    re.compile(r"\b(?:Via|Read more|Source):\s*(?:[A-Z][\w.&'\u2019-]*\s?){1,4}"),          # "Via: Daily Mail", "Read more: Fox News"
    re.compile(r"[^.\n]{0,150}(?:no editorial involvement in (?:its|the) creation or production"
               r"|no role in this coverage)\.?"),                                          # sponsored-content disclaimers (any sponsor)
    re.compile(r"Tune in to the Alternate Current Radio Network[^.\n]{0,250}\."),           # radio promo variants
    # Links and embeds
    re.compile(r"https?://\S+"),                                   # links
    re.compile(r"\(?\b(?:bit\.ly|reut\.rs|ow\.ly)/\S+"),           # shortened links (Reuters graphics)
    re.compile(r"\blink:\s*"),                                     # "Graphic link:" leftovers
    re.compile(r"pic\.twitter\.com/\S+"),                          # embedded tweets
    re.compile(r"@\w+"),                                           # @handles
    # Photo credits: "Featured image via ...", "Photo by X/Getty Images", "image via screengrab"
    re.compile(r"\b(?:featured image|photo by|photo credit|image via|screenshot)\b[^.\n]{0,100}?"
               r"(?:getty images|via [^.\n]{1,60}|flickr|screen ?grab|screen ?shot|screen capture|AFP)\.?", re.I),
               re.compile(r"(?:[\w'\u2019-]+\s+){0,4}(?:via\s+|/\s*)Getty Images\.?", re.I),   # "Alex Wong via Getty Images"
    re.compile(r"\bGetty Images\.?", re.I),
    re.compile(r"Reference Links[^.\n]{0,60}:"),
    re.compile(r"\(\s*\)"),
]

# split into a sentences at . ! ? followed by a capital letter, but not after a single capital letter
# applied it like that to prevent some words like U.S. President etc
SENT_SPLIT = re.compile(r"(?<![A-Z]\.)(?<=[.!?])\s+(?=[A-Z\u201c\"'(])")

def sentences(text):
    return [" ".join(s.split()) for s in SENT_SPLIT.split(text) if s.strip()]

def find_bp(train):
    counts = {0: Counter(), 1: Counter()}
    for text, lab in zip(train["text"], train["label"]):
        counts[lab].update(set(sentences(DATELINE.sub("", text))))

    found = {}
    for s in set(counts[0]) | set(counts[1]):
        real, fake = counts[0][s], counts[1][s]
        total = real + fake
        if total >= BP_MIN_COUNT and len(s.split()) >= BP_MIN_WORDS and max(real, fake) / total >= BP_MIN_SKEW and s not in BP_EXCLUDE:
            found[s] = (real, fake)
    return found

def report_bp(found, n=40):
    ranked = sorted(found.items(), key=lambda kv: -(kv[1][0] + kv[1][1]))
    print(f"\nBoilerplate found: {len(ranked)} sentences "
          f"(each in >= {BP_MIN_COUNT} training articles, >= {BP_MIN_SKEW:.0%} in one class)")
    print("count (real/fake) sentence")
    for s, (real,fake) in ranked[:n]:
        print(f" {real + fake:5d} ({real}/{fake})  {s[:110]}")
    os.makedirs("results", exist_ok=True)
    with open("results/boilerplate.txt", "w", encoding="utf-8") as f:
        for s, (real, fake) in ranked:
            f.write(f"{real + fake}\treal={real}\tfake={fake}\t{s}\n")
    print("Full list saved to results/boilerplate.txt")

def remove_cues(text, boilerplate=()):
    """Remove the dateline, then the boilerplate sentences, then the hand-written patterns."""
    text = DATELINE.sub("", text)
    text = " ".join(s for s in sentences(text) if s not in boilerplate and not OUTLET_SENTENCE.search(s))
    for pat in CUE_PATTERNS:
        text = pat.sub("", text)
    return re.sub(r"\s+", " ", text).strip()

def normalize_style(text):
    text = re.sub(r"(?<=\w)['\u2019](?=\w)", " ", text) 
    return re.sub(r"[\"'\u201c\u201d\u2018\u2019`]", "", text) 

def make_versions(df, boilerplate=()):
    """Add the 3 text versions (original, no_cues, no_style) as new columns"""
    df = df.copy()
    df["title_nc"] = df["title"].map(lambda t: remove_cues(t, boilerplate))         # headline with cues removed
    df["text_nc"] = df["text"].map(lambda t: remove_cues(t, boilerplate))           # the body with cues removed
    df["original"] = df["title"].str.strip() + "\n\n" + df["text"].str.strip()      # the articles exactly as published
    df["no_cues"] = df["title_nc"] + "\n\n" + df["text_nc"]
    df["no_style"] = df["title_nc"].str.lower().map(normalize_style) + "\n\n" + df["text_nc"].map(normalize_style)
    return df

# Split
def drop_cue_only(df, name):
    """Drop articles that had almost nothing left after cue removal (e.g. a post that was only a promo).
    Without this, their no_cues text would be just a title. The same rule is applied to train and test."""
    short = df["text_nc"].str.split().str.len() < MIN_CLEAN_WORDS
    if short.any():
        print(f"{name}: dropped {short.sum()} articles with < {MIN_CLEAN_WORDS} words left after cue removal:",
              df.loc[short, "label"].map({1: "fake", 0: "real"}).value_counts().to_dict())
    return df[~short].reset_index(drop=True)

def get_splits(raw=None):
    """
    Return (train, test) tables with columns original / no_cues / no_style / label.
    Order matters: split, learn the boilerplate from TRAIN only, and clean both
    Pass an already-loaded table as `raw` to skip reading the CSVs again.
    """
    df = load_isot() if raw is None else raw
    train, test = train_test_split(df, test_size=TEST_SIZE, stratify=df["label"], random_state=SEED)
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)

    boilerplate = find_bp(train)
    report_bp(boilerplate)
    train, test = make_versions(train, boilerplate), make_versions(test, boilerplate)
    return drop_cue_only(train, "train"), drop_cue_only(test, "test")

def scan(df, col="text", n=12):
    for lab, name in [(1, "FAKE"), (0, "REAL")]:
        texts = df.loc[df["label"] == lab, col]
        starts = Counter(" ".join(t.split()[:3]) for t in texts)
        ends = Counter(" ".join(t.split()[-3:]) for t in texts)
        print(f"\n{name} - most common starts: {starts.most_common(n)}")
        print(f"{name} - most common ends:   {ends.most_common(n)}")


def peek(df, phrase, where="end", n=2, width=250):
    texts = df["text"].map(lambda t: " ".join(t.split()))
    hits = texts[texts.str.contains(phrase, regex=False)]
    print(f"{len(hits)} articles contain '{phrase}'")
    for t in hits.head(n):
        print(" ...", t[-width:] if where == "end" else t[:width])

if __name__ == "__main__":
    raw = load_isot()
    train, test = get_splits(raw)
    print(f"\ntrain: {len(train)}  test: {len(test)}")

    print("\n===== AFTER cue removal (training split, what is left) =====")
    scan(train, col="text_nc")

    row = test[test["label"] == 0].iloc[0]
    print("\n--- REAL example, original (first 300 chars) ---\n", row["original"][:300])
    print("\n--- same, no_cues ---\n", row["no_cues"][:300])
    print("\n--- same, no_style ---\n", row["no_style"][:300])