"""Build the parallel Urdu-script / Roman Urdu dataset with quality flags and CV folds.

Merges the labelled train + dev files (the official test file has no labels), cleans both\nscripts identically (hashtags, mentions, URLs, RT, HTML removed; LLM notes stripped from the Roman\nside), flags transliteration failures and near-duplicates, and assigns 5 stratified folds.\n\nTwo benchmark subsets (rows are kept or dropped as Urdu/Roman pairs):\n  full: deduplicated, label-conflicting duplicates and near-empty texts removed\n  core: full minus translated film/TV reviews and failed transliterations (the main benchmark)

Output: data/processed/parallel.csv

Run: python -m src.paper.prepare
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

URDU_WORD = re.compile(r"[؀-ۿ]+")
MARKERS = re.compile(r"#(USER|URL)#")
LOOP = re.compile(r"\b(?P<w>\w+)(?: (?P=w)\b){4,}")  # same word 5+ times in a row


def strip_markers(text: str) -> str:
    return re.sub(r"\s+", " ", MARKERS.sub(" ", str(text))).strip()


def urdu_word_count(text: str) -> int:
    # Hashtags are not transliterated, so do not count them.
    body = re.sub(r"#\S+", " ", strip_markers(text))
    return len(URDU_WORD.findall(body))


REVIEW_WORDS = re.compile("شو |اداکار|سکرپٹ|ناظرین|ہدایت کار|اقساط|قسط|کاسٹ|ریسل|کہانی|پلاٹ")


def domain_of(raw_urdu: str) -> str:
    """film / review: machine-translated English movie & TV reviews (all Not Hope); tweet; other."""
    if "فلم" in raw_urdu:
        return "film"
    if "#USER#" in raw_urdu or "#URL#" in raw_urdu:
        return "tweet"
    # Translated reviews keep untranslated English words (names, titles) and use review vocabulary.
    latin_words = len(re.findall(r"[A-Za-z]{3,}", raw_urdu))
    if "<br" in raw_urdu or (len(REVIEW_WORDS.findall(raw_urdu)) >= 1 and latin_words >= 2
                             and "#" not in raw_urdu and len(raw_urdu) > 200):
        return "review"
    return "other"


HASHTAG = re.compile(r"#\S+")
MENTION = re.compile(r"@\S+")
URL = re.compile(r"https?://\S+|www\.\S+")
HTML = re.compile(r"<br\s*/?>|<[^>]+>")
RT = re.compile(r"^\s*rt\b[:\s]*", re.IGNORECASE)
# LLM commentary appended to transliterations, e.g. "# (note: the last period is a typo)"
CHATTER = re.compile(
    r"#?\s*\((?=[^)]*\b(?:note|remove|original text|translat\w*|feel free|edit this|hashtag|i left|i have not|"
    r"roman ?/?urdu|emoji)\b)[^)]*\)?\s*$", re.IGNORECASE)
EN_FUNC = set("the is are was were be been of to and i you that this will have has for with it on at a an "
              "my your we they he she not but from".split())
UR_FUNC = set("hai hain ka ki ke ko se mein me main aur ne ho nahi nahin bhi yeh ye woh wo kya to par tha thi "
              "kar karna hum aap tum apna apni koi".split())


def clean_text(text: str) -> str:
    t = HTML.sub(" ", str(text))
    t = URL.sub(" ", t)
    t = RT.sub("", MENTION.sub(" ", HASHTAG.sub(" ", t)))
    return re.sub(r"\s+", " ", t.replace("#", " ")).strip()


def english_translation(roman: str) -> bool:
    """True when the 'transliteration' is really an English translation (not code-mixing)."""
    words = re.findall(r"[a-z']+", roman.lower())
    en = sum(w in EN_FUNC for w in words)
    ur = sum(w in UR_FUNC for w in words)
    return en >= 3 and en > ur


def consonant_skeleton(roman: str) -> bool:
    """True when >30% of words (3+ letters) have no vowel, e.g. 'hrtrt ans rzi lllh'.
    Real user-written Roman Urdu (UCI corpus) exceeds this in only 1.3% of comments."""
    words = [w for w in re.findall(r"[a-z]+", roman) if len(w) >= 3]
    return sum(not re.search("[aeiouy]", w) for w in words) / max(len(words), 1) > 0.3


def urdu_key(text: str) -> str:
    return re.sub(r"[^\u0600-\u06FF]", "", clean_text(text))[:80]


def build(train_path: str, dev_path: str, n_folds: int, seed: int) -> pd.DataFrame:
    frames = []
    for split, path in [("train", train_path), ("dev", dev_path)]:
        df = pd.read_csv(path)
        df["orig_split"] = split
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    roman_raw = df["roman_urdu"].fillna("").astype(str).str.strip()
    chatter = roman_raw.str.contains(CHATTER)
    out = pd.DataFrame({
        "id": np.arange(len(df)),           # stable: row number in train + dev
        "orig_split": df["orig_split"],
        "label": df["multiclass"],
        "urdu": df["text"].map(clean_text),
        "roman": roman_raw.str.replace(CHATTER, "", regex=True).map(clean_text).str.lower().fillna(""),
        "domain": df["text"].map(domain_of),
        "urdu_raw": df["text"],
        "roman_raw": roman_raw,
    })

    # Transliteration quality
    uw = df["text"].map(urdu_word_count)
    rw = out["roman"].str.split().str.len()
    out["word_ratio"] = (rw / uw.clip(lower=1)).round(3)
    out["loop"] = out["roman"].str.contains(LOOP)
    out["truncated"] = out["word_ratio"] < 0.5
    out["chatter_removed"] = chatter
    out["english_translation"] = out["roman"].map(english_translation)
    out["consonant_skeleton"] = out["roman"].map(consonant_skeleton)
    out["quality_ok"] = ~(out["loop"] | out["truncated"] | out["english_translation"] | out["consonant_skeleton"])

    # Near-duplicates (retweets, copies): keep one per group; drop groups whose copies disagree on the label
    out["dup_key"] = df["text"].map(urdu_key)
    grp = out.groupby("dup_key")
    n_labels = grp["label"].transform("nunique")
    size = grp["label"].transform("size")
    longest = out.assign(n=out["urdu"].str.len()).sort_values("n", ascending=False).drop_duplicates("dup_key")["id"]
    out["dup_conflict"] = (size > 1) & (n_labels > 1)
    out["dup_extra"] = (size > 1) & (n_labels == 1) & ~out["id"].isin(longest)
    out["too_short"] = out["urdu"].map(lambda s: len(URDU_WORD.findall(s))) < 3

    reasons = []
    for r in out.itertuples():
        why = [n for n, f in [("dup_conflict", r.dup_conflict), ("dup_extra", r.dup_extra),
                              ("too_short", r.too_short)] if f]
        if not why:
            why += [n for n, f in [("film", r.domain == "film"), ("translated_review", r.domain == "review"), ("loop", r.loop), ("truncated", r.truncated),
                                   ("english_translation", r.english_translation),
                                   ("consonant_skeleton", r.consonant_skeleton)] if f]
        reasons.append(";".join(why))
    out["excluded_from_core"] = reasons
    out["in_full"] = ~(out["dup_conflict"] | out["dup_extra"] | out["too_short"])
    out["in_core"] = out["in_full"] & ~out["domain"].isin(["film", "review"]) & out["quality_ok"]

    # Folds over the deduplicated set (stratified on label x domain); excluded rows get fold -1
    full = out[out["in_full"]]
    skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    out["fold"] = -1
    for k, (_, idx) in enumerate(skf.split(full, full["label"] + "|" + full["domain"], full["dup_key"])):
        out.loc[full.index[idx], "fold"] = k
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="data/cleaned_data/roman_Ur_train_clean.csv")
    p.add_argument("--dev", default="data/cleaned_data/roman_Ur_dev_clean.csv")
    p.add_argument("--out", default="data/processed/parallel.csv")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    out = build(a.train, a.dev, a.folds, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)

    print(f"Saved {a.out}: {len(out)} rows | full set {out.in_full.sum()} | core set {out.in_core.sum()}")
    print(f"Quality: {out.truncated.sum()} truncated, {out.loop.sum()} loops, "
          f"{out.english_translation.sum()} English translations, {out.consonant_skeleton.sum()} vowel-less, "
          f"{out.chatter_removed.sum()} LLM notes stripped")
    print(f"Duplicates: {out.dup_extra.sum()} extra copies dropped, {out.dup_conflict.sum()} rows in "
          f"{out[out.dup_conflict].dup_key.nunique()} label-conflict groups dropped, {out.too_short.sum()} too short")
    print("\nExclusion reasons (first listed):\n",
          out.excluded_from_core.str.split(";").str[0].replace("", "kept (core)").value_counts().to_string())
    print("\nCore set label distribution:\n", out[out.in_core].label.value_counts().to_string())
    print("\nCore rows per fold:\n", out[out.in_core].fold.value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
