"""Build the parallel Urdu-script / Roman Urdu dataset with quality flags and CV folds.

Merges the labelled train + dev files (the official test file has no labels),
removes duplicates, tags each row with its domain and transliteration-quality
flags, and assigns 5 stratified, duplicate-grouped folds.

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


def domain_of(raw_urdu: str) -> str:
    if "فلم" in raw_urdu:
        return "film"
    if "#USER#" in raw_urdu or "#URL#" in raw_urdu:
        return "tweet"
    return "other"


def dedupe_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).lower())[:200]


def build(train_path: str, dev_path: str, n_folds: int, seed: int) -> pd.DataFrame:
    frames = []
    for split, path in [("train", train_path), ("dev", dev_path)]:
        df = pd.read_csv(path)
        df["orig_split"] = split
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    n0 = len(df)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    print(f"Dropped {n0 - len(df)} exact duplicate rows ({len(df)} left)")

    out = pd.DataFrame({
        "id": np.arange(len(df)),
        "orig_split": df["orig_split"],
        "label": df["multiclass"],
        "urdu": df["text"].map(strip_markers),
        "roman": df["roman_urdu"].fillna("").astype(str).str.strip(),
        "domain": df["text"].map(domain_of),
    })

    uw = df["text"].map(urdu_word_count)
    rw = out["roman"].str.split().str.len()
    out["word_ratio"] = (rw / uw.clip(lower=1)).round(3)
    out["loop"] = out["roman"].str.contains(LOOP)
    out["truncated"] = out["word_ratio"] < 0.5
    out["quality_ok"] = ~(out["loop"] | out["truncated"])

    # Folds: stratify on label x domain, keep near-duplicate Roman texts in one fold.
    strat = out["label"] + "|" + out["domain"]
    groups = out["roman"].map(dedupe_key)
    skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    out["fold"] = -1
    for k, (_, test_idx) in enumerate(skf.split(out, strat, groups)):
        out.loc[test_idx, "fold"] = k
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

    print(f"\nSaved {a.out}: {len(out)} rows")
    print("\nLabel x domain:\n", pd.crosstab(out["label"], out["domain"]))
    print(f"\nTransliteration quality: {out['quality_ok'].mean():.1%} ok, "
          f"{out['truncated'].sum()} truncated, {out['loop'].sum()} repetition loops")
    print("\nRows per fold:\n", out["fold"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
