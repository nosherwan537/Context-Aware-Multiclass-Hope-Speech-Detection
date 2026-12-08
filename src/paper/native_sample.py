"""Sample candidate items for the native Roman Urdu test set from the UCI Roman Urdu Data Set.

The UCI corpus is real user-written Roman Urdu (comments), unlike the training data, which is
LLM-transliterated. Hope is rare in random text, so 60% of the sample comes from comments that
contain a hope-related cue and 40% from the rest (to keep realistic Not Hope cases).

Output: data/native/candidates.csv (uci_row, text, sample) — to be labelled per docs/ANNOTATION_GUIDELINES.md

Run: python -m src.paper.native_sample
"""

import argparse
import re
from pathlib import Path

import pandas as pd

CUES = re.compile(
    r"\b(in ?sha ?a?llah|insh?allah|umm?e+d|umm?id|ameen+|aameen|duaa?|ya allah|allah (pak )?(kare|karay|kary|de|day|dey|"
    r"rakhe|rakhy|kamyab)|kaa?sh|hope|zaroo?r|behtar|kamyab|kamiyab|ho jaye|ho jay|ho ga|hoga|jald)\b",
    re.IGNORECASE,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw/Roman-Urdu-DataSet.csv")
    p.add_argument("--out", default="data/native/candidates.csv")
    p.add_argument("--n", type=int, default=340, help="a few extra to replace 'unclear' items")
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()

    df = pd.read_csv(a.raw).reset_index().rename(columns={"index": "uci_row"})
    df["text"] = df["text"].astype(str).str.strip()
    df_all = df.copy()
    n_words = df["text"].str.split().str.len()
    df = df[(n_words >= 5) & (n_words <= 60)]
    df = df[~df["text"].str.lower().duplicated()]
    # The training data never contains these, so keep the native set comparable: drop pure-English rows.
    df = df[df["text"].str.contains(r"\b(hai|hain|ha|he|ka|ki|ke|ko|se|mein|main|ap|aap|kya|nahi|nhi|or|aur)\b",
                                    case=False, regex=True)]

    has_cue = df["text"].str.contains(CUES)
    n_cue = int(a.n * 0.6)
    sample = pd.concat([
        df[has_cue].sample(n_cue, random_state=a.seed),
        df[~has_cue].sample(a.n - n_cue, random_state=a.seed),
    ]).sample(frac=1, random_state=a.seed)

    sample["sample"] = "main"

    # Top-up: Realistic / Unrealistic hope were rare in the main sample, so add 70 comments with
    # explicit wish/hope cues (kash, umeed, hope, jald, ...) from the remaining pool.
    rest = df_all[~df_all["uci_row"].isin(sample["uci_row"])]
    n_rest = rest["text"].str.split().str.len()
    rest = rest[(n_rest >= 5) & (n_rest <= 60)]
    rest = rest[~rest["text"].str.lower().duplicated()]
    wish = rest["text"].str.contains(r"\b(?:kaa?sh|umm?e+d|umm?id|hope|jald|ho jaye|ho jay)\b", case=False)
    topup = rest[wish].sample(70, random_state=11)
    topup["sample"] = "hope_cue_topup"
    sample = pd.concat([sample, topup])

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    sample[["uci_row", "text", "sample"]].to_csv(a.out, index=False)
    print(f"{has_cue.sum()} cue rows of {len(df)} eligible; saved {len(sample)} candidates to {a.out}")


if __name__ == "__main__":
    main()
