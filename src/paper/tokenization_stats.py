"""Tokenizer-level evidence for the paper (CPU only, needs the tokenizer, not the model).

Reports, for Urdu script vs Roman Urdu with the XLM-R tokenizer:
  * subword fertility (tokens per word) and how many texts exceed 128 / 256 tokens
  * what the original dual-head's Head A / Head B masks actually select

Run: python -m src.paper.tokenization_stats
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

ANCHORS = [
    "inshaallah", "mashaallah", "alhamdulillah", "shukar", "umeed", "himmat", "dua", "allah", "khuda",
    "tauba", "aas", "bharosa", "yakeen", "hosla", "ummeed", "zindagi", "khushi", "sukoon",
]  # copied from src/model/dual_head_xlmr.py (ANCHOR_TOKENS)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed/parallel.csv")
    p.add_argument("--model", default="xlm-roberta-base")
    p.add_argument("--out", default="results/paper/tokenization.md")
    a = p.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    df = pd.read_csv(a.data)
    out = ["# Tokenization statistics", "", f"Tokenizer: `{a.model}`, {len(df)} texts", "",
           "| Script | words/text (median) | tokens/text (median) | tokens per word | >128 tokens | >256 tokens |",
           "|---|---|---|---|---|---|"]
    enc = {}
    for script in ["urdu", "roman"]:
        texts = df[script].fillna("").astype(str).tolist()
        ids = tok(texts, add_special_tokens=True, truncation=False)["input_ids"]
        enc[script] = ids
        n_tok = np.array([len(x) for x in ids])
        n_word = np.array([max(len(t.split()), 1) for t in texts])
        out.append(f"| {script} | {np.median(n_word):.0f} | {np.median(n_tok):.0f} | "
                   f"{np.sum(n_tok) / np.sum(n_word):.2f} | {(n_tok > 128).mean():.1%} | {(n_tok > 256).mean():.1%} |")

    # Dual-head masks, exactly as built in DualHeadXLMRClassifier._build_token_id_sets
    cultural = {}
    out += ["", "## Head A anchors: the token id the model actually matches", "",
            "| Anchor word | XLM-R pieces | Piece matched (first piece only) |", "|---|---|---|"]
    for w in ANCHORS:
        pieces = tok.tokenize(w)
        first = tok.convert_tokens_to_ids(pieces[:1])[0]
        cultural[first] = w
        out.append(f"| {w} | `{' '.join(pieces)}` | `{pieces[0]}` |")
    english = {t for s, t in tok.get_vocab().items() if s.lstrip("▁").isalpha() and s.lstrip("▁").isascii()}

    ids = [x[:256] for x in enc["roman"]]
    fires = Counter()
    any_a, share_b = [], []
    for seq in ids:
        body = seq[1:-1]
        hits = [t for t in body if t in cultural]
        fires.update(tok.convert_ids_to_tokens(hits))
        any_a.append(bool(hits))
        share_b.append(np.mean([t in english for t in body]) if body else 0.0)
    out += ["", "## What the heads select on Roman Urdu input (first 256 tokens)", "",
            f"* Head A finds at least one 'anchor' in **{np.mean(any_a):.1%}** of texts.",
            "* Most frequent matched pieces: " + ", ".join(f"`{k}` ({v})" for k, v in fires.most_common(8)),
            f"* Head B marks **{np.mean(share_b):.1%}** of tokens as 'English' (Roman Urdu is ASCII too),",
            "  so Head B is close to mean pooling over the whole text."]

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
