"""TF-IDF + logistic regression baselines on the same 5 folds (CPU, ~1 minute).

Writes the same per-fold JSON format as train_cv.py, so analyze.py treats them alike.
Character n-grams are script-agnostic, so the cross-script columns are mostly a sanity check.

Run: python -m src.paper.tfidf_baseline
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline, make_union

from .common import LABEL2ID


def make_model():
    feats = make_union(
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=200_000),
    )
    return make_pipeline(feats, LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed/parallel.csv")
    p.add_argument("--native", default="data/native/native_test.csv")
    p.add_argument("--out-dir", default="results/paper/runs")
    a = p.parse_args()

    all_rows = pd.read_csv(a.data, keep_default_na=False)
    native = pd.read_csv(a.native) if Path(a.native).exists() else None
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for subset, script in [(s, sc) for s in ["core", "full"] for sc in ["urdu", "roman"]]:
        df = all_rows[all_rows["in_core"] if subset == "core" else all_rows["in_full"]].copy()
        df["y"] = df["label"].map(LABEL2ID)
        name = f"{script}-tfidf-lr" + ("" if subset == "core" else "-full")
        for fold in sorted(df.fold.unique()):
            tr, te = df[df.fold != fold], df[df.fold == fold]
            model = make_model().fit(tr[script], tr.y)
            preds = {s: model.predict(te[s]).tolist() for s in ["urdu", "roman"]}
            res = {"config": name, "fold": int(fold), "seed": 0, "test_ids": te["id"].tolist(),
                   "gold": te.y.tolist(), "pred": preds}
            if native is not None:
                res.update({"native_ids": native.uci_row.tolist(),
                            "native_gold": native.label.map(LABEL2ID).tolist(),
                            "native_pred": model.predict(native.text).tolist()})
            (out / f"{name}__fold{fold}__seed0.json").write_text(json.dumps(res))
            print(f"[{name}] fold={fold} in-script macro_f1="
                  f"{f1_score(te.y, preds[script], average='macro'):.4f}")


if __name__ == "__main__":
    main()
