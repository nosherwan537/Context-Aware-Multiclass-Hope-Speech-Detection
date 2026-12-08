"""Aggregate all runs into paper tables.

Reads results/paper/runs/*.json and writes results/paper/summary.md with:
  1. Main table: macro F1 (mean ± std over folds x seeds), in-script and cross-script
  2. Per-class F1 of each config (in-script)
  3. Breakdowns on the in-script test predictions: tweets only, by transliteration quality
  4. Paired bootstrap significance tests for the key comparisons

Run: python -m src.paper.analyze
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .common import LABELS


def load_runs(run_dir: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(run_dir.glob("*.json")):
        r = json.loads(f.read_text())
        for script, pred in r["pred"].items():
            for i, g, p in zip(r["test_ids"], r["gold"], pred):
                rows.append((r["config"], r["fold"], r["seed"], script, i, g, p))
    return pd.DataFrame(rows, columns=["config", "fold", "seed", "test_script", "id", "gold", "pred"])


def load_native(run_dir: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(run_dir.glob("*.json")):
        r = json.loads(f.read_text())
        for i, g, p in zip(r.get("native_ids", []), r.get("native_gold", []), r.get("native_pred", [])):
            rows.append((r["config"], r["fold"], r["seed"], i, g, p))
    return pd.DataFrame(rows, columns=["config", "fold", "seed", "id", "gold", "pred"])


def train_script(config: str) -> str:
    return config.split("-")[0]


def macro(df: pd.DataFrame) -> float:
    return f1_score(df.gold, df.pred, average="macro", labels=range(4))


def fold_stats(df: pd.DataFrame) -> str:
    scores = [macro(g) for _, g in df.groupby(["fold", "seed"])]
    return f"{np.mean(scores):.3f} ± {np.std(scores):.3f}" if scores else "–"


def paired_bootstrap(a: pd.DataFrame, b: pd.DataFrame, n: int = 2000, seed: int = 0):
    """Bootstrap over items: P(macro F1 of b <= a) when b looks better. Aligns on (id, seed)."""
    if set(a.seed) & set(b.seed):
        m = a.merge(b, on=["id", "seed"], suffixes=("_a", "_b"))
    else:  # e.g. TF-IDF (seed 0) vs transformer (seed 42): compare first seed of each
        m = a[a.seed == a.seed.min()].merge(b[b.seed == b.seed.min()], on="id", suffixes=("_a", "_b"))
    if m.empty:
        return None
    rng = np.random.default_rng(seed)
    g, pa, pb = m.gold_a.values, m.pred_a.values, m.pred_b.values
    base = f1_score(g, pb, average="macro") - f1_score(g, pa, average="macro")
    worse = 0
    for _ in range(n):
        idx = rng.integers(0, len(g), len(g))
        d = f1_score(g[idx], pb[idx], average="macro") - f1_score(g[idx], pa[idx], average="macro")
        worse += d <= 0
    return base, worse / n, len(m)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default="results/paper/runs")
    p.add_argument("--data", default="data/processed/parallel.csv")
    p.add_argument("--out", default="results/paper/summary.md")
    a = p.parse_args()

    runs = load_runs(Path(a.run_dir))
    if runs.empty:
        raise SystemExit(f"No runs found in {a.run_dir}")
    meta = pd.read_csv(a.data, keep_default_na=False)[["id", "domain", "quality_ok"]]
    runs = runs.merge(meta, on="id")
    configs = sorted(runs.config.unique())
    in_script = runs[runs.test_script == runs.config.map(lambda c: "roman" if train_script(c) == "both" else train_script(c))]

    out = ["# Results summary", "",
           "Macro F1 is mean ± std over held-out folds (x seeds). Epochs were chosen on an inner",
           "validation split only, so no test fold was used for any choice.",
           "Configs without a suffix use the clean **core** benchmark; `-full` adds film reviews and failed",
           "transliterations (see data/DATA_README.md).", ""]

    # 1. Main table
    out += ["## 1. Main results (test on Urdu script / test on Roman Urdu)", "",
            "| Config | runs | Test: Urdu script | Test: Roman Urdu |", "|---|---|---|---|"]
    for c in configs:
        d = runs[runs.config == c]
        n_runs = d.groupby(["fold", "seed"]).ngroups
        out.append(f"| {c} | {n_runs} | {fold_stats(d[d.test_script=='urdu'])} | "
                   f"{fold_stats(d[d.test_script=='roman'])} |")

    # 1b. Native Roman Urdu test set
    native = load_native(Path(a.run_dir))
    if not native.empty:
        out += ["", "## 1b. Real user-written Roman Urdu (native test set, never used in training)", "",
                f"{native.id.nunique()} comments from the UCI Roman Urdu Data Set. Each fold model is scored on all of them.", "",
                "| Config | Macro F1 (mean ± std over fold models) | " + " | ".join(f"F1 {l}" for l in LABELS) + " |",
                "|---|---|" + "---|" * len(LABELS)]
        for c in sorted(native.config.unique()):
            d = native[native.config == c]
            f = f1_score(d.gold, d.pred, average=None, labels=range(4))
            out.append(f"| {c} | {fold_stats(d)} | " + " | ".join(f"{x:.3f}" for x in f) + " |")

    # 2. Per-class F1
    out += ["", "## 2. Per-class F1 (in-script test, pooled over folds)", "",
            "| Config | " + " | ".join(LABELS) + " |", "|---" * (len(LABELS) + 1) + "|"]
    for c in configs:
        d = in_script[in_script.config == c]
        f = f1_score(d.gold, d.pred, average=None, labels=range(4))
        out.append(f"| {c} | " + " | ".join(f"{x:.3f}" for x in f) + " |")

    # 3. Breakdowns
    out += ["", "## 3. Breakdowns (in-script test, macro F1 mean ± std over folds)", "",
            "| Config | All | Tweets only | Film rows: accuracy | Good transliteration | Broken transliteration |",
            "|---|---|---|---|---|---|"]
    for c in configs:
        d = in_script[in_script.config == c]
        cells = [fold_stats(d), fold_stats(d[d.domain == "tweet"]), (f"{(d[d.domain == 'film'].gold == d[d.domain == 'film'].pred).mean():.3f}" if (d.domain == "film").any() else "–"),
                 fold_stats(d[d.quality_ok]), fold_stats(d[~d.quality_ok])]
        out.append(f"| {c} | " + " | ".join(cells) + " |")

    # 4. Significance
    out += ["", "## 4. Paired bootstrap (2,000 resamples over items)", "",
            "p = share of resamples where B is not better than A. p < 0.05 means B is reliably better.", "",
            "| A | B | test | ΔF1 (B−A) | p | n |", "|---|---|---|---|---|---|"]
    pairs = []
    by_script = defaultdict(list)
    for c in configs:
        by_script[train_script(c)].append(c)
    # Romanization cost: Urdu-trained/tested vs Roman-trained/tested, same pooling.
    for c in by_script.get("roman", []):
        twin = c.replace("roman-", "urdu-", 1)
        if twin in configs:
            pairs.append((c, "roman", twin, "urdu"))
    # Architecture comparisons inside Roman Urdu.
    rom = by_script.get("roman", [])
    for base in [c for c in rom if "-cls-" in c and not c.endswith("clean")]:
        for other in rom:
            if other != base:
                pairs.append((base, "roman", other, "roman"))
    for ca, sa, cb, sb in pairs:
        da = runs[(runs.config == ca) & (runs.test_script == sa)]
        db = runs[(runs.config == cb) & (runs.test_script == sb)]
        r = paired_bootstrap(da, db)
        if r:
            out.append(f"| {ca} [{sa}] | {cb} [{sb}] | {sa}/{sb} | {r[0]:+.3f} | {r[1]:.3f} | {r[2]} |")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"\nSaved {a.out}")


if __name__ == "__main__":
    main()
