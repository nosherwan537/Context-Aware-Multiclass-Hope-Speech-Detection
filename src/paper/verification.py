"""Human verification of the LLM-produced labels (blind), and the agreement score.

  python -m src.paper.verification make    # writes data/verification/*.csv with EMPTY answer columns
  # ... fill the answer columns in Excel / Google Sheets (do NOT look at the LLM files) ...
  python -m src.paper.verification score   # Cohen's kappa + confusion matrices -> results/paper/agreement.md

Native set: 60 items, 15 per LLM label (stratified so rare classes are checked).
Audit set:  30 random rows of the 100-row transliteration audit.
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

V = Path("data/verification")
SHORT = {"G": "Generalized Hope", "R": "Realistic Hope", "U": "Unrealistic Hope", "N": "Not Hope"}


def make() -> None:
    V.mkdir(parents=True, exist_ok=True)
    nat = pd.read_csv("data/native/native_test.csv")
    pick = nat.groupby("label", group_keys=False).apply(lambda g: g.sample(min(15, len(g)), random_state=1))
    pick = pick.sample(frac=1, random_state=1)
    sheet = pick[["uci_row", "text"]].copy()
    sheet["your_label (G/R/U/N/X)"] = ""
    sheet.to_csv(V / "native_to_label.csv", index=False)

    aud = pd.read_csv("data/processed/audit_llm.csv").sample(30, random_state=1)
    sheet = aud[["id", "label", "urdu", "roman"]].rename(columns={"label": "gold_label"}).copy()
    sheet["faithful (yes/partial/no)"] = ""
    sheet["label_holds (yes/no)"] = ""
    sheet.to_csv(V / "audit_to_check.csv", index=False)
    print(f"Wrote {V/'native_to_label.csv'} (60 rows) and {V/'audit_to_check.csv'} (30 rows)")


def _kappa_block(title, a, b, labels):
    lines = [f"### {title}", "", f"n = {len(a)}, raw agreement = {(a == b).mean():.1%}, "
             f"Cohen's kappa = {cohen_kappa_score(a, b, labels=labels):.3f}", "",
             "Rows = human, columns = LLM:", "", "| | " + " | ".join(labels) + " |", "|---" * (len(labels) + 1) + "|"]
    cm = confusion_matrix(a, b, labels=labels)
    lines += [f"| {l} | " + " | ".join(map(str, row)) + " |" for l, row in zip(labels, cm)]
    return lines + [""]


def score() -> None:
    out = ["# Human vs LLM agreement", ""]
    nat = pd.read_csv(V / "native_to_label.csv")
    col = "your_label (G/R/U/N/X)"
    nat = nat[nat[col].fillna("").str.strip().str.upper().isin(list(SHORT))]
    if len(nat):
        llm = pd.read_csv("data/native/native_test.csv").set_index("uci_row")["label"]
        human = nat[col].str.strip().str.upper().map(SHORT)
        out += _kappa_block("Native test labels (4 classes)", human.values, llm.loc[nat.uci_row].values,
                            list(SHORT.values()))
        hb = human.ne("Not Hope").map({True: "Hope", False: "Not Hope"})
        lb = llm.loc[nat.uci_row].ne("Not Hope").map({True: "Hope", False: "Not Hope"})
        out += _kappa_block("Native test labels (binary)", hb.values, lb.values, ["Hope", "Not Hope"])

    aud = pd.read_csv(V / "audit_to_check.csv")
    fcol, lcol = "faithful (yes/partial/no)", "label_holds (yes/no)"
    aud = aud[aud[fcol].fillna("").str.strip().str.lower().isin(["yes", "partial", "no"])]
    if len(aud):
        llm = pd.read_csv("data/processed/audit_llm.csv").set_index("id")
        out += _kappa_block("Transliteration faithfulness", aud[fcol].str.strip().str.lower().values,
                            llm.loc[aud.id, "faithful_llm"].values, ["yes", "partial", "no"])
        ok = aud[lcol].fillna("").str.strip().str.lower().isin(["yes", "no"])
        out += _kappa_block("Label still holds", aud.loc[ok, lcol].str.strip().str.lower().values,
                            llm.loc[aud.loc[ok, "id"], "label_holds_llm"].values, ["yes", "no"])

    Path("results/paper").mkdir(parents=True, exist_ok=True)
    Path("results/paper/agreement.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    {"make": make, "score": score}[sys.argv[1] if len(sys.argv) > 1 else "make"]()
