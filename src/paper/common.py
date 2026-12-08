"""Shared constants (kept free of torch imports so CPU-only scripts stay light)."""

LABELS = ["Not Hope", "Realistic Hope", "Unrealistic Hope", "Generalized Hope"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
