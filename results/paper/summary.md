# Results summary

Macro F1 is mean ± std over held-out folds (x seeds). Epochs were chosen on an inner
validation split only, so no test fold was used for any choice.
Configs without a suffix use the clean **core** benchmark; `-full` adds film reviews and failed
transliterations (see data/DATA_README.md).

## 1. Main results (test on Urdu script / test on Roman Urdu)

| Config | runs | Test: Urdu script | Test: Roman Urdu |
|---|---|---|---|
| roman-tfidf-lr | 5 | 0.167 ± 0.048 | 0.465 ± 0.021 |
| roman-tfidf-lr-full | 5 | 0.173 ± 0.006 | 0.546 ± 0.015 |
| urdu-tfidf-lr | 5 | 0.510 ± 0.026 | 0.095 ± 0.042 |
| urdu-tfidf-lr-full | 5 | 0.601 ± 0.014 | 0.234 ± 0.024 |

## 1b. Real user-written Roman Urdu (native test set, never used in training)

407 comments from the UCI Roman Urdu Data Set. Each fold model is scored on all of them.

| Config | Macro F1 (mean ± std over fold models) | F1 Not Hope | F1 Realistic Hope | F1 Unrealistic Hope | F1 Generalized Hope |
|---|---|---|---|---|---|
| roman-tfidf-lr | 0.268 ± 0.015 | 0.418 | 0.097 | 0.125 | 0.433 |
| roman-tfidf-lr-full | 0.314 ± 0.010 | 0.546 | 0.083 | 0.147 | 0.479 |
| urdu-tfidf-lr | 0.242 ± 0.048 | 0.797 | 0.000 | 0.000 | 0.264 |
| urdu-tfidf-lr-full | 0.272 ± 0.060 | 0.693 | 0.000 | 0.021 | 0.391 |

## 2. Per-class F1 (in-script test, pooled over folds)

| Config | Not Hope | Realistic Hope | Unrealistic Hope | Generalized Hope |
|---|---|---|---|---|
| roman-tfidf-lr | 0.539 | 0.227 | 0.493 | 0.605 |
| roman-tfidf-lr-full | 0.878 | 0.227 | 0.487 | 0.592 |
| urdu-tfidf-lr | 0.576 | 0.307 | 0.536 | 0.620 |
| urdu-tfidf-lr-full | 0.910 | 0.324 | 0.537 | 0.633 |

## 3. Breakdowns (in-script test, macro F1 mean ± std over folds)

| Config | All | Tweets only | Film rows: accuracy | Good transliteration | Broken transliteration |
|---|---|---|---|---|---|
| roman-tfidf-lr | 0.465 ± 0.021 | 0.448 ± 0.027 | – | 0.465 ± 0.021 | – |
| roman-tfidf-lr-full | 0.546 ± 0.015 | 0.432 ± 0.036 | 0.990 | 0.548 ± 0.015 | 0.472 ± 0.029 |
| urdu-tfidf-lr | 0.510 ± 0.026 | 0.492 ± 0.037 | – | 0.510 ± 0.026 | – |
| urdu-tfidf-lr-full | 0.601 ± 0.014 | 0.488 ± 0.030 | 0.999 | 0.600 ± 0.021 | 0.563 ± 0.054 |

## 4. Paired bootstrap (2,000 resamples over items)

p = share of resamples where B is not better than A. p < 0.05 means B is reliably better.

| A | B | test | ΔF1 (B−A) | p | n |
|---|---|---|---|---|---|
| roman-tfidf-lr [roman] | urdu-tfidf-lr [urdu] | roman/urdu | +0.044 | 0.000 | 2976 |
| roman-tfidf-lr-full [roman] | urdu-tfidf-lr-full [urdu] | roman/urdu | +0.055 | 0.000 | 5070 |
