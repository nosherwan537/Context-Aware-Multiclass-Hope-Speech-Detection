# Results summary

Macro F1 is mean ± std over held-out folds (x seeds). Epochs were chosen on an inner
validation split only, so no test fold was used for any choice.

## 1. Main results (test on Urdu script / test on Roman Urdu)

| Config | runs | Test: Urdu script | Test: Roman Urdu |
|---|---|---|---|
| roman-tfidf-lr | 5 | 0.223 ± 0.007 | 0.574 ± 0.023 |
| urdu-tfidf-lr | 5 | 0.622 ± 0.007 | 0.283 ± 0.007 |

## 1b. Real user-written Roman Urdu (native test set, never used in training)

407 comments from the UCI Roman Urdu Data Set. Each fold model is scored on all of them.

| Config | Macro F1 (mean ± std over fold models) | F1 Not Hope | F1 Realistic Hope | F1 Unrealistic Hope | F1 Generalized Hope |
|---|---|---|---|---|---|
| roman-tfidf-lr | 0.308 ± 0.013 | 0.533 | 0.082 | 0.140 | 0.480 |
| urdu-tfidf-lr | 0.183 ± 0.017 | 0.394 | 0.000 | 0.000 | 0.346 |

## 2. Per-class F1 (in-script test, pooled over folds)

| Config | Not Hope | Realistic Hope | Unrealistic Hope | Generalized Hope |
|---|---|---|---|---|
| roman-tfidf-lr | 0.882 | 0.302 | 0.508 | 0.607 |
| urdu-tfidf-lr | 0.908 | 0.378 | 0.559 | 0.644 |

## 3. Breakdowns (in-script test, macro F1 mean ± std over folds)

| Config | All | Tweets only | Film rows: accuracy | Good transliteration | Broken transliteration |
|---|---|---|---|---|---|
| roman-tfidf-lr | 0.574 ± 0.023 | 0.459 ± 0.026 | 0.989 | 0.577 ± 0.023 | 0.487 ± 0.037 |
| urdu-tfidf-lr | 0.622 ± 0.007 | 0.512 ± 0.017 | 1.000 | 0.618 ± 0.009 | 0.624 ± 0.026 |

## 4. Paired bootstrap (2,000 resamples over items)

p = share of resamples where B is not better than A. p < 0.05 means B is reliably better.

| A | B | test | ΔF1 (B−A) | p | n |
|---|---|---|---|---|---|
| roman-tfidf-lr [roman] | urdu-tfidf-lr [urdu] | roman/urdu | +0.047 | 0.000 | 5242 |
