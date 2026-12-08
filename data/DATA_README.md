# Data for paper v2

| File | Rows | What it is | Source / licence |
|---|---|---|---|
| `cleaned_data/roman_Ur_{train,dev}_clean.csv` | 3,847 / 1,395 | PolyHope-M 2025 Urdu (Urdu-script `text`, labels) + Roman Urdu (`roman_urdu`) produced with the Qalb Urdu LLM | PolyHope-M 2025 shared task (RANLP 2025). **Licence not published: permission requested from the organizers before any public release.** |
| `processed/parallel.csv` | 5,242 | Merged labelled data, Urdu + Roman side by side, domain tag, transliteration-quality flags, 5 CV folds | built by `src/paper/prepare.py` |
| `processed/audit_llm.csv` | 100 | Transliteration audit: 50 flagged + 50 unflagged rows judged for faithfulness and whether the label survives | LLM first pass (Claude), see provenance below |
| `raw/Roman-Urdu-DataSet.csv` | 20,227 | Real user-written Roman Urdu comments (sentiment-labelled) | UCI ML Repository, Sharf (2018), DOI 10.24432/C58325. Licence listed as unknown: for a public release, ship only row ids + our labels. |
| `native/candidates.csv` | 410 | Sampled UCI comments for the native test set (340 random-with-cues + 70 wish/hope top-up) | `src/paper/native_sample.py` |
| `native/native_test.csv` | 407 | Native Roman Urdu hope test set (3 'unclear' removed): 278 Not Hope, 73 Generalized, 39 Realistic, 17 Unrealistic | labels: LLM first pass, human-verified subset |
| `verification/*.csv` | 60 + 30 | Blind human verification sheets (answer columns empty) | filled by the authors |

## Cleaning pipeline (`src/paper/prepare.py`) and final sizes

Both scripts are cleaned identically (hashtags, @mentions, URLs, "RT", HTML removed), so neither side gets
signal the other lacks. LLM notes appended to transliterations (23 rows) are stripped. Rows are kept or
dropped **as Urdu/Roman pairs**, so every comparison is on identical items.

| Step | Rows removed from core | Rule |
|---|---|---|
| Start (train + dev, labelled) | 5,242 | |
| Duplicate copies (retweets, near-identical texts) | 124 | same first 80 Urdu letters, same label: keep longest |
| Label-conflicting duplicates | 46 (20 groups) | copies of one text with different gold labels: drop all |
| Near-empty texts | 5 | fewer than 3 Urdu words after cleaning |
| = **full set** | **5,070** | used only as the noisy comparison setting |
| Machine-translated film reviews | 1,578 | contains فلم: all Not Hope, trivially separable |
| Machine-translated TV / other reviews | 154 | review vocabulary + leftover English words, no tweet markers |
| Truncated transliteration | ~230 | Roman keeps < 50% of the Urdu words |
| English translation instead of transliteration | ~100 | English function words outnumber Urdu ones |
| Repetition loops | ~25 | same word 5+ times in a row |
| Vowel-less garble | ~10 | > 30% of words without vowels (real Roman Urdu: 1.3%) |
| = **core set** (main benchmark) | **2,976** | Generalized 1,287 · Unrealistic 857 · Not Hope 451 · Realistic 364 |

Exact per-rule counts are printed by `python -m src.paper.prepare`; every row's reason is in
`parallel.csv` → `excluded_from_core`.

## Audits
* **Flag validation** (`processed/audit_llm.csv`, 50 flagged + 50 unflagged rows): 49/50 flagged rows are not fully
  faithful (precision 98%); the gold label no longer follows from the Roman text in 56% of flagged rows vs 2% of
  unflagged rows.
* **Residual quality of the final core set** (`processed/core_audit_llm.csv`, 50 random core rows, 48 still in core after
  the review rule): 38 fully faithful, 8 minor errors, 2 garbled; **label still supported in 91.7%**.
  Remaining noise is reported as a limitation.

## Provenance of labels (must be stated in the paper)
The native-test labels and the audit judgments were produced by an LLM (Claude) following
`docs/ANNOTATION_GUIDELINES.md`. A stratified subset was re-labelled blind by the author(s); agreement
(Cohen's κ) is in `results/paper/agreement.md`. Human verifiers must not open `native/native_test.csv` or
`processed/audit_llm.csv` before filling the sheets in `verification/`.
