# Annotation guidelines (v1, December 2026)

Used for (a) the native Roman Urdu test set and (b) the transliteration audit.
Class definitions follow the PolyHope / PolyHope-M schema so labels are comparable with the training data.

## A. Hope labels (one per text)

Decide first whether the text expresses **hope**: a desire or expectation that something good will happen
(or something bad will end) in the future, held by the writer or wished for others.

| Label | Use when | Roman Urdu cues (not sufficient alone) | Example |
|---|---|---|---|
| **Generalized Hope** | Broad optimism, faith or good wishes **not tied to a specific, concrete outcome**. Includes prayers for general well-being, "everything will be fine", religious trust. | `inshaAllah sab theek ho jaye ga`, `Allah behtar karega`, `Allah khush rakhe`, `ameen` | *Allah sab ko apni hifazat mein rakhe* |
| **Realistic Hope** | Hope for a **specific outcome that is plausible**, often with a reason or effort attached. | `umeed hai`, `ho jaye ga`, `mehnat`, a concrete event/date | *Umeed hai kal tak bijli bahal ho jaye gi* |
| **Unrealistic Hope** | Wishes for outcomes that are **very unlikely or impossible**, or hopes with no grounding; wishful "if only". | `kash`, `kaash`, wishes about the past, exaggerated outcomes | *Kash Pakistan mein kabhi koi corruption na ho* |
| **Not Hope** | No forward-looking hope: neutral statements, questions, news, complaints, praise of the present, insults, sarcasm. | — | *Dua ki darkhwast hai* → **Not Hope** (a request, no hope expressed) |

Rules:
1. Judge what the **writer** expresses, not the topic. News about a hopeful event is Not Hope unless the writer adds hope.
2. Present-tense praise or gratitude (`MashaAllah bohat acha`, `shukriya`) is **Not Hope**: no future desire.
3. A prayer **for a specific achievable thing** (`Allah usay imtehan mein kamyab kare`) → Realistic Hope;
   a general prayer (`Allah sab ka bhala kare`) → Generalized Hope.
4. Sarcastic "hope" (`haan haan, ye log zaroor theek ho jayenge`) → Not Hope.
5. If torn between Generalized and Realistic, ask: *is there a concrete, checkable outcome?* Yes → Realistic.
6. If torn between Realistic and Unrealistic, ask: *could this plausibly happen soon?* No → Unrealistic.
7. Too short or too garbled to judge → mark `unclear` (excluded from the test set).

## B. Transliteration audit (parallel rows)

For each row, compare the Urdu-script original with its Roman Urdu version.

| Field | Values | Meaning |
|---|---|---|
| `faithful` | `yes` / `partial` / `no` | `yes`: same content, spelling variation is fine. `partial`: some content missing or wrong, main meaning survives. `no`: most content missing, garbled or invented. |
| `label_holds` | `yes` / `no` | Would a reader of **only the Roman text** reach the gold label? |
| `note` | free text | e.g. `truncated after first sentence`, `repetition loop`, `hope phrase dropped` |

## Provenance (must be reported in the paper)

* First-pass labels and audit judgments: produced by an LLM (Claude) following these guidelines.
* Human verification: a random subset re-labelled independently by the author (and a second annotator if available),
  **without seeing the LLM labels**; agreement reported as Cohen's κ.
