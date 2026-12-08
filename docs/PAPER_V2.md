# Paper v2: the cost of romanization for Urdu hope speech detection

**Research question.** The same 5,242 labelled texts exist in Urdu script and in Roman Urdu
(transliterated with the Qalb LLM). How much does a hope speech classifier lose on Roman Urdu,
and why: transliteration errors, tokenization, or the dataset's film-review shortcut?

All experiments run on the clean **core** set (2,976 pairs, see `data/DATA_README.md`) unless
the config ends in `-full`. They use 5-fold cross-validation over the labelled data (train + dev merged; the
official test file has no labels). The best epoch is chosen on an inner 10% validation split, so
**no test fold is ever used for any choice**. Each model is scored on its held-out fold in both
scripts, which gives in-script and cross-script results from the same model.

## Pipeline

| Step | Command | Hardware | Output |
|---|---|---|---|
| 1. Build dataset + folds + quality flags | `python -m src.paper.prepare` | CPU, seconds | `data/processed/parallel.csv` |
| 2. TF-IDF baselines | `python -m src.paper.tfidf_baseline` | CPU, ~1 min | `results/paper/runs/` |
| 3. Tokenizer analysis | `python -m src.paper.tokenization_stats` | CPU, ~1 min | `results/paper/tokenization.md` |
| 4. Transformer grid, phase 1 | `python -m src.paper.run_grid --phase 1` | GPU, ~30 runs | `results/paper/runs/` |
| 5. Extra seeds, phase 2 | `python -m src.paper.run_grid --phase 2` | GPU, ~40 runs | `results/paper/runs/` |
| 6. Tables + significance | `python -m src.paper.analyze` | CPU | `results/paper/summary.md` |

Steps 1–3 and 6 are already done for the TF-IDF baselines (see `results/paper/`).

## Running on your own GPU (RTX 2060 Super, 8 GB)

```bash
pip install -r requirements.txt
python -m src.paper.run_grid --phase 1
```
* Every finished (config, fold, seed) is saved as JSON and skipped on restart, so stopping it is safe.
* Out of GPU memory: `python -m src.paper.run_grid --phase 1 -- --bs 4 --accum 4`
* Watch the first run's time per epoch and multiply out to estimate the full grid.

## Running on Kaggle at the same time (free GPU, 30 h/week)

New notebook → Settings → Accelerator: GPU, Internet: on. Then in a cell:

```bash
!git clone -b paper-v2 https://github.com/nosherwan537/Context-Aware-Multiclass-Hope-Speech-Detection.git hope
%cd hope
!pip -q install rapidfuzz
!python -m src.paper.run_grid --phase 1 --only urdu-cls both-cls
!zip -r runs.zip results/paper/runs
```
Download `runs.zip` from the output panel and unzip it into `results/paper/runs/` on your machine.
To split the work, give each machine different configs with `--only`
(e.g. the 2060 runs `roman-cls roman-mean roman-dualhead roman-cls-clean`).

## Configs

| Name | Trained on | Pooling | Purpose |
|---|---|---|---|
| urdu-cls | Urdu script | CLS | upper reference: no romanization |
| roman-cls | Roman Urdu | CLS | main Roman Urdu baseline |
| roman-mean | Roman Urdu | mean | controls for the dual-head (Head B is ~mean pooling) |
| roman-dualhead | Roman Urdu | original HLSP dual-head | the old model, evaluated properly |
| both-cls | both scripts | CLS | one model for both scripts |
| urdu-cls-full / roman-cls-full | noisy full set (film/TV reviews + failed transliterations) | CLS | how much does noise distort results? |
| urdu/roman-tfidf-lr | either | — | classical baseline |
