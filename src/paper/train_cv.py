"""5-fold cross-validated transformer experiments on the parallel dataset.

For each held-out fold:
  * train on the other 4 folds (minus a 10% inner validation split),
  * pick the best epoch on the inner validation split only,
  * predict the held-out fold in BOTH scripts (Urdu and Roman), which gives
    in-script and cross-script scores from the same model.

Each (config, fold, seed) writes one JSON file to results/paper/runs/ and is
skipped if that file already exists, so a Kaggle/Colab timeout loses nothing.

Examples:
  python -m src.paper.train_cv --train-script roman --pool cls
  python -m src.paper.train_cv --train-script urdu  --pool cls --folds 0 1
  python -m src.paper.train_cv --train-script roman --pool dualhead
  python -m src.paper.train_cv --train-script roman --pool cls --train-filter clean
"""

import argparse
import copy
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from .common import LABEL2ID


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PooledClassifier(nn.Module):
    """Encoder + CLS or mean pooling + the same 2-layer head (only pooling differs)."""

    def __init__(self, model_name: str, pool: str, num_labels: int = 4):
        super().__init__()
        self.pool = pool
        self.backbone = AutoModel.from_pretrained(model_name)
        h = self.backbone.config.hidden_size
        self.head = nn.Sequential(
            nn.Dropout(0.1), nn.Linear(h, h), nn.ReLU(), nn.Dropout(0.1), nn.Linear(h, num_labels)
        )

    def forward(self, input_ids, attention_mask):
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.pool == "cls":
            pooled = hidden[:, 0]
        else:
            m = attention_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(pooled)


class DualHeadWrapper(nn.Module):
    """The original HLSP dual-head model, unchanged, with a logits-only interface."""

    def __init__(self, model_name: str):
        super().__init__()
        from src.model.dual_head_xlmr import DualHeadConfig, DualHeadXLMRClassifier

        self.inner = DualHeadXLMRClassifier(DualHeadConfig(model_name=model_name, num_labels=4))

    def forward(self, input_ids, attention_mask):
        return self.inner(input_ids=input_ids, attention_mask=attention_mask)["logits"]


def build_model(pool: str, model_name: str) -> nn.Module:
    if pool == "dualhead":
        return DualHeadWrapper(model_name)
    return PooledClassifier(model_name, pool)


def make_loader(tok, texts, labels, max_len, bs, shuffle):
    enc = tok(list(texts), truncation=True, max_length=max_len)
    items = [
        {"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i], "labels": int(labels[i])}
        for i in range(len(texts))
    ]

    def collate(batch):
        labels_b = torch.tensor([b["labels"] for b in batch])
        feats = [{k: v for k, v in b.items() if k != "labels"} for b in batch]
        out = tok.pad(feats, return_tensors="pt")
        out["labels"] = labels_b
        return out

    return DataLoader(items, batch_size=bs, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def predict(model, loader, device, use_amp):
    model.eval()
    preds = []
    for b in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(b["input_ids"].to(device), b["attention_mask"].to(device))
        preds.extend(logits.argmax(-1).cpu().tolist())
    return preds


def run_one(df, cfg, fold, seed, device, native_df=None):
    set_seed(seed)
    use_amp = device.type == "cuda" and not cfg.no_fp16
    tok = AutoTokenizer.from_pretrained(cfg.model)

    train_df = df[df.fold != fold]
    test_df = df[df.fold == fold]
    if cfg.train_filter == "clean":
        train_df = train_df[train_df.quality_ok]
    tr_df, val_df = train_test_split(
        train_df, test_size=0.1, random_state=seed, stratify=train_df["label"]
    )

    def texts_for(frame, script):
        if script == "both":  # train on both renderings of every item
            return pd.concat([frame.urdu, frame.roman]).tolist(), np.concatenate([frame.y, frame.y])
        return frame[script].tolist(), frame.y.values

    tr_x, tr_y = texts_for(tr_df, cfg.train_script)
    val_script = "roman" if cfg.train_script == "both" else cfg.train_script
    va_x, va_y = texts_for(val_df, val_script)

    train_loader = make_loader(tok, tr_x, tr_y, cfg.max_len, cfg.bs, shuffle=True)
    val_loader = make_loader(tok, va_x, va_y, cfg.max_len, cfg.bs * 2, shuffle=False)

    model = build_model(cfg.pool, cfg.model).to(device)

    # One imbalance correction only: inverse-frequency class weights.
    counts = np.bincount(tr_y, minlength=4).astype(np.float32)
    weights = torch.tensor(counts.sum() / (4 * counts), device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
    steps = (len(train_loader) // cfg.accum) * cfg.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1, best_state, best_epoch, log = -1.0, None, 0, []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        opt.zero_grad()
        for step, b in enumerate(train_loader, 1):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(b["input_ids"].to(device), b["attention_mask"].to(device))
                loss = loss_fn(logits.float(), b["labels"].to(device)) / cfg.accum
            scaler.scale(loss).backward()
            if step % cfg.accum == 0 or step == len(train_loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad()
            total += loss.item() * cfg.accum

        val_pred = predict(model, val_loader, device, use_amp)
        val_f1 = f1_score(va_y, val_pred, average="macro")
        log.append({"epoch": epoch, "loss": total / len(train_loader), "val_macro_f1": val_f1})
        print(f"  fold={fold} seed={seed} epoch={epoch} loss={total/len(train_loader):.4f} "
              f"val_macro_f1={val_f1:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    preds = {}
    for script in ["urdu", "roman"]:
        loader = make_loader(tok, test_df[script].tolist(), test_df.y.values, cfg.max_len, cfg.bs * 2, False)
        preds[script] = predict(model, loader, device, use_amp)

    native = {}
    if native_df is not None:  # real user-written Roman Urdu, never used for training or selection
        loader = make_loader(tok, native_df.text.tolist(), native_df.y.values, cfg.max_len, cfg.bs * 2, False)
        native = {"native_ids": native_df.uci_row.tolist(), "native_gold": native_df.y.tolist(),
                  "native_pred": predict(model, loader, device, use_amp)}

    del model, best_state
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "log": log,
        "test_ids": test_df["id"].tolist(),
        "gold": test_df.y.tolist(),
        "pred": preds,
        **native,
    }


def config_name(cfg) -> str:
    name = f"{cfg.train_script}-{cfg.pool}-{cfg.model.split('/')[-1]}"
    if cfg.train_filter != "all":
        name += f"-{cfg.train_filter}"
    if cfg.subset != "core":
        name += f"-{cfg.subset}"
    return name


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed/parallel.csv")
    p.add_argument("--native", default="data/native/native_test.csv", help="native Roman Urdu test set (optional)")
    p.add_argument("--out-dir", default="results/paper/runs")
    p.add_argument("--train-script", choices=["urdu", "roman", "both"], required=True)
    p.add_argument("--pool", choices=["cls", "mean", "dualhead"], default="cls")
    p.add_argument("--subset", choices=["core", "full"], default="core",
                   help="core: clean benchmark (default); full: incl. film reviews and failed transliterations")
    p.add_argument("--train-filter", choices=["all", "clean"], default="all",
                   help="with --subset full: 'clean' trains only on rows with good transliterations")
    p.add_argument("--model", default="xlm-roberta-base")
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--accum", type=int, default=2, help="gradient accumulation (bs*accum = effective batch)")
    p.add_argument("--no-fp16", action="store_true")
    cfg = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(cfg.data, keep_default_na=False)
    df = df[df["in_core"] if cfg.subset == "core" else df["in_full"]].reset_index(drop=True)
    df["y"] = df["label"].map(LABEL2ID)
    native_df = None
    if cfg.native and Path(cfg.native).exists():
        native_df = pd.read_csv(cfg.native)
        native_df["y"] = native_df["label"].map(LABEL2ID)
    name = config_name(cfg)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{name}] device={device} rows={len(df)}")

    for seed in cfg.seeds:
        for fold in cfg.folds:
            path = out_dir / f"{name}__fold{fold}__seed{seed}.json"
            if path.exists():
                print(f"[{name}] skip fold={fold} seed={seed} (done)")
                continue
            t0 = time.time()
            res = run_one(df, cfg, fold, seed, device, native_df)
            res.update({"config": name, "fold": fold, "seed": seed, "args": vars(cfg),
                        "minutes": round((time.time() - t0) / 60, 1)})
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(res))
            os.replace(tmp, path)
            for s in ["urdu", "roman"]:
                f1 = f1_score(res["gold"], res["pred"][s], average="macro")
                print(f"[{name}] fold={fold} seed={seed} test[{s}] macro_f1={f1:.4f}")
            if "native_pred" in res:
                f1 = f1_score(res["native_gold"], res["native_pred"], average="macro")
                print(f"[{name}] fold={fold} seed={seed} native Roman Urdu macro_f1={f1:.4f}")
            print(f"[{name}] saved {path} ({res['minutes']} min)", flush=True)


if __name__ == "__main__":
    main()
