"""Kaggle runner for the hope-speech paper grid (T4 x2: one job per GPU at a time).

Jobs are single (config, seed, fold) runs, so a timeout loses at most one run per GPU.
Finished runs found in any attached input (earlier outputs) are copied in and skipped.
Results: /kaggle/working/hope/results/paper/runs/*.json and /kaggle/working/runs.zip
"""

import glob
import os
import queue
import shutil
import subprocess
import sys
import tarfile
import threading
import time

START = time.time()
STOP_LAUNCH_H = float(os.environ.get("STOP_LAUNCH_H", "10.8"))  # no new jobs after this
HARD_STOP_H = 11.6                                               # kill running jobs, then save
WORK = "/kaggle/working/hope"
RUNS = f"{WORK}/results/paper/runs"


def log(msg):
    print(f"[{(time.time() - START) / 3600:5.2f}h] {msg}", flush=True)


# 1. unpack code + data
os.makedirs(WORK, exist_ok=True)
tgz = glob.glob("/kaggle/input/**/hope_bundle.tgz", recursive=True)
if tgz:
    with tarfile.open(tgz[0]) as t:
        t.extractall(WORK)
else:  # Kaggle may have extracted the archive itself
    src = glob.glob("/kaggle/input/**/src/paper/train_cv.py", recursive=True)
    root = src[0].rsplit("/src/paper/", 1)[0]
    shutil.copytree(root, WORK, dirs_exist_ok=True)
os.makedirs(RUNS, exist_ok=True)

# 2. carry over finished runs from earlier outputs, if attached
prev = [p for p in glob.glob("/kaggle/input/**/*__fold*__seed*.json", recursive=True)]
for p in prev:
    shutil.copy(p, RUNS)
log(f"code ready, {len(prev)} earlier runs carried over")

# 3. download the model once, so the two workers don't race on the cache
subprocess.run([sys.executable, "-c",
                "from transformers import AutoModel, AutoTokenizer as T;"
                "T.from_pretrained('xlm-roberta-base'); AutoModel.from_pretrained('xlm-roberta-base')"],
               check=True)
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])

# 4. job list: phase 1 (seed 42, all configs), then phase 2 (seeds 43, 44, key configs); big jobs first
sys.path.insert(0, WORK)
from src.paper.run_grid import CONFIGS, PHASES  # noqa: E402

COST = {"both-cls": 2.0, "urdu-cls-full": 1.7, "roman-cls-full": 1.7}
jobs = []
for phase in (1, 2):
    names, seeds = PHASES[phase]
    for name in names:
        for seed in seeds:
            for fold in range(5):
                jobs.append((phase, -COST.get(name, 1.0), name, seed, fold))
jobs.sort()

pool_suffix = {"urdu-cls": "urdu-cls-xlm-roberta-base", "roman-cls": "roman-cls-xlm-roberta-base",
               "roman-mean": "roman-mean-xlm-roberta-base", "roman-dualhead": "roman-dualhead-xlm-roberta-base",
               "both-cls": "both-cls-xlm-roberta-base", "urdu-cls-full": "urdu-cls-xlm-roberta-base-full",
               "roman-cls-full": "roman-cls-xlm-roberta-base-full"}
q = queue.Queue()
todo = 0
for _, _, name, seed, fold in jobs:
    if not os.path.exists(f"{RUNS}/{pool_suffix[name]}__fold{fold}__seed{seed}.json"):
        q.put((name, seed, fold))
        todo += 1
log(f"{todo} runs to do, {len(jobs) - todo} already done")

done = []
failed = []
procs = {}


def worker(gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false")
    while True:
        if (time.time() - START) / 3600 > STOP_LAUNCH_H:
            return
        try:
            name, seed, fold = q.get_nowait()
        except queue.Empty:
            return
        t0 = time.time()
        cmd = [sys.executable, "-m", "src.paper.train_cv", *CONFIGS[name],
               "--seeds", str(seed), "--folds", str(fold)]
        with open(f"{WORK}/log_gpu{gpu}.txt", "a") as fh:
            fh.write(f"\n=== {name} seed {seed} fold {fold} ===\n")
            fh.flush()
            p = subprocess.Popen(cmd, cwd=WORK, env=env, stdout=fh, stderr=subprocess.STDOUT)
            procs[gpu] = p
            rc = p.wait()
        mins = (time.time() - t0) / 60
        (done if rc == 0 else failed).append((name, seed, fold))
        log(f"gpu{gpu} {'OK ' if rc == 0 else 'FAIL'} {name} seed{seed} fold{fold} {mins:.1f} min "
            f"| {len(done)} done, {q.qsize()} queued")


def watchdog():
    while any(t.is_alive() for t in threads):
        if (time.time() - START) / 3600 > HARD_STOP_H:
            log("hard stop: killing running jobs")
            for p in procs.values():
                p.kill()
            return
        time.sleep(30)


import torch  # noqa: E402

n_gpu = max(1, torch.cuda.device_count())
threads = [threading.Thread(target=worker, args=(g,)) for g in range(n_gpu)]
for t in threads:
    t.start()
    time.sleep(60)  # stagger start
threading.Thread(target=watchdog, daemon=True).start()
for t in threads:
    t.join()

# 5. save
for g in range(n_gpu):
    src = f"{WORK}/log_gpu{g}.txt"
    if os.path.exists(src):
        shutil.copy(src, "/kaggle/working/")
shutil.make_archive("/kaggle/working/runs", "zip", RUNS)
total = len(glob.glob(f"{RUNS}/*.json"))
log(f"finished: {len(done)} new runs, {len(failed)} failed {failed}, {total} total in runs.zip, "
    f"{q.qsize()} still queued")
