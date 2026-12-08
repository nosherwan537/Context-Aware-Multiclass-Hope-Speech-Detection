"""Run the paper's experiment grid one config at a time (resumable: finished runs are skipped).

  python -m src.paper.run_grid --phase 1            # core grid, 1 seed  (7 configs x 5 folds = 35 runs)
  python -m src.paper.run_grid --phase 2            # extra seeds for the key configs (40 runs)
  python -m src.paper.run_grid --phase 1 --only urdu-cls both-cls   # split work across machines

Extra arguments after `--` go to train_cv.py, e.g.  -- --bs 4 --accum 4  if you run out of GPU memory.
"""

import argparse
import subprocess
import sys

# name -> train_cv arguments
CONFIGS = {
    "urdu-cls": ["--train-script", "urdu", "--pool", "cls"],
    "roman-cls": ["--train-script", "roman", "--pool", "cls"],
    "roman-mean": ["--train-script", "roman", "--pool", "mean"],
    "roman-dualhead": ["--train-script", "roman", "--pool", "dualhead"],
    "both-cls": ["--train-script", "both", "--pool", "cls"],
    # Same models on the noisy full set: how much do film reviews + failed transliterations distort results?
    "urdu-cls-full": ["--train-script", "urdu", "--pool", "cls", "--subset", "full"],
    "roman-cls-full": ["--train-script", "roman", "--pool", "cls", "--subset", "full"],
}
PHASES = {
    1: (list(CONFIGS), [42]),
    2: (["urdu-cls", "roman-cls", "roman-mean", "roman-dualhead"], [43, 44]),
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", type=int, choices=sorted(PHASES), default=1)
    p.add_argument("--only", nargs="+", choices=list(CONFIGS), help="run only these configs")
    a, extra = p.parse_known_args()
    extra = [x for x in extra if x != "--"]

    names, seeds = PHASES[a.phase]
    if a.only:
        names = [n for n in names if n in a.only]
    for name in names:
        cmd = [sys.executable, "-m", "src.paper.train_cv", *CONFIGS[name],
               "--seeds", *map(str, seeds), *extra]
        print(f"\n=== {name} | seeds {seeds} ===\n{' '.join(cmd)}", flush=True)
        if subprocess.run(cmd).returncode != 0:
            sys.exit(f"{name} failed. Fix the error, then rerun the same command: finished runs are skipped.")
    print("\nDone. Now run:  python -m src.paper.analyze")


if __name__ == "__main__":
    main()
