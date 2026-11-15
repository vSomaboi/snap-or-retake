"""The out-of-fold RMSE of one experiment, or of an ensemble of several, as EXPERIMENTS.md counts it.

    python scripts/oof.py models/step1_mnv4s
    python scripts/oof.py models/step1_mnv4s models/step3_1024             # their average
    python scripts/oof.py models/step7_multistage --against models/step1_mnv4s

The four `*_fold{0-3}_*_val.csv` files of each folder are pooled, the rows with
eval_ok = 0 are left out (EXPERIMENTS.md), and the RMSE is computed once over
all of them, not averaged over the folds. With several folders, each
photograph's prediction is the mean of theirs: since every model saw a
photograph only in the fold that validated it, the average is out-of-fold too,
so the score of an ensemble is measured exactly like a single model's.

--against prints the difference to another experiment photograph by photograph:
the mean difference of the squared errors and its standard error. A single
fold moves by about 0.005 between two runs of the same config, so a difference
of less than about two standard errors is not one.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "usability"


def fold_predictions(folder: str) -> pd.DataFrame:
    """The four validation files of one experiment, one row per photograph, eval_ok rows only."""
    files = sorted(Path(folder).glob("*_fold[0-3]_*_val.csv"))
    folds = sorted({f.name.split("_fold")[1][0] for f in files})
    if folds != ["0", "1", "2", "3"]:
        sys.exit(f"{folder}: validation files for folds {folds}, need all four (0, 1, 2, 3)")
    d = pd.concat(pd.read_csv(f).assign(fold=int(f.name.split("_fold")[1][0])) for f in files)
    if d["image_id"].duplicated().any():
        sys.exit(f"{folder}: a photograph appears in two validation files (several seeds or sizes in one folder?)")
    return d[d["eval_ok"] == 1].set_index("image_id")


def ensemble(folders: list[str]) -> pd.DataFrame:
    """The mean prediction of several experiments, on the photographs they share."""
    parts = [fold_predictions(f) for f in folders]
    out = parts[0][[TARGET, "fold"]].copy()
    out["pred"] = np.mean([p.loc[out.index, "pred"].to_numpy() for p in parts], axis=0)
    return out


def rmse(d: pd.DataFrame) -> float:
    return float(np.sqrt(np.mean((d["pred"] - d[TARGET]) ** 2)))


def main() -> None:
    ap = argparse.ArgumentParser(description="Out-of-fold RMSE of one experiment or the average of several")
    ap.add_argument("folders", nargs="+", help="model folders, each with the four fold *_val.csv files")
    ap.add_argument("--against", nargs="+", default=None,
                    help="another model folder, or several (their average), to compare with")
    a = ap.parse_args()

    d = ensemble(a.folders)
    name = " + ".join(Path(f).name for f in a.folders)
    print(f"{name}: {len(d)} photographs (eval_ok)")
    for k in range(4):
        print(f"  fold {k}: {rmse(d[d['fold'] == k]):.4f}")
    print(f"  out-of-fold: {rmse(d):.4f}")

    if a.against:
        b = ensemble(a.against).loc[d.index]
        diff = (d["pred"] - d[TARGET]) ** 2 - (b["pred"] - b[TARGET]) ** 2
        se = diff.std() / np.sqrt(len(diff))
        z = f"{diff.mean() / se:+.1f} standard errors" if se > 0 else "identical predictions"
        print(f"against {' + '.join(Path(f).name for f in a.against)} ({rmse(b):.4f}): squared error per "
              f"photograph {diff.mean():+.5f} +- {se:.5f} ({z}; negative = better)")


if __name__ == "__main__":
    main()
