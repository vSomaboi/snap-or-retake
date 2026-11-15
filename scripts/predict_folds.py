"""Predict each fold's validation photographs again from the fold checkpoints, e.g. with TTA.

    python scripts/predict_folds.py models/step1_mnv4s --tta --out models/step1_mnv4s_tta
    python scripts/oof.py models/step1_mnv4s_tta models/step3_1024_tta

A change at prediction time (here the mirrored TTA of src/evaluate.py) needs no
training, but it must be measured like a training change: out of fold. This
takes the four fold checkpoints of an experiment, predicts the photographs of
the fold each one validated on, and writes `*_val.csv` files under the same
names into --out, so scripts/oof.py scores them unchanged. Without --tta it
reproduces the saved predictions, a check that nothing else changed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from torch.utils.data import DataLoader

from src.data import Photos, assign_folds, cache_path, train_table
from src.evaluate import predict
from src.model import load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description="Re-predict the validation folds from the fold checkpoints")
    ap.add_argument("folder", help="model folder with the four fold checkpoints")
    ap.add_argument("--out", required=True, help="folder for the new *_val.csv files")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for k in range(4):
        found = sorted(Path(a.folder).glob(f"*_fold{k}_*.pt"))
        if len(found) != 1:
            sys.exit(f"{a.folder}: {len(found)} checkpoints for fold {k}, need exactly one")
        ck = found[0]
        model, cfg = load_checkpoint(ck)
        # The fold's photographs from the table and the split, as train.py dealt them;
        # the saved validation file gives the columns to keep and is checked against.
        df = train_table(cfg)
        df["fold"] = assign_folds(df, cfg["split"]["column"], cfg["split"]["n_folds"])
        va = df[df["fold"] == k]
        saved = pd.read_csv(ck.with_name(ck.stem + "_val.csv"))
        if list(saved["image_id"]) != list(va["image_id"]):
            sys.exit(f"{ck.name}: the fold's photographs differ from its saved validation file")
        dl = DataLoader(Photos([cache_path(cfg, "train", i) for i in va["image_id"]], size=cfg["data"]["image_size"]),
                        batch_size=a.batch_size, num_workers=a.workers)
        res = saved.drop(columns="pred").assign(pred=predict(model, dl, cfg["train"]["amp"], tta=a.tta))
        res.to_csv(out / f"{ck.stem}_val.csv", index=False)
        print(f"fold {k}: {len(res)} photographs -> {out / (ck.stem + '_val.csv')}")


if __name__ == "__main__":
    main()
