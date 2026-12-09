"""Train lab 4's network to predict usability.

    python -m src.train --fold 0      # train on folds 1-3, report RMSE on fold 0
    python -m src.train --fold all    # train on every photograph: the model you submit

A fold run writes its checkpoint and its validation predictions; the `all` run
writes only the checkpoint, since nothing is left to validate on. Both use the
same number of epochs, the one in the config, so what you measured on a fold is
what you get from the final run. Each run prints the line to put in your notes.

What one run does, in order:
  1. reads the config and fixes the random seed,
  2. reads train.csv and deals the photographs into folds by `group_strict`,
  3. builds the data loaders from the resized copies that prepare.py wrote,
  4. builds the network and measures the pixel statistics it standardises with,
  5. trains for a fixed number of epochs with AdamW and a warm-up-cosine schedule,
  6. saves the checkpoint, the per-epoch log and (fold runs only) the
     validation predictions.
Every run is also logged to Weights & Biases (src/tracking.py); WANDB_MODE=disabled
in .env turns that off.

This file only puts the pieces together, each in a file of its own:
  src/config.py    the config, the seed, the device, mixed precision
  src/data.py      the tables, the folds, the images, the augmentation
  src/model.py     the network
  src/loss.py      the loss, and how the network's output becomes a prediction
  src/optim.py     the parameter groups and the learning-rate schedule
  src/evaluate.py  predictions for a loader, and the RMSE
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader

from src import tracking
from src.config import amp_dtype, autocast, device, grad_scaler, load_config, seed_everything
from src.data import TARGET, Photos, assign_folds, cache_path, make_photos, train_table, worker_init
from src.evaluate import predict, rmse
from src.loss import loss_fn
from src.model import build_model
from src.optim import lr_at, param_groups


def pixel_stats(ds: Photos, n: int = 200) -> tuple[float, float]:
    """Mean and standard deviation of the pixels of up to `n` training photographs.

    The photographs are spread evenly over the table, not the first `n`, which
    would all come from the same few photographers. The letterbox's grey border
    is included, as it is in every image the network sees.
    """
    idx = np.linspace(0, len(ds) - 1, min(n, len(ds))).astype(int)
    x = torch.stack([ds[i][0] for i in idx])
    return float(x.mean()), float(x.std())


def run_tag(cfg: dict) -> str:
    """The network's short name for file names: `smallcnn`, `resnet18`, or the timm model without its weight tag.

    mobilenetv4_conv_small.e2400_r224_in1k -> mobilenetv4_conv_small
    """
    return cfg["model"].get("name", "smallcnn").split(".")[0]


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the reference model")
    ap.add_argument("--fold", required=True, help="a fold number to validate on, or 'all'")
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=None, help="overrides the config's seed")
    ap.add_argument("--out", default="models/reference")
    a = ap.parse_args()

    # --- 1. Config and seed. Every number that changes the result comes from
    # the config; --seed exists only to measure how much the score moves
    # between seeds (a rerun with another seed is not an experiment step).
    cfg = load_config(a.config) if a.config else load_config()
    if a.seed is not None:
        cfg["seed"] = a.seed
    d, t = cfg["data"], cfg["train"]
    # The run's name ends up in every file it writes; keep it unique if you
    # change something that is not in it (or pass another --out).
    name = f"{run_tag(cfg)}_{d['image_size']}_fold{a.fold}_seed{cfg['seed']}"
    # Weights & Biases, before the seed is set: whatever the logging does, it
    # cannot change a random number the training draws. The --out folder is
    # the group, so the four fold runs of one experiment sit together.
    tracking.start({**cfg, "fold": a.fold, "out": a.out}, name, group=Path(a.out).name,
                   job_type="all" if a.fold == "all" else "fold")
    seed_everything(cfg["seed"])

    # --- 2. Folds. Every unit of `group_strict` lands whole in one fold, so no
    # page and no layout is on both sides of the split. The assignment is
    # deterministic: the same train.csv gives the same folds on every machine,
    # which is what makes fold scores comparable between your runs.
    df = train_table(cfg)
    df["fold"] = assign_folds(df, cfg["split"]["column"], cfg["split"]["n_folds"])
    if a.fold == "all":
        tr, va = df, df.iloc[:0]                    # everything trains, nothing validates
    else:
        k = int(a.fold)
        tr, va = df[df["fold"] != k], df[df["fold"] == k]
    print(f"{name}: {len(tr)} training photographs, {len(va)} validation")

    # --- 3. Data loaders. They read the 1024 px copies written by prepare.py
    # (run it first) and letterbox them to image_size grey squares. Only the
    # training loader augments and shuffles; it also drops the last, smaller
    # batch, so that every step's gradient is averaged over the same number of
    # photographs. The generator seeds the shuffling, worker_init the
    # augmentation in each worker process.
    # With data.tile the photographs are read at their own resolution from
    # raw/ and cut into tiles instead (src/data.py, tiles).
    def loader(rows, augment):
        ds = make_photos(cfg, "train", rows["image_id"], rows[TARGET], augment=augment)
        g = torch.Generator().manual_seed(cfg["seed"])
        return DataLoader(ds, batch_size=t["batch_size"], shuffle=augment, drop_last=augment,
                          num_workers=t["num_workers"], pin_memory=True, generator=g,
                          worker_init_fn=worker_init, persistent_workers=t["num_workers"] > 0)

    train_dl = loader(tr, augment=True)
    val_dl = loader(va, augment=False) if len(va) else None

    # --- 4. The network. `prior` sets the output bias so that the untrained
    # network already predicts the training mean. The input statistics are
    # measured on the training photographs of this run only (never on the
    # validation fold) and stored inside the model, so they travel with the
    # checkpoint and predict.py applies exactly the same standardisation.
    # A pretrained network keeps the statistics its weights expect instead.
    dev = device()
    model = build_model(cfg, prior=float(tr[TARGET].mean()))
    if model.measure_input_stats:
        mean, std = pixel_stats(Photos([cache_path(cfg, "train", i) for i in tr["image_id"]],
                                       size=d["image_size"]))
        model.in_mean.fill_(mean)
        model.in_std.fill_(std)
    if hasattr(model, "in_mean"):                   # PretrainedCNN: per-channel ImageNet buffers instead
        print(f"input standardised with mean {float(model.in_mean):.3f}, sd {float(model.in_std):.3f}")
    model.to(dev)

    # --- 5. Optimiser and schedule. AdamW with decoupled weight decay; the
    # scheduler is stepped after every batch, so `total` counts batches.
    scaler = grad_scaler(dev, t["amp"])             # active with float16 only (src/config.py)
    # Gradient accumulation: the gradients of `accum` batches are summed
    # before one optimiser step, so a batch that must be small to fit the GPU
    # (tiles) still gives the step of a larger one. 1 = a step every batch.
    accum = t.get("accum_steps", 1)
    steps_per_epoch = math.ceil(len(train_dl) / accum)
    print(f"precision: {amp_dtype(dev, t['amp']) or torch.float32}")
    log = []

    # Weight EMA (train.ema_decay, e.g. 0.99): a copy of the network whose
    # weights follow the trained ones as an exponential moving average,
    # updated after every optimiser step: ema = decay * ema + (1 - decay) * w.
    # The trained weights jump around the good solution from batch to batch
    # (val RMSE moves by 0.01-0.03 between epochs); their average lies nearer
    # its middle. 1 / (1 - decay) is roughly how many recent steps it
    # averages: 0.99 -> ~100, about the last epoch at batch 16. When on, the
    # EMA network is what is validated, saved and predicted with; the trained
    # one's val RMSE is logged beside it (val_rmse_raw). The fine-tuning phase
    # only: a linear probe (5a) moves only the head.
    ema_decay = t.get("ema_decay", 0.0)
    ema = None

    def run_epochs(opt, sched, epochs: int, phase: str) -> None:
        """Train for `epochs` epochs with this optimiser and schedule, logging each one."""
        for _ in range(epochs):
            epoch = len(log) + 1
            model.train()                           # BatchNorm uses batch statistics
            start, losses = time.time(), []
            for j, (x, y) in enumerate(train_dl):
                last = (j + 1) % accum == 0 or j + 1 == len(train_dl)
                losses.append(train_step(opt, sched, x, y, last))
            # train_rmse is measured on augmented photographs while the weights were
            # still changing, so it is only a rough guide; val_rmse (fold runs) is
            # computed after the epoch on every photograph of the held-out fold.
            row = {"epoch": epoch, "phase": phase, "train_rmse": math.sqrt(np.mean(losses)),
                   "seconds": round(time.time() - start)}
            if val_dl is not None:
                row["val_rmse"] = rmse(va[TARGET], predict(kept(), val_dl, t["amp"]))
                if ema is not None:
                    row["val_rmse_raw"] = rmse(va[TARGET], predict(model, val_dl, t["amp"]))
            log.append(row)
            tracking.log({k: v for k, v in row.items() if k != "phase"} | {"lr": sched.get_last_lr()[-1]})
            print("  " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                                   for k, v in row.items()), flush=True)

    def train_step(opt, sched, x, y, step: bool = True) -> float:
        """Forward and backward for one batch; the optimiser steps only when `step` (accumulation)."""
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        # The forward pass in bfloat16 or float16 (src/config.py: faster,
        # half the memory); the loss in full precision.
        with autocast(dev, t["amp"]):
            logit = model(x)
        # MSE on the sigmoid of the logit (src/loss.py): the prediction
        # stays in [0, 1] like the label, the loss is the square of the metric.
        loss = loss_fn(logit, y)
        scaler.scale(loss / accum).backward()
        if not step:
            return loss.item()
        # Clipping the gradient norm at 1 stops a single bad batch from
        # making a huge step; in a normal step it does nothing. The
        # gradients are unscaled first, so the clip sees their true size.
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if ema is not None:
            ema.update_parameters(model)
        return loss.item()

    def kept() -> torch.nn.Module:
        """The network that is validated and saved: the EMA copy when there is one."""
        return model if ema is None else ema.module

    # --- 5a. Linear probe first (LP-FT, Kumar et al. 2022), if the config asks
    # for it. A head that starts near zero sends large, uninformative gradients
    # into the pretrained backbone during the first steps of fine-tuning and
    # distorts the features before the head has learned what to read from
    # them. So the head first learns alone on the frozen backbone (no backward
    # pass through it, BatchNorm on the ImageNet statistics: cheap, about 13 s
    # an epoch at 768 px), with its own warm-up and cosine. Then the backbone
    # is unfrozen and the fine-tuning below runs exactly as without the probe,
    # with a fresh optimiser and the full schedule, starting from the probed head.
    probe_epochs = t.get("probe_epochs", 0)
    if probe_epochs:
        if not hasattr(model, "freeze_backbone"):
            raise ValueError("probe_epochs needs a pretrained backbone (model.arch: timm)")
        model.freeze_backbone = True                # TimmNet: no_grad forward, backbone in eval mode
        head = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
        p_opt = torch.optim.AdamW([{"params": [p for p in head if p.ndim > 1], "weight_decay": t["weight_decay"]},
                                   {"params": [p for p in head if p.ndim <= 1], "weight_decay": 0.0}],
                                  lr=t.get("probe_lr", t["lr"]))
        p_total = probe_epochs * steps_per_epoch
        p_sched = torch.optim.lr_scheduler.LambdaLR(p_opt, lambda s: lr_at(s, p_total, t["warmup"]))
        print(f"linear probe: {probe_epochs} epochs, head only")
        run_epochs(p_opt, p_sched, probe_epochs, "probe")
        model.freeze_backbone = False

    # --- 5b. Fine-tuning: the whole network.
    opt = torch.optim.AdamW(param_groups(model, t["weight_decay"], t["lr"], t.get("backbone_lr_mult", 1.0),
                                         t.get("layer_decay", 1.0)), lr=t["lr"])
    if ema_decay:
        # A copy of the weights as they are now, then averaged in after every
        # step. use_buffers: buffers (BatchNorm statistics, if any) are
        # averaged too, so the copy stays a consistent network.
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(ema_decay), use_buffers=True)
        print(f"weight EMA, decay {ema_decay}")
    total = t["epochs"] * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s, total, t["warmup"]))
    run_epochs(opt, sched, t["epochs"], "finetune")

    # --- 6. Outputs. The model after the last epoch is kept, never the epoch
    # with the best validation score: picking the best epoch on the fold you
    # report would flatter the score, and the `all` run has no fold to pick on.
    # The config goes into the checkpoint, so predict.py rebuilds the same
    # network and image size from the checkpoint alone.
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg, "state_dict": kept().state_dict(), "fold": a.fold},
               out / f"{name}.pt")
    pd.DataFrame(log).to_csv(out / f"{name}_log.csv", index=False)
    summary = {}
    if val_dl is not None:
        # One row per validation photograph: label, prediction and the columns
        # you need for error analysis. Pool the four folds' files for the
        # out-of-fold RMSE in EXPERIMENTS.md.
        p = predict(kept(), val_dl, t["amp"])
        res = va[["image_id", TARGET, "eval_ok", "family"]].assign(pred=p)
        res.to_csv(out / f"{name}_val.csv", index=False)
        # The reported score leaves out the 47 photographs with eval_ok = 0,
        # uploaded heavily downscaled (fine for training, not for measuring;
        # lab 3). The per-epoch val_rmse above counts them all, so the two
        # differ slightly.
        ok = res["eval_ok"] == 1
        summary = {"val_rmse_eval_ok": rmse(res.loc[ok, TARGET], res.loc[ok, "pred"]), "n_eval_ok": int(ok.sum())}
        print(f"{name}: validation RMSE {summary['val_rmse_eval_ok']:.4f} "
              f"on {summary['n_eval_ok']} photographs (eval_ok)")
    tracking.finish(summary)
    print(f"-> {out / (name + '.pt')}")


if __name__ == "__main__":
    main()
