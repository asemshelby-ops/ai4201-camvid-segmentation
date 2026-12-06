"""Train one experiment from a JSON config. Resumable, seeded, time-logged.

One command per experiment (auto-resumes from checkpoints/<run>/last.pt):
    python src/train.py --config configs/R1.json
1-epoch probe (measures sec/epoch; the epoch is kept and later resumed):
    python src/train.py --config configs/R1.json --stop-after-epoch 1
"""
import argparse
import csv
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

from data import CamVid, make_loader
from metrics import ConfusionMatrix
from models import build_model, param_groups
from utils import (CLASSES, NUM_CLASSES, ROOT, VOID, get_device, load_json, log_time,
                   now_utc, save_json, seed_everything, setup_threads)

CSV_COLS = ["epoch", "train_loss", "val_loss", "val_miou", "val_pixel_acc",
            "epoch_seconds", "cumulative_seconds", "lr", "val_ce_unweighted"]


def build_criterion(cfg, device):
    """CrossEntropy(ignore_index=11); optionally class-weighted (median frequency)."""
    loss = cfg["loss"]
    if loss["type"] == "ce":
        return nn.CrossEntropyLoss(ignore_index=VOID)
    if loss["type"] == "weighted_ce":
        w = load_json(os.path.join(ROOT, loss["weights_file"]))["weights"]
        return nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device),
                                   ignore_index=VOID)
    raise ValueError(loss["type"])


def cosine_factor(epoch_idx, total_epochs, eta_min_ratio):
    """Per-epoch cosine annealing factor; epoch_idx is 0-based.
    Factor is 1.0 for epoch 0 whatever `total_epochs` is, so a 1-epoch probe
    is exactly the first epoch of the full run."""
    c = 0.5 * (1 + math.cos(math.pi * epoch_idx / max(1, total_epochs)))
    return eta_min_ratio + (1 - eta_min_ratio) * c


@torch.no_grad()
def validate(model, loader, criterion, device, amp=False):
    """Returns (loss with the run criterion, plain CE, metrics dict, confusion matrix).

    Always runs forward pass in FP32 so validation metrics match evaluate.py
    even when training uses AMP (amp=True on CUDA).
    """
    model.eval()
    plain = nn.CrossEntropyLoss(ignore_index=VOID)
    cm = ConfusionMatrix()
    tot, tot_plain, n = 0.0, 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x).float()
        tot += criterion(logits, y).item() * x.size(0)
        tot_plain += plain(logits, y).item() * x.size(0)
        n += x.size(0)
        cm.update(y, logits.argmax(1))
    return tot / n, tot_plain / n, cm.compute(), cm.mat


def write_epoch_csv(path, history):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS)
        w.writeheader()
        for r in history:
            w.writerow({k: r[k] for k in CSV_COLS})


def atomic_save(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(cfg, stop_after_epoch=None, fresh=False, charge_budget=True, time_category=None):
    t_proc = time.perf_counter()
    run = cfg["run"]
    seed = cfg.get("seed", 42)
    seed_everything(seed)
    threads = setup_threads()
    device = get_device()
    amp = bool(cfg.get("amp", False)) and device.type == "cuda"
    d = cfg["data"]
    root = d["root"] if os.path.isabs(d["root"]) else os.path.join(ROOT, d["root"])
    ckpt_dir = os.path.join(ROOT, "checkpoints", run)
    res_dir = os.path.join(ROOT, "results", run)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)
    last_path, best_path = os.path.join(ckpt_dir, "last.pt"), os.path.join(ckpt_dir, "best.pt")
    csv_path = os.path.join(ROOT, "logs", f"{run}_epochs.csv")

    # NOTE: only the train and val splits are ever touched here (test stays unseen).
    train_ds = CamVid(root, "train", d["size"], augment=d.get("augment", True), seed=seed,
                      limit=d.get("limit_train"), scale_max=d.get("scale_max", 1.25),
                      jitter=d.get("jitter", 0.2))
    val_ds = CamVid(root, "val", d["size"], augment=False, seed=seed, limit=d.get("limit_val"))
    train_loader = make_loader(train_ds, d["batch_size"], True, seed, d.get("num_workers", 0))
    val_loader = make_loader(val_ds, d["batch_size"], False, seed, d.get("num_workers", 0))

    resume = os.path.exists(last_path) and not fresh
    model, info = build_model(cfg, pretrained=not resume)
    model.to(device)
    criterion = build_criterion(cfg, device)
    opt = torch.optim.AdamW(param_groups(model, cfg), weight_decay=cfg["optim"]["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    state = {"epoch": 0, "best_miou": -1.0, "best_epoch": 0, "bad_epochs": 0,
             "history": [], "finished": False, "stopped_early": False,
             "weights_source": info["weights_source"]}
    if resume:
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if amp and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        same = {k: v for k, v in ck["config"].items() if k != "epochs"} == \
               {k: v for k, v in cfg.items() if k != "epochs"}
        assert same, "config differs from the checkpoint's config (only 'epochs' may change)"
        # a probe may have been run with a smaller 'epochs'; recompute the stop flag
        state["finished"] = state["stopped_early"] or state["epoch"] >= cfg["epochs"]
        print(f"[{run}] resumed from {last_path} at epoch {state['epoch']}")
    info["weights_source"] = state["weights_source"]
    save_json(cfg, os.path.join(res_dir, "config.json"))
    E = cfg["epochs"]
    patience = cfg.get("patience", 5)
    eta = cfg["sched"].get("eta_min_ratio", 0.01)
    print(f"[{run}] device={device} threads={threads} amp={amp} params={info['params_total']} "
          f"weights={info['weights_source']} epochs={E} train={len(train_ds)} val={len(val_ds)}")

    start = state["epoch"] + 1
    for epoch in range(start, E + 1):
        if state["finished"]:
            break
        t0 = time.perf_counter()
        # deterministic per-epoch randomness -> identical after a crash/resume
        torch.manual_seed(seed + epoch)
        train_loader.generator.manual_seed(seed + epoch)
        train_ds.set_epoch(epoch)
        f = cosine_factor(epoch - 1, E, eta)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * f
        model.train()
        tot, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                logits = model(x)
            loss = criterion(logits.float(), y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * x.size(0)
            n += x.size(0)
        val_loss, val_plain, m, _ = validate(model, val_loader, criterion, device, amp)
        improved = m["miou"] > state["best_miou"]
        if improved:
            state.update(best_miou=m["miou"], best_epoch=epoch, bad_epochs=0,
                         best_val_pixel_acc=m["pixel_acc"], best_val_per_class_iou=m["per_class_iou"])
            atomic_save({"model": model.state_dict(), "config": cfg, "epoch": epoch,
                         "val_miou": m["miou"], "val_pixel_acc": m["pixel_acc"]}, best_path)
        else:
            state["bad_epochs"] += 1
        state["epoch"] = epoch
        if state["bad_epochs"] >= patience:
            state.update(finished=True, stopped_early=True)
        if epoch >= E:
            state["finished"] = True
        secs = time.perf_counter() - t0
        cum = (state["history"][-1]["cumulative_seconds"] if state["history"] else 0.0) + secs
        state["history"].append({
            "epoch": epoch, "train_loss": tot / n, "val_loss": val_loss, "val_miou": m["miou"],
            "val_pixel_acc": m["pixel_acc"], "epoch_seconds": round(secs, 2),
            "cumulative_seconds": round(cum, 2), "lr": opt.param_groups[-1]["lr"],
            "val_ce_unweighted": val_plain})
        atomic_save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                     "scaler": scaler.state_dict() if amp else None,
                     "config": cfg, "state": state}, last_path)
        write_epoch_csv(csv_path, state["history"])
        print(f"[{run}] {now_utc()} ep {epoch}/{E} train_loss={tot / n:.4f} val_loss={val_loss:.4f} "
              f"val_mIoU={m['miou']:.4f} val_acc={m['pixel_acc']:.4f} "
              f"{'*best* ' if improved else ''}{secs:.0f}s (cum {cum:.0f}s)", flush=True)
        if stop_after_epoch and epoch >= stop_after_epoch:
            break

    h = state["history"]
    if h and not os.path.exists(csv_path):
        write_epoch_csv(csv_path, h)
    dev_name = (torch.cuda.get_device_name(0) if device.type == "cuda"
                else f"CPU ({threads} threads)")
    summary = {
        "run": run, "description": cfg.get("description", ""), "device": str(device),
        "device_name": dev_name,
        "cpu_threads": threads, "amp": amp, "resolution_hw": d["size"],
        "batch_size": d["batch_size"], "params_total": info["params_total"],
        "weights_source": info["weights_source"],
        "epochs_planned": E, "epochs_run": state["epoch"], "finished": state["finished"],
        "stopped_early": state["stopped_early"], "best_epoch": state["best_epoch"],
        "best_val_miou": state["best_miou"], "best_val_pixel_acc": state.get("best_val_pixel_acc"),
        "best_val_per_class_iou": dict(zip(CLASSES, state.get("best_val_per_class_iou", []))),
        "train_seconds_total": h[-1]["cumulative_seconds"] if h else 0.0,
        "mean_epoch_seconds": float(np.mean([r["epoch_seconds"] for r in h])) if h else None,
        "updated_utc": now_utc(),
    }
    save_json(summary, os.path.join(res_dir, "summary.json"))
    wall = time.perf_counter() - t_proc
    if charge_budget:
        cat = time_category or ("probe" if stop_after_epoch else "run")
        cum_budget = log_time(run, cat, wall,
                              f"epochs {start}-{state['epoch']} (process wall-clock incl. data loading)")
        print(f"[{run}] invocation wall-clock {wall:.0f}s; budget used so far {cum_budget:.0f}s")
    if state["finished"]:
        try:
            from figures import plot_curves
            plot_curves(run)
        except Exception as e:  # plotting must never kill a finished run
            print(f"[{run}] curve plot failed: {e}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stop-after-epoch", type=int, default=None,
                    help="stop after this epoch (1 = probe); resume later with the same command")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint")
    a = ap.parse_args()
    train(load_json(a.config), a.stop_after_epoch, a.fresh)
