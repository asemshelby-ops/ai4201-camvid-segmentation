"""Inference-time measurements (batch 1, torch.inference_mode()).

Protocol: 10 warm-up passes, then >=50 timed passes (default 100); mean +- std in
ms/image and FPS = 1000 / mean_ms. Input = one random normalised tensor
[1,3,H,W] (timing does not depend on image content). The reflect-padding done
inside the model wrapper is included in the timing; data loading is not.

    python src/timing.py --final R1 --runs R0 R1 R2 R3
writes
    results/timing_all.csv          every measurement (each run at its own
                                    training resolution + final model at 3 resolutions)
    results/resolution_vs_time.csv  final model at 180x240 / 240x320 / 360x480
                                    with mIoU where a trained model exists
Run it only when nothing else is using the CPU.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from evaluate import load_best
from utils import ROOT, get_device, load_json, seed_everything, setup_threads

RES = os.path.join(ROOT, "results")
RESOLUTIONS = [(180, 240), (240, 320), (360, 480)]


@torch.inference_mode()
def time_model(model, h, w, device, warmup=10, n=100):
    x = torch.randn(1, 3, h, w, device=device)
    for _ in range(warmup):
        model(x)
    ts = []
    for _ in range(n):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return np.array(ts)


def main(final, runs, n=100, warmup=10):
    seed_everything(42)
    threads = setup_threads()
    device = get_device()
    dev_name = (torch.cuda.get_device_name(0) if device.type == "cuda"
                else f"CPU ({threads} threads)")
    todo = []                                   # (run whose weights are used, H, W, purpose)
    for r in runs:
        h, w = load_json(os.path.join(RES, r, "config.json"))["data"]["size"]
        todo.append((r, h, w))
    for h, w in RESOLUTIONS:
        if (final, h, w) not in todo:
            todo.append((final, h, w))
    rows, cache = [], {}
    for r, h, w in todo:
        if r not in cache:
            cache[r] = load_best(r, device)
        model, ck, info = cache[r]
        ts = time_model(model, h, w, device, warmup, n)
        rows.append({"weights_from_run": r, "arch": ck["config"]["model"]["arch"], "params": info["params_total"],
                     "H": h, "W": w, "resolution": f"{h}x{w}", "megapixels": h * w / 1e6,
                     "device": dev_name, "threads": threads, "batch": 1, "warmup_passes": warmup,
                     "timed_passes": n, "mean_ms": ts.mean(), "std_ms": ts.std(ddof=1),
                     "median_ms": float(np.median(ts)), "min_ms": ts.min(), "max_ms": ts.max(),
                     "fps": 1000.0 / ts.mean()})
        print(f"{r} {h}x{w}: {ts.mean():.2f} +- {ts.std(ddof=1):.2f} ms  ({1000 / ts.mean():.1f} FPS)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "timing_all.csv"), index=False)

    # ---- resolution vs time for the final model, with mIoU where a trained model exists
    test = load_json(os.path.join(RES, "test_metrics.json"))
    trained = {}                                # resolution -> run trained at it with the final architecture
    fin_cfg = load_json(os.path.join(RES, final, "config.json"))
    trained[tuple(fin_cfg["data"]["size"])] = final
    for r in runs:
        c = load_json(os.path.join(RES, r, "config.json"))
        # same architecture trained at another resolution (the run name is reported in the table)
        if r != final and c["model"] == fin_cfg["model"]:
            trained.setdefault(tuple(c["data"]["size"]), r)
    out = []
    for h, w in RESOLUTIONS:
        t = df[(df["weights_from_run"] == final) & (df["H"] == h) & (df["W"] == w)].iloc[0]
        row = {k: t[k] for k in ["resolution", "H", "W", "megapixels", "device", "threads", "batch",
                                 "warmup_passes", "timed_passes", "mean_ms", "std_ms", "fps"]}
        row["model_timed"] = f"{final} weights ({t['arch']}, {t['params']} params)"
        tr = trained.get((h, w))
        row["run_trained_at_this_resolution"] = tr or "none (TBD)"
        v = load_json(os.path.join(RES, tr, "val_metrics.json")) if tr else None
        row["val_miou_trained_at_res"] = v["miou"] if v else "TBD"
        row["val_miou_native360x480_trained_at_res"] = v["native_360x480"]["miou"] if v else "TBD"
        row["test_miou_trained_at_res"] = test["final"]["miou"] if tr == final else "TBD"
        p = os.path.join(RES, final, "val_metrics.json" if (h, w) == tuple(fin_cfg["data"]["size"])
                         else f"val_metrics_at_{h}x{w}.json")
        cross = load_json(p) if os.path.exists(p) else None
        row[f"val_miou_{final}_weights_applied_at_res_no_retraining"] = cross["miou"] if cross else "TBD"
        row[f"val_miou_native360x480_{final}_weights_applied_at_res_no_retraining"] = \
            cross["native_360x480"]["miou"] if cross else "TBD"
        out.append(row)
    pd.DataFrame(out).to_csv(os.path.join(RES, "resolution_vs_time.csv"), index=False)
    print("saved results/timing_all.csv and results/resolution_vs_time.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    main(a.final, a.runs, a.n)
