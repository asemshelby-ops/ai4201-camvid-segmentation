"""Evaluate saved best checkpoints. All metrics come from one confusion matrix
accumulated over the whole split.

Validation metrics of a run (used for selection / comparisons):
    python src/evaluate.py --run R1 --split val
    python src/evaluate.py --run R1 --split val --size 180 240   # same weights, other input size
FINAL test evaluation (final model + baseline) -> results/test_metrics.json etc.:
    python src/evaluate.py --final R1 --baseline R0
Re-check from a fresh process that the saved checkpoint reproduces the stored numbers:
    python src/evaluate.py --final R1 --baseline R0 --recheck
Experiment comparison table -> results/experiments_table.csv:
    python src/evaluate.py --table R0 R1 R2 R3 --final R1 --baseline R0
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from data import CamVid, make_loader
from metrics import ConfusionMatrix, image_miou
from models import build_model
from utils import CLASSES, ROOT, get_device, load_json, save_json, seed_everything, setup_threads

RES = os.path.join(ROOT, "results")


def load_best(run, device=None):
    """Rebuild the model of `run` and load checkpoints/<run>/best.pt."""
    device = device or get_device()
    path = os.path.join(ROOT, "checkpoints", run, "best.pt")
    ck = torch.load(path, map_location=device, weights_only=False)
    model, info = build_model(ck["config"], pretrained=False)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    return model, ck, info


def _pack(cm):
    m = cm.compute()
    return {"miou": m["miou"], "pixel_acc": m["pixel_acc"], "mean_recall": m["mean_recall"],
            "per_class_iou": dict(zip(CLASSES, m["per_class_iou"])),
            "per_class_recall": dict(zip(CLASSES, m["per_class_recall"])),
            "confusion_matrix": cm.mat.tolist()}


@torch.inference_mode()
def evaluate_run(run, split, size=None, batch_size=8, limit=None):
    """Returns (result dict, per-image DataFrame).

    Primary metrics: at the model input resolution vs NEAREST-resized masks.
    'native_360x480': logits bilinearly upsampled to 360x480 vs original masks.
    """
    seed_everything(42)
    setup_threads()
    device = get_device()
    model, ck, info = load_best(run, device)
    cfg = ck["config"]
    size = list(size or cfg["data"]["size"])
    root = cfg["data"]["root"]
    root = root if os.path.isabs(root) else os.path.join(ROOT, root)
    ds = CamVid(root, split, size, augment=False, return_native_mask=True, limit=limit)
    loader = make_loader(ds, batch_size, False)
    cm, cm_nat, rows = ConfusionMatrix(), ConfusionMatrix(), []
    for x, y, y_nat, idx in loader:
        logits = model(x.to(device)).float()
        pred = logits.argmax(1).cpu()
        cm.update(y, pred)
        up = F.interpolate(logits, size=y_nat.shape[-2:], mode="bilinear", align_corners=False)
        cm_nat.update(y_nat, up.argmax(1).cpu())
        for k, i in enumerate(idx.tolist()):
            rows.append({"index": i, "file": os.path.basename(ds.items[i][0]),
                         "miou": image_miou(y[k], pred[k]),
                         "pixel_acc": float((pred[k] == y[k])[y[k] != 11].float().mean())})
    out = {"run": run, "description": cfg.get("description", ""), "split": split, "n_images": len(ds),
           "checkpoint": f"checkpoints/{run}/best.pt", "checkpoint_epoch": ck["epoch"],
           "trained_resolution_hw": cfg["data"]["size"], "eval_resolution_hw": size,
           "params_total": info["params_total"]}
    out.update(_pack(cm))
    out["native_360x480"] = _pack(cm_nat)
    return out, pd.DataFrame(rows)


def final_test(final, baseline, recheck=False):
    res = {"split": "test", "note": "primary metrics at the 240x320-style input resolution of each run "
                                    "(masks NEAREST-resized); 'native_360x480' = logits upsampled to the "
                                    "original 360x480 masks; void (11) ignored; mIoU = mean over 11 classes"}
    frames = {}
    for role, run in [("final", final), ("baseline", baseline)]:
        res[role], frames[run] = evaluate_run(run, "test")
    if recheck:
        ref = load_json(os.path.join(RES, "test_metrics.json"))
        same = ref == res
        lines = [f"fresh-process re-evaluation of checkpoints/{final}/best.pt and checkpoints/{baseline}/best.pt on TEST",
                 f"exact equality with results/test_metrics.json (all metrics, per-class values, confusion matrices): {same}"]
        for role in ["final", "baseline"]:
            lines.append(f"{role} ({res[role]['run']}): stored mIoU={ref[role]['miou']!r} recomputed mIoU={res[role]['miou']!r} "
                         f"stored acc={ref[role]['pixel_acc']!r} recomputed acc={res[role]['pixel_acc']!r}")
        lines.append("RECHECK PASSED" if same else "RECHECK FAILED")
        with open(os.path.join(ROOT, "logs", "eval_recheck.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
        print("\n".join(lines))
        assert same
        return res
    save_json(res, os.path.join(RES, "test_metrics.json"))
    rows = []
    for i, c in enumerate(CLASSES):
        r = {"class_id": i, "class": c}
        for role in ["final", "baseline"]:
            run = res[role]["run"]
            r[f"iou_{role}_{run}"] = res[role]["per_class_iou"][c]
            r[f"recall_{role}_{run}"] = res[role]["per_class_recall"][c]
            r[f"iou_native_{role}_{run}"] = res[role]["native_360x480"]["per_class_iou"][c]
        r["iou_gain_final_minus_baseline"] = res["final"]["per_class_iou"][c] - res["baseline"]["per_class_iou"][c]
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(RES, "test_per_class_iou.csv"), index=False)
    for run, df in frames.items():
        df.to_csv(os.path.join(RES, f"test_per_image_{run}.csv"), index=False)
    for role in ["final", "baseline"]:
        print(f"TEST {role} {res[role]['run']}: mIoU={res[role]['miou']:.4f} acc={res[role]['pixel_acc']:.4f} "
              f"native mIoU={res[role]['native_360x480']['miou']:.4f}")
    return res


def experiments_table(runs, final, baseline):
    """One row per run; every value is read from results/ files."""
    test = load_json(os.path.join(RES, "test_metrics.json"))
    timing = pd.read_csv(os.path.join(RES, "timing_all.csv"))
    rows = []
    for run in runs:
        s = load_json(os.path.join(RES, run, "summary.json"))
        c = load_json(os.path.join(RES, run, "config.json"))
        v = load_json(os.path.join(RES, run, "val_metrics.json"))
        h, w = c["data"]["size"]
        t = timing[(timing["weights_from_run"] == run) & (timing["H"] == h) & (timing["W"] == w)].iloc[0]
        role = "final" if run == final else "baseline" if run == baseline else None
        te = test[role] if role else None
        rows.append({
            "run": run, "role": role or "", "description": c["description"],
            "model": c["model"]["arch"] + ("/" + c["model"]["encoder"] if "encoder" in c["model"] else ""),
            "pretrained": bool(c["model"].get("encoder_weights")), "params": s["params_total"],
            "resolution": f"{h}x{w}", "loss": c["loss"]["type"], "augment": c["data"]["augment"],
            "epochs_planned": s["epochs_planned"], "epochs_run": s["epochs_run"],
            "best_epoch": s["best_epoch"], "stopped_early": s["stopped_early"],
            "train_time_s": s["train_seconds_total"], "train_time_min": round(s["train_seconds_total"] / 60, 2),
            "val_miou": v["miou"], "val_pixel_acc": v["pixel_acc"], "val_miou_native_360x480": v["native_360x480"]["miou"],
            "test_miou": te["miou"] if te else "", "test_pixel_acc": te["pixel_acc"] if te else "",
            "test_miou_native_360x480": te["native_360x480"]["miou"] if te else "",
            "inference_ms_mean": t["mean_ms"], "inference_ms_std": t["std_ms"], "fps": t["fps"],
            "device": s["device"]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "experiments_table.csv"), index=False)
    print(df[["run", "params", "resolution", "epochs_run", "train_time_min", "val_miou", "test_miou",
              "inference_ms_mean"]].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--size", type=int, nargs=2, default=None)
    ap.add_argument("--final")
    ap.add_argument("--baseline")
    ap.add_argument("--recheck", action="store_true")
    ap.add_argument("--table", nargs="+")
    a = ap.parse_args()
    if a.table:
        experiments_table(a.table, a.final, a.baseline)
    elif a.final:
        final_test(a.final, a.baseline, a.recheck)
    else:
        assert a.split == "val" or a.size is None
        out, df = evaluate_run(a.run, a.split, a.size)
        tag = f"{a.split}_metrics" + (f"_at_{a.size[0]}x{a.size[1]}" if a.size else "")
        save_json(out, os.path.join(RES, a.run, f"{tag}.json"))
        print(f"{a.run} {a.split} size={out['eval_resolution_hw']}: mIoU={out['miou']:.4f} "
              f"acc={out['pixel_acc']:.4f} native mIoU={out['native_360x480']['miou']:.4f}")
