"""Consistency check: every number written in the hand-off documents must be
traceable to a file produced by the code (results/, logs/, configs/).

    python src/check_handoff.py            # checks HANDOFF.md, ERROR_FACTS.md, EXPERIMENTS.md, README.md
Output: logs/consistency_check.txt ; exit code 1 if any number is unmatched.

Method: collect every numeric value found in results/**/*.json|csv, logs/*.csv|txt,
configs/*.json and requirements.txt (the "pool"). A number in a document
matches if it equals a pool value p - or p*100 (percent), p/60 (minutes),
p/1e6 (millions) - after rounding p to the number of decimals shown in the document.
Integers below 1000 are not checked (section numbers, class counts, resolutions...).
"""
import csv
import glob
import json
import os
import re
import sys

from utils import ROOT

DOCS = ["HANDOFF.md", "ERROR_FACTS.md", "EXPERIMENTS.md", "README.md"]
NUM = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?(?![\w]|\.\d)")
# Constants that are definitions rather than measurements (reason given for each).
WHITELIST = {
    "8100": "time budget in seconds (2h15m) - definition",
    "1000": "definition of FPS = 1000 / ms",
    "2015": "publication year in a method citation",
    "4201": "course code AI4201",
}


def walk(o, pool):
    if isinstance(o, bool):
        return
    if isinstance(o, (int, float)):
        pool.add(float(o))
    elif isinstance(o, str):
        for t in NUM.findall(o):
            try:
                pool.add(float(t.replace(",", "")))
            except ValueError:
                pass
    elif isinstance(o, dict):
        for v in o.values():
            walk(v, pool)
    elif isinstance(o, (list, tuple)):
        for v in o:
            walk(v, pool)


def build_pool():
    pool = set()
    for p in glob.glob(os.path.join(ROOT, "results", "**", "*.json"), recursive=True) + \
            glob.glob(os.path.join(ROOT, "configs", "*.json")):
        walk(json.load(open(p)), pool)
    for p in glob.glob(os.path.join(ROOT, "results", "**", "*.csv"), recursive=True) + \
            glob.glob(os.path.join(ROOT, "logs", "*.csv")):
        with open(p) as f:
            for row in csv.reader(f):
                walk(row, pool)
    for p in glob.glob(os.path.join(ROOT, "logs", "*.txt")) + \
            glob.glob(os.path.join(ROOT, "results", "*.txt")) + [os.path.join(ROOT, "requirements.txt")]:
        if os.path.basename(p) == "consistency_check.txt":
            continue
        walk(open(p).read(), pool)
    return pool


def matches(tok, pool):
    s = tok.replace(",", "").lstrip("+")
    try:
        v = float(s)
    except ValueError:
        return True
    dec = len(s.split(".")[1].split("e")[0].split("E")[0]) if "." in s else 0
    tol = 0.5 * 10 ** (-dec) + 1e-9
    for p in pool:
        cands = [p, -p]
        if abs(p) <= 1:
            cands += [p * 100, -p * 100]          # fraction written as a percentage
        if p > 60:
            cands.append(p / 60)                   # seconds written as minutes
        if p > 1e5:
            cands.append(p / 1e6)                  # kB written as GB
        if any(abs(q - v) <= tol for q in cands):
            return True
    return False


def key_facts():
    """Independently recompute the headline numbers from the rawest stored data
    (confusion matrices, per-epoch CSVs, timing CSV, time log) and return the
    exact strings that must appear in HANDOFF.md."""
    import numpy as np
    import pandas as pd
    from metrics import metrics_from_confusion
    from utils import CLASSES
    facts = []
    test = json.load(open(os.path.join(ROOT, "results", "test_metrics.json")))
    for role in ["final", "baseline"]:
        t = test[role]
        m = metrics_from_confusion(np.array(t["confusion_matrix"]))
        facts += [(f"test mIoU {role}", f"{m['miou']:.4f}"), (f"test pixel acc {role}", f"{m['pixel_acc']:.4f}")]
        facts += [(f"test IoU {role} {c}", f"{v:.4f}") for c, v in zip(CLASSES, m["per_class_iou"])]
        facts += [(f"test recall {role} {c}", f"{v:.4f}") for c, v in zip(CLASSES, m["per_class_recall"])]
        mn = metrics_from_confusion(np.array(t["native_360x480"]["confusion_matrix"]))
        facts.append((f"test native mIoU {role}", f"{mn['miou']:.4f}"))
    runs = sorted(d for d in os.listdir(os.path.join(ROOT, "results"))
                  if os.path.exists(os.path.join(ROOT, "results", d, "val_metrics.json")) and d.startswith("R"))
    for r in runs:
        e = pd.read_csv(os.path.join(ROOT, "logs", f"{r}_epochs.csv"))
        v = json.load(open(os.path.join(ROOT, "results", r, "val_metrics.json")))
        m = metrics_from_confusion(np.array(v["confusion_matrix"]))
        assert abs(m["miou"] - e["val_miou"].max()) < 1e-12, f"{r}: best-checkpoint val mIoU != max of epoch log"
        facts += [(f"{r} val mIoU (recomputed from confusion matrix = max of epoch log)", f"{m['miou']:.4f}"),
                  (f"{r} val pixel acc", f"{m['pixel_acc']:.4f}"),
                  (f"{r} train seconds (sum of epoch seconds)", f"{e['epoch_seconds'].sum():.0f}"),
                  (f"{r} epochs run", f"| {len(e)} |"), (f"{r} best epoch", f"{int(e.loc[e['val_miou'].idxmax(), 'epoch'])}")]
        facts += [(f"{r} val IoU {c}", f"{x:.4f}") for c, x in zip(CLASSES, m["per_class_iou"])]
    rvt = pd.read_csv(os.path.join(ROOT, "results", "resolution_vs_time.csv"))
    for _, row in rvt.iterrows():
        facts += [(f"inference ms {row['resolution']}", f"{row['mean_ms']:.1f} +- {row['std_ms']:.1f}"),
                  (f"FPS {row['resolution']}", f"{1000 / row['mean_ms']:.1f}")]
    tl = pd.read_csv(os.path.join(ROOT, "logs", "time_log.csv"))
    facts.append(("total budget seconds (sum of ledger rows)", f"{tl['seconds'].sum():.0f} s"))
    info = json.load(open(os.path.join(ROOT, "results", "model_info.json")))
    facts += [(f"params {k}", f"{v['params_total']:,}") for k, v in info.items()]
    # Independent recomputation of GPU run R5 (if present in results/R5_*)
    r5_val_p = os.path.join(ROOT, "results", "R5_val_metrics.json")
    r5_test_p = os.path.join(ROOT, "results", "R5_test_metrics.json")
    r5_ep_p = os.path.join(ROOT, "results", "R5_epochs.csv")
    r5_gpu_p = os.path.join(ROOT, "results", "R5_gpu_timing.csv")
    if all(os.path.exists(p) for p in [r5_val_p, r5_test_p, r5_ep_p, r5_gpu_p]):
        e5 = pd.read_csv(r5_ep_p)
        v5 = json.load(open(r5_val_p))
        m5v = metrics_from_confusion(np.array(v5["confusion_matrix"]))
        assert abs(m5v["miou"] - e5["val_miou"].max()) < 1e-12, "R5: best-checkpoint val mIoU != max of epoch log"
        facts += [
            ("R5 val mIoU (recomputed from confusion matrix = max of epoch log)", f"{m5v['miou']:.4f}"),
            ("R5 val pixel acc", f"{m5v['pixel_acc']:.4f}"),
            ("R5 train seconds (sum of epoch seconds)", f"{e5['epoch_seconds'].sum():.0f}"),
            ("R5 epochs run", f"| {len(e5)} |"),
            ("R5 best epoch", f"{int(e5.loc[e5['val_miou'].idxmax(), 'epoch'])}"),
        ]
        facts += [(f"R5 val IoU {c}", f"{x:.4f}") for c, x in zip(CLASSES, m5v["per_class_iou"])]
        t5 = json.load(open(r5_test_p))
        m5t = metrics_from_confusion(np.array(t5["confusion_matrix"]))
        facts += [
            ("R5 test mIoU", f"{m5t['miou']:.4f}"),
            ("R5 test pixel acc", f"{m5t['pixel_acc']:.4f}"),
            ("R5 test mean recall", f"{m5t['mean_recall']:.4f}"),
        ]
        facts += [(f"R5 test IoU {c}", f"{x:.4f}") for c, x in zip(CLASSES, m5t["per_class_iou"])]
        facts += [(f"R5 test recall {c}", f"{x:.4f}") for c, x in zip(CLASSES, m5t["per_class_recall"])]
        gt = pd.read_csv(r5_gpu_p)
        for _, row in gt.iterrows():
            facts += [
                (f"R5 GPU FP32 ms {row['resolution']}", f"{row['mean_ms']:.1f} +- {row['std_ms']:.1f}"),
                (f"R5 GPU FP32 FPS {row['resolution']}", f"{1000 / row['mean_ms']:.1f}"),
                (f"R5 GPU FP16 ms {row['resolution']}", f"{row['fp16_mean_ms']:.1f} +- {row['fp16_std_ms']:.1f}"),
                (f"R5 GPU FP16 FPS {row['resolution']}", f"{1000 / row['fp16_mean_ms']:.1f}"),
            ]
    return facts


def clean(line):
    line = re.sub(r"\d{4}-\d{2}-\d{2}(T[\d:]+Z?)?", " ", line)        # dates / timestamps
    line = re.sub(r"https?://\S+", " ", line)                           # URLs
    line = re.sub(r"\b[0-9a-f]{40}\b", " ", line)                       # commit hashes
    line = re.sub(r"\b\d+\.\d+\.\d+[\w.+]*", " ", line)                 # version strings
    line = re.sub(r"\b\d+\s?[xX×]\s?\d+(\s?[xX×]\s?\d+)?\b", " ", line)  # 240x320, 3x240x320
    line = re.sub(r"\b[A-Za-z_]+\d+[\w.]*", " ", line)                  # R1, resnet18, file names
    return line


def main():
    pool = build_pool()
    out, bad, n = [f"pool size: {len(pool)} distinct numeric values from results/, logs/, configs/, requirements.txt"], 0, 0
    for doc in DOCS:
        path = os.path.join(ROOT, doc)
        if not os.path.exists(path):
            out.append(f"{doc}: MISSING")
            continue
        nd, bd = 0, 0
        for ln, line in enumerate(open(path), 1):
            for tok in NUM.findall(clean(line)):
                s = tok.replace(",", "").lstrip("+-")
                is_int = re.fullmatch(r"\d+", s) is not None
                if is_int and int(s) < 1000:
                    continue                      # small integers are structural, not measurements
                nd += 1
                if s in WHITELIST or matches(tok, pool):
                    continue
                bd += 1
                out.append(f"UNMATCHED {doc}:{ln}: {tok!r}  | {line.strip()[:110]}")
        out.append(f"{doc}: {nd} numbers checked, {bd} unmatched")
        n += nd
        bad += bd
    hand = open(os.path.join(ROOT, "HANDOFF.md")).read()
    facts = key_facts()
    miss = [(k, v) for k, v in facts if v not in hand]
    for k, v in miss:
        out.append(f"KEY FACT MISSING in HANDOFF.md: {k} = {v}")
    out.append(f"key facts independently recomputed from confusion matrices / epoch logs / timing / ledger: "
               f"{len(facts)} checked, {len(miss)} missing from HANDOFF.md")
    bad += len(miss)
    out.append("whitelisted constants: " + "; ".join(f"{k} ({v})" for k, v in WHITELIST.items()))
    out.append(f"TOTAL: {n} numbers checked + {len(facts)} key facts, {bad} problems -> {'CONSISTENCY CHECK PASSED' if bad == 0 else 'FAILED'}")
    with open(os.path.join(ROOT, "logs", "consistency_check.txt"), "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(l for l in out if not l.startswith("pool")))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
