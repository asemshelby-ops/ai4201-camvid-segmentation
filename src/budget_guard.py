"""Exit 0 only if an optional run still fits the training budget.

    python src/budget_guard.py --like R1 --epochs 18 --reserve 300
Needed = epochs * (mean epoch seconds of run --like) * 1.08 + reserve (seconds kept for the notebook smoke run).
"""
import argparse
import csv
import os
import sys

from utils import ROOT, TIME_BUDGET_SECONDS, TIME_LOG, load_json

ap = argparse.ArgumentParser()
ap.add_argument("--like", required=True)
ap.add_argument("--epochs", type=int, required=True)
ap.add_argument("--reserve", type=float, default=300)
a = ap.parse_args()
used = float(list(csv.DictReader(open(TIME_LOG)))[-1]["cumulative_seconds"])
per = load_json(os.path.join(ROOT, "results", a.like, "summary.json"))["mean_epoch_seconds"]
need = a.epochs * per * 1.08 + a.reserve
left = TIME_BUDGET_SECONDS - used
ok = left >= need
msg = (f"budget guard: used {used:.0f}s, left {left:.0f}s, optional run needs ~{need:.0f}s "
       f"({a.epochs} x {per:.1f}s x 1.08 + {a.reserve:.0f}s reserve) -> {'RUN' if ok else 'SKIP'}")
print(msg)
open(os.path.join(ROOT, "logs", "budget_guard.txt"), "a").write(msg + "\n")
sys.exit(0 if ok else 1)
