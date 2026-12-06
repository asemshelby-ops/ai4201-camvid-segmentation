"""Shared helpers: constants, seeding, config I/O, time-budget logging.

AI4201 Project #16 - Road-scene semantic segmentation with CamVid.
"""
import csv
import json
import os
import random
import time
from datetime import datetime, timezone

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT_DEFAULT = os.path.join(ROOT, "data", "SegNet-Tutorial", "CamVid")

# 11-class SegNet split of CamVid. Label 11 = void (ignored everywhere).
CLASSES = ["Sky", "Building", "Pole", "Road", "Pavement", "Tree",
           "SignSymbol", "Fence", "Car", "Pedestrian", "Bicyclist"]
NUM_CLASSES = 11
VOID = 11
# Standard SegNet/CamVid colour palette (RGB); last entry is void.
PALETTE = np.array([
    [128, 128, 128],  # Sky
    [128, 0, 0],      # Building
    [192, 192, 128],  # Pole
    [128, 64, 128],   # Road
    [60, 40, 222],    # Pavement
    [128, 128, 0],    # Tree
    [192, 128, 128],  # SignSymbol
    [64, 64, 128],    # Fence
    [64, 0, 128],     # Car
    [64, 64, 0],      # Pedestrian
    [0, 128, 192],    # Bicyclist
    [0, 0, 0],        # Void
], dtype=np.uint8)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

TIME_BUDGET_SECONDS = 2 * 3600 + 15 * 60  # 2h15m of total training wall-clock
TIME_LOG = os.path.join(ROOT, "logs", "time_log.csv")


def seed_everything(seed: int = 42) -> None:
    """Seed python, numpy and torch (CPU + CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def worker_init_fn(worker_id: int) -> None:
    """Seed each DataLoader worker from the loader generator's base seed."""
    s = torch.initial_seed() % 2 ** 32
    random.seed(s)
    np.random.seed(s)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup_threads() -> int:
    """On CPU use every core for intra-op parallelism."""
    n = os.cpu_count() or 1
    if not torch.cuda.is_available():
        torch.set_num_threads(n)
    return n


def load_json(path):
    with open(path) as f:
        return json.load(f)


def save_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log_time(item: str, category: str, seconds: float, note: str = "",
             path: str = TIME_LOG) -> float:
    """Append one row to logs/time_log.csv and return the cumulative budget used.

    Every activity that trains a model (probes, runs, smoke/overfit tests,
    the notebook smoke run) is charged against the 2h15m budget.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cum = 0.0
    if os.path.exists(path):
        with open(path) as f:
            for row in csv.DictReader(f):
                cum = float(row["cumulative_seconds"])
    cum += seconds
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp_utc", "item", "category", "seconds",
                        "cumulative_seconds", "budget_seconds",
                        "remaining_seconds", "note"])
        w.writerow([now_utc(), item, category, f"{seconds:.1f}", f"{cum:.1f}",
                    TIME_BUDGET_SECONDS, f"{TIME_BUDGET_SECONDS - cum:.1f}", note])
    return cum


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.seconds = time.perf_counter() - self.t0


def colorize(mask: np.ndarray) -> np.ndarray:
    """Map a label mask (0..11) to an RGB image with the CamVid palette."""
    return PALETTE[np.clip(mask, 0, VOID)]


def denormalize(img_chw: np.ndarray) -> np.ndarray:
    """Undo ImageNet normalisation; returns HxWx3 float image in [0,1]."""
    x = img_chw.transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(x, 0, 1)
