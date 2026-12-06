"""CamVid (11-class SegNet split) dataset, loaders, integrity check, class stats.

Usage:
    python src/data.py --check     # logs/data_check.txt, results/class_stats.csv,
                                   # results/class_weights.json
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from utils import (CLASSES, DATA_ROOT_DEFAULT, IMAGENET_MEAN, IMAGENET_STD,
                   NUM_CLASSES, ROOT, VOID, save_json, worker_init_fn)

SPLIT_DIRS = {"train": ("train", "trainannot"), "val": ("val", "valannot"),
              "test": ("test", "testannot")}
EXPECTED_COUNTS = {"train": 367, "val": 101, "test": 233}


def list_split(root, split):
    img_dir, ann_dir = SPLIT_DIRS[split]
    names = sorted(f for f in os.listdir(os.path.join(root, img_dir)) if f.endswith(".png"))
    return [(os.path.join(root, img_dir, n), os.path.join(root, ann_dir, n)) for n in names]


class CamVid(Dataset):
    """CamVid split held in RAM at native resolution (360x480).

    * images are resized BILINEAR, masks NEAREST, to `size` = (H, W)
    * ImageNet normalisation
    * train-only augmentation applied identically to image and mask:
      horizontal flip (p=0.5), mild random scale in [1, scale_max] followed by
      a random crop back to (H, W), and mild colour jitter (image only:
      brightness / contrast / saturation factors in [1-j, 1+j]).

    Augmentation randomness is derived from (seed, epoch, index), so it is
    identical regardless of the number of workers and across crash/resume.
    """

    def __init__(self, root, split, size, augment=False, seed=42, limit=None,
                 scale_max=1.25, jitter=0.2, return_native_mask=False):
        self.items = list_split(root, split)
        if limit:
            self.items = self.items[:limit]
        self.size = tuple(size)
        self.augment = augment
        self.seed = seed
        self.epoch = 0
        self.scale_max = scale_max
        self.jitter = jitter
        self.return_native_mask = return_native_mask
        self.images = [np.array(Image.open(i).convert("RGB")) for i, _ in self.items]
        self.masks = [np.array(Image.open(m)) for _, m in self.items]

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        H, W = self.size
        img = Image.fromarray(self.images[idx])
        mask = Image.fromarray(self.masks[idx])
        if self.augment:
            rng = np.random.default_rng([self.seed, self.epoch, idx])
            s = rng.uniform(1.0, self.scale_max)
            sh, sw = int(round(H * s)), int(round(W * s))
            img = img.resize((sw, sh), Image.BILINEAR)
            mask = mask.resize((sw, sh), Image.NEAREST)
            top = int(rng.integers(0, sh - H + 1))
            left = int(rng.integers(0, sw - W + 1))
            img = np.asarray(img)[top:top + H, left:left + W]
            mask = np.asarray(mask)[top:top + H, left:left + W]
            if rng.random() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
            x = img.astype(np.float32) / 255.0
            j = self.jitter
            x = x * rng.uniform(1 - j, 1 + j)                      # brightness
            m = x.mean()
            x = (x - m) * rng.uniform(1 - j, 1 + j) + m            # contrast
            g = x.mean(axis=2, keepdims=True)
            x = (x - g) * rng.uniform(1 - j, 1 + j) + g            # saturation
            x = np.clip(x, 0.0, 1.0)
        else:
            x = np.asarray(img.resize((W, H), Image.BILINEAR), dtype=np.float32) / 255.0
            mask = np.asarray(mask.resize((W, H), Image.NEAREST))
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).float()
        y = torch.from_numpy(np.array(mask, dtype=np.int64))  # copy -> writable tensor
        if self.return_native_mask:
            return x, y, torch.from_numpy(self.masks[idx]).long(), idx
        return x, y


def make_loader(ds, batch_size, shuffle, seed=42, num_workers=0):
    """DataLoader with a seeded generator and worker_init_fn."""
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g,
                      num_workers=num_workers, worker_init_fn=worker_init_fn,
                      drop_last=False, pin_memory=torch.cuda.is_available())


def median_frequency_weights(train_masks):
    """Median-frequency balancing (Eigen & Fergus 2015, used by SegNet).

    freq(c) = pixels of c / total pixels of the images in which c
    is present;  weight(c) = median(freq) / freq(c).
    """
    pix = np.zeros(NUM_CLASSES)
    img_pix = np.zeros(NUM_CLASSES)
    for m in train_masks:
        cnt = np.bincount(m.ravel(), minlength=NUM_CLASSES + 1)[:NUM_CLASSES]
        pix += cnt
        img_pix += (cnt > 0) * m.size
    freq = pix / img_pix
    return np.median(freq) / freq, freq


def check_and_stats(root=DATA_ROOT_DEFAULT):
    """Verify the dataset and write class statistics (native 360x480 labels)."""
    import pandas as pd
    lines, rows, ok = [f"CamVid root: {root}"], [], True
    train_masks = None
    for split in ["train", "val", "test"]:
        items = list_split(root, split)
        n_ok = len(items) == EXPECTED_COUNTS[split]
        ok &= n_ok
        lines.append(f"[{split}] images={len(items)} expected={EXPECTED_COUNTS[split]} "
                     f"-> {'OK' if n_ok else 'FAIL'}")
        sizes, vals, bad, masks = set(), set(), 0, []
        counts = np.zeros(NUM_CLASSES + 1, dtype=np.int64)
        for ip, mp in items:
            if not os.path.exists(mp):
                bad += 1
                continue
            im, m = Image.open(ip), Image.open(mp)
            if im.size != m.size:
                bad += 1
            sizes.add(im.size)
            a = np.array(m)
            vals |= set(np.unique(a).tolist())
            counts += np.bincount(a.ravel(), minlength=256)[:NUM_CLASSES + 1] \
                if a.max() <= VOID else 0
            masks.append(a)
        vals_ok = vals <= set(range(VOID + 1))
        ok &= (bad == 0) and vals_ok
        lines.append(f"[{split}] image/mask missing-or-size-mismatch={bad} -> "
                     f"{'OK' if bad == 0 else 'FAIL'}")
        lines.append(f"[{split}] distinct (W,H) sizes={sorted(sizes)}")
        lines.append(f"[{split}] mask values={sorted(vals)} within 0..11 -> "
                     f"{'OK' if vals_ok else 'FAIL'}")
        total, valid = counts.sum(), counts[:NUM_CLASSES].sum()
        lines.append(f"[{split}] total pixels={total} void pixels={counts[VOID]} "
                     f"({100 * counts[VOID] / total:.4f}%)")
        for c in range(NUM_CLASSES + 1):
            rows.append({"split": split, "class_id": c,
                         "class": CLASSES[c] if c < NUM_CLASSES else "Void",
                         "pixels": int(counts[c]),
                         "pct_of_all_pixels": 100 * counts[c] / total,
                         "pct_of_labelled_pixels": (100 * counts[c] / valid) if c < NUM_CLASSES else np.nan})
        if split == "train":
            train_masks = masks
    lines.append(f"OVERALL: {'ALL CHECKS PASSED' if ok else 'CHECKS FAILED'}")
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "logs", "data_check.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results", "class_stats.csv"), index=False)
    w, freq = median_frequency_weights(train_masks)
    save_json({"method": "median-frequency balancing on the TRAIN split, native 360x480 labels: "
                         "freq(c)=pixels(c)/pixels of images containing c; weight(c)=median(freq)/freq(c)",
               "classes": CLASSES, "freq": freq.tolist(), "weights": w.tolist()},
              os.path.join(ROOT, "results", "class_weights.json"))
    print("\n".join(lines))
    assert ok, "dataset check failed"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--root", default=DATA_ROOT_DEFAULT)
    args = ap.parse_args()
    if args.check:
        check_and_stats(args.root)
