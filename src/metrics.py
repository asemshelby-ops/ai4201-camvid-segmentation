"""Segmentation metrics from a confusion matrix accumulated over a whole split.

Rows = ground truth, columns = prediction. Void pixels (label 11) are dropped
before accumulation, so they affect neither the loss nor any metric.

Usage:
    python src/metrics.py --test      # unit test -> logs/metric_test.txt
"""
import argparse
import os

import numpy as np
import torch

from utils import CLASSES, NUM_CLASSES, ROOT, VOID


class ConfusionMatrix:
    def __init__(self, num_classes=NUM_CLASSES, ignore_index=VOID):
        self.n = num_classes
        self.ignore = ignore_index
        self.mat = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, target, pred):
        """target, pred: integer tensors/arrays of identical shape."""
        if isinstance(target, torch.Tensor):
            target = target.detach().cpu().numpy()
        if isinstance(pred, torch.Tensor):
            pred = pred.detach().cpu().numpy()
        t, p = target.reshape(-1), pred.reshape(-1)
        keep = t != self.ignore
        idx = t[keep].astype(np.int64) * self.n + p[keep].astype(np.int64)
        self.mat += np.bincount(idx, minlength=self.n ** 2).reshape(self.n, self.n)

    def compute(self):
        return metrics_from_confusion(self.mat)


def metrics_from_confusion(mat):
    """Per-class IoU / recall, mIoU over all classes, global pixel accuracy.

    IoU_c = TP / (TP + FP + FN); recall_c = TP / (TP + FN).
    A class with no ground-truth and no predicted pixels has IoU = NaN and is
    skipped by nanmean (does not happen on the full CamVid splits).
    """
    mat = np.asarray(mat, dtype=np.float64)
    tp = np.diag(mat)
    gt = mat.sum(axis=1)
    pr = mat.sum(axis=0)
    union = gt + pr - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, tp / union, np.nan)
        recall = np.where(gt > 0, tp / gt, np.nan)
    return {
        "miou": float(np.nanmean(iou)),
        "pixel_acc": float(tp.sum() / mat.sum()) if mat.sum() > 0 else float("nan"),
        "mean_recall": float(np.nanmean(recall)),
        "per_class_iou": [float(v) for v in iou],
        "per_class_recall": [float(v) for v in recall],
    }


def image_miou(target, pred, num_classes=NUM_CLASSES, ignore_index=VOID):
    """mIoU of a single image over the classes present in its GT or prediction."""
    cm = ConfusionMatrix(num_classes, ignore_index)
    cm.update(target, pred)
    return cm.compute()["miou"]


def _unit_test():
    """Hand-made 3-class example with IoUs worked out by hand.

    target = [0 0 1 1 2 2 V V]   (V = void, must be ignored)
    pred   = [0 1 1 1 2 0 2 0]
    class 0: TP=1 FP=1 FN=1 -> IoU 1/3,  recall 1/2
    class 1: TP=2 FP=1 FN=0 -> IoU 2/3,  recall 1
    class 2: TP=1 FP=0 FN=1 -> IoU 1/2,  recall 1/2
    mIoU = (1/3 + 2/3 + 1/2)/3 = 0.5 ; pixel acc = 4/6
    """
    out = []
    V = 3
    t = np.array([0, 0, 1, 1, 2, 2, V, V])
    p = np.array([0, 1, 1, 1, 2, 0, 2, 0])
    cm = ConfusionMatrix(num_classes=3, ignore_index=V)
    cm.update(t[:4], p[:4])            # accumulate in two "batches"
    cm.update(torch.tensor(t[4:]), torch.tensor(p[4:]))
    m = cm.compute()
    exp_iou, exp_rec = [1 / 3, 2 / 3, 1 / 2], [0.5, 1.0, 0.5]
    out.append(f"confusion matrix (rows=GT, cols=pred):\n{cm.mat}")
    out.append(f"per-class IoU    got={np.round(m['per_class_iou'], 6).tolist()} expected={np.round(exp_iou, 6).tolist()}")
    out.append(f"per-class recall got={m['per_class_recall']} expected={exp_rec}")
    out.append(f"mIoU got={m['miou']:.6f} expected=0.500000")
    out.append(f"pixel acc got={m['pixel_acc']:.6f} expected={4 / 6:.6f}")
    assert np.allclose(m["per_class_iou"], exp_iou)
    assert np.allclose(m["per_class_recall"], exp_rec)
    assert abs(m["miou"] - 0.5) < 1e-12 and abs(m["pixel_acc"] - 4 / 6) < 1e-12
    assert cm.mat.sum() == 6, "void pixels must be ignored"
    # accumulation over the split differs from the mean of per-batch mIoUs
    a = ConfusionMatrix(3, V); a.update(t[:4], p[:4])
    b = ConfusionMatrix(3, V); b.update(t[4:], p[4:])
    per_batch = (a.compute()["miou"] + b.compute()["miou"]) / 2
    out.append(f"mean of per-batch mIoU = {per_batch:.6f} (differs from accumulated 0.5 -> "
               f"confirms metrics are NOT averaged per batch)")
    assert abs(per_batch - 0.5) > 1e-6
    # perfect prediction on the 11-class setting incl. void
    t11 = np.arange(12).repeat(5)
    p11 = np.where(t11 == VOID, 0, t11)
    c11 = ConfusionMatrix(); c11.update(t11, p11)
    m11 = c11.compute()
    out.append(f"11-class perfect prediction with void pixels: mIoU={m11['miou']:.6f} pixel_acc={m11['pixel_acc']:.6f}")
    assert m11["miou"] == 1.0 and m11["pixel_acc"] == 1.0
    out.append(f"single-image mIoU helper on the toy example = {image_miou(t, p, 3, V):.6f}")
    out.append("ALL METRIC TESTS PASSED")
    txt = "\n".join(out)
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    with open(os.path.join(ROOT, "logs", "metric_test.txt"), "w") as f:
        f.write(_unit_test.__doc__ + "\n" + txt + "\n")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    if ap.parse_args().test:
        _unit_test()
