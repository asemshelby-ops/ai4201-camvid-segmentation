"""Derived comparison tables for the error analysis (everything from results/ files).

    python src/analysis.py --runs R0 R1 R2 R3 --final R1 --baseline R0 \
        --pairs R1:R0 R2:R1 R3:R1
writes
    results/val_per_class_all_runs.csv   per-class val IoU / recall / native IoU of every run
    results/val_per_class_deltas.csv     per-class differences for each requested pair A:B (A minus B)
    results/top_confusions.csv           largest off-diagonal entries of the TEST confusion matrix (final model)
    results/error_summary.json           worst classes, top confusions, headline deltas
"""
import argparse
import os

import numpy as np
import pandas as pd

from utils import CLASSES, ROOT, load_json, save_json

RES = os.path.join(ROOT, "results")


def main(runs, final, baseline, pairs):
    val = {r: load_json(os.path.join(RES, r, "val_metrics.json")) for r in runs}
    stats = pd.read_csv(os.path.join(RES, "class_stats.csv"))
    tr = stats[stats["split"] == "train"].set_index("class")["pct_of_labelled_pixels"]
    rows = []
    for c in CLASSES:
        r = {"class": c, "train_pct_of_labelled_pixels": tr[c]}
        for run in runs:
            r[f"{run}_iou"] = val[run]["per_class_iou"][c]
            r[f"{run}_recall"] = val[run]["per_class_recall"][c]
            r[f"{run}_iou_native"] = val[run]["native_360x480"]["per_class_iou"][c]
        rows.append(r)
    m = {"class": "MEAN (mIoU / mean recall)", "train_pct_of_labelled_pixels": np.nan}
    for run in runs:
        m[f"{run}_iou"] = val[run]["miou"]
        m[f"{run}_recall"] = val[run]["mean_recall"]
        m[f"{run}_iou_native"] = val[run]["native_360x480"]["miou"]
    pd.DataFrame(rows + [m]).to_csv(os.path.join(RES, "val_per_class_all_runs.csv"), index=False)

    drows = []
    for c in CLASSES + ["MEAN"]:
        r = {"class": c}
        for a, b in pairs:
            for key, tag in [("per_class_iou", "iou"), ("per_class_recall", "recall")]:
                if c == "MEAN":
                    va, vb = (val[a]["miou"], val[b]["miou"]) if tag == "iou" else \
                        (val[a]["mean_recall"], val[b]["mean_recall"])
                else:
                    va, vb = val[a][key][c], val[b][key][c]
                r[f"{a}_minus_{b}_{tag}"] = va - vb
            na = val[a]["native_360x480"]["miou"] if c == "MEAN" else val[a]["native_360x480"]["per_class_iou"][c]
            nb = val[b]["native_360x480"]["miou"] if c == "MEAN" else val[b]["native_360x480"]["per_class_iou"][c]
            r[f"{a}_minus_{b}_iou_native"] = na - nb
        drows.append(r)
    deltas = pd.DataFrame(drows)
    deltas.to_csv(os.path.join(RES, "val_per_class_deltas.csv"), index=False)

    test = load_json(os.path.join(RES, "test_metrics.json"))
    mat = np.array(test["final"]["confusion_matrix"], dtype=np.float64)
    row_sum = mat.sum(axis=1, keepdims=True)
    norm = np.divide(100.0 * mat, row_sum, out=np.zeros_like(mat), where=row_sum > 0)
    conf = []
    for i, g in enumerate(CLASSES):
        for j, p in enumerate(CLASSES):
            if i != j:
                conf.append({"gt_class": g, "predicted_as": p, "pct_of_gt_pixels": norm[i, j],
                             "pixels": int(mat[i, j])})
    conf = pd.DataFrame(conf).sort_values("pct_of_gt_pixels", ascending=False).reset_index(drop=True)
    conf.head(20).to_csv(os.path.join(RES, "top_confusions.csv"), index=False)

    fin = test["final"]
    order = sorted(CLASSES, key=lambda c: fin["per_class_iou"][c])
    summary = {
        "final_run": final, "baseline_run": baseline,
        "test_worst3_classes_by_iou": [{"class": c, "iou": fin["per_class_iou"][c],
                                        "recall": fin["per_class_recall"][c]} for c in order[:3]],
        "test_best3_classes_by_iou": [{"class": c, "iou": fin["per_class_iou"][c]} for c in order[::-1][:3]],
        "test_top5_confusions_row_normalized": conf.head(5).to_dict("records"),
        "test_top5_confusions_by_pixel_count": conf.sort_values("pixels", ascending=False).head(5).to_dict("records"),
        "val_pair_deltas_miou": {f"{a}_minus_{b}": val[a]["miou"] - val[b]["miou"] for a, b in pairs},
        "val_pair_deltas_pixel_acc": {f"{a}_minus_{b}": val[a]["pixel_acc"] - val[b]["pixel_acc"] for a, b in pairs},
        "val_pair_deltas_miou_native": {f"{a}_minus_{b}": val[a]["native_360x480"]["miou"] - val[b]["native_360x480"]["miou"]
                                        for a, b in pairs},
    }
    base = test["baseline"]
    summary["test_final_minus_baseline"] = {
        "miou": fin["miou"] - base["miou"], "pixel_acc": fin["pixel_acc"] - base["pixel_acc"],
        "mean_recall": fin["mean_recall"] - base["mean_recall"],
        "miou_native_360x480": fin["native_360x480"]["miou"] - base["native_360x480"]["miou"],
        "pixel_acc_native_360x480": fin["native_360x480"]["pixel_acc"] - base["native_360x480"]["pixel_acc"]}
    summary["test_minus_val_miou"] = {final: fin["miou"] - val[final]["miou"],
                                      baseline: base["miou"] - val[baseline]["miou"]}
    summary["train_pct_labelled_pixels_three_largest_classes(Road,Building,Sky)"] = float(tr[["Road", "Building", "Sky"]].sum())
    summary["train_pct_labelled_pixels_four_rarest_classes(Pole,SignSymbol,Pedestrian,Bicyclist)"] = \
        float(tr[["Pole", "SignSymbol", "Pedestrian", "Bicyclist"]].sum())
    save_json(summary, os.path.join(RES, "error_summary.json"))
    print(deltas.round(4).to_string(index=False))
    print(conf.head(8).round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--final", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--pairs", nargs="+", required=True, help="A:B means A minus B")
    a = ap.parse_args()
    main(a.runs, a.final, a.baseline, [tuple(p.split(":")) for p in a.pairs])
