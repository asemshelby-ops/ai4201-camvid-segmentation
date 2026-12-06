"""All figures. Every plotted number is read from results/ or logs/.

Usage:
    python src/figures.py data            # class_distribution.png, sample_data.png
    python src/figures.py architecture    # architecture.png (+ architecture_baseline.png)
    python src/figures.py curves --run R1 # <run>_curves.png
    python src/figures.py final --final R1 --baseline R0 --runs R0 R1 R2 R3
                                          # confusion matrix, qualitative, resolution/time, comparisons
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

from utils import (CLASSES, DATA_ROOT_DEFAULT, NUM_CLASSES, PALETTE, ROOT, VOID, colorize,
                   denormalize, load_json)

FIG = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")
LOGS = os.path.join(ROOT, "logs")
C_BLUE, C_ORANGE, C_GREEN, C_RED, C_GREY, C_PURPLE, C_TEAL = (
    "#2f6db5", "#e07b28", "#3b9a5b", "#c8443c", "#6b7280", "#7c3aed", "#0d9488"
)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 160, "savefig.bbox": "tight", "figure.facecolor": "white"})


def _save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    p = os.path.join(FIG, name)
    fig.savefig(p)
    plt.close(fig)
    print("saved", p)


def legend_handles(include_void=True):
    h = [Patch(facecolor=PALETTE[i] / 255.0, edgecolor="k", linewidth=0.4, label=CLASSES[i])
         for i in range(NUM_CLASSES)]
    if include_void:
        h.append(Patch(facecolor="k", edgecolor="k", label="Void (ignored)"))
    return h


# ----------------------------------------------------------------- data figs
def class_distribution():
    df = pd.read_csv(os.path.join(RES, "class_stats.csv"))
    df = df[df["class_id"] < NUM_CLASSES]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    x, w = np.arange(NUM_CLASSES), 0.27
    for k, (split, col) in enumerate([("train", C_BLUE), ("val", C_ORANGE), ("test", C_GREEN)]):
        v = df[df["split"] == split].sort_values("class_id")["pct_of_labelled_pixels"].values
        ax.bar(x + (k - 1) * w, v, w, label=f"{split}", color=col)
        if split == "train":
            for xi, vi in zip(x, v):
                ax.text(xi - w, vi * 1.08, f"{vi:.2f}", ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_yscale("log")
    ax.set_ylim(top=ax.get_ylim()[1] * 2.2)
    ax.set_xticks(x, CLASSES, rotation=30, ha="right")
    ax.set_ylabel("% of labelled (non-void) pixels, log scale")
    ax.set_title("CamVid 11-class pixel frequency per split (numbers = train %)")
    ax.legend(frameon=False, ncol=3)
    ax.grid(axis="y", alpha=0.3, which="both", linewidth=0.5)
    _save(fig, "class_distribution.png")


def sample_data(n=6):
    from data import CamVid
    ds = CamVid(DATA_ROOT_DEFAULT, "train", (360, 480), augment=False)
    idx = np.linspace(0, len(ds) - 1, n).round().astype(int)
    fig, axes = plt.subplots(2, n, figsize=(3.0 * n, 5.2))
    for j, i in enumerate(idx):
        axes[0, j].imshow(ds.images[i])
        axes[0, j].set_title(os.path.basename(ds.items[i][0]), fontsize=8)
        axes[1, j].imshow(colorize(ds.masks[i]))
        for a in axes[:, j]:
            a.set_axis_off()
    fig.legend(handles=legend_handles(), loc="lower center", ncol=6, frameon=False, fontsize=9)
    fig.suptitle("CamVid training samples (top) and colour-coded 11-class masks (bottom)", y=0.98)
    fig.subplots_adjust(wspace=0.03, hspace=0.08, bottom=0.14, top=0.90)
    _save(fig, "sample_data.png")


# -------------------------------------------------------------- architecture
def _shape(t):
    return "x".join(str(int(v)) for v in t.shape[1:])


def _box(ax, x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=color, edgecolor="#1f2937", linewidth=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.6)


def _arrow(ax, p0, p1, color="#1f2937", style="-|>", ls="-", rad=0.0, lw=1.2):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=11, color=color,
                                 linestyle=ls, linewidth=lw, connectionstyle=f"arc3,rad={rad}"))


def _draw_unet(ax, title, in_txt, enc, bott, dec, head_txt, out_txt, notes):
    """enc: list of (name, shape) top->bottom; dec: bottom->top, same length."""
    n = len(enc)
    W, H, gap = 3.3, 0.78, 0.42
    xe, xd = 0.4, 7.3
    ys = [(n - i) * (H + gap) for i in range(n)]
    yb = 0.0
    c_enc, c_dec, c_io, c_head = "#cfe1f5", "#d6efd9", "#f1f3f5", "#fde2c4"
    _box(ax, xe, ys[0] + H + gap, W, H, in_txt, c_io)
    _arrow(ax, (xe + W / 2, ys[0] + H + gap), (xe + W / 2, ys[0] + H))
    for i, (name, shp) in enumerate(enc):
        _box(ax, xe, ys[i], W, H, f"{name}\n{shp}", c_enc)
        if i + 1 < n:
            _arrow(ax, (xe + W / 2, ys[i]), (xe + W / 2, ys[i + 1] + H))
    xb = (xe + xd) / 2
    _box(ax, xb, yb, W, H, f"{bott[0]}\n{bott[1]}", "#b9cfe8")
    _arrow(ax, (xe + W / 2, ys[n - 1]), (xb, yb + H / 2), rad=0.25)   # encoder -> bottleneck
    for i, (name, shp) in enumerate(dec):          # dec[0] is the deepest block
        yi = ys[n - 1 - i]
        _box(ax, xd, yi, W, H, f"{name}\n{shp}", c_dec)
        if i == 0:
            _arrow(ax, (xb + W, yb + H / 2), (xd + W / 2, yi), rad=0.25)
        else:
            _arrow(ax, (xd + W / 2, ys[n - i] + H), (xd + W / 2, yi))
        _arrow(ax, (xe + W, yi + H / 2), (xd, yi + H / 2), color=C_ORANGE, ls="--")
    ax.text((xe + W + xd) / 2, ys[0] + H / 2 + 0.12, "skip connection (concatenate)", color=C_ORANGE,
            ha="center", va="bottom", fontsize=8)
    _box(ax, xd, ys[0] + H + gap, W, H, head_txt, c_head)
    _arrow(ax, (xd + W / 2, ys[0] + H), (xd + W / 2, ys[0] + H + gap))
    _box(ax, xd, ys[0] + 2 * (H + gap), W, H, out_txt, c_io)
    _arrow(ax, (xd + W / 2, ys[0] + 2 * H + gap), (xd + W / 2, ys[0] + 2 * (H + gap)))
    ax.text(xe + W / 2, ys[0] + 2 * H + gap + 0.15, "ENCODER", ha="center", fontsize=10, weight="bold", color=C_BLUE)
    ax.text(xd + W / 2, ys[0] + 3 * H + 2 * gap + 0.15, "DECODER + HEAD", ha="center", fontsize=10,
            weight="bold", color=C_GREEN)
    ax.text(0.4, -0.75, notes, fontsize=8, va="top", color="#374151")
    ax.set_xlim(0, 11.0)
    ax.set_ylim(-1.9, ys[0] + 3 * H + 2 * gap + 0.7)
    ax.set_axis_off()
    ax.set_title(title, fontsize=11)


def architecture():
    """Block diagrams; every tensor size is measured from a real forward pass."""
    from models import build_model
    info = load_json(os.path.join(RES, "model_info.json"))
    x = torch.zeros(1, 3, 240, 320)
    # ---- main model: U-Net with ResNet-18 encoder
    model, _ = build_model({"model": {"arch": "smp_unet", "encoder": "resnet18",
                                      "encoder_weights": "imagenet"}}, pretrained=False)
    model.eval()
    net = model.net
    dec_out = []
    hooks = [b.register_forward_hook(lambda m, i, o: dec_out.append(o)) for b in net.decoder.blocks]
    with torch.no_grad():
        xp = torch.nn.functional.pad(x, (0, 0, 0, 16), mode="reflect")
        feats = net.encoder(xp)
        y = model(x)
    for h in hooks:
        h.remove()
    enc = [("stem: conv7x7 s2, BN, ReLU", _shape(feats[1])),
           ("max-pool s2 + layer1 (2 BasicBlocks)", _shape(feats[2])),
           ("layer2 (2 BasicBlocks, s2)", _shape(feats[3])),
           ("layer3 (2 BasicBlocks, s2)", _shape(feats[4]))]
    bott = ("layer4 (2 BasicBlocks, s2)", _shape(feats[5]))
    dec = [(f"up x2 + concat + 2x(conv3x3,BN,ReLU)", _shape(dec_out[i])) for i in range(4)]
    fig, ax = plt.subplots(figsize=(10.5, 8.6))
    mi = info["main_unet_resnet18"]
    _draw_unet(ax, "Main model: U-Net with ImageNet-pretrained ResNet-18 encoder "
                   f"({mi['params_total']:,} parameters)",
               f"input image {_shape(x)}\nreflect-pad to {_shape(xp)}", enc, bott, dec,
               f"up x2 + 2x(conv3x3,BN,ReLU) -> {_shape(dec_out[4])}\n11-class head: conv3x3 -> 11x{xp.shape[2]}x{xp.shape[3]}",
               f"crop to input size -> logits {_shape(y)}\n(argmax -> class map 240x320)",
               "Tensor sizes are channels x height x width for one 240x320 image (measured with a forward pass).\n"
               f"Encoder: {mi['params_encoder']:,} params (pretrained, lr 1e-4).  "
               f"Decoder + head: {mi['params_decoder_and_head']:,} params (random init, lr 1e-3).\n"
               "Decoder upsampling is nearest-neighbour x2; the last decoder block has no skip connection.")
    _save(fig, "architecture.png")
    # ---- baseline: small U-Net from scratch
    model, _ = build_model({"model": {"arch": "small_unet"}}, pretrained=False)
    model.eval()
    net = model.net
    eo, do = [], []
    hooks = [d.register_forward_hook(lambda m, i, o: eo.append(o)) for d in net.downs]
    hooks += [d.register_forward_hook(lambda m, i, o: do.append(o)) for d in net.dec]
    bo = []
    hooks.append(net.bottleneck.register_forward_hook(lambda m, i, o: bo.append(o)))
    with torch.no_grad():
        y = model(x)
    for h in hooks:
        h.remove()
    enc = [("2x(conv3x3,BN,ReLU)" + ("" if i == 0 else "  [after max-pool]"), _shape(e)) for i, e in enumerate(eo)]
    dec = [("up-conv2x2 + concat + 2x(conv3x3,BN,ReLU)", _shape(o)) for o in do]
    fig, ax = plt.subplots(figsize=(10.5, 8.6))
    bi = info["baseline_small_unet"]
    _draw_unet(ax, f"Baseline: small U-Net trained from scratch ({bi['params_total']:,} parameters)",
               f"input image {_shape(x)}\n(240x320 is a multiple of 16: no padding)", enc,
               ("max-pool + 2x(conv3x3,BN,ReLU)", _shape(bo[0])), dec,
               f"11-class head: conv1x1\n-> {_shape(y)}", f"logits {_shape(y)}\n(argmax -> class map 240x320)",
               "Tensor sizes are channels x height x width for one 240x320 image (measured with a forward pass).\n"
               "All weights randomly initialised; single learning rate 1e-3.")
    _save(fig, "architecture_baseline.png")


# -------------------------------------------------------------------- curves
def plot_curves(run, csv_path=None, out_fig=None):
    df = pd.read_csv(csv_path or os.path.join(LOGS, f"{run}_epochs.csv"))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(df["epoch"], df["train_loss"], "-o", ms=3, color=C_BLUE, label="train loss")
    ax[0].plot(df["epoch"], df["val_loss"], "-o", ms=3, color=C_ORANGE, label="val loss")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend(frameon=False)
    ax[0].set_title(f"{run}: loss")
    ax[1].plot(df["epoch"], df["val_miou"], "-o", ms=3, color=C_GREEN, label="val mIoU")
    b = df.loc[df["val_miou"].idxmax()]
    ax[1].scatter([b["epoch"]], [b["val_miou"]], s=70, facecolor="none", edgecolor=C_RED, zorder=3,
                  label=f"best: {b['val_miou']:.4f} @ epoch {int(b['epoch'])}")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("val mIoU (11 classes)"); ax[1].legend(frameon=False)
    ax[1].set_title(f"{run}: validation mIoU")
    for a in ax:
        a.grid(alpha=0.3, linewidth=0.5)
        a.xaxis.get_major_locator().set_params(integer=True)
    if out_fig:
        os.makedirs(os.path.dirname(os.path.abspath(out_fig)), exist_ok=True)
        fig.savefig(out_fig)
        plt.close(fig)
        print("saved", out_fig)
    else:
        _save(fig, f"{run}_curves.png")


# ------------------------------------------------------- final-eval figures
def confusion_matrix_fig(final, test_metrics_path=None, out_csv=None, out_fig=None):
    """Row-normalised (each GT row sums to 100%) 11x11 pixel confusion matrix on TEST."""
    raw = load_json(test_metrics_path or os.path.join(RES, "test_metrics.json"))
    t = raw["final"] if "final" in raw else raw
    assert t["run"] == final
    mat = np.array(t["confusion_matrix"], dtype=np.float64)
    row_sum = mat.sum(axis=1, keepdims=True)
    norm = np.divide(100.0 * mat, row_sum, out=np.zeros_like(mat), where=row_sum > 0)
    csv_target = out_csv or os.path.join(RES, "test_confusion_row_normalized.csv")
    os.makedirs(os.path.dirname(os.path.abspath(csv_target)), exist_ok=True)
    pd.DataFrame(norm, index=CLASSES, columns=CLASSES).to_csv(
        csv_target, index_label="gt_class \\ predicted")
    fig, ax = plt.subplots(figsize=(8.6, 7.2))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=100)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            v = norm[i, j]
            ax.text(j, i, f"{v:.1f}" if v >= 0.05 else "0", ha="center", va="center", fontsize=7.5,
                    color="white" if v > 55 else "#111827")
    ax.set_xticks(range(NUM_CLASSES), CLASSES, rotation=40, ha="right")
    ax.set_yticks(range(NUM_CLASSES), CLASSES)
    ax.set_xlabel("predicted class"); ax.set_ylabel("ground-truth class")
    ax.set_title(f"Row-normalised pixel confusion matrix (%), TEST set, final model {final}\n"
                 "each row sums to 100%; diagonal = per-class recall")
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="% of ground-truth pixels")
    if out_fig:
        os.makedirs(os.path.dirname(os.path.abspath(out_fig)), exist_ok=True)
        fig.savefig(out_fig)
        plt.close(fig)
        print("saved", out_fig)
    else:
        _save(fig, "confusion_matrix.png")


@torch.inference_mode()
def qualitative(final, k=4, per_image_csv=None, out_dir=None, prefix="", out_csv=None):
    """Best / worst k TEST images by per-image mIoU: Image | GT | Prediction | Error map."""
    from data import CamVid
    from evaluate import load_best
    from metrics import image_miou
    df = pd.read_csv(per_image_csv or os.path.join(RES, f"test_per_image_{final}.csv")).sort_values("miou")
    model, ck, _ = load_best(final)
    device = next(model.parameters()).device
    cfg = ck["config"]
    root = cfg["data"]["root"]
    root = root if os.path.isabs(root) else os.path.join(ROOT, root)
    ds = CamVid(root, "test", cfg["data"]["size"], augment=False)
    sel = []
    for kind, part in [("best", df.tail(k).iloc[::-1]), ("worst", df.head(k))]:
        fig, axes = plt.subplots(k, 4, figsize=(13, 2.55 * k + 0.9), squeeze=False)
        for r, (_, row) in enumerate(part.iterrows()):
            x, y = ds[int(row["index"])]
            pred = model(x[None].to(device)).argmax(1)[0].cpu().numpy()
            y = y.numpy()
            err = np.full(y.shape + (3,), 235, dtype=np.uint8)       # correct = light grey
            err[(pred != y) & (y != VOID)] = (214, 39, 40)           # wrong = red
            err[y == VOID] = 0                                       # void = black
            wrong = float(((pred != y) & (y != VOID)).sum() / max(1, (y != VOID).sum()))
            panels = [denormalize(x.numpy()), colorize(y), colorize(pred), err]
            titles = [f"{row['file']}", "Ground truth", f"Prediction (image mIoU {row['miou']:.3f})",
                      f"Error map ({100 * wrong:.1f}% of labelled pixels wrong)"]
            for c in range(4):
                axes[r, c].imshow(panels[c]); axes[r, c].set_axis_off()
                axes[r, c].set_title(titles[c], fontsize=8.5)
            sel.append({"kind": kind, "rank": r + 1, "index": int(row["index"]), "file": row["file"],
                        "image_miou": row["miou"], "image_pixel_acc": row["pixel_acc"],
                        "recomputed_image_miou_batch1": image_miou(y, pred),
                        "pct_labelled_pixels_wrong": 100 * wrong})
        h = legend_handles() + [Patch(facecolor=np.array([235, 235, 235]) / 255, edgecolor="k", linewidth=0.4,
                                      label="error map: correct"),
                                Patch(facecolor=np.array([214, 39, 40]) / 255, label="error map: wrong")]
        fig.legend(handles=h, loc="lower center", ncol=7, frameon=False, fontsize=8.5)
        fig.suptitle(f"{kind.capitalize()} {k} TEST images by per-image mIoU - final model {final} "
                     f"({cfg['data']['size'][0]}x{cfg['data']['size'][1]})", y=0.995)
        fig.subplots_adjust(wspace=0.03, hspace=0.16, bottom=0.085, top=0.94)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            p = os.path.join(out_dir, f"{prefix}qualitative_{kind}.png")
            fig.savefig(p)
            plt.close(fig)
            print("saved", p)
        else:
            _save(fig, f"{prefix}qualitative_{kind}.png")
    csv_target = out_csv or os.path.join(RES, "qualitative_selection.csv")
    os.makedirs(os.path.dirname(os.path.abspath(csv_target)), exist_ok=True)
    pd.DataFrame(sel).to_csv(csv_target, index=False)


def resolution_vs_time_fig():
    df = pd.read_csv(os.path.join(RES, "resolution_vs_time.csv"))
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0))
    x = np.arange(len(df))
    ax[0].bar(x, df["mean_ms"], yerr=df["std_ms"], color=C_BLUE, width=0.55, capsize=4)
    for xi, (m, s, f) in enumerate(zip(df["mean_ms"], df["std_ms"], df["fps"])):
        ax[0].text(xi, m + s + 0.02 * df["mean_ms"].max(), f"{m:.1f} +- {s:.1f} ms\n{f:.1f} FPS",
                   ha="center", va="bottom", fontsize=9)
    ax[0].set_xticks(x, df["resolution"])
    ax[0].set_ylim(0, df["mean_ms"].max() * 1.3)
    ax[0].set_xlabel("input resolution (H x W)"); ax[0].set_ylabel("inference time per image (ms)")
    ax[0].set_title(f"Inference time vs resolution\n{df['device'][0]}, batch 1, "
                    f"{int(df['timed_passes'][0])} timed passes (mean +- std)", fontsize=10)
    cols = {"val_miou_trained_at_res": ("trained at this resolution", C_GREEN, "o"),
            [c for c in df.columns if c.startswith("val_miou_") and c.endswith("applied_at_res_no_retraining")
             and "native" not in c][0]: ("final weights applied at this resolution (no retraining)", C_ORANGE, "s")}
    for col, (lab, colr, mk) in cols.items():
        v = pd.to_numeric(df[col], errors="coerce")
        ok = v.notna()
        ax[1].plot(df["mean_ms"][ok], v[ok], mk + ("-" if mk == "s" else ""), color=colr, label=lab, ms=8,
                   linestyle="--" if mk == "s" else "none", alpha=0.9)
        for m, vi, r in zip(df["mean_ms"][ok], v[ok], df["resolution"][ok]):
            ax[1].annotate(f"{r}\n{vi:.3f}", (m, vi), textcoords="offset points",
                           xytext=(0, 9 if mk == "o" else -24), ha="center", fontsize=8, color=colr)
    ax[1].set_xlabel("inference time per image (ms)"); ax[1].set_ylabel("val mIoU (at input resolution)")
    ax[1].set_title("Accuracy vs inference time (validation set)\n360x480: no model trained at this resolution (TBD)",
                    fontsize=10)
    ax[1].margins(x=0.15, y=0.35)
    ax[1].legend(frameon=False, fontsize=8, loc="lower right")
    for a in ax:
        a.grid(alpha=0.3, linewidth=0.5)
    _save(fig, "resolution_vs_time.png")


def val_miou_all_runs(runs):
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    colors = [C_GREY, C_BLUE, C_ORANGE, C_GREEN, C_RED, C_PURPLE, C_TEAL]
    for i, r in enumerate(runs):
        c = colors[i % len(colors)]
        df = pd.read_csv(os.path.join(LOGS, f"{r}_epochs.csv"))
        desc = load_json(os.path.join(RES, r, "config.json"))["description"]
        ax.plot(df["epoch"], df["val_miou"], "-o", ms=3, color=c, label=f"{r} - {desc} (best {df['val_miou'].max():.3f})")
    ax.set_xlabel("epoch"); ax.set_ylabel("val mIoU (11 classes)")
    ax.set_title("Validation mIoU of all runs")
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.grid(alpha=0.3, linewidth=0.5)
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
    _save(fig, "val_miou_all_runs.png")


def per_class_iou_fig(runs, final, baseline):
    """Left: val per-class IoU of every run. Right: TEST per-class IoU, final vs baseline."""
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
    colors = [C_GREY, C_BLUE, C_ORANGE, C_GREEN, C_RED, C_PURPLE, C_TEAL]
    x = np.arange(NUM_CLASSES)
    w = 0.8 / len(runs)
    for k, r in enumerate(runs):
        c = colors[k % len(colors)]
        v = load_json(os.path.join(RES, r, "val_metrics.json"))
        ax[0].bar(x + (k - (len(runs) - 1) / 2) * w, [v["per_class_iou"][cl] for cl in CLASSES], w,
                  color=c, label=f"{r} (mIoU {v['miou']:.3f})")
    ax[0].set_title("Validation per-class IoU, all runs (each at its own input resolution)")
    t = load_json(os.path.join(RES, "test_metrics.json"))
    for k, (role, c) in enumerate([("baseline", C_GREY), ("final", C_BLUE)]):
        vals = [t[role]["per_class_iou"][cl] for cl in CLASSES]
        ax[1].bar(x + (k - 0.5) * 0.4, vals, 0.4, color=c,
                  label=f"{role} {t[role]['run']} (mIoU {t[role]['miou']:.3f})")
        for xi, vi in zip(x, vals):
            ax[1].text(xi + (k - 0.5) * 0.4, vi + 0.01, f"{vi:.2f}", ha="center", fontsize=6.5, rotation=90)
    ax[1].set_title("TEST per-class IoU: final model vs baseline")
    for a in ax:
        a.set_xticks(x, CLASSES, rotation=35, ha="right")
        a.set_ylabel("IoU"); a.set_ylim(0, 1.08)
        a.grid(axis="y", alpha=0.3, linewidth=0.5)
        a.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    _save(fig, "per_class_iou.png")


def make_all(final, baseline, runs):
    confusion_matrix_fig(final)
    qualitative(final)
    resolution_vs_time_fig()
    val_miou_all_runs(runs)
    per_class_iou_fig(runs, final, baseline)
    for r in runs:
        plot_curves(r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["data", "architecture", "curves", "final"])
    ap.add_argument("--run", default=None)
    ap.add_argument("--final", default=None)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--runs", nargs="+", default=None)
    a = ap.parse_args()
    if a.what == "data":
        class_distribution(); sample_data()
    elif a.what == "architecture":
        architecture()
    elif a.what == "curves":
        plot_curves(a.run)
    elif a.what == "final":
        make_all(a.final, a.baseline, a.runs)
