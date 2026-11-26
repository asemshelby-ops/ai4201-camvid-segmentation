"""Generate the hand-off documents from the result files, so that no number is
typed by hand:  EXPERIMENTS.md (outcomes), ERROR_FACTS.md, README.md, HANDOFF.md.

    python src/make_reports.py --final R1 --baseline R0 --runs R0 R1 R2 R3 --res-parent R1

Qualitative (visual) observations and one-line verdicts are the only hand-written
text; they live in notes/observations.json and contain no measured numbers.
"""
import argparse
import os
import re

import pandas as pd

from utils import CLASSES, ROOT, TIME_BUDGET_SECONDS, load_json

RES, LOGS = os.path.join(ROOT, "results"), os.path.join(ROOT, "logs")
RARE = ["Pole", "SignSymbol", "Pedestrian", "Bicyclist"]
LARGE = ["Sky", "Building", "Road"]
f4 = lambda v: f"{v:.4f}"
sgn = lambda v: f"{v:+.4f}"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


class Ctx:
    def __init__(self, final, baseline, runs, res_parent):
        self.final, self.baseline, self.runs, self.res_parent = final, baseline, runs, res_parent
        self.S = {r: load_json(os.path.join(RES, r, "summary.json")) for r in runs}
        self.C = {r: load_json(os.path.join(RES, r, "config.json")) for r in runs}
        self.V = {r: load_json(os.path.join(RES, r, "val_metrics.json")) for r in runs}
        self.test = load_json(os.path.join(RES, "test_metrics.json"))
        self.info = load_json(os.path.join(RES, "model_info.json"))
        self.weights = load_json(os.path.join(RES, "class_weights.json"))
        self.stats = pd.read_csv(os.path.join(RES, "class_stats.csv"))
        self.timing = pd.read_csv(os.path.join(RES, "timing_all.csv"))
        self.rvt = pd.read_csv(os.path.join(RES, "resolution_vs_time.csv"))
        self.table = pd.read_csv(os.path.join(RES, "experiments_table.csv"))
        self.deltas = pd.read_csv(os.path.join(RES, "val_per_class_deltas.csv")).set_index("class")
        self.conf = pd.read_csv(os.path.join(RES, "top_confusions.csv"))
        self.err = load_json(os.path.join(RES, "error_summary.json"))
        self.qual = pd.read_csv(os.path.join(RES, "qualitative_selection.csv"))
        self.tlog = pd.read_csv(os.path.join(LOGS, "time_log.csv"))
        self.obs = load_json(os.path.join(ROOT, "notes", "observations.json"))
        self.env = dict(l.strip().split(": ", 1) for l in open(os.path.join(LOGS, "environment.txt")) if ": " in l)

    def ms(self, run):
        h, w = self.C[run]["data"]["size"]
        t = self.timing[(self.timing["weights_from_run"] == run) & (self.timing["H"] == h) & (self.timing["W"] == w)].iloc[0]
        return t

    def res(self, run):
        h, w = self.C[run]["data"]["size"]
        return f"{h}x{w}"


# ------------------------------------------------------------------ pieces
def per_class_val_line(c, run, classes):
    return ", ".join(f"{k} {c.V[run]['per_class_iou'][k]:.4f}" for k in classes)


def outcome(c, run):
    s, v = c.S[run], c.V[run]
    base = (f"best val mIoU **{f4(v['miou'])}** at epoch {s['best_epoch']} of {s['epochs_run']} run "
            f"({s['epochs_planned']} planned, early stop: {'yes' if s['stopped_early'] else 'no'}); "
            f"val pixel accuracy {f4(v['pixel_acc'])}; val mIoU at native 360x480 {f4(v['native_360x480']['miou'])}; "
            f"training time {s['train_seconds_total']:.0f} s ({s['train_seconds_total'] / 60:.1f} min) on {c.env['cpu_cores']} CPU cores. ")
    return base


def delta_line(c, a, b, classes, tag="iou"):
    col = f"{a}_minus_{b}_{tag}"
    return ", ".join(f"{k} {c.deltas.loc[k, col]:+.4f}" for k in classes)


def experiments_md(c):
    path = os.path.join(ROOT, "EXPERIMENTS.md")
    txt = open(path).read()
    R, P = c.runs, c.res_parent
    out = {}
    out["R0"] = (outcome(c, "R0") + f"Val IoU of rare classes: {per_class_val_line(c, 'R0', RARE)}; "
                 f"large classes: {per_class_val_line(c, 'R0', LARGE)}. {c.obs['verdict']['R0']}")
    out["R1"] = (outcome(c, "R1") + f"Difference to R0 in val mIoU: {sgn(c.deltas.loc['MEAN', 'R1_minus_R0_iou'])}. "
                 f"Per-class val IoU change R1-R0: {delta_line(c, 'R1', 'R0', CLASSES)}. {c.obs['verdict']['R1']}")
    out["R2"] = (outcome(c, "R2") + f"Difference to R1: val mIoU {sgn(c.deltas.loc['MEAN', 'R2_minus_R1_iou'])}, "
                 f"val pixel accuracy {sgn(c.err['val_pair_deltas_pixel_acc']['R2_minus_R1'])}, "
                 f"mean recall {sgn(c.deltas.loc['MEAN', 'R2_minus_R1_recall'])}. "
                 f"IoU change on rare classes: {delta_line(c, 'R2', 'R1', RARE)}; "
                 f"recall change on rare classes: {delta_line(c, 'R2', 'R1', RARE, 'recall')}. {c.obs['verdict']['R2']}")
    if "R3" in R:
        t3, tp = c.ms("R3"), c.ms(P)
        out["R3"] = (f"Parent = {P} (better val mIoU of R1/R2). " + outcome(c, "R3") +
                     f"Difference to {P}: val mIoU {sgn(c.deltas.loc['MEAN', f'R3_minus_{P}_iou'])} at input resolution, "
                     f"{sgn(c.deltas.loc['MEAN', f'R3_minus_{P}_iou_native'])} at native 360x480. "
                     f"Inference {t3['mean_ms']:.1f} ms vs {tp['mean_ms']:.1f} ms per image "
                     f"({t3['fps']:.1f} vs {tp['fps']:.1f} FPS). "
                     f"Native-resolution IoU change on rare classes: {delta_line(c, 'R3', P, RARE, 'iou_native')}; "
                     f"on large classes: {delta_line(c, 'R3', P, LARGE, 'iou_native')}. {c.obs['verdict']['R3']}")
    if "R4" in R:
        out["R4"] = (f"Parent = {P}. " + outcome(c, "R4") +
                     f"Difference to {P}: val mIoU {sgn(c.deltas.loc['MEAN', f'R4_minus_{P}_iou'])}. "
                     f"Final-epoch train loss {c.last_train_loss('R4'):.4f} vs {c.last_train_loss(P):.4f} ({P}); "
                     f"final-epoch val loss (weighted CE) {c.last_val_loss('R4'):.4f} vs {c.last_val_loss(P):.4f}; "
                     f"final-epoch unweighted val CE {_last(c, 'R4', 'val_ce_unweighted'):.4f} vs {_last(c, P, 'val_ce_unweighted'):.4f}; "
                     f"val pixel accuracy difference {sgn(c.err['val_pair_deltas_pixel_acc'][f'R4_minus_{P}'])}. "
                     f"Per-class val IoU change R4-{P}: {delta_line(c, 'R4', P, CLASSES)}. {c.obs['verdict']['R4']}")
    else:
        out["R4"] = c.obs["verdict"]["R4"]
    for run, text in out.items():
        pat = re.compile(rf"(## {run} .*?- \*\*Outcome:\*\*)[^\n]*", re.S)
        assert pat.search(txt), run
        txt = pat.sub(lambda m: m.group(1) + " " + text, txt, count=1)
    open(path, "w").write(txt)
    return out


def _last(c, run, col):
    return pd.read_csv(os.path.join(LOGS, f"{run}_epochs.csv"))[col].iloc[-1]


Ctx.last_train_loss = lambda self, run: _last(self, run, "train_loss")
Ctx.last_val_loss = lambda self, run: _last(self, run, "val_loss")


def error_facts_md(c):
    F, P, fin = c.final, c.res_parent, c.test["final"]
    L = ["# ERROR_FACTS (bullet facts only; every number comes from a results/ file)", "",
         f"Final model = {F} ({c.C[F]['description']}); test set = 233 images; metrics at {c.res(F)} unless stated.", "",
         "## 1. Worst classes and top confusions (TEST, final model)",
         "Sources: `results/test_per_class_iou.csv`, `results/top_confusions.csv`, `figures/confusion_matrix.png`."]
    for k, w in enumerate(c.err["test_worst3_classes_by_iou"], 1):
        L.append(f"- Worst class #{k} by IoU: **{w['class']}** - IoU {f4(w['iou'])}, recall {f4(w['recall'])}.")
    L.append(f"- Final {F} vs baseline {c.baseline} on TEST: mIoU {f4(fin['miou'])} vs {f4(c.test['baseline']['miou'])} "
             f"({sgn(fin['miou'] - c.test['baseline']['miou'])}); pixel accuracy {f4(fin['pixel_acc'])} vs {f4(c.test['baseline']['pixel_acc'])} "
             f"({sgn(fin['pixel_acc'] - c.test['baseline']['pixel_acc'])}); mean recall {f4(fin['mean_recall'])} vs {f4(c.test['baseline']['mean_recall'])}.")
    zero = [k for k in CLASSES if c.test["baseline"]["per_class_iou"][k] == 0]
    L.append(f"- Baseline {c.baseline} has test IoU exactly 0 on {len(zero)} classes ({', '.join(zero)}): it never predicts them correctly.")
    L.append(f"- Final {F}: validation mIoU {f4(c.V[F]['miou'])} vs test mIoU {f4(fin['miou'])} ({sgn(fin['miou'] - c.V[F]['miou'])}).")
    L.append("- Best 3 classes by IoU: " + ", ".join(f"{b['class']} {f4(b['iou'])}" for b in c.err["test_best3_classes_by_iou"]) + ".")
    L.append("- Top confusion pairs, row-normalised (% of the ground-truth class's pixels predicted as another class):")
    for _, r in c.conf.head(8).iterrows():
        L.append(f"  - {r['gt_class']} -> {r['predicted_as']}: {r['pct_of_gt_pixels']:.2f}% ({int(r['pixels'])} pixels)")
    L.append("- Top confusion pairs by absolute pixel count:")
    for r in c.err["test_top5_confusions_by_pixel_count"]:
        L.append(f"  - {r['gt_class']} -> {r['predicted_as']}: {int(r['pixels'])} pixels ({r['pct_of_gt_pixels']:.2f}% of {r['gt_class']})")
    L += ["", "## 2. What the qualitative figures show (only what is visible)",
          "Sources: `figures/qualitative_worst.png`, `figures/qualitative_best.png`, `results/qualitative_selection.csv`."]
    for kind in ["worst", "best"]:
        q = c.qual[c.qual["kind"] == kind]
        L.append(f"- {kind.capitalize()} 4 test images by per-image mIoU: " + "; ".join(
            f"{r['file']} (mIoU {r['image_miou']:.3f}, {r['pct_labelled_pixels_wrong']:.1f}% of labelled pixels wrong)"
            for _, r in q.iterrows()) + ".")
    L += [f"- {o}" for o in c.obs["visual"]]
    L += ["", f"## 3. Resolution effect: R3 (180x240) vs {P} (240x320), validation set, per class",
          "Source: `results/val_per_class_deltas.csv`, `results/val_per_class_all_runs.csv`. "
          "\"native\" = logits upsampled to 360x480 and scored on the original masks (same ground truth for both runs)."]
    if "R3" in c.runs:
        L.append(f"- val mIoU: {P} {f4(c.V[P]['miou'])} -> R3 {f4(c.V['R3']['miou'])} ({sgn(c.deltas.loc['MEAN', f'R3_minus_{P}_iou'])}) at input resolution; "
                 f"native 360x480: {f4(c.V[P]['native_360x480']['miou'])} -> {f4(c.V['R3']['native_360x480']['miou'])} "
                 f"({sgn(c.deltas.loc['MEAN', f'R3_minus_{P}_iou_native'])}).")
        L.append(md_table(["class", f"{P} IoU", "R3 IoU", "diff (input res)", f"{P} IoU native", "R3 IoU native", "diff (native)"],
                          [[k, f4(c.V[P]["per_class_iou"][k]), f4(c.V["R3"]["per_class_iou"][k]),
                            sgn(c.deltas.loc[k, f"R3_minus_{P}_iou"]),
                            f4(c.V[P]["native_360x480"]["per_class_iou"][k]), f4(c.V["R3"]["native_360x480"]["per_class_iou"][k]),
                            sgn(c.deltas.loc[k, f"R3_minus_{P}_iou_native"])] for k in CLASSES]))
        d = c.deltas.loc[CLASSES, f"R3_minus_{P}_iou_native"].sort_values()
        L.append("- Largest native-IoU losses at the lower resolution: " + ", ".join(f"{k} {v:+.4f}" for k, v in d.head(4).items()) + ".")
        L.append("- Smallest changes / gains: " + ", ".join(f"{k} {v:+.4f}" for k, v in d.tail(3).items()) + ".")
        t3, tp = c.ms("R3"), c.ms(P)
        L.append(f"- Inference time (batch 1, {c.rvt['device'][0]}): R3 {t3['mean_ms']:.1f} ms ({t3['fps']:.1f} FPS) vs "
                 f"{P} {tp['mean_ms']:.1f} ms ({tp['fps']:.1f} FPS).")
        if P != "R1" and "R3_minus_R1_iou" in c.deltas.columns:
            L.append(f"- R3 vs R1 (NOT a controlled comparison: differs in loss AND resolution): val mIoU "
                     f"{sgn(c.deltas.loc['MEAN', 'R3_minus_R1_iou'])} (R1 {f4(c.V['R1']['miou'])}, R3 {f4(c.V['R3']['miou'])}); "
                     f"per class: {delta_line(c, 'R3', 'R1', CLASSES)}.")
        L += [f"- {o}" for o in c.obs["resolution"]]
    L += ["", "## 4. Class-weighting effect: R2 (median-frequency weighted CE) vs R1 (plain CE), validation set, per class",
          "Source: `results/val_per_class_deltas.csv`, `results/val_per_class_all_runs.csv`, `results/class_weights.json`."]
    L.append(f"- val mIoU: R1 {f4(c.V['R1']['miou'])} -> R2 {f4(c.V['R2']['miou'])} ({sgn(c.deltas.loc['MEAN', 'R2_minus_R1_iou'])}); "
             f"pixel accuracy {f4(c.V['R1']['pixel_acc'])} -> {f4(c.V['R2']['pixel_acc'])} "
             f"({sgn(c.err['val_pair_deltas_pixel_acc']['R2_minus_R1'])}); "
             f"mean recall {f4(c.V['R1']['mean_recall'])} -> {f4(c.V['R2']['mean_recall'])} ({sgn(c.deltas.loc['MEAN', 'R2_minus_R1_recall'])}).")
    wt = dict(zip(CLASSES, c.weights["weights"]))
    L.append(md_table(["class", "loss weight", "R1 IoU", "R2 IoU", "IoU diff", "R1 recall", "R2 recall", "recall diff"],
                      [[k, f"{wt[k]:.3f}", f4(c.V["R1"]["per_class_iou"][k]), f4(c.V["R2"]["per_class_iou"][k]),
                        sgn(c.deltas.loc[k, "R2_minus_R1_iou"]), f4(c.V["R1"]["per_class_recall"][k]),
                        f4(c.V["R2"]["per_class_recall"][k]), sgn(c.deltas.loc[k, "R2_minus_R1_recall"])] for k in CLASSES]))
    L.append("- Rare classes (Pole, SignSymbol, Pedestrian, Bicyclist) IoU change: " + delta_line(c, "R2", "R1", RARE) +
             "; recall change: " + delta_line(c, "R2", "R1", RARE, "recall") + ".")
    L.append("- Large classes (Sky, Building, Road) IoU change: " + delta_line(c, "R2", "R1", LARGE) +
             "; recall change: " + delta_line(c, "R2", "R1", LARGE, "recall") + ".")
    L += [f"- {o}" for o in c.obs["weighting"]]
    L += ["", "## 5. Known limitations"]
    used = c.tlog["cumulative_seconds"].iloc[-1]
    L += ["- Only 367 training images (101 val, 233 test); a single city (Cambridge, UK), daytime driving video; "
          "frames come from a few video sequences, so images within a split are strongly correlated.",
          f"- CPU-only training ({c.env['cpu_cores']} cores, no GPU): reduced resolution {c.res(F)} instead of the native 360x480, "
          f"batch {c.C[F]['data']['batch_size']}, at most {c.S[F]['epochs_planned']} epochs per run; total training budget used "
          f"{used:.0f} s of {TIME_BUDGET_SECONDS} s. The brief assumes 3-6 h on a T4 GPU.",
          "- Single seed (42) per experiment: differences of a few thousandths of mIoU between runs are within "
          "what seed-to-seed variation could produce; no repeated runs were possible in the budget.",
          "- No model was trained at 360x480, so its mIoU is TBD; the 360x480 inference time is measured, and the "
          "mIoU of the 240x320-trained weights applied at 360x480 is reported separately (not a trained-at-resolution result).",
          "- Inference times are CPU times on a shared virtual machine; they will differ on a GPU or an embedded board. "
          "Timing noise is visible: " + ", ".join(f"{r} {c.ms(r)['mean_ms']:.1f} ms" for r in c.runs if c.C[r]["model"] == c.C[F]["model"]
                                                 and c.C[r]["data"]["size"] == c.C[F]["data"]["size"]) +
          " were measured for the identical architecture at the identical resolution (only the weights differ).",
          "- Class frequencies differ between splits (e.g. Bicyclist: "
          + ", ".join(f"{sp} {c.stats[(c.stats['split'] == sp) & (c.stats['class'] == 'Bicyclist')]['pct_of_labelled_pixels'].iloc[0]:.2f}%" for sp in ['train', 'val', 'test'])
          + " of labelled pixels), so val and test per-class numbers are not directly comparable.",
          "- Void pixels (label 11) are excluded from the loss and from every metric."]
    txt = "\n".join(L) + "\n"
    open(os.path.join(ROOT, "ERROR_FACTS.md"), "w").write(txt)
    return txt


def run_table(c):
    rows = []
    for r in c.runs:
        s, v, t = c.S[r], c.V[r], c.ms(r)
        role = "final" if r == c.final else "baseline" if r == c.baseline else None
        te = c.test[role] if role else None
        rows.append([r, c.C[r]["description"], f"{s['params_total']:,}", c.res(r), s["epochs_run"], s["best_epoch"],
                     f"{s['train_seconds_total']:.0f} ({s['train_seconds_total'] / 60:.1f} min)", f4(v["miou"]),
                     f4(v["pixel_acc"]), f4(te["miou"]) if te else "-", f"{t['mean_ms']:.1f} +- {t['std_ms']:.1f}"])
    return md_table(["run", "what", "params", "res", "epochs run", "best epoch", "train time s", "val mIoU",
                     "val pix acc", "test mIoU", "inference ms (batch 1)"], rows)


def budget_table(c):
    return md_table(["time (UTC)", "item", "category", "seconds", "cumulative s", "remaining s"],
                    [[r["timestamp_utc"], r["item"], r["category"], f"{r['seconds']:.1f}", f"{r['cumulative_seconds']:.1f}",
                      f"{r['remaining_seconds']:.1f}"] for _, r in c.tlog.iterrows()])


COMMANDS = """```bash
# setup (CPU wheels used here; on a GPU machine install the CUDA build of torch instead)
pip install -r requirements.txt       # the file adds the PyTorch CPU wheel index for the +cpu builds
git clone --depth 1 https://github.com/alexgkendall/SegNet-Tutorial data/SegNet-Tutorial

python src/data.py --check            # dataset check + class statistics + class weights
python src/metrics.py --test          # metric unit test
python src/models.py --info           # parameter counts
python src/smoke_test.py              # forward/backward + overfit smoke tests
python src/figures.py data            # class_distribution.png, sample_data.png
python src/figures.py architecture    # architecture.png, architecture_baseline.png

# one command per experiment (auto-resumes from checkpoints/<run>/last.pt after a crash)
python src/train.py --config configs/R0.json   # baseline: scratch U-Net
python src/train.py --config configs/R1.json   # main: pretrained ResNet-18 U-Net, plain CE
python src/train.py --config configs/R2.json   # improvement 1: class-weighted CE
python src/make_followup_configs.py            # writes configs/R3.json and R4.json from the better of R1/R2 (already included)
python src/train.py --config configs/R3.json   # improvement 2: lower input resolution
{R4CMD}
# (optional 1-epoch probe that is later resumed: add --stop-after-epoch 1)

# evaluation of the best checkpoints
for r in {RUNS}; do python src/evaluate.py --run $r --split val; done
python src/evaluate.py --run {F} --split val --size 180 240
python src/evaluate.py --run {F} --split val --size 360 480
python src/evaluate.py --final {F} --baseline {B}             # TEST: results/test_metrics.json
python src/evaluate.py --final {F} --baseline {B} --recheck   # fresh-process reproducibility check
python src/timing.py --final {F} --runs {RUNS}                # inference timing
python src/evaluate.py --table {RUNS} --final {F} --baseline {B}
python src/analysis.py --runs {RUNS} --final {F} --baseline {B} --pairs {PAIRS}
python src/figures.py final --final {F} --baseline {B} --runs {RUNS}
python src/make_reports.py --final {F} --baseline {B} --runs {RUNS} --res-parent {P}
python src/check_handoff.py                                   # numbers in the documents vs results/
```"""


def commands(c, pairs):
    return COMMANDS.format(F=c.final, B=c.baseline, P=c.res_parent, RUNS=" ".join(c.runs), PAIRS=" ".join(pairs),
                           R4CMD="python src/train.py --config configs/R4.json   # optional: augmentation off\n"
                           if "R4" in c.runs else "")


FIGS = [
    ("figures/class_distribution.png", "Per-class share of labelled pixels in train/val/test (log scale), train % printed on bars", "Dataset description / class statistics"),
    ("figures/sample_data.png", "6 training images with colour-coded ground-truth masks and class legend", "Dataset description"),
    ("figures/architecture.png", "Block diagram of the main model (U-Net + ResNet-18 encoder): encoder stages, decoder blocks, skip connections, measured tensor sizes for a 240x320 input, 11-class head", "Main model architecture"),
    ("figures/architecture_baseline.png", "Block diagram of the baseline small U-Net (from scratch) with measured tensor sizes", "Baseline model"),
    ("figures/{run}_curves.png", "Train/val loss and val mIoU per epoch for run {run}, best epoch circled", "Training configuration / experiments"),
    ("figures/val_miou_all_runs.png", "Validation mIoU vs epoch for all runs on one plot", "Experiments comparison"),
    ("figures/per_class_iou.png", "Left: val per-class IoU of every run; right: TEST per-class IoU, final vs baseline", "Experiments comparison / final test results"),
    ("figures/confusion_matrix.png", "Row-normalised 11x11 pixel confusion matrix (%) of the final model on the TEST set", "Final test results / error analysis"),
    ("figures/qualitative_best.png", "4 TEST images with the highest per-image mIoU: Image, Ground truth, Prediction, Error map, shared legend", "Qualitative results"),
    ("figures/qualitative_worst.png", "4 TEST images with the lowest per-image mIoU: Image, Ground truth, Prediction, Error map, shared legend", "Error analysis"),
    ("figures/resolution_vs_time.png", "Left: inference ms/image (mean +- std) and FPS at 180x240, 240x320, 360x480; right: val mIoU vs inference time", "Resolution vs inference time (required by idea #16)"),
]


def fig_rows(c):
    rows = []
    for p, d, sec in FIGS:
        if "{run}" in p:
            for r in c.runs:
                rows.append([f"`{p.format(run=r)}`", d.format(run=f"{r} ({c.C[r]['description']})"), sec])
        else:
            rows.append([f"`{p}`", d, sec])
    for r in rows:
        assert os.path.exists(os.path.join(ROOT, r[0].strip("`"))), r[0]
    return rows


def readme_md(c, pairs):
    used = c.tlog["cumulative_seconds"].iloc[-1]
    fin, base = c.test["final"], c.test["baseline"]
    L = [f"""# AI4201 Project #16 - Road-scene semantic segmentation with CamVid

Student: Asim Abdulrahman Alharbi (ID 444005420), Mechatronics Engineering, Umm Al-Qura University.
Course: AI4201 "Machine Learning for Engineering", project idea #16.

Pixel-wise segmentation of urban driving scenes into 11 classes (Sky, Building, Pole, Road, Pavement, Tree,
SignSymbol, Fence, Car, Pedestrian, Bicyclist; label 11 = void, ignored). A small U-Net trained from scratch
(baseline) is compared with a U-Net that uses an ImageNet-pretrained ResNet-18 encoder (main model), followed by
two controlled improvement experiments (class-weighted loss, input resolution){' and an augmentation ablation' if 'R4' in c.runs else ''},
a final test evaluation, error analysis and an input-resolution vs inference-time study.

**All numbers in this repository were produced on a CPU ({c.env['cpu_cores']} cores, no GPU) at reduced settings
({c.res(c.final)} input, batch {c.C[c.final]['data']['batch_size']}, {c.S[c.final]['epochs_planned']} epochs per run).**
See `HANDOFF.md` for the complete, self-contained summary of every result.

## Headline result (test set, 233 images)
{md_table(['model', 'test mIoU', 'test pixel accuracy'], [[f"final {fin['run']}: {fin['description']}", f4(fin['miou']), f4(fin['pixel_acc'])], [f"baseline {base['run']}: {base['description']}", f4(base['miou']), f4(base['pixel_acc'])]])}

## Folder structure
```
src/            data.py models.py metrics.py train.py evaluate.py timing.py figures.py utils.py
                smoke_test.py analysis.py make_reports.py check_handoff.py build_notebook.py
configs/        one JSON config per experiment (R0..)
notebooks/      AI4201_Project16_Colab.ipynb (self-contained, 360x480 on a T4 with mixed precision)
results/        metrics, tables; results/<run>/ holds config.json, summary.json, val_metrics.json
figures/        all figures (PNG)
logs/           environment, data check, metric test, smoke tests, per-epoch CSVs, time budget log
checkpoints/    <run>/best.pt (best val mIoU) and <run>/last.pt (every epoch, for resume)
data/           SegNet-Tutorial clone (not included in the deliverable zip)
HANDOFF.md EXPERIMENTS.md DECISIONS.md ERROR_FACTS.md PROGRESS.md README.md requirements.txt
```

## Dataset
CamVid, 11-class SegNet split (367 train / 101 val / 233 test, 360x480): https://github.com/alexgkendall/SegNet-Tutorial
(folder `CamVid/`, commit `{c.obs['data_commit']}`). Official dataset page:
http://mi.eng.cam.ac.uk/research/projects/VideoRec/CamVid/

## Setup and exact commands
{commands(c, pairs)}

## Evaluating the best checkpoint
`python src/evaluate.py --final {c.final} --baseline {c.baseline} --recheck` reloads `checkpoints/{c.final}/best.pt`
(and the baseline) in a fresh process, re-evaluates the test set and asserts exact equality with
`results/test_metrics.json` (result in `logs/eval_recheck.txt`). For a single run on the validation set:
`python src/evaluate.py --run {c.final} --split val`.

## Runtimes measured here ({c.env['cpu_model']}, {c.env['cpu_cores']} cores, no GPU)
{run_table(c)}

Train time = sum of epoch times (training + validation each epoch). Total training budget used (probes, runs,
smoke tests, notebook smoke run; full process wall-clock): {used:.0f} s = {used / 60:.1f} min of the
{TIME_BUDGET_SECONDS} s (135 min) budget; ledger in `logs/time_log.csv`.

## Notebook
`notebooks/AI4201_Project16_Colab.ipynb` is self-contained (clones the data, writes the same `src/` code, trains the
final configuration at 360x480 with mixed precision, evaluates, times, plots). It was executed here once with
`SMOKE_TEST=True` (16 train / 8 val / 8 test images, 1 epoch, CPU) to prove the pipeline runs
(`logs/notebook_smoke.txt`); it is saved with `SMOKE_TEST=False` and cleared outputs. It has not been run on a GPU here.

## Reproducibility
Seed 42 for python, numpy, torch, the DataLoader generator and `worker_init_fn`; augmentation randomness is derived
from (seed, epoch, image index). The test set is only read by `src/evaluate.py --final ...` (and the class statistics).
"""]
    txt = "\n".join(L)
    open(os.path.join(ROOT, "README.md"), "w").write(txt)
    return txt


def handoff_md(c, pairs, exp_out, err_txt):
    F, B, P = c.final, c.baseline, c.res_parent
    fin, base = c.test["final"], c.test["baseline"]
    used = c.tlog["cumulative_seconds"].iloc[-1]
    st = c.stats
    cfgF = c.C[F]
    L = []
    A = L.append
    A(f"""# HANDOFF - AI4201 Project #16: Road-scene semantic segmentation with CamVid

Self-contained technical brief for writing the report and slides. Nothing needs to be re-run.
Student: Asim Abdulrahman Alharbi, ID 444005420, Mechatronics Engineering, Umm Al-Qura University.
Course brief: "AI4201 - 20 Project Ideas", idea #16 (task: segment urban driving scenes for perception in mobile robots /
autonomous platforms; suggested model: U-Net, FCN or DeepLabV3 with a lightweight encoder; main deliverable: mean IoU,
class IoU, segmentation examples, and comparison of input resolution versus inference time). Common deliverables in the
brief: problem definition, dataset description + class statistics + split, baseline, main architecture with diagram,
training configuration and computational-time log, at least two controlled improvement experiments, final test metrics
and qualitative examples, error analysis and limitations, reproducible notebook/code + README + best checkpoint,
final report and presentation.

**Every number below was produced by the code in `src/` and is stored in `results/` or `logs/` (file named next to
each table). Numbers were not estimated. Anything not measured is marked TBD.**

**Headline:** final model {F} test mIoU **{f4(fin['miou'])}** (pixel accuracy {f4(fin['pixel_acc'])}) vs baseline {B}
test mIoU **{f4(base['miou'])}** (pixel accuracy {f4(base['pixel_acc'])}); test set = 233 images, {c.res(F)} input, CPU-trained.

## 1. Environment and compute mode
Source: `logs/environment.txt`, `requirements.txt`, `DECISIONS.md` (D1, D2).
- Device: **CPU only** - {c.env['cpu_model']}, {c.env['cpu_cores']} cores, {int(c.env['MemTotal'].split()[0]) / 1e6:.1f} GB RAM, CUDA available: {c.env['cuda_available']}. `torch.set_num_threads({c.env['cpu_cores']})`.
- Python {c.env['python']}, torch {c.env['torch']}; exact package versions in `requirements.txt`.
- Compute mode: **CPU mode -> main resolution 240x320 (H x W)**, batch size {cfgF['data']['batch_size']}, {c.S[F]['epochs_planned']} epochs maximum per run.
- Why: no GPU was available; the brief estimates 15-35 h on CPU at full settings, while the training budget here was
  {TIME_BUDGET_SECONDS} s (2 h 15 min) for all runs together. Resolution, epochs and the number of runs were chosen from measured
  1-epoch probes to fit that budget. **These are reduced settings; numbers are expected to improve with the Colab rerun in section 11.**
- Seed 42 everywhere (python, numpy, torch, DataLoader generator, worker_init_fn); single run per experiment.
""")
    A(f"""## 2. Dataset
Source: `logs/data_check.txt`, `results/class_stats.csv`, `results/class_weights.json`, `DECISIONS.md` (D3-D5).
- CamVid, standard 11-class SegNet split. Source URL: https://github.com/alexgkendall/SegNet-Tutorial (folder `CamVid/`),
  commit `{c.obs['data_commit']}`. Official page (from the brief): http://mi.eng.cam.ac.uk/research/projects/VideoRec/CamVid/
- Split counts (verified): **367 train / 101 val / 233 test** images, all 480x360 (W x H) PNG, each with a mask of identical size;
  mask values within 0..11 (check result: ALL CHECKS PASSED).
- Classes in label order 0-10: {', '.join(CLASSES)}. Label 11 = void: ignored in the loss (`ignore_index=11`) and in all metrics.
- Void share of all pixels: """ + ", ".join(
        f"{sp} {st[(st['split'] == sp) & (st['class'] == 'Void')]['pct_of_all_pixels'].iloc[0]:.2f}%" for sp in ["train", "val", "test"]) + """.

Class-frequency table (% of labelled, i.e. non-void, pixels; native 360x480 labels) and the median-frequency loss weights used in R2:
""")
    wt = dict(zip(CLASSES, c.weights["weights"]))
    g = lambda sp, k, col: st[(st["split"] == sp) & (st["class"] == k)][col].iloc[0]
    A(md_table(["id", "class", "train pixels", "train %", "val %", "test %", "median-freq weight (R2)"],
               [[i, k, f"{int(g('train', k, 'pixels')):,}", f"{g('train', k, 'pct_of_labelled_pixels'):.2f}",
                 f"{g('val', k, 'pct_of_labelled_pixels'):.2f}", f"{g('test', k, 'pct_of_labelled_pixels'):.2f}",
                 f"{wt[k]:.3f}"] for i, k in enumerate(CLASSES)]))
    A(f"""
- Imbalance: the three largest classes (Road, Building, Sky) cover {sum(g('train', k, 'pct_of_labelled_pixels') for k in ['Road', 'Building', 'Sky']):.2f}% of labelled train pixels; the four
  rarest (Pole, SignSymbol, Pedestrian, Bicyclist) together {sum(g('train', k, 'pct_of_labelled_pixels') for k in RARE):.2f}%.
- Median-frequency weights: freq(c) = pixels of c / pixels of the train images that contain c; weight(c) = median(freq) / freq(c).
- Preprocessing: images resized with bilinear interpolation, masks with nearest neighbour, to the run's resolution
  ({c.res(F)} main; 180x240 in R3); ImageNet normalisation (mean 0.485/0.456/0.406, std 0.229/0.224/0.225).
- Augmentation (train split only, applied identically to image and mask): horizontal flip with probability 0.5; random scale
  factor in [1.0, {cfgF['data']['scale_max']}] followed by a random crop back to the training size; colour jitter on the image only
  (brightness, contrast and saturation factors each drawn from [{1 - cfgF['data']['jitter']:.1f}, {1 + cfgF['data']['jitter']:.1f}]). Validation/test: resize + normalise only.
- The test set was used only for the class statistics above and for the final evaluation in section 6.
""")
    bi, mi = c.info["baseline_small_unet"], c.info["main_unet_resnet18"]
    A(f"""## 3. Models
Source: `results/model_info.json`, `src/models.py`, `figures/architecture.png`, `figures/architecture_baseline.png`.
- **Baseline (R0): small U-Net trained from scratch.** 4 encoder levels of (conv3x3 + BatchNorm + ReLU) x 2 with widths
  16-32-64-128, 2x2 max-pooling, bottleneck width 256, decoder with 2x2 transposed convolutions + skip concatenation +
  double conv, 1x1 conv head to 11 classes. Not pretrained (random init). **{bi['params_total']:,} parameters.**
- **Main (R1, R2, R3{', R4' if 'R4' in c.runs else ''}): U-Net with ResNet-18 encoder** (`segmentation_models_pytorch` {c.obs['smp_version']}, `smp.Unet("resnet18")`).
  Encoder: ResNet-18 pretrained on ImageNet (weights source: {mi['weights_source']}), {mi['params_encoder']:,} parameters.
  Decoder: 5 blocks (nearest x2 upsampling, concatenation with the encoder skip, two conv3x3 + BatchNorm + ReLU) with channels
  256-128-64-32-16, the last block without a skip; head: conv3x3 to 11 classes; decoder + head {mi['params_decoder_and_head']:,} parameters.
  **Total {mi['params_total']:,} parameters.**
- Both models are wrapped so that the input is reflect-padded (bottom/right) to a multiple of the network stride (32 for the
  ResNet-18 U-Net, 16 for the small U-Net) and the logits are cropped back: 240x320 -> 256x320 internally for the main model,
  180x240 -> 192x256, 360x480 -> 384x480. Output is always [B, 11, H, W] at the input size.
- Smoke tests (`logs/smoke_tests.txt`): both models pass a 2-step forward/backward test (output [4, 11, 240, 320], finite loss)
  and a 50-step overfit test on 8 images (loss must fall below 50% of its initial value).
""")
    A(f"""## 4. Training configuration
Source: `configs/*.json`, `results/<run>/config.json`, `results/<run>/summary.json`, `logs/<run>_epochs.csv`, `logs/time_log.csv`.
- Loss: CrossEntropy with `ignore_index=11` (R2: the same with median-frequency class weights).
- Optimizer: AdamW, weight decay {cfgF['optim']['weight_decay']}; learning rate {cfgF['optim']['lr']} for the scratch model and for the decoder/head, {cfgF['optim']['lr_encoder']} for the pretrained encoder.
- Scheduler: cosine annealing stepped once per epoch down to {100 * cfgF['sched']['eta_min_ratio']:.0f}% of the base learning rate over the planned epochs.
- Early stopping on val mIoU with patience {cfgF['patience']}; the best checkpoint by val mIoU is saved (`checkpoints/<run>/best.pt`), plus a
  resumable checkpoint every epoch (`last.pt`).
- Batch size {cfgF['data']['batch_size']}; no mixed precision on CPU; seed 42.
- Metrics: one confusion matrix accumulated over the whole split (not averaged per batch): per-class IoU, mIoU = mean over the
  11 classes, global pixel accuracy, per-class recall. Unit test: `logs/metric_test.txt` (ALL METRIC TESTS PASSED).
- Primary metrics are computed at the run's input resolution against nearest-resized masks. "Native" metrics (secondary) upsample
  the logits bilinearly to 360x480 and use the original masks.
- Procedure per run: 1-epoch probe (kept as epoch 1) -> epochs fixed -> run resumed to the end.

Epochs actually run and time per run (train time = sum of epoch times incl. per-epoch validation):
""")
    A(md_table(["run", "resolution", "loss", "augment", "epochs planned", "epochs run", "early stop", "best epoch",
                "mean s/epoch", "train time s", "train time min"],
               [[r, c.res(r), c.C[r]["loss"]["type"], c.C[r]["data"]["augment"], c.S[r]["epochs_planned"], c.S[r]["epochs_run"],
                 "yes" if c.S[r]["stopped_early"] else "no", c.S[r]["best_epoch"], f"{c.S[r]['mean_epoch_seconds']:.1f}",
                 f"{c.S[r]['train_seconds_total']:.0f}", f"{c.S[r]['train_seconds_total'] / 60:.1f}"] for r in c.runs]))
    A(f"""
Computational-time log (budget ledger, `logs/time_log.csv`; every training process charged at full process wall-clock):

{budget_table(c)}

Total charged: **{used:.0f} s = {used / 60:.1f} min** of the {TIME_BUDGET_SECONDS} s (135 min) budget.
""")
    A("## 5. Experiments (hypothesis -> what changed -> result -> conclusion)\n"
      "Source: `EXPERIMENTS.md`, `results/experiments_table.csv`, `results/val_per_class_all_runs.csv`, "
      "`results/val_per_class_deltas.csv`. All comparisons use the validation set.\n")
    A(run_table(c))
    A("")
    hyp = c.obs["hypotheses"]
    changed = c.obs["changed"]
    for r in ["R0", "R1", "R2", "R3", "R4"]:
        A(f"### {r}\n- **Hypothesis (written before the run):** {hyp[r]}\n- **What changed:** {changed[r]}\n"
          f"- **Result:** {exp_out[r] if r in c.runs else 'not run.'}\n- **One-line conclusion:** {c.obs['conclusion'][r]}\n")
    A("Per-class validation IoU of every run (`results/val_per_class_all_runs.csv`):\n")
    A(md_table(["class"] + c.runs, [[k] + [f4(c.V[r]["per_class_iou"][k]) for r in c.runs] for k in CLASSES] +
               [["**mIoU**"] + [f"**{f4(c.V[r]['miou'])}**" for r in c.runs],
                ["pixel accuracy"] + [f4(c.V[r]["pixel_acc"]) for r in c.runs],
                ["mIoU native 360x480"] + [f4(c.V[r]["native_360x480"]["miou"]) for r in c.runs]]))
    A(f"""
## 6. Final test results
Source: `results/test_metrics.json`, `results/test_per_class_iou.csv`, `logs/eval_recheck.txt`.
- **Final model = {F}** ({c.C[F]['description']}), checkpoint `checkpoints/{F}/best.pt` (epoch {fin['checkpoint_epoch']}).
  Selection rule: highest validation mIoU among the runs at the main resolution; {c.obs['selection']}
- Test set: 233 images, evaluated once after all selection was finished. Baseline = {B}, checkpoint epoch {base['checkpoint_epoch']}.
- A fresh process re-evaluated both saved checkpoints and reproduced `results/test_metrics.json` exactly (`logs/eval_recheck.txt`: RECHECK PASSED).

Overall test metrics:
""")
    A(md_table(["model", "mIoU", "pixel accuracy", "mean recall", "mIoU native 360x480", "pixel acc native 360x480"],
               [[f"final {F}", f4(fin["miou"]), f4(fin["pixel_acc"]), f4(fin["mean_recall"]), f4(fin["native_360x480"]["miou"]), f4(fin["native_360x480"]["pixel_acc"])],
                [f"baseline {B}", f4(base["miou"]), f4(base["pixel_acc"]), f4(base["mean_recall"]), f4(base["native_360x480"]["miou"]), f4(base["native_360x480"]["pixel_acc"])],
                ["difference (final - baseline)", sgn(fin["miou"] - base["miou"]), sgn(fin["pixel_acc"] - base["pixel_acc"]),
                 sgn(fin["mean_recall"] - base["mean_recall"]), sgn(fin["native_360x480"]["miou"] - base["native_360x480"]["miou"]),
                 sgn(fin["native_360x480"]["pixel_acc"] - base["native_360x480"]["pixel_acc"])]]))
    A("\nPer-class test IoU and recall (input resolution " + c.res(F) + "):\n")
    A(md_table(["class", f"IoU final {F}", f"IoU baseline {B}", "IoU gain", f"recall final {F}", f"recall baseline {B}", f"IoU final {F} native"],
               [[k, f4(fin["per_class_iou"][k]), f4(base["per_class_iou"][k]), sgn(fin["per_class_iou"][k] - base["per_class_iou"][k]),
                 f4(fin["per_class_recall"][k]), f4(base["per_class_recall"][k]), f4(fin["native_360x480"]["per_class_iou"][k])] for k in CLASSES] +
               [["**mean**", f"**{f4(fin['miou'])}**", f"**{f4(base['miou'])}**", f"**{sgn(fin['miou'] - base['miou'])}**",
                 f4(fin["mean_recall"]), f4(base["mean_recall"]), f4(fin["native_360x480"]["miou"])]]))
    A(f"""
- Validation vs test for the final model: val mIoU {f4(c.V[F]['miou'])}, test mIoU {f4(fin['miou'])}.
- Validation vs test for the baseline: val mIoU {f4(c.V[B]['miou'])}, test mIoU {f4(base['miou'])}.

## 7. Resolution vs inference time
Source: `results/resolution_vs_time.csv`, `results/timing_all.csv`, `figures/resolution_vs_time.png`.
- Device: **{c.rvt['device'][0]}** ({c.env['cpu_model']}); batch 1; `torch.inference_mode()`; {int(c.rvt['warmup_passes'][0])} warm-up passes then
  {int(c.rvt['timed_passes'][0])} timed passes; mean +- sample std; FPS = 1000 / mean ms. Model timed: final model {F} weights at each
  resolution (model forward only, including the internal reflect-padding; no data loading).
""")
    crosscol = [x for x in c.rvt.columns if x.endswith("applied_at_res_no_retraining") and "native" not in x][0]
    def cell(v):
        try:
            return f4(float(v))
        except (TypeError, ValueError):
            return str(v)
    A(md_table(["resolution (H x W)", "megapixels", "ms / image (mean +- std)", "FPS", "run trained at this resolution",
                "val mIoU (trained at res)", "val mIoU native (trained at res)", "test mIoU (trained at res)",
                f"val mIoU of {F} weights applied at this res (no retraining)"],
               [[r["resolution"], f"{r['megapixels']:.4f}", f"{r['mean_ms']:.1f} +- {r['std_ms']:.1f}", f"{r['fps']:.1f}",
                 r["run_trained_at_this_resolution"], cell(r["val_miou_trained_at_res"]),
                 cell(r["val_miou_native360x480_trained_at_res"]), cell(r["test_miou_trained_at_res"]), cell(r[crosscol])]
                for _, r in c.rvt.iterrows()]))
    A(f"""
- Test mIoU is reported only for the final model (the test set was used only for the final model and the baseline);
  no model was trained at 360x480 in this CPU budget -> TBD (see section 11).
- Caution when comparing rows: the 180x240 model (R3) was trained with augmentation on (its parent is {P}), the 240x320 final
  model ({F}) with augmentation off. The strictly controlled resolution pair is R3 vs {P}: val mIoU {f4(c.V['R3']['miou'])} at 180x240 vs
  {f4(c.V[P]['miou'])} at 240x320 (native 360x480 scoring: {f4(c.V['R3']['native_360x480']['miou'])} vs {f4(c.V[P]['native_360x480']['miou'])}).
- The last column applies the 240x320-trained final weights at other input sizes without retraining (validation set).
- Inference time of every run at its own training resolution (`results/timing_all.csv`): """ + "; ".join(
        f"{r} ({c.res(r)}) {c.ms(r)['mean_ms']:.1f} +- {c.ms(r)['std_ms']:.1f} ms" for r in c.runs) + ".\n")
    A("## 8. Error analysis facts (copy of `ERROR_FACTS.md`)\n")
    A(re.sub(r"^# .*\n", "", err_txt).replace("\n## ", "\n### "))
    A("## 9. Figures (every file in `figures/`)\n")
    A(md_table(["file", "what it shows", "report section"], fig_rows(c)))
    A("\n## 10. Decisions made without the student (copy of `DECISIONS.md`)\n")
    A(re.sub(r"^# .*\n", "", open(os.path.join(ROOT, "DECISIONS.md")).read()))
    A("## 11. TBD items and recommended Colab reruns\n")
    A("\n".join(f"- {t}" for t in c.obs["tbd"]))
    A("\n## 12. Result files index\n")
    A(md_table(["file", "content"], [[f"`{a}`", b] for a, b in c.obs["files"]]))
    txt = "\n".join(L) + "\n"
    open(os.path.join(ROOT, "HANDOFF.md"), "w").write(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--res-parent", required=True)
    ap.add_argument("--pairs", nargs="+", required=True)
    a = ap.parse_args()
    ctx = Ctx(a.final, a.baseline, a.runs, a.res_parent)
    exp = experiments_md(ctx)
    err = error_facts_md(ctx)
    readme_md(ctx, a.pairs)
    handoff_md(ctx, a.pairs, exp, err)
    print("wrote EXPERIMENTS.md (outcomes), ERROR_FACTS.md, README.md, HANDOFF.md")
