"""Build notebooks/AI4201_Project16_Colab.ipynb from the current src/ files.

The notebook is self-contained: it mounts Google Drive for checkpoint
persistence/resume, installs any missing packages, clones CamVid, writes the
project source files (via %%writefile), trains R5 (R4 settings: ResNet-18 U-Net,
class-weighted CE, augmentation off) at 360x480 with AMP mixed precision
(patience 5, max 60 epochs), evaluates on val/test, times GPU inference at
180x240 / 240x320 / 360x480, writes results/R5_* files, and zips them for
download.

    python src/build_notebook.py --final R4 [--smoke]   # --smoke sets SMOKE_TEST=True
"""
import argparse
import hashlib
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SRC_FILES = ["utils.py", "data.py", "metrics.py", "models.py", "figures.py", "train.py",
             "evaluate.py", "timing.py"]


def _cell_id(idx, text):
    return hashlib.sha1(f"{idx}:{text[:120]}".encode("utf-8")).hexdigest()[:8]


def _lines(text):
    parts = text.splitlines(keepends=True)
    return parts if parts else [""]


def _md(idx, text):
    return {
        "cell_type": "markdown",
        "id": _cell_id(idx, text),
        "metadata": {},
        "source": _lines(text),
    }


def _code(idx, text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": _cell_id(idx, text),
        "metadata": {},
        "outputs": [],
        "source": _lines(text),
    }


def build(final, smoke, epochs=60, patience=5, out=None):
    with open(os.path.join(ROOT, "configs", f"{final}.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    cfg.update(
        run="R5",
        description=(
            f"GPU native-resolution run ({final} settings: ResNet-18 U-Net, "
            "class-weighted CE, augmentation off) at 360x480 with AMP mixed precision"
        ),
        epochs=epochs,
        patience=patience,
        amp=True,
    )
    cfg["data"].update(size=[360, 480], num_workers=2)

    cells = []
    add_md = lambda t: cells.append(_md(len(cells), t))
    add_code = lambda t: cells.append(_code(len(cells), t))

    add_md(
        "# AI4201 Project #16 - Road-scene semantic segmentation with CamVid (GPU Run R5)\n\n"
        "**Student:** Asim Abdulrahman Alharbi, Mechatronics Engineering, Umm Al-Qura University\n\n"
        "Self-contained Colab T4 GPU notebook for **R5**:\n"
        "- **Config:** R4 settings (ImageNet-pretrained ResNet-18 U-Net, median-frequency class-weighted CE, "
        "train augmentation off, AdamW, cosine LR, seed 42) at full native **360x480** resolution.\n"
        "- **Training:** AMP mixed precision (`torch.autocast`), early stopping on val mIoU with **patience 5**, "
        "**max 60 epochs**.\n"
        "- **Disconnect-safe:** saves `last.pt` and `best.pt` to **Google Drive** every epoch and automatically "
        "resumes if Colab disconnects.\n"
        "- **Outputs:** writes all `results/R5_*` files (epoch log, config, summary, val/test metrics, "
        "per-class IoU, confusion matrix, qualitative figures, GPU inference timing at 180x240 / 240x320 / 360x480) "
        "and packages them into `R5_results.zip` for download (plus a copy on Google Drive).\n\n"
        "**How to run in Colab:** `Runtime -> Change runtime type -> T4 GPU`, then `Runtime -> Run all`.\n\n"
        "Set `SMOKE_TEST = True` only for a quick 1-epoch local/CPU pipeline check; keep `SMOKE_TEST = False` "
        "for the real R5 GPU run."
    )

    add_code(
        f"SMOKE_TEST = {bool(smoke)}   # True: tiny subset, 1 epoch (pipeline check only)\n"
        "DRIVE_DIR = '/content/drive/MyDrive/AI4201_Project16_R5'  # persistent checkpoint/output folder on Drive"
    )

    add_code(
        "import importlib.util, os, platform, shutil, subprocess, sys\n"
        "try:\n"
        "    import google.colab  # noqa: F401\n"
        "    IN_COLAB = True\n"
        "except ImportError:\n"
        "    IN_COLAB = False\n"
        "need = [p for p, m in [('segmentation-models-pytorch', 'segmentation_models_pytorch'),\n"
        "                       ('pandas', 'pandas'), ('matplotlib', 'matplotlib')]\n"
        "        if importlib.util.find_spec(m) is None]\n"
        "if need:\n"
        "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q'] + need)\n"
        "import torch, segmentation_models_pytorch as smp\n"
        "gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only'\n"
        "print(f'Colab={IN_COLAB} | torch={torch.__version__} | smp={smp.__version__} | '\n"
        "      f'CUDA={torch.cuda.is_available()} | device={gpu_name}')\n"
        "if not SMOKE_TEST and not torch.cuda.is_available():\n"
        "    print('WARNING: CUDA is NOT available! Go to Runtime -> Change runtime type -> T4 GPU before training.')"
    )

    add_md(
        "## 1. Workspace directories & Google Drive checkpointing\n"
        "Mounts Google Drive (in Colab when `SMOKE_TEST=False`) and links `checkpoints/R5` to Drive "
        "so `last.pt` and `best.pt` survive runtime disconnects and auto-resume on `Run all`."
    )

    add_code(
        "RUN = 'R5_SMOKE' if SMOKE_TEST else 'R5'\n"
        "for d in ['src', 'configs', 'logs', 'results', 'figures', 'checkpoints']:\n"
        "    os.makedirs(d, exist_ok=True)\n\n"
        "USE_DRIVE = IN_COLAB and (not SMOKE_TEST)\n"
        "if USE_DRIVE:\n"
        "    from google.colab import drive\n"
        "    drive.mount('/content/drive')\n"
        "    drive_ckpt_dir = os.path.join(DRIVE_DIR, 'checkpoints', RUN)\n"
        "    drive_res_dir = os.path.join(DRIVE_DIR, 'results')\n"
        "    os.makedirs(drive_ckpt_dir, exist_ok=True)\n"
        "    os.makedirs(drive_res_dir, exist_ok=True)\n"
        "    local_ckpt = os.path.join('checkpoints', RUN)\n"
        "    if os.path.islink(local_ckpt):\n"
        "        os.unlink(local_ckpt)\n"
        "    elif os.path.isdir(local_ckpt) and not os.listdir(local_ckpt):\n"
        "        os.rmdir(local_ckpt)\n"
        "    if not os.path.exists(local_ckpt):\n"
        "        os.symlink(drive_ckpt_dir, local_ckpt)\n"
        "    print('Checkpoints linked to Google Drive:', drive_ckpt_dir)\n"
        "    if os.path.exists(os.path.join(local_ckpt, 'last.pt')):\n"
        "        print('Existing checkpoint found on Drive -> training will RESUME automatically.')\n"
        "    else:\n"
        "        print('No prior checkpoint on Drive -> starting fresh R5 training.')\n"
        "else:\n"
        "    os.makedirs(os.path.join('checkpoints', RUN), exist_ok=True)\n"
        "    print(f'Using local checkpoints/{RUN} (SMOKE_TEST={SMOKE_TEST}, IN_COLAB={IN_COLAB})')"
    )

    add_md("## 2. Dataset: CamVid 11-class SegNet split (367 train / 101 val / 233 test, 360x480)")

    add_code(
        "DATA_REPO = 'https://github.com/alexgkendall/SegNet-Tutorial'\n"
        "if not os.path.isdir('data/SegNet-Tutorial/CamVid'):\n"
        "    os.makedirs('data', exist_ok=True)\n"
        "    subprocess.check_call(['git', 'clone', '--depth', '1', DATA_REPO, 'data/SegNet-Tutorial'])\n"
        "print({d: len(os.listdir(f'data/SegNet-Tutorial/CamVid/{d}')) for d in ['train', 'val', 'test']})"
    )

    add_md(
        "## 3. Project source code\n"
        "Writes the audited project modules to `src/` (matching the repository code)."
    )

    for fname in SRC_FILES:
        with open(os.path.join(ROOT, "src", fname), encoding="utf-8") as fh:
            add_code(f"%%writefile src/{fname}\n" + fh.read().rstrip("\n"))

    add_code(
        "if 'src' not in sys.path:\n"
        "    sys.path.insert(0, 'src')\n"
        "import data, metrics, models, train, evaluate, timing, figures, utils\n"
        "from IPython.display import Image, display\n\n"
        "metrics._unit_test()              # metric unit test (accumulated confusion matrix, ignore_index=11)\n"
        "data.check_and_stats()            # dataset check + class stats + median-frequency class weights\n"
        "figures.class_distribution()\n"
        "figures.sample_data()\n"
        "display(Image('figures/sample_data.png'))\n\n"
        "# Record exact runtime environment for R5 traceability\n"
        "env_lines = [\n"
        "    f'run: {RUN}',\n"
        "    f'timestamp_utc: {utils.now_utc()}',\n"
        "    f'python: {platform.python_version()}',\n"
        "    f'platform: {platform.platform()}',\n"
        "    f'cpu_cores: {os.cpu_count()}',\n"
        "    f'torch: {torch.__version__}',\n"
        "    f'cuda_available: {torch.cuda.is_available()}',\n"
        "    f'cuda_version: {torch.version.cuda}',\n"
        "    f'gpu_name: {gpu_name}',\n"
        "    f'smp: {smp.__version__}',\n"
        "]\n"
        "with open(f'results/{RUN}_environment.txt', 'w') as f:\n"
        "    f.write('\\n'.join(env_lines) + '\\n')\n"
        "print('\\n'.join(env_lines))"
    )

    add_md(
        "## 4. Train R5 at 360x480 (R4 config, AMP mixed precision, patience 5, max 60 epochs)\n"
        "Resumable: if Colab disconnects, re-run `Runtime -> Run all` and training automatically resumes "
        "from `checkpoints/R5/last.pt` on Google Drive."
    )

    add_code(
        "import json\n"
        f"cfg = json.loads(r'''{json.dumps(cfg, indent=1)}''')\n"
        "cfg['run'] = RUN\n"
        "if SMOKE_TEST:\n"
        "    cfg['epochs'] = 1\n"
        "    cfg['data'].update(limit_train=16, limit_val=8, num_workers=0)\n\n"
        "utils.save_json(cfg, f'configs/{RUN}.json')\n"
        "utils.save_json(cfg, f'results/{RUN}_config.json')\n\n"
        "summary = train.train(cfg, charge_budget=False)\n"
        "utils.save_json(summary, f'results/{RUN}_summary.json')\n"
        "shutil.copy2(f'logs/{RUN}_epochs.csv', f'results/{RUN}_epochs.csv')\n"
        "figures.plot_curves(RUN, csv_path=f'results/{RUN}_epochs.csv', out_fig=f'results/{RUN}_curves.png')\n"
        "print(json.dumps({k: summary[k] for k in ['device', 'device_name', 'amp', 'epochs_planned',\n"
        "                                          'epochs_run', 'stopped_early', 'best_epoch',\n"
        "                                          'best_val_miou', 'best_val_pixel_acc',\n"
        "                                          'train_seconds_total', 'mean_epoch_seconds']}, indent=2))\n"
        "display(Image(f'results/{RUN}_curves.png'))"
    )

    add_md(
        "## 5. Evaluate best checkpoint (validation, then test once) & qualitative figures\n"
        "Evaluates `checkpoints/R5/best.pt` on validation (at 360x480, plus cross-resolution val at 180x240 and 240x320) "
        "and once on the untouched test set (233 images), writing all `results/R5_*` metric and figure files."
    )

    add_code(
        "import pandas as pd\n"
        "lim = 8 if SMOKE_TEST else None\n\n"
        "# Validation metrics at trained resolution (360x480) + cross-resolution val checks\n"
        "val_out, _ = evaluate.evaluate_run(RUN, 'val', limit=lim)\n"
        "utils.save_json(val_out, f'results/{RUN}/val_metrics.json')\n"
        "utils.save_json(val_out, f'results/{RUN}_val_metrics.json')\n"
        "for h, w in [(180, 240), (240, 320)]:\n"
        "    v_cross, _ = evaluate.evaluate_run(RUN, 'val', size=[h, w], limit=lim)\n"
        "    utils.save_json(v_cross, f'results/{RUN}_val_metrics_at_{h}x{w}.json')\n\n"
        "# Final TEST evaluation (once, using best val mIoU checkpoint)\n"
        "test_out, per_image = evaluate.evaluate_run(RUN, 'test', limit=lim)\n"
        "utils.save_json(test_out, f'results/{RUN}_test_metrics.json')\n"
        "per_image.to_csv(f'results/{RUN}_test_per_image.csv', index=False)\n\n"
        "# Per-class TEST IoU and recall CSV\n"
        "pc_rows = [\n"
        "    {\n"
        "        'class_id': i,\n"
        "        'class': c,\n"
        "        'test_iou': test_out['per_class_iou'][c],\n"
        "        'test_recall': test_out['per_class_recall'][c],\n"
        "        'val_iou': val_out['per_class_iou'][c],\n"
        "        'val_recall': val_out['per_class_recall'][c],\n"
        "    }\n"
        "    for i, c in enumerate(utils.CLASSES)\n"
        "]\n"
        "pc_df = pd.DataFrame(pc_rows)\n"
        "pc_df.to_csv(f'results/{RUN}_test_per_class_iou.csv', index=False)\n\n"
        "print(f\"VAL  ({RUN}, 360x480): mIoU={val_out['miou']:.4f}  pixel_acc={val_out['pixel_acc']:.4f}  mean_recall={val_out['mean_recall']:.4f}\")\n"
        "print(f\"TEST ({RUN}, 360x480): mIoU={test_out['miou']:.4f}  pixel_acc={test_out['pixel_acc']:.4f}  mean_recall={test_out['mean_recall']:.4f}\")\n"
        "pc_df.round(4)"
    )

    add_code(
        "figures.confusion_matrix_fig(\n"
        "    RUN,\n"
        "    test_metrics_path=f'results/{RUN}_test_metrics.json',\n"
        "    out_csv=f'results/{RUN}_confusion_matrix.csv',\n"
        "    out_fig=f'results/{RUN}_confusion_matrix.png',\n"
        ")\n"
        "figures.qualitative(\n"
        "    RUN,\n"
        "    k=2 if SMOKE_TEST else 4,\n"
        "    per_image_csv=f'results/{RUN}_test_per_image.csv',\n"
        "    out_dir='results',\n"
        "    prefix=f'{RUN}_',\n"
        "    out_csv=f'results/{RUN}_qualitative_selection.csv',\n"
        ")\n"
        "for f in [f'results/{RUN}_confusion_matrix.png',\n"
        "          f'results/{RUN}_qualitative_best.png',\n"
        "          f'results/{RUN}_qualitative_worst.png']:\n"
        "    display(Image(f))"
    )

    add_md(
        "## 6. GPU inference time at 180x240, 240x320, 360x480\n"
        "Batch 1, `torch.inference_mode()`, 10 warm-up passes + 100 timed passes with `torch.cuda.synchronize()`. "
        "Measures FP32 (matching `evaluate.py` and CPU timing) and, when on CUDA, AMP FP16 as well."
    )

    add_code(
        "import time, numpy as np, matplotlib.pyplot as plt\n"
        "model, ck, info = evaluate.load_best(RUN)\n"
        "device = utils.get_device()\n"
        "threads = utils.setup_threads()\n"
        "dev_name = torch.cuda.get_device_name(0) if device.type == 'cuda' else f'CPU ({threads} threads)'\n"
        "n_timed = 5 if SMOKE_TEST else 100\n\n"
        "@torch.inference_mode()\n"
        "def time_model_amp(m, h, w, dev, warmup=10, n=100):\n"
        "    x = torch.randn(1, 3, h, w, device=dev)\n"
        "    for _ in range(warmup):\n"
        "        with torch.autocast('cuda', enabled=True):\n"
        "            m(x)\n"
        "    ts = []\n"
        "    for _ in range(n):\n"
        "        torch.cuda.synchronize()\n"
        "        t0 = time.perf_counter()\n"
        "        with torch.autocast('cuda', enabled=True):\n"
        "            m(x)\n"
        "        torch.cuda.synchronize()\n"
        "        ts.append((time.perf_counter() - t0) * 1000.0)\n"
        "    return np.array(ts)\n\n"
        "rows = []\n"
        "for h, w in [(180, 240), (240, 320), (360, 480)]:\n"
        "    ts = timing.time_model(model, h, w, device, warmup=10, n=n_timed)\n"
        "    row = {\n"
        "        'weights_from_run': RUN,\n"
        "        'arch': ck['config']['model']['arch'],\n"
        "        'params': info['params_total'],\n"
        "        'H': h,\n"
        "        'W': w,\n"
        "        'resolution': f'{h}x{w}',\n"
        "        'megapixels': h * w / 1e6,\n"
        "        'device': dev_name,\n"
        "        'threads': threads,\n"
        "        'batch': 1,\n"
        "        'warmup_passes': 10,\n"
        "        'timed_passes': len(ts),\n"
        "        'mean_ms': float(ts.mean()),\n"
        "        'std_ms': float(ts.std(ddof=1)),\n"
        "        'median_ms': float(np.median(ts)),\n"
        "        'min_ms': float(ts.min()),\n"
        "        'max_ms': float(ts.max()),\n"
        "        'fps': float(1000.0 / ts.mean()),\n"
        "    }\n"
        "    if device.type == 'cuda':\n"
        "        ts16 = time_model_amp(model, h, w, device, warmup=10, n=n_timed)\n"
        "        row['fp16_mean_ms'] = float(ts16.mean())\n"
        "        row['fp16_std_ms'] = float(ts16.std(ddof=1))\n"
        "        row['fp16_fps'] = float(1000.0 / ts16.mean())\n"
        "    rows.append(row)\n\n"
        "rt = pd.DataFrame(rows)\n"
        "rt.to_csv(f'results/{RUN}_gpu_timing.csv', index=False)\n\n"
        "fig, ax = plt.subplots(figsize=(5.5, 3.4))\n"
        "ax.bar(rt['resolution'], rt['mean_ms'], yerr=rt['std_ms'], capsize=4, color='#2f6db5')\n"
        "for xi, (m, s, fps) in enumerate(zip(rt['mean_ms'], rt['std_ms'], rt['fps'])):\n"
        "    ax.text(xi, m + s + 0.03 * rt['mean_ms'].max(), f'{m:.2f} +- {s:.2f} ms\\n{fps:.1f} FPS',\n"
        "            ha='center', va='bottom', fontsize=8.5)\n"
        "ax.set_ylim(0, rt['mean_ms'].max() * 1.35)\n"
        "ax.set_xlabel('input resolution (H x W)')\n"
        "ax.set_ylabel('ms / image (FP32, batch 1)')\n"
        "ax.set_title(f'{RUN} inference time ({dev_name})')\n"
        "ax.grid(axis='y', alpha=0.3, linewidth=0.5)\n"
        "fig.savefig(f'results/{RUN}_gpu_timing.png', dpi=160, bbox_inches='tight')\n"
        "display(Image(f'results/{RUN}_gpu_timing.png'))\n"
        "plt.close(fig)\n"
        "rt[['resolution', 'device', 'mean_ms', 'std_ms', 'fps'] + (['fp16_mean_ms', 'fp16_fps'] if 'fp16_mean_ms' in rt.columns else [])]"
    )

    add_md(
        "## 7. Zip all `results/R5_*` files & download\n"
        "Packages every `results/R5_*` file into `R5_results.zip`, backs up a copy to Google Drive, "
        "and triggers a browser download in Colab."
    )

    add_code(
        "import glob, zipfile\n"
        "expected_suffixes = [\n"
        "    'config.json', 'summary.json', 'epochs.csv', 'environment.txt',\n"
        "    'val_metrics.json', 'val_metrics_at_180x240.json', 'val_metrics_at_240x320.json',\n"
        "    'test_metrics.json', 'test_per_class_iou.csv', 'test_per_image.csv',\n"
        "    'confusion_matrix.csv', 'confusion_matrix.png', 'curves.png',\n"
        "    'qualitative_best.png', 'qualitative_worst.png', 'qualitative_selection.csv',\n"
        "    'gpu_timing.csv', 'gpu_timing.png',\n"
        "]\n"
        "missing = [s for s in expected_suffixes if not os.path.exists(f'results/{RUN}_{s}')]\n"
        "assert not missing, f'Missing expected result files: {missing}'\n\n"
        "r5_files = sorted(glob.glob(f'results/{RUN}_*'))\n"
        "zip_path = f'{RUN}_results.zip'\n"
        "with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:\n"
        "    for p in r5_files:\n"
        "        zf.write(p, arcname=p.replace('\\\\', '/'))\n\n"
        "print(f'Created {zip_path} with {len(r5_files)} files ({os.path.getsize(zip_path) / 1024:.1f} KB):')\n"
        "for p in r5_files:\n"
        "    print(f'  - {p} ({os.path.getsize(p) / 1024:.1f} KB)')\n\n"
        "if USE_DRIVE:\n"
        "    drive_zip = os.path.join(DRIVE_DIR, 'results', os.path.basename(zip_path))\n"
        "    shutil.copy2(zip_path, drive_zip)\n"
        "    for p in r5_files:\n"
        "        shutil.copy2(p, os.path.join(DRIVE_DIR, 'results', os.path.basename(p)))\n"
        "    print('Backed up zip and individual R5_* files to Google Drive:', os.path.join(DRIVE_DIR, 'results'))\n"
        "    from google.colab import files\n"
        "    files.download(zip_path)\n\n"
        "print('PIPELINE OK' + (' (SMOKE_TEST subset - numbers are NOT results)' if SMOKE_TEST else f' - {RUN} complete!'))"
    )

    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "gpuType": "T4",
                "provenance": [],
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = out or os.path.join(ROOT, "notebooks", "AI4201_Project16_Colab.ipynb")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(nb, f, indent=1)
        f.write("\n")
    print("wrote", out, "SMOKE_TEST =", bool(smoke), "cells =", len(cells))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    build(a.final, a.smoke, a.epochs, a.patience, a.out)
