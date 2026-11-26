"""Build notebooks/AI4201_Project16_Colab.ipynb from the current src/ files.

The notebook is self-contained: it writes the *same* source files that produced
the CPU results (via %%writefile), clones CamVid, trains the final configuration
at 360x480 with mixed precision, evaluates on val/test, times inference and plots.

    python src/build_notebook.py --final R1 [--smoke]   # --smoke sets SMOKE_TEST=True
"""
import argparse
import json
import os

import nbformat as nbf

from utils import ROOT, load_json

SRC_FILES = ["utils.py", "data.py", "metrics.py", "models.py", "figures.py", "train.py",
             "evaluate.py", "timing.py"]


def build(final, smoke, epochs=60, out=None):
    cfg = load_json(os.path.join(ROOT, "configs", f"{final}.json"))
    cfg.update(run="COLAB_360x480",
               description=f"Final configuration ({final}: {cfg['description']}) retrained at 360x480 on a GPU with mixed precision",
               epochs=epochs, patience=10, amp=True)
    cfg["data"].update(size=[360, 480], num_workers=2)
    nb = nbf.v4.new_notebook()
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    cells = [md(
        "# AI4201 Project #16 - Road-scene semantic segmentation with CamVid\n\n"
        "**Student:** Asim Abdulrahman Alharbi (ID 444005420), Mechatronics Engineering, Umm Al-Qura University\n\n"
        "Self-contained Colab notebook: installs packages, clones the CamVid 11-class SegNet split, writes the "
        "project source files (identical to `src/` of the code deliverable), trains the **final configuration at "
        "360x480 with mixed precision on a T4 GPU**, evaluates on the validation and test sets, measures inference "
        "time at three resolutions and plots the results.\n\n"
        "**How to run:** Runtime -> Change runtime type -> T4 GPU, then Runtime -> Run all.\n\n"
        "`SMOKE_TEST = True` runs the whole pipeline on a tiny subset for 1 epoch (a few minutes on CPU) to prove "
        "that everything works; keep it `False` for the real run.")]
    cells.append(code(f"SMOKE_TEST = {bool(smoke)}   # True: tiny subset, 1 epoch (pipeline check only)"))
    cells.append(code(
        "import importlib.util, subprocess, sys, os\n"
        "need = [p for p, m in [('segmentation-models-pytorch', 'segmentation_models_pytorch'), ('pandas', 'pandas'),\n"
        "                       ('matplotlib', 'matplotlib')] if importlib.util.find_spec(m) is None]\n"
        "if need:\n"
        "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q'] + need)\n"
        "import torch\n"
        "print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available(),\n"
        "      '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"))
    cells.append(md("## 1. Data: CamVid 11-class SegNet split (367 train / 101 val / 233 test, 360x480)"))
    cells.append(code(
        "DATA_REPO = 'https://github.com/alexgkendall/SegNet-Tutorial'\n"
        "if not os.path.isdir('data/SegNet-Tutorial/CamVid'):\n"
        "    os.makedirs('data', exist_ok=True)\n"
        "    subprocess.check_call(['git', 'clone', '--depth', '1', DATA_REPO, 'data/SegNet-Tutorial'])\n"
        "for d in ['src', 'configs', 'logs', 'results', 'figures', 'checkpoints']:\n"
        "    os.makedirs(d, exist_ok=True)\n"
        "print({d: len(os.listdir(f'data/SegNet-Tutorial/CamVid/{d}')) for d in ['train', 'val', 'test']})"))
    cells.append(md("## 2. Project source code\nThe cells below write the project modules to `src/` "
                    "(same code as the CPU experiments)."))
    for f in SRC_FILES:
        with open(os.path.join(ROOT, "src", f)) as fh:
            cells.append(code(f"%%writefile src/{f}\n" + fh.read().rstrip("\n")))
    cells.append(code(
        "sys.path.insert(0, 'src')\n"
        "import data, metrics, models, train, evaluate, timing, figures, utils\n"
        "from IPython.display import Image, display\n"
        "metrics._unit_test()              # metric unit test\n"
        "data.check_and_stats()            # dataset integrity check + class statistics + class weights\n"
        "figures.class_distribution(); figures.sample_data()\n"
        "display(Image('figures/sample_data.png'))"))
    cells.append(md("## 3. Train the final configuration at 360x480 (mixed precision on GPU)\n"
                    "Resumable: re-running this cell continues from `checkpoints/COLAB_360x480/last.pt`."))
    cells.append(code(
        "import json\n"
        f"cfg = json.loads(r'''{json.dumps(cfg, indent=1)}''')\n"
        "if SMOKE_TEST:\n"
        "    cfg['run'] = 'SMOKE_360x480'\n"
        "    cfg['epochs'] = 1\n"
        "    cfg['data'].update(limit_train=16, limit_val=8, num_workers=0)\n"
        "# To compare against the same configuration with train-time augmentation switched on/off, flip\n"
        "# cfg['data']['augment'] and give the run another name (cfg['run']) before training.\n"
        "RUN = cfg['run']\n"
        "utils.save_json(cfg, f'configs/{RUN}.json')\n"
        "summary = train.train(cfg, charge_budget=False)\n"
        "print(json.dumps({k: summary[k] for k in ['device', 'amp', 'epochs_run', 'best_epoch', 'best_val_miou',\n"
        "                                          'train_seconds_total']}, indent=1))\n"
        "display(Image(f'figures/{RUN}_curves.png'))"))
    cells.append(md("## 4. Evaluation of the best checkpoint (validation, then test)"))
    cells.append(code(
        "import pandas as pd\n"
        "lim = 8 if SMOKE_TEST else None\n"
        "val_out, _ = evaluate.evaluate_run(RUN, 'val', limit=lim)\n"
        "test_out, per_image = evaluate.evaluate_run(RUN, 'test', limit=lim)\n"
        "utils.save_json(val_out, f'results/{RUN}/val_metrics.json')\n"
        "utils.save_json({'split': 'test', 'final': test_out}, 'results/test_metrics.json')\n"
        "per_image.to_csv(f'results/test_per_image_{RUN}.csv', index=False)\n"
        "print(f\"val  mIoU {val_out['miou']:.4f}  pixel acc {val_out['pixel_acc']:.4f}\")\n"
        "print(f\"test mIoU {test_out['miou']:.4f}  pixel acc {test_out['pixel_acc']:.4f}\")\n"
        "pd.DataFrame({'test IoU': test_out['per_class_iou'], 'test recall': test_out['per_class_recall']}).round(4)"))
    cells.append(code(
        "figures.confusion_matrix_fig(RUN)\n"
        "figures.qualitative(RUN, k=2 if SMOKE_TEST else 4)\n"
        "for f in ['confusion_matrix.png', 'qualitative_best.png', 'qualitative_worst.png']:\n"
        "    display(Image(f'figures/{f}'))"))
    cells.append(md("## 5. Input resolution vs inference time (batch 1, 10 warm-up passes, mean +- std)"))
    cells.append(code(
        "model, ck, info = evaluate.load_best(RUN)\n"
        "device = utils.get_device()\n"
        "rows = []\n"
        "for h, w in [(180, 240), (240, 320), (360, 480)]:\n"
        "    ts = timing.time_model(model, h, w, device, warmup=10, n=5 if SMOKE_TEST else 100)\n"
        "    rows.append({'resolution': f'{h}x{w}', 'mean_ms': ts.mean(), 'std_ms': ts.std(ddof=1),\n"
        "                 'fps': 1000 / ts.mean(), 'timed_passes': len(ts),\n"
        "                 'device': torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})\n"
        "rt = pd.DataFrame(rows); rt.to_csv(f'results/{RUN}_resolution_vs_time.csv', index=False); rt"))
    cells.append(code(
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots(figsize=(5, 3.2))\n"
        "ax.bar(rt['resolution'], rt['mean_ms'], yerr=rt['std_ms'], capsize=4)\n"
        "ax.set_xlabel('input resolution (H x W)'); ax.set_ylabel('ms / image'); ax.set_title(rt['device'][0])\n"
        "fig.savefig(f'figures/{RUN}_resolution_vs_time.png', dpi=150, bbox_inches='tight')\n"
        "display(Image(f'figures/{RUN}_resolution_vs_time.png')); plt.close(fig)\n"
        "print('PIPELINE OK' + (' (SMOKE_TEST subset - numbers are NOT results)' if SMOKE_TEST else ''))"))
    nb["cells"] = cells
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["accelerator"] = "GPU"
    nb.metadata["colab"] = {"provenance": [], "gpuType": "T4"}
    out = out or os.path.join(ROOT, "notebooks", "AI4201_Project16_Colab.ipynb")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    nbf.write(nb, out)
    print("wrote", out, "SMOKE_TEST =", bool(smoke))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    build(a.final, a.smoke, a.epochs, a.out)
