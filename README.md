# AI4201 Project #16 - Road-scene semantic segmentation with CamVid

> **About this project.** Road-scene segmentation on CamVid: a model that assigns each pixel of a road image to one of 11 classes.
> **Period:** November 2026, delivered on 30 November 2026. **Where:** Machine Learning in Engineering course, Umm Al-Qura University.
> **Team:** team project of 5 members. **My role:** I built and ran the technical part: data preparation, training five models, and evaluation.
> **Status:** completed.


Student: Asim Abdulrahman Alharbi, Mechatronics Engineering, Umm Al-Qura University.
Course: AI4201 "Machine Learning for Engineering", project idea #16.

Pixel-wise segmentation of urban driving scenes into 11 classes (Sky, Building, Pole, Road, Pavement, Tree,
SignSymbol, Fence, Car, Pedestrian, Bicyclist; label 11 = void, ignored). A small U-Net trained from scratch
(baseline) is compared with a U-Net that uses an ImageNet-pretrained ResNet-18 encoder (main model), followed by
two controlled improvement experiments (class-weighted loss, input resolution) and an augmentation ablation,
a final test evaluation, error analysis and an input-resolution vs inference-time study.

**All numbers in this repository were produced on a CPU (4 cores, no GPU) at reduced settings
(240x320 input, batch 8, 18 epochs per run).**
See `HANDOFF.md` for the complete, self-contained summary of every result.

## Headline result (test set, 233 images)
| model | test mIoU | test pixel accuracy |
|---|---|---|
| final R4: Augmentation ablation: R2 configuration (class-weighted CE) with train augmentation off | 0.5427 | 0.8533 |
| baseline R0: Baseline: small U-Net from scratch, 240x320, plain CE | 0.4056 | 0.8594 |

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
(folder `CamVid/`, commit `bb68b64e72cb004b3ed927fee0f5624dd8097498`). Official dataset page:
http://mi.eng.cam.ac.uk/research/projects/VideoRec/CamVid/

## Setup and exact commands
```bash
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
python src/train.py --config configs/R4.json   # optional: augmentation off

# (optional 1-epoch probe that is later resumed: add --stop-after-epoch 1)

# evaluation of the best checkpoints
for r in R0 R1 R2 R3 R4; do python src/evaluate.py --run $r --split val; done
python src/evaluate.py --run R4 --split val --size 180 240
python src/evaluate.py --run R4 --split val --size 360 480
python src/evaluate.py --final R4 --baseline R0             # TEST: results/test_metrics.json
python src/evaluate.py --final R4 --baseline R0 --recheck   # fresh-process reproducibility check
python src/timing.py --final R4 --runs R0 R1 R2 R3 R4                # inference timing
python src/evaluate.py --table R0 R1 R2 R3 R4 --final R4 --baseline R0
python src/analysis.py --runs R0 R1 R2 R3 R4 --final R4 --baseline R0 --pairs R1:R0 R2:R1 R3:R2 R3:R1 R4:R2 R4:R0
python src/figures.py final --final R4 --baseline R0 --runs R0 R1 R2 R3 R4
python src/make_reports.py --final R4 --baseline R0 --runs R0 R1 R2 R3 R4 --res-parent R2
python src/check_handoff.py                                   # numbers in the documents vs results/
```

## Evaluating the best checkpoint
`python src/evaluate.py --final R4 --baseline R0 --recheck` reloads `checkpoints/R4/best.pt`
(and the baseline) in a fresh process, re-evaluates the test set and asserts exact equality with
`results/test_metrics.json` (result in `logs/eval_recheck.txt`). For a single run on the validation set:
`python src/evaluate.py --run R4 --split val`.

## Runtimes measured here (Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, no GPU)
| run | what | params | res | epochs run | best epoch | train time s | val mIoU | val pix acc | test mIoU | inference ms (batch 1) |
|---|---|---|---|---|---|---|---|---|---|---|
| R0 | Baseline: small U-Net from scratch, 240x320, plain CE | 1,942,747 | 240x320 | 18 | 18 | 1122 (18.7 min) | 0.4228 | 0.8780 | 0.4056 | 40.8 +- 6.0 |
| R1 | Main: U-Net + ImageNet-pretrained ResNet-18 encoder, 240x320, plain CE | 14,329,659 | 240x320 | 18 | 18 | 1554 (25.9 min) | 0.5833 | 0.9211 | - | 71.5 +- 9.2 |
| R2 | Improvement 1 (class imbalance): R1 + median-frequency class-weighted CE | 14,329,659 | 240x320 | 18 | 17 | 1551 (25.8 min) | 0.6428 | 0.8976 | - | 66.1 +- 8.1 |
| R3 | Improvement 2 (input resolution): R2 configuration (class-weighted CE) at 180x240 | 14,329,659 | 180x240 | 18 | 15 | 822 (13.7 min) | 0.6178 | 0.8847 | - | 41.6 +- 6.1 |
| R4 | Augmentation ablation: R2 configuration (class-weighted CE) with train augmentation off | 14,329,659 | 240x320 | 18 | 17 | 1458 (24.3 min) | 0.6455 | 0.9024 | 0.5427 | 72.2 +- 10.8 |

Train time = sum of epoch times (training + validation each epoch). Total training budget used (probes, runs,
smoke tests, notebook smoke run; full process wall-clock): 6782 s = 113.0 min of the
8100 s (135 min) budget; ledger in `logs/time_log.csv`.

## Notebook
`notebooks/AI4201_Project16_Colab.ipynb` is self-contained (clones the data, writes the same `src/` code, trains the
final configuration at 360x480 with mixed precision, evaluates, times, plots). It was executed here once with
`SMOKE_TEST=True` (16 train / 8 val / 8 test images, 1 epoch, CPU) to prove the pipeline runs
(`logs/notebook_smoke.txt`); it is saved with `SMOKE_TEST=False` and cleared outputs. It has not been run on a GPU here.

## Reproducibility
Seed 42 for python, numpy, torch, the DataLoader generator and `worker_init_fn`; augmentation randomness is derived
from (seed, epoch, image index). The test set is only read by `src/evaluate.py --final ...` (and the class statistics).
