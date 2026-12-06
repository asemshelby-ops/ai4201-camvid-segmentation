# Code & Notebook Audit (Phase 1)

Audit of all modules in `src/` and `notebooks/AI4201_Project16_Colab.ipynb` performed prior to the GPU (R5) run.
Existing CPU results (R0–R4) were kept untouched; any finding that would change CPU results is documented only.

## 1. Core Correctness Checklist

| Area | Status | Evidence |
|---|---|---|
| Label / void handling (`ignore_index=11`) | **PASS** | `utils.py` (`VOID=11`, `NUM_CLASSES=11`); `train.py` (`CrossEntropyLoss(ignore_index=VOID)` for both CE and weighted CE, plus unweighted val CE); `metrics.py` (`keep = t != self.ignore`, unit-tested in `logs/metric_test.txt`); `evaluate.py` (`y[k] != 11`); `figures.py` (void pixels masked black and excluded from error percentage). See INFO-1 below for `median_frequency_weights`. |
| Mask resizing (`NEAREST`) | **PASS** | `data.py:73` (augmented path: `Image.NEAREST` for mask, `Image.BILINEAR` for image) and `data.py:90` (eval/non-augmented path: `Image.NEAREST` for mask, `Image.BILINEAR` for image). `evaluate.py:71` upsamples continuous logits bilinearly before `argmax(1)` for native 360×480 scoring against unresized native masks. `models.py:77` pads image inputs only and crops logits back. |
| Accumulated confusion matrix metrics | **PASS** | `train.py:49-64` and `evaluate.py:66-82` accumulate a single `ConfusionMatrix` over the entire split before computing per-class IoU, mIoU, pixel accuracy, and mean recall. Verified by `metrics.py` unit test (`logs/metric_test.txt`) and `check_handoff.py` independent recomputation (`logs/consistency_check.txt`). |
| Seeding & resume determinism | **PASS (CPU) / NOTE (CUDA)** | `seed_everything(42)` seeds `random`, `numpy`, `torch`, and `torch.cuda.manual_seed_all`; DataLoader uses seeded `torch.Generator` + `worker_init_fn`; `CamVid` augmentation RNG is indexed by `(seed, epoch, idx)`; `train.py:143-145` reseeds per epoch for crash/resume repeatability. See INFO-2 for cuDNN flags on CUDA. |
| Test-set leakage | **PASS** | `data.py:166-173` computes class weights strictly on `train` masks (`check_and_stats` reads `test` only for integrity checks and class pixel stats). `train.py` loads `train` and `val` only; `make_followup_configs.py` selects parents by `val` mIoU; `results/` confirms only `R0` (baseline) and `R4` (final) were evaluated on `test` (`R1`–`R3` have `val_metrics.json` only). |

---

## 2. Findings & Severities

### BUG-1 — `src/figures.py:270` (`qualitative()`): GPU device crash
- **Severity:** **CRITICAL**
- **Location:** `src/figures.py:270` (also embedded in `notebooks/AI4201_Project16_Colab.ipynb`)
- **Description:** `load_best(final)` moves `model` to `get_device()` (`cuda` on a Colab T4), but `x` from `ds[int(row["index"])]` remains on CPU. Calling `model(x[None]).argmax(1)[0].numpy()` immediately fails on GPU with a CPU/CUDA device mismatch `RuntimeError`, and calling `.numpy()` on a CUDA tensor also raises a `TypeError`. This was masked because the previous notebook smoke test ran only on CPU (`CUDA: False`).
- **Effect on CPU results (R0–R4):** None.
- **Resolution:** **Fixed** in `src/figures.py` by moving `x[None]` to the model's device and calling `.cpu().numpy()` on the prediction.

### BUG-2 — `src/train.py:57-59` vs `src/evaluate.py:68`: AMP FP16/FP32 validation mismatch
- **Severity:** **HIGH**
- **Location:** `src/train.py:57-59`, `src/train.py:163`, `src/evaluate.py:68`, `src/check_handoff.py:113`
- **Description:** When `amp=True` on CUDA, `train.py:validate()` runs validation under `torch.autocast("cuda", enabled=True)` (FP16), whereas `evaluate.py:evaluate_run()` evaluates `best.pt` in FP32 without `autocast`. Small FP16 vs FP32 logit differences flip boundary pixels, causing `best_val_miou` in `logs/<run>_epochs.csv` / `results/<run>/summary.json` to disagree with `results/<run>/val_metrics.json` and failing `check_handoff.py:113` (`abs(m["miou"] - e["val_miou"].max()) < 1e-12`).
- **Effect on CPU results (R0–R4):** None (`amp` was always `False` on CPU).
- **Resolution:** **Fixed** in `src/train.py` by running `validate()` in FP32 (`enabled=False`), matching `evaluate.py` (negligible overhead on 101 validation images on T4 GPU) and computing the training loss outside `autocast` on `.float()` logits.

### BUG-3 — `notebooks/AI4201_Project16_Colab.ipynb` & `src/build_notebook.py`: Missing Drive persistence, wrong R5 settings, and output collisions
- **Severity:** **HIGH**
- **Location:** `src/build_notebook.py`, `notebooks/AI4201_Project16_Colab.ipynb`
- **Description:**
  1. Checkpoints are saved only to ephemeral `/content/checkpoints/`, so a Colab disconnect loses all progress.
  2. Notebook config uses `run="COLAB_360x480"` and `patience=10` instead of `R5` and `patience=5` (max 60 epochs).
  3. Notebook overwrites shared `results/test_metrics.json` and `figures/confusion_matrix.png` / `qualitative_*.png` instead of exporting self-contained `results/R5_*` files and zipping them for download.
- **Effect on CPU results (R0–R4):** None.
- **Resolution:** **Addressed in Phase 2** when updating `src/build_notebook.py` and rebuilding `notebooks/AI4201_Project16_Colab.ipynb`.

### BUG-4 — `src/figures.py:333, 349`: Hardcoded 5-color list silently drops 6th+ runs
- **Severity:** **MEDIUM**
- **Location:** `src/figures.py:333` (`val_miou_all_runs`), `src/figures.py:349` (`per_class_iou_fig`)
- **Description:** `zip(runs, colors)` uses a 5-element list `[C_GREY, C_BLUE, C_ORANGE, C_GREEN, C_RED]`. Passing 6 runs (`R0`–`R5`) silently truncates and omits `R5` from both figures.
- **Effect on CPU results (R0–R4):** None (only 5 runs existed).
- **Resolution:** **Fixed** in `src/figures.py` by extending the palette (adding purple `#7c3aed`, teal `#0d9488`, etc.) and indexing modulo palette length.

### BUG-5 — `src/figures.py:232` & `src/analysis.py:61`: Division by zero in confusion matrix row normalization
- **Severity:** **MEDIUM**
- **Location:** `src/figures.py:232`, `src/analysis.py:61`
- **Description:** `norm = 100 * mat / mat.sum(axis=1, keepdims=True)` produces `NaN`s if any class has 0 ground-truth pixels (which can occur during `SMOKE_TEST=True` on an 8-image test subset).
- **Effect on CPU results (R0–R4):** None (all 11 classes occur in the full 233-image test split).
- **Resolution:** **Fixed** in `src/figures.py` and `src/analysis.py` using `np.divide(..., out=np.zeros_like(mat), where=row_sum > 0)`.

### BUG-6 — `src/make_reports.py:271` (and `README.md:74`): Missing required `--pairs` flag in documented command
- **Severity:** **LOW**
- **Location:** `src/make_reports.py:271`, `README.md:74`
- **Description:** `make_reports.py:580` requires `--pairs`, but the generated command template in `make_reports.py:271` omits `--pairs {PAIRS}`.
- **Effect on CPU results (R0–R4):** None.
- **Resolution:** **Fixed** in `src/make_reports.py` (`README.md` will pick this up in Phase 3).

### BUG-7 — `src/data.py:172` & `src/metrics.py:115`: Missing `os.makedirs` before file write
- **Severity:** **LOW**
- **Location:** `src/data.py:172`, `src/metrics.py:115`
- **Description:** `check_and_stats()` creates `logs/` but not `results/` before saving `results/class_stats.csv`; `_unit_test()` does not create `logs/` before saving `logs/metric_test.txt`. Both fail if invoked in a clean checkout.
- **Effect on CPU results (R0–R4):** None.
- **Resolution:** **Fixed** by adding `os.makedirs(..., exist_ok=True)`.

### BUG-8 — `src/figures.py:267`: `qualitative(final, k=1)` fails on 1D `axes`
- **Severity:** **LOW**
- **Location:** `src/figures.py:267`
- **Description:** `plt.subplots(k, 4, ...)` squeezes the row axis when `k == 1`, causing `axes[r, c]` to fail with `IndexError`.
- **Effect on CPU results (R0–R4):** None (`k=2` and `k=4` were used).
- **Resolution:** **Fixed** by passing `squeeze=False`.

---

## 3. Informational Notes (Documented Only — Not Changed to Preserve R0–R4)

### INFO-1 — `src/data.py:119`: Median-frequency weight denominator includes void pixels
- **Severity:** **INFO**
- **Location:** `src/data.py:119`
- **Description:** `img_pix += (cnt > 0) * m.size` uses total image pixels (including ~3.95% void pixels) rather than labelled-only pixels `cnt.sum()`. This follows the standard SegNet formulation and is documented in `results/class_weights.json`. Changing it would alter class weights and invalidate comparability with CPU runs R2–R4, so it is intentionally left unchanged.

### INFO-2 — `src/utils.py:46-52`: CUDA cuDNN determinism flags and `PYTHONHASHSEED`
- **Severity:** **INFO**
- **Location:** `src/utils.py:46-52`
- **Description:** `os.environ["PYTHONHASHSEED"] = str(seed)` only takes effect if set before Python starts, and `seed_everything()` did not configure `torch.backends.cudnn.deterministic = True` / `torch.backends.cudnn.benchmark = False`. Setting these cuDNN flags has zero effect on CPU runs (R0–R4) and improves repeatability on GPU (R5); added to `utils.py` (noting that certain CUDA backward kernels such as upsampling may still exhibit minor floating-point non-determinism across runs).

### INFO-3 — `src/train.py:112`: `GradScaler("cuda", enabled=False)` on CPU
- **Severity:** **INFO**
- **Location:** `src/train.py:112`
- **Description:** Constructing `torch.amp.GradScaler("cuda", enabled=False)` when CUDA is unavailable is a safe no-op, though newer PyTorch builds may emit a warning. Guarded cleanly without changing training behavior.

### INFO-4 — Remote `origin/main` (`9ae9660`) float truncation from privacy scrub
- **Severity:** **HIGH (remote data integrity — repaired)**
- **Location:** 29 files across `results/` and `logs/` on `origin/main` (`9ae9660`)
- **Description:** When `origin/main` was rewritten to scrub the student ID, a regex matched `44\d{7}` substrings inside floating-point values (e.g. `0.344272613555784` -> `0.355784` in `results/R4/summary.json`, `0.8532622449057268` -> `0.8532622` in `logs/eval_recheck.txt`).
- **Resolution:** **Repaired** by reconciling `main` onto `origin/main` (keeping the scrubbed history and `README.md` header) and restoring the exact, uncorrupted CPU `results/` and `logs/` files from the original local commit (`2fe89aa`), plus removing the empty `""` entry left in `src/check_handoff.py:WHITELIST`.

