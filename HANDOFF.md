# HANDOFF - AI4201 Project #16: Road-scene semantic segmentation with CamVid

Self-contained technical brief for writing the report and slides. Nothing needs to be re-run.
Student: Asim Abdulrahman Alharbi, Mechatronics Engineering, Umm Al-Qura University.
Course brief: "AI4201 - 20 Project Ideas", idea #16 (task: segment urban driving scenes for perception in mobile robots /
autonomous platforms; suggested model: U-Net, FCN or DeepLabV3 with a lightweight encoder; main deliverable: mean IoU,
class IoU, segmentation examples, and comparison of input resolution versus inference time). Common deliverables in the
brief: problem definition, dataset description + class statistics + split, baseline, main architecture with diagram,
training configuration and computational-time log, at least two controlled improvement experiments, final test metrics
and qualitative examples, error analysis and limitations, reproducible notebook/code + README + best checkpoint,
final report and presentation.

**Every number below was produced by the code in `src/` and is stored in `results/` or `logs/` (file named next to
each table). Numbers were not estimated. Anything not measured is marked TBD.**

**Headline:**
- **GPU native-resolution final model R5 (360x480, Tesla T4 GPU, AMP):** test mIoU **0.6353** (pixel accuracy **0.8974**, mean recall **0.7706**; val mIoU **0.7254**); **+0.0925** test mIoU over CPU final R4 and **+0.2297** over baseline R0.
- **Controlled CPU experiments (240x320, 4 CPU cores, untouched):** final CPU model R4 test mIoU **0.5427** (pixel accuracy 0.8533) vs baseline R0 test mIoU **0.4056** (pixel accuracy 0.8594); test set = 233 images.

## 1. Environment and compute mode
Source: `logs/environment.txt`, `results/R5_environment.txt`, `requirements.txt`, `DECISIONS.md` (D1, D2, D29).
- **Controlled CPU runs (R0-R4):** Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, 16.5 GB RAM, CUDA available: False. `torch.set_num_threads(4)`. Python 3.13.18, torch 2.15.0+cpu; exact package versions in `requirements.txt`. Main resolution **240x320 (H x W)**, batch size 8, 18 epochs maximum per run (chosen from measured 1-epoch probes to fit the 8100 s = 2 h 15 min total training budget).
- **GPU native-resolution run (R5):** Google Colab **Tesla T4** GPU (CUDA 13.0, CUDA available: True), 2 CPU cores, Python 3.13.16, torch 2.14.1+cu130, `segmentation_models_pytorch` 0.6.0. Full native **360x480 (H x W)** resolution, batch size 8, AMP mixed precision (`torch.autocast`), max 60 epochs with early stopping patience 5 on val mIoU (stopped at epoch 28, best epoch 23, 294 s = 4.9 min total).
- Seed 42 everywhere (python, numpy, torch, DataLoader generator, worker_init_fn); single run per experiment.

## 2. Dataset
Source: `logs/data_check.txt`, `results/class_stats.csv`, `results/class_weights.json`, `DECISIONS.md` (D3-D5).
- CamVid, standard 11-class SegNet split. Source URL: https://github.com/alexgkendall/SegNet-Tutorial (folder `CamVid/`),
  commit `bb68b64e72cb004b3ed927fee0f5624dd8097498`. Official page (from the brief): http://mi.eng.cam.ac.uk/research/projects/VideoRec/CamVid/
- Split counts (verified): **367 train / 101 val / 233 test** images, all 480x360 (W x H) PNG, each with a mask of identical size;
  mask values within 0..11 (check result: ALL CHECKS PASSED).
- Classes in label order 0-10: Sky, Building, Pole, Road, Pavement, Tree, SignSymbol, Fence, Car, Pedestrian, Bicyclist. Label 11 = void: ignored in the loss (`ignore_index=11`) and in all metrics.
- Void share of all pixels: train 3.95%, val 1.70%, test 3.83%.

Class-frequency table (% of labelled, i.e. non-void, pixels; native 360x480 labels) and the median-frequency loss weights used in R2:

| id | class | train pixels | train % | val % | test % | median-freq weight (R2) |
|---|---|---|---|---|---|---|
| 0 | Sky | 10,682,767 | 17.54 | 9.34 | 17.75 | 0.279 |
| 1 | Building | 14,750,079 | 24.21 | 26.41 | 25.59 | 0.202 |
| 2 | Pole | 623,349 | 1.02 | 0.57 | 1.22 | 4.787 |
| 3 | Road | 20,076,880 | 32.96 | 29.46 | 26.84 | 0.149 |
| 4 | Pavement | 2,845,085 | 4.67 | 8.87 | 9.64 | 1.000 |
| 5 | Tree | 6,166,762 | 10.12 | 16.62 | 11.70 | 0.422 |
| 6 | SignSymbol | 743,859 | 1.22 | 0.91 | 1.05 | 3.847 |
| 7 | Fence | 714,595 | 1.17 | 3.13 | 1.23 | 1.974 |
| 8 | Car | 3,719,877 | 6.11 | 1.78 | 4.13 | 0.789 |
| 9 | Pedestrian | 405,385 | 0.67 | 0.66 | 0.66 | 6.375 |
| 10 | Bicyclist | 184,967 | 0.30 | 2.26 | 0.20 | 8.859 |

- Imbalance: the three largest classes (Road, Building, Sky) cover 74.71% of labelled train pixels; the four
  rarest (Pole, SignSymbol, Pedestrian, Bicyclist) together 3.21%.
- Median-frequency weights: freq(c) = pixels of c / pixels of the train images that contain c; weight(c) = median(freq) / freq(c).
- Preprocessing: images resized with bilinear interpolation, masks with nearest neighbour, to the run's resolution
  (240x320 main; 180x240 in R3); ImageNet normalisation (mean 0.485/0.456/0.406, std 0.229/0.224/0.225).
- Augmentation (train split only, applied identically to image and mask): horizontal flip with probability 0.5; random scale
  factor in [1.0, 1.25] followed by a random crop back to the training size; colour jitter on the image only
  (brightness, contrast and saturation factors each drawn from [0.8, 1.2]). Validation/test: resize + normalise only.
- The test set was used only for the class statistics above and for the final evaluation in section 6.

## 3. Models
Source: `results/model_info.json`, `src/models.py`, `figures/architecture.png`, `figures/architecture_baseline.png`.
- **Baseline (R0): small U-Net trained from scratch.** 4 encoder levels of (conv3x3 + BatchNorm + ReLU) x 2 with widths
  16-32-64-128, 2x2 max-pooling, bottleneck width 256, decoder with 2x2 transposed convolutions + skip concatenation +
  double conv, 1x1 conv head to 11 classes. Not pretrained (random init). **1,942,747 parameters.**
- **Main (R1, R2, R3, R4): U-Net with ResNet-18 encoder** (`segmentation_models_pytorch` 0.6.0, `smp.Unet("resnet18")`).
  Encoder: ResNet-18 pretrained on ImageNet (weights source: segmentation_models_pytorch encoder_weights='imagenet'), 11,176,512 parameters.
  Decoder: 5 blocks (nearest x2 upsampling, concatenation with the encoder skip, two conv3x3 + BatchNorm + ReLU) with channels
  256-128-64-32-16, the last block without a skip; head: conv3x3 to 11 classes; decoder + head 3,153,147 parameters.
  **Total 14,329,659 parameters.**
- Both models are wrapped so that the input is reflect-padded (bottom/right) to a multiple of the network stride (32 for the
  ResNet-18 U-Net, 16 for the small U-Net) and the logits are cropped back: 240x320 -> 256x320 internally for the main model,
  180x240 -> 192x256, 360x480 -> 384x480. Output is always [B, 11, H, W] at the input size.
- Smoke tests (`logs/smoke_tests.txt`): both models pass a 2-step forward/backward test (output [4, 11, 240, 320], finite loss)
  and a 50-step overfit test on 8 images (loss must fall below 50% of its initial value).

## 4. Training configuration
Source: `configs/*.json`, `results/<run>/config.json`, `results/<run>/summary.json`, `logs/<run>_epochs.csv`, `logs/time_log.csv`.
- Loss: CrossEntropy with `ignore_index=11` (R2: the same with median-frequency class weights).
- Optimizer: AdamW, weight decay 0.0001; learning rate 0.001 for the scratch model and for the decoder/head, 0.0001 for the pretrained encoder.
- Scheduler: cosine annealing stepped once per epoch down to 1% of the base learning rate over the planned epochs.
- Early stopping on val mIoU with patience 5; the best checkpoint by val mIoU is saved (`checkpoints/<run>/best.pt`), plus a
  resumable checkpoint every epoch (`last.pt`).
- Batch size 8; no mixed precision on CPU; seed 42.
- Metrics: one confusion matrix accumulated over the whole split (not averaged per batch): per-class IoU, mIoU = mean over the
  11 classes, global pixel accuracy, per-class recall. Unit test: `logs/metric_test.txt` (ALL METRIC TESTS PASSED).
- Primary metrics are computed at the run's input resolution against nearest-resized masks. "Native" metrics (secondary) upsample
  the logits bilinearly to 360x480 and use the original masks.
- Procedure per run: 1-epoch probe (kept as epoch 1) -> epochs fixed -> run resumed to the end.

Epochs actually run and time per run (train time = sum of epoch times incl. per-epoch validation):

| run | resolution | loss | augment | epochs planned | epochs run | early stop | best epoch | mean s/epoch | train time s | train time min |
|---|---|---|---|---|---|---|---|---|---|---|
| R0 | 240x320 | ce | True | 18 | 18 | no | 18 | 62.3 | 1122 | 18.7 |
| R1 | 240x320 | ce | True | 18 | 18 | no | 18 | 86.3 | 1554 | 25.9 |
| R2 | 240x320 | weighted_ce | True | 18 | 18 | no | 17 | 86.2 | 1551 | 25.8 |
| R3 | 180x240 | weighted_ce | True | 18 | 18 | no | 15 | 45.7 | 822 | 13.7 |
| R4 | 240x320 | weighted_ce | False | 18 | 18 | no | 17 | 81.0 | 1458 | 24.3 |
| R5 | 360x480 | weighted_ce | False | 60 | 28 | yes | 23 | 10.5 | 294 | 4.9 |

*(R0-R4 ran on 4 CPU cores; R5 ran separately on a Colab Tesla T4 GPU with AMP mixed precision and is not charged to the CPU budget ledger below.)*

Computational-time log (budget ledger, `logs/time_log.csv`; every training process charged at full process wall-clock):

| time (UTC) | item | category | seconds | cumulative s | remaining s |
|---|---|---|---|---|---|
| 2026-11-26T13:27:36Z | smoke_tests | smoke | 152.4 | 152.4 | 7947.6 |
| 2026-11-26T13:29:16Z | R0 | probe | 73.8 | 226.2 | 7873.8 |
| 2026-11-26T13:30:55Z | R1 | probe | 96.0 | 322.2 | 7777.8 |
| 2026-11-26T13:49:10Z | R0 | run | 1057.4 | 1379.6 | 6720.4 |
| 2026-11-26T14:13:48Z | R1 | run | 1475.1 | 2854.7 | 5245.3 |
| 2026-11-26T14:15:23Z | R2 | probe | 92.6 | 2947.3 | 5152.7 |
| 2026-11-26T14:40:03Z | R2 | run | 1477.2 | 4424.5 | 3675.5 |
| 2026-11-26T14:41:00Z | R3 | probe | 48.4 | 4472.9 | 3627.1 |
| 2026-11-26T14:54:12Z | R3 | run | 790.5 | 5263.4 | 2836.6 |
| 2026-11-26T14:55:44Z | R4 | probe | 88.2 | 5351.6 | 2748.4 |
| 2026-11-26T15:18:52Z | R4 | run | 1386.2 | 6737.8 | 1362.2 |
| 2026-11-26T15:26:31Z | notebook_smoke | notebook | 44.3 | 6782.1 | 1317.9 |

Total charged: **6782 s = 113.0 min** of the 8100 s (135 min) budget.

## 5. Experiments (hypothesis -> what changed -> result -> conclusion)
Source: `EXPERIMENTS.md`, `results/experiments_table.csv`, `results/val_per_class_all_runs.csv`, `results/val_per_class_deltas.csv`. All comparisons use the validation set.

| run | what | params | res | epochs run | best epoch | train time s | val mIoU | val pix acc | test mIoU | inference ms (batch 1) |
|---|---|---|---|---|---|---|---|---|---|---|
| R0 | Baseline: small U-Net from scratch, 240x320, plain CE | 1,942,747 | 240x320 | 18 | 18 | 1122 (18.7 min) | 0.4228 | 0.8780 | 0.4056 | 40.8 +- 6.0 |
| R1 | Main: U-Net + ImageNet-pretrained ResNet-18 encoder, 240x320, plain CE | 14,329,659 | 240x320 | 18 | 18 | 1554 (25.9 min) | 0.5833 | 0.9211 | - | 71.5 +- 9.2 |
| R2 | Improvement 1 (class imbalance): R1 + median-frequency class-weighted CE | 14,329,659 | 240x320 | 18 | 17 | 1551 (25.8 min) | 0.6428 | 0.8976 | - | 66.1 +- 8.1 |
| R3 | Improvement 2 (input resolution): R2 configuration (class-weighted CE) at 180x240 | 14,329,659 | 180x240 | 18 | 15 | 822 (13.7 min) | 0.6178 | 0.8847 | - | 41.6 +- 6.1 |
| R4 | Augmentation ablation: R2 configuration (class-weighted CE) with train augmentation off | 14,329,659 | 240x320 | 18 | 17 | 1458 (24.3 min) | 0.6455 | 0.9024 | 0.5427 | 72.2 +- 10.8 |
| **R5** | **GPU native-resolution run (R4 settings) at 360x480, AMP, Tesla T4 GPU** | **14,329,659** | **360x480** | **28** | **23** | **294 (4.9 min)** | **0.7254** | **0.9335** | **0.6353** | **10.7 +- 0.1** |

### R0
- **Hypothesis (written before the run):** With only 367 training images and a short CPU schedule, a from-scratch U-Net learns the large classes (Sky, Road, Building, Tree) but has near-zero IoU on thin/rare classes (Pole, SignSymbol, Pedestrian, Bicyclist); val mIoU clearly below the pretrained model.
- **What changed:** Reference run: small U-Net from scratch (1.94M params), 240x320, plain CE, lr 1e-3, augmentation on (`configs/R0.json`).
- **Result:** best val mIoU **0.4228** at epoch 18 of 18 run (18 planned, early stop: no); val pixel accuracy 0.8780; val mIoU at native 360x480 0.4230; training time 1122 s (18.7 min) on 4 CPU cores. Val IoU of rare classes: Pole 0.0000, SignSymbol 0.0000, Pedestrian 0.0000, Bicyclist 0.0000; large classes: Sky 0.9426, Building 0.8237, Road 0.9467. Hypothesis confirmed: the large classes are learned, while Pole, SignSymbol, Pedestrian and Bicyclist (and also Fence) have zero val IoU.
- **One-line conclusion:** A from-scratch small U-Net is a weak baseline: it segments the dominant classes but misses every thin or rare class.

### R1
- **Hypothesis (written before the run):** ImageNet features give a much higher val mIoU than R0 in the same number of epochs, with the largest gains on object classes (Car, Pedestrian, Bicyclist, SignSymbol) that the scratch model cannot learn from 367 images.
- **What changed:** vs R0: the model only - U-Net with ImageNet-pretrained ResNet-18 encoder (encoder lr 1e-4, decoder/head lr 1e-3); data, loss, schedule, epochs identical (`configs/R1.json`).
- **Result:** best val mIoU **0.5833** at epoch 18 of 18 run (18 planned, early stop: no); val pixel accuracy 0.9211; val mIoU at native 360x480 0.5832; training time 1554 s (25.9 min) on 4 CPU cores. Difference to R0 in val mIoU: +0.1605. Per-class val IoU change R1-R0: Sky -0.0006, Building +0.0631, Pole +0.0242, Road +0.0152, Pavement +0.0614, Tree +0.1055, SignSymbol +0.4132, Fence +0.6242, Car +0.1422, Pedestrian +0.3148, Bicyclist +0.0019. Hypothesis confirmed for mIoU and for SignSymbol, Fence, Pedestrian and Car; not confirmed for Bicyclist and Pole, which stay near zero with plain CE.
- **One-line conclusion:** ImageNet pretraining of the encoder is the single largest improvement over the baseline on validation.

### R2
- **Hypothesis (written before the run):** Up-weighting rare classes raises IoU/recall on Pole, SignSymbol, Pedestrian and Bicyclist; the price is lower precision on neighbouring classes, so pixel accuracy should drop slightly; net mIoU effect uncertain.
- **What changed:** vs R1: the loss only - CE with median-frequency class weights from the train split (`configs/R2.json`, `results/class_weights.json`).
- **Result:** best val mIoU **0.6428** at epoch 17 of 18 run (18 planned, early stop: no); val pixel accuracy 0.8976; val mIoU at native 360x480 0.6431; training time 1551 s (25.8 min) on 4 CPU cores. Difference to R1: val mIoU +0.0595, val pixel accuracy -0.0235, mean recall +0.1494. IoU change on rare classes: Pole +0.1287, SignSymbol -0.1399, Pedestrian +0.0165, Bicyclist +0.6134; recall change on rare classes: Pole +0.3581, SignSymbol +0.3544, Pedestrian +0.1571, Bicyclist +0.9005. Hypothesis mostly confirmed: recall rises on all four rare classes and IoU rises on Pole, Pedestrian and Bicyclist, but SignSymbol IoU falls (more false positives) and pixel accuracy drops; unexpectedly Car IoU rises strongly, and val mIoU is clearly higher than R1.
- **One-line conclusion:** Median-frequency class weighting is the most useful improvement tried: it trades some pixel accuracy and Building/Pavement/SignSymbol IoU for large gains on Bicyclist, Car and Pole and a higher mIoU.

### R3
- **Hypothesis (written before the run):** Inference is faster (roughly in proportion to pixel count) but mIoU is lower; thin/small classes (Pole, SignSymbol, Pedestrian, Bicyclist) lose the most IoU, large classes (Sky, Road, Building) lose little.
- **What changed:** vs its parent (the better of R1/R2 by val mIoU): input resolution only, 180x240 instead of 240x320 (`configs/R3.json`).
- **Result:** Parent = R2 (better val mIoU of R1/R2). best val mIoU **0.6178** at epoch 15 of 18 run (18 planned, early stop: no); val pixel accuracy 0.8847; val mIoU at native 360x480 0.6187; training time 822 s (13.7 min) on 4 CPU cores. Difference to R2: val mIoU -0.0250 at input resolution, -0.0244 at native 360x480. Inference 41.6 ms vs 66.1 ms per image (24.0 vs 15.1 FPS). Native-resolution IoU change on rare classes: Pole -0.0525, SignSymbol -0.0171, Pedestrian +0.0382, Bicyclist -0.0149; on large classes: Sky -0.0008, Building -0.0337, Road -0.0041. Hypothesis partly confirmed: inference is faster and mIoU is lower; Pole loses about a third of its IoU, but the largest absolute loss is Car (not a thin class) and Pedestrian IoU is higher at the lower resolution.
- **One-line conclusion:** Lowering the resolution to 180x240 cuts CPU inference time by more than a third at the cost of a few points of mIoU.

### R4
- **Hypothesis (written before the run):** With only 367 training images, removing augmentation lowers val mIoU and widens the train/val loss gap (more overfitting).
- **What changed:** vs its parent: train-time augmentation switched off only (`configs/R4.json`).
- **Result:** Parent = R2. best val mIoU **0.6455** at epoch 17 of 18 run (18 planned, early stop: no); val pixel accuracy 0.9024; val mIoU at native 360x480 0.6459; training time 1458 s (24.3 min) on 4 CPU cores. Difference to R2: val mIoU +0.0027. Final-epoch train loss 0.2201 vs 0.3454 (R2); final-epoch val loss (weighted CE) 0.5587 vs 0.3931; final-epoch unweighted val CE 0.3243 vs 0.3241; val pixel accuracy difference +0.0048. Per-class val IoU change R4-R2: Sky -0.0052, Building +0.0089, Pole -0.0549, Road +0.0127, Pavement +0.0116, Tree -0.0083, SignSymbol +0.0246, Fence +0.0156, Car -0.0142, Pedestrian +0.0130, Bicyclist +0.0257. Hypothesis not confirmed for mIoU (no-augmentation is marginally higher, a difference too small to separate from seed noise with one run each); confirmed for overfitting signs: lower train loss and clearly higher weighted validation loss without augmentation. Note: R2's train loss is measured on augmented images, so the train-loss comparison is not like-for-like.
- **One-line conclusion:** With an 18-epoch CPU schedule, switching augmentation off does not hurt validation mIoU (near-tie with R2), but it increases the train/validation gap; R4 has the highest val mIoU and was therefore selected as the final model by the pre-set rule.

### R5 (GPU native-resolution final run)
- **What changed vs R4:** Same architecture, loss, optimizer, seed, and `augment: false` as R4, trained at full native **360x480** resolution on a Colab **Tesla T4** GPU with AMP mixed precision (`amp: true`), max 60 epochs, early stopping patience 5 on val mIoU (`configs/R5.json`, `results/R5_config.json`).
- **Result:** best val mIoU **0.7254** at epoch 23 of 28 run (60 planned, early stop: yes, patience 5); val pixel accuracy **0.9335**; val mean recall **0.8477**; training time **294 s (4.9 min, 10.5 s/epoch)** on Tesla T4 (`results/R5_summary.json`, `results/R5_epochs.csv`, `results/R5_val_metrics.json`). Difference to CPU R4: val mIoU **+0.0799**, val pixel accuracy **+0.0311**. Test set (233 images, `results/R5_test_metrics.json`): test mIoU **0.6353** (**+0.0925** vs CPU R4, **+0.2297** vs R0), test pixel accuracy **0.8974** (**+0.0441** vs CPU R4), test mean recall **0.7706** (**+0.0565** vs CPU R4).
- **One-line conclusion:** Training the final R4 configuration to convergence at full native 360x480 resolution on a T4 GPU raises test mIoU by +0.0925 (improving all 11 classes) while cutting training time by ~5x and inference latency by 12.2x (FP32) to 18.3x (FP16).

Per-class validation IoU of every run (`results/val_per_class_all_runs.csv`, `results/R5_val_metrics.json`):

| class | R0 | R1 | R2 | R3 | R4 | R5 (GPU 360x480) |
|---|---|---|---|---|---|---|
| Sky | 0.9426 | 0.9421 | 0.9401 | 0.9402 | 0.9349 | 0.9393 |
| Building | 0.8237 | 0.8868 | 0.7830 | 0.7510 | 0.7919 | 0.8733 |
| Pole | 0.0000 | 0.0242 | 0.1529 | 0.1045 | 0.0980 | 0.1607 |
| Road | 0.9467 | 0.9619 | 0.9306 | 0.9225 | 0.9433 | 0.9490 |
| Pavement | 0.7959 | 0.8574 | 0.7892 | 0.7733 | 0.8007 | 0.8126 |
| Tree | 0.7848 | 0.8903 | 0.9024 | 0.8722 | 0.8942 | 0.9106 |
| SignSymbol | 0.0000 | 0.4132 | 0.2733 | 0.2566 | 0.2979 | 0.4630 |
| Fence | 0.0000 | 0.6242 | 0.5653 | 0.5185 | 0.5809 | 0.6875 |
| Car | 0.3573 | 0.4996 | 0.7876 | 0.6883 | 0.7734 | 0.8568 |
| Pedestrian | 0.0000 | 0.3148 | 0.3312 | 0.3693 | 0.3443 | 0.5451 |
| Bicyclist | 0.0000 | 0.0019 | 0.6153 | 0.5994 | 0.6409 | 0.7820 |
| **mIoU** | **0.4228** | **0.5833** | **0.6428** | **0.6178** | **0.6455** | **0.7254** |
| pixel accuracy | 0.8780 | 0.9211 | 0.8976 | 0.8847 | 0.9024 | 0.9335 |
| mIoU native 360x480 | 0.4230 | 0.5832 | 0.6431 | 0.6187 | 0.6459 | 0.7254 |

## 6. Final test results
Source: `results/test_metrics.json`, `results/test_per_class_iou.csv`, `results/R5_test_metrics.json`, `results/R5_test_per_class_iou.csv`, `results/R5_comparison.json`, `logs/eval_recheck.txt`.
- **Controlled CPU final model = R4** (Augmentation ablation: R2 configuration (class-weighted CE) with train augmentation off), checkpoint `checkpoints/R4/best.pt` (epoch 17).
  Selection rule: highest validation mIoU among the runs at the main resolution; R4 has the highest validation mIoU of all CPU runs, so it is the final model by the pre-set rule; R2 (identical except that augmentation is on) is within a few thousandths and is an equally defensible choice - see DECISIONS.md D23. Only R4 and the baseline R0 were evaluated on the test set in the CPU suite.
- **GPU native-resolution final model = R5** (R4 configuration trained at 360x480 with AMP on Tesla T4 GPU, best checkpoint epoch 23 of 28, early-stopped with patience 5), evaluated once on the same 233-image test set (`results/R5_test_metrics.json`).
- Test set: 233 images, evaluated once per final model after selection finished. Baseline = R0, checkpoint epoch 18.
- A fresh process re-evaluated both CPU checkpoints (R4, R0) and reproduced `results/test_metrics.json` exactly (`logs/eval_recheck.txt`: RECHECK PASSED). For R5, `results/R5_val_metrics.json` matches `max(results/R5_epochs.csv["val_miou"])` to `< 1e-12`.

Overall test metrics:

| model | mIoU | pixel accuracy | mean recall | mIoU native 360x480 | pixel acc native 360x480 |
|---|---|---|---|---|---|
| **GPU final R5 (360x480)** | **0.6353** | **0.8974** | **0.7706** | **0.6353** | **0.8974** |
| CPU final R4 (240x320) | 0.5427 | 0.8533 | 0.7141 | 0.5433 | 0.8537 |
| CPU baseline R0 (240x320) | 0.4056 | 0.8594 | 0.4681 | 0.4058 | 0.8596 |
| difference (CPU R4 - R0) | +0.1372 | -0.0061 | +0.2460 | +0.1374 | -0.0059 |
| **difference (GPU R5 - CPU R4)** | **+0.0925** | **+0.0441** | **+0.0565** | **+0.0920** | **+0.0437** |
| **difference (GPU R5 - R0)** | **+0.2297** | **+0.0380** | **+0.3025** | **+0.2294** | **+0.0378** |

Per-class test IoU and recall (CPU R4 & R0 at 240x320; GPU R5 at native 360x480):

| class | IoU GPU R5 | IoU CPU R4 | IoU R0 | gain R5 - R4 | gain R4 - R0 | recall GPU R5 | recall CPU R4 | recall R0 | IoU R4 native |
|---|---|---|---|---|---|---|---|---|---|
| Sky | 0.9149 | 0.9042 | 0.9111 | +0.0107 | -0.0068 | 0.9471 | 0.9375 | 0.9463 | 0.9037 |
| Building | 0.8006 | 0.7092 | 0.7429 | +0.0914 | -0.0337 | 0.8670 | 0.7757 | 0.9145 | 0.7102 |
| Pole | 0.2834 | 0.1746 | 0.0000 | +0.1088 | +0.1746 | 0.5173 | 0.5189 | 0.0000 | 0.1745 |
| Road | 0.9228 | 0.8961 | 0.8849 | +0.0267 | +0.0112 | 0.9433 | 0.9413 | 0.9641 | 0.8962 |
| Pavement | 0.7807 | 0.6985 | 0.6523 | +0.0822 | +0.0462 | 0.9465 | 0.8476 | 0.7534 | 0.6986 |
| Tree | 0.7443 | 0.6997 | 0.6677 | +0.0446 | +0.0320 | 0.8794 | 0.8293 | 0.8090 | 0.7004 |
| SignSymbol | 0.3928 | 0.2431 | 0.0000 | +0.1497 | +0.2431 | 0.6246 | 0.5981 | 0.0000 | 0.2443 |
| Fence | 0.3739 | 0.2492 | 0.0000 | +0.1246 | +0.2492 | 0.4889 | 0.4022 | 0.0000 | 0.2497 |
| Car | 0.7861 | 0.7464 | 0.6026 | +0.0397 | +0.1438 | 0.8502 | 0.8188 | 0.7620 | 0.7468 |
| Pedestrian | 0.4874 | 0.3148 | 0.0000 | +0.1727 | +0.3148 | 0.7331 | 0.7286 | 0.0000 | 0.3155 |
| Bicyclist | 0.5009 | 0.3344 | 0.0000 | +0.1664 | +0.3344 | 0.6788 | 0.4570 | 0.0000 | 0.3359 |
| **mean** | **0.6353** | **0.5427** | **0.4056** | **+0.0925** | **+0.1372** | **0.7706** | **0.7141** | **0.4681** | **0.5433** |

- Validation vs test for GPU R5: val mIoU 0.7254, test mIoU 0.6353 (-0.0902).
- Validation vs test for CPU R4: val mIoU 0.6455, test mIoU 0.5427 (-0.1027).
- Validation vs test for CPU baseline R0: val mIoU 0.4228, test mIoU 0.4056.

## 7. Resolution vs inference time
Source: `results/resolution_vs_time.csv`, `results/timing_all.csv`, `results/R5_gpu_timing.csv`, `figures/resolution_vs_time.png`, `results/R5_gpu_timing.png`.
- **CPU timing:** **CPU (4 threads)** (Intel(R) Xeon(R) Processor @ 2.10GHz); batch 1; `torch.inference_mode()`; 10 warm-up passes then 100 timed passes; mean +- sample std; FPS = 1000 / mean ms; R4 weights (ResNet-18 U-Net, 14,329,659 params).
- **GPU timing:** **Tesla T4** GPU (Colab); batch 1; `torch.inference_mode()` with `torch.cuda.synchronize()`; 10 warm-up passes then 100 timed passes; R5 weights (identical architecture & parameter count) timed in both FP32 and AMP FP16.

| resolution (H x W) | megapixels | CPU ms (FP32) | CPU FPS | GPU T4 ms (FP32) | GPU T4 FPS (FP32) | GPU T4 ms (FP16) | GPU T4 FPS (FP16) | run trained at res | val mIoU (trained) | val mIoU native (trained) | test mIoU (trained) | val mIoU R4 weights (no retrain) | val mIoU R5 weights (no retrain) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 180x240 | 0.0432 | 40.6 +- 5.0 | 24.6 | 4.9 +- 1.0 | 202.1 | 5.3 +- 0.7 | 187.7 | R3 (CPU) | 0.6178 | 0.6187 | TBD | 0.6148 | 0.6230 |
| 240x320 | 0.0768 | 72.2 +- 10.8 | 13.9 | 6.0 +- 0.2 | 165.9 | 5.5 +- 0.9 | 180.7 | R4 (CPU) | 0.6455 | 0.6459 | 0.5427 | 0.6455 | 0.6924 |
| 360x480 | 0.1728 | 130.0 +- 15.6 | 7.7 | 10.7 +- 0.1 | 93.6 | 7.1 +- 0.6 | 140.5 | **R5 (GPU)** | **0.7254** | **0.7254** | **0.6353** | 0.6475 | **0.7254** |

- GPU vs CPU speedup (Tesla T4 vs 4 CPU cores): at 180x240 **8.2x** (FP32) / **7.6x** (FP16); at 240x320 **12.0x** (FP32) / **13.0x** (FP16); at 360x480 **12.2x** (FP32) / **18.3x** (FP16). At the smallest input (180x240), FP16 kernel/autocast overhead slightly exceeds FP32 (5.3 vs 4.9 ms), while at native 360x480 AMP FP16 cuts latency from 10.7 ms (93.6 FPS) to 7.1 ms (140.5 FPS).
- Test mIoU is reported only for the final models (R4 at 240x320, R5 at 360x480, plus baseline R0); R3 (180x240) was evaluated on validation only.
- Caution when comparing rows: R3 (180x240, 18 CPU epochs, augment on), R4 (240x320, 18 CPU epochs, augment off), and R5 (360x480, 28 GPU epochs to early-stopping convergence, augment off) differ in schedule length as well as resolution. The strictly controlled CPU resolution pair is R3 vs R2: val mIoU 0.6178 at 180x240 vs 0.6428 at 240x320 (native 360x480 scoring: 0.6187 vs 0.6431).
- The last two columns apply the 240x320-trained R4 weights and 360x480-trained R5 weights across all three resolutions without retraining (validation set).
- CPU inference time of every run at its own training resolution (`results/timing_all.csv`): R0 (240x320) 40.8 +- 6.0 ms; R1 (240x320) 71.5 +- 9.2 ms; R2 (240x320) 66.1 +- 8.1 ms; R3 (180x240) 41.6 +- 6.1 ms; R4 (240x320) 72.2 +- 10.8 ms.

## 8. Error analysis facts (copy of `ERROR_FACTS.md`)


Final model = R4 (Augmentation ablation: R2 configuration (class-weighted CE) with train augmentation off); test set = 233 images; metrics at 240x320 unless stated.

### 1. Worst classes and top confusions (TEST, final model)
Sources: `results/test_per_class_iou.csv`, `results/top_confusions.csv`, `figures/confusion_matrix.png`.
- Worst class #1 by IoU: **Pole** - IoU 0.1746, recall 0.5189.
- Worst class #2 by IoU: **SignSymbol** - IoU 0.2431, recall 0.5981.
- Worst class #3 by IoU: **Fence** - IoU 0.2492, recall 0.4022.
- Final R4 vs baseline R0 on TEST: mIoU 0.5427 vs 0.4056 (+0.1372); pixel accuracy 0.8533 vs 0.8594 (-0.0061); mean recall 0.7141 vs 0.4681.
- Baseline R0 has test IoU exactly 0 on 5 classes (Pole, SignSymbol, Fence, Pedestrian, Bicyclist): it never predicts them correctly.
- Final R4: validation mIoU 0.6455 vs test mIoU 0.5427 (-0.1027).
- Best 3 classes by IoU: Sky 0.9042, Road 0.8961, Car 0.7464.
- Top confusion pairs, row-normalised (% of the ground-truth class's pixels predicted as another class):
  - Fence -> Building: 32.53% (68959 pixels)
  - Bicyclist -> Pedestrian: 27.65% (9366 pixels)
  - SignSymbol -> Building: 24.91% (45056 pixels)
  - Pole -> Building: 18.76% (39572 pixels)
  - Pavement -> Road: 12.12% (200975 pixels)
  - Pole -> Tree: 10.11% (21323 pixels)
  - Bicyclist -> Pole: 9.75% (3303 pixels)
  - Pedestrian -> Pole: 9.66% (10931 pixels)
- Top confusion pairs by absolute pixel count:
  - Building -> Pole: 249098 pixels (5.66% of Building)
  - Road -> Pavement: 224082 pixels (4.85% of Road)
  - Building -> SignSymbol: 216473 pixels (4.92% of Building)
  - Building -> Tree: 201149 pixels (4.57% of Building)
  - Pavement -> Road: 200975 pixels (12.12% of Pavement)

### 2. What the qualitative figures show (only what is visible)
Sources: `figures/qualitative_worst.png`, `figures/qualitative_best.png`, `results/qualitative_selection.csv`.
- Worst 4 test images by per-image mIoU: Seq05VD_f02610.png (mIoU 0.165, 49.0% of labelled pixels wrong); Seq05VD_f03570.png (mIoU 0.295, 21.7% of labelled pixels wrong); Seq05VD_f03450.png (mIoU 0.304, 22.4% of labelled pixels wrong); 0001TP_009990.png (mIoU 0.326, 22.6% of labelled pixels wrong).
- Best 4 test images by per-image mIoU: 0001TP_009750.png (mIoU 0.622, 11.6% of labelled pixels wrong); 0001TP_008610.png (mIoU 0.616, 12.7% of labelled pixels wrong); Seq05VD_f04890.png (mIoU 0.614, 7.1% of labelled pixels wrong); Seq05VD_f03000.png (mIoU 0.599, 13.5% of labelled pixels wrong).
- Worst #1 (Seq05VD_f02610, junction with a traffic light): the ground-truth mask does not match the image in the upper-left part (mask shows Sky/Tree/SignSymbol where the image shows a building facade, and the Pavement regions have straight block-shaped edges); the prediction follows the image (Building on the left), so a large share of the counted errors in this image come from the image/label mismatch, not only from the model.
- Worst #2 (Seq05VD_f03570): a long painted (graffiti) wall labelled Building is broken up into patches of SignSymbol, Pole, Car and Pedestrian; the Fence on the right is predicted as Building; the wide Pavement area at the bottom-left is predicted as Road.
- Worst #3 (Seq05VD_f03450, bridge with railings): the railings (Fence) are predicted as Building/Pavement on the right side and only partly as Fence on the left; the left Pavement is predicted as Road; the cyclist is predicted as Pedestrian instead of Bicyclist.
- Worst #4 (0001TP_009990): very dark, low-light frame; the pedestrian-with-bicycle region is fragmented into Bicyclist, Car, Pedestrian and Fence patches, a Tree region in front of the building is predicted as Building, and several spurious Pole segments appear.
- Three of the four worst images come from the Seq05VD sequence and show wide Pavement or Fence areas; the fourth is the darkest scene type (0001TP dusk sequence).
- In the four best images the error maps are mostly thin red outlines along class boundaries (car outlines, tree/sky edges, road/pavement edge) plus small blobs: errors concentrate at boundaries and on small or distant objects near the vanishing point.
- Poles are predicted visibly thicker than in the ground truth, and small spurious SignSymbol and Pole blobs appear on building facades (over-prediction of the up-weighted rare classes).
- Even the best images have a noticeable share of wrong labelled pixels (see the percentages above); no test image is segmented almost perfectly.
- Large regions of Sky, Road and Building are consistently correct in all eight images; void regions (black) are excluded from the error maps.

### 3. Resolution effect: R3 (180x240) vs R2 (240x320), validation set, per class
Source: `results/val_per_class_deltas.csv`, `results/val_per_class_all_runs.csv`. "native" = logits upsampled to 360x480 and scored on the original masks (same ground truth for both runs).
- val mIoU: R2 0.6428 -> R3 0.6178 (-0.0250) at input resolution; native 360x480: 0.6431 -> 0.6187 (-0.0244).
| class | R2 IoU | R3 IoU | diff (input res) | R2 IoU native | R3 IoU native | diff (native) |
|---|---|---|---|---|---|---|
| Sky | 0.9401 | 0.9402 | +0.0001 | 0.9401 | 0.9393 | -0.0008 |
| Building | 0.7830 | 0.7510 | -0.0319 | 0.7834 | 0.7497 | -0.0337 |
| Pole | 0.1529 | 0.1045 | -0.0484 | 0.1538 | 0.1014 | -0.0525 |
| Road | 0.9306 | 0.9225 | -0.0081 | 0.9307 | 0.9266 | -0.0041 |
| Pavement | 0.7892 | 0.7733 | -0.0159 | 0.7896 | 0.7764 | -0.0133 |
| Tree | 0.9024 | 0.8722 | -0.0303 | 0.9029 | 0.8735 | -0.0294 |
| SignSymbol | 0.2733 | 0.2566 | -0.0167 | 0.2730 | 0.2559 | -0.0171 |
| Fence | 0.5653 | 0.5185 | -0.0468 | 0.5652 | 0.5237 | -0.0415 |
| Car | 0.7876 | 0.6883 | -0.0993 | 0.7877 | 0.6888 | -0.0989 |
| Pedestrian | 0.3312 | 0.3693 | +0.0381 | 0.3321 | 0.3703 | +0.0382 |
| Bicyclist | 0.6153 | 0.5994 | -0.0159 | 0.6154 | 0.6004 | -0.0149 |
- Largest native-IoU losses at the lower resolution: Car -0.0989, Pole -0.0525, Fence -0.0415, Building -0.0337.
- Smallest changes / gains: Road -0.0041, Sky -0.0008, Pedestrian +0.0382.
- Inference time (batch 1, CPU (4 threads)): R3 41.6 ms (24.0 FPS) vs R2 66.1 ms (15.1 FPS).
- R3 vs R1 (NOT a controlled comparison: differs in loss AND resolution): val mIoU +0.0345 (R1 0.5833, R3 0.6178); per class: Sky -0.0018, Building -0.1358, Pole +0.0803, Road -0.0394, Pavement -0.0841, Tree -0.0181, SignSymbol -0.1566, Fence -0.1057, Car +0.1887, Pedestrian +0.0546, Bicyclist +0.5975.
- The resolution effect is not limited to thin classes: Car has the largest absolute IoU loss, followed by Pole, Fence and Building; relative to its starting IoU, Pole loses the most.
- Pedestrian IoU is higher at the lower resolution in this single-seed comparison, so the 'small objects always suffer most' hypothesis is only partly supported.
- Input-resolution and native-resolution differences agree closely, so the conclusion does not depend on which ground-truth resolution is used.

### 4. Class-weighting effect: R2 (median-frequency weighted CE) vs R1 (plain CE), validation set, per class
Source: `results/val_per_class_deltas.csv`, `results/val_per_class_all_runs.csv`, `results/class_weights.json`.
- val mIoU: R1 0.5833 -> R2 0.6428 (+0.0595); pixel accuracy 0.9211 -> 0.8976 (-0.0235); mean recall 0.6989 -> 0.8483 (+0.1494).
| class | loss weight | R1 IoU | R2 IoU | IoU diff | R1 recall | R2 recall | recall diff |
|---|---|---|---|---|---|---|---|
| Sky | 0.279 | 0.9421 | 0.9401 | -0.0019 | 0.9716 | 0.9713 | -0.0003 |
| Building | 0.202 | 0.8868 | 0.7830 | -0.1038 | 0.9324 | 0.7920 | -0.1404 |
| Pole | 4.787 | 0.0242 | 0.1529 | +0.1287 | 0.0247 | 0.3828 | +0.3581 |
| Road | 0.149 | 0.9619 | 0.9306 | -0.0313 | 0.9745 | 0.9324 | -0.0421 |
| Pavement | 1.000 | 0.8574 | 0.7892 | -0.0682 | 0.9619 | 0.9704 | +0.0085 |
| Tree | 0.422 | 0.8903 | 0.9024 | +0.0122 | 0.9761 | 0.9529 | -0.0231 |
| SignSymbol | 3.847 | 0.4132 | 0.2733 | -0.1399 | 0.4479 | 0.8023 | +0.3544 |
| Fence | 1.974 | 0.6242 | 0.5653 | -0.0589 | 0.7643 | 0.8500 | +0.0858 |
| Car | 0.789 | 0.4996 | 0.7876 | +0.2881 | 0.9497 | 0.9345 | -0.0152 |
| Pedestrian | 6.375 | 0.3148 | 0.3312 | +0.0165 | 0.6833 | 0.8405 | +0.1571 |
| Bicyclist | 8.859 | 0.0019 | 0.6153 | +0.6134 | 0.0019 | 0.9024 | +0.9005 |
- Rare classes (Pole, SignSymbol, Pedestrian, Bicyclist) IoU change: Pole +0.1287, SignSymbol -0.1399, Pedestrian +0.0165, Bicyclist +0.6134; recall change: Pole +0.3581, SignSymbol +0.3544, Pedestrian +0.1571, Bicyclist +0.9005.
- Large classes (Sky, Building, Road) IoU change: Sky -0.0019, Building -0.1038, Road -0.0313; recall change: Sky -0.0003, Building -0.1404, Road -0.0421.
- Weighting raised recall on all four rare classes; IoU rose on Pole, Pedestrian and Bicyclist but fell on SignSymbol, i.e. the extra SignSymbol predictions are largely false positives.
- Plain-CE R1 essentially never segments Bicyclist correctly on validation (IoU near zero); with weighting it becomes a mid-range class. Bicyclist pixels are far more frequent in the validation split than in train or test, so this class has an unusually large influence on validation mIoU.
- Cost of weighting: lower IoU and recall on Building and lower IoU on Road, Pavement, Fence and SignSymbol, and lower global pixel accuracy.
- The same cost is visible on the TEST set: the weighted final model has a much higher mIoU than the baseline but a slightly lower pixel accuracy than the unweighted baseline.

### 5. Known limitations
- Only 367 training images (101 val, 233 test); a single city (Cambridge, UK), daytime driving video; frames come from a few video sequences, so images within a split are strongly correlated.
- CPU-only training (4 cores, no GPU): reduced resolution 240x320 instead of the native 360x480, batch 8, at most 18 epochs per run; total training budget used 6782 s of 8100 s. The brief assumes 3-6 h on a T4 GPU.
- Single seed (42) per experiment: differences of a few thousandths of mIoU between runs are within what seed-to-seed variation could produce; no repeated runs were possible in the budget.
- No model was trained at 360x480, so its mIoU is TBD; the 360x480 inference time is measured, and the mIoU of the 240x320-trained weights applied at 360x480 is reported separately (not a trained-at-resolution result).
- Inference times are CPU times on a shared virtual machine; they will differ on a GPU or an embedded board. Timing noise is visible: R1 71.5 ms, R2 66.1 ms, R4 72.2 ms were measured for the identical architecture at the identical resolution (only the weights differ).
- Class frequencies differ between splits (e.g. Bicyclist: train 0.30%, val 2.26%, test 0.20% of labelled pixels), so val and test per-class numbers are not directly comparable.
- Void pixels (label 11) are excluded from the loss and from every metric.

### 6. GPU R5 (360x480) test error-analysis summary
Sources: `results/R5_test_metrics.json`, `results/R5_confusion_matrix.csv`, `results/R5_comparison.json`, `results/R5_qualitative_selection.csv`, `results/R5_confusion_matrix.png`, `results/R5_qualitative_best.png`, `results/R5_qualitative_worst.png`.
- Worst 3 classes by TEST IoU: **Pole** (0.2834, recall 0.5173), **Fence** (0.3739, recall 0.4889), **SignSymbol** (0.3928, recall 0.6246) — all substantially higher than CPU R4 (0.1746, 0.2492, 0.2431).
- Best 3 classes by TEST IoU: **Road** (0.9228), **Sky** (0.9149), **Building** (0.8006).
- Top 5 row-normalised confusion pairs on TEST (R5, 360x480):
  - Fence -> Building: 33.15% (158075 pixels)
  - SignSymbol -> Building: 23.53% (95674 pixels)
  - Pole -> Building: 23.01% (109054 pixels)
  - Pole -> Tree: 11.51% (54537 pixels)
  - Bicyclist -> Pedestrian: 9.63% (7339 pixels — down sharply from 27.65% in CPU R4)
- Best 4 test images by per-image mIoU (R5): `0001TP_008550.png` (mIoU 0.741, 6.6% wrong); `Seq05VD_f02970.png` (mIoU 0.710, 7.0% wrong); `Seq05VD_f01470.png` (mIoU 0.704, 9.0% wrong); `Seq05VD_f04920.png` (mIoU 0.676, 6.3% wrong).
- Worst 4 test images by per-image mIoU (R5): `Seq05VD_f02610.png` (mIoU 0.155, 47.1% wrong — same ground-truth mismatch noted in R4); `Seq05VD_f03810.png` (mIoU 0.398, 6.4% wrong); `0001TP_009990.png` (mIoU 0.406, 12.2% wrong); `Seq05VD_f03600.png` (mIoU 0.419, 14.2% wrong).

## 9. Figures (every file in `figures/`)

| file | what it shows | report section |
|---|---|---|
| `figures/class_distribution.png` | Per-class share of labelled pixels in train/val/test (log scale), train % printed on bars | Dataset description / class statistics |
| `figures/sample_data.png` | 6 training images with colour-coded ground-truth masks and class legend | Dataset description |
| `figures/architecture.png` | Block diagram of the main model (U-Net + ResNet-18 encoder): encoder stages, decoder blocks, skip connections, measured tensor sizes for a 240x320 input, 11-class head | Main model architecture |
| `figures/architecture_baseline.png` | Block diagram of the baseline small U-Net (from scratch) with measured tensor sizes | Baseline model |
| `figures/R0_curves.png` | Train/val loss and val mIoU per epoch for run R0 (Baseline: small U-Net from scratch, 240x320, plain CE), best epoch circled | Training configuration / experiments |
| `figures/R1_curves.png` | Train/val loss and val mIoU per epoch for run R1 (Main: U-Net + ImageNet-pretrained ResNet-18 encoder, 240x320, plain CE), best epoch circled | Training configuration / experiments |
| `figures/R2_curves.png` | Train/val loss and val mIoU per epoch for run R2 (Improvement 1 (class imbalance): R1 + median-frequency class-weighted CE), best epoch circled | Training configuration / experiments |
| `figures/R3_curves.png` | Train/val loss and val mIoU per epoch for run R3 (Improvement 2 (input resolution): R2 configuration (class-weighted CE) at 180x240), best epoch circled | Training configuration / experiments |
| `figures/R4_curves.png` | Train/val loss and val mIoU per epoch for run R4 (Augmentation ablation: R2 configuration (class-weighted CE) with train augmentation off), best epoch circled | Training configuration / experiments |
| `figures/val_miou_all_runs.png` | Validation mIoU vs epoch for all runs on one plot | Experiments comparison |
| `figures/per_class_iou.png` | Left: val per-class IoU of every run; right: TEST per-class IoU, final vs baseline | Experiments comparison / final test results |
| `figures/confusion_matrix.png` | Row-normalised 11x11 pixel confusion matrix (%) of the final model on the TEST set | Final test results / error analysis |
| `figures/qualitative_best.png` | 4 TEST images with the highest per-image mIoU: Image, Ground truth, Prediction, Error map, shared legend | Qualitative results |
| `figures/qualitative_worst.png` | 4 TEST images with the lowest per-image mIoU: Image, Ground truth, Prediction, Error map, shared legend | Error analysis |
| `figures/resolution_vs_time.png` | Left: inference ms/image (mean +- std) and FPS at 180x240, 240x320, 360x480; right: val mIoU vs inference time | Resolution vs inference time (required by idea #16) |
| `results/R5_curves.png` | Train/val loss and val mIoU per epoch for GPU run R5 (360x480, early stop epoch 28, best epoch 23) | GPU R5 training curves |
| `results/R5_confusion_matrix.png` | Row-normalised 11x11 pixel confusion matrix (%) of GPU final model R5 on the TEST set | Final GPU test results / error analysis |
| `results/R5_qualitative_best.png` | 4 TEST images with highest per-image mIoU for R5 (360x480): Image, GT, Prediction, Error map | Qualitative results (GPU R5) |
| `results/R5_qualitative_worst.png` | 4 TEST images with lowest per-image mIoU for R5 (360x480): Image, GT, Prediction, Error map | Error analysis (GPU R5) |
| `results/R5_gpu_timing.png` | Tesla T4 GPU FP32 inference time (ms/image +- std and FPS) at 180x240, 240x320, 360x480 | Resolution vs inference time (GPU) |

## 10. Decisions made without the student (copy of `DECISIONS.md`)


| # | Decision | Reason |
|---|----------|--------|
| D1 | **Compute mode = CPU.** 4 cores (Intel Xeon @ 2.10GHz), 16 GB RAM, no CUDA (`logs/environment.txt`). `torch.set_num_threads(4)`. | No GPU exists in this environment; the brief's CPU estimate (15-35 h) far exceeds the 2h15m budget, so reduced settings are mandatory. |
| D2 | **Main resolution 240x320**, batch 8 (CPU mode of the task prompt). | Prescribed CPU-mode resolution; probes showed it fits the budget (see D12), so the 192x256 fallback was not needed. |
| D3 | **Dataset source:** `https://github.com/alexgkendall/SegNet-Tutorial`, commit `bb68b64e72cb004b3ed927fee0f5624dd8097498`, folder `CamVid/` (cloned with `--depth 1`). Official dataset page (brief): http://mi.eng.cam.ac.uk/research/projects/VideoRec/CamVid/ | Primary source named in the task; it is the standard 11-class SegNet split (367/101/233, 360x480, labels 0-10, 11 = void). Clone succeeded, so no mirror was needed. |
| D4 | Class statistics and the median-frequency weights are computed on the **native 360x480 labels**. | Statistics should describe the dataset, not a resized copy. |
| D5 | **Augmentation (train only):** horizontal flip p=0.5; random scale s in [1.0, 1.25] then random crop back to the training size; colour jitter (brightness, contrast, saturation factors each in [0.8, 1.2], image only). Randomness derived from (seed, epoch, image index). | "Mild" settings as requested; index-derived RNG makes augmentation identical across worker counts and crash/resume. |
| D6 | **Baseline (R0):** classic 4-level U-Net, widths 16-32-64-128-256, BatchNorm, transposed-conv upsampling, random init. | Lands in the requested 1-2M parameter range (count in `results/model_info.json`). |
| D7 | **Main model (R1):** `segmentation_models_pytorch.Unet` with **ResNet-18** encoder, ImageNet weights, default decoder (channels 256-128-64-32-16). | ResNet-18 uses plain 3x3 convolutions that train fast on CPU (MobileNetV2's depthwise convolutions are slow to train on CPU); it is the first "lightweight encoder" option named in the task. |
| D8 | Pretrained weights were obtained by the **primary route** (smp download, `encoder_weights="imagenet"`); the torchvision / from-scratch fallbacks are implemented in `src/models.py` but were not needed. | Download worked on first attempt (`results/model_info.json` -> `weights_source`). |
| D9 | **Reflect-padding wrapper** (`PadToMultiple`): input is padded bottom/right to a multiple of 32 (ResNet-18 U-Net) or 16 (small U-Net) and logits are cropped back. 240x320 -> 256x320, 180x240 -> 192x256, 360x480 -> 384x480 inside the pretrained model. | smp U-Net requires H and W divisible by 32; padding keeps the exact requested image/mask resolutions instead of distorting the aspect ratio. Padding time is included in all timings. |
| D10 | **Scheduler = cosine annealing stepped per epoch**, floor 1% of the base lr; AdamW weight decay 1e-4; lr 1e-3 (scratch model / decoder+head), 1e-4 (pretrained encoder). | Cosine chosen over ReduceLROnPlateau because runs are short; per-epoch stepping makes epoch 1 independent of the total epoch count, so the 1-epoch probe is reused as the first epoch of the run (no budget wasted). |
| D11 | **Same maximum epoch count for every run**, early stopping patience 5 on val mIoU. | "One change per experiment; everything else identical." |
| D12 | **18 epochs for every run.** Probes: R0 70 s/epoch, R1 91 s/epoch (`logs/time_log.csv`); at 18 epochs the four required runs R0-R3 (R3 scaled by its pixel ratio) plus the smoke tests were projected to leave room for the optional R4 and the notebook smoke run inside the 8100 s budget; a longer schedule would have fitted R0-R3 only. Actual usage: `logs/time_log.csv`. | Rule 6; chose the epoch count that fits all four required runs with a safety margin and keeps the optional augmentation ablation possible. All runs reached their best val mIoU in the last 1-2 epochs, i.e. they are budget-limited, not converged (see HANDOFF section 11). |
| D13 | **Budget accounting:** every process that trains (probes, runs, smoke/overfit tests, notebook smoke run) is charged at its full process wall-clock (incl. data loading and validation) in `logs/time_log.csv`. Evaluation, timing and figure scripts are not training and are not charged. | Conservative reading of "2h15m wall-clock of total training across all runs". |
| D14 | **R2 = class-weighted CE with median-frequency weights** (not CE+Dice). Weights from the train split: `results/class_weights.json`. | It is the option that changes exactly one thing (the per-class loss weight) and targets the stated hypothesis directly. |
| D15 | **Primary metric resolution:** metrics are computed at the model's input resolution against NEAREST-resized masks (as prescribed for the dataset class). Additionally, `evaluate.py` reports "native" metrics: logits bilinearly upsampled to 360x480 and compared with the original masks. | The input-resolution metric follows the task's dataset definition; the native metric makes runs at different resolutions (R1 vs R3) comparable on identical ground truth. Model selection uses the primary (input-resolution) val mIoU. |
| D16 | Per-image mIoU (used only to pick qualitative best/worst examples) = mean IoU over the classes present in that image's ground truth or prediction. | Classes absent from both would otherwise give undefined IoU. |
| D17 | `num_workers = 0` for the CPU runs (generator + `worker_init_fn` are still wired in and used when workers > 0, e.g. Colab config uses 2). | Augmentation costs milliseconds per batch vs seconds per training step; extra worker processes would compete with the 4 training threads. |
| D18 | **Parent of R3 and R4 = R2** (class-weighted CE): best val mIoU R2 0.6428 vs R1 0.5833 (`results/parent_selection.json`). | The task defines R3 as "the best of R1/R2 at a lower resolution"; chosen automatically by `src/make_followup_configs.py`. |
| D19 | **R3 resolution = 180x240** (0.5625x the pixels of 240x320). | The example given in the task for a 240x320 main resolution. |
| D20 | **R4 (augmentation off) is run only if `src/budget_guard.py` passes**: remaining budget >= 18 x mean R1 epoch time x 1.08 + 300 s reserve for the notebook smoke run (`logs/budget_guard.txt`). | R4 is optional; it must never endanger the required runs or the budget. |
| D21 | **Inference timing protocol:** batch 1, `torch.inference_mode()`, 10 warm-up + 100 timed passes on one random normalised tensor, 4 CPU threads, run after all training finished (idle machine). | >= 50 timed passes were required; 100 gives a more stable std. Random input is used because timing does not depend on image content. |
| D22 | The resolution-vs-time table reports mIoU only for resolutions at which a model was actually trained (180x240: R3, 240x320: final). For 360x480 the trained-model mIoU is **TBD**; the mIoU of the 240x320-trained final weights applied at 180x240 and 360x480 without retraining is reported in a separate, clearly labelled column (validation set). | Rule 1 (never estimate a number) while still giving the report a cross-resolution data point. |
| D23 | **Final model = R4** (ResNet-18 U-Net, class-weighted CE, augmentation off, 240x320): best val mIoU 0.6455, vs R2 0.6428, R3 0.6178, R1 0.5833, R0 0.4228 (`results/<run>/val_metrics.json`). Decided **before** the test set was evaluated. | The task's selection rule is "best val mIoU", fixed in advance and applied literally. Caveat recorded for the report: the R4-R2 gap is 0.0027 with a single seed (within plausible seed noise), and R4's validation loss is higher than R2's (see EXPERIMENTS.md), so R2 (same model with augmentation) is an equally defensible choice; only R4 and the baseline R0 were evaluated on the test set. |
| D24 | The test set was evaluated for exactly two checkpoints (final R4, baseline R0), once, after D23. R1, R2, R3 have validation metrics only. | Rule 4 (keep the test set untouched until final evaluation). |
| D25 | Because the final model is R4 while R3's parent is R2, the controlled resolution comparison is **R3 vs R2** (only the resolution differs). R3 vs R1 is also tabulated but differs in two factors (loss and resolution). | Keeps "one change per experiment" honest. |
| D26 | **Phase 1 audit fixes applied only where CPU results (R0-R4) are unaffected:** fixed GPU device crash in `figures.py:qualitative()`, switched `train.py:validate()` to FP32 so AMP training validation matches `evaluate.py` and `check_handoff.py`, added safe zero-row confusion normalization, extended figure color palette for 6+ runs, added `cudnn.deterministic=True`/`benchmark=False` in `utils.py`, added missing `os.makedirs`, and fixed `--pairs` in `make_reports.py`. See `AUDIT.md`. | Fixes real GPU/AMP and multi-run bugs before R5 while keeping R0-R4 strictly untouched. |
| D27 | **Left `median_frequency_weights` denominator (`m.size`, incl. void) unchanged** (`src/data.py:119`). | Matches standard SegNet definition; changing it would alter class weights and invalidate comparability with CPU runs R2-R4. |
| D28 | **Reconciled local `main` onto `origin/main` (`9ae9660`) and restored uncorrupted CPU `results/` and `logs/` from the pre-scrub commit (`2fe89aa`).** | Remote `origin/main` was rewritten to remove the student ID for public hosting, which accidentally truncated digit substrings inside floats in 29 `results/` and `logs/` files. Rebasing on `origin/main` and restoring those numeric files preserves the scrubbed git history while repairing the real CPU numbers without force-pushing. |
| D29 | **Colab GPU run `R5` configuration:** R4 settings (ImageNet-pretrained ResNet-18 U-Net, median-frequency weighted CE, `augment=False`, AdamW, cosine LR, seed 42) at 360x480, `amp=True`, `patience=5`, `epochs=60`, Google Drive checkpointing with auto-resume, exporting all 18 `results/R5_*` files into `R5_results.zip`. GPU inference timing records both FP32 and AMP FP16. | Matches Phase 2 requirements, protects against Colab disconnects, keeps CPU results R0-R4 untouched, and provides every file needed for Phase 3 integration. |
| D30 | **Phase 3 integration of R5 GPU results:** added all 18 `results/R5_*` files plus `results/R5_comparison.json` and `configs/R5.json`; appended `R5` to `results/experiments_table.csv`; updated `results/resolution_vs_time.csv` with R5 360x480 mIoU and Tesla T4 GPU timing (FP32 + FP16) while keeping R0-R4 CPU rows untouched; updated `HANDOFF.md`, `README.md`, `EXPERIMENTS.md`, and `src/check_handoff.py`. | Preserves the controlled CPU experiments (R0-R4) untouched while documenting the new GPU headline results with 100% programmatic traceability. |

## 11. Status of previously TBD items and remaining follow-ups

- **mIoU of a model trained at 360x480: RESOLVED by R5.** Trained at native 360x480 on a Colab Tesla T4 GPU (`notebooks/AI4201_Project16_Colab.ipynb`, AMP mixed precision, patience 5, max 60 epochs): val mIoU **0.7254**, test mIoU **0.6353**, test pixel accuracy **0.8974** (`results/R5_val_metrics.json`, `results/R5_test_metrics.json`).
- **GPU (T4) inference times: RESOLVED by R5.** Measured on Tesla T4 (batch 1, 10 warm-up + 100 timed passes, `results/R5_gpu_timing.csv`): 180x240 = 4.9 ms FP32 (202.1 FPS) / 5.3 ms FP16; 240x320 = 6.0 ms FP32 (165.9 FPS) / 5.5 ms FP16; 360x480 = 10.7 ms FP32 (93.6 FPS) / 7.1 ms FP16 (140.5 FPS).
- **Converged training for the final configuration: RESOLVED by R5.** R5 reached its peak val mIoU at epoch 23 and triggered early stopping at epoch 28 (patience 5). The earlier CPU controlled runs R0-R4 remain 18-epoch budget-limited experiments.
- **Colab GPU notebook execution: RESOLVED by R5.** Executed end-to-end on a Tesla T4 GPU with AMP mixed precision and Google Drive checkpointing; all 18 `results/R5_*` files are archived in `results/`.
- **Seed variance: TBD.** Single seed (42) per run. Repeating R5 (and comparing augmented R2 vs unaugmented R4 at 360x480) with additional seeds would quantify variance.
- **Test-set mIoU for R1, R2, R3: not measured on purpose** (test set reserved for final models R4, R5 and baseline R0).
- **Label quality:** at least one test image (`Seq05VD_f02610.png`) shows a visible image/label mismatch (worst image for both CPU R4 and GPU R5); not systematically audited (TBD).
- Report and slides are NOT written (out of scope for this session).

## 12. Result files index

| file | content |
|---|---|
| `results/R5_test_metrics.json`, `results/R5_val_metrics.json` | TEST and VAL metrics of GPU native-resolution final model R5 (360x480, Tesla T4): mIoU, pixel accuracy, mean recall, per-class IoU/recall, confusion matrices |
| `results/R5_test_per_class_iou.csv`, `results/R5_test_per_image.csv` | R5 per-class TEST/VAL IoU & recall, and per-image TEST mIoU & pixel accuracy |
| `results/R5_confusion_matrix.csv`, `results/R5_confusion_matrix.png` | R5 row-normalised TEST confusion matrix (%) and heatmap |
| `results/R5_epochs.csv`, `results/R5_summary.json`, `results/R5_config.json`, `results/R5_environment.txt` | R5 per-epoch training log, summary, exact config, and Colab Tesla T4 environment details |
| `results/R5_gpu_timing.csv`, `results/R5_gpu_timing.png` | Tesla T4 batch-1 inference timing (FP32 + AMP FP16) at 180x240, 240x320, 360x480 |
| `results/R5_val_metrics_at_180x240.json`, `results/R5_val_metrics_at_240x320.json` | R5 weights evaluated at lower resolutions on VAL without retraining |
| `results/R5_qualitative_best.png`, `results/R5_qualitative_worst.png`, `results/R5_qualitative_selection.csv`, `results/R5_curves.png` | R5 best/worst 4 TEST qualitative figures, selection CSV, and training curves |
| `results/R5_comparison.json` | Exact derived deltas (R5 vs R4, R5 vs R0), R5 top confusions, and GPU vs CPU speedups |
| `results/test_metrics.json` | TEST metrics of CPU final R4 and baseline R0: mIoU, pixel accuracy, mean recall, per-class IoU and recall, confusion matrices, plus native-360x480 variants |
| `results/test_per_class_iou.csv` | per-class TEST IoU / recall, final vs baseline, and the IoU gain |
| `results/test_confusion_row_normalized.csv` | row-normalised TEST confusion matrix of the final model (%) |
| `results/test_per_image_R4.csv, results/test_per_image_R0.csv` | per-image TEST mIoU and pixel accuracy |
| `results/qualitative_selection.csv` | the 4 best / 4 worst TEST images shown in the qualitative figures |
| `results/experiments_table.csv` | one row per run: params, resolution, epochs, train time, val mIoU, test mIoU (final + baseline), inference ms |
| `results/resolution_vs_time.csv` | final model at 180x240 / 240x320 / 360x480: ms, std, FPS, device, mIoU columns |
| `results/timing_all.csv` | every timing measurement (each run at its own resolution + final model at 3 resolutions) |
| `results/val_per_class_all_runs.csv, results/val_per_class_deltas.csv` | per-class validation IoU / recall of all runs and pairwise differences |
| `results/top_confusions.csv, results/error_summary.json` | largest off-diagonal confusions, worst classes, headline deltas |
| `results/class_stats.csv, results/class_weights.json` | pixel counts / percentages per class and split; median-frequency weights |
| `results/model_info.json` | parameter counts and pretrained-weight source |
| `results/parent_selection.json` | which of R1/R2 became the parent of R3/R4 |
| `results/<run>/config.json, summary.json, val_metrics.json` | exact config, training summary and validation metrics of each run (R0-R4); results/R4/val_metrics_at_180x240.json and _at_360x480.json = final weights at other input sizes |
| `logs/<run>_epochs.csv` | per-epoch train loss, val loss, val mIoU, val pixel accuracy, epoch seconds, cumulative seconds, lr, unweighted val CE |
| `logs/time_log.csv` | training-budget ledger |
| `logs/environment.txt, data_check.txt, metric_test.txt, smoke_tests.txt, eval_recheck.txt, notebook_smoke.txt, budget_guard.txt, consistency_check.txt` | environment, dataset verification, metric unit test, smoke tests, fresh-process test re-evaluation, notebook smoke run, R4 budget decision, hand-off number check |
| `checkpoints/R4/best.pt` | best checkpoint of the final model (included in the zip); checkpoints/R0/best.pt = baseline |
