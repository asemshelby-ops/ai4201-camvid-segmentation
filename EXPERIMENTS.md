# EXPERIMENTS

Rules: one change per experiment, everything else identical (seed 42, 240x320 unless stated, batch 8,
AdamW, per-epoch cosine schedule, same maximum epochs, early stopping patience 5 on val mIoU,
same augmentation). Hypotheses were written BEFORE each run; outcomes are filled in afterwards from
`results/<run>/summary.json` and `logs/<run>_epochs.csv`. All selection uses the validation set only.

## R0 - Baseline: scratch U-Net at the main resolution
- **Config:** `configs/R0.json` - small U-Net (1.94M params, random init), 240x320, plain CE, lr 1e-3.
- **Hypothesis (written before the run):** With only 367 training images and a short CPU schedule, a
  from-scratch U-Net will learn the large "stuff" classes (Sky, Road, Building, Tree) but will have
  near-zero IoU on thin/rare classes (Pole, SignSymbol, Pedestrian, Bicyclist); val mIoU will be clearly
  below the pretrained model.
- **Outcome:** best val mIoU **0.4228** at epoch 18 of 18 run (18 planned, early stop: no); val pixel accuracy 0.8780; val mIoU at native 360x480 0.4230; training time 1122 s (18.7 min) on 4 CPU cores. Val IoU of rare classes: Pole 0.0000, SignSymbol 0.0000, Pedestrian 0.0000, Bicyclist 0.0000; large classes: Sky 0.9426, Building 0.8237, Road 0.9467. Hypothesis confirmed: the large classes are learned, while Pole, SignSymbol, Pedestrian and Bicyclist (and also Fence) have zero val IoU.

## R1 - Main: pretrained-encoder U-Net at the main resolution, plain CE
- **Config:** `configs/R1.json` - U-Net + ImageNet-pretrained ResNet-18 encoder (14.33M params), 240x320,
  plain CE, lr 1e-3 decoder/head, 1e-4 encoder.
- **What changed vs R0:** the model only (architecture + ImageNet-pretrained encoder with its own lr 1e-4).
- **Hypothesis (written before the run):** ImageNet features give a much higher val mIoU than R0 in the
  same number of epochs, with the largest gains on object classes (Car, Pedestrian, Bicyclist, SignSymbol)
  that the scratch model cannot learn from 367 images.
- **Outcome:** best val mIoU **0.5833** at epoch 18 of 18 run (18 planned, early stop: no); val pixel accuracy 0.9211; val mIoU at native 360x480 0.5832; training time 1554 s (25.9 min) on 4 CPU cores. Difference to R0 in val mIoU: +0.1605. Per-class val IoU change R1-R0: Sky -0.0006, Building +0.0631, Pole +0.0242, Road +0.0152, Pavement +0.0614, Tree +0.1055, SignSymbol +0.4132, Fence +0.6242, Car +0.1422, Pedestrian +0.3148, Bicyclist +0.0019. Hypothesis confirmed for mIoU and for SignSymbol, Fence, Pedestrian and Car; not confirmed for Bicyclist and Pole, which stay near zero with plain CE.

## R2 - Improvement 1 (class imbalance): R1 + class-weighted CE
- **Config:** `configs/R2.json` - identical to R1 except the loss: CE with median-frequency class weights
  computed on the train split (`results/class_weights.json`).
- **What changed vs R1:** the loss weights only.
- **Hypothesis (written before the run):** Up-weighting rare classes raises IoU/recall on Pole, SignSymbol,
  Pedestrian and Bicyclist; the price is lower precision on those classes' neighbours, so pixel accuracy
  (dominated by Road/Building/Sky) should drop slightly; net mIoU effect uncertain.
- **Outcome:** best val mIoU **0.6428** at epoch 17 of 18 run (18 planned, early stop: no); val pixel accuracy 0.8976; val mIoU at native 360x480 0.6431; training time 1551 s (25.8 min) on 4 CPU cores. Difference to R1: val mIoU +0.0595, val pixel accuracy -0.0235, mean recall +0.1494. IoU change on rare classes: Pole +0.1287, SignSymbol -0.1399, Pedestrian +0.0165, Bicyclist +0.6134; recall change on rare classes: Pole +0.3581, SignSymbol +0.3544, Pedestrian +0.1571, Bicyclist +0.9005. Hypothesis mostly confirmed: recall rises on all four rare classes and IoU rises on Pole, Pedestrian and Bicyclist, but SignSymbol IoU falls (more false positives) and pixel accuracy drops; unexpectedly Car IoU rises strongly, and val mIoU is clearly higher than R1.

## R3 - Improvement 2 (input resolution): best of R1/R2 at 180x240
- **Config:** `configs/R3.json` - identical to the better of R1/R2 (by val mIoU) except the input
  resolution 180x240 (0.5625x the pixels of 240x320).
- **What changed vs parent:** input resolution only.
- **Hypothesis (written before the run):** Inference is faster (roughly in proportion to pixel count) but
  mIoU is lower; thin/small classes (Pole, SignSymbol, Pedestrian, Bicyclist) lose the most IoU, large
  classes (Sky, Road, Building) lose little.
- **Outcome:** Parent = R2 (better val mIoU of R1/R2). best val mIoU **0.6178** at epoch 15 of 18 run (18 planned, early stop: no); val pixel accuracy 0.8847; val mIoU at native 360x480 0.6187; training time 822 s (13.7 min) on 4 CPU cores. Difference to R2: val mIoU -0.0250 at input resolution, -0.0244 at native 360x480. Inference 41.6 ms vs 66.1 ms per image (24.0 vs 15.1 FPS). Native-resolution IoU change on rare classes: Pole -0.0525, SignSymbol -0.0171, Pedestrian +0.0382, Bicyclist -0.0149; on large classes: Sky -0.0008, Building -0.0337, Road -0.0041. Hypothesis partly confirmed: inference is faster and mIoU is lower; Pole loses about a third of its IoU, but the largest absolute loss is Car (not a thin class) and Pedestrian IoU is higher at the lower resolution.

## R4 - (optional) augmentation off
- **Config:** `configs/R4.json` - identical to the better of R1/R2 except `augment: false`.
- **Hypothesis (written before the run):** With only 367 training images, removing augmentation lowers
  val mIoU and widens the train/val loss gap (more overfitting).
- **Outcome:** Parent = R2. best val mIoU **0.6455** at epoch 17 of 18 run (18 planned, early stop: no); val pixel accuracy 0.9024; val mIoU at native 360x480 0.6459; training time 1458 s (24.3 min) on 4 CPU cores. Difference to R2: val mIoU +0.0027. Final-epoch train loss 0.2201 vs 0.3454 (R2); final-epoch val loss (weighted CE) 0.5587 vs 0.3931; final-epoch unweighted val CE 0.3243 vs 0.3241; val pixel accuracy difference +0.0048. Per-class val IoU change R4-R2: Sky -0.0052, Building +0.0089, Pole -0.0549, Road +0.0127, Pavement +0.0116, Tree -0.0083, SignSymbol +0.0246, Fence +0.0156, Car -0.0142, Pedestrian +0.0130, Bicyclist +0.0257. Hypothesis not confirmed for mIoU (no-augmentation is marginally higher, a difference too small to separate from seed noise with one run each); confirmed for overfitting signs: lower train loss and clearly higher weighted validation loss without augmentation. Note: R2's train loss is measured on augmented images, so the train-loss comparison is not like-for-like.
