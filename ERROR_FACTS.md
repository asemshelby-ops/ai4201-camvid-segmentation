# ERROR_FACTS (bullet facts only; every number comes from a results/ file)

Final model = R4 (Augmentation ablation: R2 configuration (class-weighted CE) with train augmentation off); test set = 233 images; metrics at 240x320 unless stated.

## 1. Worst classes and top confusions (TEST, final model)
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

## 2. What the qualitative figures show (only what is visible)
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

## 3. Resolution effect: R3 (180x240) vs R2 (240x320), validation set, per class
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

## 4. Class-weighting effect: R2 (median-frequency weighted CE) vs R1 (plain CE), validation set, per class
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

## 5. Known limitations
- Only 367 training images (101 val, 233 test); a single city (Cambridge, UK), daytime driving video; frames come from a few video sequences, so images within a split are strongly correlated.
- CPU-only training (4 cores, no GPU): reduced resolution 240x320 instead of the native 360x480, batch 8, at most 18 epochs per run; total training budget used 6782 s of 8100 s. The brief assumes 3-6 h on a T4 GPU.
- Single seed (42) per experiment: differences of a few thousandths of mIoU between runs are within what seed-to-seed variation could produce; no repeated runs were possible in the budget.
- No model was trained at 360x480, so its mIoU is TBD; the 360x480 inference time is measured, and the mIoU of the 240x320-trained weights applied at 360x480 is reported separately (not a trained-at-resolution result).
- Inference times are CPU times on a shared virtual machine; they will differ on a GPU or an embedded board. Timing noise is visible: R1 71.5 ms, R2 66.1 ms, R4 72.2 ms were measured for the identical architecture at the identical resolution (only the weights differ).
- Class frequencies differ between splits (e.g. Bicyclist: train 0.30%, val 2.26%, test 0.20% of labelled pixels), so val and test per-class numbers are not directly comparable.
- Void pixels (label 11) are excluded from the loss and from every metric.
