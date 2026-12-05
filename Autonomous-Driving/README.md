# Autonomous Driving – Course-end Project (AI engineer Capstone)

Two parts, as set in the assignment:
- **Part 1 – Vehicle detection and localisation** (object detection): predict the vehicle type and draw a bounding box.
- **Part 2 – Tesla Autopilot and road safety analysis** (data science).

## Files
- `custom_model_training/detect_vehicles.py` – Part 1 training, evaluation and inference script.
- `custom_model_training/` – Part 1 folder: `data/images/` (5,626 extracted images), `data/labels.csv`, `models/` (checkpoints), `outputs/` (config, metrics, history), `figures/`.
- `Tesla_Autopilot_Road_Safety_Analysis.ipynb` and `README_Part2_Tesla.md` – Part 2 notebook and documentation.
- `1740465014_capstone1problemstatement.pdf`, `Dataset.zip`, `data/part1/`, `data/part2/`, screenshots – supplied files (unchanged) and extracted copies.

---

## Part 1 – Vehicle detection and localisation

### Data
- `labels.csv` has 351,549 rows covering 110,000 image IDs. Only **5,626 images** are present in `Images.zip`, and their labels give **17,967 boxes**. Labels for the other image IDs were not used because there are no image files for them.
- All 17,967 boxes are valid (positive area, inside the image).
- 11 classes: articulated_truck, bicycle, bus, car, motorcycle, motorized_vehicle, non-motorized_vehicle, pedestrian, pickup_truck, single_unit_truck, work_van. The data is heavily imbalanced (car is by far the most common).
- Image sizes: 720×480 (4,462 images) and 342×228 (1,164 images).
- Box format: pixel `xmin, ymin, xmax, ymax`.

### Split
- Images shuffled with seed 42: **80% train (4,500), 10% validation (562), 10% test (564)**. The split is by image, so no image appears in two splits.

### Model
- `fasterrcnn_mobilenet_v3_large_fpn` (Faster R-CNN with a MobileNetV3-Large FPN backbone), initialised from COCO pretrained weights. The box-classification head was replaced for 11 classes + background.
- Input kept at native resolution (min size 480, max size 720) so that small vehicles keep their detail.

### Training
- 12 epochs, batch size 4, SGD (momentum 0.9, weight decay 1e-4), learning rate 0.01 with cosine decay, gradient clipping at 10.
- Augmentation: horizontal flip (p = 0.5).
- Hardware: NVIDIA RTX 5070 Laptop GPU through PyTorch 2.11 + CUDA 12.8.
- The checkpoint with the best **validation mAP@0.5** was kept: epoch 11 (0.568).

Training curve (validation):

| Epoch | Train loss | Val mAP@0.5 | Val mAP@0.5:0.95 |
|---|---|---|---|
| 1 | 0.718 | 0.314 | 0.177 |
| 5 | 0.744 | 0.516 | 0.291 |
| 10 | 0.583 | 0.566 | 0.355 |
| 11 | 0.542 | **0.568** | 0.362 |
| 12 | 0.523 | 0.554 | 0.364 |

### Results on the unseen test split (564 images)

| Metric | Value |
|---|---|
| mAP@0.5 | **0.577** |
| mAP@0.5:0.95 | **0.391** |
| Precision (score ≥ 0.5, IoU ≥ 0.5, same class) | 0.773 |
| Recall (score ≥ 0.5, IoU ≥ 0.5, same class) | 0.742 |
| Mean IoU of true positives | 0.835 |
| True positives / false positives / false negatives | 1,287 / 379 / 447 |

- Precision and recall are counted at the 0.5 score threshold. mAP is computed over all thresholds, so it is the more complete measure.
- Inference on unseen test images is shown in `custom_model_training/figures/02_test_prediction_1–6.png` (green = ground truth, red = prediction, with class and score).

### Limitations
- Only 5,626 of 110,000 labelled images are available, so the model is trained on a small fraction of the labels.
- Heavy class imbalance: rare classes (for example bicycle or motorcycle) are likely to score lower. Per-class AP was not computed in this run.
- Single training run, no repeated seeds.
- Some false positives come from visually similar classes (for example "non-motorized_vehicle" vs "car" and "motorized_vehicle").

### Run
```bash
cd custom_model_training
python detect_vehicles.py --epochs 12
```

---

## Part 2 – Tesla Autopilot and road safety analysis

Full details are in `README_Part2_Tesla.md`. Key results on the cleaned file (302 events):
- 356 deaths in total; a Tesla driver died in 39.4% of events; Tesla occupants died in 15.6% (95% CI 11.9–20.1%).
- 71% of events occurred in the USA; 2022 is the peak year (93 events).
- The yearly trend is not significant at 0.05 (Spearman p = 0.066). The USA vs other countries × Tesla-driver-death chi-square gives p = 0.33.
- The file has no mileage or Autopilot-engagement denominator, so it cannot show whether Autopilot is safer or more dangerous. Correlation is not causation.
