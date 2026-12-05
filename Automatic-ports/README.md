# Automating Port Operations – Boat Type Classification (Marina Pier Inc.)

Deep-learning course-end project: classify 9 boat types from images, first with a CNN built from scratch, then with a lightweight transfer-learning model (MobileNetV2) for mobile deployment.

## Files
- `Boat_Type_Classification.ipynb` – executed notebook (inspection, CNN, MobileNetV2, comparison).
- `1693495994_project_automating_port_operations.docx` – supplied assignment (unchanged).
- `dataset.zip` – supplied archive (unchanged). `dataset (1).zip` is an identical copy and was left as is.
- `data/Automating Port Operations_Dataset/boat_type_classification_dataset/` – extracted images (9 class folders, 1,162 RGB JPEG/PNG files; no corrupt files).
- `models/cnn_from_scratch.keras`, `models/mobilenetv2_transfer.keras` – trained models.
- `figures/` – class distribution, samples, training curves and confusion matrices.

## Dataset
- 9 classes: buoy 53, cruise_ship 191, ferry_boat 63, freight_boat 23, gondola 193, inflatable_boat 16, kayak 203, paper_boat 31, sailboat 389 (imbalanced; not corrected).
- Images are 1280×853/960/720 and similar; resized to 224×224. Normalisation: `rescale=1/255`.

## Part 1 – CNN from scratch (as prescribed)
- Split: 80:20, shuffle, `random_state=43` → 929 train+val, 233 test. `ImageDataGenerator(validation_split=0.2)`; batch 32.
- Architecture: Conv2D(32,3×3,relu)+MaxPool → Conv2D(32,3×3,relu)+MaxPool → GlobalAveragePooling2D → Dense(128,relu) → Dense(128,relu) → Dense(9,softmax).
- Adam, categorical cross-entropy, 20 epochs.
- **Test results (233 images): accuracy 46.8%** (classification report, macro F1 0.156, weighted F1 0.377).
- Per class: gondola F1 0.61, sailboat F1 0.58, kayak F1 0.21; buoy, cruise_ship, ferry_boat, freight_boat, inflatable_boat and paper_boat all F1 0.00.
- Training was still improving at epoch 20 (validation accuracy ~0.39–0.42): the model underfits within the prescribed budget.

## Part 2 – MobileNetV2 transfer learning
- Split: 70:30, shuffle, `random_state=1` → 813 train+val, 349 test. Validation = 20% of the training part (162 images).
- Architecture: MobileNetV2 (ImageNet weights, frozen) → GlobalAveragePooling2D → Dropout(0.2) → Dense(256,relu) → BatchNorm → Dropout(0.1) → Dense(128,relu) → BatchNorm → Dropout(0.1) → Dense(9,softmax). Total 2.62M parameters, 363K trainable.
- Adam, categorical cross-entropy, up to 50 epochs with EarlyStopping (monitor `val_loss`, patience 8, restore best weights). Stopped after 23 epochs; best epoch 15 restored.
- **Test results (349 images): accuracy 79.7%, weighted F1 0.776, macro F1 0.581.**
- Per class F1: cruise_ship 0.91, gondola 0.90, sailboat 0.87, kayak 0.73, ferry_boat 0.63, buoy 0.53, freight_boat 0.53, paper_boat 0.13, inflatable_boat 0.00 (only 8 test images).

## Comparison and observations
- MobileNetV2 is clearly better: +33 percentage points of accuracy (79.7% vs 46.8%), and it predicts all 9 classes at least sometimes.
- **The two models use different splits** (80:20 vs 70:30) and different test sets, so the accuracy gap is indicative, not a strictly controlled comparison.
- Both models are weakest on the smallest classes (inflatable_boat, paper_boat, freight_boat, buoy). This is the class-imbalance effect; more data for those classes is the main fix.
- Keras-reported precision/recall in the notebook are computed over all classes together and are not the per-class figures above; the per-class classification report is the reliable breakdown.

## Limitations
- Inflatable and paper boats have very few test images (8 and 13), so their scores are unstable.
- Single run per model, no repeated seeds or cross-validation.
- No hyperparameter search; the CNN is under-trained for its budget.
- TensorFlow in this environment runs on **CPU** (the RTX 5070 is not used: the CUDA/cuDNN libraries that TensorFlow needs are not installed), so training is slower than it could be.

## Run
```bash
source ~/.venvs/simplilearn/bin/activate
jupyter nbconvert --to notebook --execute --inplace Boat_Type_Classification.ipynb
```
