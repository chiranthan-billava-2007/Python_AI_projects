"""Vehicle detection and localisation (Autonomous Driving – Part 1).

Fine-tunes a COCO-pretrained Faster R-CNN (MobileNetV3-Large FPN) on the supplied
labelled images, then reports precision, recall, IoU and mAP on a held-out test split.

Usage (from this folder):
    python detect_vehicles.py --epochs 12
"""
import argparse
import csv
import json
import os
import random
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as TF
from torchmetrics.detection import MeanAveragePrecision

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIR = os.path.join(HERE, "data", "images")
LABEL_FILE = os.path.join(HERE, "data", "labels.csv")
MODEL_DIR = os.path.join(HERE, "models")
OUTPUT_DIR = os.path.join(HERE, "outputs")
FIGURE_DIR = os.path.join(HERE, "figures")
SEED = 42


def load_annotations():
    """Read labels.csv and keep only images that exist in the extracted image folder.

    labels.csv rows: image_id, class_name, xmin, ymin, xmax, ymax (pixel coordinates, no header).
    """
    available = {f[:-4] for f in os.listdir(IMAGE_DIR) if f.endswith(".jpg")}
    boxes = defaultdict(list)
    with open(LABEL_FILE, newline="") as handle:
        for image_id, class_name, x1, y1, x2, y2 in csv.reader(handle):
            if image_id in available:
                boxes[image_id].append((class_name, float(x1), float(y1), float(x2), float(y2)))
    return dict(sorted(boxes.items()))


def split_ids(image_ids):
    """Shuffle image IDs (fixed seed) into 80% train, 10% validation, 10% test."""
    ids = list(image_ids)
    random.Random(SEED).shuffle(ids)
    n = len(ids)
    n_train, n_val = int(0.8 * n), int(0.1 * n)
    return ids[:n_train], ids[n_train:n_train + n_val], ids[n_train + n_val:]


class VehicleDataset(Dataset):
    def __init__(self, annotations, image_ids, class_to_index, train=False):
        self.annotations = annotations
        self.image_ids = image_ids
        self.class_to_index = class_to_index
        self.train = train

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        image = TF.to_tensor(Image.open(os.path.join(IMAGE_DIR, image_id + ".jpg")).convert("RGB"))
        boxes = torch.tensor([[b[1], b[2], b[3], b[4]] for b in self.annotations[image_id]],
                             dtype=torch.float32)
        labels = torch.tensor([self.class_to_index[b[0]] for b in self.annotations[image_id]],
                              dtype=torch.int64)
        if self.train and random.random() < 0.5:          # horizontal flip augmentation
            image = torch.flip(image, dims=[2])
            width = image.shape[2]
            boxes = torch.stack([width - boxes[:, 2], boxes[:, 1],
                                 width - boxes[:, 0], boxes[:, 3]], dim=1)
        return image, {"boxes": boxes, "labels": labels}


def collate(batch):
    return tuple(zip(*batch))


def build_model(num_classes):
    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1
    model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights, min_size=480, max_size=720)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes + 1)  # +1 background
    return model


@torch.no_grad()
def evaluate(model, loader, device, index_to_class):
    """Return mAP (torchmetrics, COCO-style) plus precision/recall/IoU at score >= 0.5."""
    model.eval()
    metric = MeanAveragePrecision(iou_thresholds=None, class_metrics=False)
    preds_all, targets_all = [], []
    for images, targets in loader:
        images = [img.to(device) for img in images]
        outputs = model(images)
        for output, target in zip(outputs, targets):
            preds_all.append({k: v.cpu() for k, v in output.items()})
            targets_all.append({"boxes": target["boxes"], "labels": target["labels"]})
    metric.update(preds_all, targets_all)
    result = metric.compute()

    tp = fp = fn = 0
    matched_ious = []
    for pred, target in zip(preds_all, targets_all):
        keep = pred["scores"] >= 0.5
        p_boxes, p_labels = pred["boxes"][keep], pred["labels"][keep]
        g_boxes, g_labels = target["boxes"], target["labels"]
        used = set()
        for pb, pl in zip(p_boxes, p_labels):
            if len(g_boxes) == 0:
                fp += 1
                continue
            ious = torchvision.ops.box_iou(pb[None], g_boxes)[0]
            best_iou, best_j = (ious.max().item(), int(ious.argmax())) if len(ious) else (0.0, -1)
            if best_iou >= 0.5 and best_j not in used and int(pl) == int(g_labels[best_j]):
                tp += 1
                used.add(best_j)
                matched_ious.append(best_iou)
            else:
                fp += 1
        fn += len(g_boxes) - len(used)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "mAP@0.5": float(result["map_50"]),
        "mAP@0.5:0.95": float(result["map"]),
        "precision@0.5(score>=0.5)": precision,
        "recall@0.5(score>=0.5)": recall,
        "mean_IoU_of_true_positives": float(np.mean(matched_ious)) if matched_ious else 0.0,
        "true_positives": tp, "false_positives": fp, "false_negatives": fn,
    }


def draw_predictions(model, image_path, device, index_to_class, gt_boxes, out_path):
    model.eval()
    img = TF.to_tensor(Image.open(image_path).convert("RGB")).to(device)
    with torch.no_grad():
        out = model([img])[0]
    keep = out["scores"] >= 0.5
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.imshow(img.permute(1, 2, 0).cpu().numpy())
    for (name, x1, y1, x2, y2) in gt_boxes:
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="lime", linewidth=2))
    for box, label, score in zip(out["boxes"][keep].cpu(), out["labels"][keep].cpu(), out["scores"][keep].cpu()):
        x1, y1, x2, y2 = box.tolist()
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="red", linewidth=2))
        ax.text(x1, max(y1 - 3, 0), f"{index_to_class[int(label)]} {float(score):.2f}",
                color="white", fontsize=8, bbox=dict(facecolor="red", alpha=0.6, pad=1))
    ax.set_title(f"{os.path.basename(image_path)}  green = ground truth, red = prediction")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.01)
    args = parser.parse_args()

    for folder in (MODEL_DIR, OUTPUT_DIR, FIGURE_DIR):
        os.makedirs(folder, exist_ok=True)
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, "| torch", torch.__version__)

    annotations = load_annotations()
    class_names = sorted({b[0] for boxes in annotations.values() for b in boxes})
    class_to_index = {name: i + 1 for i, name in enumerate(class_names)}   # 0 = background
    index_to_class = {v: k for k, v in class_to_index.items()}
    train_ids, val_ids, test_ids = split_ids(annotations.keys())
    print(f"Images: {len(annotations)} | train {len(train_ids)} | val {len(val_ids)} | test {len(test_ids)}")
    print("Classes:", class_names)

    train_loader = DataLoader(VehicleDataset(annotations, train_ids, class_to_index, train=True),
                              batch_size=args.batch_size, shuffle=True, num_workers=4, collate_fn=collate)
    val_loader = DataLoader(VehicleDataset(annotations, val_ids, class_to_index),
                            batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=collate)
    test_loader = DataLoader(VehicleDataset(annotations, test_ids, class_to_index),
                             batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=collate)

    model = build_model(len(class_names)).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = []
    best_val_map = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for step, (images, targets) in enumerate(train_loader, 1):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            optimizer.step()
            running += loss.item()
        scheduler.step()
        val_metrics = evaluate(model, val_loader, device, index_to_class)
        record = {"epoch": epoch, "train_loss": running / max(step, 1),
                  "val_mAP@0.5": val_metrics["mAP@0.5"], "val_mAP@0.5:0.95": val_metrics["mAP@0.5:0.95"]}
        history.append(record)
        print(json.dumps(record))
        torch.save(model.state_dict(), os.path.join(MODEL_DIR, "last_checkpoint.pt"))
        if val_metrics["mAP@0.5"] > best_val_map:
            best_val_map = val_metrics["mAP@0.5"]
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, "best_detector.pt"))

    # Final evaluation of the best checkpoint on the unseen test split
    model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "best_detector.pt"), map_location=device))
    test_metrics = evaluate(model, test_loader, device, index_to_class)
    print("TEST METRICS:", json.dumps(test_metrics, indent=2))

    with open(os.path.join(OUTPUT_DIR, "training_config.json"), "w") as f:
        json.dump({"epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
                   "optimizer": "SGD(momentum=0.9, wd=1e-4), cosine schedule",
                   "architecture": "fasterrcnn_mobilenet_v3_large_fpn (COCO pretrained), head replaced",
                   "input": "min_size=480, max_size=720 (native resolution)",
                   "augmentation": "horizontal flip (p=0.5)",
                   "split": {"seed": SEED, "train": len(train_ids), "val": len(val_ids), "test": len(test_ids)},
                   "classes": class_names}, f, indent=2)
    with open(os.path.join(OUTPUT_DIR, "metrics_test.json"), "w") as f:
        json.dump(test_metrics, f, indent=2)
    with open(os.path.join(OUTPUT_DIR, "training_history.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    # Training curves
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, [h["train_loss"] for h in history], marker="o")
    axes[0].set_title("Training loss per epoch"); axes[0].set_xlabel("Epoch")
    axes[1].plot(epochs, [h["val_mAP@0.5"] for h in history], marker="o", label="val mAP@0.5")
    axes[1].plot(epochs, [h["val_mAP@0.5:0.95"] for h in history], marker="s", label="val mAP@0.5:0.95")
    axes[1].set_title("Validation mAP per epoch"); axes[1].set_xlabel("Epoch"); axes[1].legend()
    plt.tight_layout(); plt.savefig(os.path.join(FIGURE_DIR, "01_training_curves.png"), dpi=130); plt.close(fig)

    # Predictions on unseen test images
    test_gt = {i: annotations[i] for i in test_ids}
    for n, image_id in enumerate(test_ids[:6]):
        draw_predictions(model, os.path.join(IMAGE_DIR, image_id + ".jpg"), device, index_to_class,
                         test_gt[image_id], os.path.join(FIGURE_DIR, f"02_test_prediction_{n + 1}.png"))
    print("Done.")


if __name__ == "__main__":
    main()
