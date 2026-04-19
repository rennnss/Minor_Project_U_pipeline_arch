# Colab Notebook: Sen1Floods11 Real-World Flood Mapping (End-to-End)

Use each section below as a separate Colab cell, in order.

## Cell 1 - Install dependencies
```python
%pip -q install torch torchvision torchaudio rasterio scikit-learn matplotlib tqdm scipy
```

## Cell 2 - Imports and global config
```python
import os
import csv
import math
import random
import numpy as np
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from scipy.ndimage import gaussian_filter

import rasterio

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision

from sklearn.metrics import precision_recall_fscore_support

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)
```

## Cell 3 - Download Sen1Floods11 splits + hand-labeled flood data
```python
%%bash
# Public bucket and paths from Sen1Floods11 docs / Train.ipynb
# Dataset: gs://sen1floods11/v1.1

mkdir -p /content/sen1floods11
cd /content/sen1floods11

# Splits
gsutil cp gs://sen1floods11/v1.1/splits/flood_handlabeled/flood_train_data.csv .
gsutil cp gs://sen1floods11/v1.1/splits/flood_handlabeled/flood_valid_data.csv .
gsutil cp gs://sen1floods11/v1.1/splits/flood_handlabeled/flood_test_data.csv .

# Data folders
mkdir -p files/S1 files/Labels

# Hand-labeled flood data (real-world)
gsutil -m rsync -r gs://sen1floods11/v1.1/data/flood_events/HandLabeled/S1Hand files/S1
gsutil -m rsync -r gs://sen1floods11/v1.1/data/flood_events/HandLabeled/LabelHand files/Labels

# Optional (for richer visual context, not required for training)
# mkdir -p files/S2
# gsutil -m rsync -r gs://sen1floods11/v1.1/data/flood_events/HandLabeled/S2Hand files/S2

ls -lah
echo "S1 count:" $(ls files/S1 | wc -l)
echo "Label count:" $(ls files/Labels | wc -l)
```

## Cell 4 - Utilities: loading, normalization, metrics, and visualization helpers
```python
def read_tif(path):
    with rasterio.open(path) as src:
        arr = src.read()
    return arr


def normalize_s1(arr):
    """
    Sen1Floods11 S1 convention (from official training notebook style):
    clip to [-50, 1], then scale to [0,1].
    Input shape: [2, H, W] (VV, VH)
    """
    arr = np.nan_to_num(arr.astype(np.float32), nan=-50.0, posinf=1.0, neginf=-50.0)
    arr = np.clip(arr, -50.0, 1.0)
    arr = (arr + 50.0) / 51.0
    return arr


def process_label(lbl):
    """
    Label values:
    -1: no-data -> ignore index 255
     0: non-water
     1: water/flood
    """
    lbl = lbl.astype(np.int16)
    if lbl.ndim == 3:
        lbl = lbl[0]
    lbl = lbl.copy()
    lbl[lbl == -1] = 255
    return lbl.astype(np.uint8)


def s1_to_rgb(s1_2hw):
    """
    Pseudo-RGB visualization from 2-band SAR.
    R <- VV, G <- VH, B <- mean(VV,VH)
    """
    vv = s1_2hw[0]
    vh = s1_2hw[1]
    b = 0.5 * (vv + vh)
    rgb = np.stack([vv, vh, b], axis=-1)
    rgb = np.clip(rgb, 0.0, 1.0)
    return rgb


def build_before_proxy(after_rgb, flood_mask):
    """
    No true pre-flood image exists in this split.
    Create a visual dry-scene proxy by smoothing flooded regions.
    """
    smooth = gaussian_filter(after_rgb, sigma=(2, 2, 0))
    mask3 = np.repeat((flood_mask > 0)[..., None], 3, axis=2)
    before_proxy = after_rgb.copy()
    before_proxy[mask3] = smooth[mask3]
    return np.clip(before_proxy, 0.0, 1.0)


def overlay_mask(base_rgb, mask, color=(1.0, 0.0, 0.0), alpha=0.45):
    color_arr = np.array(color, dtype=np.float32)
    mask = (mask > 0).astype(np.float32)
    mask3 = np.repeat(mask[..., None], 3, axis=2)
    out = base_rgb * (1 - alpha * mask3) + color_arr * (alpha * mask3)
    return np.clip(out, 0.0, 1.0)


def compute_segmentation_stats(logits, target, ignore_index=255, eps=1e-6):
    pred = torch.argmax(logits, dim=1)
    valid = (target != ignore_index)

    pred_v = pred[valid]
    tgt_v = target[valid]

    if pred_v.numel() == 0:
        return {
            "acc": 0.0,
            "iou_flood": 0.0,
            "precision_flood": 0.0,
            "recall_flood": 0.0,
            "f1_flood": 0.0,
        }

    acc = (pred_v == tgt_v).float().mean().item()

    pred_f = (pred_v == 1)
    tgt_f = (tgt_v == 1)

    inter = (pred_f & tgt_f).float().sum().item()
    union = (pred_f | tgt_f).float().sum().item()
    iou = inter / (union + eps)

    y_true = tgt_f.cpu().numpy().astype(np.uint8)
    y_pred = pred_f.cpu().numpy().astype(np.uint8)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)

    return {
        "acc": float(acc),
        "iou_flood": float(iou),
        "precision_flood": float(p),
        "recall_flood": float(r),
        "f1_flood": float(f1),
    }
```

## Cell 5 - Dataset class (uses official split CSVs)
```python
class Sen1Floods11Dataset(Dataset):
    def __init__(self, csv_path, s1_root, label_root, augment=False):
        self.samples = []
        self.augment = augment

        with open(csv_path, "r") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) < 2:
                    continue
                s1_name = row[0].strip()
                lbl_name = row[1].strip()

                # Robust path resolution (rows may or may not include folder prefixes)
                s1_candidates = [
                    os.path.join(s1_root, s1_name),
                    os.path.join(s1_root, os.path.basename(s1_name)),
                ]
                lbl_candidates = [
                    os.path.join(label_root, lbl_name),
                    os.path.join(label_root, os.path.basename(lbl_name)),
                ]

                s1_path = next((p for p in s1_candidates if os.path.exists(p)), None)
                lbl_path = next((p for p in lbl_candidates if os.path.exists(p)), None)

                if s1_path is not None and lbl_path is not None:
                    self.samples.append((s1_path, lbl_path))

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No samples found for {csv_path}. Check downloaded files and CSV path formats."
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s1_path, lbl_path = self.samples[idx]
        s1 = normalize_s1(read_tif(s1_path))            # [2,H,W]
        lbl = process_label(read_tif(lbl_path))         # [H,W]

        x = torch.from_numpy(s1).float()
        y = torch.from_numpy(lbl).long()

        if self.augment:
            if random.random() < 0.5:
                x = torch.flip(x, dims=[2])
                y = torch.flip(y, dims=[1])
            if random.random() < 0.5:
                x = torch.flip(x, dims=[1])
                y = torch.flip(y, dims=[0])

        return {
            "x": x,
            "y": y,
            "s1_path": s1_path,
            "lbl_path": lbl_path,
        }

base_dir = "/content/sen1floods11"
train_csv = os.path.join(base_dir, "flood_train_data.csv")
val_csv = os.path.join(base_dir, "flood_valid_data.csv")
test_csv = os.path.join(base_dir, "flood_test_data.csv")

s1_root = os.path.join(base_dir, "files", "S1")
label_root = os.path.join(base_dir, "files", "Labels")

train_ds = Sen1Floods11Dataset(train_csv, s1_root, label_root, augment=True)
val_ds = Sen1Floods11Dataset(val_csv, s1_root, label_root, augment=False)
test_ds = Sen1Floods11Dataset(test_csv, s1_root, label_root, augment=False)

print("Train:", len(train_ds), "Val:", len(val_ds), "Test:", len(test_ds))
print("Example:", train_ds[0]["s1_path"], train_ds[0]["lbl_path"])
```

## Cell 6 - Dataloaders
```python
BATCH_SIZE = 8

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

print("Loaders ready")
```

## Cell 7 - Main model (FCN-ResNet50 adapted for 2-channel S1)
```python
model = torchvision.models.segmentation.fcn_resnet50(
    weights=None,
    weights_backbone=torchvision.models.ResNet50_Weights.DEFAULT,
    num_classes=2,
)

# Replace first conv to accept 2-channel SAR (VV, VH)
old_conv = model.backbone.conv1
model.backbone.conv1 = nn.Conv2d(
    in_channels=2,
    out_channels=old_conv.out_channels,
    kernel_size=old_conv.kernel_size,
    stride=old_conv.stride,
    padding=old_conv.padding,
    bias=False,
)

# Initialize new conv from original by averaging RGB weights into two channels
with torch.no_grad():
    if old_conv.weight.shape[1] == 3:
        w = old_conv.weight
        mean_w = w.mean(dim=1, keepdim=True)
        model.backbone.conv1.weight[:, 0:1] = mean_w
        model.backbone.conv1.weight[:, 1:2] = mean_w

model = model.to(DEVICE)
print("Model params (M):", round(sum(p.numel() for p in model.parameters()) / 1e6, 2))
```

## Cell 8 - Loss, optimizer, scheduler
```python
# Class weights can help with flood/non-flood imbalance
class_weights = torch.tensor([1.0, 4.0], device=DEVICE)
criterion = nn.CrossEntropyLoss(weight=class_weights, ignore_index=255)

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
EPOCHS = 8
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

print("Training config set")
```

## Cell 9 - Train and validate
```python
def run_epoch(loader, training=True):
    model.train(training)

    losses = []
    stats_accum = []

    pbar = tqdm(loader, leave=False)
    for batch in pbar:
        x = batch["x"].to(DEVICE, non_blocking=True)
        y = batch["y"].to(DEVICE, non_blocking=True)

        with torch.set_grad_enabled(training):
            out = model(x)["out"]
            loss = criterion(out, y)

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        losses.append(loss.item())
        stats_accum.append(compute_segmentation_stats(out.detach(), y.detach()))

        pbar.set_description(f"loss={np.mean(losses):.4f}")

    mean_stats = {
        "loss": float(np.mean(losses)),
        "acc": float(np.mean([s["acc"] for s in stats_accum])),
        "iou_flood": float(np.mean([s["iou_flood"] for s in stats_accum])),
        "precision_flood": float(np.mean([s["precision_flood"] for s in stats_accum])),
        "recall_flood": float(np.mean([s["recall_flood"] for s in stats_accum])),
        "f1_flood": float(np.mean([s["f1_flood"] for s in stats_accum])),
    }
    return mean_stats

best_iou = -1.0
best_path = "/content/best_sen1floods11_fcn.pt"
history = []

for epoch in range(1, EPOCHS + 1):
    train_m = run_epoch(train_loader, training=True)
    val_m = run_epoch(val_loader, training=False)
    scheduler.step()

    if val_m["iou_flood"] > best_iou:
        best_iou = val_m["iou_flood"]
        torch.save(model.state_dict(), best_path)

    row = {
        "epoch": epoch,
        "train_loss": train_m["loss"],
        "train_iou_flood": train_m["iou_flood"],
        "train_f1_flood": train_m["f1_flood"],
        "val_loss": val_m["loss"],
        "val_iou_flood": val_m["iou_flood"],
        "val_f1_flood": val_m["f1_flood"],
    }
    history.append(row)
    print(row)

print("Best checkpoint:", best_path)
```

## Cell 10 - Test metrics on held-out split
```python
model.load_state_dict(torch.load(best_path, map_location=DEVICE))
model.eval()

test_losses = []
all_stats = []

with torch.no_grad():
    for batch in tqdm(test_loader):
        x = batch["x"].to(DEVICE)
        y = batch["y"].to(DEVICE)

        out = model(x)["out"]
        loss = criterion(out, y)

        test_losses.append(loss.item())
        all_stats.append(compute_segmentation_stats(out, y))

summary = {
    "test_loss": float(np.mean(test_losses)),
    "test_acc": float(np.mean([s["acc"] for s in all_stats])),
    "test_iou_flood": float(np.mean([s["iou_flood"] for s in all_stats])),
    "test_precision_flood": float(np.mean([s["precision_flood"] for s in all_stats])),
    "test_recall_flood": float(np.mean([s["recall_flood"] for s in all_stats])),
    "test_f1_flood": float(np.mean([s["f1_flood"] for s in all_stats])),
}

print(summary)
```

## Cell 11 - Final result: before vs after with affected flood areas highlighted
```python
model.eval()

# Pick some samples from test split
indices = np.random.choice(len(test_ds), size=min(6, len(test_ds)), replace=False)

plt.figure(figsize=(16, 4 * len(indices)))

for r, idx in enumerate(indices):
    item = test_ds[idx]
    x = item["x"].unsqueeze(0).to(DEVICE)
    y_true = item["y"].numpy()

    with torch.no_grad():
        logits = model(x)["out"]
        y_pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()

    # Base "after" image (actual SAR observation)
    after_rgb = s1_to_rgb(item["x"].numpy())

    # Predicted affected area mask (flood = 1)
    pred_mask = (y_pred == 1).astype(np.uint8)

    # Estimated "before" dry proxy for visual comparison
    before_proxy = build_before_proxy(after_rgb, pred_mask)

    # Overlay affected areas on after image
    pred_overlay = overlay_mask(after_rgb, pred_mask, color=(1.0, 0.0, 0.0), alpha=0.45)

    # Optional GT overlay for reference
    gt_mask = (y_true == 1).astype(np.uint8)
    gt_overlay = overlay_mask(after_rgb, gt_mask, color=(0.0, 1.0, 1.0), alpha=0.35)

    affected_pct = 100.0 * pred_mask.mean()

    plt.subplot(len(indices), 4, 4*r + 1)
    plt.imshow(before_proxy)
    plt.axis("off")
    plt.title("Before (estimated dry proxy)")

    plt.subplot(len(indices), 4, 4*r + 2)
    plt.imshow(after_rgb)
    plt.axis("off")
    plt.title("After (observed SAR flood scene)")

    plt.subplot(len(indices), 4, 4*r + 3)
    plt.imshow(pred_overlay)
    plt.contour(pred_mask, levels=[0.5], colors=["yellow"], linewidths=1.0)
    plt.axis("off")
    plt.title(f"Pred affected areas | {affected_pct:.1f}%")

    plt.subplot(len(indices), 4, 4*r + 4)
    plt.imshow(gt_overlay)
    plt.contour(gt_mask, levels=[0.5], colors=["white"], linewidths=1.0)
    plt.axis("off")
    plt.title("Ground-truth affected areas")

plt.tight_layout()
plt.show()
```

## Cell 12 - Single-sample inference function (returns overlays + area ratio)
```python
def infer_flood_from_s1_path(s1_tif_path, threshold=0.5):
    s1 = normalize_s1(read_tif(s1_tif_path))
    x = torch.from_numpy(s1).float().unsqueeze(0).to(DEVICE)

    model.eval()
    with torch.no_grad():
        logits = model(x)["out"]
        probs = torch.softmax(logits, dim=1)[0, 1].cpu().numpy()  # flood probability map

    pred_mask = (probs >= threshold).astype(np.uint8)
    after_rgb = s1_to_rgb(s1)
    before_proxy = build_before_proxy(after_rgb, pred_mask)
    overlay = overlay_mask(after_rgb, pred_mask, color=(1.0, 0.0, 0.0), alpha=0.45)

    return {
        "before_proxy": before_proxy,
        "after_image": after_rgb,
        "flood_prob_map": probs,
        "pred_mask": pred_mask,
        "overlay": overlay,
        "affected_area_ratio": float(pred_mask.mean()),
    }

# Demo
demo_path = test_ds[0]["s1_path"]
result = infer_flood_from_s1_path(demo_path, threshold=0.5)

print("Affected area ratio:", round(result["affected_area_ratio"], 4))

plt.figure(figsize=(14, 4))
plt.subplot(1, 3, 1)
plt.imshow(result["before_proxy"])
plt.axis("off")
plt.title("Before (estimated dry proxy)")

plt.subplot(1, 3, 2)
plt.imshow(result["after_image"])
plt.axis("off")
plt.title("After")

plt.subplot(1, 3, 3)
plt.imshow(result["overlay"])
plt.contour(result["pred_mask"], levels=[0.5], colors=["yellow"], linewidths=1.2)
plt.axis("off")
plt.title(f"Affected areas | {100*result['affected_area_ratio']:.1f}%")

plt.tight_layout()
plt.show()
```

## Cell 13 - (Optional) Save model and outputs to Drive
```python
# from google.colab import drive
# drive.mount('/content/drive')
# !cp /content/best_sen1floods11_fcn.pt /content/drive/MyDrive/
```

## Notes
- This version uses real Sen1Floods11 hand-labeled flood data and official split CSV files.
- Main model is flood segmentation (pixel-level), which is appropriate for mapping affected areas.
- Sen1Floods11 flood split provides flood-state imagery + labels, not true paired pre-flood imagery for each chip.
- Therefore, the "before" panel is an estimated dry-scene proxy for visualization; the flood extent itself is predicted from real data.
