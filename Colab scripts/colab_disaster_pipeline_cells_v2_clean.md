# Colab Notebook: Sen1Floods11 Expanded + Stronger Model (Clean Cell Format)

# Cell 1 - Install dependencies
%pip -q install torch torchvision torchaudio rasterio scikit-learn matplotlib tqdm scipy

# Cell 2 - Imports and global config
import os
import csv
import re
import random
import numpy as np
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from scipy.ndimage import gaussian_filter
import rasterio
from contextlib import nullcontext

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

# Reduce allocator fragmentation on long Colab runs.
if DEVICE == "cuda":
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Cell 3 - Download expanded Sen1Floods11 data (hand-labeled + weakly-labeled)
%%bash
set -e
mkdir -p /content/sen1floods11
cd /content/sen1floods11

# Hand-labeled flood splits
gsutil cp gs://sen1floods11/v1.1/splits/flood_handlabeled/flood_train_data.csv .
gsutil cp gs://sen1floods11/v1.1/splits/flood_handlabeled/flood_valid_data.csv .
gsutil cp gs://sen1floods11/v1.1/splits/flood_handlabeled/flood_test_data.csv .

# Hand-labeled data
mkdir -p files/S1 files/Labels
gsutil -m rsync -r gs://sen1floods11/v1.1/data/flood_events/HandLabeled/S1Hand files/S1
gsutil -m rsync -r gs://sen1floods11/v1.1/data/flood_events/HandLabeled/LabelHand files/Labels

# Weakly-labeled data for pretraining
mkdir -p files/S1Weak files/WeakLabels
gsutil -m rsync -r gs://sen1floods11/v1.1/data/flood_events/WeaklyLabeled/S1Weak files/S1Weak
# Use Otsu weak labels as pretraining target
gsutil -m rsync -r gs://sen1floods11/v1.1/data/flood_events/WeaklyLabeled/S1OtsuLabelWeak files/WeakLabels

echo "Hand S1:" $(ls files/S1 | wc -l)
echo "Hand Labels:" $(ls files/Labels | wc -l)
echo "Weak S1:" $(ls files/S1Weak | wc -l)
echo "Weak Labels:" $(ls files/WeakLabels | wc -l)

# Cell 4 - Utility functions
def read_tif(path):
    with rasterio.open(path) as src:
        arr = src.read()
    return arr


def normalize_s1(arr):
    arr = np.nan_to_num(arr.astype(np.float32), nan=-50.0, posinf=1.0, neginf=-50.0)
    arr = np.clip(arr, -50.0, 1.0)
    arr = (arr + 50.0) / 51.0
    return arr


def process_label(lbl):
    lbl = lbl.astype(np.int16)
    if lbl.ndim == 3:
        lbl = lbl[0]
    lbl = lbl.copy()
    lbl[lbl == -1] = 255
    return lbl.astype(np.uint8)


def s1_to_rgb(s1_2hw):
    vv = s1_2hw[0]
    vh = s1_2hw[1]
    b = 0.5 * (vv + vh)
    rgb = np.stack([vv, vh, b], axis=-1)
    return np.clip(rgb, 0.0, 1.0)


def overlay_mask(base_rgb, mask, color=(1.0, 0.0, 0.0), alpha=0.45):
    color_arr = np.array(color, dtype=np.float32)
    mask = (mask > 0).astype(np.float32)
    mask3 = np.repeat(mask[..., None], 3, axis=2)
    out = base_rgb * (1 - alpha * mask3) + color_arr * (alpha * mask3)
    return np.clip(out, 0.0, 1.0)


def build_before_proxy(after_rgb, flood_mask):
    smooth = gaussian_filter(after_rgb, sigma=(2, 2, 0))
    mask3 = np.repeat((flood_mask > 0)[..., None], 3, axis=2)
    before_proxy = after_rgb.copy()
    before_proxy[mask3] = smooth[mask3]
    return np.clip(before_proxy, 0.0, 1.0)


def soft_dice_loss(logits, target, ignore_index=255, eps=1e-6):
    probs = torch.softmax(logits, dim=1)[:, 1]
    tgt = (target == 1).float()
    valid = (target != ignore_index).float()

    probs = probs * valid
    tgt = tgt * valid

    inter = (probs * tgt).sum(dim=(1, 2))
    denom = probs.sum(dim=(1, 2)) + tgt.sum(dim=(1, 2))
    dice = (2 * inter + eps) / (denom + eps)
    return 1 - dice.mean()


def compute_segmentation_stats_from_pred(pred, target, ignore_index=255, eps=1e-6):
    valid = (target != ignore_index)
    pred_v = pred[valid]
    tgt_v = target[valid]

    if pred_v.numel() == 0:
        return {"acc": 0.0, "iou_flood": 0.0, "precision_flood": 0.0, "recall_flood": 0.0, "f1_flood": 0.0}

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


def scan_best_threshold(prob_map, target, ignore_index=255, thresholds=None):
    if thresholds is None:
        thresholds = np.linspace(0.30, 0.70, 17)

    best_t = 0.5
    best_iou = -1.0
    best_stats = None

    for t in thresholds:
        pred = (prob_map >= t).long()
        stats = compute_segmentation_stats_from_pred(pred, target, ignore_index=ignore_index)
        if stats["iou_flood"] > best_iou:
            best_iou = stats["iou_flood"]
            best_t = float(t)
            best_stats = stats

    return best_t, best_stats

# Cell 5 - Build weak-label pairs for pretraining
def chip_key(filename):
    name = os.path.basename(filename)
    stem = os.path.splitext(name)[0]
    if "_" not in stem:
        return stem
    return stem.rsplit("_", 1)[0]


def build_weak_pairs(s1_weak_root, weak_label_root):
    s1_files = [f for f in os.listdir(s1_weak_root) if f.lower().endswith(".tif")]
    lb_files = [f for f in os.listdir(weak_label_root) if f.lower().endswith(".tif")]

    s1_map = {chip_key(f): os.path.join(s1_weak_root, f) for f in s1_files}
    lb_map = {chip_key(f): os.path.join(weak_label_root, f) for f in lb_files}

    common = sorted(set(s1_map.keys()) & set(lb_map.keys()))
    pairs = [(s1_map[k], lb_map[k]) for k in common]
    return pairs

base_dir = "/content/sen1floods11"
weak_pairs = build_weak_pairs(os.path.join(base_dir, "files", "S1Weak"), os.path.join(base_dir, "files", "WeakLabels"))
print("Weak pretrain pairs:", len(weak_pairs))
print("Example weak pair:", weak_pairs[0] if len(weak_pairs) else "None")

# Cell 6 - Dataset classes (hand split + weak pretrain)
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
            raise RuntimeError("No samples found for split: " + csv_path)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s1_path, lbl_path = self.samples[idx]
        x = torch.from_numpy(normalize_s1(read_tif(s1_path))).float()
        y = torch.from_numpy(process_label(read_tif(lbl_path))).long()

        if self.augment:
            if random.random() < 0.5:
                x = torch.flip(x, dims=[2])
                y = torch.flip(y, dims=[1])
            if random.random() < 0.5:
                x = torch.flip(x, dims=[1])
                y = torch.flip(y, dims=[0])
            if random.random() < 0.5:
                k = random.choice([1, 2, 3])
                x = torch.rot90(x, k=k, dims=[1, 2])
                y = torch.rot90(y, k=k, dims=[0, 1])

        return {"x": x, "y": y, "s1_path": s1_path, "lbl_path": lbl_path}


class PairDataset(Dataset):
    def __init__(self, pairs, augment=False):
        self.pairs = pairs
        self.augment = augment

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        s1_path, lbl_path = self.pairs[idx]
        x = torch.from_numpy(normalize_s1(read_tif(s1_path))).float()
        y = torch.from_numpy(process_label(read_tif(lbl_path))).long()

        if self.augment:
            if random.random() < 0.5:
                x = torch.flip(x, dims=[2])
                y = torch.flip(y, dims=[1])
            if random.random() < 0.5:
                x = torch.flip(x, dims=[1])
                y = torch.flip(y, dims=[0])
            if random.random() < 0.5:
                k = random.choice([1, 2, 3])
                x = torch.rot90(x, k=k, dims=[1, 2])
                y = torch.rot90(y, k=k, dims=[0, 1])

        return {"x": x, "y": y, "s1_path": s1_path, "lbl_path": lbl_path}

train_csv = os.path.join(base_dir, "flood_train_data.csv")
val_csv = os.path.join(base_dir, "flood_valid_data.csv")
test_csv = os.path.join(base_dir, "flood_test_data.csv")

hand_s1_root = os.path.join(base_dir, "files", "S1")
hand_label_root = os.path.join(base_dir, "files", "Labels")

train_ds = Sen1Floods11Dataset(train_csv, hand_s1_root, hand_label_root, augment=True)
val_ds = Sen1Floods11Dataset(val_csv, hand_s1_root, hand_label_root, augment=False)
test_ds = Sen1Floods11Dataset(test_csv, hand_s1_root, hand_label_root, augment=False)
weak_ds = PairDataset(weak_pairs, augment=True)

print("Hand Train:", len(train_ds), "Val:", len(val_ds), "Test:", len(test_ds))
print("Weak Pretrain:", len(weak_ds))

# Cell 7 - DataLoaders (Colab-safe)
BATCH_SIZE_WEAK = 2
BATCH_SIZE_HAND = 2
ACCUM_STEPS_WEAK = 4
ACCUM_STEPS_HAND = 4

# num_workers=0 avoids Colab multiprocessing teardown errors
weak_loader = DataLoader(weak_ds, batch_size=BATCH_SIZE_WEAK, shuffle=True, num_workers=0, pin_memory=True)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE_HAND, shuffle=True, num_workers=0, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE_HAND, shuffle=False, num_workers=0, pin_memory=True)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE_HAND, shuffle=False, num_workers=0, pin_memory=True)

print("Loaders ready")

# Cell 8 - Stronger model: DeepLabV3-ResNet50 with 2-channel SAR input
# Use ResNet50 backbone for significantly lower VRAM usage on Colab GPUs.
model = torchvision.models.segmentation.deeplabv3_resnet50(
    weights=None,
    weights_backbone=torchvision.models.ResNet50_Weights.DEFAULT,
    num_classes=2,
)

old_conv = model.backbone.conv1
model.backbone.conv1 = nn.Conv2d(
    in_channels=2,
    out_channels=old_conv.out_channels,
    kernel_size=old_conv.kernel_size,
    stride=old_conv.stride,
    padding=old_conv.padding,
    bias=False,
)

with torch.no_grad():
    if old_conv.weight.shape[1] == 3:
        mean_w = old_conv.weight.mean(dim=1, keepdim=True)
        model.backbone.conv1.weight[:, 0:1] = mean_w
        model.backbone.conv1.weight[:, 1:2] = mean_w

model = model.to(DEVICE)
print("Model params (M):", round(sum(p.numel() for p in model.parameters()) / 1e6, 2))

# Cell 9 - Loss, optimizer, scheduler, and early-stopping config
class_weights = torch.tensor([1.0, 4.0], device=DEVICE)
ce_criterion = nn.CrossEntropyLoss(weight=class_weights, ignore_index=255)


def total_loss(logits, target, ce_w=0.5, dice_w=0.5):
    ce = ce_criterion(logits, target)
    dice = soft_dice_loss(logits, target, ignore_index=255)
    return ce_w * ce + dice_w * dice, ce.item(), dice.item()

PRETRAIN_EPOCHS = 4
FINETUNE_EPOCHS = 16
EARLY_STOP_PATIENCE = 5

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=PRETRAIN_EPOCHS + FINETUNE_EPOCHS)
scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))

# Cell 10 - Training/evaluation routines (with optional threshold scanning)
def run_epoch(loader, training=True, accum_steps=1, threshold_scan=False):
    model.train(training)

    losses = []
    ce_vals = []
    dice_vals = []

    stats_default = []
    probs_all = []
    targets_all = []

    pbar = tqdm(loader, leave=False)
    if training:
        optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(pbar):
        x = batch["x"].to(DEVICE, non_blocking=True)
        y = batch["y"].to(DEVICE, non_blocking=True)

        amp_ctx = torch.amp.autocast(device_type="cuda", enabled=(DEVICE == "cuda")) if training else nullcontext()
        with torch.set_grad_enabled(training):
            with amp_ctx:
                logits = model(x)["out"]
                loss, ce_val, dice_val = total_loss(logits, y)

            if training:
                scaled_loss = loss / accum_steps
                scaler.scale(scaled_loss).backward()

                should_step = ((step + 1) % accum_steps == 0) or ((step + 1) == len(loader))
                if should_step:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

        losses.append(loss.item())
        ce_vals.append(ce_val)
        dice_vals.append(dice_val)

        prob = torch.softmax(logits.detach(), dim=1)[:, 1]
        pred_default = (prob >= 0.5).long()
        stats_default.append(compute_segmentation_stats_from_pred(pred_default, y.detach()))

        if threshold_scan:
            probs_all.append(prob.detach().cpu())
            targets_all.append(y.detach().cpu())

        pbar.set_description(f"loss={np.mean(losses):.4f}")

    iou_default = float(np.mean([s["iou_flood"] for s in stats_default]))
    f1_default = float(np.mean([s["f1_flood"] for s in stats_default]))
    if threshold_scan and len(probs_all) > 0:
        probs_cat = torch.cat(probs_all, dim=0)
        targets_cat = torch.cat(targets_all, dim=0)
        best_t, best_t_stats = scan_best_threshold(probs_cat, targets_cat, ignore_index=255)
    else:
        best_t = 0.5
        best_t_stats = {"iou_flood": iou_default, "f1_flood": f1_default}

    out = {
        "loss": float(np.mean(losses)),
        "ce": float(np.mean(ce_vals)),
        "dice": float(np.mean(dice_vals)),
        "acc@0.5": float(np.mean([s["acc"] for s in stats_default])),
        "iou@0.5": iou_default,
        "f1@0.5": f1_default,
        "best_threshold": float(best_t),
        "best_iou": float(best_t_stats["iou_flood"]),
        "best_f1": float(best_t_stats["f1_flood"]),
    }
    return out

# Cell 11 - Stage A pretraining on weak labels
print("Stage A: Weak-label pretraining")
pretrain_history = []

for epoch in range(1, PRETRAIN_EPOCHS + 1):
    # Disable threshold scan in weak pretraining to avoid storing huge full-epoch maps in RAM.
    train_m = run_epoch(weak_loader, training=True, accum_steps=ACCUM_STEPS_WEAK, threshold_scan=False)
    scheduler.step()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    row = {
        "epoch": epoch,
        "stage": "pretrain_weak",
        "train_loss": train_m["loss"],
        "train_iou_best_t": train_m["best_iou"],
        "train_f1_best_t": train_m["best_f1"],
        "best_threshold": train_m["best_threshold"],
    }
    pretrain_history.append(row)
    print(row)

# Cell 12 - Stage B fine-tuning on hand-labeled splits with early stopping
print("Stage B: Fine-tune on hand-labeled splits")

best_val_iou = -1.0
best_path = "/content/best_sen1floods11_deeplabv3_r50.pt"
patience_left = EARLY_STOP_PATIENCE
best_threshold = 0.5
finetune_history = []

for epoch in range(1, FINETUNE_EPOCHS + 1):
    tr = run_epoch(train_loader, training=True, accum_steps=ACCUM_STEPS_HAND, threshold_scan=False)
    va = run_epoch(val_loader, training=False, threshold_scan=True)
    scheduler.step()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    if va["best_iou"] > best_val_iou:
        best_val_iou = va["best_iou"]
        best_threshold = va["best_threshold"]
        torch.save(model.state_dict(), best_path)
        patience_left = EARLY_STOP_PATIENCE
    else:
        patience_left -= 1

    row = {
        "epoch": epoch,
        "stage": "finetune_hand",
        "train_loss": tr["loss"],
        "train_iou_best_t": tr["best_iou"],
        "val_loss": va["loss"],
        "val_iou_best_t": va["best_iou"],
        "val_f1_best_t": va["best_f1"],
        "val_best_threshold": va["best_threshold"],
        "patience_left": patience_left,
    }
    finetune_history.append(row)
    print(row)

    if patience_left <= 0:
        print("Early stopping triggered")
        break

print("Best checkpoint:", best_path)
print("Best val IoU:", round(best_val_iou, 4), "Best threshold:", round(best_threshold, 3))

# Cell 13 - Test evaluation with tuned threshold
model.load_state_dict(torch.load(best_path, map_location=DEVICE))
model.eval()

test_losses = []
stats_05 = []
stats_tuned_list = []

with torch.no_grad():
    for batch in tqdm(test_loader):
        x = batch["x"].to(DEVICE)
        y = batch["y"].to(DEVICE)
        logits = model(x)["out"]

        loss, _, _ = total_loss(logits, y)
        test_losses.append(loss.item())

        prob = torch.softmax(logits, dim=1)[:, 1]
        pred_05 = (prob >= 0.5).long()
        pred_tuned = (prob >= best_threshold).long()
        stats_05.append(compute_segmentation_stats_from_pred(pred_05, y))
        stats_tuned_list.append(compute_segmentation_stats_from_pred(pred_tuned, y))

    stats_tuned = {
        "iou_flood": float(np.mean([s["iou_flood"] for s in stats_tuned_list])),
        "f1_flood": float(np.mean([s["f1_flood"] for s in stats_tuned_list])),
    }

summary = {
    "test_loss": float(np.mean(test_losses)),
    "test_iou@0.5": float(np.mean([s["iou_flood"] for s in stats_05])),
    "test_f1@0.5": float(np.mean([s["f1_flood"] for s in stats_05])),
    "test_iou@tuned": stats_tuned["iou_flood"],
    "test_f1@tuned": stats_tuned["f1_flood"],
    "tuned_threshold": float(best_threshold),
}
print(summary)

# Cell 14 - Final result visualization: before proxy, after SAR, predicted affected areas, ground truth
model.eval()
indices = np.random.choice(len(test_ds), size=min(6, len(test_ds)), replace=False)

plt.figure(figsize=(16, 4 * len(indices)))
for r, idx in enumerate(indices):
    item = test_ds[idx]
    x = item["x"].unsqueeze(0).to(DEVICE)
    y_true = item["y"].numpy()

    with torch.no_grad():
        logits = model(x)["out"]
        prob = torch.softmax(logits, dim=1)[0, 1].cpu().numpy()
    y_pred = (prob >= best_threshold).astype(np.uint8)

    after_rgb = s1_to_rgb(item["x"].numpy())
    before_proxy = build_before_proxy(after_rgb, y_pred)
    pred_overlay = overlay_mask(after_rgb, y_pred, color=(1.0, 0.0, 0.0), alpha=0.45)

    gt_mask = (y_true == 1).astype(np.uint8)
    gt_overlay = overlay_mask(after_rgb, gt_mask, color=(0.0, 1.0, 1.0), alpha=0.35)

    affected_pct = 100.0 * float(y_pred.mean())

    plt.subplot(len(indices), 4, 4*r + 1)
    plt.imshow(before_proxy)
    plt.axis("off")
    plt.title("Before (estimated dry proxy)")

    plt.subplot(len(indices), 4, 4*r + 2)
    plt.imshow(after_rgb)
    plt.axis("off")
    plt.title("After (observed SAR scene)")

    plt.subplot(len(indices), 4, 4*r + 3)
    plt.imshow(pred_overlay)
    plt.contour(y_pred, levels=[0.5], colors=["yellow"], linewidths=1.0)
    plt.axis("off")
    plt.title(f"Pred affected areas | {affected_pct:.1f}%")

    plt.subplot(len(indices), 4, 4*r + 4)
    plt.imshow(gt_overlay)
    plt.contour(gt_mask, levels=[0.5], colors=["white"], linewidths=1.0)
    plt.axis("off")
    plt.title("Ground-truth affected areas")

plt.tight_layout()
plt.show()

# Cell 15 - Single-sample inference helper (uses tuned threshold)
def infer_flood_from_s1_path(s1_tif_path, threshold=None):
    if threshold is None:
        threshold = best_threshold

    s1 = normalize_s1(read_tif(s1_tif_path))
    x = torch.from_numpy(s1).float().unsqueeze(0).to(DEVICE)

    model.eval()
    with torch.no_grad():
        logits = model(x)["out"]
        probs = torch.softmax(logits, dim=1)[0, 1].cpu().numpy()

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
        "threshold": float(threshold),
        "affected_area_ratio": float(pred_mask.mean()),
    }

# Demo
demo_path = test_ds[0]["s1_path"]
res = infer_flood_from_s1_path(demo_path)
print("Threshold:", round(res["threshold"], 3), "Affected ratio:", round(res["affected_area_ratio"], 4))

plt.figure(figsize=(14, 4))
plt.subplot(1, 3, 1)
plt.imshow(res["before_proxy"])
plt.axis("off")
plt.title("Before (estimated)")

plt.subplot(1, 3, 2)
plt.imshow(res["after_image"])
plt.axis("off")
plt.title("After")

plt.subplot(1, 3, 3)
plt.imshow(res["overlay"])
plt.contour(res["pred_mask"], levels=[0.5], colors=["yellow"], linewidths=1.2)
plt.axis("off")
plt.title(f"Affected areas | {100*res['affected_area_ratio']:.1f}%")

plt.tight_layout()
plt.show()

# Cell 16 - Optional save to Drive
# from google.colab import drive
# drive.mount('/content/drive')
# !cp /content/best_sen1floods11_deeplabv3_r50.pt /content/drive/MyDrive/

# Notes
# - This script increases dataset usage by adding weakly-labeled pretraining before hand-labeled fine-tuning.
# - This script strengthens the model by using DeepLabV3-ResNet50 + CE/Dice loss + tuned threshold + early stopping.
# - This script avoids Colab multiprocessing teardown errors by using num_workers=0.
