#!/usr/bin/env python3
"""
Colab-ready training script for flood mapping / flood-change with dataset built in.

Default mode (recommended):
    --dataset sen1floods11_compact
    Automatically downloads Sen1Floods11 hand-labeled subset and trains a strong 2-channel SAR flood model.

Optional advanced mode:
    --dataset custom_pairs
    Trains true 4-channel before/after change model from user CSVs.

Outputs:
    - checkpoint (.pt)
    - training_artifacts JSON
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn as nn
import torchvision
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


def run_cmd(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            "Command failed: " + " ".join(cmd) + "\nSTDOUT:\n" + proc.stdout + "\nSTDERR:\n" + proc.stderr
        )


def maybe_install_packages() -> None:
    run_cmd([
        "python",
        "-m",
        "pip",
        "install",
        "-q",
        "torch",
        "torchvision",
        "torchaudio",
        "rasterio",
        "scikit-learn",
        "tqdm",
    ])


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_tif(path: str | Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read()


def ensure_2ch_s1(arr: np.ndarray, path: str | Path) -> np.ndarray:
    if arr.ndim != 3:
        raise ValueError(f"Expected [C,H,W] for {path}, got {arr.shape}")
    if arr.shape[0] < 2:
        raise ValueError(f"Expected >=2 bands for {path}, got {arr.shape[0]}")
    return arr[:2]


def normalize_s1(arr: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(arr.astype(np.float32), nan=-50.0, posinf=1.0, neginf=-50.0)
    arr = np.clip(arr, -50.0, 1.0)
    arr = (arr + 50.0) / 51.0
    return arr


def process_label(lbl: np.ndarray) -> np.ndarray:
    lbl = lbl.astype(np.int16)
    if lbl.ndim == 3:
        lbl = lbl[0]
    lbl = lbl.copy()
    lbl[lbl == -1] = 255
    return lbl.astype(np.uint8)


class ChangePairDataset(Dataset):
    def __init__(self, csv_path: str | Path, augment: bool = False):
        self.samples: list[tuple[str, str, str]] = []
        self.augment = augment

        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            required = {"before_tif", "after_tif", "label_tif"}
            if not required.issubset(set(reader.fieldnames or [])):
                raise ValueError("CSV must contain headers: before_tif,after_tif,label_tif")

            for row in reader:
                b = row["before_tif"].strip()
                a = row["after_tif"].strip()
                y = row["label_tif"].strip()
                if os.path.exists(b) and os.path.exists(a) and os.path.exists(y):
                    self.samples.append((b, a, y))

        if not self.samples:
            raise RuntimeError(f"No valid rows found in CSV: {csv_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        before_p, after_p, label_p = self.samples[idx]

        b = normalize_s1(ensure_2ch_s1(read_tif(before_p), before_p))
        a = normalize_s1(ensure_2ch_s1(read_tif(after_p), after_p))
        y = process_label(read_tif(label_p))

        x = np.concatenate([b, a], axis=0)  # [4,H,W]
        x_t = torch.from_numpy(x).float()
        y_t = torch.from_numpy(y).long()

        if self.augment:
            if random.random() < 0.5:
                x_t = torch.flip(x_t, dims=[2])
                y_t = torch.flip(y_t, dims=[1])
            if random.random() < 0.5:
                x_t = torch.flip(x_t, dims=[1])
                y_t = torch.flip(y_t, dims=[0])
            if random.random() < 0.5:
                k = random.choice([1, 2, 3])
                x_t = torch.rot90(x_t, k=k, dims=[1, 2])
                y_t = torch.rot90(y_t, k=k, dims=[0, 1])

        return {
            "x": x_t,
            "y": y_t,
            "before_tif": before_p,
            "after_tif": after_p,
            "label_tif": label_p,
        }


class Sen1Floods11Dataset(Dataset):
    def __init__(self, csv_path: str | Path, s1_root: str | Path, label_root: str | Path, augment: bool = False):
        self.samples: list[tuple[str, str]] = []
        self.augment = augment

        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) < 2:
                    continue
                s1_name = row[0].strip()
                lbl_name = row[1].strip()

                s1_candidates = [
                    os.path.join(str(s1_root), s1_name),
                    os.path.join(str(s1_root), os.path.basename(s1_name)),
                ]
                lbl_candidates = [
                    os.path.join(str(label_root), lbl_name),
                    os.path.join(str(label_root), os.path.basename(lbl_name)),
                ]

                s1_path = next((p for p in s1_candidates if os.path.exists(p)), None)
                lbl_path = next((p for p in lbl_candidates if os.path.exists(p)), None)
                if s1_path is not None and lbl_path is not None:
                    self.samples.append((s1_path, lbl_path))

        if not self.samples:
            raise RuntimeError(f"No samples found for split: {csv_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s1_path, lbl_path = self.samples[idx]
        x = torch.from_numpy(normalize_s1(ensure_2ch_s1(read_tif(s1_path), s1_path))).float()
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

        return {"x": x, "y": y, "s1_path": s1_path, "label_tif": lbl_path}


@dataclass
class TrainConfig:
    dataset: str = "sen1floods11_compact"
    data_root: str = "/content/sen1floods11_compact"
    train_csv: str | None = None
    val_csv: str | None = None
    test_csv: str | None = None
    output_dir: str = "/content/training_output_4ch"
    epochs: int = 24
    batch_size: int = 2
    accum_steps: int = 4
    lr: float = 3e-4
    weight_decay: float = 1e-4
    early_stop_patience: int = 6
    seed: int = 42
    threshold_min: float = 0.20
    threshold_max: float = 0.70
    threshold_steps: int = 21
    auto_install: bool = False
    skip_download: bool = False


def build_model(device: str, in_channels: int) -> nn.Module:
    model = torchvision.models.segmentation.deeplabv3_resnet50(
        weights=None,
        weights_backbone=torchvision.models.ResNet50_Weights.DEFAULT,
        num_classes=2,
    )

    old_conv = model.backbone.conv1
    model.backbone.conv1 = nn.Conv2d(
        in_channels=in_channels,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=False,
    )

    # Initialize 4ch stem from pretrained RGB stem mean.
    with torch.no_grad():
        if old_conv.weight.shape[1] == 3:
            mean_w = old_conv.weight.mean(dim=1, keepdim=True)
            for ch in range(in_channels):
                model.backbone.conv1.weight[:, ch : ch + 1] = mean_w

    model = model.to(device)
    return model


def download_sen1floods11_compact(data_root: str) -> None:
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)
    os.chdir(root)

    if shutil.which("gsutil") is None:
        raise RuntimeError(
            "gsutil not found. In Colab run: !apt-get -qq update && !apt-get -qq install -y google-cloud-sdk"
        )

    run_cmd(["gsutil", "cp", "gs://sen1floods11/v1.1/splits/flood_handlabeled/flood_train_data.csv", "."])
    run_cmd(["gsutil", "cp", "gs://sen1floods11/v1.1/splits/flood_handlabeled/flood_valid_data.csv", "."])
    run_cmd(["gsutil", "cp", "gs://sen1floods11/v1.1/splits/flood_handlabeled/flood_test_data.csv", "."])

    Path("files/S1").mkdir(parents=True, exist_ok=True)
    Path("files/Labels").mkdir(parents=True, exist_ok=True)

    run_cmd(["gsutil", "-m", "rsync", "-r", "gs://sen1floods11/v1.1/data/flood_events/HandLabeled/S1Hand", "files/S1"])
    run_cmd(["gsutil", "-m", "rsync", "-r", "gs://sen1floods11/v1.1/data/flood_events/HandLabeled/LabelHand", "files/Labels"])


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, ignore_index: int = 255, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.softmax(logits, dim=1)[:, 1]
    tgt = (target == 1).float()
    valid = (target != ignore_index).float()

    probs = probs * valid
    tgt = tgt * valid

    inter = (probs * tgt).sum(dim=(1, 2))
    denom = probs.sum(dim=(1, 2)) + tgt.sum(dim=(1, 2))
    dice = (2 * inter + eps) / (denom + eps)
    return 1 - dice.mean()


def total_loss(logits: torch.Tensor, target: torch.Tensor, ce_criterion: nn.Module, ce_w: float = 0.4, dice_w: float = 0.6):
    ce = ce_criterion(logits, target)
    dice = soft_dice_loss(logits, target, ignore_index=255)
    loss = ce_w * ce + dice_w * dice
    return loss, float(ce.item()), float(dice.item())


def compute_stats_from_pred(pred: torch.Tensor, target: torch.Tensor, ignore_index: int = 255, eps: float = 1e-6) -> dict:
    valid = target != ignore_index
    pred_v = pred[valid]
    tgt_v = target[valid]

    if pred_v.numel() == 0:
        return {"acc": 0.0, "iou_change": 0.0, "precision_change": 0.0, "recall_change": 0.0, "f1_change": 0.0}

    acc = float((pred_v == tgt_v).float().mean().item())

    pred_c = pred_v == 1
    tgt_c = tgt_v == 1

    inter = float((pred_c & tgt_c).float().sum().item())
    union = float((pred_c | tgt_c).float().sum().item())
    iou = inter / (union + eps)

    y_true = tgt_c.cpu().numpy().astype(np.uint8)
    y_pred = pred_c.cpu().numpy().astype(np.uint8)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)

    return {
        "acc": acc,
        "iou_change": float(iou),
        "precision_change": float(p),
        "recall_change": float(r),
        "f1_change": float(f1),
    }


def scan_best_threshold(prob_map: torch.Tensor, target: torch.Tensor, t_min: float, t_max: float, t_steps: int):
    thresholds = np.linspace(t_min, t_max, t_steps)
    best_t = 0.5
    best_iou = -1.0
    best_stats = None

    for t in thresholds:
        pred = (prob_map >= float(t)).long()
        stats = compute_stats_from_pred(pred, target, ignore_index=255)
        if stats["iou_change"] > best_iou:
            best_iou = stats["iou_change"]
            best_t = float(t)
            best_stats = stats

    return best_t, best_stats


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: torch.amp.GradScaler,
    ce_criterion: nn.Module,
    device: str,
    training: bool,
    accum_steps: int,
    threshold_scan: bool,
    t_min: float,
    t_max: float,
    t_steps: int,
) -> dict:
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
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)

        amp_ctx = torch.amp.autocast(device_type="cuda", enabled=(device == "cuda")) if training else torch.autocast(device_type="cpu", enabled=False)

        with torch.set_grad_enabled(training):
            with amp_ctx:
                logits = model(x)["out"]
                loss, ce_val, dice_val = total_loss(logits, y, ce_criterion)

            if training:
                scaled_loss = loss / accum_steps
                scaler.scale(scaled_loss).backward()

                should_step = ((step + 1) % accum_steps == 0) or ((step + 1) == len(loader))
                if should_step:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

        losses.append(float(loss.item()))
        ce_vals.append(ce_val)
        dice_vals.append(dice_val)

        prob = torch.softmax(logits.detach(), dim=1)[:, 1]
        pred_default = (prob >= 0.5).long()
        stats_default.append(compute_stats_from_pred(pred_default, y.detach(), ignore_index=255))

        if threshold_scan:
            probs_all.append(prob.detach().cpu())
            targets_all.append(y.detach().cpu())

        pbar.set_description(f"loss={np.mean(losses):.4f}")

    if training:
        scheduler.step()

    iou_default = float(np.mean([s["iou_change"] for s in stats_default]))
    f1_default = float(np.mean([s["f1_change"] for s in stats_default]))

    if threshold_scan and probs_all:
        probs_cat = torch.cat(probs_all, dim=0)
        targets_cat = torch.cat(targets_all, dim=0)
        best_t, best_stats = scan_best_threshold(probs_cat, targets_cat, t_min=t_min, t_max=t_max, t_steps=t_steps)
    else:
        best_t = 0.5
        best_stats = {"iou_change": iou_default, "f1_change": f1_default}

    return {
        "loss": float(np.mean(losses)),
        "ce": float(np.mean(ce_vals)),
        "dice": float(np.mean(dice_vals)),
        "acc@0.5": float(np.mean([s["acc"] for s in stats_default])),
        "iou@0.5": iou_default,
        "f1@0.5": f1_default,
        "best_threshold": float(best_t),
        "best_iou": float(best_stats["iou_change"]),
        "best_f1": float(best_stats["f1_change"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train flood model with built-in compact dataset or custom 4ch pairs")
    parser.add_argument("--dataset", choices=["sen1floods11_compact", "custom_pairs"], default="sen1floods11_compact")
    parser.add_argument("--data-root", default="/content/sen1floods11_compact")
    parser.add_argument("--train-csv")
    parser.add_argument("--val-csv")
    parser.add_argument("--test-csv")
    parser.add_argument("--output-dir", default="/content/training_output_4ch")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accum-steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--early-stop-patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold-min", type=float, default=0.20)
    parser.add_argument("--threshold-max", type=float, default=0.70)
    parser.add_argument("--threshold-steps", type=int, default=21)
    parser.add_argument("--auto-install", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    cfg = TrainConfig(
        dataset=args.dataset,
        data_root=args.data_root,
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        test_csv=args.test_csv,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        accum_steps=args.accum_steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        early_stop_patience=args.early_stop_patience,
        seed=args.seed,
        threshold_min=args.threshold_min,
        threshold_max=args.threshold_max,
        threshold_steps=args.threshold_steps,
        auto_install=args.auto_install,
        skip_download=args.skip_download,
    )

    if cfg.auto_install:
        maybe_install_packages()

    seed_everything(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    if cfg.dataset == "sen1floods11_compact":
        if not cfg.skip_download:
            download_sen1floods11_compact(cfg.data_root)

        root = Path(cfg.data_root)
        train_ds = Sen1Floods11Dataset(root / "flood_train_data.csv", root / "files" / "S1", root / "files" / "Labels", augment=True)
        val_ds = Sen1Floods11Dataset(root / "flood_valid_data.csv", root / "files" / "S1", root / "files" / "Labels", augment=False)
        test_ds = Sen1Floods11Dataset(root / "flood_test_data.csv", root / "files" / "S1", root / "files" / "Labels", augment=False)
        in_channels = 2
        checkpoint_name = "Flood_model.pt"
        class_weights = torch.tensor([1.0, 4.0], device=device)
        threshold_min = 0.30
        threshold_max = 0.70
        threshold_steps = 17
    else:
        if not (cfg.train_csv and cfg.val_csv and cfg.test_csv):
            raise ValueError("For custom_pairs dataset, provide --train-csv --val-csv --test-csv")
        train_ds = ChangePairDataset(cfg.train_csv, augment=True)
        val_ds = ChangePairDataset(cfg.val_csv, augment=False)
        test_ds = ChangePairDataset(cfg.test_csv, augment=False)
        in_channels = 4
        checkpoint_name = "FloodChange4ch_model.pt"
        class_weights = torch.tensor([1.0, 5.0], device=device)
        threshold_min = cfg.threshold_min
        threshold_max = cfg.threshold_max
        threshold_steps = cfg.threshold_steps

    print("Train:", len(train_ds), "Val:", len(val_ds), "Test:", len(test_ds))

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    model = build_model(device=device, in_channels=in_channels)

    ce_criterion = nn.CrossEntropyLoss(weight=class_weights, ignore_index=255)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / checkpoint_name
    artifacts_path = out_dir / ("training_artifacts_2ch.json" if in_channels == 2 else "training_artifacts_4ch.json")

    best_val_iou = -1.0
    best_threshold = 0.5
    patience_left = cfg.early_stop_patience
    history = []

    for epoch in range(1, cfg.epochs + 1):
        tr = run_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            ce_criterion=ce_criterion,
            device=device,
            training=True,
            accum_steps=cfg.accum_steps,
            threshold_scan=False,
            t_min=threshold_min,
            t_max=threshold_max,
            t_steps=threshold_steps,
        )

        va = run_epoch(
            model=model,
            loader=val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            ce_criterion=ce_criterion,
            device=device,
            training=False,
            accum_steps=cfg.accum_steps,
            threshold_scan=True,
            t_min=threshold_min,
            t_max=threshold_max,
            t_steps=threshold_steps,
        )

        if va["best_iou"] > best_val_iou:
            best_val_iou = va["best_iou"]
            best_threshold = va["best_threshold"]
            torch.save(model.state_dict(), ckpt_path)
            patience_left = cfg.early_stop_patience
        else:
            patience_left -= 1

        row = {
            "epoch": epoch,
            "train_loss": tr["loss"],
            "train_iou_best_t": tr["best_iou"],
            "val_loss": va["loss"],
            "val_iou_best_t": va["best_iou"],
            "val_f1_best_t": va["best_f1"],
            "val_best_threshold": va["best_threshold"],
            "patience_left": patience_left,
        }
        history.append(row)
        print(row)

        if patience_left <= 0:
            print("Early stopping triggered")
            break

        if device == "cuda":
            torch.cuda.empty_cache()

    print("Best checkpoint:", str(ckpt_path))
    print("Best val IoU:", round(best_val_iou, 4), "Best threshold:", round(best_threshold, 3))

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    test_losses = []
    stats_05 = []
    stats_tuned = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            logits = model(x)["out"]

            loss, _, _ = total_loss(logits, y, ce_criterion)
            test_losses.append(float(loss.item()))

            prob = torch.softmax(logits, dim=1)[:, 1]
            pred_05 = (prob >= 0.5).long()
            pred_t = (prob >= best_threshold).long()
            stats_05.append(compute_stats_from_pred(pred_05, y, ignore_index=255))
            stats_tuned.append(compute_stats_from_pred(pred_t, y, ignore_index=255))

    summary = {
        "device": device,
        "dataset": cfg.dataset,
        "in_channels": in_channels,
        "best_val_iou": best_val_iou,
        "best_threshold": best_threshold,
        "test_loss": float(np.mean(test_losses)),
        "test_iou@0.5": float(np.mean([s["iou_change"] for s in stats_05])),
        "test_f1@0.5": float(np.mean([s["f1_change"] for s in stats_05])),
        "test_iou@tuned": float(np.mean([s["iou_change"] for s in stats_tuned])),
        "test_f1@tuned": float(np.mean([s["f1_change"] for s in stats_tuned])),
    }

    artifacts = {
        "config": {
            "train_csv": cfg.train_csv,
            "val_csv": cfg.val_csv,
            "test_csv": cfg.test_csv,
            "output_dir": cfg.output_dir,
            "epochs": cfg.epochs,
            "batch_size": cfg.batch_size,
            "accum_steps": cfg.accum_steps,
            "lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
            "early_stop_patience": cfg.early_stop_patience,
            "seed": cfg.seed,
            "threshold_min": threshold_min,
            "threshold_max": threshold_max,
            "threshold_steps": threshold_steps,
            "in_channels": in_channels,
        },
        "checkpoint_path": str(ckpt_path),
        "summary": summary,
        "history": history,
    }

    with open(artifacts_path, "w", encoding="utf-8") as f:
        json.dump(artifacts, f, indent=2)

    print("Training artifacts saved to:", str(artifacts_path))
    print("Checkpoint saved to:", str(ckpt_path))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
