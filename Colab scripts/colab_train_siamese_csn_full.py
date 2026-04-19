#!/usr/bin/env python3
"""
Colab-ready Siamese-CSN training (combined segmentation + contrastive loss).

Default dataset mode (recommended):
- Uses Sen1Floods11 hand-labeled data (public benchmark-quality SAR flood labels)
- Also supports larger training with weakly-labeled samples
- Auto-downloads splits and imagery
- Auto-builds proxy before/after pair CSVs for CSN training

Custom CSV mode:
before_tif,after_tif,label_tif
/path/pre1.tif,/path/post1.tif,/path/change_label1.tif

Saves:
- SiameseCSN_model.pt (dict with model_kind and state_dict)
- training_artifacts_siamese_csn.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from scipy.ndimage import gaussian_filter
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


SEN1_BUCKET = "gs://sen1floods11/v1.1"


class SiameseCSN(nn.Module):
    """Shared-encoder Siamese model with segmentation and CSN distance output."""

    model_kind = "siamese-csn"

    def __init__(self, embedding_dim: int = 128, num_classes: int = 2):
        super().__init__()
        base = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)

        old_conv = base.conv1
        base.conv1 = nn.Conv2d(
            in_channels=2,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        with torch.no_grad():
            mean_w = old_conv.weight.mean(dim=1, keepdim=True)
            base.conv1.weight[:, 0:1] = mean_w
            base.conv1.weight[:, 1:2] = mean_w

        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

        self.seg_head = nn.Conv2d(512, num_classes, kernel_size=1)
        self.proj = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, embedding_dim),
        )

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x

    def forward_single(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feat = self._encode(x)
        seg_logits = self.seg_head(feat)
        seg_logits = F.interpolate(seg_logits, size=x.shape[-2:], mode="bilinear", align_corners=False)

        pooled = F.adaptive_avg_pool2d(feat, output_size=1).flatten(1)
        emb = F.normalize(self.proj(pooled), p=2, dim=1)

        return {
            "seg_logits": seg_logits,
            "embedding": emb,
            "feature_map": feat,
        }

    def forward_pair(self, before_x: torch.Tensor, after_x: torch.Tensor) -> dict[str, torch.Tensor]:
        b = self.forward_single(before_x)
        a = self.forward_single(after_x)
        distance = torch.norm(b["embedding"] - a["embedding"], p=2, dim=1)
        return {
            "out_before": b["seg_logits"],
            "out_after": a["seg_logits"],
            "embedding_before": b["embedding"],
            "embedding_after": a["embedding"],
            "distance": distance,
            "feature_before": b["feature_map"],
            "feature_after": a["feature_map"],
        }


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
        "scipy",
        "tqdm",
    ])


def download_sen1floods11_assets(data_root: str, include_weak: bool = False) -> None:
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)
    os.chdir(root)

    if shutil.which("gsutil") is None:
        raise RuntimeError(
            "gsutil not found. In Colab run: !apt-get -qq update && !apt-get -qq install -y google-cloud-sdk"
        )

    run_cmd(["gsutil", "cp", f"{SEN1_BUCKET}/splits/flood_handlabeled/flood_train_data.csv", "."])
    run_cmd(["gsutil", "cp", f"{SEN1_BUCKET}/splits/flood_handlabeled/flood_valid_data.csv", "."])
    run_cmd(["gsutil", "cp", f"{SEN1_BUCKET}/splits/flood_handlabeled/flood_test_data.csv", "."])

    Path("files/S1").mkdir(parents=True, exist_ok=True)
    Path("files/Labels").mkdir(parents=True, exist_ok=True)
    run_cmd(["gsutil", "-m", "rsync", "-r", f"{SEN1_BUCKET}/data/flood_events/HandLabeled/S1Hand", "files/S1"])
    run_cmd(["gsutil", "-m", "rsync", "-r", f"{SEN1_BUCKET}/data/flood_events/HandLabeled/LabelHand", "files/Labels"])

    if include_weak:
        Path("files/S1Weak").mkdir(parents=True, exist_ok=True)
        Path("files/WeakLabels").mkdir(parents=True, exist_ok=True)
        run_cmd(["gsutil", "-m", "rsync", "-r", f"{SEN1_BUCKET}/data/flood_events/WeaklyLabeled/S1Weak", "files/S1Weak"])
        run_cmd(
            [
                "gsutil",
                "-m",
                "rsync",
                "-r",
                f"{SEN1_BUCKET}/data/flood_events/WeaklyLabeled/S1OtsuLabelWeak",
                "files/WeakLabels",
            ]
        )


def _resolve_split_rows(split_csv: Path, s1_root: Path, label_root: Path) -> list[tuple[Path, Path]]:
    rows: list[tuple[Path, Path]] = []
    with split_csv.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 2:
                continue
            s1_name = row[0].strip()
            lbl_name = row[1].strip()

            s1_candidates = [s1_root / s1_name, s1_root / Path(s1_name).name]
            lbl_candidates = [label_root / lbl_name, label_root / Path(lbl_name).name]
            s1 = next((p for p in s1_candidates if p.exists()), None)
            lbl = next((p for p in lbl_candidates if p.exists()), None)
            if s1 is not None and lbl is not None:
                rows.append((s1, lbl))
    return rows


def _resolve_weak_rows(s1_root: Path, label_root: Path, max_samples: int | None = None) -> list[tuple[Path, Path]]:
    rows: list[tuple[Path, Path]] = []
    if not s1_root.exists() or not label_root.exists():
        return rows

    s1_by_name = {p.name: p for p in s1_root.rglob("*.tif")}
    for lbl in label_root.rglob("*.tif"):
        s1 = s1_by_name.get(lbl.name)
        if s1 is not None:
            rows.append((s1, lbl))
            if max_samples is not None and len(rows) >= max_samples:
                break
    return rows


def _build_before_proxy(after_s1: np.ndarray, flood_mask: np.ndarray) -> np.ndarray:
    smooth = gaussian_filter(after_s1, sigma=(0, 2, 2))
    before = after_s1.copy()
    m = flood_mask > 0
    before[:, m] = smooth[:, m]
    return before


def _write_tif_like(src_tif: Path, out_tif: Path, arr_chw: np.ndarray) -> None:
    with rasterio.open(src_tif) as src:
        profile = src.profile.copy()
    profile.update(dtype=rasterio.float32, count=int(arr_chw.shape[0]), compress="lzw")
    out_tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_tif, "w", **profile) as dst:
        dst.write(arr_chw.astype(np.float32))


def build_proxy_pair_csvs(data_root: str, include_weak_train: bool = False, max_weak_samples: int | None = 5000) -> tuple[str, str]:
    root = Path(data_root)
    s1_root = root / "files" / "S1"
    lbl_root = root / "files" / "Labels"
    weak_s1_root = root / "files" / "S1Weak"
    weak_lbl_root = root / "files" / "WeakLabels"
    proxy_root = root / "files" / "BeforeProxy"
    proxy_root.mkdir(parents=True, exist_ok=True)

    train_rows = _resolve_split_rows(root / "flood_train_data.csv", s1_root, lbl_root)
    val_rows = _resolve_split_rows(root / "flood_valid_data.csv", s1_root, lbl_root)

    if include_weak_train:
        weak_rows = _resolve_weak_rows(weak_s1_root, weak_lbl_root, max_samples=max_weak_samples)
        train_rows.extend(weak_rows)
        random.shuffle(train_rows)

    def make_csv(rows: list[tuple[Path, Path]], out_csv: Path) -> str:
        with out_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["before_tif", "after_tif", "label_tif"])
            for s1_path, lbl_path in rows:
                before_path = proxy_root / f"{s1_path.stem}_before_proxy.tif"
                if not before_path.exists():
                    s1 = read_tif(str(s1_path))[:2].astype(np.float32)
                    lbl = process_label(read_tif(str(lbl_path)))
                    proxy = _build_before_proxy(s1, (lbl == 1).astype(np.uint8))
                    _write_tif_like(s1_path, before_path, proxy)
                w.writerow([str(before_path), str(s1_path), str(lbl_path)])
        return str(out_csv)

    train_csv = make_csv(train_rows, root / "train_pairs_proxy.csv")
    val_csv = make_csv(val_rows, root / "val_pairs_proxy.csv")
    return train_csv, val_csv


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_tif(path: str) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read()


def normalize_s1(arr: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(arr.astype(np.float32), nan=-50.0, posinf=1.0, neginf=-50.0)
    arr = np.clip(arr, -50.0, 1.0)
    return (arr + 50.0) / 51.0


def process_label(lbl: np.ndarray) -> np.ndarray:
    if lbl.ndim == 3:
        lbl = lbl[0]
    lbl = lbl.astype(np.int16)
    lbl[lbl == -1] = 255
    return lbl.astype(np.uint8)


class PairChangeDataset(Dataset):
    def __init__(self, csv_path: str, augment: bool = False):
        self.samples: list[tuple[str, str, str]] = []
        self.augment = augment
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            required = {"before_tif", "after_tif", "label_tif"}
            if not required.issubset(set(reader.fieldnames or [])):
                raise ValueError("CSV must have before_tif,after_tif,label_tif")
            for row in reader:
                b, a, y = row["before_tif"].strip(), row["after_tif"].strip(), row["label_tif"].strip()
                if os.path.exists(b) and os.path.exists(a) and os.path.exists(y):
                    self.samples.append((b, a, y))
        if not self.samples:
            raise RuntimeError("No valid samples found")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        before_p, after_p, label_p = self.samples[idx]
        before = normalize_s1(read_tif(before_p)[:2])
        after = normalize_s1(read_tif(after_p)[:2])
        y = process_label(read_tif(label_p))

        xb = torch.from_numpy(before).float()
        xa = torch.from_numpy(after).float()
        yt = torch.from_numpy(y).long()

        if self.augment:
            if random.random() < 0.5:
                xb = torch.flip(xb, dims=[2])
                xa = torch.flip(xa, dims=[2])
                yt = torch.flip(yt, dims=[1])
            if random.random() < 0.5:
                xb = torch.flip(xb, dims=[1])
                xa = torch.flip(xa, dims=[1])
                yt = torch.flip(yt, dims=[0])

        return {"before": xb, "after": xa, "y": yt}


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


def masked_bce_with_logits(logits: torch.Tensor, target: torch.Tensor, ignore_index: int = 255) -> torch.Tensor:
    valid = target != ignore_index
    tgt = (target == 1).float()
    per_px = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
    valid_f = valid.float()
    return (per_px * valid_f).sum() / (valid_f.sum() + 1e-6)


def masked_binary_dice_with_logits(logits: torch.Tensor, target: torch.Tensor, ignore_index: int = 255, eps: float = 1e-6) -> torch.Tensor:
    valid = (target != ignore_index).float()
    probs = torch.sigmoid(logits) * valid
    tgt = (target == 1).float() * valid
    inter = (probs * tgt).sum(dim=(1, 2))
    denom = probs.sum(dim=(1, 2)) + tgt.sum(dim=(1, 2))
    dice = (2 * inter + eps) / (denom + eps)
    return 1 - dice.mean()


def contrastive_loss(distance: torch.Tensor, sim_target: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
    # sim_target: 1 similar, 0 dissimilar
    pos = sim_target * distance.pow(2)
    neg = (1 - sim_target) * torch.clamp(margin - distance, min=0.0).pow(2)
    return (pos + neg).mean()


def compute_stats(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> dict:
    valid = target != 255
    pv = pred[valid]
    tv = target[valid]
    if pv.numel() == 0:
        return {"iou": 0.0, "f1": 0.0}
    p = pv == 1
    t = tv == 1
    inter = float((p & t).sum().item())
    union = float((p | t).sum().item())
    iou = inter / (union + eps)
    y_true = t.cpu().numpy().astype(np.uint8)
    y_pred = p.cpu().numpy().astype(np.uint8)
    _, _, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    return {"iou": float(iou), "f1": float(f1)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["sen1floods11_proxy_pairs", "sen1floods11_full_proxy_pairs", "custom_csv"],
        default="sen1floods11_full_proxy_pairs",
    )
    parser.add_argument("--data-root", default="/content/sen1floods11_full")
    parser.add_argument("--train-csv")
    parser.add_argument("--val-csv")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--output-dir", default="/content/training_output_siamese_csn")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--contrastive-weight", type=float, default=0.2)
    parser.add_argument("--contrastive-margin", type=float, default=1.2)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--early-stop-patience", type=int, default=6)
    parser.add_argument("--threshold-min", type=float, default=0.20)
    parser.add_argument("--threshold-max", type=float, default=0.90)
    parser.add_argument("--threshold-steps", type=int, default=29)
    parser.add_argument("--max-weak-samples", type=int, default=5000)
    parser.add_argument("--auto-install", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    if args.auto_install:
        maybe_install_packages()

    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.dataset in {"sen1floods11_proxy_pairs", "sen1floods11_full_proxy_pairs"}:
        if not args.skip_download:
            download_sen1floods11_assets(
                args.data_root,
                include_weak=(args.dataset == "sen1floods11_full_proxy_pairs"),
            )
        train_csv, val_csv = build_proxy_pair_csvs(
            args.data_root,
            include_weak_train=(args.dataset == "sen1floods11_full_proxy_pairs"),
            max_weak_samples=args.max_weak_samples,
        )
    else:
        if not (args.train_csv and args.val_csv):
            raise ValueError("For custom_csv mode provide --train-csv and --val-csv")
        train_csv, val_csv = args.train_csv, args.val_csv

    train_ds = PairChangeDataset(train_csv, augment=True)
    val_ds = PairChangeDataset(val_csv, augment=False)
    print(f"Dataset ready: train_samples={len(train_ds)}, val_samples={len(val_ds)}")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = SiameseCSN(embedding_dim=128, num_classes=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2, min_lr=1e-6)

    best_iou = -1.0
    best_threshold = 0.5
    patience_left = args.early_stop_patience
    history = []
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / "SiameseCSN_model.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        for batch in tqdm(train_loader, desc=f"train {epoch}", leave=False):
            xb = batch["before"].to(device)
            xa = batch["after"].to(device)
            y = batch["y"].to(device)

            pair = model.forward_pair(xb, xa)
            out_before = pair["out_before"]
            out_after = pair["out_after"]
            dist = pair["distance"]

            before_logit = out_before[:, 1]
            after_logit = out_after[:, 1]
            change_logit = after_logit - before_logit

            bce_loss = masked_bce_with_logits(change_logit, y)
            dice_loss = masked_binary_dice_with_logits(change_logit, y)
            seg_loss = 0.6 * bce_loss + 0.4 * dice_loss

            valid = (y != 255).float()
            change_ratio = ((y == 1).float() * valid).sum(dim=(1, 2)) / (valid.sum(dim=(1, 2)) + 1e-6)
            sim_target = (change_ratio < 0.03).float()
            csn_loss = contrastive_loss(dist, sim_target, margin=args.contrastive_margin)

            loss = seg_loss + args.contrastive_weight * csn_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip_norm)
            opt.step()
            train_losses.append(float(loss.item()))

        model.eval()
        val_probs: list[torch.Tensor] = []
        val_targets: list[torch.Tensor] = []
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"val {epoch}", leave=False):
                xb = batch["before"].to(device)
                xa = batch["after"].to(device)
                y = batch["y"].to(device)
                pair = model.forward_pair(xb, xa)
                cp = torch.sigmoid(pair["out_after"][:, 1] - pair["out_before"][:, 1])
                val_probs.append(cp.detach().cpu())
                val_targets.append(y.detach().cpu())

        thresholds = np.linspace(args.threshold_min, args.threshold_max, num=max(2, args.threshold_steps))
        best_epoch_iou = -1.0
        best_epoch_f1 = 0.0
        best_epoch_t = 0.5
        for t in thresholds:
            val_stats = []
            for cp, y in zip(val_probs, val_targets):
                pred = (cp >= float(t)).long()
                val_stats.append(compute_stats(pred, y))
            mean_iou_t = float(np.mean([s["iou"] for s in val_stats]))
            mean_f1_t = float(np.mean([s["f1"] for s in val_stats]))
            if mean_iou_t > best_epoch_iou:
                best_epoch_iou = mean_iou_t
                best_epoch_f1 = mean_f1_t
                best_epoch_t = float(t)

        scheduler.step(best_epoch_iou)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_iou": best_epoch_iou,
            "val_f1": best_epoch_f1,
            "val_best_threshold": best_epoch_t,
            "lr": float(opt.param_groups[0]["lr"]),
            "patience_left": patience_left,
        }
        history.append(row)
        print(row)

        if best_epoch_iou > best_iou:
            best_iou = best_epoch_iou
            best_threshold = best_epoch_t
            patience_left = args.early_stop_patience
            torch.save({"model_kind": "siamese-csn", "state_dict": model.state_dict()}, ckpt)
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"Early stopping at epoch {epoch}")
                break

    artifacts = {
        "checkpoint_path": str(ckpt),
        "model_kind": "siamese-csn",
        "dataset": args.dataset,
        "train_csv": train_csv,
        "val_csv": val_csv,
        "best_val_iou": best_iou,
        "best_threshold": best_threshold,
        "history": history,
    }
    with open(out_dir / "training_artifacts_siamese_csn.json", "w", encoding="utf-8") as f:
        json.dump(artifacts, f, indent=2)

    print("Saved:", ckpt)


if __name__ == "__main__":
    main()
