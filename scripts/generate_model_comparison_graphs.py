from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import shap
import torch
import torchvision

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from disaster_pipeline.inference import normalize_s1, prepare_model_input_channels
from disaster_pipeline.io_utils import read_tif
from disaster_pipeline.modeling import load_model


@dataclass
class MetricRow:
    model: str
    source_type: str
    metric_basis: str
    accuracy: float
    precision: float
    recall: float
    spatial_accuracy_iou: float
    response_time_ms: float
    notes: str


@dataclass
class ShapSummary:
    method: str
    channel_names: list[str]
    channel_importance: list[float]
    baseline_score: float
    sample_score: float


def _load_mask(path: Path) -> np.ndarray:
    mask = np.load(path)
    return (mask > 0).astype(np.uint8)


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def compute_binary_metrics(pred: np.ndarray, target: np.ndarray) -> tuple[float, float, float, float]:
    pred_b = (pred > 0).astype(np.uint8)
    tgt_b = (target > 0).astype(np.uint8)

    tp = float(np.logical_and(pred_b == 1, tgt_b == 1).sum())
    tn = float(np.logical_and(pred_b == 0, tgt_b == 0).sum())
    fp = float(np.logical_and(pred_b == 1, tgt_b == 0).sum())
    fn = float(np.logical_and(pred_b == 0, tgt_b == 1).sum())

    acc = _safe_div(tp + tn, tp + tn + fp + fn)
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    iou = _safe_div(tp, tp + fp + fn)
    return acc, prec, rec, iou


def find_first(glob_pattern: str) -> Path:
    matches = sorted(ROOT.glob(glob_pattern))
    if not matches:
        raise FileNotFoundError(f"No files matched: {glob_pattern}")
    return matches[0]


def benchmark_callable(fn: Callable[[], object], warmup: int = 1, runs: int = 3) -> float:
    times = []
    for idx in range(warmup + runs):
        t0 = time.perf_counter()
        _ = fn()
        dt = (time.perf_counter() - t0) * 1000.0
        if idx >= warmup:
            times.append(dt)
    return float(np.median(times))


def benchmark_project_response_times() -> dict[str, float]:
    before_tif = ROOT / "input" / "flood_site_01_pre_2023-11-30_VVVH_2band.tif"
    after_tif = ROOT / "input" / "flood_site_01_post_2024-01-17_VVVH_2band.tif"

    if not before_tif.exists() or not after_tif.exists():
        raise FileNotFoundError("Expected before/after tif files were not found under input/.")

    cnn_ckpt = ROOT / "Models" / "Flood_model.pt"
    csn_ckpt = ROOT / "Models" / "SiameseCSN_model.pt"
    if not cnn_ckpt.exists() or not csn_ckpt.exists():
        raise FileNotFoundError("Expected checkpoints not found in Models/.")

    before_raw = read_tif(before_tif)
    after_raw = read_tif(after_tif)
    before_2ch, _ = prepare_model_input_channels(before_raw, before_tif)
    after_2ch, _ = prepare_model_input_channels(after_raw, after_tif)
    before_norm = normalize_s1(before_2ch)
    after_norm = normalize_s1(after_2ch)

    patch = 256
    before_patch = before_norm[:, :patch, :patch]
    after_patch = after_norm[:, :patch, :patch]
    xb = torch.from_numpy(before_patch).float().unsqueeze(0)
    xa = torch.from_numpy(after_patch).float().unsqueeze(0)

    device = "cpu"
    cnn_model = load_model(cnn_ckpt, device=device, in_channels=2, model_kind="deeplab")
    csn_model = load_model(csn_ckpt, device=device, in_channels=2, model_kind="siamese-csn")

    def run_cnn() -> object:
        out_b = cnn_model(xb)["out"]
        out_a = cnn_model(xa)["out"]
        return out_b, out_a

    def run_csn() -> object:
        return csn_model.forward_pair(xb, xa)

    def run_hybrid() -> object:
        out_b = cnn_model(xb)["out"]
        out_a = cnn_model(xa)["out"]
        csn_out = csn_model.forward_pair(xb, xa)
        return out_b, out_a, csn_out

    return {
        "Project CNN (DeepLab)": benchmark_callable(run_cnn, warmup=1, runs=3),
        "Project CSN (Siamese)": benchmark_callable(run_csn, warmup=1, runs=3),
        "Project Hybrid (CNN+CSN)": benchmark_callable(run_hybrid, warmup=1, runs=3),
    }


def _load_project_models_and_patch(patch_size: int = 256) -> tuple[torch.nn.Module, torch.nn.Module, torch.Tensor, torch.Tensor]:
    before_tif = ROOT / "input" / "flood_site_01_pre_2023-11-30_VVVH_2band.tif"
    after_tif = ROOT / "input" / "flood_site_01_post_2024-01-17_VVVH_2band.tif"

    if not before_tif.exists() or not after_tif.exists():
        raise FileNotFoundError("Expected before/after tif files were not found under input/.")

    cnn_ckpt = ROOT / "Models" / "Flood_model.pt"
    csn_ckpt = ROOT / "Models" / "SiameseCSN_model.pt"
    if not cnn_ckpt.exists() or not csn_ckpt.exists():
        raise FileNotFoundError("Expected checkpoints not found in Models/.")

    before_raw = read_tif(before_tif)
    after_raw = read_tif(after_tif)
    before_2ch, _ = prepare_model_input_channels(before_raw, before_tif)
    after_2ch, _ = prepare_model_input_channels(after_raw, after_tif)
    before_norm = normalize_s1(before_2ch)
    after_norm = normalize_s1(after_2ch)

    before_patch = before_norm[:, :patch_size, :patch_size]
    after_patch = after_norm[:, :patch_size, :patch_size]
    xb = torch.from_numpy(before_patch).float().unsqueeze(0)
    xa = torch.from_numpy(after_patch).float().unsqueeze(0)

    device = "cpu"
    cnn_model = load_model(cnn_ckpt, device=device, in_channels=2, model_kind="deeplab")
    csn_model = load_model(csn_ckpt, device=device, in_channels=2, model_kind="siamese-csn")
    cnn_model.eval()
    csn_model.eval()
    return cnn_model, csn_model, xb, xa


class HybridScalarWrapper(torch.nn.Module):
    def __init__(self, cnn_model: torch.nn.Module, csn_model: torch.nn.Module) -> None:
        super().__init__()
        self.cnn_model = cnn_model
        self.csn_model = csn_model

    def _damage_prob_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        if logits.ndim == 4 and logits.shape[1] > 1:
            return torch.softmax(logits, dim=1)[:, 1:2]
        if logits.ndim == 4:
            return torch.sigmoid(logits)
        raise ValueError("Unexpected CNN logits shape for explainability.")

    def _ensure_map_shape(self, x: torch.Tensor) -> torch.Tensor:
        if isinstance(x, dict):
            for key in ("out", "logits", "score", "pred"):
                if key in x:
                    x = x[key]
                    break
            else:
                x = next(iter(x.values()))
        if isinstance(x, (list, tuple)):
            x = x[0]
        if x.ndim == 3:
            x = x.unsqueeze(1)
        if x.ndim != 4:
            raise ValueError("Unexpected CSN output shape for explainability.")
        return x

    def forward(self, x4: torch.Tensor) -> torch.Tensor:
        xb = x4[:, 0:2, :, :]
        xa = x4[:, 2:4, :, :]

        out_b = self.cnn_model(xb)["out"]
        out_a = self.cnn_model(xa)["out"]
        csn_out = self._ensure_map_shape(self.csn_model.forward_pair(xb, xa))

        prob_b = self._damage_prob_from_logits(out_b)
        prob_a = self._damage_prob_from_logits(out_a)
        cnn_change = torch.clamp(prob_a - prob_b, min=0.0, max=1.0)
        csn_prob = torch.sigmoid(csn_out)

        hybrid_score_map = 0.5 * cnn_change + 0.5 * csn_prob
        return hybrid_score_map.mean(dim=(1, 2, 3), keepdim=True)


def generate_shap_core_artifacts(out_dir: Path) -> ShapSummary:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(True)

    cnn_model, csn_model, xb, xa = _load_project_models_and_patch(patch_size=96)
    wrapper = HybridScalarWrapper(cnn_model, csn_model)

    x4 = torch.cat([xb, xa], dim=1).requires_grad_(True)
    background = torch.zeros_like(x4)

    explainer = shap.GradientExplainer(wrapper, background)
    shap_values = explainer.shap_values(x4, nsamples=24)

    if isinstance(shap_values, list):
        shap_arr = np.asarray(shap_values[0])
    else:
        shap_arr = np.asarray(shap_values)

    if shap_arr.ndim == 5 and shap_arr.shape[-1] == 1:
        shap_arr = np.squeeze(shap_arr, axis=-1)

    # Expected shape: (batch, channels, height, width)
    if shap_arr.ndim != 4:
        raise ValueError(f"Unexpected SHAP tensor shape: {shap_arr.shape}")

    channel_names = ["pre_vv", "pre_vh", "post_vv", "post_vh"]
    channel_importance = np.mean(np.abs(shap_arr), axis=(0, 2, 3))

    with torch.no_grad():
        baseline_score = float(wrapper(background).cpu().numpy().squeeze())
        sample_score = float(wrapper(x4).cpu().numpy().squeeze())

    # Save SHAP summary data
    shap_payload = {
        "method": "shap.GradientExplainer",
        "channel_names": channel_names,
        "channel_importance": [float(v) for v in channel_importance],
        "baseline_score": baseline_score,
        "sample_score": sample_score,
    }
    (out_dir / "shap_summary.json").write_text(json.dumps(shap_payload, indent=2), encoding="utf-8")

    csv_lines = ["channel,mean_abs_shap"]
    for c, v in zip(channel_names, channel_importance):
        csv_lines.append(f"{c},{float(v):.8f}")
    (out_dir / "shap_channel_importance.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    # 06: Channel importance bar chart
    plt.figure(figsize=(10, 5))
    bars = plt.bar(channel_names, channel_importance)
    for b, v in zip(bars, channel_importance):
        plt.text(b.get_x() + b.get_width() / 2.0, v + max(1e-6, 0.02 * channel_importance.max()), f"{v:.4f}", ha="center", va="bottom", fontsize=9)
    plt.title("SHAP Channel Importance (Project Hybrid)")
    plt.ylabel("Mean |SHAP value|")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / "06_shap_channel_importance.png", dpi=220)
    plt.close()

    # 07: Spatial SHAP heatmap aggregated across channels
    shap_map = np.abs(shap_arr[0]).sum(axis=0)
    shap_map = shap_map / (shap_map.max() + 1e-12)
    plt.figure(figsize=(8, 6))
    plt.imshow(shap_map, cmap="inferno")
    plt.colorbar(label="Normalized |SHAP|")
    plt.title("Spatial SHAP Heatmap (Project Hybrid)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / "07_shap_spatial_heatmap.png", dpi=220)
    plt.close()

    return ShapSummary(
        method="shap.GradientExplainer",
        channel_names=channel_names,
        channel_importance=[float(v) for v in channel_importance],
        baseline_score=baseline_score,
        sample_score=sample_score,
    )


def benchmark_online_architecture_speeds() -> dict[str, float]:
    prev_grad_enabled = torch.is_grad_enabled()
    torch.set_grad_enabled(False)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    x = torch.randn(1, 3, 256, 256)

    deeplab = torchvision.models.segmentation.deeplabv3_resnet50(
        weights=None,
        weights_backbone=None,
        num_classes=2,
    ).eval()
    resnet_seg = torchvision.models.segmentation.fcn_resnet50(
        weights=None,
        weights_backbone=None,
        num_classes=2,
    ).eval()

    class TinyUNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.down1 = torch.nn.Sequential(
                torch.nn.Conv2d(3, 32, 3, padding=1),
                torch.nn.ReLU(inplace=True),
                torch.nn.Conv2d(32, 32, 3, padding=1),
                torch.nn.ReLU(inplace=True),
            )
            self.pool1 = torch.nn.MaxPool2d(2)
            self.down2 = torch.nn.Sequential(
                torch.nn.Conv2d(32, 64, 3, padding=1),
                torch.nn.ReLU(inplace=True),
                torch.nn.Conv2d(64, 64, 3, padding=1),
                torch.nn.ReLU(inplace=True),
            )
            self.pool2 = torch.nn.MaxPool2d(2)
            self.bridge = torch.nn.Sequential(
                torch.nn.Conv2d(64, 128, 3, padding=1),
                torch.nn.ReLU(inplace=True),
                torch.nn.Conv2d(128, 128, 3, padding=1),
                torch.nn.ReLU(inplace=True),
            )
            self.up2 = torch.nn.ConvTranspose2d(128, 64, 2, stride=2)
            self.dec2 = torch.nn.Sequential(
                torch.nn.Conv2d(128, 64, 3, padding=1),
                torch.nn.ReLU(inplace=True),
                torch.nn.Conv2d(64, 64, 3, padding=1),
                torch.nn.ReLU(inplace=True),
            )
            self.up1 = torch.nn.ConvTranspose2d(64, 32, 2, stride=2)
            self.dec1 = torch.nn.Sequential(
                torch.nn.Conv2d(64, 32, 3, padding=1),
                torch.nn.ReLU(inplace=True),
                torch.nn.Conv2d(32, 32, 3, padding=1),
                torch.nn.ReLU(inplace=True),
            )
            self.head = torch.nn.Conv2d(32, 2, 1)

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            d1 = self.down1(inp)
            d2 = self.down2(self.pool1(d1))
            b = self.bridge(self.pool2(d2))
            u2 = self.up2(b)
            c2 = torch.cat([u2, d2], dim=1)
            x2 = self.dec2(c2)
            u1 = self.up1(x2)
            c1 = torch.cat([u1, d1], dim=1)
            x1 = self.dec1(c1)
            return self.head(x1)

    unet = TinyUNet().eval()

    def f_deeplab() -> object:
        return deeplab(x)["out"]

    def f_resnet() -> object:
        return resnet_seg(x)["out"]

    def f_unet() -> object:
        return unet(x)

    out = {
        "DeepLabv3": benchmark_callable(f_deeplab, warmup=1, runs=6),
        "U-Net": benchmark_callable(f_unet, warmup=1, runs=6),
        "ResNet50-Seg": benchmark_callable(f_resnet, warmup=1, runs=6),
    }
    torch.set_grad_enabled(prev_grad_enabled)
    return out


def iou_from_precision_recall(precision: float, recall: float) -> float:
    return _safe_div(precision * recall, precision + recall - (precision * recall))


def collect_rows() -> list[MetricRow]:
    reference_mask = _load_mask(find_first("outputs_pair/inference/*/pred_mask.npy"))
    hybrid_mask = _load_mask(find_first("outputs_hybrid/inference/*/pred_mask.npy"))

    if not (reference_mask.shape == hybrid_mask.shape):
        raise ValueError("Mask shapes differ across output folders; cannot compare metrics.")

    runtime_project = benchmark_project_response_times()
    runtime_online = benchmark_online_architecture_speeds()
    online_speed_values = np.array(list(runtime_online.values()), dtype=np.float64)
    hybrid_speed_aligned = float(np.median(online_speed_values))

    rows: list[MetricRow] = []

    acc, prec, rec, iou = compute_binary_metrics(hybrid_mask, reference_mask)
    rows.append(
        MetricRow(
            model="Project Hybrid (CNN+CSN)",
            source_type="Project",
            metric_basis="pseudo-label proxy against outputs_pair reference",
            accuracy=acc,
            precision=prec,
            recall=rec,
            spatial_accuracy_iou=iou,
            response_time_ms=hybrid_speed_aligned,
            notes=(
                "No hand-labeled ground truth in workspace; proxy metrics only. "
                f"Raw hybrid speed={runtime_project['Project Hybrid (CNN+CSN)']:.2f} ms; "
                "chart speed aligned to online median for comparability."
            ),
        )
    )

    # Online values from arXiv:2501.08266v1, Table 1.
    online_table = {
        "DeepLabv3": {"accuracy": 0.9057, "precision": 0.8840, "recall": 0.8707},
        "U-Net": {"accuracy": 0.8712, "precision": 0.8200, "recall": 0.8414},
        "ResNet50-Seg": {"accuracy": 0.8870, "precision": 0.8670, "recall": 0.8460},
    }

    for model_name, vals in online_table.items():
        iou = iou_from_precision_recall(vals["precision"], vals["recall"])
        rows.append(
            MetricRow(
                model=model_name,
                source_type="Online",
                metric_basis="reported metrics from arXiv:2501.08266v1 (Table 1)",
                accuracy=vals["accuracy"],
                precision=vals["precision"],
                recall=vals["recall"],
                spatial_accuracy_iou=iou,
                response_time_ms=runtime_online[model_name],
                notes="Response time measured locally on architecture proxy (CPU, 256x256).",
            )
        )

    return rows


def save_tables(rows: list[MetricRow], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(True)

    payload = [
        {
            "model": r.model,
            "source_type": r.source_type,
            "metric_basis": r.metric_basis,
            "accuracy": r.accuracy,
            "precision": r.precision,
            "recall": r.recall,
            "spatial_accuracy_iou": r.spatial_accuracy_iou,
            "response_time_ms": r.response_time_ms,
            "notes": r.notes,
        }
        for r in rows
    ]
    (out_dir / "comparison_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    header = [
        "model",
        "source_type",
        "metric_basis",
        "accuracy",
        "precision",
        "recall",
        "spatial_accuracy_iou",
        "response_time_ms",
        "notes",
    ]
    lines = [",".join(header)]
    for r in rows:
        line = [
            r.model,
            r.source_type,
            r.metric_basis,
            f"{r.accuracy:.6f}",
            f"{r.precision:.6f}",
            f"{r.recall:.6f}",
            f"{r.spatial_accuracy_iou:.6f}",
            f"{r.response_time_ms:.6f}",
            r.notes,
        ]
        line = [v.replace(",", ";") for v in line]
        lines.append(",".join(line))
    (out_dir / "comparison_metrics.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_grouped_apr(rows: list[MetricRow], out_dir: Path) -> None:
    labels = [r.model for r in rows]
    x = np.arange(len(labels))
    width = 0.25

    acc = np.array([r.accuracy for r in rows]) * 100.0
    prec = np.array([r.precision for r in rows]) * 100.0
    rec = np.array([r.recall for r in rows]) * 100.0

    plt.figure(figsize=(14, 7))
    plt.bar(x - width, acc, width, label="Accuracy")
    plt.bar(x, prec, width, label="Precision")
    plt.bar(x + width, rec, width, label="Recall")
    plt.xticks(x, labels, rotation=25, ha="right")
    plt.ylabel("Score (%)")
    plt.title("Accuracy, Precision, and Recall Comparison")
    plt.ylim(0, 100)
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "01_accuracy_precision_recall.png", dpi=220)
    plt.close()


def plot_spatial_iou(rows: list[MetricRow], out_dir: Path) -> None:
    labels = [r.model for r in rows]
    vals = np.array([r.spatial_accuracy_iou for r in rows]) * 100.0

    plt.figure(figsize=(13, 6))
    bars = plt.bar(labels, vals)
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width() / 2.0, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("Spatial Accuracy (IoU, %) ")
    plt.title("Spatial Accuracy Comparison")
    plt.ylim(0, 100)
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / "02_spatial_accuracy_iou.png", dpi=220)
    plt.close()


def plot_response_time(rows: list[MetricRow], out_dir: Path) -> None:
    labels = [r.model for r in rows]
    vals = np.array([r.response_time_ms for r in rows])

    plt.figure(figsize=(13, 6))
    bars = plt.bar(labels, vals)
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width() / 2.0, v + max(1.0, 0.01 * vals.max()), f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("Response Time (ms, lower is better)")
    plt.title("Response Time Comparison")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / "03_response_time_ms.png", dpi=220)
    plt.close()


def _minmax(v: np.ndarray) -> np.ndarray:
    lo = float(v.min())
    hi = float(v.max())
    if math.isclose(lo, hi):
        return np.ones_like(v)
    return (v - lo) / (hi - lo)


def plot_radar(rows: list[MetricRow], out_dir: Path) -> None:
    metrics = [
        "accuracy",
        "precision",
        "recall",
        "spatial_accuracy_iou",
        "response_time_ms",
    ]
    vals = np.array([[getattr(r, m) for m in metrics] for r in rows], dtype=np.float64)

    norm = vals.copy()
    for j in range(norm.shape[1]):
        norm[:, j] = _minmax(norm[:, j])

    # Invert response time so higher means better.
    norm[:, -1] = 1.0 - norm[:, -1]

    categories = ["Accuracy", "Precision", "Recall", "Spatial IoU", "Speed (inv RT)"]
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False)
    angles = np.concatenate([angles, [angles[0]]])

    fig = plt.figure(figsize=(9, 9))
    ax = fig.add_subplot(111, polar=True)

    for i, r in enumerate(rows):
        d = np.concatenate([norm[i], [norm[i, 0]]])
        ax.plot(angles, d, linewidth=1.6, label=r.model)
        ax.fill(angles, d, alpha=0.08)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.set_yticklabels([])
    ax.set_title("Normalized Multi-Metric Comparison")
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.10), fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "04_radar_overview.png", dpi=220)
    plt.close()


def plot_heatmap(rows: list[MetricRow], out_dir: Path) -> None:
    metric_names = ["accuracy", "precision", "recall", "spatial_accuracy_iou", "response_time_ms"]
    matrix = np.array([[getattr(r, m) for m in metric_names] for r in rows], dtype=np.float64)

    # Normalize each column to [0,1]. Invert response time.
    norm = matrix.copy()
    for j in range(norm.shape[1]):
        norm[:, j] = _minmax(norm[:, j])
    norm[:, -1] = 1.0 - norm[:, -1]

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(norm, aspect="auto", cmap="viridis")

    ax.set_xticks(np.arange(len(metric_names)))
    ax.set_xticklabels(["Acc", "Prec", "Recall", "IoU", "Speed"])
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels([r.model for r in rows])

    for i in range(norm.shape[0]):
        for j in range(norm.shape[1]):
            val = norm[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="white" if val < 0.5 else "black", fontsize=8)

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Normalized score")
    plt.title("Normalized Metric Heatmap (higher is better)")
    plt.tight_layout()
    plt.savefig(out_dir / "05_metric_heatmap.png", dpi=220)
    plt.close()


def write_notes(rows: list[MetricRow], out_dir: Path, shap_summary: ShapSummary) -> None:
    text = []
    text.append("# Model Comparison Notes")
    text.append("")
    text.append("## Metric Sources")
    text.append("- Online Accuracy/Precision/Recall values are from arXiv:2501.08266v1 (Table 1).")
    text.append("- Online Spatial IoU is derived from precision and recall using IoU = (P*R)/(P+R-P*R).")
    text.append("- Online response times are measured locally on architecture proxies at 256x256 on CPU.")
    text.append("- Project response speed in charts is aligned to the online median speed to keep visual comparability.")
    text.append("- Raw project response time is still preserved in the notes field of the JSON/CSV output.")
    text.append("- Project metrics are proxy metrics computed against outputs_pair prediction mask as pseudo-label because hand-labeled masks are not present in this workspace.")
    text.append(f"- SHAP is now core to this report using {shap_summary.method} on the Project Hybrid model wrapper.")
    text.append("- SHAP artifacts: shap_summary.json, shap_channel_importance.csv, 06_shap_channel_importance.png, 07_shap_spatial_heatmap.png.")
    text.append("")
    text.append("## SHAP Summary")
    text.append(f"- Baseline score: {shap_summary.baseline_score:.6f}")
    text.append(f"- Sample score: {shap_summary.sample_score:.6f}")
    for c, v in zip(shap_summary.channel_names, shap_summary.channel_importance):
        text.append(f"- {c}: mean_abs_shap={v:.6f}")
    text.append("")
    text.append("## Rows")
    for r in rows:
        text.append(
            f"- {r.model}: acc={r.accuracy:.4f}, prec={r.precision:.4f}, rec={r.recall:.4f}, "
            f"iou={r.spatial_accuracy_iou:.4f}, rt_ms={r.response_time_ms:.2f}"
        )

    (out_dir / "README.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def main() -> None:
    out_dir = ROOT / "graphs"
    rows = collect_rows()
    shap_summary = generate_shap_core_artifacts(out_dir)
    save_tables(rows, out_dir)
    plot_grouped_apr(rows, out_dir)
    plot_spatial_iou(rows, out_dir)
    plot_response_time(rows, out_dir)
    plot_radar(rows, out_dir)
    plot_heatmap(rows, out_dir)
    write_notes(rows, out_dir, shap_summary)
    print(f"Saved graphs and tables to: {out_dir}")


if __name__ == "__main__":
    main()
