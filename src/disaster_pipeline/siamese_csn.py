from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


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
