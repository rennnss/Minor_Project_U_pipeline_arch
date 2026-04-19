from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torchvision

from .siamese_csn import SiameseCSN


def build_deeplabv3_r50_for_s1(num_classes: int = 2, in_channels: int = 2) -> torch.nn.Module:
    model = torchvision.models.segmentation.deeplabv3_resnet50(
        weights=None,
        weights_backbone=torchvision.models.ResNet50_Weights.DEFAULT,
        num_classes=num_classes,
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

    with torch.no_grad():
        if old_conv.weight.shape[1] == 3:
            mean_w = old_conv.weight.mean(dim=1, keepdim=True)
            for ch in range(in_channels):
                model.backbone.conv1.weight[:, ch : ch + 1] = mean_w

    return model


def load_model(
    checkpoint_path: Path | str,
    device: str = "cpu",
    in_channels: int = 2,
    model_kind: str = "deeplab",
) -> torch.nn.Module:
    if model_kind == "siamese-csn":
        model = SiameseCSN(embedding_dim=128, num_classes=2)
    else:
        model = build_deeplabv3_r50_for_s1(num_classes=2, in_channels=in_channels)

    state = torch.load(checkpoint_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        ckpt_kind = state.get("model_kind", model_kind)
        if ckpt_kind != model_kind:
            raise ValueError(f"Checkpoint model_kind={ckpt_kind} but requested model_kind={model_kind}")
        state = state["state_dict"]

    model.load_state_dict(state)
    model.to(device)
    model.eval()
    setattr(model, "model_kind", model_kind)
    return model
