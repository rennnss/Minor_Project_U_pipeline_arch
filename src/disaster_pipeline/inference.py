from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from .dii import build_state_feature_vector, compute_dii, compute_dii_from_feature_vectors
from .io_utils import ensure_dir, list_tif_files, read_tif, write_json


def _get_model_input_channels(model: torch.nn.Module) -> int:
    conv1 = getattr(getattr(model, "backbone", None), "conv1", None)
    if conv1 is None:
        return 2
    return int(getattr(conv1, "in_channels", 2))


def prepare_model_input_channels(arr: np.ndarray, tif_path: Path) -> tuple[np.ndarray, dict]:
    if arr.ndim != 3:
        raise ValueError(
            f"Expected GeoTIFF shape [C,H,W] for {tif_path}, got shape {arr.shape}. "
            "Provide a multi-band raster with Sentinel-1 VV/VH channels."
        )

    band_count = int(arr.shape[0])
    info = {
        "original_band_count": band_count,
        "used_band_indices_1_based": [1, 2],
    }

    if band_count == 2:
        two_band = arr
    elif band_count > 2:
        # Some files include extra channels (e.g., incidence angle or RGB-like exports).
        # Model is trained on 2-channel VV/VH, so we keep the first two bands.
        two_band = arr[:2]
    else:
        raise ValueError(
            f"GeoTIFF {tif_path} has {band_count} band(s), but model requires 2 channels (VV,VH). "
            "Export Sentinel-1 VV+VH data or provide a 2-band GeoTIFF."
        )

    b0 = two_band[0].astype(np.float32)
    b1 = two_band[1].astype(np.float32)
    identical_ratio = float(np.mean(np.isclose(b0, b1, rtol=0.0, atol=1e-6)))
    info["vv_vh_identical_ratio"] = identical_ratio

    if identical_ratio > 0.999:
        raise ValueError(
            f"Input {tif_path} appears invalid for VV/VH inference: first two bands are nearly identical "
            f"(ratio={identical_ratio:.5f}). This usually means an RGB/visual export, not raw Sentinel-1 VV+VH bands."
        )

    vmax = float(np.nanmax(two_band))
    vmin = float(np.nanmin(two_band))
    info["selected_band_min"] = vmin
    info["selected_band_max"] = vmax

    # Expected training range is approximately [-50, 1] dB before normalization.
    # Values like [0..65535] indicate display-scaled exports that are incompatible with this model.
    if vmax > 1000.0:
        raise ValueError(
            f"Input {tif_path} uses high-range values [{vmin:.3f}, {vmax:.3f}] incompatible with model training. "
            "Model expects Sentinel-1 VV/VH backscatter in dB-like range (~[-50, 1]). "
            "Please export raw VV and VH bands (not 8/16-bit styled visualization)."
        )

    return two_band, info


def normalize_s1(arr: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(arr.astype(np.float32), nan=-50.0, posinf=1.0, neginf=-50.0)
    arr = np.clip(arr, -50.0, 1.0)
    arr = (arr + 50.0) / 51.0
    return arr


def s1_to_rgb(s1_2hw: np.ndarray) -> np.ndarray:
    vv = s1_2hw[0]
    vh = s1_2hw[1]
    b = 0.5 * (vv + vh)
    rgb = np.stack([vv, vh, b], axis=-1)
    return np.clip(rgb, 0.0, 1.0)


def overlay_mask(base_rgb: np.ndarray, mask: np.ndarray, color=(0.55, 0.0, 0.0), alpha: float = 0.5) -> np.ndarray:
    color_arr = np.array(color, dtype=np.float32)
    mask = (mask > 0).astype(np.float32)
    mask3 = np.repeat(mask[..., None], 3, axis=2)
    out = base_rgb * (1 - alpha * mask3) + color_arr * (alpha * mask3)
    return np.clip(out, 0.0, 1.0)


def run_scene_inference(model: torch.nn.Module, tif_path: Path, threshold: float, device: str) -> dict:
    prob_map, after_rgb, channel_info = infer_prob_map_for_tif(model, tif_path, device)

    pred_mask = (prob_map >= threshold).astype(np.uint8)
    dii_result = compute_dii(prob_map, pred_mask)

    return {
        "scene_id": tif_path.stem,
        "input_path": str(tif_path),
        "threshold": float(threshold),
        "channel_info": channel_info,
        "affected_area_ratio": float(pred_mask.mean()),
        "dii": dii_result,
        "prob_map": prob_map,
        "pred_mask": pred_mask,
        "after_rgb": after_rgb,
    }


def infer_prob_map_for_tif(model: torch.nn.Module, tif_path: Path, device: str) -> tuple[np.ndarray, np.ndarray, dict]:
    raw = read_tif(tif_path)
    raw_2ch, channel_info = prepare_model_input_channels(raw, tif_path)
    s1 = normalize_s1(raw_2ch)
    x = torch.from_numpy(s1).float().unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)["out"]
        prob_map = torch.softmax(logits, dim=1)[0, 1].cpu().numpy()

    return prob_map, s1_to_rgb(s1), channel_info


def run_before_after_pair_inference(
    model: torch.nn.Module,
    before_tif_path: Path,
    after_tif_path: Path,
    threshold: float,
    change_threshold: float,
    device: str,
) -> dict:
    model_in_channels = _get_model_input_channels(model)
    model_kind = str(getattr(model, "model_kind", "deeplab"))

    if model_kind == "siamese-csn":
        before_raw = read_tif(before_tif_path)
        after_raw = read_tif(after_tif_path)
        before_2ch, before_channel_info = prepare_model_input_channels(before_raw, before_tif_path)
        after_2ch, after_channel_info = prepare_model_input_channels(after_raw, after_tif_path)

        if before_2ch.shape[1:] != after_2ch.shape[1:]:
            raise ValueError(
                f"Before/after spatial mismatch: {before_tif_path} has {before_2ch.shape[1:]} and "
                f"{after_tif_path} has {after_2ch.shape[1:]}. Reproject/clip to identical grid first."
            )

        before_norm = normalize_s1(before_2ch)
        after_norm = normalize_s1(after_2ch)
        xb = torch.from_numpy(before_norm).float().unsqueeze(0).to(device)
        xa = torch.from_numpy(after_norm).float().unsqueeze(0).to(device)

        with torch.no_grad():
            pair_out = model.forward_pair(xb, xa)
            before_logits = pair_out["out_before"]
            after_logits = pair_out["out_after"]
            csn_distance = float(pair_out["distance"].mean().item())

        before_prob = torch.softmax(before_logits, dim=1)[0, 1].cpu().numpy()
        after_prob = torch.softmax(after_logits, dim=1)[0, 1].cpu().numpy()
        change_prob = np.clip(after_prob - before_prob, 0.0, 1.0)
        change_mask = (change_prob >= change_threshold).astype(np.uint8)
        before_mask = (before_prob >= threshold).astype(np.uint8)
        after_mask = (after_prob >= threshold).astype(np.uint8)

        pre_features = build_state_feature_vector(before_prob, before_mask)
        post_features = build_state_feature_vector(after_prob, after_mask)
        dii_result = compute_dii_from_feature_vectors(pre_features, post_features, n_groups=1)
        mode = "siamese-csn"
        before_rgb = s1_to_rgb(before_norm)
        after_rgb = s1_to_rgb(after_norm)
    elif model_in_channels == 4:
        before_raw = read_tif(before_tif_path)
        after_raw = read_tif(after_tif_path)
        before_2ch, before_channel_info = prepare_model_input_channels(before_raw, before_tif_path)
        after_2ch, after_channel_info = prepare_model_input_channels(after_raw, after_tif_path)

        if before_2ch.shape[1:] != after_2ch.shape[1:]:
            raise ValueError(
                f"Before/after spatial mismatch: {before_tif_path} has {before_2ch.shape[1:]} and "
                f"{after_tif_path} has {after_2ch.shape[1:]}. Reproject/clip to identical grid first."
            )

        before_norm = normalize_s1(before_2ch)
        after_norm = normalize_s1(after_2ch)
        x4 = np.concatenate([before_norm, after_norm], axis=0)
        x = torch.from_numpy(x4).float().unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(x)["out"]
            change_prob = torch.softmax(logits, dim=1)[0, 1].cpu().numpy()

        change_mask = (change_prob >= change_threshold).astype(np.uint8)
        before_prob = np.zeros_like(change_prob, dtype=np.float32)
        after_prob = np.zeros_like(change_prob, dtype=np.float32)
        csn_distance = 0.0
        before_mask = np.zeros_like(change_mask, dtype=np.uint8)
        after_mask = np.zeros_like(change_mask, dtype=np.uint8)
        mode = "direct_4ch"
        before_rgb = s1_to_rgb(before_norm)
        after_rgb = s1_to_rgb(after_norm)
        dii_result = compute_dii(change_prob, change_mask)
    else:
        before_prob, before_rgb, before_channel_info = infer_prob_map_for_tif(model, before_tif_path, device)
        after_prob, after_rgb, after_channel_info = infer_prob_map_for_tif(model, after_tif_path, device)

        # Positive flood change signal: where post-event flood probability increases over pre-event state.
        change_prob = np.clip(after_prob - before_prob, 0.0, 1.0)
        change_mask = (change_prob >= change_threshold).astype(np.uint8)

        # Also keep raw post flood mask for transparency.
        after_mask = (after_prob >= threshold).astype(np.uint8)
        before_mask = (before_prob >= threshold).astype(np.uint8)
        csn_distance = float(np.mean(np.abs(after_prob - before_prob)))
        mode = "delta_2pass"
        pre_features = build_state_feature_vector(before_prob, before_mask)
        post_features = build_state_feature_vector(after_prob, after_mask)
        dii_result = compute_dii_from_feature_vectors(pre_features, post_features, n_groups=1)

    if "dii" not in dii_result:
        dii_result = compute_dii(change_prob, change_mask)

    scene_id = f"{before_tif_path.stem}__TO__{after_tif_path.stem}"
    return {
        "scene_id": scene_id,
        "before_input_path": str(before_tif_path),
        "after_input_path": str(after_tif_path),
        "threshold": float(threshold),
        "change_threshold": float(change_threshold),
        "pair_inference_mode": mode,
        "csn_similarity_distance": csn_distance,
        "model_in_channels": model_in_channels,
        "before_channel_info": before_channel_info,
        "after_channel_info": after_channel_info,
        "affected_area_ratio": float(change_mask.mean()),
        "dii": dii_result,
        "before_prob_map": before_prob,
        "after_prob_map": after_prob,
        "change_prob_map": change_prob,
        "before_mask": before_mask,
        "after_mask": after_mask,
        "pred_mask": change_mask,
        "before_rgb": before_rgb,
        "after_rgb": after_rgb,
    }


def save_pair_scene_artifacts(scene_result: dict, output_dir: Path) -> dict:
    scene_id = scene_result["scene_id"]
    scene_dir = ensure_dir(output_dir / scene_id)

    before_prob_path = scene_dir / "before_flood_prob_map.npy"
    after_prob_path = scene_dir / "after_flood_prob_map.npy"
    change_prob_path = scene_dir / "flood_change_prob_map.npy"
    mask_path = scene_dir / "pred_mask.npy"
    overlay_path = scene_dir / "overlay.png"
    before_rgb_path = scene_dir / "before_rgb.png"
    after_rgb_path = scene_dir / "after_rgb.png"

    np.save(before_prob_path, scene_result["before_prob_map"])
    np.save(after_prob_path, scene_result["after_prob_map"])
    np.save(change_prob_path, scene_result["change_prob_map"])
    np.save(mask_path, scene_result["pred_mask"])

    overlay = overlay_mask(scene_result["after_rgb"], scene_result["pred_mask"])

    plt.figure(figsize=(7, 7))
    plt.imshow(overlay)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(overlay_path, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close()

    plt.figure(figsize=(7, 7))
    plt.imshow(scene_result["before_rgb"])
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(before_rgb_path, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close()

    plt.figure(figsize=(7, 7))
    plt.imshow(scene_result["after_rgb"])
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(after_rgb_path, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close()

    metadata = {
        "scene_id": scene_id,
        "before_input_path": scene_result["before_input_path"],
        "after_input_path": scene_result["after_input_path"],
        "threshold": scene_result["threshold"],
        "change_threshold": scene_result["change_threshold"],
        "pair_inference_mode": scene_result["pair_inference_mode"],
        "csn_similarity_distance": scene_result["csn_similarity_distance"],
        "before_channel_info": scene_result["before_channel_info"],
        "after_channel_info": scene_result["after_channel_info"],
        "affected_area_ratio": scene_result["affected_area_ratio"],
        "dii": scene_result["dii"],
        "artifact_paths": {
            "before_prob_map": str(before_prob_path),
            "after_prob_map": str(after_prob_path),
            "change_prob_map": str(change_prob_path),
            "pred_mask": str(mask_path),
            "overlay": str(overlay_path),
            "before_rgb": str(before_rgb_path),
            "after_rgb": str(after_rgb_path),
        },
    }
    write_json(scene_dir / "scene_result.json", metadata)
    return metadata


def infer_before_after_pair(
    model: torch.nn.Module,
    before_tif_path: Path | str,
    after_tif_path: Path | str,
    output_dir: Path | str,
    threshold: float,
    change_threshold: float,
    device: str,
) -> dict:
    output_dir = ensure_dir(output_dir)
    before_tif_path = Path(before_tif_path)
    after_tif_path = Path(after_tif_path)

    scene_result = run_before_after_pair_inference(
        model=model,
        before_tif_path=before_tif_path,
        after_tif_path=after_tif_path,
        threshold=threshold,
        change_threshold=change_threshold,
        device=device,
    )
    summary = save_pair_scene_artifacts(scene_result, output_dir)

    aggregate = {
        "num_scenes": 1,
        "mean_affected_area_ratio": float(summary["affected_area_ratio"]),
        "mean_dii": float(summary["dii"]["dii"]),
        "max_dii": float(summary["dii"]["dii"]),
        "min_dii": float(summary["dii"]["dii"]),
    }
    result = {
        "aggregate": aggregate,
        "scenes": [summary],
    }
    write_json(output_dir / "inference_results.json", result)
    return result


def run_hybrid_before_after_pair_inference(
    cnn_model: torch.nn.Module,
    csn_model: torch.nn.Module,
    before_tif_path: Path,
    after_tif_path: Path,
    threshold: float,
    change_threshold: float,
    device: str,
    cnn_weight: float = 0.6,
    distance_scale: float = 0.3,
) -> dict:
    cnn_scene = run_before_after_pair_inference(
        model=cnn_model,
        before_tif_path=before_tif_path,
        after_tif_path=after_tif_path,
        threshold=threshold,
        change_threshold=change_threshold,
        device=device,
    )
    csn_scene = run_before_after_pair_inference(
        model=csn_model,
        before_tif_path=before_tif_path,
        after_tif_path=after_tif_path,
        threshold=threshold,
        change_threshold=change_threshold,
        device=device,
    )

    cnn_change = cnn_scene["change_prob_map"].astype(np.float32)
    csn_change = csn_scene["change_prob_map"].astype(np.float32)
    if cnn_change.shape != csn_change.shape:
        raise ValueError(f"CNN and CSN output shape mismatch: {cnn_change.shape} vs {csn_change.shape}")

    csn_distance = float(csn_scene.get("csn_similarity_distance", 0.0))
    csn_confidence = float(np.clip(csn_distance / max(distance_scale, 1e-6), 0.0, 1.0))

    cnn_weight = float(np.clip(cnn_weight, 0.0, 1.0))
    base_csn_weight = 1.0 - cnn_weight
    effective_csn_weight = base_csn_weight * csn_confidence
    effective_cnn_weight = 1.0 - effective_csn_weight

    fused_change_prob = np.clip(
        effective_cnn_weight * cnn_change + effective_csn_weight * csn_change,
        0.0,
        1.0,
    )
    fused_change_mask = (fused_change_prob >= change_threshold).astype(np.uint8)

    before_prob = np.clip(
        effective_cnn_weight * cnn_scene["before_prob_map"].astype(np.float32)
        + effective_csn_weight * csn_scene["before_prob_map"].astype(np.float32),
        0.0,
        1.0,
    )
    after_prob = np.clip(
        effective_cnn_weight * cnn_scene["after_prob_map"].astype(np.float32)
        + effective_csn_weight * csn_scene["after_prob_map"].astype(np.float32),
        0.0,
        1.0,
    )
    before_mask = (before_prob >= threshold).astype(np.uint8)
    after_mask = (after_prob >= threshold).astype(np.uint8)

    pre_features = build_state_feature_vector(before_prob, before_mask)
    post_features = build_state_feature_vector(after_prob, after_mask)
    dii_result = compute_dii_from_feature_vectors(pre_features, post_features, n_groups=1)

    return {
        "scene_id": f"{before_tif_path.stem}__TO__{after_tif_path.stem}",
        "before_input_path": str(before_tif_path),
        "after_input_path": str(after_tif_path),
        "threshold": float(threshold),
        "change_threshold": float(change_threshold),
        "pair_inference_mode": "hybrid_cnn_csn",
        "model_in_channels": int(cnn_scene.get("model_in_channels", 2)),
        "before_channel_info": cnn_scene["before_channel_info"],
        "after_channel_info": cnn_scene["after_channel_info"],
        "affected_area_ratio": float(fused_change_mask.mean()),
        "dii": dii_result,
        "before_prob_map": before_prob,
        "after_prob_map": after_prob,
        "change_prob_map": fused_change_prob,
        "before_mask": before_mask,
        "after_mask": after_mask,
        "pred_mask": fused_change_mask,
        "before_rgb": cnn_scene["before_rgb"],
        "after_rgb": cnn_scene["after_rgb"],
        "hybrid": {
            "cnn_weight_input": cnn_weight,
            "distance_scale": float(distance_scale),
            "csn_similarity_distance": csn_distance,
            "csn_confidence": csn_confidence,
            "effective_cnn_weight": float(effective_cnn_weight),
            "effective_csn_weight": float(effective_csn_weight),
            "cnn_pair_mode": str(cnn_scene.get("pair_inference_mode", "unknown")),
            "csn_pair_mode": str(csn_scene.get("pair_inference_mode", "unknown")),
            "cnn_dii": cnn_scene["dii"],
            "csn_dii": csn_scene["dii"],
        },
    }


def save_hybrid_pair_scene_artifacts(scene_result: dict, output_dir: Path) -> dict:
    scene_id = scene_result["scene_id"]
    scene_dir = ensure_dir(output_dir / scene_id)

    before_prob_path = scene_dir / "before_flood_prob_map.npy"
    after_prob_path = scene_dir / "after_flood_prob_map.npy"
    change_prob_path = scene_dir / "flood_change_prob_map.npy"
    mask_path = scene_dir / "pred_mask.npy"
    overlay_path = scene_dir / "overlay.png"
    before_rgb_path = scene_dir / "before_rgb.png"
    after_rgb_path = scene_dir / "after_rgb.png"

    np.save(before_prob_path, scene_result["before_prob_map"])
    np.save(after_prob_path, scene_result["after_prob_map"])
    np.save(change_prob_path, scene_result["change_prob_map"])
    np.save(mask_path, scene_result["pred_mask"])

    overlay = overlay_mask(scene_result["after_rgb"], scene_result["pred_mask"])

    plt.figure(figsize=(7, 7))
    plt.imshow(overlay)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(overlay_path, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close()

    plt.figure(figsize=(7, 7))
    plt.imshow(scene_result["before_rgb"])
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(before_rgb_path, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close()

    plt.figure(figsize=(7, 7))
    plt.imshow(scene_result["after_rgb"])
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(after_rgb_path, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close()

    metadata = {
        "scene_id": scene_id,
        "before_input_path": scene_result["before_input_path"],
        "after_input_path": scene_result["after_input_path"],
        "threshold": scene_result["threshold"],
        "change_threshold": scene_result["change_threshold"],
        "pair_inference_mode": scene_result["pair_inference_mode"],
        "before_channel_info": scene_result["before_channel_info"],
        "after_channel_info": scene_result["after_channel_info"],
        "affected_area_ratio": scene_result["affected_area_ratio"],
        "dii": scene_result["dii"],
        "hybrid": scene_result.get("hybrid", {}),
        "artifact_paths": {
            "before_prob_map": str(before_prob_path),
            "after_prob_map": str(after_prob_path),
            "change_prob_map": str(change_prob_path),
            "pred_mask": str(mask_path),
            "overlay": str(overlay_path),
            "before_rgb": str(before_rgb_path),
            "after_rgb": str(after_rgb_path),
        },
    }
    write_json(scene_dir / "scene_result.json", metadata)
    return metadata


def infer_before_after_pair_hybrid(
    cnn_model: torch.nn.Module,
    csn_model: torch.nn.Module,
    before_tif_path: Path | str,
    after_tif_path: Path | str,
    output_dir: Path | str,
    threshold: float,
    change_threshold: float,
    device: str,
    cnn_weight: float = 0.6,
    distance_scale: float = 0.3,
) -> dict:
    output_dir = ensure_dir(output_dir)
    before_tif_path = Path(before_tif_path)
    after_tif_path = Path(after_tif_path)

    scene_result = run_hybrid_before_after_pair_inference(
        cnn_model=cnn_model,
        csn_model=csn_model,
        before_tif_path=before_tif_path,
        after_tif_path=after_tif_path,
        threshold=threshold,
        change_threshold=change_threshold,
        device=device,
        cnn_weight=cnn_weight,
        distance_scale=distance_scale,
    )
    summary = save_hybrid_pair_scene_artifacts(scene_result, output_dir)

    aggregate = {
        "num_scenes": 1,
        "mean_affected_area_ratio": float(summary["affected_area_ratio"]),
        "mean_dii": float(summary["dii"]["dii"]),
        "max_dii": float(summary["dii"]["dii"]),
        "min_dii": float(summary["dii"]["dii"]),
    }
    result = {
        "aggregate": aggregate,
        "scenes": [summary],
    }
    write_json(output_dir / "inference_results.json", result)
    return result


def save_scene_artifacts(scene_result: dict, output_dir: Path) -> dict:
    scene_id = scene_result["scene_id"]
    scene_dir = ensure_dir(output_dir / scene_id)

    prob_path = scene_dir / "flood_prob_map.npy"
    mask_path = scene_dir / "pred_mask.npy"
    overlay_path = scene_dir / "overlay.png"
    raw_path = scene_dir / "after_rgb.png"

    np.save(prob_path, scene_result["prob_map"])
    np.save(mask_path, scene_result["pred_mask"])

    overlay = overlay_mask(scene_result["after_rgb"], scene_result["pred_mask"])

    plt.figure(figsize=(7, 7))
    plt.imshow(overlay)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(overlay_path, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close()

    plt.figure(figsize=(7, 7))
    plt.imshow(scene_result["after_rgb"])
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(raw_path, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close()

    metadata = {
        "scene_id": scene_id,
        "input_path": scene_result["input_path"],
        "threshold": scene_result["threshold"],
        "channel_info": scene_result["channel_info"],
        "affected_area_ratio": scene_result["affected_area_ratio"],
        "dii": scene_result["dii"],
        "artifact_paths": {
            "prob_map": str(prob_path),
            "pred_mask": str(mask_path),
            "overlay": str(overlay_path),
            "after_rgb": str(raw_path),
        },
    }
    write_json(scene_dir / "scene_result.json", metadata)
    return metadata


def infer_folder(model: torch.nn.Module, input_dir: Path | str, output_dir: Path | str, threshold: float, device: str) -> dict:
    input_dir = Path(input_dir)
    output_dir = ensure_dir(output_dir)
    tif_files = list_tif_files(input_dir)

    if not tif_files:
        raise RuntimeError(f"No .tif/.tiff files found in: {input_dir}")

    scene_summaries = []
    for tif_path in tqdm(tif_files, desc="Running inference"):
        scene_result = run_scene_inference(model, tif_path, threshold, device)
        summary = save_scene_artifacts(scene_result, output_dir)
        scene_summaries.append(summary)

    aggregate = {
        "num_scenes": len(scene_summaries),
        "mean_affected_area_ratio": float(np.mean([s["affected_area_ratio"] for s in scene_summaries])),
        "mean_dii": float(np.mean([s["dii"]["dii"] for s in scene_summaries])),
        "max_dii": float(np.max([s["dii"]["dii"] for s in scene_summaries])),
        "min_dii": float(np.min([s["dii"]["dii"] for s in scene_summaries])),
    }

    result = {
        "aggregate": aggregate,
        "scenes": scene_summaries,
    }
    write_json(output_dir / "inference_results.json", result)
    return result
