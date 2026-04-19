from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


PHI_NORM = np.array([0.50, 0.20, 0.20, 0.10], dtype=np.float32)


def _bounded(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return float(max(lower, min(value, upper)))


def _severity_label(dii_score: float) -> str:
    if dii_score < 20:
        return "Minimal"
    if dii_score < 40:
        return "Low"
    if dii_score < 60:
        return "Moderate"
    if dii_score < 80:
        return "High"
    return "Critical"


def _compactness_score(mask: np.ndarray, eps: float) -> float:
    area = float(mask.sum())
    if area <= 0.0:
        return 0.0
    eroded = ndi.binary_erosion(mask, border_value=0)
    boundary = np.logical_xor(mask, eroded)
    boundary_density = float(boundary.sum()) / (area + eps)
    return _bounded(1.0 / (1.0 + boundary_density))


def _component_features(state_prob: np.ndarray, component_mask: np.ndarray, eps: float) -> np.ndarray:
    if not component_mask.any():
        return np.zeros_like(PHI_NORM, dtype=np.float32)

    region_vals = state_prob[component_mask]
    area_ratio = float(component_mask.mean())
    confidence = float(region_vals.mean())
    compactness = _compactness_score(component_mask, eps)
    uncertainty = float(np.mean(1.0 - np.abs((region_vals * 2.0) - 1.0)))
    stability = _bounded(1.0 - uncertainty)

    return np.array([area_ratio, confidence, compactness, stability], dtype=np.float32)


def _build_pre_proxy_prob(prob_map: np.ndarray, pred_mask: np.ndarray) -> np.ndarray:
    pre_prob = prob_map.copy()
    flood = pred_mask == 1
    non_flood = pred_mask == 0
    if flood.any():
        baseline = float(np.percentile(prob_map[non_flood], 75)) if non_flood.any() else 0.20
        pre_prob[flood] = np.minimum(pre_prob[flood], baseline)
    return np.clip(pre_prob, 0.0, 1.0)


def build_state_feature_vector(prob_map: np.ndarray, pred_mask: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Build k=4 state features [area, confidence, compactness, stability] from a state map."""
    prob_map = np.asarray(prob_map, dtype=np.float32)
    pred_mask = (pred_mask > 0).astype(np.uint8)

    area_ratio = float(pred_mask.mean())
    flood = pred_mask == 1
    confidence = float(prob_map[flood].mean()) if flood.any() else float(prob_map.mean())
    compactness = _compactness_score(pred_mask.astype(bool), eps)
    uncertainty = float(np.mean(1.0 - np.abs((prob_map * 2.0) - 1.0)))
    stability = _bounded(1.0 - uncertainty)

    return np.array([area_ratio, confidence, compactness, stability], dtype=np.float32)


def compute_dii_from_feature_vectors(pre_features: np.ndarray, post_features: np.ndarray, n_groups: int = 1, eps: float = 1e-6) -> dict:
    """DII from explicit pre/post features (used by CSN pair path)."""
    f_pre = np.asarray(pre_features, dtype=np.float32)
    f_post = np.asarray(post_features, dtype=np.float32)
    if f_pre.shape != f_post.shape:
        raise ValueError(f"Feature shape mismatch: pre {f_pre.shape} vs post {f_post.shape}")
    if f_pre.shape[0] != PHI_NORM.shape[0]:
        raise ValueError(f"Expected k={PHI_NORM.shape[0]} features, got {f_pre.shape[0]}")

    ratio = np.abs((f_pre + eps) / (f_post + eps))
    dii_improved_raw = float(np.dot(PHI_NORM, ratio))
    dii_score = 100.0 * _bounded(abs(1.0 - dii_improved_raw))

    return {
        "dii": float(dii_score),
        "dii_improved_raw": dii_improved_raw,
        "severity": _severity_label(dii_score),
        "n_groups": int(max(n_groups, 1)),
        "k_features": int(len(PHI_NORM)),
        "epsilon": eps,
        "phi_norm": PHI_NORM.tolist(),
        "explicit_pre_features": f_pre.tolist(),
        "explicit_post_features": f_post.tolist(),
        "feature_ratios": ratio.tolist(),
        "component_weighted_scores": [dii_improved_raw],
        "area_ratio": float(f_post[0]),
        "confidence": float(f_post[1]),
        "dispersion": float(1.0 - f_post[2]),
        "uncertainty": float(1.0 - f_post[3]),
        "stability": float(f_post[3]),
    }


def compute_dii(prob_map: np.ndarray, pred_mask: np.ndarray) -> dict:
    """
    Implements the user-provided novel formula:

    DII_improved_raw = (1 / N) * sum_g sum_i phi_i_norm *
                       abs((fbar_pre[g, i] + eps) / (fbar_post[g, i] + eps))

    where i runs over k=4 normalized feature channels:
      i=1 area ratio, i=2 confidence, i=3 compactness, i=4 stability.

    A final impact score is then derived as:
      DII = 100 * min(1, abs(1 - DII_improved_raw))
    """
    eps = 1e-6
    prob_map = np.asarray(prob_map, dtype=np.float32)
    pred_mask = (pred_mask > 0).astype(np.uint8)
    pre_prob_map = _build_pre_proxy_prob(prob_map, pred_mask)

    labeled, num_components = ndi.label(pred_mask)
    component_ids = list(range(1, num_components + 1))
    if not component_ids:
        component_ids = [0]

    weighted_component_scores: list[float] = []
    for comp_id in component_ids:
        if comp_id == 0:
            comp_mask = np.ones_like(pred_mask, dtype=bool)
        else:
            comp_mask = labeled == comp_id

        f_pre = _component_features(pre_prob_map, comp_mask, eps)
        f_post = _component_features(prob_map, comp_mask, eps)
        ratio = np.abs((f_pre + eps) / (f_post + eps))
        weighted_component_scores.append(float(np.dot(PHI_NORM, ratio)))

    n_groups = len(weighted_component_scores)
    dii_improved_raw = float(np.sum(weighted_component_scores) / max(n_groups, 1))
    dii_score = 100.0 * _bounded(abs(1.0 - dii_improved_raw))

    area_ratio = float(pred_mask.mean())
    flood_pixels = pred_mask == 1
    if flood_pixels.any():
        confidence = float(prob_map[flood_pixels].mean())
    else:
        confidence = float(prob_map.mean())

    if num_components > 0:
        counts = np.bincount(labeled.ravel())[1:]
        largest_fraction = float(counts.max() / counts.sum()) if counts.sum() > 0 else 1.0
        dispersion = float(1.0 - largest_fraction)
    else:
        dispersion = 0.0

    uncertainty = float(np.mean(1.0 - np.abs((prob_map * 2.0) - 1.0)))
    stability = 1.0 - uncertainty

    return {
        "dii": float(dii_score),
        "dii_improved_raw": dii_improved_raw,
        "severity": _severity_label(dii_score),
        "n_groups": int(n_groups),
        "k_features": int(len(PHI_NORM)),
        "epsilon": eps,
        "area_ratio": area_ratio,
        "confidence": confidence,
        "dispersion": dispersion,
        "uncertainty": uncertainty,
        "stability": stability,
        "phi_norm": PHI_NORM.tolist(),
        "component_weighted_scores": weighted_component_scores,
    }
