from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .io_utils import ensure_dir, write_json, write_text


def _clean_scene_text(text: str) -> str:
    s = text.strip()
    s = s.replace("_VVVH_2band", "")
    s = s.replace("_VVH_2band", "")
    s = s.replace("__TO__", " -> ")
    s = s.replace("_", " ")
    s = " ".join(s.split())
    return s


def _path_stem(path_str: str | None) -> str | None:
    if not path_str:
        return None
    return Path(path_str).stem


def _scene_display_name(scene: dict) -> str:
    before_stem = _path_stem(scene.get("before_input_path"))
    after_stem = _path_stem(scene.get("after_input_path"))
    if before_stem and after_stem:
        return f"{_clean_scene_text(before_stem)} -> {_clean_scene_text(after_stem)}"

    if scene.get("input_path"):
        return _clean_scene_text(Path(scene["input_path"]).stem)

    return _clean_scene_text(str(scene.get("scene_id", "scene")))


def _scene_source_text(scene: dict) -> str:
    if scene.get("before_input_path") and scene.get("after_input_path"):
        return f"before={scene['before_input_path']} | after={scene['after_input_path']}"
    if scene.get("input_path"):
        return str(scene["input_path"])
    return "n/a"


def _normalize_scenes_with_metadata(scenes: list[dict]) -> list[dict]:
    ranked = sorted(scenes, key=lambda s: float(s["dii"]["dii"]), reverse=True)
    out: list[dict] = []
    for idx, scene in enumerate(ranked, start=1):
        row = dict(scene)
        row["scene_rank"] = idx
        row["scene_display_name"] = _scene_display_name(scene)
        row["scene_source"] = _scene_source_text(scene)
        row["inference_mode"] = str(scene.get("pair_inference_mode") or "single-scene")
        out.append(row)
    return out


def _formula_block() -> list[str]:
    return [
        "$$",
        r"\mathrm{DII}_{raw} = \frac{1}{N}\sum_{g=1}^{N}\sum_{i=1}^{k}\phi_i^{norm}\left|\frac{\bar{f}_{pre}(g,i)+\epsilon}{\bar{f}_{post}(g,i)+\epsilon}\right|",
        "$$",
        "$$",
        r"\mathrm{DII} = 100\cdot\min\left(1,\left|1-\mathrm{DII}_{raw}\right|\right)",
        "$$",
    ]


def _build_markdown(project_name: str, payload: dict) -> str:
    agg = payload["aggregate"]
    scenes = payload["scenes"]

    lines = []
    lines.append(f"# {project_name} - Flood Impact Report")
    lines.append("")
    lines.append(f"Generated UTC: {payload['generated_at_utc']}")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append("")
    lines.append(f"- Number of scenes: {agg['num_scenes']}")
    lines.append(f"- Mean affected area ratio: {agg['mean_affected_area_ratio']:.4f}")
    lines.append(f"- Mean DII: {agg['mean_dii']:.2f}")
    lines.append(f"- Median DII: {agg.get('median_dii', 0.0):.2f}")
    lines.append(f"- P90 DII: {agg.get('p90_dii', 0.0):.2f}")
    lines.append(f"- Max DII: {agg['max_dii']:.2f}")
    lines.append(f"- Min DII: {agg['min_dii']:.2f}")
    lines.append("")
    lines.append("## DII Formula")
    lines.append("")
    lines.extend(_formula_block())
    lines.append("")
    lines.append("- N: number of connected impact groups in the scene")
    lines.append("- k: number of normalized features (k=4 in this implementation)")
    lines.append("- phi_i_norm: normalized feature weights")
    lines.append("- fbar_pre / fbar_post: feature summaries from pre and post states")
    lines.append("- eps: numerical stabilizer")
    lines.append("")
    lines.append("## Scene-Level Results")
    lines.append("")
    lines.append("| Rank | Scene Name | Scene ID | Affected Area % | DII | Severity | Mode | Overlay |")
    lines.append("|---:|---|---|---:|---:|---|---|---|")

    for row in scenes:
        scene_id = row["scene_id"]
        scene_name = row.get("scene_display_name", scene_id)
        area = 100.0 * row["affected_area_ratio"]
        dii_val = row["dii"]["dii"]
        sev = row["dii"]["severity"]
        overlay = row.get("artifact_paths", {}).get("overlay", "n/a")
        mode = row.get("inference_mode", "single-scene")
        rank = int(row.get("scene_rank", 0))
        lines.append(f"| {rank} | {scene_name} | {scene_id} | {area:.2f} | {dii_val:.2f} | {sev} | {mode} | {overlay} |")

    if scenes:
        top_scene = max(scenes, key=lambda x: x["dii"]["dii"])
        lines.append("")
        lines.append("## Priority Alert")
        lines.append("")
        lines.append(
            f"Highest-priority scene is **{top_scene.get('scene_display_name', top_scene['scene_id'])}** "
            f"(ID: {top_scene['scene_id']}) with DII {top_scene['dii']['dii']:.2f} "
            f"({top_scene['dii']['severity']})."
        )

    lines.append("")
    lines.append("## Scene Sources")
    lines.append("")
    for row in scenes:
        rank = int(row.get("scene_rank", 0))
        lines.append(f"{rank}. {row.get('scene_display_name', row['scene_id'])}")
        lines.append(f"   source: {row.get('scene_source', 'n/a')}")

    return "\n".join(lines)


def generate_report(inference_payload: dict, output_dir: Path | str, project_name: str) -> dict:
    output_dir = ensure_dir(output_dir)

    scenes_enriched = _normalize_scenes_with_metadata(list(inference_payload.get("scenes", [])))
    scene_dii = [scene["dii"]["dii"] for scene in scenes_enriched]
    median_dii = float(np.median(scene_dii)) if scene_dii else 0.0
    p90_dii = float(np.percentile(scene_dii, 90)) if scene_dii else 0.0

    formula_payload = {
        "raw": "(1/N) * sum_{g=1..N} sum_{i=1..k} phi_i_norm * abs((fbar_pre[g,i] + eps)/(fbar_post[g,i] + eps))",
        "final": "100 * min(1, abs(1 - DII_raw))",
        "symbols": {
            "N": "number of connected impact groups in the scene",
            "k": "number of normalized features (k=4)",
            "phi_i_norm": "normalized feature weights",
            "fbar_pre/fbar_post": "feature summaries from pre and post states",
            "eps": "numerical stabilizer",
        },
    }

    report_payload = {
        "project_name": project_name,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "formula": formula_payload,
        "aggregate": {
            **inference_payload["aggregate"],
            "median_dii": median_dii,
            "p90_dii": p90_dii,
        },
        "scenes": scenes_enriched,
    }

    write_json(output_dir / "final_report.json", report_payload)
    write_text(output_dir / "final_report.md", _build_markdown(project_name, report_payload))
    return report_payload
