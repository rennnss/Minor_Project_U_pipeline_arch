from __future__ import annotations

from pathlib import Path

from .data_fetch import fetch_from_manifest, fetch_sen1floods11_with_gsutil
from .inference import infer_before_after_pair, infer_before_after_pair_hybrid, infer_folder
from .modeling import load_model
from .reporting import generate_report


def run_all(
    checkpoint_path: Path | str,
    output_root: Path | str,
    threshold: float = 0.5,
    device: str = "cpu",
    project_name: str = "Disaster Impact Intelligence",
    model_in_channels: int = 2,
    model_kind: str = "deeplab",
    input_dir: Path | str | None = None,
    before_tif: Path | str | None = None,
    after_tif: Path | str | None = None,
    manifest_csv: Path | str | None = None,
    fetch_sen1: bool = False,
    include_weak: bool = False,
    change_threshold: float = 0.15,
) -> dict:
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    if manifest_csv is not None:
        fetched_dir = output_root / "fetched_images"
        fetch_from_manifest(manifest_csv, fetched_dir)
        input_dir = fetched_dir
    elif fetch_sen1:
        sen1_dir = output_root / "sen1floods11"
        assets = fetch_sen1floods11_with_gsutil(sen1_dir, include_weak=include_weak)
        input_dir = assets["s1_dir"]

    use_pair_mode = before_tif is not None and after_tif is not None

    if not use_pair_mode and input_dir is None:
        raise ValueError("Provide before_tif+after_tif, or input_dir, manifest_csv, or set fetch_sen1=True")

    model = load_model(
        checkpoint_path,
        device=device,
        in_channels=model_in_channels,
        model_kind=model_kind,
    )

    inference_dir = output_root / "inference"
    if use_pair_mode:
        inference_payload = infer_before_after_pair(
            model=model,
            before_tif_path=before_tif,
            after_tif_path=after_tif,
            output_dir=inference_dir,
            threshold=threshold,
            change_threshold=change_threshold,
            device=device,
        )
    else:
        inference_payload = infer_folder(
            model=model,
            input_dir=input_dir,
            output_dir=inference_dir,
            threshold=threshold,
            device=device,
        )

    report_dir = output_root / "report"
    report_payload = generate_report(inference_payload, report_dir, project_name=project_name)

    return {
        "input_dir": str(input_dir) if input_dir is not None else None,
        "before_tif": str(before_tif) if before_tif is not None else None,
        "after_tif": str(after_tif) if after_tif is not None else None,
        "model_in_channels": int(model_in_channels),
        "model_kind": model_kind,
        "inference_dir": str(inference_dir),
        "report_dir": str(report_dir),
        "report_summary": report_payload["aggregate"],
    }


def run_all_hybrid(
    cnn_checkpoint_path: Path | str,
    csn_checkpoint_path: Path | str,
    before_tif: Path | str,
    after_tif: Path | str,
    output_root: Path | str,
    threshold: float = 0.5,
    change_threshold: float = 0.15,
    device: str = "cpu",
    project_name: str = "Disaster Impact Intelligence",
    cnn_model_in_channels: int = 2,
    cnn_weight: float = 0.6,
    distance_scale: float = 0.3,
) -> dict:
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    cnn_model = load_model(
        cnn_checkpoint_path,
        device=device,
        in_channels=cnn_model_in_channels,
        model_kind="deeplab",
    )
    csn_model = load_model(
        csn_checkpoint_path,
        device=device,
        in_channels=2,
        model_kind="siamese-csn",
    )

    inference_dir = output_root / "inference"
    inference_payload = infer_before_after_pair_hybrid(
        cnn_model=cnn_model,
        csn_model=csn_model,
        before_tif_path=before_tif,
        after_tif_path=after_tif,
        output_dir=inference_dir,
        threshold=threshold,
        change_threshold=change_threshold,
        device=device,
        cnn_weight=cnn_weight,
        distance_scale=distance_scale,
    )

    report_dir = output_root / "report"
    report_payload = generate_report(inference_payload, report_dir, project_name=project_name)

    return {
        "before_tif": str(before_tif),
        "after_tif": str(after_tif),
        "cnn_checkpoint": str(cnn_checkpoint_path),
        "csn_checkpoint": str(csn_checkpoint_path),
        "cnn_model_in_channels": int(cnn_model_in_channels),
        "cnn_weight": float(cnn_weight),
        "distance_scale": float(distance_scale),
        "inference_dir": str(inference_dir),
        "report_dir": str(report_dir),
        "report_summary": report_payload["aggregate"],
    }
