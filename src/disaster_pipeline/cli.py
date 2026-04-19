from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data_fetch import fetch_from_manifest, fetch_sen1floods11_with_gsutil
from .inference import infer_before_after_pair, infer_before_after_pair_hybrid, infer_folder
from .modeling import load_model
from .pipeline import run_all, run_all_hybrid
from .reporting import generate_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="End-to-end flood mapping and DII report pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_manifest = sub.add_parser("fetch-manifest", help="Fetch images from CSV manifest with image_id,url")
    p_manifest.add_argument("--manifest", required=True)
    p_manifest.add_argument("--output-dir", required=True)

    p_sen1 = sub.add_parser("fetch-sen1", help="Fetch Sen1Floods11 hand-labeled assets with gsutil")
    p_sen1.add_argument("--output-dir", required=True)
    p_sen1.add_argument("--include-weak", action="store_true")

    p_infer = sub.add_parser("infer", help="Run model inference on a directory of .tif images")
    p_infer.add_argument("--input-dir", required=True)
    p_infer.add_argument("--checkpoint", required=True)
    p_infer.add_argument("--output-dir", required=True)
    p_infer.add_argument("--threshold", type=float, default=0.5)
    p_infer.add_argument("--device", default="cpu")
    p_infer.add_argument("--model-in-channels", type=int, default=2, choices=[2, 4])
    p_infer.add_argument("--model-kind", default="deeplab", choices=["deeplab", "siamese-csn"])

    p_pair = sub.add_parser("infer-pair", help="Run model with one before tif and one after tif")
    p_pair.add_argument("--before-tif", required=True)
    p_pair.add_argument("--after-tif", required=True)
    p_pair.add_argument("--checkpoint", required=True)
    p_pair.add_argument("--output-dir", required=True)
    p_pair.add_argument("--threshold", type=float, default=0.5)
    p_pair.add_argument("--change-threshold", type=float, default=0.15)
    p_pair.add_argument("--device", default="cpu")
    p_pair.add_argument("--model-in-channels", type=int, default=2, choices=[2, 4])
    p_pair.add_argument("--model-kind", default="deeplab", choices=["deeplab", "siamese-csn"])

    p_pair_hybrid = sub.add_parser("infer-pair-hybrid", help="Run fused CNN+CSN inference with one before tif and one after tif")
    p_pair_hybrid.add_argument("--before-tif", required=True)
    p_pair_hybrid.add_argument("--after-tif", required=True)
    p_pair_hybrid.add_argument("--cnn-checkpoint", required=True)
    p_pair_hybrid.add_argument("--csn-checkpoint", required=True)
    p_pair_hybrid.add_argument("--output-dir", required=True)
    p_pair_hybrid.add_argument("--threshold", type=float, default=0.5)
    p_pair_hybrid.add_argument("--change-threshold", type=float, default=0.15)
    p_pair_hybrid.add_argument("--device", default="cpu")
    p_pair_hybrid.add_argument("--cnn-model-in-channels", type=int, default=2, choices=[2, 4])
    p_pair_hybrid.add_argument("--cnn-weight", type=float, default=0.6)
    p_pair_hybrid.add_argument("--distance-scale", type=float, default=0.3)

    p_report = sub.add_parser("report", help="Generate final report from inference_results.json")
    p_report.add_argument("--inference-json", required=True)
    p_report.add_argument("--output-dir", required=True)
    p_report.add_argument("--project-name", default="Disaster Impact Intelligence")

    p_all = sub.add_parser("run-all", help="Run fetch (optional) + infer + report")
    p_all.add_argument("--checkpoint", required=True)
    p_all.add_argument("--output-root", required=True)
    p_all.add_argument("--threshold", type=float, default=0.5)
    p_all.add_argument("--device", default="cpu")
    p_all.add_argument("--project-name", default="Disaster Impact Intelligence")
    p_all.add_argument("--model-in-channels", type=int, default=2, choices=[2, 4])
    p_all.add_argument("--model-kind", default="deeplab", choices=["deeplab", "siamese-csn"])
    p_all.add_argument("--input-dir")
    p_all.add_argument("--before-tif")
    p_all.add_argument("--after-tif")
    p_all.add_argument("--manifest")
    p_all.add_argument("--fetch-sen1", action="store_true")
    p_all.add_argument("--include-weak", action="store_true")
    p_all.add_argument("--change-threshold", type=float, default=0.15)

    p_all_hybrid = sub.add_parser("run-all-hybrid", help="Run fused CNN+CSN pair inference and generate final report")
    p_all_hybrid.add_argument("--cnn-checkpoint", required=True)
    p_all_hybrid.add_argument("--csn-checkpoint", required=True)
    p_all_hybrid.add_argument("--before-tif", required=True)
    p_all_hybrid.add_argument("--after-tif", required=True)
    p_all_hybrid.add_argument("--output-root", required=True)
    p_all_hybrid.add_argument("--threshold", type=float, default=0.5)
    p_all_hybrid.add_argument("--change-threshold", type=float, default=0.15)
    p_all_hybrid.add_argument("--device", default="cpu")
    p_all_hybrid.add_argument("--project-name", default="Disaster Impact Intelligence")
    p_all_hybrid.add_argument("--cnn-model-in-channels", type=int, default=2, choices=[2, 4])
    p_all_hybrid.add_argument("--cnn-weight", type=float, default=0.6)
    p_all_hybrid.add_argument("--distance-scale", type=float, default=0.3)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "fetch-manifest":
        files = fetch_from_manifest(args.manifest, args.output_dir)
        print(json.dumps({"downloaded": len(files), "output_dir": args.output_dir}, indent=2))
        return

    if args.command == "fetch-sen1":
        payload = fetch_sen1floods11_with_gsutil(args.output_dir, include_weak=args.include_weak)
        print(json.dumps({k: str(v) for k, v in payload.items()}, indent=2))
        return

    if args.command == "infer":
        model = load_model(
            args.checkpoint,
            device=args.device,
            in_channels=args.model_in_channels,
            model_kind=args.model_kind,
        )
        payload = infer_folder(
            model=model,
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            threshold=args.threshold,
            device=args.device,
        )
        print(json.dumps(payload["aggregate"], indent=2))
        return

    if args.command == "infer-pair":
        model = load_model(
            args.checkpoint,
            device=args.device,
            in_channels=args.model_in_channels,
            model_kind=args.model_kind,
        )
        payload = infer_before_after_pair(
            model=model,
            before_tif_path=args.before_tif,
            after_tif_path=args.after_tif,
            output_dir=args.output_dir,
            threshold=args.threshold,
            change_threshold=args.change_threshold,
            device=args.device,
        )
        print(json.dumps(payload["aggregate"], indent=2))
        return

    if args.command == "infer-pair-hybrid":
        cnn_model = load_model(
            args.cnn_checkpoint,
            device=args.device,
            in_channels=args.cnn_model_in_channels,
            model_kind="deeplab",
        )
        csn_model = load_model(
            args.csn_checkpoint,
            device=args.device,
            in_channels=2,
            model_kind="siamese-csn",
        )
        payload = infer_before_after_pair_hybrid(
            cnn_model=cnn_model,
            csn_model=csn_model,
            before_tif_path=args.before_tif,
            after_tif_path=args.after_tif,
            output_dir=args.output_dir,
            threshold=args.threshold,
            change_threshold=args.change_threshold,
            device=args.device,
            cnn_weight=args.cnn_weight,
            distance_scale=args.distance_scale,
        )
        print(json.dumps(payload["aggregate"], indent=2))
        return

    if args.command == "report":
        inference_payload = json.loads(Path(args.inference_json).read_text(encoding="utf-8"))
        payload = generate_report(inference_payload, args.output_dir, args.project_name)
        print(json.dumps(payload["aggregate"], indent=2))
        return

    if args.command == "run-all":
        payload = run_all(
            checkpoint_path=args.checkpoint,
            output_root=args.output_root,
            threshold=args.threshold,
            device=args.device,
            project_name=args.project_name,
            model_in_channels=args.model_in_channels,
            model_kind=args.model_kind,
            input_dir=args.input_dir,
            before_tif=args.before_tif,
            after_tif=args.after_tif,
            manifest_csv=args.manifest,
            fetch_sen1=args.fetch_sen1,
            include_weak=args.include_weak,
            change_threshold=args.change_threshold,
        )
        print(json.dumps(payload, indent=2))
        return

    if args.command == "run-all-hybrid":
        payload = run_all_hybrid(
            cnn_checkpoint_path=args.cnn_checkpoint,
            csn_checkpoint_path=args.csn_checkpoint,
            before_tif=args.before_tif,
            after_tif=args.after_tif,
            output_root=args.output_root,
            threshold=args.threshold,
            change_threshold=args.change_threshold,
            device=args.device,
            project_name=args.project_name,
            cnn_model_in_channels=args.cnn_model_in_channels,
            cnn_weight=args.cnn_weight,
            distance_scale=args.distance_scale,
        )
        print(json.dumps(payload, indent=2))
        return

    parser.error(f"Unsupported command: {args.command}")
