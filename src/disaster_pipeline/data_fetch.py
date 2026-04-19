from __future__ import annotations

import csv
import shutil
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

from .io_utils import ensure_dir


SEN1_BUCKET = "gs://sen1floods11/v1.1"
SEN1_HTTP_ROOT = "https://storage.googleapis.com/sen1floods11/v1.1"


def gs_to_public_http(url: str) -> str:
    if not url.startswith("gs://"):
        return url
    return "https://storage.googleapis.com/" + url[len("gs://") :]


def download_file(url: str, dst: Path) -> Path:
    ensure_dir(dst.parent)
    safe_url = gs_to_public_http(url)
    with urllib.request.urlopen(safe_url) as response:
        dst.write_bytes(response.read())
    return dst


def fetch_from_manifest(manifest_csv: Path | str, output_dir: Path | str) -> list[Path]:
    output_dir = ensure_dir(output_dir)
    manifest_csv = Path(manifest_csv)
    downloaded = []

    with manifest_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"image_id", "url"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError("Manifest must include columns: image_id,url")

        for row in reader:
            image_id = row["image_id"].strip()
            url = row["url"].strip()
            parsed = urllib.parse.urlparse(gs_to_public_http(url))
            suffix = Path(parsed.path).suffix or ".tif"
            dst = output_dir / f"{image_id}{suffix}"
            download_file(url, dst)
            downloaded.append(dst)

    return downloaded


def _run_checked(cmd: list[str], cwd: Path | None = None) -> None:
    completed = subprocess.run(cmd, cwd=cwd, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(
            "Command failed: "
            + " ".join(cmd)
            + "\nSTDOUT:\n"
            + completed.stdout
            + "\nSTDERR:\n"
            + completed.stderr
        )


def fetch_sen1floods11_with_gsutil(output_dir: Path | str, include_weak: bool = False) -> dict[str, Path]:
    if shutil.which("gsutil") is None:
        raise RuntimeError(
            "gsutil is required for full Sen1Floods11 sync. Install Google Cloud SDK or use manifest mode."
        )

    output_dir = ensure_dir(output_dir)
    files_dir = ensure_dir(output_dir / "files")

    split_train = output_dir / "flood_train_data.csv"
    split_val = output_dir / "flood_valid_data.csv"
    split_test = output_dir / "flood_test_data.csv"

    _run_checked(["gsutil", "cp", f"{SEN1_BUCKET}/splits/flood_handlabeled/flood_train_data.csv", str(split_train)])
    _run_checked(["gsutil", "cp", f"{SEN1_BUCKET}/splits/flood_handlabeled/flood_valid_data.csv", str(split_val)])
    _run_checked(["gsutil", "cp", f"{SEN1_BUCKET}/splits/flood_handlabeled/flood_test_data.csv", str(split_test)])

    s1_dir = ensure_dir(files_dir / "S1")
    labels_dir = ensure_dir(files_dir / "Labels")
    _run_checked(["gsutil", "-m", "rsync", "-r", f"{SEN1_BUCKET}/data/flood_events/HandLabeled/S1Hand", str(s1_dir)])
    _run_checked(["gsutil", "-m", "rsync", "-r", f"{SEN1_BUCKET}/data/flood_events/HandLabeled/LabelHand", str(labels_dir)])

    result = {
        "train_csv": split_train,
        "val_csv": split_val,
        "test_csv": split_test,
        "s1_dir": s1_dir,
        "label_dir": labels_dir,
    }

    if include_weak:
        weak_s1 = ensure_dir(files_dir / "S1Weak")
        weak_lbl = ensure_dir(files_dir / "WeakLabels")
        _run_checked(["gsutil", "-m", "rsync", "-r", f"{SEN1_BUCKET}/data/flood_events/WeaklyLabeled/S1Weak", str(weak_s1)])
        _run_checked(["gsutil", "-m", "rsync", "-r", f"{SEN1_BUCKET}/data/flood_events/WeaklyLabeled/S1OtsuLabelWeak", str(weak_lbl)])
        result["weak_s1_dir"] = weak_s1
        result["weak_label_dir"] = weak_lbl

    return result
