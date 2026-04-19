from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import rasterio


def ensure_dir(path: Path | str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def list_tif_files(path: Path | str) -> list[Path]:
    p = Path(path)
    return sorted([*p.glob("*.tif"), *p.glob("*.tiff")])


def read_tif(path: Path | str) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read()


def write_json(path: Path | str, payload: dict) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_text(path: Path | str, text: str) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    p.write_text(text, encoding="utf-8")


def to_float(value: float | np.floating) -> float:
    return float(value)


def iter_chunks(items: Iterable, chunk_size: int):
    batch = []
    for item in items:
        batch.append(item)
        if len(batch) == chunk_size:
            yield batch
            batch = []
    if batch:
        yield batch
