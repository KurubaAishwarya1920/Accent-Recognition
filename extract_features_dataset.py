#!/usr/bin/env python3
"""
Build X.npy / y.npy from processed audio using strong librosa features.

Reads ``processed_data/dataset.csv`` (file_path, label) or scans class subfolders.
Enforces 16 kHz mono and fixed duration (same as accent_app.feature_extraction).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from accent_app.feature_extraction import (  # noqa: E402
    FIXED_DURATION_S,
    SAMPLE_RATE,
    STRONG_FEATURE_DIM,
    extract_strong_features_from_file,
)


def _read_csv_manifest(
    csv_path: Path,
    audio_root: Path,
) -> list[tuple[Path, str]]:
    rows: list[tuple[Path, str]] = []
    with csv_path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "file_path" not in reader.fieldnames or "label" not in reader.fieldnames:
            raise SystemExit(
                f"CSV must have columns file_path, label: {csv_path}"
            )
        for row in reader:
            rel = row["file_path"].strip()
            label = row["label"].strip()
            p = (audio_root / rel).resolve()
            rows.append((p, label))
    return rows


def _scan_class_folders(audio_root: Path) -> list[tuple[Path, str]]:
    rows: list[tuple[Path, str]] = []
    for sub in sorted(audio_root.iterdir()):
        if not sub.is_dir():
            continue
        label = sub.name
        for wav in sorted(sub.glob("*.wav")):
            rows.append((wav.resolve(), label))
    return rows


def build_arrays(
    samples: list[tuple[Path, str]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not samples:
        raise SystemExit("No audio files to process.")

    labels_sorted = sorted({lbl for _, lbl in samples})
    label_to_idx = {name: i for i, name in enumerate(labels_sorted)}

    X = np.zeros((len(samples), STRONG_FEATURE_DIM), dtype=np.float32)
    y = np.zeros((len(samples),), dtype=np.int32)

    for i, (path, label) in enumerate(samples):
        if label not in label_to_idx:
            raise ValueError(f"Unknown label {label!r}")
        if not path.is_file():
            print(f"Skip missing: {path}", file=sys.stderr)
            continue
        try:
            X[i] = extract_strong_features_from_file(path)
        except Exception as e:
            print(f"Skip {path}: {e}", file=sys.stderr)
            continue
        y[i] = label_to_idx[label]

    # Drop rows that were skipped (if we used continue above, we'd have zeros — fix by collecting list)
    return X, y, np.asarray(labels_sorted, dtype=object)


def build_arrays_strict(
    samples: list[tuple[Path, str]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Like build_arrays but drops failed files instead of leaving zero rows."""
    labels_sorted = sorted({lbl for _, lbl in samples})
    label_to_idx = {name: i for i, name in enumerate(labels_sorted)}
    feats: list[np.ndarray] = []
    idxs: list[int] = []
    for path, label in samples:
        if label not in label_to_idx:
            raise ValueError(f"Unknown label {label!r}")
        if not path.is_file():
            print(f"Skip missing: {path}", file=sys.stderr)
            continue
        try:
            feats.append(extract_strong_features_from_file(path))
            idxs.append(label_to_idx[label])
        except Exception as e:
            print(f"Skip {path}: {e}", file=sys.stderr)
    if not feats:
        raise SystemExit("No samples extracted successfully.")
    X = np.stack(feats, axis=0).astype(np.float32, copy=False)
    y = np.asarray(idxs, dtype=np.int32)
    classes = np.asarray(labels_sorted, dtype=object)
    return X, y, classes


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--audio-root",
        type=Path,
        default=ROOT / "processed_data",
        help="Root folder (CSV paths are relative to this)",
    )
    p.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Manifest with file_path,label (default: <audio-root>/dataset.csv if present)",
    )
    p.add_argument(
        "--out-x",
        type=Path,
        default=ROOT / "X.npy",
        help="Output features array",
    )
    p.add_argument(
        "--out-y",
        type=Path,
        default=ROOT / "y.npy",
        help="Output integer labels",
    )
    p.add_argument(
        "--out-classes",
        type=Path,
        default=ROOT / "ml_models" / "class_names.npy",
        help="String array: y[i] indexes class_names[y[i]] (for training/inference)",
    )
    args = p.parse_args()

    audio_root = args.audio_root.resolve()
    csv_path = args.csv
    if csv_path is None:
        default_csv = audio_root / "dataset.csv"
        csv_path = default_csv if default_csv.is_file() else None

    if csv_path is not None:
        samples = _read_csv_manifest(csv_path.resolve(), audio_root)
    else:
        samples = _scan_class_folders(audio_root)

    print(
        f"sr={SAMPLE_RATE} Hz, duration={FIXED_DURATION_S} s, feature_dim={STRONG_FEATURE_DIM}"
    )
    X, y, class_names = build_arrays_strict(samples)

    args.out_x.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out_x, X)
    np.save(args.out_y, y)
    args.out_classes.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out_classes, class_names)

    print(f"Saved X shape {X.shape} -> {args.out_x}")
    print(f"Saved y shape {y.shape} -> {args.out_y}")
    print(f"Label index -> class name: {dict(enumerate(class_names.tolist()))}")
    print(f"Saved class names -> {args.out_classes}")


if __name__ == "__main__":
    main()
