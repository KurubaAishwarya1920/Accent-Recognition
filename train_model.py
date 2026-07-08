#!/usr/bin/env python3
"""
Train a hybrid CNN + LSTM model for accent classification from MFCC features.

Expects audio under dataset/<accent>/*.wav (same layout as preprocess utilities).
Saves Keras HDF5 weights+architecture to ml_models/accent_model.h5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

from utils.preprocess import DEFAULT_N_MFCC, mfccs_from_file

ACCENT_CLASSES = ("american", "australian", "british", "indian")


def _can_stratify(y: np.ndarray) -> bool:
    """Stratified split needs >=2 samples per represented class."""
    if y.size < 4:
        return False
    _, counts = np.unique(y, return_counts=True)
    return bool(counts.min() >= 2)


def _list_wavs(dataset_root: Path) -> list[tuple[Path, int]]:
    samples: list[tuple[Path, int]] = []
    for label_idx, name in enumerate(ACCENT_CLASSES):
        folder = dataset_root / name
        if not folder.is_dir():
            continue
        for p in sorted(folder.glob("*.wav")):
            samples.append((p, label_idx))
    return samples


def _load_mfcc_transposed(wav_path: Path) -> np.ndarray:
    """MFCC shape (n_mfcc, frames) -> (frames, n_mfcc) for sequence models."""
    mfcc = mfccs_from_file(wav_path)
    return np.asarray(mfcc, dtype=np.float32).T


def _pad_batch(
    sequences: list[np.ndarray],
    max_len: int,
    n_mfcc: int,
) -> np.ndarray:
    batch = np.zeros((len(sequences), max_len, n_mfcc), dtype=np.float32)
    for i, seq in enumerate(sequences):
        n = min(seq.shape[0], max_len)
        batch[i, :n, :] = seq[:n, :]
    return batch


def _normalize_fit_train(
    x_train: np.ndarray,
    x_other: np.ndarray,
    n_mfcc: int,
) -> tuple[np.ndarray, np.ndarray]:
    ns, nt, _ = x_train.shape
    scaler = StandardScaler()
    scaler.fit(x_train.reshape(-1, n_mfcc))
    x_train = scaler.transform(x_train.reshape(-1, n_mfcc)).reshape(ns, nt, n_mfcc)
    if x_other.size:
        no, nt2, _ = x_other.shape
        x_other = scaler.transform(x_other.reshape(-1, n_mfcc)).reshape(no, nt2, n_mfcc)
    return x_train, x_other


def build_cnn_lstm(
    n_frames: int,
    n_mfcc: int,
    n_classes: int,
) -> keras.Model:
    inputs = layers.Input(shape=(n_frames, n_mfcc), name="mfcc")

    x = layers.Conv1D(64, kernel_size=3, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Conv1D(128, kernel_size=3, padding="same", activation="relu")(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Dropout(0.25)(x)

    x = layers.LSTM(128, return_sequences=True)(x)
    x = layers.Dropout(0.25)(x)
    x = layers.LSTM(64)(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(n_classes, activation="softmax", name="accent")(x)

    model = keras.Model(inputs, outputs, name="accent_cnn_lstm")
    return model


def run_training(
    dataset_dir: Path,
    out_path: Path,
    epochs: int,
    batch_size: int,
    max_frames: int,
    seed: int,
) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)

    pairs = _list_wavs(dataset_dir)
    if not pairs:
        raise SystemExit(
            f"No .wav files found under {dataset_dir}/{{{','.join(ACCENT_CLASSES)}}}/ — add audio first.",
        )

    seqs: list[np.ndarray] = []
    labels: list[int] = []
    for path, idx in pairs:
        seqs.append(_load_mfcc_transposed(path))
        labels.append(idx)

    n_mfcc = seqs[0].shape[1]
    if n_mfcc != DEFAULT_N_MFCC:
        raise SystemExit(f"Expected {DEFAULT_N_MFCC} MFCC coeffs, got {n_mfcc}.")

    cap = min(max_frames, max(s.shape[0] for s in seqs))
    max_len = max(8, cap)

    x = _pad_batch(seqs, max_len, n_mfcc)
    y = np.asarray(labels, dtype=np.int32)
    n_classes = len(ACCENT_CLASSES)

    use_stratify = _can_stratify(y) and len(np.unique(y)) > 1
    if use_stratify:
        x_train, x_val, y_train, y_val = train_test_split(
            x,
            y,
            test_size=0.2,
            random_state=seed,
            stratify=y,
        )
    else:
        x_train, y_train = x, y
        x_val = np.empty((0, max_len, n_mfcc))
        y_val = np.empty((0,), dtype=np.int32)

    x_train, x_val = _normalize_fit_train(x_train, x_val, n_mfcc)

    model = build_cnn_lstm(
        n_frames=max_len,
        n_mfcc=n_mfcc,
        n_classes=n_classes,
    )
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    has_val = len(y_val) > 0
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss" if has_val else "loss",
            patience=8,
            restore_best_weights=has_val,
        )
    ]

    fit_kwargs: dict = {
        "epochs": epochs,
        "batch_size": max(1, min(batch_size, len(x_train))),
        "callbacks": callbacks,
        "verbose": 1,
    }
    if has_val:
        fit_kwargs["validation_data"] = (x_val, y_val)

    model.fit(x_train, y_train, **fit_kwargs)

    if has_val:
        X_test = x_val
        y_test = y_val
        y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)

        cm = confusion_matrix(y_test, y_pred)

        print("Accuracy:", accuracy_score(y_test, y_pred))
        print(
            classification_report(
                y_test,
                y_pred,
                target_names=list(ACCENT_CLASSES),
            )
        )
        print(cm)

        sns.heatmap(cm, annot=True, fmt="d")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.show()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(out_path)
    print(f"Saved model to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "dataset",
        help="Root folder with class subfolders (default: ./dataset)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "ml_models" / "accent_model.h5",
        help="Output .h5 path",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=400,
        help="Max time frames (truncate/pad); ~4s at 10ms hop",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_training(
        dataset_dir=args.dataset,
        out_path=args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_frames=args.max_frames,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
