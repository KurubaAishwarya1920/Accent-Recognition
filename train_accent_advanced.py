#!/usr/bin/env python3
"""
Train a CNN + LSTM + Dense model on X.npy / y.npy for multi-accent classification.

Accuracy / de-bias defaults include: BatchNorm blocks, input GaussianNoise (train-only),
optional feature-matrix augmentation, label smoothing, class weights, early stopping,
LR plateau, and optional ``--balance-train`` oversampling.

Suggested run for strong validation accuracy (dataset-dependent; aim for >85% with
enough balanced real speech per accent)::

    python extract_features_dataset.py
    python train_accent_advanced.py --balance-train --epochs 120 --es-patience 28

Tune manually if needed: ``--lr``, ``--label-smoothing``, ``--feature-aug-copies``,
``--dropout-*``, ``--lstm-units``, or plug in Keras Tuner externally on ``build_model``.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Same alphabetical order as extract_features_dataset.build_arrays_strict (sorted labels)
DEFAULT_FIVE_CLASS_SLUGS = tuple(
    sorted(("american", "australian", "british", "canadian", "indian"))
)


@dataclass
class HyperParams:
    """Tunable knobs for accuracy / de-biasing (see ``--help``)."""

    lr: float = 8e-4
    label_smoothing: float = 0.05
    input_noise_std: float = 0.02
    feature_aug_copies: int = 1
    feature_aug_sigma: float = 0.055
    lstm_units: int = 144
    dropout_conv: float = 0.28
    dropout_lstm: float = 0.38
    dropout_dense: float = 0.32
    es_patience: int = 22
    reduce_lr_patience: int = 6


def _can_stratify(y: np.ndarray) -> bool:
    if y.size < 10:
        return False
    _, counts = np.unique(y, return_counts=True)
    return bool(counts.min() >= 2)


def load_xy(
    x_path: Path,
    y_path: Path,
    class_names_path: Path | None,
) -> tuple[np.ndarray, np.ndarray, list[str] | None]:
    X = np.load(x_path)
    y = np.load(y_path).astype(np.int32).ravel()
    if X.ndim != 2:
        raise SystemExit(f"Expected X 2D (n_samples, n_features), got shape {X.shape}")
    if y.shape[0] != X.shape[0]:
        raise SystemExit(f"X rows {X.shape[0]} != y length {y.shape[0]}")
    names = None
    if class_names_path is not None and class_names_path.is_file():
        raw = np.load(class_names_path, allow_pickle=True)
        names = [str(x) for x in raw.tolist()]
    return X, y, names


def print_class_distribution(y_int: np.ndarray, title: str) -> None:
    n_classes = int(np.max(y_int)) + 1 if y_int.size else 0
    counts = np.bincount(y_int, minlength=max(n_classes, 1))
    total = int(counts.sum())
    print(f"\n=== {title} ===")
    for i, c in enumerate(counts):
        if i >= n_classes and c == 0:
            continue
        pct = 100.0 * c / total if total else 0.0
        print(f"  index {i}: {int(c):5d} samples ({pct:5.1f}%)")
    print(f"  total:    {total:5d}\n")


def oversample_balance(
    X: np.ndarray,
    y_int: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Duplicate minority-class rows so every class matches the majority count (train only)."""
    rng = np.random.RandomState(seed)
    n_classes = int(np.max(y_int)) + 1
    counts = np.bincount(y_int, minlength=n_classes)
    target = int(counts.max())
    if target == 0:
        return X, y_int
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for c in range(n_classes):
        idx = np.where(y_int == c)[0]
        if len(idx) == 0:
            continue
        need = target - len(idx)
        if need > 0:
            extra = rng.choice(idx, size=need, replace=True)
            idx = np.concatenate([idx, extra])
        rng.shuffle(idx)
        xs.append(X[idx])
        ys.append(y_int[idx])
    Xb = np.vstack(xs)
    yb = np.concatenate(ys)
    perm = rng.permutation(len(Xb))
    return Xb[perm].astype(np.float32, copy=False), yb[perm]


def save_class_names_file(
    directory: Path,
    n_classes: int,
    names: list[str] | None,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "class_names.npy"
    if names is not None and len(names) >= n_classes:
        ordered = [names[i] for i in range(n_classes)]
    elif n_classes == len(DEFAULT_FIVE_CLASS_SLUGS):
        ordered = list(DEFAULT_FIVE_CLASS_SLUGS)
    else:
        ordered = [f"class_{i}" for i in range(n_classes)]
        print(
            "Warning: saving generic class_* names; use --class-names for correct accent slugs."
        )
    np.save(path, np.array(ordered, dtype=object), allow_pickle=True)
    print(f"Saved class_names.npy -> {path}")
    print("Label encoding check (y index -> class name):", dict(enumerate(ordered)))


def build_class_weight_dict(y_int: np.ndarray) -> dict[int, float]:
    classes = np.unique(y_int)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_int,
    )
    return {int(c): float(w) for c, w in zip(classes, weights)}


def build_model(n_features: int, n_classes: int, h: HyperParams) -> keras.Model:
    """
    CNN + BatchNorm + LSTM + Dense/BN stack.
    GaussianNoise on input augments features during training only (disabled at inference).
    """
    inputs = layers.Input(shape=(n_features, 1), name="features")
    x = layers.GaussianNoise(h.input_noise_std, name="feature_noise")(inputs)

    x = layers.Conv1D(64, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(h.dropout_conv * 0.45)(x)

    x = layers.Conv1D(128, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(h.dropout_conv)(x)

    x = layers.Conv1D(80, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(h.dropout_conv * 0.65)(x)

    x = layers.LSTM(h.lstm_units, return_sequences=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(h.dropout_lstm)(x)

    x = layers.Dense(128, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(h.dropout_dense)(x)

    x = layers.Dense(64, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(h.dropout_dense * 0.85)(x)

    outputs = layers.Dense(n_classes, activation="softmax", name="accent")(x)
    return keras.Model(inputs, outputs, name="accent_cnn_lstm_advanced")


def augment_scaled_features(
    X: np.ndarray,
    y: np.ndarray,
    copies: int,
    sigma: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate noisy copies of training rows (post-scaler) for extra regularization."""
    if copies <= 0:
        return X, y
    rng = np.random.RandomState(seed)
    chunks_x = [X]
    chunks_y = [y]
    for _ in range(copies):
        noise = rng.normal(0.0, sigma, size=X.shape).astype(np.float32)
        chunks_x.append(X + noise)
        chunks_y.append(np.copy(y))
    X2 = np.vstack(chunks_x)
    y2 = np.concatenate(chunks_y)
    perm = rng.permutation(len(X2))
    return X2[perm].astype(np.float32, copy=False), y2[perm]


def _make_loss(label_smoothing: float) -> keras.losses.Loss:
    try:
        return keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)
    except TypeError:
        if label_smoothing > 0:
            print(
                "Warning: CategoricalCrossentropy does not support label_smoothing; "
                "using unsmoothed loss."
            )
        return keras.losses.CategoricalCrossentropy()


def run_training(
    X: np.ndarray,
    y_int: np.ndarray,
    out_path: Path,
    epochs: int,
    batch_size: int,
    test_size: float,
    seed: int,
    class_names: list[str] | None,
    balance_train: bool,
    hyper: HyperParams,
) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)

    n_classes = int(np.max(y_int)) + 1
    uniq = np.unique(y_int)
    if not np.array_equal(uniq, np.arange(n_classes)):
        missing = set(range(n_classes)) - set(uniq.tolist())
        if missing:
            print(
                "Warning: some class indices never appear in y:",
                sorted(missing),
                "(one-hot / softmax still uses contiguous 0..n-1).",
            )

    print_class_distribution(y_int, "Full dataset (before train/val split)")

    use_strat = _can_stratify(y_int)
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y_int,
        test_size=test_size,
        random_state=seed,
        stratify=y_int if use_strat else None,
        shuffle=True,
    )

    print_class_distribution(y_train, "Training split (before optional balancing)")
    print_class_distribution(y_val, "Validation split (held-out)")
    if balance_train:
        X_train, y_train = oversample_balance(X_train, y_train, seed=seed + 1)
        print_class_distribution(y_train, "Training split (after oversampling balance)")

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)

    if hyper.feature_aug_copies > 0:
        print(
            f"Feature augmentation: +{hyper.feature_aug_copies} noisy copies "
            f"(sigma={hyper.feature_aug_sigma})"
        )
        X_train, y_train = augment_scaled_features(
            X_train,
            y_train,
            copies=hyper.feature_aug_copies,
            sigma=hyper.feature_aug_sigma,
            seed=seed + 7,
        )

    n_features = X_train.shape[1]
    X_train = X_train[..., np.newaxis]
    X_val = X_val[..., np.newaxis]

    y_train_oh = keras.utils.to_categorical(y_train, num_classes=n_classes)
    y_val_oh = keras.utils.to_categorical(y_val, num_classes=n_classes)

    class_weight = build_class_weight_dict(y_train)

    model = build_model(n_features=n_features, n_classes=n_classes, h=hyper)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=hyper.lr),
        loss=_make_loss(hyper.label_smoothing),
        metrics=["accuracy"],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=hyper.es_patience,
            restore_best_weights=True,
            min_delta=1e-4,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=hyper.reduce_lr_patience,
            min_lr=1e-7,
        ),
    ]

    history = model.fit(
        X_train,
        y_train_oh,
        validation_data=(X_val, y_val_oh),
        epochs=epochs,
        batch_size=max(1, min(batch_size, len(X_train))),
        class_weight=class_weight,
        callbacks=callbacks,
        shuffle=True,
        verbose=1,
    )

    _, train_acc_eval = model.evaluate(X_train, y_train_oh, verbose=0)
    _, val_acc_eval = model.evaluate(X_val, y_val_oh, verbose=0)
    train_acc_last = float(history.history["accuracy"][-1])
    val_acc_last = float(history.history["val_accuracy"][-1])
    print("\n=== Training summary ===")
    print(f"Last epoch — training accuracy:   {train_acc_last:.4f}")
    print(f"Last epoch — validation accuracy: {val_acc_last:.4f}")
    print(
        f"Best restored weights — training accuracy:   {float(train_acc_eval):.4f}"
    )
    print(
        f"Best restored weights — validation accuracy: {float(val_acc_eval):.4f}"
    )
    if class_names:
        print(f"Class order (index -> name): {dict(enumerate(class_names))}")
    else:
        print(
            "Tip: save class_names.npy when extracting features "
            "(--out-classes) to log label order."
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_class_names_file(out_path.parent, n_classes, class_names)

    try:
        model.save(out_path, save_format="h5")
    except TypeError:
        model.save(out_path)
    print(f"Saved model to {out_path}")

    scaler_path = out_path.with_name("accent_feature_scaler.npz")
    np.savez(
        scaler_path,
        mean=scaler.mean_.astype(np.float32),
        scale=scaler.scale_.astype(np.float32),
    )
    print(f"Saved feature scaler to {scaler_path} (use before inference)")

    history_path = out_path.with_name("training_history.json")
    hist_serializable = {
        k: [float(x) for x in v] for k, v in history.history.items()
    }
    history_path.write_text(json.dumps(hist_serializable, indent=2), encoding="utf-8")
    print(f"Saved training curves to {history_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--x", type=Path, default=ROOT / "X.npy", help="Features array")
    p.add_argument("--y", type=Path, default=ROOT / "y.npy", help="Integer labels")
    p.add_argument(
        "--class-names",
        type=Path,
        default=None,
        help="class_names.npy (default: ./ml_models/class_names.npy if present)",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "ml_models" / "accent_model.h5",
        help="Output .h5 path",
    )
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--test-size", type=float, default=0.2, help="Validation fraction")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--balance-train",
        action="store_true",
        help="Oversample minority classes in the training split (class weights still applied)",
    )
    p.add_argument("--lr", type=float, default=8e-4, help="Adam learning rate")
    p.add_argument(
        "--label-smoothing",
        type=float,
        default=0.05,
        help="Softens targets (reduces overconfidence / single-class bias)",
    )
    p.add_argument(
        "--input-noise-std",
        type=float,
        default=0.02,
        help="GaussianNoise on feature sequence (training-time only)",
    )
    p.add_argument(
        "--feature-aug-copies",
        type=int,
        default=1,
        help="Number of Gaussian-noise duplicates of each training row (0=off)",
    )
    p.add_argument(
        "--feature-aug-sigma",
        type=float,
        default=0.055,
        help="Std dev of additive noise for --feature-aug-copies",
    )
    p.add_argument("--lstm-units", type=int, default=144)
    p.add_argument("--dropout-conv", type=float, default=0.28)
    p.add_argument("--dropout-lstm", type=float, default=0.38)
    p.add_argument("--dropout-dense", type=float, default=0.32)
    p.add_argument("--es-patience", type=int, default=22, help="EarlyStopping patience")
    p.add_argument("--reduce-lr-patience", type=int, default=6)
    args = p.parse_args()

    class_names_path = args.class_names
    if class_names_path is None:
        candidate = ROOT / "ml_models" / "class_names.npy"
        if candidate.is_file():
            class_names_path = candidate
    X, y, names = load_xy(args.x.resolve(), args.y.resolve(), class_names_path)

    hyper = HyperParams(
        lr=args.lr,
        label_smoothing=args.label_smoothing,
        input_noise_std=args.input_noise_std,
        feature_aug_copies=args.feature_aug_copies,
        feature_aug_sigma=args.feature_aug_sigma,
        lstm_units=args.lstm_units,
        dropout_conv=args.dropout_conv,
        dropout_lstm=args.dropout_lstm,
        dropout_dense=args.dropout_dense,
        es_patience=args.es_patience,
        reduce_lr_patience=args.reduce_lr_patience,
    )

    run_training(
        X,
        y,
        out_path=args.out.resolve(),
        epochs=args.epochs,
        batch_size=args.batch_size,
        test_size=args.test_size,
        seed=args.seed,
        class_names=names,
        balance_train=args.balance_train,
        hyper=hyper,
    )


if __name__ == "__main__":
    main()
