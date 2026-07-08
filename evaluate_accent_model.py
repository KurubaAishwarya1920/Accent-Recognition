#!/usr/bin/env python3
"""
Evaluate the trained accent model: sklearn metrics, confusion matrix, training curves,
and a short bias audit (per-class behavior vs prediction skew).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from tensorflow import keras

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train_accent_advanced import _can_stratify, load_xy  # noqa: E402


# Matches default integer order from extract_features_dataset.py (sorted class names)
DEFAULT_DISPLAY_NAMES = (
    "American",
    "Australian",
    "British",
    "Canadian",
    "Indian",
)


def _resolve_target_names(
    n_classes: int,
    class_names_file: Path | None,
) -> list[str]:
    if class_names_file is not None and class_names_file.is_file():
        raw = np.load(class_names_file, allow_pickle=True)
        names = [str(x) for x in raw.tolist()]
        if len(names) >= n_classes:
            return names[:n_classes]
    if n_classes == len(DEFAULT_DISPLAY_NAMES):
        return list(DEFAULT_DISPLAY_NAMES)
    return [f"class_{i}" for i in range(n_classes)]


def _load_scaler(scaler_path: Path) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(scaler_path)
    return z["mean"].astype(np.float32), z["scale"].astype(np.float32)


def _transform(X: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return ((X - mean) / scale).astype(np.float32)


def _print_bias_analysis(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: list[str],
    cm: np.ndarray,
) -> None:
    """Highlight uneven recall/precision and prediction-frequency skew."""
    n = len(target_names)
    labels = list(range(n))
    pred_counts = np.bincount(y_pred, minlength=n)
    pred_frac = pred_counts / max(pred_counts.sum(), 1)
    uniform_pred = 1.0 / n

    prec, rec, _, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )
    mean_prec = float(np.mean(prec)) if n else 0.0
    mean_rec = float(np.mean(rec)) if n else 0.0

    print("\n" + "=" * 60)
    print("BIAS / FAIRNESS CHECK")
    print("=" * 60)

    for i, name in enumerate(target_names):
        if pred_frac[i] > uniform_pred * 1.35:
            print(
                f"  [!] Skewed predictions toward “{name}”: "
                f"{100 * pred_frac[i]:.1f}% of all predictions "
                f"(uniform baseline ~{100 * uniform_pred:.1f}%)."
            )
        if pred_frac[i] < uniform_pred * 0.65 and support[i] >= max(3, int(0.05 * len(y_true))):
            print(
                f"  [!] “{name}” is under-predicted "
                f"({100 * pred_frac[i]:.1f}% of predictions) despite "
                f"{int(support[i])} true test samples."
            )

    for i, name in enumerate(target_names):
        if support[i] == 0:
            continue
        if rec[i] < mean_rec - 0.12:
            print(
                f"  [!] Low recall for “{name}” ({rec[i]:.2f} vs macro recall {mean_rec:.2f}) — "
                "this accent is often confused with others."
            )
        if prec[i] < mean_prec - 0.12 and pred_counts[i] >= max(5, int(0.1 * len(y_pred))):
            print(
                f"  [!] Low precision for “{name}” ({prec[i]:.2f} vs macro precision {mean_prec:.2f}) — "
                "other accents are frequently labeled as this one."
            )

    # Hub class: many wrong predictions land in one column (predicted label j)
    # cm[i, j] = true i, predicted j  →  predictions as j = sum_i cm[i, j]
    pred_as_j = cm.sum(axis=0)
    for j, name in enumerate(target_names):
        if pred_as_j[j] == 0:
            continue
        tp = cm[j, j]
        false_pred_j = pred_as_j[j] - tp
        if false_pred_j > tp and pred_as_j[j] >= 8:
            print(
                f"  [!] “{name}” acts as a confusion hub: "
                f"{int(false_pred_j)} incorrect predictions vs {int(tp)} correct."
            )

    print(
        "\n  Note: heuristics only; small or imbalanced test splits can trigger "
        "flags by chance. Cross-check supports in the classification report."
    )
    print("=" * 60 + "\n")


def run_evaluation(
    model_path: Path,
    scaler_path: Path,
    history_path: Path | None,
    X: np.ndarray,
    y: np.ndarray,
    target_names: list[str],
    test_size: float,
    seed: int,
    out_dir: Path,
    show: bool,
) -> None:
    n_classes = int(np.max(y)) + 1
    use_strat = _can_stratify(y)
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y if use_strat else None,
    )

    mean, scale = _load_scaler(scaler_path)
    X_test_t = _transform(X_test, mean, scale)[..., np.newaxis]

    model = keras.models.load_model(model_path)
    y_proba = model.predict(X_test_t, verbose=0)
    y_pred = np.argmax(y_proba, axis=1)

    acc = accuracy_score(y_test, y_pred)
    prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    prec_w = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec_w = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1_w = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print("\n=== Overall metrics (held-out test split) ===")
    print(f"Accuracy:              {acc:.4f}")
    print(f"Precision (macro):     {prec_macro:.4f}")
    print(f"Recall (macro):        {rec_macro:.4f}")
    print(f"F1-score (macro):      {f1_macro:.4f}")
    print(f"Precision (weighted):  {prec_w:.4f}")
    print(f"Recall (weighted):     {rec_w:.4f}")
    print(f"F1-score (weighted):   {f1_w:.4f}")

    labels = list(range(n_classes))
    names = target_names[:n_classes]
    if len(names) < n_classes:
        names = names + [f"class_{i}" for i in range(len(names), n_classes)]

    report = classification_report(
        y_test,
        y_pred,
        labels=labels,
        target_names=names,
        digits=4,
        zero_division=0,
    )
    print("\n=== Classification report ===")
    print(report)

    cm = confusion_matrix(y_test, y_pred, labels=labels)
    row_sums = cm.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        per_class_acc = np.diag(cm) / np.maximum(row_sums, 1)
    print("\n=== Per-class accuracy (true-class recall on test split) ===")
    for i, name in enumerate(names):
        sup = int(row_sums[i]) if i < len(row_sums) else 0
        if sup > 0:
            print(f"  {name}: {float(per_class_acc[i]):.4f}  (support={sup})")
        else:
            print(f"  {name}: n/a  (no samples in test split)")
    _print_bias_analysis(y_test, y_pred, names, cm)

    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    fig_cm, ax_cm = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=names,
        yticklabels=names,
        ax=ax_cm,
        cbar_kws={"label": "Count"},
    )
    ax_cm.set_xlabel("Predicted accent", fontsize=12)
    ax_cm.set_ylabel("True accent", fontsize=12)
    ax_cm.set_title("Confusion matrix — accent recognition", fontsize=14)
    plt.setp(ax_cm.get_xticklabels(), rotation=35, ha="right")
    plt.tight_layout()
    cm_path = out_dir / "confusion_matrix.png"
    fig_cm.savefig(cm_path, dpi=150, bbox_inches="tight")
    print(f"Saved confusion matrix heatmap: {cm_path}")
    if show:
        plt.show()
    plt.close(fig_cm)

    if history_path is not None and history_path.is_file():
        hist = json.loads(history_path.read_text(encoding="utf-8"))
        epochs = range(1, len(hist.get("loss", [])) + 1)

        if "accuracy" in hist and "val_accuracy" in hist:
            fig_a, ax_a = plt.subplots(figsize=(9, 5))
            ax_a.plot(epochs, hist["accuracy"], label="Training accuracy", linewidth=2)
            ax_a.plot(epochs, hist["val_accuracy"], label="Validation accuracy", linewidth=2)
            ax_a.set_xlabel("Epoch", fontsize=12)
            ax_a.set_ylabel("Accuracy", fontsize=12)
            ax_a.set_title("Model accuracy vs. epoch", fontsize=14)
            ax_a.legend(loc="lower right")
            ax_a.set_ylim(0.0, 1.02)
            plt.tight_layout()
            p_acc = out_dir / "accuracy_vs_epoch.png"
            fig_a.savefig(p_acc, dpi=150, bbox_inches="tight")
            print(f"Saved: {p_acc}")
            if show:
                plt.show()
            plt.close(fig_a)

        if "loss" in hist and "val_loss" in hist:
            fig_l, ax_l = plt.subplots(figsize=(9, 5))
            ax_l.plot(epochs, hist["loss"], label="Training loss", linewidth=2)
            ax_l.plot(epochs, hist["val_loss"], label="Validation loss", linewidth=2)
            ax_l.set_xlabel("Epoch", fontsize=12)
            ax_l.set_ylabel("Loss (categorical cross-entropy)", fontsize=12)
            ax_l.set_title("Model loss vs. epoch", fontsize=14)
            ax_l.legend(loc="upper right")
            plt.tight_layout()
            p_loss = out_dir / "loss_vs_epoch.png"
            fig_l.savefig(p_loss, dpi=150, bbox_inches="tight")
            print(f"Saved: {p_loss}")
            if show:
                plt.show()
            plt.close(fig_l)
    else:
        print(
            "\nNo training history file found — skipped accuracy/loss vs epoch plots. "
            "Re-run train_accent_advanced.py (writes ml_models/training_history.json)."
        )

    report_path = out_dir / "classification_report.txt"
    report_path.write_text(report, encoding="utf-8")
    print(f"Saved classification report: {report_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=ROOT / "ml_models" / "accent_model.h5")
    p.add_argument(
        "--scaler",
        type=Path,
        default=ROOT / "ml_models" / "accent_feature_scaler.npz",
    )
    p.add_argument(
        "--history",
        type=Path,
        default=ROOT / "ml_models" / "training_history.json",
    )
    p.add_argument("--x", type=Path, default=ROOT / "X.npy")
    p.add_argument("--y", type=Path, default=ROOT / "y.npy")
    p.add_argument("--class-names", type=Path, default=None)
    p.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Must match train_accent_advanced.py (default 0.2)",
    )
    p.add_argument("--seed", type=int, default=42, help="Must match training script")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "evaluation_output",
        help="Directory for PNGs and report",
    )
    p.add_argument(
        "--show",
        action="store_true",
        help="Display figures interactively (in addition to saving)",
    )
    args = p.parse_args()

    X, y, _ = load_xy(args.x.resolve(), args.y.resolve(), args.class_names)
    n_classes = int(np.max(y)) + 1
    names = _resolve_target_names(n_classes, args.class_names)

    history_path = args.history if args.history.is_file() else None
    run_evaluation(
        model_path=args.model.resolve(),
        scaler_path=args.scaler.resolve(),
        history_path=history_path,
        X=X,
        y=y,
        target_names=names,
        test_size=args.test_size,
        seed=args.seed,
        out_dir=args.out_dir.resolve(),
        show=args.show,
    )


if __name__ == "__main__":
    main()
