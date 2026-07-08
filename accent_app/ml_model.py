"""
Load the trained accent model (strong features + scaler) and run inference.

Requires ``ml_models/accent_model.h5``, ``accent_feature_scaler.npz``, and
``class_names.npy`` (created by ``train_accent_advanced.py`` / feature extract).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

_APP_DIR = Path(__file__).resolve().parent
_ROOT = _APP_DIR.parent

_ML_DIR = _ROOT / "ml_models"
_MODEL_PATH = _ML_DIR / "accent_model.h5"
_SCALER_PATH = _ML_DIR / "accent_feature_scaler.npz"
_CLASS_NAMES_PATH = _ML_DIR / "class_names.npy"

# Integer label order must match ``extract_features_dataset`` / training (sorted slugs)
_FALLBACK_SLUGS_5 = ("american", "australian", "british", "canadian", "indian")


def _slug_to_display(slug: str) -> str:
    return f"{slug.replace('_', ' ').strip().title()} Accent"


def _load_class_names(n_outputs: int) -> list[str]:
    if _CLASS_NAMES_PATH.is_file():
        raw = np.load(_CLASS_NAMES_PATH, allow_pickle=True)
        names = [str(x) for x in raw.tolist()]
        if len(names) == n_outputs:
            return names
    if n_outputs == len(_FALLBACK_SLUGS_5):
        return list(_FALLBACK_SLUGS_5)
    return [f"class_{i}" for i in range(n_outputs)]


@lru_cache(maxsize=1)
def _load_predictor() -> tuple[Any, list[str], np.ndarray, np.ndarray]:
    """Load Keras model, class names, and StandardScaler parameters (lazy, once)."""
    from tensorflow import keras

    if not _MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Missing model {_MODEL_PATH}. Run: python train_accent_advanced.py"
        )
    if not _SCALER_PATH.is_file():
        raise FileNotFoundError(
            f"Missing scaler {_SCALER_PATH}. Run: python train_accent_advanced.py"
        )

    model = keras.models.load_model(_MODEL_PATH)
    n_out = int(model.output_shape[-1])
    names = _load_class_names(n_out)
    if len(names) != n_out:
        raise ValueError(
            f"Model has {n_out} outputs but got {len(names)} class names. "
            f"Regenerate {_CLASS_NAMES_PATH} or retrain."
        )

    z = np.load(_SCALER_PATH)
    mean = z["mean"].astype(np.float32)
    scale = z["scale"].astype(np.float32)
    return model, names, mean, scale


def clear_predictor_cache() -> None:
    """Call after replacing model files on disk (e.g. retrain)."""
    _load_predictor.cache_clear()


def predict_accent_bundle(file_path: str | Path) -> dict[str, Any]:
    """
    Return slug, display string, confidence, and per-class probabilities (0–1 and 0–100).
    """
    from .feature_extraction import extract_strong_features_from_file

    model, class_names, mean, scale = _load_predictor()
    vec = extract_strong_features_from_file(Path(file_path))
    if vec.shape[0] != mean.shape[0]:
        raise ValueError(
            f"Feature dimension {vec.shape[0]} does not match scaler ({mean.shape[0]}). "
            "Re-run extract_features_dataset.py and train_accent_advanced.py together."
        )

    x = ((vec - mean) / scale).astype(np.float32)[np.newaxis, :, np.newaxis]
    proba = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(proba))
    slug = class_names[idx]
    probs = {class_names[i]: float(proba[i]) for i in range(len(class_names))}
    pct = {k: round(v * 100.0, 2) for k, v in probs.items()}
    return {
        "slug": slug,
        "display": _slug_to_display(slug),
        "confidence": float(proba[idx]),
        "probabilities": probs,
        "probabilities_percent": pct,
    }


def predict_accent(file_path: str | Path) -> str:
    """Backward-compatible single string for simple templates."""
    return predict_accent_bundle(file_path)["display"]


def _slug_to_api_label(slug: str) -> str:
    """Map ``indian`` / ``north_texas`` → ``Indian`` / ``North Texas`` for API JSON."""
    return slug.replace("_", " ").strip().title()


def predict_accent_api_response(file_path: str | Path) -> dict[str, Any]:
    """
    Real-time API payload: Title Case accent names, softmax probabilities (sum to 1).

    Example::

        {
            "predicted_accent": "American",
            "confidence": 0.92,
            "all_probabilities": {"American": 0.92, "British": 0.03, ...}
        }
    """
    bundle = predict_accent_bundle(file_path)
    probs = {
        _slug_to_api_label(slug): float(p)
        for slug, p in bundle["probabilities"].items()
    }
    return {
        "predicted_accent": _slug_to_api_label(bundle["slug"]),
        "confidence": float(bundle["confidence"]),
        "all_probabilities": probs,
    }
