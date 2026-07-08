"""
Audio feature extraction for accent recognition (librosa).

Strong feature set: MFCC (40), chroma, spectral contrast, tonnetz, zero-crossing rate.
Temporal summaries are mean and std over frames → single fixed-length vector per file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import librosa
import numpy as np

try:
    from utils.preprocess import DEFAULT_HOP_LENGTH, DEFAULT_N_FFT, SAMPLE_RATE
except ImportError:
    SAMPLE_RATE = 16_000
    DEFAULT_HOP_LENGTH = 160
    DEFAULT_N_FFT = 512

# Match processed dataset pipeline (prepare_multi_accent_dataset.py)
FIXED_DURATION_S = 3.0
N_MFCC_STRONG = 40

# Pooled dim: 2 * (40 + 12 + 7 + 6 + 1) = 132  (spectral_contrast default rows = n_bands+1 = 7)
STRONG_FEATURE_DIM = 2 * (N_MFCC_STRONG + 12 + 7 + 6 + 1)


def load_audio_16k_fixed_duration(
    file_path: str | Path,
    sr: int = SAMPLE_RATE,
    duration_s: float = FIXED_DURATION_S,
) -> np.ndarray:
    """Load mono audio at ``sr`` Hz and trim/pad to exactly ``duration_s`` seconds."""
    y, _ = librosa.load(str(file_path), sr=sr, mono=True)
    n_target = int(round(sr * duration_s))
    if y.size >= n_target:
        y = y[:n_target]
    else:
        y = np.pad(y, (0, n_target - y.size), mode="constant")
    return y.astype(np.float32, copy=False)


def _pool_mean_std(feat: np.ndarray) -> np.ndarray:
    """(n_coeffs, n_frames) -> concat(mean, std) over time."""
    m = np.mean(feat, axis=1, dtype=np.float64)
    s = np.std(feat, axis=1, dtype=np.float64)
    return np.concatenate([m, s]).astype(np.float32, copy=False)


def extract_strong_feature_vector(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    hop_length: int = DEFAULT_HOP_LENGTH,
    n_fft: int = DEFAULT_N_FFT,
) -> np.ndarray:
    """
    Extract MFCC, chroma, spectral contrast, tonnetz, ZCR from a waveform.

    ``y`` must already be at ``sr`` and fixed duration for batch consistency.
    Returns shape (STRONG_FEATURE_DIM,).
    """
    y = np.asarray(y, dtype=np.float32)
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=N_MFCC_STRONG,
        hop_length=hop_length,
        n_fft=n_fft,
    )
    chroma = librosa.feature.chroma_stft(
        y=y, sr=sr, hop_length=hop_length, n_fft=n_fft
    )
    contrast = librosa.feature.spectral_contrast(
        y=y, sr=sr, hop_length=hop_length, n_fft=n_fft
    )
    tonnetz = librosa.feature.tonnetz(chroma=chroma, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(
        y, frame_length=n_fft, hop_length=hop_length
    )

    parts = [
        _pool_mean_std(mfcc),
        _pool_mean_std(chroma),
        _pool_mean_std(contrast),
        _pool_mean_std(tonnetz),
        _pool_mean_std(zcr),
    ]
    vec = np.concatenate(parts).astype(np.float32, copy=False)
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    return vec


def extract_strong_features_from_file(
    file_path: str | Path,
    sr: int = SAMPLE_RATE,
    duration_s: float = FIXED_DURATION_S,
    **kwargs: Any,
) -> np.ndarray:
    """Load file at fixed ``sr`` / duration, then :func:`extract_strong_feature_vector`."""
    y = load_audio_16k_fixed_duration(file_path, sr=sr, duration_s=duration_s)
    return extract_strong_feature_vector(y, sr=sr, **kwargs)


def extract_features(file_path: str | Path) -> np.ndarray:
    """Legacy: MFCC-40 temporal mean only (40-dim). Prefer :func:`extract_strong_features_from_file`."""
    y = load_audio_16k_fixed_duration(file_path)
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=SAMPLE_RATE,
        n_mfcc=40,
        hop_length=DEFAULT_HOP_LENGTH,
        n_fft=DEFAULT_N_FFT,
    )
    return np.mean(mfcc.T, axis=0).astype(np.float32, copy=False)


def detect_pitch(file_path: str | Path) -> str:
    audio, sr = librosa.load(str(file_path), sr=SAMPLE_RATE, mono=True)
    pitches, magnitudes = librosa.piptrack(y=audio, sr=sr)
    pitch = float(np.max(pitches))
    if pitch < 150:
        return "Low Pitch"
    if pitch < 250:
        return "Medium Pitch"
    return "High Pitch"
