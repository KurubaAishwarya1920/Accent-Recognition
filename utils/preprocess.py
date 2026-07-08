"""
Audio preprocessing for accent recognition.

- Resample / mixdown to 16 kHz mono and save as 16-bit PCM WAV
- MFCC extraction via librosa
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

# Standard speech pipeline sample rate
SAMPLE_RATE = 16_000

# Default MFCC settings (10 ms hop at 16 kHz)
DEFAULT_HOP_LENGTH = 160
DEFAULT_N_FFT = 512
DEFAULT_N_MFCC = 13


def load_audio_16k_mono(path: str | Path) -> tuple[np.ndarray, int]:
    """
    Load audio from file, resample to 16 kHz, and convert to mono.

    Returns the waveform (float32, shape (n_samples,)) and SAMPLE_RATE.
    """
    path = Path(path)
    y, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    return y.astype(np.float32, copy=False), SAMPLE_RATE


def save_wav_16k_mono(
    y: np.ndarray,
    output_path: str | Path,
    sr: int = SAMPLE_RATE,
) -> Path:
    """
    Write a float waveform as 16-bit PCM WAV at the given sample rate.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), y, sr, subtype="PCM_16")
    return output_path


def convert_to_16k_mono_wav(
    input_path: str | Path,
    output_path: str | Path,
) -> Path:
    """
    Load any format librosa supports, normalize to 16 kHz mono, save as WAV.
    """
    y, sr = load_audio_16k_mono(input_path)
    return save_wav_16k_mono(y, output_path, sr=sr)


def extract_mfccs(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_mfcc: int = DEFAULT_N_MFCC,
    n_fft: int = DEFAULT_N_FFT,
    hop_length: int = DEFAULT_HOP_LENGTH,
    **kwargs: Any,
) -> np.ndarray:
    """
    Compute MFCC features.

    Returns an array of shape (n_mfcc, n_frames).
    """
    return librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
        **kwargs,
    )


def mfccs_from_file(path: str | Path, **kwargs: Any) -> np.ndarray:
    """Load audio as 16 kHz mono and compute MFCCs."""
    y, sr = load_audio_16k_mono(path)
    return extract_mfccs(y, sr=sr, **kwargs)


def preprocess_file_to_wav_and_mfcc(
    input_path: str | Path,
    wav_out: str | Path | None = None,
    mfcc_npy_out: str | Path | None = None,
    **mfcc_kwargs: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert input to 16 kHz mono WAV (optional), compute MFCCs, optionally save.

    Returns (waveform, mfcc) where mfcc has shape (n_mfcc, n_frames).
    """
    input_path = Path(input_path)
    y, sr = load_audio_16k_mono(input_path)

    if wav_out is not None:
        save_wav_16k_mono(y, wav_out, sr=sr)

    mfcc = extract_mfccs(y, sr=sr, **mfcc_kwargs)
    if mfcc_npy_out is not None:
        out = Path(mfcc_npy_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(out), mfcc)

    return y, mfcc


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Convert audio to 16 kHz mono WAV and/or extract MFCCs.",
    )
    parser.add_argument("input", type=Path, help="Input audio file")
    parser.add_argument(
        "-o",
        "--wav-out",
        type=Path,
        help="Output WAV path (16 kHz mono PCM)",
    )
    parser.add_argument(
        "-m",
        "--mfcc-npy",
        type=Path,
        help="Save MFCC array as .npy here",
    )
    args = parser.parse_args()

    _, mfcc = preprocess_file_to_wav_and_mfcc(
        args.input,
        wav_out=args.wav_out,
        mfcc_npy_out=args.mfcc_npy,
    )
    print(f"MFCC shape: {mfcc.shape} (n_mfcc, frames)")


if __name__ == "__main__":
    _cli()
